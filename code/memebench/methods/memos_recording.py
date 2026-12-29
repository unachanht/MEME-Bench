"""Trace recorder for one MemOS run."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from functools import wraps
import json
import math
from pathlib import Path
import re
import threading
import time
from types import SimpleNamespace
from typing import Any
from uuid import uuid4


SCHEMA_VERSION = "memos_recording"
_ACTIVE_RECORDER = ContextVar("active_memos_recorder", default=None)
_SECRET_KEYS = {"authorization", "proxy_authorization", "api_key", "apikey", "secret",
                "password", "access_token", "refresh_token", "token", "headers",
                "extra_headers", "http_headers", "api_token", "client_secret"}


class RecordingError(BaseException):
    """A trace record could not be written; a BaseException, so the model retry handlers do not catch it."""


def _secret_key(key):
    normalized = str(key).lower().replace("-", "_")
    return (normalized in _SECRET_KEYS or "password" in normalized
            or normalized.endswith(("_api_key", "_secret", "_authorization", "_headers")))


def _safe_error_message(message):
    text = str(message)
    text = re.sub(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{8,}", "[REDACTED]", text)
    text = re.sub(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*", "Bearer [REDACTED]", text)
    return re.sub(r"(?i)\b(api[_-]?key|password|authorization)\s*[:=]\s*[^\s,;]+",
                  r"\1=[REDACTED]", text)


def serialize(value: Any):
    """A JSON-ready copy of a value for the recording: secret keys dropped, clients and other objects as strings or
    their model_dump(); the value itself is not changed."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, dict):
        return {str(key): serialize(item) for key, item in value.items() if not _secret_key(key)}
    if isinstance(value, (list, tuple)):
        return [serialize(item) for item in value]
    if isinstance(value, (datetime, Path)):
        return str(value)
    if hasattr(value, "model_dump"):
        try:
            return serialize(value.model_dump(mode="json"))
        except TypeError:
            return serialize(value.model_dump())
    if is_dataclass(value) and not isinstance(value, type):
        return serialize(asdict(value))
    if isinstance(value, SimpleNamespace):
        return serialize(vars(value))
    return {"_type": f"{type(value).__module__}.{type(value).__qualname__}"}


class Recorder:
    def __init__(self, root_dir):
        self.root_dir = Path(root_dir).resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.root_dir / "llm_calls.jsonl"
        self.input_path = self.root_dir / "input_visits.jsonl"
        self._lock = threading.RLock()
        self._context = ContextVar(f"memos_context_{uuid4().hex}", default={})
        self._client_call = ContextVar(f"memos_client_call_{uuid4().hex}", default=None)
        self._base_context = {"method": "memos", "recording_schema": SCHEMA_VERSION}
        self._observed = []
        self._secret_values = set()
        self._inputs = {}
        if self.input_path.exists():
            for line in self.input_path.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                self._inputs[(record.get("patient_id"), record["session"]["visit_number"])] = record["input_id"]

    @staticmethod
    def current():
        return _ACTIVE_RECORDER.get()

    def context(self):
        with self._lock:
            return serialize({**self._base_context, **self._context.get()})

    def bind_context(self, **fields):
        with self._lock:
            self._base_context.update(serialize(fields))

    def add_secret(self, value):
        if isinstance(value, str) and len(value) >= 8:
            with self._lock:
                self._secret_values.add(value)

    def sanitize(self, value):
        serialized = serialize(value)
        def redact(item):
            if isinstance(item, str):
                for secret in self._secret_values:
                    item = item.replace(secret, "[REDACTED]")
                return item
            if isinstance(item, list):
                return [redact(child) for child in item]
            if isinstance(item, dict):
                return {key: redact(child) for key, child in item.items()}
            return item
        with self._lock:
            return redact(serialized)

    @contextmanager
    def scope(self, **fields):
        token = self._context.set({**self._context.get(), **serialize(fields)})
        active = _ACTIVE_RECORDER.set(self)
        try:
            yield self
        finally:
            _ACTIVE_RECORDER.reset(active)
            self._context.reset(token)

    def wrap_callable(self, function):
        context = self.context()
        @wraps(function)
        def wrapped(*args, **kwargs):
            with self.scope(**context):
                return function(*args, **kwargs)
        return wrapped

    def envelope(self, event, **fields):
        return {**self.context(), **self.sanitize(fields), "event": event,
                "event_id": str(uuid4()), "timestamp": datetime.now(timezone.utc).isoformat(),
                "monotonic_ns": time.monotonic_ns()}

    def _append(self, path, record):
        line = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
        with self._lock:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()

    def emit(self, event, **fields):
        try:
            record = self.envelope(event, **fields)
            self._append(self.path, record)
            return record
        except Exception as exc:
            raise RecordingError(f"MemOS trajectory recording failed: {type(exc).__name__}") from exc

    def observe_client(self, client, stage="internal"):
        """Record every chat call of `client` (at its SDK call when it has one), returning the same client and
        replies."""
        sdk = getattr(client, "_client", None)
        self.add_secret(getattr(sdk, "api_key", None))
        resource = getattr(getattr(sdk, "chat", None), "completions", None)
        if resource is not None and callable(getattr(resource, "create", None)):
            self._observe_method(resource, "create", stage, "openai.chat.completions.create")
            for name in ("chat", "complete_json"):
                if callable(getattr(client, name, None)):
                    self._group_method(client, name)
        else:
            methods = [name for name in ("chat", "complete_json") if callable(getattr(client, name, None))]
            if not methods:
                raise TypeError("Recorder cannot observe this client's call boundary")
            for name in methods:
                self._observe_method(client, name, stage, f"client.{name}")
        return client

    def _group_method(self, client, name):
        original = getattr(client, name)
        if getattr(original, "_memos_group_recorder", None) is self:
            return
        @wraps(original)
        def grouped(*args, **kwargs):
            state = {"client_call_id": str(uuid4()), "sdk_attempt": 0}
            token = self._client_call.set(state)
            try:
                with self.scope(client_call_id=state["client_call_id"]):
                    return original(*args, **kwargs)
            finally:
                self._client_call.reset(token)
        grouped._memos_group_recorder = self
        setattr(client, name, grouped)

    def _observe_method(self, target, name, stage, boundary):
        with self._lock:
            original = getattr(target, name)
            prior = getattr(original, "_memos_recorder", None)
            if prior is self:
                return
            if prior is not None:
                raise ValueError("Client is already bound to another run recorder")

            @wraps(original)
            def observed(*args, **kwargs):
                context = self.context()
                context.setdefault("stage", stage)
                call_id = str(uuid4())
                state = self._client_call.get()
                if state is not None:
                    state["sdk_attempt"] += 1
                    context["sdk_attempt"] = state["sdk_attempt"]
                    context["client_call_id"] = state["client_call_id"]
                else:
                    context["sdk_attempt"] = 1
                    context["client_call_id"] = call_id
                context.setdefault("attempt", context["sdk_attempt"])
                started = time.monotonic()
                with self.scope(**context):
                    self.emit("llm_request", call_id=call_id, boundary=boundary,
                              request={"args": args, "kwargs": kwargs})
                    try:
                        response = original(*args, **kwargs)
                    except Exception as exc:
                        error = {"type": type(exc).__name__, "message": _safe_error_message(exc)}
                        for key in ("status_code", "code", "body"):
                            value = getattr(exc, key, None)
                            if value is not None:
                                error[key] = serialize(value)
                        self.emit("llm_error", call_id=call_id, boundary=boundary, error=error,
                                  duration_seconds=time.monotonic() - started)
                        raise
                    self.emit("llm_response", call_id=call_id, boundary=boundary, response=response,
                              duration_seconds=time.monotonic() - started)
                    return response
            observed._memos_recorder = self
            setattr(target, name, observed)
            self._observed.append((target, name, original, observed))

    def record_visit(self, session):
        allowed = ("visit_number", "date", "department", "session_id")
        sanitized = {key: serialize(session[key]) for key in allowed if key in session}
        sanitized["turns"] = [{key: serialize(turn[key]) for key in ("speaker", "text")}
                              for turn in session["turns"]]
        canonical = json.dumps(sanitized, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        patient = self.context().get("patient_id")
        input_id = f"{patient}:v{sanitized['visit_number']}"
        key = (patient, sanitized["visit_number"])
        with self._lock:
            previous = self._inputs.get(key)
            if previous is not None and previous != canonical:
                raise ValueError("Recorded visit is immutable; use a fresh run for different input")
            if previous is None:
                self._append(self.input_path, self.envelope("input_visit", input_id=input_id,
                             patient_id=patient, visit_number=sanitized["visit_number"], session=sanitized))
                self._inputs[key] = canonical
        return {"input_id": input_id, "input_path": self.input_path.name,
                "visit_number": sanitized["visit_number"]}

    def write_manifest(self, *, config, source_identity, extra=None):
        manifest = serialize({"schema": SCHEMA_VERSION, "recording_only": True,
            "created_at": datetime.now(timezone.utc).isoformat(), "method": "memos",
            "resolved_config": config, "source": source_identity, "files": {"llm_calls": self.path.name, "inputs": self.input_path.name},
            "extra": extra or {}})
        path = self.root_dir / "trajectory_manifest.json"
        with self._lock:
            if path.exists():
                previous = json.loads(path.read_text(encoding="utf-8"))
                comparable = {key: value for key, value in manifest.items() if key != "created_at"}
                if {key: value for key, value in previous.items() if key != "created_at"} != comparable:
                    raise ValueError("trajectory_manifest.json differs from this run's configuration; "
                                     "start a fresh run")
            else:
                with path.open("x", encoding="utf-8") as handle:
                    json.dump(manifest, handle, ensure_ascii=False, indent=2, allow_nan=False)
                    handle.write("\n")
                    handle.flush()
        return path
