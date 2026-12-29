# Data format

The evaluation code reads one directory per patient. Any data built in the format below can be evaluated with this
code: put each patient in its own directory, register the directories in `code/memebench/configs/patients.yaml`, and
run `python -m memebench.run_eval` as described in [EVALUATION.md](EVALUATION.md).

`data/toy/` holds two such directories, T01 and T02. Both are entirely fictional: the patients, visits, dialogues,
questions and answers were written by hand for this repository, and the dates are deliberately in the future. Use
them as working examples of every field below.

## Layout

```
<patient_dir>/            # the directory name is the patient name (e.g. T01)
  dialogues.jsonl         # one JSON object per visit
  questions.jsonl         # one JSON object per question
```

Both files are UTF-8 JSON Lines: one object per line; blank lines are skipped.

## `dialogues.jsonl`

One record per visit.

| field | type | required | meaning |
|---|---|---|---|
| `visit_number` | int | yes | Visit index, unique within the patient. Questions refer to visits by this number. |
| `date` | string `YYYY-MM-DD` | yes | Visit date. |
| `department` | string | yes | Department of the visit, e.g. `Endocrinology`. |
| `turns` | list | yes | The dialogue, in order. A record whose `turns` is empty or missing is dropped. |
| `turns[].speaker` | string | yes | Speaker label. Use `Doctor` and `Patient`: LightMem splits turns on `Patient:` / `Doctor:`, and MemOS assigns the user role to speakers whose label contains `patient`. |
| `turns[].text` | string | yes | What the speaker says. |
| `session_id` | string | no | Free identifier of the visit; kept but not used for scoring. |

Visits are fed to memory in `(date, visit_number)` order, so `visit_number` should increase with `date`. Any other
field in a record (and in a turn) is ignored and never reaches the memory systems.

Each visit is shown to the memory systems as

```
=== Visit v<visit_number> · <date> · <department> ===
<speaker>: <text>
<speaker>: <text>
...
```

## `questions.jsonl`

One record per question.

| field | type | required | meaning |
|---|---|---|---|
| `question` | string | yes | The question text. |
| `checkpoint_visit` | int | yes | The question is asked right after this visit has been ingested; it must be a `visit_number` in `dialogues.jsonl`. |
| `checkpoint_date` | string `YYYY-MM-DD` | no | If given, it must equal the date of `checkpoint_visit`; otherwise that date is used. It is passed to the answering prompt as the as-of date. |
| `answer` | string | yes, unless `options` marks the gold | Gold answer, given to the judge. |
| `options` | list or `null` | no | Multiple-choice options, each `{"label": "A", "content": "...", "is_correct": true/false}`. They are appended to the question text unless the question already contains them. |
| `correct_option` | string | no | Fallback gold when there is no `answer` and no option is marked correct. |
| `axis` | string | no | Capability axis; results are aggregated by it (see below). |
| `answer_type` | string | no | Answer type; results are aggregated by it (see below). |
| `grounding` | string | no | Defaults to `record`; results are aggregated by it. |
| `evidence_visits` | list of int | no | Visits that hold the evidence. Used only for the evidence diagnostic in the results (whether those visits were in the retrieved memory), not for scoring. |
| `qid` | string | no | Your identifier of the question, e.g. `T01/axis2/001`. |
| `patient_id`, `explanation`, `n_evidence_visits` | | no | Kept with the question for reference; not used by the evaluation. |

The gold text given to the judge is `answer` when it is non-empty; otherwise it is the options with
`"is_correct": true`; otherwise `correct_option`. When a question has no `answer`, give `options` as a list (not
`null`). The judge compares the method's answer with the gold semantically, so `answer` can be a short phrase.

Loading stops with an error if a question has no `checkpoint_visit`, names a visit that is not in
`dialogues.jsonl`, or has a `checkpoint_date` different from that visit's date, or if a patient has no questions.

### Axes and answer types

`axis` and `answer_type` are free strings: the code only groups results by them. The labels used in the paper's
eight axes (and in the toy data) are:

| `axis` | paper axis |
|---|---|
| `1_long_horizon` | Long-Horizon Recall |
| `2_state_change` | Clinical State Updating |
| `3_drug_safety` | Safety Constraints |
| `4_entity_scoping` | Entity Attribution |
| `5_abstention` | Abstention |
| `6_trend_direction`, `6_lowest_value_and_date` | Longitudinal Trajectory Tracking |
| `7_cross_dept_synthesis` | Cross-Department Integration |
| `8_implicit_temporal_state` | Temporal Validity Inference |

`answer_type` values in the toy data are `open_exact`, `open_current`, `open_or_tf`, `multiple_choice` and `abstain`.
For an abstention question, write the expected abstention as the `answer` (e.g. that the record does not say).

## Example

`dialogues.jsonl` (one line, wrapped here):

```json
{"visit_number": 1, "date": "2041-03-04", "department": "Endocrinology", "session_id": "v1",
 "turns": [{"speaker": "Doctor", "text": "How have you been feeling?"},
           {"speaker": "Patient", "text": "Mostly fine, but I am thirsty all the time."}]}
```

`questions.jsonl`:

```json
{"qid": "T01/axis2/001", "axis": "2_state_change", "answer_type": "open_current",
 "question": "What is the patient's current metformin dose?", "options": null,
 "answer": "1000 mg twice daily", "checkpoint_visit": 3, "checkpoint_date": "2041-09-15",
 "evidence_visits": [1, 2], "grounding": "record"}
```

## Registering patients

`code/memebench/configs/patients.yaml` registers patients in two ways (paths relative to `code/`):

```yaml
patient_globs:
  - ../data/toy/*            # every matching directory with a questions.jsonl, named after the directory
patients:                    # or explicit entries
  - name: mine01
    patient_id: mine01
    dir: /path/to/mine01
```

Check what was registered with `python -m memebench.run_eval --list-patients`.

Annotations that a construction pipeline may produce, such as event or evidence chains, `meta` fields or per-turn
`covers`, are not needed: the evaluation reads only the fields listed above.
