# Prompts

The prompts set by the benchmark's evaluation code in `code/`: one file per method or evaluation prompt, with the
text of each message of its calls; the prompts of the memory engines are listed by file in the method pages.
Each file lists the fields filled in at run time, shown in braces; everything else in a block is sent as written,
including other braces and angle brackets. Blocks titled `template` are format strings that the code fills and are not
sent to a model. No patient data is included. Paths are relative to `code/`.

## Evaluation (`evaluation/`)

| file | use | code |
|---|---|---|
| `answer.md` | answering from a method's MEMORY block | `memebench/prompts.py`, `memebench/memory_runner.py` |
| `answer_in_method.md` | question text for methods that answer with their own agent | `memebench/prompts.py` |
| `judge.md` | LLM judge | `memebench/prompts.py`, `memebench/judges.py` |
| `memorize.md` | wrapper of each visit for methods whose memory is built by an LLM | `memebench/prompts.py`, `memebench/memory_runner.py` |

## Methods (`methods/`)

One file for each method with prompts set by the benchmark (with the engine prompt files it uses); `other_methods.md`
covers the methods without such prompts.

## Message added before the last retry

The JSON client (`code/memebench/llm_client.py::ChatClient`) retries a call that fails; before the last retry it
appends this user message to the conversation:

````text
Your previous reply was not valid JSON. Reply with ONLY a single valid JSON object, no prose, no code fences.
````
