# MIRIX

Each visit is passed to the engine wrapped in the [memorize template](../evaluation/memorize.md). With
`answer_agent: true`, answers with its own agent; the question it receives is `ANSWER_NOCTX`
([evaluation/answer_in_method.md](../evaluation/answer_in_method.md)).

## Prompts set by the benchmark

### Persona memory block (`memebench/methods/mirix_agent.py`)

````text
I am an assistant helping with medical QA while preserving long-term memory.
````

### Human memory block (`memebench/methods/mirix_agent.py`)

````text
The user is a patient in a longitudinal medical dialogue setting.
````

## Engine prompts

- `vendor/MIRIX/mirix/prompts/system/base/meta_memory_agent.txt` (routing)
- `vendor/MIRIX/mirix/prompts/system/base/{core,episodic,semantic,resource,knowledge_vault}_memory_agent.txt` (memory
  managers; `procedural_memory_agent.txt` is not used)
- `vendor/MIRIX/mirix/prompts/system/base/chat_agent.txt` (answering agent)
