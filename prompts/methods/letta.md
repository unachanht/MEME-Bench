# Letta

Each visit is passed to the engine wrapped in the [memorize template](../evaluation/memorize.md). Answers with its own
agent; the question it receives is `ANSWER_NOCTX`
([evaluation/answer_in_method.md](../evaluation/answer_in_method.md)).

## Prompts set by the benchmark

### Persona memory block (`memebench/methods/letta_agent.py`)

````text
I am an assistant helping with medical QA while preserving long-term memory.
````

### Human memory block (`memebench/methods/letta_agent.py`)

````text
The user is a patient in a longitudinal medical dialogue setting.
````

### Final reply at the step cap (`vendor/letta/agent.py`)

````text
You have reached the maximum number of steps. Call send_message now with your final response.
````

Sent once, as the reason of a Letta heartbeat message, when a chain reaches `max_steps` and would otherwise continue.

## Engine prompts

- `memebench/methods/data/letta_memgpt_chat_0.7.0.txt` (agent system prompt: the Letta 0.7.0 MemGPT prompt)
