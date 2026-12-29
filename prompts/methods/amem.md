# A-MEM

Each visit is passed to the engine wrapped in the [memorize template](../evaluation/memorize.md). Answered by the
runner with [evaluation/answer.md](../evaluation/answer.md); the method supplies the MEMORY block.

## Prompts set by the benchmark

### System message of every engine call (`memebench/methods/amem_agent.py`)

````text
Follow the format specified in the prompt exactly. Do not add extra commentary.
````

### Keyword query for retrieval (`memebench/methods/amem_agent.py`)

````text
Given the following question, generate several keywords separated by commas.

Question: {question}

Keywords:
````

`{question}` is the question text, without its options.

## Engine prompts

- `vendor/amem/A-mem/llm_text_parsers.py`: ANALYZE_CONTENT_PROMPT, FOCUSED_KEYWORDS_PROMPT, EVOLUTION_DECISION_PROMPT,
  STRENGTHEN_DETAILS_PROMPT, UPDATE_NEIGHBORS_PROMPT (note construction and memory evolution)
