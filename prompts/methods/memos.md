# MemOS

Each visit is passed as messages built from its turns (`Speaker (Department): text`, dated;
`memebench/methods/memos_adapters.py::structured_messages`); the memorize-template text is not used. Answered by the
runner with [evaluation/answer.md](../evaluation/answer.md); the method supplies the MEMORY block.

## Prompts set by the benchmark

### Working-memory retry after an output that fails validation (`memebench/methods/memos_working.py`)

````text
The previous response failed validation for this same {stage} task: {str(failure)[:300]}. Regenerate the answer using the original query and candidates above. Preserve their original indices. Required schema: {schema}. Return one complete valid JSON value only, with no Markdown or prose outside JSON. Escape all string contents correctly. Keep any reasoning field concise so the complete JSON fits the output limit. Do not repeat candidate indices or replace the task with a fallback.
````

Sent in a repeat of the original request, as a further user message after the invalid response. `{stage}` names the
working-memory step, `{str(failure)[:300]}` is the validation error (at most 300 characters) and `{schema}` the
expected output.

## Engine prompts

- `vendor/memos/src/memos/templates/mem_reader_prompts.py` (chat reader: memory extraction)
- `vendor/memos/src/memos/templates/mem_scheduler_prompts.py` (working-memory selection)
