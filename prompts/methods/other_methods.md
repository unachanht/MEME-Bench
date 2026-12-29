# Other methods

Apart from the memorize template and the answering prompts linked in each section, the benchmark sets
no prompt for these methods; those that call an LLM use their engine's prompts.

## Long Context

No LLM during memory construction. Answered by the runner with [evaluation/answer.md](../evaluation/answer.md); the
method supplies the MEMORY block.

## BM25 RAG

No LLM during memory construction. Answered by the runner with [evaluation/answer.md](../evaluation/answer.md); the
method supplies the MEMORY block.

## Dense RAG

No LLM during memory construction; embeddings only. Answered by the runner with
[evaluation/answer.md](../evaluation/answer.md); the method supplies the MEMORY block.

## HippoRAG 2

Each visit is indexed as one passage starting at its visit header; the memorize-template sentence is indexed once as a
standalone passage. Answers with HippoRAG's own reader; the question it receives is `ANSWER_NOCTX`
([evaluation/answer_in_method.md](../evaluation/answer_in_method.md)).

### Engine prompts

- `vendor/HippoRAG/src/hipporag/prompts/templates/ner.py` (OpenIE named entities)
- `vendor/HippoRAG/src/hipporag/prompts/templates/triple_extraction.py` (OpenIE triples)
- `vendor/HippoRAG/src/hipporag/prompts/templates/ner_query.py` (query entities)
- `vendor/HippoRAG/src/hipporag/prompts/templates/rag_qa_musique.py` (reader)
- `vendor/HippoRAG/src/hipporag/prompts/filter_default_prompt.py` (fact reranking filter)

## REMem

Each visit is passed to the engine wrapped in the [memorize template](../evaluation/memorize.md). A `Date:` line
precedes each visit. Answers with REMem's agent; the question it receives is `ANSWER_NOCTX_NOJSON`
([evaluation/answer_in_method.md](../evaluation/answer_in_method.md)).

### Engine prompts

- `vendor/REMem/src/remem/prompts/templates/episodic_gist_extraction_locomo.py` (gist extraction)
- `vendor/REMem/src/remem/prompts/templates/episodic_fact_extraction_locomo.py` (fact extraction)
- `vendor/REMem/src/remem/prompts/templates/rag_qa_unified.py` (reader)
- `vendor/REMem/src/remem/agent/` (tool-selection agent prompts)

## LightMem

Each visit's `Patient:`/`Doctor:` turns are added as messages stamped with the visit date; the memorize-template line
and the visit header are not passed. Answered by the runner with [evaluation/answer.md](../evaluation/answer.md); the
method supplies the MEMORY block.

### Engine prompts

- `vendor/LightMem/src/lightmem/memory/prompts.py`: EXTRACTION_PROMPTS (flat extraction), METADATA_GENERATE_PROMPT
- `vendor/LightMem/src/lightmem/memory/prompts.py`: UPDATE_PROMPT (sleep-time update, only with
  `offline_consolidate: true`)
