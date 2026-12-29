# Memory methods

This repository implements the long-context baseline and ten of the memory systems evaluated in the paper. MedCache,
also evaluated in the paper, is available at [unachanht/medcache](https://github.com/unachanht/medcache) and is not
part of this repository. All methods here share one runner
(`code/memebench/memory_runner.py`): visits are fed to a method one at a time, in chronological order, and each
question is asked when the stream reaches its checkpoint visit. A method either returns a MEMORY block that the
runner answers from with the common answering prompt, or answers with its own agent. Method parameters are in
`code/memebench/configs/methods.yaml` (`methods.memos.yaml` for MemOS) and the models in
`code/memebench/configs/backbone.yaml`.

| method | display name | engine | source | answers |
|---|---|---|---|---|
| long_context | Long Context | none (most recent visits within the token budget) | this repository | runner |
| bm25_rag | BM25 RAG | rank_bm25 | this repository | runner |
| dense_rag | Dense RAG | FAISS inner-product index | this repository | runner |
| hipporag | HippoRAG 2 | HippoRAG 2 | [OSU-NLP-Group/HippoRAG](https://github.com/OSU-NLP-Group/HippoRAG) @ `e37fba2` | HippoRAG reader |
| remem | REMem | REMem, agentic variant (REMem-I) | [intuit-ai-research/REMem](https://github.com/intuit-ai-research/REMem) @ `d87840b` | REMem agent |
| amem | A-MEM | A-MEM | [WujiangXu/A-mem](https://github.com/WujiangXu/A-mem) @ `0c8039f` | runner |
| letta | Letta | Letta (MemGPT) | [letta-ai/letta](https://github.com/letta-ai/letta) @ 780d004 | Letta agent |
| mirix | MIRIX | MIRIX | [Mirix-AI/MIRIX](https://github.com/Mirix-AI/MIRIX) @ `5ff2966` (mirix 0.1.0) | MIRIX chat agent |
| lightmem | LightMem | LightMem | [zjunlp/LightMem](https://github.com/zjunlp/LightMem) @ `b11eccd` | runner |
| mem0 | Mem0 | Mem0 | [mem0ai/mem0](https://github.com/mem0ai/mem0) v0.1.87 @ `b480c71` (pip `mem0ai==0.1.87`) | runner |
| memos | MemOS | MemOS text memory | [MemTensor/MemOS](https://github.com/MemTensor/MemOS) v2.0.11 @ `27c9e71` | runner |

Mem0 is installed with pip; the other engines are imported from `code/vendor/`, where they are downloaded at the
commits above by `code/vendor/fetch_engines.sh`, which applies the patches in `code/vendor/patches/` (see
THIRD_PARTY_NOTICES.md).

## Common protocol

- Memory is updated with every visit, before any later question, and nothing after a question's checkpoint can
  enter memory.
- Visits are rendered as `=== Visit v{n} · {date} · {department} ===` followed by `Speaker: text` lines.
- The runner wraps each visit in the memorize template (`prompts/evaluation/memorize.md`) for the eight methods whose
  memory is built by an LLM. remem, amem, letta, mirix and mem0 receive the wrapped text (remem with a `Date:` line
  in front); hipporag indexes each visit as one passage starting at its visit header, and the memorize-template
  sentence once as a standalone passage; lightmem passes only the `Patient:`/`Doctor:` turns, stamped with the visit
  date; memos builds its messages from the visit's turns (`Speaker (Department): text`, dated) and does not read the
  wrapped text. long_context, bm25_rag and dense_rag index the plain
  visit.
- Methods that answer with their own agent receive the question as `ANSWER_NOCTX` (`ANSWER_NOCTX_NOJSON` for REMem;
  see `prompts/evaluation/answer_in_method.md`).
- Each (method, patient) run uses its own working directory and store, created fresh; `--resume` continues a run (not
  for memos) only with the settings it started with.

## Methods

**long_context.** Keeps every visit and, per question, passes the most recent visits that fit
`max_context_tokens` (counted with the tokenizer set as `answer.tokenizer` in `backbone.yaml`), dropping the oldest
first.

**bm25_rag / dense_rag.** Each visit is chunked on its own: bm25_rag uses 512-token chunks and dense_rag 4,096-token
chunks; continuation chunks repeat the visit header. BM25 runs over nltk word tokens; dense retrieval runs over the
configured embeddings in a FAISS inner-product index, updated incrementally at each visit. The top `top_k` chunks
form the MEMORY block.

**hipporag.** Visits accumulate as passages; at the first question after new visits, HippoRAG indexes them (OpenIE,
embeddings, fact and synonymy edges). HippoRAG retrieves and its reader answers.

**remem.** At each checkpoint REMem is rebuilt from the cached gist and fact extractions of all visits so far.
Questions go through `rag_for_qa`: a prompted agent chooses among semantic, lexical, gist and entity retrieval for up
to `agent_max_steps` turns and answers. Each patient gets its own working directory and OpenIE cache.

**amem.** A-MEM's `RobustAgenticMemorySystem` (`memory_layer_robust.py`) with the evaluation's LLM and embedding
clients. Each visit is one note (split only if it is longer than `chunk_tokens`) stamped with the visit date, with
memory evolution. Retrieval: keyword generation, then the top `retrieve_num` notes and the notes they link to.

**letta.** Each visit is sent to a Letta agent as one message (split only if it is longer than `chunk_tokens`); the
agent manages core, recall and archival memory with its own tools and answers the question itself. After each answer
the agent is returned to its state before the question: the question's messages are deleted from its message store
and any memory edit made while answering is undone, including the system message, so no question can reach a later
one through recall memory. The system prompt is the Letta 0.7.0 MemGPT prompt
(`code/memebench/methods/data/letta_memgpt_chat_0.7.0.txt`). The context window is `context_window` in `methods.yaml`
(the variable `answer_model_max_context_tokens`).

**mirix.** Visits (cut to `max_input_tokens`, then split only if longer than `chunk_tokens`) go to MIRIX's meta
agent, which routes them to the memory managers listed in `memory_types`: core, episodic, semantic, resource and
knowledge vault. The procedural-memory manager is disabled. With `answer_agent: true`, each question is answered by a
fresh MIRIX chat agent that loads memories into its system prompt, may call its memory-search tools for up to
`answer_max_steps` steps and replies through `send_message`. Adapter: episodic memories carry the visit date, and
knowledge-vault entries are shown with caption and value.

**lightmem.** Dialogue turns are added one at a time (topic segmentation, then LLM extraction of memory entries);
retrieval returns the top `retrieve_num` entries. Adapter: speaker markers `Patient:`/`Doctor:`, English sentence
boundaries, entry timestamps from the visit date. With `offline_consolidate: true`, LightMem's sleep-time update
runs at each checkpoint.

**mem0.** Per visit (split only if it is longer than `chunk_tokens`), facts are extracted, related memories are
retrieved, and one ADD / UPDATE / DELETE / NONE operation is decided per fact and applied to Qdrant. Retrieval is
embedding top-k. Adapter: the fact-extraction prompt is Mem0's default prompt with a health section added by the
benchmark (`prompts/methods/mem0.md`), passed as the engine's custom prompt; each memory carries its visit number and
date.

**memos.** MemOS v2.0.11 text memory: the SimpleStruct chat reader extracts typed memories into the tree store (Neo4j
graph, Qdrant vectors), retrieval follows MemOS's scoped search with reranking, and working memory is selected by
MemOS's scheduler, synchronously, and cleared between questions. Model outputs are validated; an invalid
working-memory output is requested again with the validation error (`prompts/methods/memos.md`). The backing
services are started with `code/services/memos_services.py` (Neo4j 5.26.12, Qdrant 1.16.3,
BAAI/bge-reranker-v2-m3).

## Parameters

Models are set in `backbone.yaml` (see [EVALUATION.md](EVALUATION.md), Models). Answering uses temperature 0.3 and at
most 10,000 output tokens (`answer_temperature`, `answer_max_tokens`). hipporag, remem, letta and mirix answer inside
the method with their own `temperature` and `max_tokens`, set to the same values. `answer_temperature: null` sends
no temperature, for models that accept only their default.

Settings that several methods share are variables defined once at the top of `methods.yaml` (`methods.memos.yaml` for
memos), and every method refers to them by name; the shared variables are described by a comment in those files.
Values written `<...>` must be set before a method that uses them runs.
