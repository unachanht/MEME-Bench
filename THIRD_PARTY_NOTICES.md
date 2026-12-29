# Third-party software

The memory engines are not redistributed. Mem0 is the mem0ai 0.1.87 package, installed with pip;
`code/vendor/fetch_engines.sh` downloads each of the others at the commit below and applies the patches in
`code/vendor/patches/`. The licenses are in `code/vendor/`; Mem0's comes with the pip package and MemOS's is
downloaded with the engine.

| engine | source | license | license file |
|---|---|---|---|
| HippoRAG 2 | OSU-NLP-Group/HippoRAG @ e37fba2 | MIT | `code/vendor/HippoRAG_LICENSE` |
| REMem | intuit-ai-research/REMem @ d87840b | Apache-2.0 | `code/vendor/REMem_LICENSE` |
| A-MEM | WujiangXu/A-mem @ 0c8039f | MIT | `code/vendor/amem_LICENSE` |
| Letta | letta-ai/letta @ 780d004 | Apache-2.0 | `code/vendor/letta_LICENSE` |
| MIRIX | Mirix-AI/MIRIX @ 5ff2966 | Apache-2.0 | `code/vendor/MIRIX_LICENSE` |
| LightMem | zjunlp/LightMem @ b11eccd | MIT | `code/vendor/LightMem_LICENSE` |
| Mem0 | mem0ai/mem0 v0.1.87 @ b480c71 (pip: mem0ai==0.1.87) | Apache-2.0 | with the installed package |
| MemOS | MemTensor/MemOS v2.0.11 @ 27c9e71 | Apache-2.0 | `code/vendor/memos/LICENSE` (downloaded) |

Parts of `code/memebench/methods/lightmem_agent.py` and `code/memebench/methods/amem_agent.py` are adapted from
LightMem (MIT, Copyright (c) 2025 ZJUNLP) and A-MEM (MIT, Copyright (c) 2025 Wujiang Xu, Zujie Liang, Kai Mei, Hang
Gao, Juntao Tan, Yongfeng Zhang); the license texts are in `code/vendor/`.

The fact-extraction prompt in `code/memebench/methods/mem0_agent.py` is adapted from Mem0's `FACT_RETRIEVAL_PROMPT`
(`mem0/configs/prompts.py` of mem0ai 0.1.87; Apache-2.0, Copyright 2023 Taranjeet Singh).

`code/memebench/methods/data/letta_memgpt_chat_0.7.0.txt` is the Letta 0.7.0 MemGPT system prompt
(`letta/prompts/system/memgpt_chat.txt`), Apache-2.0.

The MemOS backing services downloaded by `code/services/memos_services.py` (Java 21 Corretto, Neo4j Community
5.26.12, Qdrant 1.16.3, BAAI/bge-reranker-v2-m3) are fetched from their publishers and are not redistributed.
