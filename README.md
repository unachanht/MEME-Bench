# MEME-Bench: Evaluating and Understanding Agent Memory Systems for Chronic Care

This repository holds the evaluation code of MEME-Bench (**ME**mory systems in chronic **ME**dicine bench), a clinically grounded benchmark for evaluating agent memory systems in chronic care. It contains the evaluation runner, the LLM judge, the long-context and retrieval baselines, and the adapters of the memory systems evaluated in the paper.

## About the benchmark

MEME-Bench contains histories for 23 synthetic patients, with a total of 15,049 visits and approximately 296,000 dialogue turns. Individual histories contain roughly 400–1,700 visits across an average of 29.6 departments and span a median of 14.7 years. The longitudinal progression of the synthetic histories is guided by real chronic-care records from a partner hospital, used under institutional ethics approval and after de-identification; clinical values are synthesized under the guidance of publicly available clinical guidelines. Each visit is rendered as one simulated doctor-patient dialogue.

The 1,646 questions span eight capability axes: Long-Horizon Recall, Clinical State Updating, Safety Constraints, Entity Attribution, Abstention, Longitudinal Trajectory Tracking, Cross-Department Integration and Temporal Validity Inference. Memory systems ingest each history visit by visit, and each question is asked at a checkpoint visit, using only the history observed up to that visit.

See the paper for the construction pipeline, the dataset statistics and the results.

## Data and benchmark construction

The benchmark data and the benchmark construction code are currently not publicly available because of IRB restrictions. We are actively discussing possible options.

To let you run and test this code, `data/toy/` holds two small, entirely fictional patients (T01 and T02): every visit, dialogue, question and answer in them was written by hand for this repository. They have the same format and fields that the evaluation code reads. [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md) describes each input file; data that you build in this format can be evaluated with this code in the same way.

## Methods

| method | name in the paper | source |
|---|---|---|
| `long_context` | Long Context | this repository |
| `bm25_rag` | BM25 | this repository |
| `dense_rag` | Dense RAG | this repository |
| `hipporag` | HippoRAG 2 | adapter here; engine [OSU-NLP-Group/HippoRAG](https://github.com/OSU-NLP-Group/HippoRAG) |
| `remem` | REMem | adapter here; engine [intuit-ai-research/REMem](https://github.com/intuit-ai-research/REMem) |
| `amem` | A-Mem | adapter here; engine [WujiangXu/A-mem](https://github.com/WujiangXu/A-mem) |
| `letta` | Letta | adapter here; engine [letta-ai/letta](https://github.com/letta-ai/letta) |
| `mirix` | MIRIX | adapter here; engine [Mirix-AI/MIRIX](https://github.com/Mirix-AI/MIRIX) |
| `lightmem` | LightMem | adapter here; engine [zjunlp/LightMem](https://github.com/zjunlp/LightMem) |
| `mem0` | Mem0 | adapter here; engine [mem0ai/mem0](https://github.com/mem0ai/mem0) (pip `mem0ai==0.1.87`) |
| `memos` | MemOS | adapter here; engine [MemTensor/MemOS](https://github.com/MemTensor/MemOS) |

MedCache, also evaluated in the paper, is available at
[https://github.com/unachanht/medcache](https://github.com/unachanht/medcache).

The engines are not redistributed: `code/vendor/fetch_engines.sh` downloads each at a pinned commit and applies the
patches in `code/vendor/patches/`. See [docs/METHODS.md](docs/METHODS.md) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Contents

```
code/
  memebench/      evaluation runner, judge, method adapters, configs   -> docs/EVALUATION.md, docs/METHODS.md
  vendor/         licenses, patches and the download script of the engines
  services/       backing services for MemOS
  requirements/   pinned environments
data/toy/         two fictional toy patients                            -> docs/DATA_FORMAT.md
docs/             DATA_FORMAT.md, EVALUATION.md, METHODS.md
prompts/          the evaluation prompts and the prompts the benchmark sets for each method
```

## Quick start

```bash
cd code
# set up the environment as in docs/EVALUATION.md (Environment)
export OPENAI_API_KEY=...
# 1. set every <...> value in memebench/configs/backbone.yaml (models, endpoints, tokenizers, embedding dimension)
# 2. set the <...> values at the top of memebench/configs/methods.yaml that the chosen method uses
python -m memebench.run_eval --list-patients                     # T01, T02 (the toy patients)
python -m memebench.run_eval --method bm25_rag --patient T01
```

The model, endpoint, tokenizer and embedding settings in `backbone.yaml` and the `<...>` values in `methods.yaml` are left for you to choose. The method hyperparameters reported in Appendix A.7 of the paper are filled in and marked `paper setting (A.7)`. Results are written to `code/outputs/<method>_<answer_model>/<patient>/`; see [docs/EVALUATION.md](docs/EVALUATION.md). To evaluate your own data, point `memebench/configs/patients.yaml` at it.

## License

The code in this repository is released under the Apache License 2.0 ([LICENSE](LICENSE)). The third-party memory engines keep their own licenses ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
