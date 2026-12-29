# rag-retrieval-lab

A hands-on experiment: **does "advanced" RAG actually retrieve better than naive RAG?** Measured, not guessed.

Everything runs locally and for free: [Ollama](https://ollama.com) for models, [Chroma](https://www.trychroma.com) as the vector database.

## Status
| Part | What | Status |
|---|---|---|
| 1 | Setup, data, evaluation set, naive RAG baseline | Done |
| 2 | Advanced RAG: better chunking, hybrid search (BM25), HyDE, reranking | Planned |

## Baseline result (Part 1)
Corpus: 87 pages of the FastAPI docs, 1,013 chunks (500 characters, 50 overlap). Evaluation: 58 questions, each with a known source page.

| Pipeline | Hit rate@5 | MRR@5 |
|---|---|---|
| Naive RAG | 0.879 (51/58) | 0.804 |

## How to run
Prerequisites: Python 3.12, [Ollama](https://ollama.com) running, with these models pulled:
```bash
ollama pull nomic-embed-text
ollama pull qwen3:8b
```

Setup:
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run, in order:
```bash
python common/download_data.py                 # 1. download the FastAPI docs
python common/make_eval_questions.py 30        # 2. draft eval questions (then review results/eval_questions.json)
python naive_rag/naive_rag.py                  # 3. build the index and score naive RAG
python naive_rag/naive_rag.py --ask "your question"   # optional: see retrieval + an answer
```

## Layout
```
common/
  download_data.py        fetch the docs
  common.py               loading, cleaning, Ollama helpers
  make_eval_questions.py  LLM-drafted evaluation questions
  metrics.py              hit rate@k and MRR
naive_rag/
  naive_rag.py            Part 1 / Stage 0: naive RAG baseline
advanced_rag/
  README.md               Part 2 / Stages 1-4 (coming next)
results/
  eval_questions.json     reviewed evaluation set (shared)
  stage0_naive.json       baseline scores and misses
```

## Credits and licensing
- Documentation corpus: the [FastAPI](https://github.com/fastapi/fastapi) docs (MIT license). The docs are downloaded at run time and not stored in this repo.
- Concepts were learned from the Udemy course "Retrieval Augmented Generation" and its reference repo by pdichone (https://github.com/pdichone/advanced-rag-techniques). That repo has no license, so no code from it is used here. All code in this repository was written from scratch.
