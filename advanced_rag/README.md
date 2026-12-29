# Advanced RAG (Part 2)

Coming next — each stage will be added here and evaluated on the same 58-question set in `results/eval_questions.json`:

1. **Stage 1 — Better chunking:** chunk size/overlap experiments and heading-aware splitting
2. **Stage 2 — Hybrid search:** BM25 (`rank_bm25`) + vector search merged with Reciprocal Rank Fusion (RRF)
3. **Stage 3 — Query expansion (HyDE):** hypothetical document embeddings
4. **Stage 4 — Reranking:** cross-encoder reranking of the top 20 candidates down to 5
