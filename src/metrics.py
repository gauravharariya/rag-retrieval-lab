"""Step 3b: retrieval metrics.

A retriever is any function: question (str) -> ranked list of source_page strings
(one per retrieved chunk, best first). Duplicates are allowed.
"""
import json
import time
from typing import Callable

from common import ROOT


def load_questions() -> list[dict]:
    path = ROOT / "results" / "eval_questions.json"
    return [q for q in json.loads(path.read_text(encoding="utf-8")) if q.get("keep", True)]


def hit_at_k(ranked_pages: list[str], correct: str, k: int = 5) -> int:
    return int(correct in ranked_pages[:k])


def reciprocal_rank(ranked_pages: list[str], correct: str, k: int = 5) -> float:
    for rank, page in enumerate(ranked_pages[:k], 1):
        if page == correct:
            return 1.0 / rank
    return 0.0


def evaluate(retriever: Callable[[str], list[str]], k: int = 5) -> dict:
    qs = load_questions()
    hits, rrs, misses = [], [], []
    t0 = time.time()
    for q in qs:
        pages = retriever(q["question"])
        h = hit_at_k(pages, q["source_page"], k)
        hits.append(h)
        rrs.append(reciprocal_rank(pages, q["source_page"], k))
        if not h:
            misses.append({"id": q["id"], "question": q["question"],
                           "expected": q["source_page"], "got": pages[:k]})
    return {
        "n_questions": len(qs),
        f"hit_rate@{k}": sum(hits) / len(qs),
        f"mrr@{k}": sum(rrs) / len(qs),
        "avg_latency_s": (time.time() - t0) / len(qs),
        "misses": misses,
    }
