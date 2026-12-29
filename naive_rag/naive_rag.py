"""Step 4 / Stage 0: NAIVE RAG baseline.

Indexing (once):  load pages -> fixed-size chunks -> embed (nomic) -> store in Chroma
Query (each q):   embed question -> top-k nearest chunks -> (optionally) LLM answer

Usage:
    python naive_rag/naive_rag.py                 # index if needed, then evaluate
    python naive_rag/naive_rag.py --reindex       # rebuild the Chroma collection
    python naive_rag/naive_rag.py --ask "How do I declare a path parameter?"
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "common"))

import chromadb
from tqdm import tqdm

from common import ROOT, chat, embed, load_pages
from metrics import evaluate

CHUNK_SIZE = 500      # characters
CHUNK_OVERLAP = 50    # characters shared between neighbouring chunks
TOP_K = 5
COLLECTION = f"naive_{CHUNK_SIZE}_{CHUNK_OVERLAP}"
BATCH = 64

client = chromadb.PersistentClient(path=str(ROOT / "chroma_db"))


# ---------- chunking ----------
def chunk_fixed(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Naive chunking: slide a fixed-size window over the text, ignoring structure."""
    step = size - overlap
    chunks = [text[i:i + size] for i in range(0, len(text), step)]
    return [c for c in chunks if len(c.strip()) >= 50]   # skip tiny tail chunks


# ---------- indexing ----------
def build_index(reindex: bool = False):
    existing = [c.name for c in client.list_collections()]
    if COLLECTION in existing:
        if not reindex:
            return client.get_collection(COLLECTION)
        client.delete_collection(COLLECTION)

    col = client.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}})

    ids, docs, metas = [], [], []
    for page, text in load_pages().items():
        for i, chunk in enumerate(chunk_fixed(text)):
            ids.append(f"{page}::{i}")
            docs.append(chunk)
            metas.append({"page": page, "chunk": i})
    print(f"{len(docs)} chunks from {len(set(m['page'] for m in metas))} pages; embedding...")

    for s in tqdm(range(0, len(docs), BATCH)):
        e = slice(s, s + BATCH)
        vectors = embed(docs[e], prefix="search_document: ")
        col.add(ids=ids[e], documents=docs[e], metadatas=metas[e], embeddings=vectors)
    return col


# ---------- query ----------
def retrieve(col, question: str, k: int = TOP_K) -> dict:
    qvec = embed([question], prefix="search_query: ")
    return col.query(query_embeddings=qvec, n_results=k)


def answer(col, question: str) -> str:
    res = retrieve(col, question)
    context = "\n\n---\n\n".join(res["documents"][0])
    prompt = (
        "Answer the question using ONLY the documentation excerpts below. "
        "If the answer is not in them, say you don't know.\n\n"
        f"Excerpts:\n{context}\n\nQuestion: {question}\nAnswer:"
    )
    return chat(prompt)


# ---------- main ----------
def main() -> None:
    col = build_index(reindex="--reindex" in sys.argv)
    print(f"Collection '{COLLECTION}' has {col.count()} chunks")

    if "--ask" in sys.argv:
        q = sys.argv[sys.argv.index("--ask") + 1]
        res = retrieve(col, q)
        print("\nRetrieved from:")
        for m in res["metadatas"][0]:
            print("  -", m["page"])
        print("\nAnswer:\n", answer(col, q))
        return

    def retriever(question: str) -> list[str]:
        return [m["page"] for m in retrieve(col, question)["metadatas"][0]]

    result = evaluate(retriever, k=TOP_K)
    print(f"\nStage 0 (naive, {CHUNK_SIZE}/{CHUNK_OVERLAP}, top-{TOP_K})")
    print(f"  questions : {result['n_questions']}")
    print(f"  hit@{TOP_K}    : {result[f'hit_rate@{TOP_K}']:.3f}")
    print(f"  MRR@{TOP_K}    : {result[f'mrr@{TOP_K}']:.3f}")
    print(f"  latency   : {result['avg_latency_s']:.2f}s per query")
    print(f"\nMisses ({len(result['misses'])}):")
    for m in result["misses"]:
        print(f"  #{m['id']} {m['question']}\n      expected: {m['expected']}\n      got     : {m['got']}")

    out = ROOT / "results" / "stage0_naive.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
