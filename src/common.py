"""Shared helpers: loading/cleaning docs, section splitting, and Ollama calls."""
import pathlib
import re

import requests

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS = ROOT / "data" / "docs"
OLLAMA = "http://localhost:11434"
LLM_MODEL = "qwen3:8b"
EMBED_MODEL = "nomic-embed-text"


# ---------- documents ----------
def clean(text: str) -> str:
    """Remove FastAPI-docs markup that is noise for retrieval."""
    text = re.sub(r"\{\*.*?\*\}", "", text, flags=re.S)           # code-include placeholders
    text = re.sub(r"\s*\{ #[\w\-]+ \}", "", text)                  # heading anchors
    text = re.sub(r"^///.*$", "", text, flags=re.M)                # admonition fences (/// tip)
    text = re.sub(r"<[^>]+>", "", text)                            # inline html tags
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pages() -> dict[str, str]:
    """Return {page_path: cleaned_text}, e.g. 'tutorial/path-params.md'."""
    pages = {}
    for p in sorted(DOCS.rglob("*.md")):
        pages[str(p.relative_to(DOCS))] = clean(p.read_text(encoding="utf-8"))
    return pages


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split a page into (heading, body) sections on '#', '##', '###' headings."""
    parts = re.split(r"^(#{1,3} .+)$", text, flags=re.M)
    sections, heading = [], ""
    if parts[0].strip():
        sections.append(("", parts[0].strip()))
    for i in range(1, len(parts), 2):
        heading = parts[i].lstrip("# ").strip()
        body = parts[i + 1].strip() if i + 1 < len(parts) else ""
        sections.append((heading, body))
    return sections


# ---------- ollama ----------
def chat(prompt: str, temperature: float = 0.2) -> str:
    r = requests.post(
        f"{OLLAMA}/api/chat",
        json={
            "model": LLM_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "think": False,
            "options": {"temperature": temperature},
        },
        timeout=300,
    )
    r.raise_for_status()
    return r.json()["message"]["content"].strip()


def embed(texts: list[str], prefix: str = "") -> list[list[float]]:
    """Embed texts with nomic-embed-text. prefix: 'search_document: ' or 'search_query: '."""
    r = requests.post(
        f"{OLLAMA}/api/embed",
        json={"model": EMBED_MODEL, "input": [prefix + t for t in texts]},
        timeout=300,
    )
    r.raise_for_status()
    return r.json()["embeddings"]
