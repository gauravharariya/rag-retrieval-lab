"""Step 3a: have qwen3:8b draft eval questions, each tied to a source page.

Picks one random section per page (so questions spread across the corpus), asks the
LLM for one question answerable from that section, and saves
results/eval_questions.json for human review.

Usage:
    python src/make_eval_questions.py [N]        # create a fresh set of N questions (default 30)
    python src/make_eval_questions.py --add N    # APPEND N more questions, keeping the reviewed ones.
                                                 # Prefers pages not used yet, then unused sections.
"""
import json
import random
import sys

from tqdm import tqdm

from common import ROOT, chat, load_pages, split_sections

SEED = 42
MIN_SECTION_CHARS = 500
MAX_SECTION_CHARS = 2500
PATH = ROOT / "results" / "eval_questions.json"

PROMPT = """You are writing a test question for a search system over the FastAPI documentation.

Read the documentation excerpt below and write ONE question that a developer might ask,
which can be answered using this excerpt.

Rules:
- The question must make sense on its own, without seeing the excerpt.
- Do NOT use phrases like "in this section", "according to the text" or "the excerpt".
- Do NOT copy sentences from the excerpt; paraphrase, as a real user would.
- Prefer concrete "how do I..." or "what is..." questions about FastAPI.
- Output only the question, nothing else.

Page: {page}
Section: {heading}

Excerpt:
{body}
"""


def usable_sections(text: str) -> list[tuple[str, str]]:
    return [(h, b) for h, b in split_sections(text)
            if h and MIN_SECTION_CHARS <= len(b) <= MAX_SECTION_CHARS]


def pick_new(n: int, existing: list[dict]) -> list[tuple[str, tuple[str, str]]]:
    """Pick n (page, (heading, body)) pairs, avoiding sections already used."""
    rng = random.Random(SEED + len(existing))
    used_sections = {(q["source_page"], q["source_section"]) for q in existing}
    used_pages = {q["source_page"] for q in existing}

    fresh_pages, reused_pages = [], []
    for page, text in load_pages().items():
        secs = [s for s in usable_sections(text) if (page, s[0]) not in used_sections]
        if not secs:
            continue
        pick = (page, rng.choice(secs))
        (reused_pages if page in used_pages else fresh_pages).append(pick)
    rng.shuffle(fresh_pages)
    rng.shuffle(reused_pages)
    return (fresh_pages + reused_pages)[:n]


def main() -> None:
    add_mode = "--add" in sys.argv
    nums = [a for a in sys.argv[1:] if a.isdigit()]
    n = int(nums[0]) if nums else 30

    existing = json.loads(PATH.read_text(encoding="utf-8")) if add_mode else []
    if add_mode:
        picked = pick_new(n, existing)
    else:
        rng = random.Random(SEED)
        cands = []
        for page, text in load_pages().items():
            secs = usable_sections(text)
            if secs:
                cands.append((page, rng.choice(secs)))
        rng.shuffle(cands)
        picked = cands[:n]

    print(f"Drafting {len(picked)} questions (existing: {len(existing)})")
    next_id = max((q["id"] for q in existing), default=0) + 1
    new = []
    for i, (page, (heading, body)) in enumerate(tqdm(picked), next_id):
        q = chat(PROMPT.format(page=page, heading=heading, body=body), temperature=0.4)
        new.append({
            "id": i,
            "question": q.strip().strip('"'),
            "source_page": page,
            "source_section": heading,
            "keep": True,   # set to false (or edit the question) while reviewing
        })

    PATH.write_text(json.dumps(existing + new, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(existing) + len(new)} questions to {PATH} (new ids {next_id}-{next_id + len(new) - 1})")


if __name__ == "__main__":
    main()
