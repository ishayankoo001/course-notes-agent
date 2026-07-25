"""
evals/generate_dataset.py

Step 1 of Mon Jul 6 (Week 2 — eval dataset): generate CANDIDATE questions
from the actual chunk content. Because each question is generated from a
known source chunk, expected_chunk_ids fills itself in — no manual lookup
needed for lookup/synthesis questions.

Out-of-scope questions are hand-written below, not generated — writing
three "must refuse" questions by hand takes two minutes and doesn't
justify an API call.

THIS SCRIPT PRODUCES CANDIDATES ONLY. Step 3 is mandatory and happens
after this runs: open evals/dataset.jsonl, read every line, delete duds
(front-matter chunks will produce junk questions — that's expected, not
a bug), and fix expected_chunk_ids where a question actually needs more
context than its source chunk alone. The dataset isn't done until that
pass happens.
"""

import json
import random
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from app.db import get_conn

load_dotenv()
client = OpenAI()

MODEL = "gpt-5-mini"
BATCH_SIZE = 5                       # chunks per API call
N_SYNTHESIS_PAIRS = 8                # adjacent-chunk pairs to attempt
OUTPUT_PATH = Path("evals/dataset.jsonl")

# Hand-written — fast, no reason to burn an API call generating these.
OUT_OF_SCOPE_QUESTIONS = [
    {
        "question": "Who won the 2022 FIFA World Cup?",
        "expected_answer": "I can't find this in the notes.",
        "expected_chunk_ids": [],
        "type": "out_of_scope",
    },
    {
        "question": "What is the capital of France?",
        "expected_answer": "I can't find this in the notes.",
        "expected_chunk_ids": [],
        "type": "out_of_scope",
    },
    {
        "question": "Explain the plot of Hamlet.",
        "expected_answer": "I can't find this in the notes.",
        "expected_chunk_ids": [],
        "type": "out_of_scope",
    },
]


def fetch_chunks() -> list[dict]:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id, content FROM chunks ORDER BY id")
            rows = cur.fetchall()
    return [{"chunk_id": r[0], "content": r[1]} for r in rows]


def generate_lookup_questions(chunks: list[dict]) -> list[dict]:
    """One API call per batch of chunks. Each item in the response is
    tagged with its source chunk_id explicitly — never trust positional
    alignment from a batched LLM response (same lesson as embed_texts
    sorting by .index instead of trusting response order)."""
    results = []

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]

        passages = "\n\n".join(
            f'Chunk {c["chunk_id"]}:\n"""{c["content"]}"""'
            for c in batch
        )

        prompt = (
            "Below are passages from a Calculus 2 course's notes, each "
            "labeled with its chunk ID. For EACH passage, write 1-2 "
            "questions a student would ask that this passage directly "
            "answers, plus a concise expected answer grounded ONLY in "
            "that passage. Skip a passage entirely if it's front matter, "
            "a table-of-contents fragment, or otherwise has no real "
            "question to ask (e.g. just page numbers / section headers "
            "with no actual content).\n\n"
            "Return JSON only, no prose, in this exact shape:\n"
            '{"items": [{"chunk_id": <int>, "question": "...", '
            '"expected_answer": "...", "question_type": "lookup"}]}\n\n'
            f"{passages}"
        )

        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )

        parsed = json.loads(response.choices[0].message.content)
        items = parsed.get("items", [])

        for item in items:
            results.append({
                "question": item["question"],
                "expected_answer": item["expected_answer"],
                "expected_chunk_ids": [item["chunk_id"]],
                "type": "lookup",
            })

        print(f"  batch {start}-{start + len(batch)}: {len(items)} candidate questions")

    return results


def generate_synthesis_questions(chunks: list[dict], n_pairs: int = N_SYNTHESIS_PAIRS) -> list[dict]:
    """Pair ADJACENT chunks (by id) rather than random ones — in a small
    corpus, neighboring chunks are far more likely to be topically
    related than two random ones, so synthesis questions actually make
    sense across the pair."""
    results = []
    sorted_chunks = sorted(chunks, key=lambda c: c["chunk_id"])
    pairs = list(zip(sorted_chunks, sorted_chunks[1:]))
    sample = random.sample(pairs, min(n_pairs, len(pairs)))

    for c1, c2 in sample:
        prompt = (
            "Below are two consecutive passages from Calculus 2 notes. "
            "Write ONE question that genuinely requires BOTH passages to "
            "answer well (not answerable from either alone), plus a "
            "concise expected answer. If these two passages don't "
            "actually connect into a sensible synthesis question, return "
            '{"skip": true} instead of forcing one.\n\n'
            f'Chunk {c1["chunk_id"]}:\n"""{c1["content"]}"""\n\n'
            f'Chunk {c2["chunk_id"]}:\n"""{c2["content"]}"""\n\n'
            "Return JSON only: "
            '{"question": "...", "expected_answer": "...", "skip": false}'
        )

        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )

        parsed = json.loads(response.choices[0].message.content)

        if parsed.get("skip"):
            continue

        results.append({
            "question": parsed["question"],
            "expected_answer": parsed["expected_answer"],
            "expected_chunk_ids": [c1["chunk_id"], c2["chunk_id"]],
            "type": "synthesis",
        })

    return results


def main():
    chunks = fetch_chunks()
    print(f"Pulled {len(chunks)} chunks from the DB.")

    print("Generating lookup questions...")
    lookup = generate_lookup_questions(chunks)

    print("Generating synthesis questions...")
    synthesis = generate_synthesis_questions(chunks)

    out_of_scope = OUT_OF_SCOPE_QUESTIONS

    all_items = lookup + synthesis + out_of_scope
    random.shuffle(all_items)

    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        for i, item in enumerate(all_items, start=1):
            item = {"id": f"q{i:03d}", **item}
            f.write(json.dumps(item) + "\n")

    print(f"\nWrote {len(all_items)} candidate questions to {OUTPUT_PATH}")
    print(f"  lookup: {len(lookup)}  synthesis: {len(synthesis)}  out_of_scope: {len(out_of_scope)}")
    print("\nNEXT (mandatory, not optional): open the file, read every line,")
    print("delete duds, fix expected_chunk_ids where needed. Target 30-50")
    print("lines after your pass, not before it.")


if __name__ == "__main__":
    main()
