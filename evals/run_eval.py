"""
evals/run_eval.py — measure the pipeline in two phases.

WHY TWO PHASES: when an answer is wrong there are two possible causes with
opposite fixes. Either the right chunk never reached the model (fix chunking /
embeddings / k / reranking), or it did and the model fumbled it (fix the prompt /
model / context format). Measuring end-to-end only tells you "wrong" and leaves
you guessing which. Phase 1 isolates the retriever so the diagnosis is unambiguous.

  Phase 1 (retrieval)  — one embedding call per question, no generation.
                         Cheap + fast. Run it on every change.
                         Answers: did the right text reach the model?

  Phase 2 (generation) — one generation call per question. Slow + costs money.
                         Run it before a decision, not on every save.
                         Answers: did the model answer when it should, and
                         refuse when it should?

Phase 1's recall is a CEILING on end-to-end quality: evidence that never gets
retrieved can never be used, no matter how good the model is. That's why you fix
retrieval first.

Run:
    python -m evals.run_eval --phase 1
    python -m evals.run_eval --phase 2
    python -m evals.run_eval --phase both
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv

from app.retrieval import retrieve

load_dotenv()

DATASET_PATH = Path(__file__).parent / "dataset.jsonl"

# We retrieve once at the largest k we care about, then compute recall@1 and
# recall@3 by SLICING that same result list. Retrieval is a ranking — the top 1
# is always the first element of the top 5 — so three separate calls at k=1,3,5
# would return prefixes of each other and cost 3x for identical information.
K_VALUES = (1, 3, 5)
MAX_K = max(K_VALUES)


def load_dataset() -> list[dict]:
    with open(DATASET_PATH) as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------------------
# PHASE 1 — retrieval quality
# ---------------------------------------------------------------------------


def recall_at_k(retrieved_ids: list[int], expected_ids: list[int], k: int) -> float:
    """Of the chunks that SHOULD have been found, what fraction appeared in the
    top k?

        recall@k = |top_k ∩ expected| / |expected|

    Why a fraction and not a boolean: your synthesis rows expect TWO chunks.
    Retrieving one of two is genuinely half a success — the model gets half the
    story and writes a confident, incomplete answer. A boolean would score that
    identically to retrieving both, and you'd never see the failure mode those
    11 rows exist to catch.

    Note `retrieved_ids` is RANK-ORDERED (best first), so "the top k" is just
    the first k elements. Beyond that slice, order doesn't matter here — this is
    set membership. Rank is what reciprocal_rank() below is for.

    TODO(you): implement.
      - slice the first k of retrieved_ids
      - count how many expected_ids appear in that slice
      - divide by len(expected_ids)
      - guard len(expected_ids) == 0 -> return 0.0. Callers already filter
        those rows out, but don't leave a ZeroDivisionError lying around.
    """

    sliced = retrieved_ids[:k]
    expected_set = set(expected_ids)
    if len(expected_set) == 0: return 0.0
    return len(expected_set.intersection(sliced)) / len(expected_set)



def reciprocal_rank(retrieved_ids: list[int], expected_ids: list[int]) -> float:
    """1 / (rank of the FIRST correct chunk), 1-based. 0.0 if none were found.

        correct chunk at rank 1 -> 1.00
        rank 2                  -> 0.50
        rank 3                  -> 0.33
        not retrieved at all    -> 0.00

    WHY THIS EXISTS ALONGSIDE RECALL: recall@5 is blind to position. "Correct
    chunk at rank 1" and "correct chunk at rank 5" both score 1.0, but they are
    very different systems. If recall@5 is high while MRR is low, your embedding
    is finding the right NEIGHBOURHOOD and ranking badly inside it — a reranker
    problem. If recall@5 is also low, the chunk is invisible to the retriever
    and no reranker can save you. Different diagnosis, different fix. That
    contrast is the main thing this pair of numbers buys you.

    WHY ONLY THE *FIRST* HIT: MRR models "user scans a ranked list top-down and
    stops at the first useful result" — it measures scanning cost, deliberately
    not coverage. So it under-describes your synthesis rows: it ignores whether
    the second needed chunk ever showed up. That blind spot is exactly why you
    report recall too, and why neither number alone is the answer.

    TODO(you): implement.
      - walk retrieved_ids in order, tracking a 1-based rank
      - on the first id that's in expected_ids, return 1 / rank
      - fall through -> return 0.0
    """
    for i,val in enumerate(retrieved_ids, start=1):
        if val in expected_ids:
            return 1 / i
    return 0.0


def run_phase1(rows: list[dict]) -> None:
    # Out-of-scope rows have expected_chunk_ids == [], which makes recall 0/0 —
    # undefined, not zero. Retrieval isn't what's being tested for those rows at
    # all, so they're excluded here and handled entirely in Phase 2.
    scored = [r for r in rows if r["expected_chunk_ids"]]
    skipped = len(rows) - len(scored)

    print(f"\nPHASE 1 — retrieval  ({len(scored)} rows scored, {skipped} out-of-scope skipped)")
    print("=" * 78)

    # bucket -> metric -> per-row scores. "overall" plus one bucket per question
    # type, because lookup and synthesis fail for different reasons and a single
    # average hides that.
    buckets: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    # (coverage, id, question, expected, retrieved). Coverage is recall at
    # MAX_K, carried along so the report can tell total misses from partial ones.
    failures: list[tuple[float, str, str, list[int], list[int]]] = []

    for row in scored:
        results = retrieve(row["question"], k=MAX_K)
        retrieved_ids = [r["chunk_id"] for r in results]
        expected_ids = row["expected_chunk_ids"]

        # Score the row ONCE, then fan the same numbers into every bucket it
        # belongs to — a per-row score doesn't depend on which bucket it lands in.
        row_scores = {
            f"recall@{k}": recall_at_k(retrieved_ids, expected_ids, k) for k in K_VALUES
        }
        row_scores["MRR"] = reciprocal_rank(retrieved_ids, expected_ids)

        for bucket in ("overall", row["type"]):
            for name, value in row_scores.items():
                buckets[bucket][name].append(value)

        # A row fails if it didn't retrieve ALL of its expected chunks — not
        # just if it retrieved none of them.
        #
        # WHY NOT `rr == 0.0`: MRR only looks at the FIRST hit, so a synthesis
        # row that finds 1 of its 2 expected chunks scores a perfect MRR of 1.0
        # while the model is handed half the evidence and writes a confident,
        # incomplete answer. Gating on rr hid those rows from the very report
        # meant to surface them. Coverage at MAX_K catches both cases:
        #   coverage == 0.0  -> nothing reached the model
        #   0 < coverage < 1 -> partial evidence, the quieter failure
        coverage = row_scores[f"recall@{MAX_K}"]
        if coverage < 1.0:
            failures.append(
                (coverage, row["id"], row["question"], expected_ids, retrieved_ids)
            )

    metric_names = [f"recall@{k}" for k in K_VALUES] + ["MRR"]
    print(f"{'bucket':<14}{'n':>5}  " + "".join(f"{m:>11}" for m in metric_names))
    print("-" * 78)
    for bucket in ["overall"] + sorted(b for b in buckets if b != "overall"):
        scores = buckets[bucket]
        n = len(scores["MRR"])
        cells = "".join(
            f"{sum(scores[m]) / n:>11.3f}" if n else f"{'-':>11}" for m in metric_names
        )
        print(f"{bucket:<14}{n:>5}  {cells}")

    if failures:
        failures.sort(key=lambda f: f[0])  # worst first: total misses, then partials
        n_total = sum(1 for f in failures if f[0] == 0.0)
        print(
            f"\nINCOMPLETE RETRIEVAL at k={MAX_K} ({len(failures)}) — "
            f"{n_total} total, {len(failures) - n_total} partial:"
        )
        for coverage, qid, question, expected_ids, retrieved_ids in failures:
            label = "TOTAL  " if coverage == 0.0 else f"PARTIAL"
            # Which expected chunk actually went missing — the single most
            # useful field when you go read the chunk to work out why.
            missing = sorted(set(expected_ids) - set(retrieved_ids[:MAX_K]))
            print(f"  [{label}] {qid}  expected {expected_ids}, MISSING {missing}")
            print(f"            got {retrieved_ids}")
            print(f"            {question[:82]}")


# ---------------------------------------------------------------------------
# PHASE 2 — generation behaviour (does it answer / does it refuse)
# ---------------------------------------------------------------------------


def is_refusal(answer: str) -> bool:
    """Did the model decline to answer?

    Remember what you worked out: retrieval ALWAYS hands over k chunks, so it
    never refuses anything. Refusal is produced entirely by the instruction in
    app.main.SYSTEM_PROMPT telling the model to reply exactly
    "I can't find this in the notes." So this function measures instruction-
    following by the generator — not retrieval.

    TODO(you): pick a strategy and WRITE DOWN WHY in decisions.md. There's a
    defensible answer for each; there's no defensible answer for not choosing
    deliberately.

      exact match      - brittle. A trailing period, a capital letter, or a
                         leading "Sorry, but " turns a correct refusal into a
                         scored hallucination. UNDERSTATES performance.
      substring match  - forgiving, but "I can't find this in the notes,
                         however the general definition is..." then counts as a
                         refusal when it is precisely the hallucination this
                         metric exists to catch. OVERSTATES performance.
      LLM judge        - robust to phrasing, but adds a second system whose own
                         accuracy you'd have to validate, plus a call per row.

    Whichever you pick: print a handful of real answers and LOOK at them before
    committing. Don't guess at the shape of your own data.
    """
    raise NotImplementedError


def run_phase2(rows: list[dict]) -> None:
    # Imported here, not at module scope: app.main constructs an OpenAI client at
    # import time, so Phase 1 would pay that cost (and require the key) for no
    # reason. Phase 1 must stay cheap and independently runnable.
    #
    # We call the real /ask handler instead of reimplementing it. If you copy the
    # retrieve -> build_context -> completion logic in here, the copy drifts from
    # production and your eval quietly starts measuring code nobody runs.
    from app.main import AskRequest, ask

    print(f"\nPHASE 2 — generation  ({len(rows)} rows, one generation call each)")
    print("=" * 78)

    # The 2x2. Two ways to be right, two ways to be wrong.
    #
    #                  │ answered        │ refused
    #   ───────────────┼─────────────────┼──────────────────
    #   in scope       │ correct         │ FALSE REFUSAL
    #   out of scope   │ HALLUCINATION   │ correct refusal
    #
    # Report BOTH rates, always. A system that refuses everything scores a
    # perfect 9/9 on out-of-scope and is useless — the false-refusal rate is what
    # exposes it. Any single number here lies to you.
    counts = {"in_answered": 0, "in_refused": 0, "out_answered": 0, "out_refused": 0}
    false_refusals: list[tuple[str, str]] = []
    hallucinations: list[tuple[str, str]] = []

    for row in rows:
        answer = ask(AskRequest(question=row["question"])).answer
        refused = is_refusal(answer)
        in_scope = row["type"] != "out_of_scope"

        if in_scope and refused:
            counts["in_refused"] += 1
            false_refusals.append((row["id"], row["question"]))
        elif in_scope:
            counts["in_answered"] += 1
        elif refused:
            counts["out_refused"] += 1
        else:
            counts["out_answered"] += 1
            hallucinations.append((row["id"], answer))

    n_in = counts["in_answered"] + counts["in_refused"]
    n_out = counts["out_answered"] + counts["out_refused"]

    print(f"{'':<22}{'answered':>12}{'refused':>12}")
    print("-" * 78)
    print(f"{'in scope':<22}{counts['in_answered']:>12}{counts['in_refused']:>12}")
    print(f"{'out of scope':<22}{counts['out_answered']:>12}{counts['out_refused']:>12}")
    print()
    if n_out:
        print(f"  correct refusal rate  {counts['out_refused'] / n_out:6.1%}  "
              f"({counts['out_refused']}/{n_out})   want HIGH")
    if n_in:
        print(f"  false refusal rate    {counts['in_refused'] / n_in:6.1%}  "
              f"({counts['in_refused']}/{n_in})   want LOW")

    if hallucinations:
        print(f"\nHALLUCINATIONS ({len(hallucinations)}) — answered with no grounding:")
        for qid, answer in hallucinations:
            print(f"  {qid}: {answer[:110]}")
    if false_refusals:
        print(f"\nFALSE REFUSALS ({len(false_refusals)}) — had the material, bailed:")
        for qid, question in false_refusals:
            print(f"  {qid}: {question[:110]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the RAG eval suite.")
    parser.add_argument("--phase", choices=["1", "2", "both"], default="1")
    args = parser.parse_args()

    rows = load_dataset()
    print(f"Loaded {len(rows)} rows from {DATASET_PATH.name}")

    if args.phase in ("1", "both"):
        run_phase1(rows)
    if args.phase in ("2", "both"):
        run_phase2(rows)


if __name__ == "__main__":
    main()
