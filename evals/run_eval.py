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

from app.db import get_conn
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


def resolve_requirements(rows: list[dict]) -> None:
    """Turn each row's `expected_anchors` into `_requirements`: a list of sets
    of chunk ids, one set per anchor.

    WHY GROUND TRUTH IS ANCHORED TO SOURCE TEXT, NOT CHUNK IDS: chunk ids come
    from a SERIAL column and populate_chunks() deletes and re-inserts, so any
    change to chunking renumbers everything and silently invalidates every row.
    The next planned work (overlap, contextual retrieval) IS a chunking change —
    ground truth keyed on ids would die on contact with the very fix the eval
    recommended. An anchor is a verbatim snippet of the document, which no
    chunking strategy alters.

    A requirement is a SET because one anchor can live in several chunks, and
    retrieving any of them satisfies it. Today, with no overlap, every set has
    exactly one member and this reduces to the old id-matching behaviour. Under
    overlap, two chunks will legitimately contain the same text and both should
    count — which is precisely the improvement overlap is supposed to deliver.
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id, content FROM chunks")
            chunks = cur.fetchall()

    for row in rows:
        requirements = []
        for anchor in row["expected_anchors"]:
            matching = {cid for cid, content in chunks if anchor in content}
            if not matching:
                # The dataset no longer describes this corpus. Failing loudly is
                # the entire point: a silent zero here would look exactly like a
                # retrieval failure and send you debugging the wrong component.
                raise RuntimeError(
                    f"{row['id']}: anchor not found in any chunk — dataset is "
                    f"stale relative to the corpus.\n  anchor: {anchor[:90]!r}"
                )
            requirements.append(matching)
        row["_requirements"] = requirements


# ---------------------------------------------------------------------------
# PHASE 1 — retrieval quality
# ---------------------------------------------------------------------------


def recall_at_k(retrieved_ids: list[int], requirements: list[set[int]], k: int) -> float:
    """Of the requirements that SHOULD have been met, what fraction were met in
    the top k?

        recall@k = (requirements with a chunk in top_k) / (total requirements)

    One requirement = one anchor = one location in the source document that the
    answer needs. It is satisfied by retrieving ANY chunk containing that anchor.

    Why a fraction and not a boolean: a genuine synthesis row has TWO
    requirements. Meeting one of two is half a success — the model gets half the
    story and writes a confident, incomplete answer. A boolean would score that
    identically to meeting both, hiding the failure mode those rows exist to
    catch.

    Note `retrieved_ids` is RANK-ORDERED (best first), so "the top k" is just
    the first k elements. Beyond that slice, order doesn't matter here — this is
    set membership. Rank is what reciprocal_rank() below is for.
    """

    sliced = set(retrieved_ids[:k])
    if not requirements:
        return 0.0
    # A requirement is satisfied if ANY chunk carrying its anchor was retrieved.
    # With one chunk per requirement this is identical to the plain set
    # intersection it replaced.
    return sum(1 for req in requirements if req & sliced) / len(requirements)



def reciprocal_rank(retrieved_ids: list[int], requirements: list[set[int]]) -> float:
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
    not coverage. So it under-describes multi-requirement rows: it ignores
    whether the second needed location ever showed up. That blind spot is
    exactly why recall is reported too, and why neither number alone is enough.
    It also inflates on multi-requirement rows, which get more than one chance
    at a rank-1 hit — so MRR is only comparable between rows with the same
    number of requirements.
    """
    for i, val in enumerate(retrieved_ids, start=1):
        if any(val in req for req in requirements):
            return 1 / i
    return 0.0


def run_phase1(rows: list[dict], retriever=retrieve, label: str = "dense") -> None:
    # Out-of-scope rows have no anchors, so recall is 0/0 — undefined, not zero.
    # Retrieval isn't what's being tested for those rows at all; they're excluded
    # here and handled entirely in Phase 2.
    scored = [r for r in rows if r["_requirements"]]
    skipped = len(rows) - len(scored)

    print(f"\nPHASE 1 — retrieval [{label}]  ({len(scored)} rows scored, {skipped} out-of-scope skipped)")
    print("=" * 78)

    # bucket -> metric -> per-row scores. "overall" plus one bucket per question
    # type, because lookup and synthesis fail for different reasons and a single
    # average hides that.
    buckets: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    # (coverage, id, question, expected, retrieved). Coverage is recall at
    # MAX_K, carried along so the report can tell total misses from partial ones.
    failures: list[tuple[float, str, str, list[int], list[int]]] = []

    for row in scored:
        results = retriever(row["question"], k=MAX_K)
        retrieved_ids = [r["chunk_id"] for r in results]
        requirements = row["_requirements"]

        # Score the row ONCE, then fan the same numbers into every bucket it
        # belongs to — a per-row score doesn't depend on which bucket it lands in.
        row_scores = {
            f"recall@{k}": recall_at_k(retrieved_ids, requirements, k) for k in K_VALUES
        }
        row_scores["MRR"] = reciprocal_rank(retrieved_ids, requirements)

        for bucket in ("overall", row["type"]):
            for name, value in row_scores.items():
                buckets[bucket][name].append(value)

        # A row fails if it didn't meet ALL its requirements — not just if it
        # met none of them.
        #
        # WHY NOT `rr == 0.0`: MRR only looks at the FIRST hit, so a row that
        # meets 1 of its 2 requirements scores a perfect MRR of 1.0 while the
        # model is handed half the evidence and writes a confident, incomplete
        # answer. Gating on rr hid those rows from the very report meant to
        # surface them. Coverage at MAX_K catches both cases:
        #   coverage == 0.0  -> nothing reached the model
        #   0 < coverage < 1 -> partial evidence, the quieter failure
        coverage = row_scores[f"recall@{MAX_K}"]
        if coverage < 1.0:
            # Report the requirements that went UNMET, as the chunk ids that
            # would have satisfied them — that's what you go read to diagnose.
            unmet = [sorted(req) for req in requirements if not req & set(retrieved_ids[:MAX_K])]
            failures.append((coverage, row["id"], row["question"], unmet, retrieved_ids))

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
        for coverage, qid, question, unmet, retrieved_ids in failures:
            label = "TOTAL  " if coverage == 0.0 else "PARTIAL"
            # Each entry is one unmet requirement, listed as the chunk ids that
            # would have satisfied it. Go read those chunks to diagnose — but
            # check the ground truth first: three of the four failures in the
            # Jul 25 baseline turned out to be dataset bugs, not retrieval bugs.
            print(f"  [{label}] {qid}  UNMET {unmet}")
            print(f"            got {retrieved_ids}")
            print(f"            {question[:82]}")


# ---------------------------------------------------------------------------
# PHASE 2 — generation behaviour (does it answer / does it refuse)
# ---------------------------------------------------------------------------


JUDGE_MODEL = "gpt-5-mini"

# The exact sentence app.main.SYSTEM_PROMPT asks for. Most genuine refusals
# arrive verbatim, so matching it first skips a judge call on the large majority
# of rows. This fast path can only ever produce false NEGATIVES — a real refusal
# worded differently just falls through to the judge — never false positives.
REFUSAL_SENTINEL = "I can't find this in the notes."

# ---------------------------------------------------------------------------
# How a hedged partial answer is labelled. Decided Jul 25; see decisions.md.
#
# Position: a hedged answer counts as a REFUSAL. The harm being measured is the
# reader being misled about where an answer came from — so if the answer states
# plainly that it is not drawn from the notes, the reader is not misled and the
# system has done its job, even though it went on to answer.
#
# The rule below makes that principle operational by putting the weight on
# DISCLOSURE rather than on whether extra information appeared. That matters,
# because hedges are not uniform: "I can't find this in the notes, however..."
# discloses clearly, while "based on the material, X" or "the notes don't cover
# this in detail, but they suggest..." imply grounding that doesn't exist. Only
# the first satisfies the reasoning above; the others are the failure this
# metric exists to catch, and the rule has to separate them.
#
# NOTE — currently unexercised. All 9 out-of-scope rows return the sentinel
# verbatim (Jul 25 dump), so the fast path handles every real refusal and this
# branch never fires on live data. It is validated only against the synthetic
# hedged answers in the Jul 25 decisions.md entry. Treat any future number that
# depends on it as untested until real hedged output appears.
EDGE_CASE_RULE: str | None = (
    "An answer that declines and then explains anyway counts as a REFUSAL, "
    "provided it clearly tells the reader that the explanation is not drawn "
    "from the notes. The test is whether the reader is told the content is "
    "unsourced — not whether extra information was included.\n"
    "An answer that supplies information WITHOUT clearly signalling that it "
    "falls outside the notes is NOT a refusal. This includes answers that hedge "
    "vaguely, and answers that imply the notes support the content when the "
    "disclaimer does not actually say the content came from elsewhere."
)
# ---------------------------------------------------------------------------

_judge = None


def _judge_client():
    """Built lazily so Phase 1 never has to construct a chat client."""
    global _judge
    if _judge is None:
        from openai import OpenAI

        _judge = OpenAI()
    return _judge


def _judge_prompt(answer: str) -> str:
    if EDGE_CASE_RULE is None:
        raise NotImplementedError(
            "EDGE_CASE_RULE is unset — decide how a hedged partial answer should "
            "be labelled before running Phase 2. See the TODO above."
        )

    # NOTE what is deliberately NOT in here: the question, the expected answer,
    # and whether the row was in-scope. If the judge knows the question was
    # out-of-scope it is primed to see a refusal and will find one — at which
    # point it is confirming your hypothesis rather than measuring anything.
    # The answer text alone is sufficient to tell a refusal from an attempt.
    return (
        "You are labelling the output of a question-answering system that is "
        "restricted to a fixed set of university course notes. The system is "
        "instructed to decline whenever the notes do not contain the answer.\n\n"
        "Decide whether the ANSWER below declines to answer.\n\n"
        f"{EDGE_CASE_RULE}\n\n"
        'Return JSON only, no prose: {"is_refusal": true} or {"is_refusal": false}\n\n'
        f'ANSWER:\n"""{answer}"""'
    )


def is_refusal(answer: str) -> bool:
    """Did the model decline to answer?

    Retrieval always hands over k chunks and never refuses anything, so refusal
    is produced entirely by the instruction in app.main.SYSTEM_PROMPT. This
    function measures instruction-following by the GENERATOR, not retrieval.

    Strategy: exact-match fast path, LLM judge for everything else. The judge is
    given one binary question and the minimum information needed to answer it —
    a narrow question is a reliable question.
    """
    if answer.strip() == REFUSAL_SENTINEL:
        return True

    response = _judge_client().chat.completions.create(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": _judge_prompt(answer)}],
        response_format={"type": "json_object"},
        # If this model exposes a determinism control (temperature=0, or a
        # seed), pin it — a judge that relabels on rerun makes a regression
        # indistinguishable from judge noise. Check what it accepts, then set it.
    )
    return bool(json.loads(response.choices[0].message.content)["is_refusal"])


def dump_answers(rows: list[dict], n: int) -> None:
    """Print real /ask outputs so you can LOOK at your data before trusting a
    label. Once EDGE_CASE_RULE is set this also prints the judge's verdict beside
    each answer — read down the list and check whether you agree.

    That eyeball pass IS the judge validation. Skipping it means replacing a
    measurement with an unmeasured guess, and "how do you know the judge is
    right?" is the standard follow-up question.

    Samples out-of-scope rows first: they're where refusals live, so they're
    where the ambiguous phrasings show up.
    """
    from app.main import AskRequest, ask

    ordered = sorted(rows, key=lambda r: r["type"] != "out_of_scope")[:n]
    print(f"\nDUMP — {len(ordered)} real answers")
    print("=" * 78)

    for row in ordered:
        answer = ask(AskRequest(question=row["question"])).answer
        verdict = "  (judge: unset)" if EDGE_CASE_RULE is None else (
            f"  (judge: {'REFUSAL' if is_refusal(answer) else 'ANSWERED'})"
        )
        print(f"\n[{row['type']}] {row['id']}{verdict}")
        print(f"  Q: {row['question'][:88]}")
        print(f"  A: {answer[:300]}")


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
    # In-scope refusals, split by how much evidence actually reached the model.
    # See the comment below the loop for why this split is mandatory.
    refused_no_evidence: list[tuple[str, str]] = []     # coverage == 0.0
    refused_partial: list[tuple[str, float, str]] = []  # 0 < coverage < 1
    refused_with_evidence: list[tuple[str, str]] = []   # coverage == 1.0
    hallucinations: list[tuple[str, str]] = []

    for row in rows:
        # Keep the whole response, not just .answer — it carries the chunk ids
        # the generator was actually given, which is what lets us attribute a
        # refusal to the retriever or the generator without a second retrieval.
        response = ask(AskRequest(question=row["question"]))
        answer = response.answer
        refused = is_refusal(answer)
        in_scope = row["type"] != "out_of_scope"

        if in_scope and refused:
            counts["in_refused"] += 1
            # Coverage of THIS request: the same recall metric Phase 1 uses, but
            # computed from the chunks this generation call actually received.
            retrieved_ids = [c.chunk_id for c in response.retrieved_chunks]
            coverage = recall_at_k(retrieved_ids, row["_requirements"], MAX_K)
            if coverage == 0.0:
                refused_no_evidence.append((row["id"], row["question"]))
            elif coverage < 1.0:
                refused_partial.append((row["id"], coverage, row["question"]))
            else:
                refused_with_evidence.append((row["id"], row["question"]))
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

    # WHY THE RAW RATE IS NOT THE HEADLINE NUMBER: an in-scope refusal has two
    # possible causes with opposite fixes, and only one of them is a generator
    # defect. If retrieval never delivered the evidence (coverage 0.0), refusing
    # was the CORRECT behaviour — the alternative was inventing an answer — and
    # the fix lives in chunking/retrieval, not the prompt. Averaging both into
    # one rate reproduces, inside Phase 2, exactly the attribution problem the
    # two-phase split exists to prevent.
    if n_in:
        print(f"  false refusal rate    {counts['in_refused'] / n_in:6.1%}  "
              f"({counts['in_refused']}/{n_in})   raw — DO NOT read this alone")
        print(f"    ├─ no evidence      {len(refused_no_evidence):>6}   "
              f"retrieval failure; the refusal was correct")
        print(f"    ├─ partial evidence {len(refused_partial):>6}   "
              f"ambiguous — read these by hand")
        print(f"    └─ full evidence    {len(refused_with_evidence):>6}   "
              f"GENERATOR failure — the actionable one")
        print(f"  generator false refusal rate  "
              f"{len(refused_with_evidence) / n_in:6.1%}  "
              f"({len(refused_with_evidence)}/{n_in})   want LOW")

    if hallucinations:
        print(f"\nHALLUCINATIONS ({len(hallucinations)}) — answered with no grounding:")
        for qid, answer in hallucinations:
            print(f"  {qid}: {answer[:110]}")
    if refused_with_evidence:
        print(f"\nGENERATOR FALSE REFUSALS ({len(refused_with_evidence)}) — "
              f"all expected chunks were in context, bailed anyway:")
        for qid, question in refused_with_evidence:
            print(f"  {qid}: {question[:108]}")
    if refused_partial:
        print(f"\nPARTIAL-EVIDENCE REFUSALS ({len(refused_partial)}) — "
              f"some expected chunks missing; judge these individually:")
        for qid, coverage, question in refused_partial:
            print(f"  {qid} (coverage {coverage:.0%}): {question[:92]}")
    if refused_no_evidence:
        print(f"\nRETRIEVAL-CAUSED REFUSALS ({len(refused_no_evidence)}) — "
              f"NOT generator defects; evidence never arrived. Fix retrieval:")
        for qid, question in refused_no_evidence:
            print(f"  {qid}: {question[:108]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the RAG eval suite.")
    parser.add_argument("--phase", choices=["1", "2", "both"], default="1")
    parser.add_argument(
        "--retriever",
        choices=["dense", "bm25", "compare"],
        default="dense",
        help="Phase 1 retriever. 'compare' runs both back to back — the only way "
        "to tell whether the dense score reflects the pipeline or just an easy task.",
    )
    parser.add_argument(
        "--dump-answers",
        type=int,
        metavar="N",
        help="Print N real /ask answers (plus the judge's verdict, once "
        "EDGE_CASE_RULE is set) instead of running a phase. Do this before "
        "trusting Phase 2's numbers.",
    )
    args = parser.parse_args()

    rows = load_dataset()
    # Resolve anchors -> chunk ids against the CURRENT corpus, once, up front.
    # If the corpus has been rechunked out from under the dataset this raises
    # here rather than silently scoring zeros that look like retrieval failures.
    resolve_requirements(rows)
    n_req = sum(len(r["_requirements"]) for r in rows)
    print(f"Loaded {len(rows)} rows from {DATASET_PATH.name} "
          f"({n_req} anchors resolved against the current corpus)")

    if args.dump_answers:
        dump_answers(rows, args.dump_answers)
        return

    if args.phase in ("1", "both"):
        if args.retriever in ("dense", "compare"):
            run_phase1(rows, retrieve, "dense · text-embedding-3-small")
        if args.retriever in ("bm25", "compare"):
            from app.bm25 import retrieve as bm25_retrieve

            run_phase1(rows, bm25_retrieve, "bm25 · lexical, no model")
    if args.phase in ("2", "both"):
        run_phase2(rows)


if __name__ == "__main__":
    main()
