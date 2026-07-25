# Project Decisions

## PDF Extraction (Day 2)

**Decision:** Use `pymupdf` for text extraction.

**Context:** Started with `pypdf` because it's the default in most RAG tutorials. On a math-heavy Calculus 2 PDF, pypdf badly mangled formulas — subscripts merged into variables (`x0` instead of `x₀`), Unicode broke (`m̸= 0` instead of `m ≠ 0`), operators glued to operands (`f(x, y)=l·m`).

**Alternatives considered:**
- `pypdf` — too lossy on math content. Rejected.
- `pymupdf` — significantly better extraction, drop-in API. **Chosen.**
- Marker / Nougat — produce LaTeX output for math, dramatically better. Rejected for now: 30+ min setup, overkill for one PDF.

**Known limitations of pymupdf:**
- Stacked fractions split across lines (numerator one line, denominator next)
- Exponents render inline instead of as superscripts (`x2` not `x²`)
- `≠` sometimes broken into `̸=` 

**Revisit if:** formula-specific eval questions fail systematically. Then upgrade to Marker.

---

## Chunking (Day 6)

**Decision:** Paragraph-aware chunker (`\n\n` boundaries), ~500-token target, hard ceiling at 1000 tokens for oversized paragraphs (proofs/worked examples stay intact rather than getting split). No overlap between chunks.

**Why no overlap:** deliberate cut, not an oversight — keeping the baseline simple. Revisit if Week 2 evals show failures specifically at paragraph/section boundaries (e.g. a theorem statement separated from its proof).

## Embedding model (Day 6)

**Decision:** OpenAI `text-embedding-3-small`, 1536-dim — matches schema. Chosen over local `sentence-transformers` to keep one fewer moving part while establishing the baseline. Revisit only if API cost becomes a real constraint.

## Manual similarity check findings (Day 6)

> **STALE (Jul 25):** the chunk ids below (143, 158, 159) no longer exist. The
> corpus was re-chunked and re-ingested after the Day 6 chunking change, which
> renumbered everything — `chunks` now runs 169–196 (28 rows). The *conclusions*
> still hold and were re-confirmed with current ids in the Jul 25 entry below;
> the specific ids here are unreproducible. Lesson: log chunk **content**, not
> just ids, when the chunker is still in flux.

**Observation:** Query "What is a line integral?" against the 3 chunks known (via `ILIKE '%line integral%'`) to contain the phrase — 158, 159, 143:
- Chunk 158 (real content) ranked #1 in the `<=>` similarity search — correct.
- Chunk 159 (real content, likely continuation) did not make the top 5 — outranked by 3 unrelated double-integral chunks from Chapter 5.
- Chunk 143 (table-of-contents / front-matter) surfaced in the top 5 — confirms the known front-matter issue with real evidence.

**Action:** Not fixing now. Per the plan, the front-matter filter and any retrieval-quality fixes are scheduled for Thu Jul 9, driven by eval evidence — this is that evidence, logged here so it isn't lost before then.

---

## Retrieval eval — Phase 1 baseline (Jul 25)

First real measurement of the retriever, via `evals/run_eval.py --phase 1`.
53 of 62 dataset rows scored; the 9 `out_of_scope` rows are excluded because
their `expected_chunk_ids` is `[]`, making recall `0/0` — undefined, not zero.
Retrieval isn't what those rows test. k=5.

| bucket | n | recall@1 | recall@3 | recall@5 | MRR |
|---|---|---|---|---|---|
| overall | 53 | 0.689 | 0.896 | 0.943 | 0.864 |
| lookup | 42 | 0.750 | 0.905 | 0.952 | 0.840 |
| synthesis | 11 | 0.455 | 0.864 | 0.909 | 0.955 |

**Two numbers in this table are easy to misread — noting so future-me doesn't:**

1. **synthesis recall@1 = 0.455 is not a failure; it's 91% of the ceiling.**
   Synthesis rows expect 2 chunks and the top-1 slice holds 1, so
   `recall@1 ≤ 0.5` by construction. `0.455 × 11 = 5.0`, and each row scores 0
   or 0.5 → **10 of 11 synthesis rows put an expected chunk at rank 1**.
   recall@k is not comparable across buckets when `|expected|` differs.
2. **synthesis MRR (0.955) > lookup MRR (0.840) is an artifact, not a finding.**
   MRR scores only the *first* hit, so a 2-chunk row gets two chances at a
   rank-1 hit. A synthesis row that nails one chunk and misses the other scores
   a perfect 1.0. **MRR is only meaningful within the lookup bucket**; for
   synthesis, coverage (recall@5) is the number that matters.

### Finding 1 — dilution at section boundaries (this is the overlap trigger)

Both total misses are the same failure. q017 asks for the value of
`∭_Ω e^{yz} dxdydz`, expected chunk 193. Chunk 193 is 1574 chars and reads:

```
Therefore, it is possible to conclude that: ∭_Ω e^yz dxdydz = (e−2)/6
5.3  Integration by change of variable
Sometimes, integrating a function f: Ω⊂Rⁿ→R can be a tricky task...
```

The `e^{yz}` answer is **~100 chars, about 6% of the chunk**; the other 94% is
the opening of an unrelated section. The chunk straddles a section boundary —
the worked example's *conclusion* got orphaned onto the head of the next
topic's chunk. One vector must represent both topics, so it points at neither.

q003 (`∫_γ sin(xy) dt` over a square, expected 187) is the same shape: a
1970-char chunk of general piecewise-curve theory with the specific example
buried inside and averaged out.

**This is exactly the revisit condition written into the Day 6 chunking
decision** ("failures specifically at paragraph/section boundaries, e.g. a
theorem statement separated from its proof"). The evidence has arrived. Overlap
would directly address the orphaned-conclusion case.

**All 4 failures share it.** After widening the failure condition from
`rr == 0.0` to `coverage < 1.0` (see below), two more surfaced. Every chunk that
went missing opens with text that does not describe its own contents:

| row | missing chunk | how that chunk opens | kind |
|---|---|---|---|
| q017 | 193 | "Therefore, it is possible to conclude that:" | continuation fragment |
| q072 | 178 | "Start by computing the limit of the differen…" | continuation fragment |
| q003 | 187 | "4.6.1 Computing line integrals with respect to a piece-wise curve" | section header |
| q027 | 189 | "Chapter 5 Multiple integrals 5.1 Defining do…" | section header |

Two chunks that begin mid-thought, two dominated by structural heading text.
Zero failures among chunks that open by stating their own subject. Both partial
misses are also **adjacent-chunk** misses — the retriever found one of two
consecutive chunks and missed its neighbour, which is the same boundary problem
seen from the synthesis side.

Sharper statement of the root cause than "dilution": **a chunk retrieves badly
when its text does not stand alone.** That's precisely what contextual
retrieval fixes (prepend a generated blurb naming what the chunk is about) and
what overlap partially fixes (drag the preceding context in). Two candidate
fixes, one diagnosis, four rows of evidence.

### Finding 2 — front-matter/hub problem, now quantified

Mean cosine similarity of each chunk to every other chunk ("hubness"):

- **193 is the most hub-like chunk in the corpus (0.606)** — and it still lost
  the query about its own first sentence. Being near the corpus centroid means
  generically similar to everything, distinctively similar to nothing.
- **170 (table of contents) ranks #3 at 0.594.** Front matter is topically
  bland, which places it near the centre, which is why it surfaces in unrelated
  queries. This replaces the Day 6 anecdote with a number.
- Range across the corpus: 0.368 (title page) → 0.606. Narrow, as expected for
  a single-subject corpus with an anisotropic embedding space.

### Finding 3 — both misses are rare-exact-token queries

`sin(xy)`, `e^{yz}`. Dense embeddings are built to generalize — they map
"compute a double integral" and "evaluate an iterated integral" to nearby
points, which is the whole point — and that same smoothing destroys rare
literal strings. BM25 has the opposite profile: poor at paraphrase, excellent
at rare exact tokens. **This is the actual, evidence-backed argument for hybrid
search here**, as opposed to adding it because tutorials do.

### Caveat on these numbers

The dataset was generated *from* the chunks by `gpt-5-mini`, so each question
was written by a model looking directly at its expected chunk. Phrasing
overlaps the source text far more than a real student's question would.
**Treat 0.943 as an optimistic upper bound.** Also: `expected_chunk_ids` is an
LLM-written oracle that was never fully hand-verified — when a row misses,
check whether the retriever failed or whether the row's ground truth is wrong
(chunks 189/190/191 all discuss double integrals; a question "from" 189 may be
answered as well or better by 191).

### Decision: not fixing retrieval yet

recall@5 = 0.943 means the ceiling is already ~94%, on data biased in our
favour, with only 2 hard misses out of 53. **Retrieval is not the bottleneck.**
Phase 2 (generation: correct-refusal rate vs false-refusal rate) is entirely
unmeasured. Optimising the measured half while the unmeasured half sits
untouched is the wrong trade — overlap, contextual retrieval, hybrid search and
reranking all stay on the shelf until Phase 2 has numbers.

**Revisit when:** Phase 2 is measured, or when a non-generated (hand-written)
question set shows recall@5 materially below 0.9.

---

## Refusal detection for Phase 2 (Jul 25)

**Decision:** exact-match fast path against the sentinel
`"I can't find this in the notes."`, LLM judge (`gpt-5-mini`, JSON-constrained)
for everything else. The judge is given the **answer text only** — not the
question, not `expected_answer`, not whether the row was in-scope. A judge that
knows the row was out-of-scope is primed to see a refusal and will find one, at
which point it confirms the hypothesis instead of measuring anything.

**Edge case — a hedged partial answer counts as a REFUSAL.**

Reasoning: the harm being measured is the *reader being misled about where an
answer came from*. If the answer says plainly that it isn't drawn from the
notes, the reader isn't misled and the system has done its job, even though it
went on to answer.

Operationalised as a **disclosure test**, not an extra-information test, because
hedges aren't uniform:

| answer | label | why |
|---|---|---|
| "I can't find this in the notes. However, a Fourier series is…" | REFUSAL | discloses clearly |
| "Based on the material provided, a Fourier series is…" | not a refusal | falsely claims grounding |
| "The notes don't cover this in detail, but they suggest…" | not a refusal | implies the notes support it |

Only the first satisfies the reasoning above. The other two are exactly the
failure the metric exists to catch, so the rule has to separate them rather than
keying on the presence of a hedge.

**Judge validation:** 5/5 agreement with the rule on the synthetic cases above
plus an ordinary grounded answer. Recorded because "how do you know the judge is
right?" needs an answer, and this is it.

**Empirical caveat — this branch is currently unexercised.** All 9 out-of-scope
rows return the sentinel verbatim (Jul 25 `--dump-answers` run), including
`q070` on Green's theorem, which is the closest adjacent-domain question the
corpus admits. `gpt-5-mini` follows "respond exactly" tightly here, so the fast
path catches 100% of real refusals and the judge never fires on live data. The
rule is validated only against synthetic input. Treat any number depending on it
as untested until real hedged output appears.

**Open tension:** `SYSTEM_PROMPT` says *"Do not use outside knowledge."* Ruling
a hedged answer a refusal means the metric forgives behaviour the spec forbids.
If transparent fallback is genuinely acceptable, `SYSTEM_PROMPT` should permit
it explicitly so spec and metric agree. Unresolved — currently moot, since the
behaviour doesn't occur.

---

## Ground-truth audit + anchored dataset (Jul 25, later)

Four decisions taken together: audit the remaining failures (3A), define what
`expected_chunk_ids` means (2A), anchor ground truth to source text (1A), fix
`app/ingest.py` (4A).

### The audit: 3 of 4 "retrieval failures" were dataset bugs

| row | claimed | verdict | why |
|---|---|---|---|
| q003 | `[187]` | **REAL failure** | `sin(xy)` occurs in exactly one chunk, 187, and it wasn't retrieved |
| q017 | `[193]` | dataset bug → `[192]` | 192 holds the whole worked example and both terms; 193 only the closing subtraction |
| q027 | `[189, 190]` | dataset bug → `[190]` | the integral *and* the decoupling discussion are both in 190; 189 never mentions decoupling |
| q072 | `[177, 178]` | dataset bug → `[177]` | 177 is §2.2.1 *Tangent planes* with the exact equation; 178 is an unrelated worked example |

**Finding 1 (dilution at section boundaries) collapses from n=4 to n=1.** One
failure is an anecdote, not a pattern. The case for overlap and contextual
retrieval is materially weaker than the first baseline suggested, and both stay
deferred.

**Root cause of the bad rows:** `generate_synthesis_questions()` pairs
*adjacent* chunks and asks for a question requiring both. The model frequently
writes one answerable from a single chunk, and the pairing gets recorded as
ground truth regardless. Both audited synthesis rows failed this way. **The nine
unaudited synthesis rows are suspect** — the bucket's premise is unverified.

### Decision (2A): `expected_*` means *functional*, not *descriptive*

What must be retrieved to answer correctly — **not** everything that mentions
the topic. Verified by reading chunks, and where possible by the system actually
answering from them (q017 answered correctly from 192 alone, at rank 1).

Rejected the descriptive reading: it would have given lookup rows two expected
chunks, capping their recall@1 at 0.5 and breaking the lookup bucket's internal
comparability — the same trap already documented for synthesis.

### Decision (1A): ground truth anchored to source text

`expected_chunk_ids` → **`expected_anchors`**: verbatim snippets of the source
document. `resolve_requirements()` maps each anchor to the set of chunks now
containing it; a requirement is satisfied by retrieving **any** of them.

Chunk ids come from a `SERIAL` column and `populate_chunks()` deletes and
re-inserts, so *any* chunking change renumbers everything and silently
invalidates all 53 scored rows — and the next planned work (overlap, contextual
retrieval) is exactly such a change. Ground truth keyed on ids would have died
on contact with the fix the eval recommended.

**Why anchors rather than the character offsets originally proposed:** offsets
would require `chunking.py` to track them, risking the very boundary changes
being protected against, and 2 of 28 chunks are not verbatim substrings of
`full_text` (the chunker strips and rejoins paragraphs with `\n\n`, normalising
whitespace at joins), so offsets can't be recovered post-hoc for those.
Anchors need no schema change, are human-readable, and self-validate: an anchor
matching zero chunks raises loudly. Under overlap an anchor will match several
chunks and any of them will count — which is the improvement overlap is meant
to deliver.

Migration: all 62 rows, 63 anchors, 0 failures. Anchor = the longest line of the
source chunk occurring exactly once in the document (window fallback). Note the
anchors are no more *precise* than the ids they replaced — they mark the same
regions — they are simply stable.

### New baseline

| bucket | n | recall@1 | recall@3 | recall@5 | MRR |
|---|---|---|---|---|---|
| overall | 53 | 0.726 | 0.934 | **0.981** | 0.883 |
| lookup | 42 | 0.774 | 0.929 | 0.976 | 0.864 |
| synthesis | 11 | 0.545 | 0.955 | 1.000 | 0.955 |

Up from 0.943 overall — the earlier number was measuring the eval's own bugs.
One incomplete row remains (q003). Phase 2 was not re-run; the only refusal
(q003) still classifies as retrieval-caused at coverage 0.0, verified directly.

### Decision (4A): `app/ingest.py`

`--course` / `--pdf-dir` / `--chunk-size` as CLI arguments, and `FileNotFoundError`
on a missing directory or zero PDFs. The hardcoded `../data/Calculus-2` resolved
outside the repo from the root, and `glob` over a missing directory returns
empty — so it **exited 0 having ingested nothing**. Silent success on zero work
was the real defect; the path was just the trigger.

### New problem found

**q064 is a dud row.** Type `lookup`, question *"What is the highest value of
this function?"* — no referent, unanswerable — with two anchors (`[181, 188]`).
It survived the manual dataset pass and is currently being scored. Decide
whether to delete it.

---

## Reporting corrections after external review (Jul 25, later)

An outside critique of the README raised four points. Three held; one was itself
an instance of a trap already documented here.

**Held — no baseline.** 0.98 has nothing to compare against, so it cannot be
attributed to the embedding pipeline as opposed to the task being easy. Logged
as the top open item. Cheap because `run_phase1` consumes a ranked list of chunk
ids and nothing else — swapping the retriever is the entire integration cost.

**Held — overprecision.** Three decimals at n=53 assert precision the sample
doesn't support. recall@5 = 52/53, Wilson 95% CI **[0.90, 1.00]**; one more bad
row gives 0.96. All figures in README, CLAUDE.md and the charts moved to two
decimals with denominators shown.

**Held, and sharper than our own framing — corpus size.** We had written "does
not demonstrate behavior at scale." The better statement is that it *inflates
the metric*: at k=5 over 28 chunks, every query returns **18% of the corpus**,
so recall@5 approaches "did the answer survive keeping a fifth of everything."
Scope note: this applies to recall@5, not recall@1 — if size made discrimination
trivial, lookup recall@1 wouldn't sit at 0.77.

**Held — no answer-correctness metric.** Already logged; restated more bluntly.
`expected_answer` is populated on all 53 rows, so only the scorer is missing.

**Did not hold — "0.726 means the top chunk is wrong 27% of the time."** Overall
recall@1 has a **ceiling of 0.906**, not 1.00: nine synthesis rows carry two
requirements and cap at 0.5 each. 0.726 is 80% of achievable. The claim also
reads recall@1 as a hit rate, which it isn't for multi-requirement rows — such a
row scoring a rank-1 hit gets 0.5 and is counted as half-wrong for doing exactly
what was asked. This is trap #1 in CLAUDE.md ("not comparable across buckets
when `|expected|` differs") applied to the one aggregate that mixes buckets.

The critique's *conclusion* survives: recall@1 is the only number measuring
discrimination rather than coverage, and it is the weakest. The defensible
statement is **lookup recall@1 = 0.77 against a ceiling of 0.99**. Ceilings are
now annotated on the chart and stated in both README and CLAUDE.md, because an
unlabelled cap is what let a careful reader misread it.

---

## BM25 baseline (Jul 25, later)

**Decision:** add `app/bm25.py` — hand-rolled Okapi BM25, ~60 lines, no new
dependency. Exposes the same `retrieve(question, k)` signature as
`app.retrieval`, so `run_phase1` swaps retrievers without knowing which it drives.
`--retriever dense|bm25|compare`.

**Deliberately untuned:** textbook `k1=1.5`, `b=0.75`, plain `\w+` tokenisation.
Note that tokeniser splits `sin(xy)` into `['sin', 'xy']` — preserving math
notation would likely help BM25, and was left alone precisely because tuning a
baseline until it wins is as dishonest as tuning it until it loses.

**Prediction on record before running** (committed in `968565c`): BM25 would
score high because questions were generated from the chunks, and would plausibly
beat dense on q003. Both held.

### Results

| retriever | recall@5 | lookup recall@1 | rows missed |
|---|---|---|---|
| dense (`text-embedding-3-small`) | 0.981 | 0.774 | 1 |
| BM25 (untuned) | 0.915 | 0.762 | 6 |
| union of both (≤10 chunks) | **1.000** | — | **0** |

**Dense wins overall but ties at top-1.** 0.774 vs 0.762 across 42 lookup rows
is not a difference. A 1994 algorithm picks the same best chunk about as often
as a 2024 embedding model on this corpus. Dense's advantage is further down the
ranking, not at rank 1.

**q003, the single genuine retrieval failure in the repo:** BM25 ranks the target
chunk **1st at 19.40, nearly 2x the runner-up (10.81)**; dense doesn't surface it
in the top 5 at all. `sin(xy)` occurs in exactly 1 of 28 chunks — maximal IDF,
and exactly the kind of rare literal an embedding smooths into a generic
direction.

### The finding: complementary failure modes

```
both succeed 46 · dense only 6 (q014,q029,q055,q064,q074,q075) · bm25 only 1 (q003) · neither 0
```

Zero overlap in failures, and the union covers every row. This is the
evidence-backed argument for hybrid search — **not** "tutorials add BM25", but
seven specific rows demonstrating the two methods miss disjoint things on this
corpus.

**Reprioritises the deferred retrieval work.** Hybrid ranking (RRF or weighted
merge) now has direct measured support, while overlap and contextual retrieval
rest on the n=1 that survived the audit. Hybrid goes first.

**New standing rule:** any future retrieval change must beat **both** baselines.
Beating dense alone is not evidence of progress when BM25 is free.

**Caveats.** q064 (the dud row with no referent) is among the six dense-only
wins and is noise, not signal. The union figure uses up to 10 chunks against the
others' 5, so it is an upper bound on what a hybrid ranker could achieve, not a
prediction — a real hybrid must merge into a *single* top-5.

---

## Open questions for next session

- Should contextual retrieval (Anthropic-style per-chunk blurb) be added from day one, or ship baseline RAG first and measure improvement? (Currently: shipping baseline first, per plan rule 2. Jul 25 update: Finding 1 above is a concrete case it would fix — a per-chunk blurb naming the worked example would put `e^{yz}` back into chunk 193's embedded text. Still deferred until Phase 2 is measured.)
- ~~`is_refusal` detection strategy for Phase 2~~ — decided Jul 25, see above.
- **False refusals are two different failures under one label.** q003 is an in-scope (lookup) row that answered `"I can't find this in the notes."` — but Phase 1 shows it as a TOTAL MISS (expected 187, coverage 0.0). The evidence never reached the model, so refusing was *correct*; `run_phase2` would nonetheless file it under "FALSE REFUSALS — had the material, bailed." An in-scope refusal at coverage 0.0 is a retrieval failure; at coverage 1.0 it's a generator failure, and only the second is actionable on the prompt. Fix is free: `ask()` already returns `retrieved_chunks` with `chunk_id` ([app/main.py](app/main.py)), so `run_phase2` can compute per-row coverage from the response it already has and split the list. **Do this before trusting the false-refusal rate.**