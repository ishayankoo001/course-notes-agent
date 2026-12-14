# course-notes-agent

[Run the offline example](#try-the-offline-example) · [Full setup](#running-the-full-service)

A RAG system over university course notes (Calculus 2), built **eval-first**: the
retrieval pipeline is deliberately simple, and the most developed part of the
repo is the harness that measures it.

Two findings drive the whole project, and both came from distrusting a number
rather than building a feature:

> ### 1. The eval's ground truth was wrong more often than the retriever
> Four rows failed. The obvious reading was "retrieval is broken," and the four
> failures even shared a tidy root cause. **Three of the four turned out to be
> bugs in the answer key** — the eval was marking successes as failures. The
> pattern collapsed to n=1, and the week of retrieval work it seemed to justify
> was never needed. [→ the audit](#the-audit)
>
> ### 2. A 1990s word-counting algorithm ties a modern embedding model here
> BM25 — no neural network, no training, no API — matches `text-embedding-3-small`
> at top-1 ranking (0.76 vs 0.77) and **decisively beats it on the one query
> dense retrieval genuinely fails**. The two fail on completely disjoint rows,
> and together they cover **100%** of the dataset. [→ the baseline](#the-baseline-does-the-embedding-model-earn-its-keep)

**Pipeline:** PDF → paragraph-aware chunks → `text-embedding-3-small` vectors in
Postgres/pgvector → cosine top-k → grounded answer from `gpt-5-mini` behind a
FastAPI `/ask` endpoint.

## Current numbers

Measured by `evals/run_eval.py` on a 62-row dataset (42 lookup / 11 synthesis /
9 out-of-scope), after the ground-truth audit:

| Metric | Value | |
|---|---|---|
| recall@5 (overall) | **0.98** | 52/53 · 95% CI [0.90, 1.00] |
| recall@1 (lookup) | 0.77 | ceiling 0.99 → 78% of achievable |
| recall@1 (overall) | 0.73 | ceiling **0.91**, not 1.00 — see below |
| MRR (lookup only) | 0.86 | not comparable across buckets |
| Correct refusals on out-of-scope questions | **9/9** | |
| False refusals attributable to the generator | **0/53** | |
| Out-of-scope questions answered with fabricated content | **0** | |

Two decimals, deliberately: at n=53, recall@5 of 0.98 is *one* failure, and one
more bad row would make it 0.96. Three decimals would assert precision this
sample size doesn't support.

**recall@1 has a different ceiling in every bucket.** A row whose answer needs
two chunks can score at most 0.5 at k=1, because the top-1 slot holds one chunk.
Nine of the eleven synthesis rows are like that, so the *overall* recall@1 cannot
exceed 0.91 — quoting 0.73 against a mental baseline of 1.00 understates it by a
structural artifact rather than measuring anything. **`recall@1` on the lookup
bucket (0.77, ceiling 0.99) is the honest measure of ranking quality**, and it is
the weakest number here: the one metric that measures discrimination rather than
coverage.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/recall-by-bucket-dark.svg">
  <img alt="Grouped bar chart of retrieval recall@1/3/5 for the overall, lookup and synthesis buckets. Recall@5 reaches 0.98 overall, 0.98 for lookup and 1.00 for synthesis. Annotations mark that recall@1 has a different ceiling in each bucket — 0.91 overall, 0.99 lookup, 0.59 synthesis — because rows needing two chunks cannot exceed 0.5 at k=1." src="docs/charts/recall-by-bucket-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/phase2-outcomes-dark.svg">
  <img alt="Stacked horizontal bar of all 62 evaluation questions: 52 of 53 in-scope answered from the notes, 1 refused after retrieval missed the evidence, and 9 of 9 out-of-scope correctly refused." src="docs/charts/phase2-outcomes-light.svg">
</picture>

**These numbers are optimistic by construction.** The questions were generated
by a model looking directly at the source chunks, so their phrasing overlaps
the source far more than a real student's would. They are an upper bound, and
the repo treats them as one.

## The baseline: does the embedding model earn its keep?

`recall@5 = 0.98` means nothing on its own. It could describe an excellent
pipeline or an easy task — 28 chunks, questions written *from* those chunks, and
`k=5` handing back 18% of the corpus every query. A number you can't attribute
isn't evidence.

So [`app/bm25.py`](app/bm25.py) implements the oldest thing that could possibly
work: **BM25**, hand-rolled in ~60 lines. Rank documents by how many *rare* query
words they contain, with saturation and length normalisation. No embeddings, no
model, no API call, no training — arithmetic over word counts, published in 1994.
Textbook `k1=1.5, b=0.75`, plain `\w+` tokenisation, **deliberately not tuned**.

```bash
.venv/bin/python -m evals.run_eval --phase 1 --retriever compare
```

| retriever | recall@5 | lookup recall@1 | rows missed |
|---|---|---|---|
| dense — `text-embedding-3-small` | **0.98** | **0.77** | 1 |
| BM25 — word counts, no model | 0.92 | 0.76 | 6 |
| **union of both** (≤10 chunks) | **1.00** | — | **0** |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/baseline-dense-vs-bm25-dark.svg">
  <img alt="Horizontal bar chart comparing recall@5 over the same 53 rows: dense embeddings 0.98 with 1 row missed, untuned BM25 0.92 with 6 rows missed, and the union of both 1.00 with 0 rows missed. The two retrievers fail on disjoint rows and tie at top-1 ranking." src="docs/charts/baseline-dense-vs-bm25-light.svg">
</picture>

**At top-1 ranking they are tied.** 0.77 vs 0.76 on 42 rows is not a difference;
a 1994 algorithm and a 2024 embedding model pick the same best chunk about
equally often on this corpus. Dense earns its lead further down the ranking
(0.98 vs 0.92 at k=5), not at the top.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/recall-curve-dense-vs-bm25-dark.svg">
  <img alt="Grouped bar chart comparing recall@1, recall@3 and recall@5 for the dense retriever and the BM25 baseline over the same 53 rows. At recall@1 they are tied (0.73 vs 0.71). The gap opens to +0.05 at recall@3 and +0.07 at recall@5." src="docs/charts/recall-curve-dense-vs-bm25-light.svg">
</picture>

The shape of that gap is the diagnosis. Dense isn't better at *identifying* the
single right chunk — it's better at **keeping the right chunk somewhere in the
list** when the question paraphrases the source instead of quoting it. That's
precisely the capability embeddings are supposed to buy, and precisely the one
BM25 cannot have: different words, no match, no matter how close the meaning.

### The case dense retrieval cannot do

q003 asks for the value of `∫_γ sin(xy) dt` around a square. `sin(xy)` appears in
**exactly one of 28 chunks** — the strongest possible signal for a lexical
ranker, and the exact thing an embedding smooths into a general "trig function"
direction:

```
BM25                              dense (text-embedding-3-small)
  1. chunk 187   19.40  ← TARGET    1. chunk 191   0.494
  2. chunk 174   10.81               2. chunk 196   0.447
  3. chunk 186   10.59               3. chunk 192   0.444
  4. chunk 191    8.06               4. chunk 195   0.433
  5. chunk 173    6.05               5. chunk 194   0.427
                                     ...chunk 187 is nowhere in the top 5
```

BM25 ranks it **first, at nearly double the runner-up's score.** Dense never
surfaces it. This is the single genuine retrieval failure in the entire repo,
and the free 1994 baseline solves it outright.

### The actual result: they fail on disjoint rows

```
both retrievers succeed   46
only dense succeeds        6   q014, q029, q055, q064, q074, q075
only BM25 succeeds         1   q003
neither succeeds           0   ← nothing is out of reach of both
```

**Zero overlap in their failures.** Dense wins on paraphrase, where the question
and the chunk share meaning but not words. BM25 wins on rare exact tokens —
formulas, symbols, identifiers — which is precisely what embeddings are built to
smooth away. Every row in the dataset is retrievable by at least one, so the
union reaches **1.00**.

That is the evidence-backed argument for hybrid search, and it is worth more
than the 0.98: not "tutorials add BM25" but *"on this corpus the two methods have
measurably complementary failure modes, and here are the seven rows that show
it."* Hybrid ranking (RRF or a weighted merge) is the obvious next build — and
it is now motivated by a measurement instead of a habit.

## The part that matters: the eval harness

Most RAG demos are unmeasured. This one is built around a two-phase eval with a
few design decisions that did real work:

**Phase 1 (retrieval) and Phase 2 (generation) are separate on purpose.** When
an answer is wrong there are two causes with opposite fixes: the evidence never
reached the model (fix chunking/embeddings/k), or it did and the generator
fumbled it (fix the prompt/model). End-to-end measurement reports "wrong" and
leaves you guessing. Phase 1 makes zero generation calls, so it's cheap enough
to run on every change, and its recall is a hard ceiling on end-to-end quality.

**Refusals are split by retrieval coverage.** An in-scope question that gets
refused at coverage 0.0 is a *retrieval* failure — the refusal was correct
behavior. Only a refusal at full coverage is actionable on the prompt. Without
this split, the false-refusal rate blames the generator for retrieval's
mistakes (the one observed refusal was exactly this case).

**The refusal judge is blinded.** The LLM judge classifying answers sees the
answer text only — never the question, the expected answer, or whether the row
was in-scope. A judge that can infer the hoped-for label confirms a hypothesis
instead of measuring anything.

**Ground truth is anchored to source text, not chunk ids.** Each dataset row
carries verbatim snippets of the document; the harness resolves them to
whichever chunks currently contain them at eval time. Chunk ids come from a
`SERIAL` column that re-ingestion renumbers, so id-based ground truth silently
dies on any rechunking — including the overlap experiments the eval itself
might one day recommend. An anchor that resolves to zero chunks raises loudly
instead of scoring as a miss.

### The audit

The first baseline reported four retrieval failures, and they shared a
persuasive root cause: every missing chunk opened with text that didn't describe
its own contents — two continuation fragments (*"Therefore, it is possible to
conclude that…"*), two section headers. Chunks were being cut in the wrong
places. The fix was obvious: add overlap, add contextual retrieval.

**Instead of building it, I checked the answer key.**

Take q017, *"What final value do the notes give for `∭_Ω e^{yz} dxdydz`?"* The
dataset says the answer is in chunk 193. Retrieval returned `[192, 195, 194,
191, 196]`. Verdict: total miss. But the system's answer was `(e−2)/6` —
**correct** — citing chunk 192, which it had retrieved at rank 1. Reading 192
explains why: it contains the entire worked example and both terms, `(e−1)/6`
and `1/6`. Chunk 193 holds only the closing subtraction. The model got the right
chunk and did the last step itself.

The retriever put the right chunk first. **The answer key named the wrong one** —
`gpt-5-mini` wrote it while looking at 193 and had no way to know 192 carried the
same example.

| row | answer key said | reality |
|---|---|---|
| q003 | 187 | **key correct — a real retrieval failure** |
| q017 | 193 | key wrong → 192 |
| q027 | 189, 190 | key wrong → 190 |
| q072 | 177, 178 | key wrong → 177 |

Three of four "retrieval failures" were bookkeeping errors in the test.
recall@5 rose from 0.94 to 0.98 **with the retriever untouched** — the
corrections were all to the dataset.

The number moving isn't the point. The point is that the case for a week of
retrieval work rested on four failures sharing a pattern; after the audit there
was one failure, and one is an anecdote. **When a test fails there are two
hypotheses — the system is broken, or the test is broken — and most people only
consider the first.** Here the test was wrong three times as often as the
system. Ground truth is software too, and this ground truth was written by a
language model reading the very chunks it was labelling.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/audit-before-after-dark.svg">
  <img alt="Paired bar chart of overall recall@1/3/5 before and after the ground-truth audit. Every metric rises: recall@1 from 0.69 to 0.73, recall@3 from 0.90 to 0.93, recall@5 from 0.94 to 0.98 — with the retriever unchanged, because the corrections were to the dataset rather than the system." src="docs/charts/audit-before-after-light.svg">
</picture>

Every decision like this — what was chosen, what was rejected, and the
condition under which it gets revisited — is logged in
[`decisions.md`](decisions.md).

## Known limitations

Stated here because the numbers above are meaningless without them:

- **The baseline exists now, and it is unflattering.** BM25 gets within 0.01 of
  the embedding model at top-1. That doesn't mean the dense pipeline is
  worthless — it wins at k=5 and on paraphrase — but it does mean a large share
  of the headline number is attributable to the task, not the technique. Any
  future retrieval change must beat *both* baselines to count as progress.
- **Small corpus, and it inflates the metric — not just the generality.** One
  PDF, 28 chunks. At k=5 every query returns **18% of the entire corpus**, so
  recall@5 is close to asking "did the answer survive keeping a fifth of
  everything." Near-duplicate distractors are essentially absent at this size,
  and retrieval quality degrades non-linearly as a corpus grows: 0.98 here
  predicts nothing about 28,000 chunks. This is an eval-methodology project, not
  an infrastructure one.
- **Answer correctness is not measured at all.** Every headline number above is
  about whether evidence *arrived* or whether the model *declined* — none is
  about whether the answer was right. Phase 2's 2×2 counts "in-scope and
  answered" as correct without ever reading the answer. `expected_answer` is
  already populated on all 53 rows, so the data exists; only the scorer is
  missing, and it needs an LLM judge for free-text equivalence (a second system
  whose own accuracy would have to be validated).
- **9 of 11 synthesis rows are unaudited**, and both audited ones turned out to
  be answerable from a single chunk — the bucket's premise (questions requiring
  two chunks) is unverified.
- The hedged-refusal edge case in the judge is validated only against synthetic
  input; no real hedged refusal has ever been observed.

## Project resources

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Release notes](CHANGELOG.md)

The original code and synthetic example use the [MIT license](LICENSE).
Third-party course materials and excerpts are excluded.

## Stack

Python 3.13 · FastAPI · Postgres 16 + pgvector (Docker) · OpenAI
(`text-embedding-3-small`, `gpt-5-mini`) · pymupdf · tiktoken

## Try the offline example

From the repository root, use Python 3.13 with no additional packages.

```bash
python3 -m evals.offline
python3 -m unittest discover -v
```

The [sample](evals/sample.json) contains four original passages and five
questions. Mean recall rises from 0.90 at rank one to 1.00 at rank two.
The comparison question needs both the gradient and Hessian passages.
Finding either one earns half credit. This example illustrates scoring.
The 62-question results above use a separate course corpus.

## Running the full service

The original course PDFs are private. The anchors in `evals/dataset.jsonl`
refer to those documents. For a different corpus, supply matching questions
and anchors before running the full evaluation. Online calls may incur costs.


Requires Docker and an `OPENAI_API_KEY` in `.env`. Course PDFs go in `data/`
(gitignored).

```bash
docker compose up -d                          # Postgres + pgvector
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m app.db                    # create schema
.venv/bin/python -m app.ingest               # defaults: --pdf-dir data/Calculus-2
.venv/bin/python -m app.embeddings            # embed chunks (resumable)
.venv/bin/uvicorn app.main:app --reload      # serve /ask and /health
```

```bash
.venv/bin/python -m evals.run_eval --phase 1  # retrieval metrics, no generation calls
.venv/bin/python -m evals.run_eval --phase 1 --retriever compare  # dense vs BM25
.venv/bin/python -m evals.run_eval --phase 2  # generation + refusal metrics (~62 calls)
```

## Layout

```
app/
  ingest.py      PDF → documents.full_text          (pymupdf)
  chunking.py    full_text → chunks                 (paragraph-aware, ~500 tok)
  embeddings.py  chunks → 1536-dim vectors          (batched, resumable)
  retrieval.py   question → top-k chunks            (dense, cosine distance)
  bm25.py        question → top-k chunks            (lexical baseline, no model)
  main.py        /ask: retrieve → context → answer  (FastAPI)
evals/
  generate_dataset.py   dataset generation from chunks
  run_eval.py           two-phase harness
  dataset.jsonl         62 rows, anchored ground truth
decisions.md            decision log with revisit conditions
```
