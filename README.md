# course-notes-agent

A RAG system over university course notes (Calculus 2), built **eval-first**: the
retrieval pipeline is deliberately simple, and the most developed part of the
repo is the harness that measures it. The headline finding so far is that **the
eval's own ground truth was wrong more often than the retriever** — 3 of the 4
"retrieval failures" in the first baseline turned out to be dataset bugs, and
auditing them collapsed the case for the fancy retrieval work the numbers
initially seemed to demand.

**Pipeline:** PDF → paragraph-aware chunks → `text-embedding-3-small` vectors in
Postgres/pgvector → cosine top-k → grounded answer from `gpt-5-mini` behind a
FastAPI `/ask` endpoint.

## Current numbers

Measured by `evals/run_eval.py` on a 62-row dataset (42 lookup / 11 synthesis /
9 out-of-scope), after the ground-truth audit:

| Metric | Value |
|---|---|
| recall@5 (overall) | **0.981** (lookup 0.976, synthesis 1.000) |
| recall@1 / MRR | 0.726 / 0.883 |
| Correct refusals on out-of-scope questions | **9/9 (100%)** |
| False refusals attributable to the generator | **0/53** |
| Out-of-scope questions answered with fabricated content | **0** |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/recall-by-bucket-dark.svg">
  <img alt="Grouped bar chart of retrieval recall@1/3/5 for the overall, lookup and synthesis buckets. Recall@5 reaches 0.981 overall, 0.976 for lookup and 1.000 for synthesis. An annotation marks that synthesis recall@1 is capped at 0.59 by construction." src="docs/charts/recall-by-bucket-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/phase2-outcomes-dark.svg">
  <img alt="Stacked horizontal bar of all 62 evaluation questions: 52 of 53 in-scope answered from the notes, 1 refused after retrieval missed the evidence, and 9 of 9 out-of-scope correctly refused." src="docs/charts/phase2-outcomes-light.svg">
</picture>

Exactly one genuine retrieval failure remains across 53 in-scope rows: a query
for `sin(xy)`, which exists in a single chunk that dense retrieval misses —
rare exact tokens are precisely what embedding similarity smooths away, which
is the evidence-backed (and so far unacted-on) argument for hybrid search.

**These numbers are optimistic by construction.** The questions were generated
by a model looking directly at the source chunks, so their phrasing overlaps
the source far more than a real student's would. They are an upper bound, and
the repo treats them as one.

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

The first baseline reported four retrieval failures sharing a plausible root
cause (chunks straddling section boundaries), which looked like a clear case
for overlap and contextual retrieval. Auditing each failure against the actual
source text showed three of the four were wrong ground truth — questions whose
real answer lived in a different chunk than the dataset claimed. The pattern
collapsed to n=1, the retrieval work stayed deferred, and every "failure" since
gets its ground truth verified before the retriever is blamed.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/audit-before-after-dark.svg">
  <img alt="Paired bar chart of overall recall@1/3/5 before and after the ground-truth audit. Every metric rises: recall@1 from 0.689 to 0.726, recall@3 from 0.896 to 0.934, recall@5 from 0.943 to 0.981 — with the retriever unchanged." src="docs/charts/audit-before-after-light.svg">
</picture>

Every decision like this — what was chosen, what was rejected, and the
condition under which it gets revisited — is logged in
[`decisions.md`](decisions.md).

## Known limitations

Stated here because the numbers above are meaningless without them:

- **Small corpus.** One PDF, 28 chunks. This is an eval-methodology project,
  not an infrastructure project; nothing here demonstrates behavior at scale.
- **Answer correctness is not yet measured.** Phase 2's 2×2 treats "in-scope
  and answered" as correct without checking the answer against
  `expected_answer`. This is the biggest open gap.
- **9 of 11 synthesis rows are unaudited**, and both audited ones turned out to
  be answerable from a single chunk — the bucket's premise (questions requiring
  two chunks) is unverified.
- The hedged-refusal edge case in the judge is validated only against synthetic
  input; no real hedged refusal has ever been observed.

## Stack

Python 3.13 · FastAPI · Postgres 16 + pgvector (Docker) · OpenAI
(`text-embedding-3-small`, `gpt-5-mini`) · pymupdf · tiktoken

## Running it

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
.venv/bin/python -m evals.run_eval --phase 2  # generation + refusal metrics (~62 calls)
```

## Layout

```
app/
  ingest.py      PDF → documents.full_text          (pymupdf)
  chunking.py    full_text → chunks                 (paragraph-aware, ~500 tok)
  embeddings.py  chunks → 1536-dim vectors          (batched, resumable)
  retrieval.py   question → top-k chunks            (cosine distance)
  main.py        /ask: retrieve → context → answer  (FastAPI)
evals/
  generate_dataset.py   dataset generation from chunks
  run_eval.py           two-phase harness
  dataset.jsonl         62 rows, anchored ground truth
decisions.md            decision log with revisit conditions
```
