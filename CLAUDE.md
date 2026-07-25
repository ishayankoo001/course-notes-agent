# CLAUDE.md — architecture & conventions for `course-notes-agent`

Context for future sessions. Keep it current when the architecture changes.

## What this is

A **RAG agent over university course notes** (currently one Calculus 2 PDF).
PDF → chunks → embeddings in Postgres/pgvector → cosine retrieval → grounded
answer via a FastAPI `/ask` endpoint. Python 3.13, OpenAI for embeddings and
generation, Postgres 16 + pgvector in Docker.

It is a **learning project**: the measured understanding of *why* each piece
works matters more than shipping features. That is why the eval harness is the
most developed part of the repo and why `decisions.md` is unusually thorough.

## Hard constraints (do not violate)

- **`decisions.md` is the source of truth.** Every deferred decision there
  carries an explicit *revisit condition*. **Read it before proposing retrieval
  work** — overlap, contextual retrieval, hybrid search and reranking are all
  deliberately deferred with written triggers, not overlooked.
- **Phase 1 of the eval makes no generation calls.** This is why `app.main` is
  imported *inside* `run_phase2()` rather than at module scope. Phase 1 must
  stay cheap enough to run on every change.
- **Phase 2 calls the real `/ask` handler**, never a reimplementation. A copy of
  the retrieve → build_context → completion logic drifts from production and the
  eval silently starts measuring code nobody runs.
- **The refusal judge sees the answer text only** — never the question, the
  `expected_answer`, or whether the row was in-scope. A judge that can infer the
  hoped-for label confirms a hypothesis instead of measuring anything.
- **Never `pip freeze > requirements.txt`.** It's already a frozen dump; adding
  to it by hand keeps it from getting worse. Both `pgvector` and `tiktoken` went
  missing once and broke fresh clones.
- Secrets live in `.env` (gitignored, never committed). `data/` is gitignored —
  keep PDFs out of git history.

## Pipeline

| # | Module | Input → Output |
|---|--------|----------------|
| 1 | `app/ingest.py` | PDF (pymupdf) → `documents.full_text` |
| 2 | `app/chunking.py` | `full_text` → list of chunks → `chunks.content` |
| 3 | `app/embeddings.py` | `chunks.content` → `chunks.embedding` (1536-dim) |
| 4 | `app/retrieval.py` | question → top-k chunks by cosine distance |
| 5 | `app/main.py` | `/ask`: retrieve → build_context → chat completion |

Each stage writes a concrete artifact to Postgres, which is what makes stages
independently testable and re-runnable.

**Chunking:** paragraph-aware (`\n\n`), ~500-token target, hard ceiling 1000 for
oversized paragraphs so proofs/worked examples stay intact. **No overlap** —
deliberate, see `decisions.md`.

**Embeddings:** `text-embedding-3-small`, batched 100, exponential backoff on
failure, then raises. Selects `WHERE embedding IS NULL`, so a crash halfway
through resumes rather than re-embedding everything. Sorts the API response by
`.index` rather than trusting response order.

**Generation:** `gpt-5-mini`. `SYSTEM_PROMPT` in `main.py` is the **only**
mechanism that produces a refusal — see below.

## Database

```
documents(id, course, source_file, full_text, created_at)
chunks(id, document_id → documents ON DELETE CASCADE, chunk_index,
       content, embedding vector(1536), created_at)
```

Current: 1 document, **28 chunks, ids 169–196**, all embedded. Ids are not
1-based — a past re-ingest renumbered them and invalidated previously logged
findings. **Log chunk content, not just ids**, while the chunker is in flux.

**No index on `chunks.embedding`** — at 28 rows the `<=>` ordering is a seq scan
and trivially fast. Note that adding an ANN index (ivfflat/hnsw) makes retrieval
*approximate* and will move the eval numbers; treat it as a change requiring a
re-baseline, not a free optimisation.

## The two-phase eval contract

`evals/run_eval.py`. **Do not collapse these into one pass.**

When an answer is wrong there are two causes with opposite fixes: the evidence
never reached the model (fix chunking/embeddings/k/reranking), or it did and the
generator fumbled it (fix the prompt/model/context). End-to-end measurement
reports "wrong" and leaves you guessing.

- **Phase 1 — retrieval.** One embedding call per question, no generation.
  Reports recall@1/3/5 and MRR, bucketed by question type. **Phase 1's recall is
  a ceiling on end-to-end quality** — evidence that is never retrieved can never
  be used. Fix retrieval first.
- **Phase 2 — generation.** One generation call per row (plus a judge call for
  any answer that isn't the verbatim refusal sentinel). Reports the 2×2:
  correct-refusal rate and false-refusal rate.

**Two invariants inside Phase 2:**

1. **Retrieval never refuses.** `ORDER BY … LIMIT k` is a ranking, not a filter —
   it returns k rows for any query, including nonsense. Refusal is produced
   entirely by the instruction in `SYSTEM_PROMPT`. It is instruction-following,
   which makes it fragile and model-dependent.
2. **In-scope refusals must be split by retrieval coverage.** A refusal at
   coverage 0.0 is a *retrieval* failure and the refusal was correct; at coverage
   1.0 it's a *generator* failure. Only the second is actionable on the prompt.
   Coverage is computed from `AskResponse.retrieved_chunks`, so the split costs
   no extra call.

## Reading the metrics (three traps)

1. **recall@k is not comparable across buckets when `|expected|` differs, and
   overall recall@1 is not comparable to 1.00.** A row needing two chunks scores
   at most 0.5 at k=1, because the top-1 slot holds one chunk. Ceilings are exact
   arithmetic, not measurements — **overall 48/53 = 0.91, lookup 41.5/42 = 0.99,
   synthesis 6.5/11 = 0.59** — against observed 0.73 / 0.77 / 0.55, i.e. 80% /
   78% / 92% of achievable. Quoting overall recall@1 against a mental baseline of
   1.00 understates it by a structural artifact. Report the lookup bucket, or
   report % of ceiling.
2. **MRR is only meaningful within the lookup bucket.** It scores the *first*
   hit only, so a 2-chunk row gets two chances at a rank-1 hit and reads
   inflated. A synthesis row that finds one chunk and misses the other scores a
   perfect 1.0.
3. **A failure list gated on `MRR == 0` hides partial misses.** Gate on
   `coverage < 1.0` instead. Read the individual failures before the aggregate —
   they're far more actionable, and some of them are dataset bugs.

## `evals/dataset.jsonl` is an oracle, not ground truth

62 rows (42 lookup / 11 synthesis / 9 out-of-scope), generated by `gpt-5-mini`
from the chunks themselves via `evals/generate_dataset.py`, then hand-edited.

**Ground truth is anchored to source text, not chunk ids.** Each row carries
`expected_anchors`: verbatim snippets of the document marking locations the
answer needs. `resolve_requirements()` maps each anchor to the set of chunks
currently containing it, and a *requirement is satisfied by retrieving any one
of them*. Chunk ids come from a `SERIAL` column that `populate_chunks()` deletes
and re-inserts, so ids-as-ground-truth die on any rechunking — including the
overlap/contextual-retrieval work the eval itself recommends. An anchor that
resolves to zero chunks raises loudly; a silent zero would be indistinguishable
from a retrieval failure.

`chunk_ids_at_authoring` is a **derived, human-readable hint that the eval does
not read**. It goes stale the moment the corpus is rechunked.

**`expected_anchors` means what must be retrieved to answer correctly**
(functional), not everything that mentions the topic (descriptive). Decided
2026-07-25 — see `decisions.md`.

Two consequences that must be stated whenever these numbers are quoted:

- **Scores are optimistic.** Each question was written by a model looking
  directly at its source chunk, so phrasing overlaps the source far more than a
  real student's question would.
- **The oracle has been wrong more often than the retriever.** Of the four
  "failures" in the first baseline, **three were dataset bugs** (q017, q027,
  q072) and one was real (q003). When a row misses, verify the ground truth
  before touching retrieval. The synthesis bucket is the least trustworthy: its
  rows were built by pairing *adjacent* chunks and asking for a question needing
  both, and the two audited turned out to be answerable from one chunk. The
  other nine have not been audited.

## Conventions

- Typed, small focused modules, `from __future__ import annotations` in newer
  files.
- All DB access goes through `app.db.get_conn()` — single source of truth for the
  connection string, resolved at call time.
- `register_vector(conn)` after opening a connection that touches embeddings.
- Prefer a concrete artifact per stage (a DB column, a JSONL file) over passing
  large in-memory structures between modules.
- **Commit messages explain the *why*, not just the what.** The history is part
  of the deliverable for this project.

## Dev quick reference

```bash
docker compose up -d                          # Postgres + pgvector
.venv/bin/python -m app.db                    # create schema
.venv/bin/python -m app.embeddings            # fill NULL embeddings (resumable)
.venv/bin/python -m app.retrieval "question"  # ad-hoc retrieval check
.venv/bin/uvicorn app.main:app --reload       # serve /ask and /health

.venv/bin/python -m evals.run_eval --phase 1         # cheap; run often
.venv/bin/python -m evals.run_eval --dump-answers 12 # read real answers
.venv/bin/python -m evals.run_eval --phase 2         # ~62 generation calls
```

Run everything from the repo root — `app` and `evals` are packages.

`python -m app.ingest` takes `--course` / `--pdf-dir` / `--chunk-size`
(defaults: `calculus-2`, `data/Calculus-2`, 500) and raises `FileNotFoundError`
on a missing directory or zero PDFs — fixed 2026-07-25 after it silently
exited 0 having ingested nothing (see `decisions.md` 4A).

## Current state (2026-07-25)

Both eval phases work. Baseline after the ground-truth audit and the move to
anchors: **recall@5 0.98** (52/53, 95% CI [0.90, 1.00]), **lookup recall@1 0.77**
against a ceiling of 0.99, **correct-refusal 9/9**, **generator false-refusal
0/53**, zero hallucinations.

Report two decimals, not three — at n=53 the third digit is noise, and
overprecision is the fastest way to look like you don't do evals. **Never quote
a raw number without its denominator or its ceiling** (see the metric traps
above); the lookup recall@1 is the only figure here measuring discrimination
rather than coverage, and it is the weakest.

**The baseline exists** — `app/bm25.py`, untuned Okapi BM25, run via
`--retriever compare`. Results: dense recall@5 0.98, BM25 0.92, **union 1.00**.
At top-1 they tie (lookup recall@1 0.77 vs 0.76), so a large share of the
headline number is attributable to the task, not the embedding model.

**Their failures are disjoint** — dense alone rescues 6 rows, BM25 alone rescues
1 (q003, `sin(xy)`, a rare exact token dense smooths away), and no row is missed
by both. That is the measured case for hybrid search (RRF or weighted merge),
which is now the best-motivated next build — ahead of overlap and contextual
retrieval, whose evidence collapsed in the audit.

**Any future retrieval change must beat BOTH baselines to count as progress.**
Beating only dense is not evidence; BM25 is free.

**Neither half is obviously broken.** Exactly one genuine retrieval failure
remains across 53 rows (q003 — `sin(xy)` exists only in chunk 187, which was not
retrieved). The earlier "four boundary failures" finding collapsed to n=1 once
the oracle was audited, so **the case for overlap/contextual retrieval is much
weaker than it looked** and stays deferred in `decisions.md`.

Open:

- **q064 is a dud row** — a `lookup` question reading *"What is the highest
  value of this function?"* with no referent, carrying two anchors. It survived
  the dataset review and is currently being scored. Decide whether to delete it.
- **The nine unaudited synthesis rows.** Two of two audited didn't need both
  chunks; the bucket's premise is unverified.
- **`EDGE_CASE_RULE`** in `run_eval.py` is validated only against synthetic
  input — no real hedged refusal has ever been observed.
- **Answer correctness is not measured at all.** The 2×2 treats *in-scope +
  answered* as correct without checking; `expected_answer` is unused.
