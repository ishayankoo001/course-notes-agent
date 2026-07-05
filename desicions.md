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

**Observation:** Query "What is a line integral?" against the 3 chunks known (via `ILIKE '%line integral%'`) to contain the phrase — 158, 159, 143:
- Chunk 158 (real content) ranked #1 in the `<=>` similarity search — correct.
- Chunk 159 (real content, likely continuation) did not make the top 5 — outranked by 3 unrelated double-integral chunks from Chapter 5.
- Chunk 143 (table-of-contents / front-matter) surfaced in the top 5 — confirms the known front-matter issue with real evidence.

**Action:** Not fixing now. Per the plan, the front-matter filter and any retrieval-quality fixes are scheduled for Thu Jul 9, driven by eval evidence — this is that evidence, logged here so it isn't lost before then.

---

## Open questions for next session

- Should contextual retrieval (Anthropic-style per-chunk blurb) be added from day one, or ship baseline RAG first and measure improvement? (Currently: shipping baseline first, per plan rule 2.)