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

## Open questions for next session

- Chunk size: 200, 500, or 1000 tokens?
- Chunk overlap: 0%, 10%, or 20%?
- Chunking strategy: fixed-size, sentence-aware, or semantic (split at section boundaries)?
- Embedding model: OpenAI `text-embedding-3-small` ($0.02/MTok) or local `sentence-transformers/all-MiniLM-L6-v2` (free)?
- Should I add contextual retrieval (Anthropic-style per-chunk blurb) from day one, or ship baseline RAG first and measure improvement?