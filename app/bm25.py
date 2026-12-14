"""
app/bm25.py — lexical retrieval baseline.

WHY THIS EXISTS: `recall@5 = 0.98` from the dense retriever is unanchored. It
could mean the embedding pipeline is excellent, or it could mean the task is
easy — 28 chunks, questions generated from those very chunks, and k=5 returning
18% of the corpus on every query. Without a comparison point there is no way to
tell, and a number you can't attribute isn't evidence of anything.

BM25 is the right comparison because it shares nothing with the dense path. No
embeddings, no model, no API call, no training — it is arithmetic over word
counts, and the algorithm predates the transformer by two decades. If it matches
a modern embedding model here, that is a fact about the DATASET, not a
compliment to BM25.

Deliberately NOT tuned. Textbook k1=1.5, b=0.75, plain `\\w+` tokenisation. A
baseline adjusted until it loses is not a baseline, and one adjusted until it
wins isn't either.

Exposes the same interface as app.retrieval.retrieve(question, k) so the eval
harness can swap retrievers without knowing which one it's driving.
"""

from __future__ import annotations

import math
import re
from functools import lru_cache


K1 = 1.5   # term-frequency saturation: how fast repeats stop adding value
B = 0.75   # length normalisation: how much to penalise long documents

_TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    """Lowercased word characters. Note what this does to math: `sin(xy)`
    becomes ['sin', 'xy'] — the parenthesis is dropped and the expression is
    split. That is standard behaviour and it is left alone on purpose; tuning
    the tokeniser to preserve math notation would be tuning the baseline to win.
    """
    return _TOKEN.findall(text.lower())


class BM25:
    """Okapi BM25 over an in-memory corpus.

    Three ideas stacked on top of "count the query words in each document":

    1. IDF — weight each term by rarity. A term in every document distinguishes
       nothing; a term in one document is almost a direct pointer. This is where
       BM25 gets its edge on rare exact tokens.
    2. Saturation — a document using a term 20 times is not 20x more relevant
       than one using it twice. k1 controls how fast the payoff flattens.
    3. Length normalisation — long documents contain more words by accident, so
       divide that advantage back out. b controls how aggressively.
    """

    def __init__(self, ids: list[int], texts: list[str], k1: float = K1, b: float = B):
        if not texts or len(ids) != len(texts):
            raise ValueError("Provide one ID per text and at least one text")
        self.ids = ids
        self.k1, self.b = k1, b
        self.docs = [tokenize(t) for t in texts]
        self.doc_len = [len(d) for d in self.docs]
        self.avgdl = sum(self.doc_len) / len(self.docs)
        self.N = len(self.docs)

        self.tf: list[dict[str, int]] = []
        df: dict[str, int] = {}
        for doc in self.docs:
            counts: dict[str, int] = {}
            for term in doc:
                counts[term] = counts.get(term, 0) + 1
            self.tf.append(counts)
            for term in counts:                 # once per document, not per occurrence
                df[term] = df.get(term, 0) + 1

        # Standard BM25 IDF with +0.5 smoothing, wrapped in log(1 + x) so it
        # stays positive for terms appearing in more than half the corpus.
        self.idf = {
            term: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for term, n in df.items()
        }

    def score(self, query: str) -> list[tuple[int, float]]:
        """(chunk_id, score) for every document, best first."""
        q_terms = tokenize(query)
        scored = []
        for i in range(self.N):
            s = 0.0
            for term in q_terms:
                f = self.tf[i].get(term, 0)
                if not f:
                    continue
                norm = 1 - self.b + self.b * self.doc_len[i] / self.avgdl
                s += self.idf[term] * (f * (self.k1 + 1)) / (f + self.k1 * norm)
            scored.append((self.ids[i], s))
        scored.sort(key=lambda p: -p[1])
        return scored


@lru_cache(maxsize=1)
def _index() -> tuple[BM25, dict[int, tuple[str, str]]]:
    """Build the index once per process. Cheap at this corpus size — the whole
    point of BM25 is that there is no model to load and nothing to embed."""
    from app.db import get_conn

    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT c.id, c.content, d.course, d.source_file "
                "FROM chunks c JOIN documents d ON d.id = c.document_id ORDER BY c.id"
            )
            rows = cur.fetchall()
    ids = [r[0] for r in rows]
    meta = {r[0]: (r[2], r[3]) for r in rows}
    contents = {r[0]: r[1] for r in rows}
    index = BM25(ids, [contents[i] for i in ids])
    index._contents = contents  # type: ignore[attr-defined]
    return index, meta


def retrieve(question: str, k: int = 5) -> list[dict]:
    """Drop-in replacement for app.retrieval.retrieve, same return shape.

    `similarity` here is a raw BM25 score, NOT a cosine similarity — it is
    unbounded and not comparable to the dense retriever's 0..1 values. Only the
    RANKING is comparable between the two, which is all the eval reads.
    """
    index, meta = _index()
    ranked = index.score(question)[:k]
    return [
        {
            "chunk_id": cid,
            "content": index._contents[cid],  # type: ignore[attr-defined]
            "course": meta[cid][0],
            "source_file": meta[cid][1],
            "similarity": score,
        }
        for cid, score in ranked
    ]


if __name__ == "__main__":
    import sys

    q = sys.argv[1] if len(sys.argv) > 1 else "What is a line integral?"
    for r in retrieve(q):
        print(f"[{r['similarity']:7.3f}] chunk {r['chunk_id']}: "
              f"{r['content'][:90].strip()!r}")
