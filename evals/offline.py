"""Run a tiny lexical benchmark with one-based chunk IDs."""
import json
from pathlib import Path
from statistics import mean

from app.bm25 import BM25
from evals.metrics import recall_at_k, reciprocal_rank


def evaluate():
    sample = json.loads(Path(__file__).with_name("sample.json").read_text())
    texts = sample["chunks"]
    ids = list(range(1, len(texts) + 1))
    index = BM25(ids, texts)
    for row in sample["queries"]:
        required = row["required"]
        if not required or not set(required).issubset(ids):
            raise ValueError(f"Invalid evidence for {row['question']}")
        requirements = [{i} for i in required]
        ranked = [i for i, score in index.score(row["question"]) if score > 0]
        yield row["question"], (
            recall_at_k(ranked, requirements, 1),
            recall_at_k(ranked, requirements, 2),
            reciprocal_rank(ranked, requirements),
        )


if __name__ == "__main__":
    results = list(evaluate())
    print("R@1   R@2   RR    Question")
    for question, scores in results:
        print("  ".join(f"{score:.2f}" for score in scores), question)
    print("  ".join(f"{mean(col):.2f}" for col in zip(*(s for _, s in results))), "Mean")
