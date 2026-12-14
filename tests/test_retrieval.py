import json
from pathlib import Path
import unittest

from app.bm25 import BM25, tokenize
from evals.metrics import recall_at_k, reciprocal_rank
from evals.offline import evaluate


class RetrievalTests(unittest.TestCase):
    def test_math_tokens(self):
        self.assertEqual(tokenize("Sin(xy) + θ"), ["sin", "xy", "θ"])

    def test_invalid_index(self):
        for ids, docs in [([], []), ([1], ["one", "two"])]:
            with self.assertRaises(ValueError):
                BM25(ids, docs)

    def test_rank_preserves_ids(self):
        index = BM25([9, 6], ["area", "gradient"])
        self.assertEqual(index.score("GRADIENT")[0][0], 6)
        self.assertEqual(index.score("unknown"), [(9, 0), (6, 0)])

    def test_two_requirements(self):
        required = [{1, 2}, {3}]
        self.assertEqual(recall_at_k([2, 1, 3], required, 2), 0.5)
        self.assertEqual(recall_at_k([2, 1, 3], required, 3), 1)

    def test_shared_chunk(self):
        self.assertEqual(recall_at_k([2], [{1, 2}, {2, 3}], 1), 1)

    def test_first_hit(self):
        self.assertEqual(reciprocal_rank([8, 3, 5], [{3}, {5}]), 0.5)
        self.assertEqual(reciprocal_rank([8], [{3}]), 0)

    def test_sample(self):
        scores = [scores for _, scores in evaluate()]
        self.assertEqual(scores, [(1, 1, 1)] * 2 + [(0.5, 1, 1)] + [(1, 1, 1)] * 2)

    def test_benchmark_integrity(self):
        path = Path(__file__).resolve().parents[1] / "evals" / "dataset.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(len({r["id"] for r in rows}), len(rows))
        for row in rows:
            with self.subTest(id=row["id"]):
                self.assertTrue(row["question"].strip())
                self.assertEqual(bool(row["expected_anchors"]), row["type"] in {"lookup", "synthesis"})
