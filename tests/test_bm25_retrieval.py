"""Unit tests for BM25 lexical retrieval."""

from __future__ import annotations

import unittest

from kg.bm25_retrieval import BM25Index, bm25_index_available, bm25_search_systems, tokenize


class TestBM25Index(unittest.TestCase):
    def test_tokenize_and_rank(self):
        corpus = [
            tokenize("photodetector InGaAs 1550 nm detectivity"),
            tokenize("solar cell perovskite efficiency"),
            tokenize("uv photodetector zno dark current"),
        ]
        index = BM25Index(corpus)
        ranked = index.topk("InGaAs photodetector 1550", k=2)
        self.assertGreaterEqual(len(ranked), 1)
        self.assertEqual(ranked[0][0], 0)

    @unittest.skipUnless(bm25_index_available(), "meta.jsonl index missing")
    def test_search_returns_hits(self):
        hits = bm25_search_systems(
            "photodetector InGaAs infrared detectivity",
            topk=5,
        )
        self.assertGreater(len(hits), 0)
        self.assertTrue(hits[0].doi)
        self.assertTrue(hits[0].sys_id)


if __name__ == "__main__":
    unittest.main()
