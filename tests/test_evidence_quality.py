import unittest

from kg.evidence_quality import (
    RETRIEVAL_ADEQUATE,
    RETRIEVAL_WEAK_PARTIAL,
    assess_retrieval_mode,
    row_has_performance_fields,
)


class TestEvidenceQuality(unittest.TestCase):
    def test_adequate_when_performance_and_objective_align(self):
        evidence = [
            {
                "doi": "10.1/example",
                "performances": ["specific detectivity 6e11 Jones at 1550 nm"],
                "semantic_score": 0.55,
            }
        ]
        objectives = [{"metric": "specific detectivity", "op": ">", "value": "5e11", "unit": "Jones"}]
        mode = assess_retrieval_mode(evidence, objectives=objectives, semantic_hits=[])
        self.assertEqual(mode, RETRIEVAL_ADEQUATE)

    def test_weak_when_no_performance_fields(self):
        evidence = [
            {
                "doi": "10.1/a",
                "materials": ["Au", "SiO2"],
                "performances": [],
                "semantic_score": 0.48,
            }
        ]
        objectives = [{"metric": "specific detectivity", "op": ">", "value": "5e11", "unit": "Jones"}]
        mode = assess_retrieval_mode(evidence, objectives=objectives, semantic_hits=[{"score": 0.48}])
        self.assertEqual(mode, RETRIEVAL_WEAK_PARTIAL)

    def test_row_has_performance_fields(self):
        self.assertFalse(row_has_performance_fields({"performances": []}))
        self.assertTrue(row_has_performance_fields({"characterizations": ["TEM"]}))


if __name__ == "__main__":
    unittest.main()
