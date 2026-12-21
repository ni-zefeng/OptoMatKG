import unittest

from kg.candidate_materials import build_candidate_materials, material_terms_for_kg
from kg.mp_prescreen import band_gap_ev_range_for_wavelength


class TestCandidateMaterials(unittest.TestCase):
    def test_band_gap_window_1550nm(self):
        lo, hi = band_gap_ev_range_for_wavelength(1550.0)
        self.assertLess(lo, 1.0)
        self.assertGreater(hi, lo)

    def test_build_candidates_merge_sources(self):
        mp = [{"formula": "InGaAs", "mp_id": "mp-1", "band_gap_ev": 0.75, "source": "materials_project"}]
        evidence = [
            {
                "doi": "10.1/x",
                "sys_id": "s1",
                "semantic_score": 0.5,
                "materials": ["InGaAs absorber", "InP"],
                "retrieval_source": "semantic_system",
            }
        ]
        cands = build_candidate_materials(
            mp_candidates=mp,
            evidence=evidence,
            semantic_context=[],
            plan_material_keywords="",
        )
        names = {c["material"].lower() for c in cands}
        self.assertTrue(any("ingaas" in n for n in names))
        terms = material_terms_for_kg(cands)
        self.assertGreater(len(terms), 0)


if __name__ == "__main__":
    unittest.main()
