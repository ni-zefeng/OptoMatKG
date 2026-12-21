import unittest

from kg.mp_prescreen import (
    band_gap_ev_range_for_wavelength,
    collect_dynamic_search_formulas,
    extract_formulas_from_text,
    is_plausible_mp_formula,
)


class TestMpPrescreenDynamic(unittest.TestCase):
    def test_extract_tio2_from_query(self):
        qs = "TiO2 photocatalyst for water splitting under visible light"
        fs = extract_formulas_from_text(qs)
        self.assertTrue(any("TiO2" in f for f in fs))

    def test_collect_prefers_llm(self):
        fs = collect_dynamic_search_formulas(
            "perovskite solar cell",
            llm_formulas=["CsPbI3", "FAPbI3"],
            material_keywords="",
        )
        self.assertIn("CsPbI3", fs)
        self.assertIn("FAPbI3", fs)

    def test_no_fixed_ingaas_for_unrelated_query(self):
        fs = collect_dynamic_search_formulas(
            "LiFePO4 cathode for lithium ion battery",
            llm_formulas=["LiFePO4"],
        )
        self.assertTrue(any("LiFePO4" in f for f in fs))
        self.assertNotIn("InGaAs", fs)

    def test_band_gap_window(self):
        lo, hi = band_gap_ev_range_for_wavelength(550.0)
        self.assertLess(lo, hi)

    def test_block_photodetector_as_formula(self):
        self.assertFalse(is_plausible_mp_formula("photodetector"))
        self.assertTrue(is_plausible_mp_formula("InGaAs"))


if __name__ == "__main__":
    unittest.main()
