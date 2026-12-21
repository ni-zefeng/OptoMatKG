"""GA 模块单元测试（不依赖 pymoo / MP / MatReason 权重）。"""

import unittest

from kg.design_context import InverseDesignContext
from ga.bandgap_proxy import compute_bandgap_proxy, gesn_strained_bandgap_model
from ga.design_space import DesignSpace, DesignVariable
from ga.fitness import bandgap_fit_score, photon_energy_ev
from ga.presets import gesn_strained_1550nm_design_space
from ga.space_builder import infer_design_space_from_context


class TestDesignSpace(unittest.TestCase):
    def test_vegard_decode(self):
        space = DesignSpace(
            variables=[DesignVariable(name="x", low=0, high=1)],
            composition_mode="vegard_binary",
            vegard_endmembers=[
                {"formula": "HgTe", "band_gap_ev": 0.48},
                {"formula": "CdTe", "band_gap_ev": 1.6},
            ],
        )
        d = space.decode_individual([0.3])
        self.assertIn("band_gap_proxy_ev", d)
        self.assertAlmostEqual(d["band_gap_proxy_ev"], 0.48 * 0.7 + 1.6 * 0.3, places=2)

    def test_weighted_pool(self):
        space = DesignSpace(
            variables=[
                DesignVariable(name="w1", low=0, high=1),
                DesignVariable(name="w2", low=0, high=1),
            ],
            material_pool=["InGaAs", "InP"],
            composition_mode="weighted",
        )
        d = space.decode_individual([0.8, 0.2])
        self.assertIn("material_weights", d)


class TestSpaceBuilder(unittest.TestCase):
    def test_infer_from_mp_endmembers(self):
        ctx = InverseDesignContext(
            user_query="1550nm photodetector",
            objectives=[{"metric": "wavelength", "value": "1550", "unit": "nm"}],
            mp_prescreen=[
                {"formula": "InAs", "band_gap_ev": 0.35},
                {"formula": "GaAs", "band_gap_ev": 1.42},
            ],
            candidate_materials=[{"material": "InGaAs"}],
        )
        space = infer_design_space_from_context(ctx)
        self.assertEqual(space.composition_mode, "vegard_binary")


class TestBandgapScore(unittest.TestCase):
    def test_fit_at_target(self):
        wl = 1550.0
        eg = photon_energy_ev(wl)
        score = bandgap_fit_score(eg, wl)
        self.assertGreater(score, 0.9)


class TestStrainedBandgap(unittest.TestCase):
    def test_strained_decode_increases_gap_under_compression(self):
        ds_dict = gesn_strained_1550nm_design_space()
        space = DesignSpace.from_dict(ds_dict)
        # gene 0 -> x_sn low=0.15; gene 1 -> eps low=-3.5
        d_compress = space.decode_individual([0.0, 0.0])
        d_less = space.decode_individual([0.0, 1.0])
        self.assertLess(d_compress["strain_percent"], d_less["strain_percent"])
        self.assertGreater(
            float(d_compress["band_gap_proxy_ev"]),
            float(d_less["band_gap_proxy_ev"]),
        )

    def test_kg_point_near_target_with_strain(self):
        space = DesignSpace.from_dict(gesn_strained_1550nm_design_space())
        # x_sn=0.22 -> (0.22-0.15)/(0.28-0.15)=0.538; eps=-1.5% -> ( -1.5+3.5)/(2.5)=0.8
        g_sn = (0.22 - 0.15) / (0.28 - 0.15)
        g_eps = (-1.5 - (-3.5)) / ((-0.2) - (-3.5))
        d = space.decode_individual([g_sn, g_eps])
        self.assertAlmostEqual(d["variables"]["x_sn"], 0.22, places=2)
        self.assertAlmostEqual(d["variables"]["eps_biaxial_percent"], -1.5, places=2)
        eg = float(d["band_gap_proxy_ev"])
        target = photon_energy_ev(1550.0)
        self.assertGreater(eg, 0.5)
        self.assertLess(abs(eg - target), 0.25)

    def test_bandgap_model_configurable(self):
        model = gesn_strained_bandgap_model(strain_coeff=-0.1)
        self.assertEqual(model["strain_to_eg_ev_per_percent"], -0.1)


@unittest.skipUnless(
    __import__("importlib").util.find_spec("pymoo") is not None,
    "需要 pymoo: pip install pymoo",
)
class TestGAOptimizer(unittest.TestCase):
    def test_run_small_ga(self):
        from ga.optimizer import GAConfig, run_ga_optimization

        ctx = InverseDesignContext(
            user_query="optimize alloy for 1550nm",
            objectives=[{"metric": "wavelength", "value": "1550", "unit": "nm"}],
            mp_prescreen=[
                {"formula": "A", "band_gap_ev": 0.5},
                {"formula": "B", "band_gap_ev": 1.5},
            ],
        )
        cfg = GAConfig(population_size=12, generations=5, seed=1)
        result = run_ga_optimization(ctx, ga_config=cfg)
        self.assertGreater(len(result.pareto_front), 0)
        self.assertIn("design", result.pareto_front[0])

    def test_run_strained_gesn_ga(self):
        from ga.optimizer import GAConfig, run_ga_optimization

        ctx = InverseDesignContext(
            user_query="1550nm GeSn strained",
            objectives=[{"metric": "wavelength", "value": "1550", "unit": "nm"}],
            design_space=gesn_strained_1550nm_design_space(),
            semantic_query="GeSn MBE strain",
        )
        cfg = GAConfig(population_size=16, generations=8, seed=2)
        result = run_ga_optimization(ctx, ga_config=cfg)
        self.assertGreater(len(result.pareto_front), 0)
        best = result.pareto_front[0]["design"]
        self.assertIn("band_gap_proxy_ev", best)
        self.assertIn("strain_percent", best)


if __name__ == "__main__":
    unittest.main()
