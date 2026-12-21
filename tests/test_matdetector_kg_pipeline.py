"""
MatDetector + 逆向设计 KG 流水线单元测试。

默认只跑 Mock 测试。要测本地模型 / Neo4j：改下面「本地开关」为 True 后，在 PyCharm 里直接 Run 本文件即可。
"""

from __future__ import annotations

import json
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

# 保证项目根在 path
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# =============================================================================
# 本地开关（改这里即可，不必在 PyCharm 里配环境变量）
# =============================================================================
RUN_MATDETECTOR_TESTS = True  # True：加载 D:\模型\matdetector 并跑 TestMatDetectorIntegration
RUN_NEO4J_TESTS = True       # True：连接 Neo4j 并跑 TestNeo4jPipelineIntegration

MATDETECTOR_PATH = r"D:\模型\matdetector"  # 模型目录；None 则用代码默认值

if RUN_MATDETECTOR_TESTS:
    os.environ["RUN_MATDETECTOR_TESTS"] = "1"
if RUN_NEO4J_TESTS:
    os.environ["RUN_NEO4J_TESTS"] = "1"
if MATDETECTOR_PATH:
    os.environ["MATDETECTOR_PATH"] = MATDETECTOR_PATH

from kg.inverse_design_pipeline import (
    InverseDesignPlan,
    run_inverse_design_retrieval,
    suggest_follow_up_agents,
)
from kg.matdetector_service import (
    MatDetectorEntities,
    heuristic_metric_terms,
    matdetector_available,
    parse_numeric_objectives,
)

PHOTODETECTOR_QUERY = (
    "我需要一种在300K、1550nm下工作的光电探测器，"
    "比探测率D*>5x10^11Jones，响应时间<50ps，暗电流<1nA，"
    "请你设计它的成分、结构和工艺。"
)


class TestParseObjectives(unittest.TestCase):
    def test_photodetector_objectives(self):
        objs = parse_numeric_objectives(PHOTODETECTOR_QUERY)
        names = {o["metric"] for o in objs}
        self.assertIn("specific detectivity", names)
        self.assertIn("response time", names)
        self.assertIn("dark current", names)
        self.assertIn("wavelength", names)
        self.assertIn("temperature", names)

        d_star = next(o for o in objs if o["metric"] == "specific detectivity")
        self.assertEqual(d_star["op"], ">")
        self.assertGreaterEqual(d_star["value"], 5e10)

    def test_heuristic_metrics(self):
        terms = heuristic_metric_terms(PHOTODETECTOR_QUERY)
        self.assertTrue(any("detectivity" in t.lower() or "jones" in t.lower() for t in terms))
        self.assertTrue(any("1550" in t for t in terms))


class TestInverseDesignPlan(unittest.TestCase):
    def test_plan_from_query(self):
        plan = InverseDesignPlan.from_user_query(PHOTODETECTOR_QUERY, topk=15)
        self.assertIn("detectivity", plan.metric_keywords.lower())
        self.assertGreaterEqual(len(plan.objectives), 3)
        self.assertEqual(plan.topk, 15)


class TestPipelineWithMockKG(unittest.TestCase):
    def _mock_kg(self, material_keywords: str = ""):
        sample = [
            {
                "doi": "10.1002/example",
                "device_name": "InGaAs photodetector",
                "system_name": "PD",
                "materials": ["InGaAs"],
                "processes": ["mesa etching"],
                "performances": [
                    {
                        "name": "specific detectivity",
                        "value": "1e10",
                        "value_numeric": 1e10,
                        "unit": "Jones",
                    }
                ],
                "characterizations": [],
                "material_properties": [],
            }
        ]

        def search(params):
            if material_keywords and not params.get("material_keywords"):
                return json.dumps([])
            return json.dumps(sample)

        return search

    def test_kg_first_hit_skips_matdetector(self):
        mock_search = MagicMock(return_value=json.dumps([{"doi": "x", "materials": ["GaAs"]}]))

        with patch("kg.matdetector_service.matdetector_available", return_value=True):
            result = run_inverse_design_retrieval(
                PHOTODETECTOR_QUERY,
                kg_search=mock_search,
                min_kg_hits=1,
                use_llm_normalizer=False,
            )

        self.assertEqual(result.hit_count, 1)
        self.assertEqual(result.stages, ["kg_keyword_search"])
        mock_search.assert_called_once()

    def test_kg_miss_triggers_matdetector_retry(self):
        calls = {"n": 0}

        def search(params):
            calls["n"] += 1
            if calls["n"] == 1:
                return json.dumps([])
            return json.dumps(
                [
                    {
                        "doi": "10.1/after-matdetector",
                        "materials": ["InGaAs"],
                        "performances": [],
                        "processes": [],
                        "characterizations": [],
                        "material_properties": [],
                    }
                ]
            )

        fake_entities = MatDetectorEntities(
            material_names=["InGaAs"], material_formulas=[]
        )
        fake_svc = MagicMock()
        fake_svc.extract_entities.return_value = fake_entities

        with patch("kg.matdetector_service.matdetector_available", return_value=True):
            result = run_inverse_design_retrieval(
                PHOTODETECTOR_QUERY,
                kg_search=search,
                matdetector=fake_svc,
                min_kg_hits=1,
                use_llm_normalizer=False,
                use_matdetector_fallback=True,
            )

        self.assertEqual(result.hit_count, 1)
        self.assertIn("matdetector_expand_materials", result.stages)
        self.assertIn("kg_keyword_search_retry", result.stages)
        fake_svc.extract_entities.assert_called_once_with(PHOTODETECTOR_QUERY)

    def test_empty_evidence_suggests_mp_agent(self):
        mock_search = MagicMock(return_value=json.dumps([]))

        with patch("kg.matdetector_service.matdetector_available", return_value=False):
            result = run_inverse_design_retrieval(
                PHOTODETECTOR_QUERY,
                kg_search=mock_search,
                use_matdetector_fallback=False,
            )

        self.assertEqual(result.hit_count, 0)
        self.assertIn("KGInverseDesignAgent", result.follow_up_agents)


class TestFollowUpAgents(unittest.TestCase):
    def test_suggests_ga_when_candidates_present(self):
        agents = suggest_follow_up_agents(
            evidence=[{"materials": ["InGaAs"], "material_properties": []}],
            entities=None,
            objectives=[{"metric": "wavelength", "op": "=", "value": 1550}],
            candidate_materials=[{"material": "GeSn"}],
        )
        self.assertIn("GAAgent", agents)
        self.assertIn("KGInverseDesignAgent", agents)


@unittest.skipUnless(
    os.getenv("RUN_MATDETECTOR_TESTS", "").lower() in ("1", "true", "yes"),
    "设置 RUN_MATDETECTOR_TESTS=1 以运行本地 MatDetector",
)
class TestMatDetectorIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not matdetector_available():
            raise unittest.SkipTest("未找到 MatDetector 目录（MATDETECTOR_PATH）")
        cls.service = __import__(
            "kg.matdetector_service", fromlist=["MatDetectorService"]
        ).MatDetectorService()
        cls.service.load()

    def test_extract_on_photodetector_sentence(self):
        text = (
            "InGaAs photodetector at 1550 nm with high specific detectivity D* "
            "and low dark current."
        )
        ent = self.service.extract_entities(text)
        # 至少应识别出 InGaAs 或 photodetector 片段之一（取决于训练域）
        self.assertTrue(
            ent.all_material_terms() or ent.material_names or ent.material_formulas,
            msg=f"entities={ent}",
        )

    def test_entities_merge_csv(self):
        ent = MatDetectorEntities(material_names=["InGaAs", "GaAs"], material_formulas=[])
        self.assertIn("InGaAs", ent.as_keywords_csv())


@unittest.skipUnless(
    os.getenv("RUN_NEO4J_TESTS", "").lower() in ("1", "true", "yes"),
    "设置 RUN_NEO4J_TESTS=1 以运行 Neo4j 集成",
)
class TestNeo4jPipelineIntegration(unittest.TestCase):
    def test_full_pipeline_against_local_kg(self):
        result = run_inverse_design_retrieval(PHOTODETECTOR_QUERY, min_kg_hits=0)
        self.assertIsInstance(result.evidence, list)
        self.assertIn("kg_keyword_search", result.stages)
        print(f"stages={result.stages} hits={result.hit_count}")
        print(f"follow_up={result.follow_up_agents}")


if __name__ == "__main__":
    unittest.main()
