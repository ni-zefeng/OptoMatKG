#!/usr/bin/env python
"""
KG 候选 → GA 优化（可选应变设计空间）→ Quantum ESPRESSO 输入文件。

用法（matllm 环境）:
  python scripts/run_ga_qe_pipeline.py
  python scripts/run_ga_qe_pipeline.py --preset gesn_strained_1550nm
  python scripts/run_ga_qe_pipeline.py --no-strain
  python scripts/run_ga_qe_pipeline.py --context-json path/to/context.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ga.optimizer import GAConfig, run_ga_optimization
from ga.presets import gesn_strained_1550nm_design_space, load_preset
from ga.design_space import DesignSpace
from ga.bandgap_proxy import compute_bandgap_proxy
from kg.design_context import InverseDesignContext
from qe.input_writer import write_pw_scf_inputs
from qe.structure_builder import build_gesn_diamond_structure, structure_to_qe_spec


def build_gesn_context(
    *,
    strained: bool = True,
    sn_hint: float = 0.22,
    strain_hint: float = -1.5,
) -> InverseDesignContext:
    """基于 KG 候选构建 GA 上下文（默认含双轴应变变量）。"""
    design_space = (
        gesn_strained_1550nm_design_space()
        if strained
        else {
            "composition_mode": "vegard_binary",
            "vegard_endmembers": [
                {"formula": "Ge", "band_gap_ev": 0.66},
                {"formula": "Sn", "band_gap_ev": 0.0},
            ],
            "variables": [
                {
                    "name": "x_sn",
                    "kind": "continuous",
                    "low": 0.15,
                    "high": 0.28,
                    "description": "Sn fraction",
                }
            ],
            "material_pool": ["Ge", "Sn"],
            "process_choices": ["MBE"],
            "bandgap_model": {"type": "vegard_binary", "alloy_variable": "x_sn"},
            "metadata": {"system": "GeSn", "substrate": "Ge", "kg_sn_hint": sn_hint},
        }
    )
    if strained and isinstance(design_space, dict):
        design_space.setdefault("metadata", {})["kg_strain_hint_percent"] = strain_hint

    return InverseDesignContext(
        user_query=(
            "300K 1550nm photodetector, D* > 5e10 Jones, response time < 50ps, "
            "dark current < 1nA, GeSn MBE PIN on Ge substrate with biaxial strain"
        ),
        objectives=[
            {"metric": "wavelength", "value": "1550", "unit": "nm"},
            {"metric": "specific detectivity", "value": "5e10", "unit": "Jones"},
        ],
        candidate_materials=[
            {"material": "GeSn", "score": 0.7444},
            {"material": "GeSnSi", "score": 0.7444},
            {"material": "Ge", "score": 0.7444},
        ],
        mp_prescreen=[
            {"formula": "Ge", "band_gap_ev": 0.66},
            {"formula": "Sn", "band_gap_ev": 0.0},
        ],
        semantic_query="1550nm photodetector GeSn MBE PIN strain engineering Ge substrate",
        metric_keywords="photodetector,detectivity,wavelength,MBE,strain",
        design_space=design_space,
    )


def pick_top_compositions(pareto: list, *, top_n: int = 3) -> list[dict]:
    if not pareto:
        return []
    return sorted(
        pareto,
        key=lambda r: r.get("objectives", {}).get("bandgap_mismatch", 1.0),
    )[:top_n]


def _var(design: dict, *names: str, default: float | None = None) -> float | None:
    vars_ = design.get("variables") or {}
    for n in names:
        if n in vars_:
            return float(vars_[n])
    return default


def strain_label(eps_percent: float) -> str:
    sign = "m" if eps_percent < 0 else "p"
    return f"eps{sign}{abs(eps_percent):.2f}".replace(".", "p")


def run_label(x_sn: float, eps_percent: float | None) -> str:
    base = f"GeSn_x{x_sn:.3f}".replace(".", "p")
    if eps_percent is None:
        return base
    return f"{base}_{strain_label(eps_percent)}"


def _ensure_kg_benchmark(
    compositions: list,
    *,
    strained: bool,
    x_sn: float = 0.22,
    strain_percent: float = -1.5,
) -> list:
    """若 Pareto 中无 KG 推荐点，追加对照。"""
    for row in compositions:
        d = row.get("design") or row
        xs = _var(d, "x_sn", "x")
        if xs is None or abs(xs - x_sn) > 0.02:
            continue
        if strained:
            eps = _var(d, "eps_biaxial_percent", "strain_percent", "eps", default=0.0)
            if eps is not None and abs(eps - strain_percent) < 0.3:
                return compositions
        else:
            return compositions
    variables = {"x_sn": x_sn}
    if strained:
        variables["eps_biaxial_percent"] = strain_percent
    compositions.append({"design": {"variables": variables}, "source": "kg_recommendation"})
    return compositions


def run_pipeline(
    ctx: InverseDesignContext,
    *,
    out_root: Path,
    top_n: int = 3,
    skip_ga: bool = False,
    manual_design: dict | None = None,
    strained: bool = True,
) -> dict:
    manifest: dict = {
        "user_query": ctx.user_query,
        "design_space": ctx.design_space,
        "ga_results": [],
        "qe_runs": [],
        "strained_ga": strained,
    }

    if skip_ga and manual_design:
        if manual_design.get("variables") and ctx.design_space:
            space = DesignSpace.from_dict(ctx.design_space)
            bg = compute_bandgap_proxy(manual_design["variables"], space)
            manual_design = {**manual_design, **bg}
        compositions = [{"design": manual_design, "source": "manual"}]
        manifest["note"] = "GA skipped; manual design"
    else:
        ga_cfg = GAConfig(population_size=40, generations=30)
        result = run_ga_optimization(ctx, ga_config=ga_cfg)
        ctx.ga_results = result.pareto_front
        ctx.ga_summary = result.to_dict()
        manifest["ga_summary"] = result.to_dict()
        manifest["ga_results"] = result.pareto_front
        compositions = pick_top_compositions(result.pareto_front, top_n=top_n)
        compositions = _ensure_kg_benchmark(
            compositions,
            strained=strained,
            x_sn=0.22,
            strain_percent=-1.5,
        )

    out_root.mkdir(parents=True, exist_ok=True)
    out_root = out_root.resolve()

    for i, row in enumerate(compositions):
        design = row.get("design") or row
        x_sn = _var(design, "x_sn", "x", default=0.22)
        eps = _var(design, "eps_biaxial_percent", "strain_percent", "eps", default=0.0)
        if not strained:
            eps = 0.0

        label = run_label(float(x_sn), float(eps) if strained else None)
        run_dir = out_root / label

        struct = build_gesn_diamond_structure(
            float(x_sn),
            biaxial_strain_percent=float(eps or 0.0),
        )
        spec = structure_to_qe_spec(
            struct,
            float(x_sn),
            biaxial_strain_percent=float(eps or 0.0),
        )
        pw_path = write_pw_scf_inputs(spec, run_dir)

        scores = (design.get("scores") or row.get("scores") or {})
        entry = {
            "rank": i + 1,
            "sn_fraction": x_sn,
            "eps_biaxial_percent": eps,
            "band_gap_proxy_ev": design.get("band_gap_proxy_ev") or scores.get("band_gap_ev"),
            "band_gap_bulk_ev": design.get("band_gap_bulk_ev"),
            "target_photon_ev": 0.8,
            "formula": spec.formula,
            "nat": spec.nat,
            "qe_dir": str(run_dir.relative_to(ROOT.resolve())),
            "pw_in": str(pw_path.relative_to(ROOT.resolve())),
            "source": row.get("source", "ga_pareto"),
        }
        if row.get("objectives"):
            entry["ga_objectives"] = row["objectives"]
        manifest["qe_runs"].append(entry)

    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="GeSn GA (+strain) + QE pipeline")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "outputs" / "qe_runs" / "gesn_1550nm_strained_ga",
        help="输出目录",
    )
    parser.add_argument("--top", type=int, default=3, help="Pareto Top-N")
    parser.add_argument(
        "--preset",
        type=str,
        default="gesn_strained_1550nm",
        help="设计空间预设名（见 ga/presets/）",
    )
    parser.add_argument(
        "--context-json",
        type=Path,
        default=None,
        help="InverseDesignContext JSON（优先于内置 GeSn 场景）",
    )
    parser.add_argument(
        "--no-strain",
        action="store_true",
        help="使用旧版仅 Sn 分数的 design_space",
    )
    parser.add_argument("--sn", type=float, default=None, help="跳过 GA，指定 Sn 分数")
    parser.add_argument("--eps", type=float, default=None, help="跳过 GA，指定双轴应变 %%")
    parser.add_argument("--skip-ga", action="store_true", help="跳过 GA")
    args = parser.parse_args()

    strained = not args.no_strain
    if args.context_json:
        ctx = InverseDesignContext.from_json(args.context_json.read_text(encoding="utf-8"))
        strained = bool(
            (ctx.design_space or {}).get("bandgap_model", {}).get("type", "").startswith("strained")
            or any(
                v.get("name") == "eps_biaxial_percent"
                for v in (ctx.design_space or {}).get("variables") or []
            )
        )
    else:
        ctx = build_gesn_context(strained=strained)
        if strained and args.preset:
            try:
                ctx.design_space = load_preset(args.preset)
            except FileNotFoundError:
                pass

    manual = None
    if args.skip_ga or args.sn is not None:
        manual = {"variables": {"x_sn": args.sn if args.sn is not None else 0.22}}
        if strained:
            manual["variables"]["eps_biaxial_percent"] = (
                args.eps if args.eps is not None else -1.5
            )

    manifest = run_pipeline(
        ctx,
        out_root=args.out,
        top_n=args.top,
        skip_ga=args.skip_ga or args.sn is not None,
        manual_design=manual,
        strained=strained,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"\n完成。QE 输入: {args.out}")
    if strained:
        print("应变 GA 已启用：优化变量 x_sn + eps_biaxial_percent")


if __name__ == "__main__":
    main()
