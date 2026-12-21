"""
L3 工程路线：独立于 KG 闭包，始终给出可流片/可采购的备选路径。

L1 = KG 文献审计（诚实、保守）
L3 = 工程假设（GA 代理、商用 benchmark），不因 KG 缺数据而消失
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from kg.device_relevance import detect_application_domain
from kg.material_universe import target_wavelength_nm


def _gesn_from_ga(ga_pack: Optional[dict]) -> Optional[dict]:
    if not ga_pack or ga_pack.get("status") != "ok":
        return None
    best = ga_pack.get("best_single") or {}
    design = best.get("design") or {}
    scores = best.get("scores") or {}
    proxies = scores.get("device_proxies") or {}
    vars_ = design.get("variables") or {}
    return {
        "formula": design.get("formula_label") or design.get("formula"),
        "band_gap_ev": design.get("band_gap_proxy_ev"),
        "variables": vars_,
        "proxies": proxies,
        "meets_device_targets": scores.get("meets_device_targets"),
        "all_device_targets_met": scores.get("all_device_targets_met"),
        "preset": ga_pack.get("preset"),
    }


def build_engineering_routes(
    user_query: str,
    objectives: Sequence[dict],
    *,
    ga_pack: Optional[dict] = None,
    material_proposal: Optional[dict] = None,
    lang: str = "en",
) -> Dict[str, Any]:
    """构建 L3 工程路线（与 KG 是否覆盖无关）。"""
    domain = detect_application_domain(user_query)
    wl = target_wavelength_nm(objectives, user_query)
    routes: List[dict] = []

    gesn_ga = _gesn_from_ga(ga_pack)
    n_pass = (material_proposal or {}).get("n_pass")

    if domain == "photodetector" and (wl is None or 1200 <= wl <= 2000):
        gesn_route: dict = {
            "id": "gesn_waveguide_l3",
            "layer": "L3_engineering",
            "title": "GeSn strained waveguide PIN (GA / physics route)",
            "kg_dependency": "low",
            "compatibility_note": (
                "Do not co-grow with III-V QD on same stack; "
                "standalone GeSn on Ge/Si is a valid fabrication path."
            ),
            "caveats": [
                "Dark current likely > 1 nA unless micro-area (<10 µm) + passivation or APD gain",
                "Proxy models need TCAD / literature calibration (e.g. waveguide GeSn PD papers)",
            ],
            "actions": [
                "MBE/CVD Ge1-xSnx near GA optimum; waveguide PIN with narrow depletion",
                "Search non-KG fab literature (e.g. Ghent OPTICA waveguide GeSn PD)",
            ],
        }
        if gesn_ga:
            gesn_route["ga_result"] = gesn_ga
        elif n_pass:
            gesn_route["note"] = "Material proposal validated Ge/Sn; run GA for composition + W/L/A"
        routes.append(gesn_route)

        routes.append(
            {
                "id": "commercial_ingaas_apd",
                "layer": "L3_benchmark",
                "title": "Commercial InGaAs/InP PIN or APD (procurement baseline)",
                "kg_dependency": "none",
                "representative_specs": {
                    "dark_current": "~pA–nA (vendor datasheet)",
                    "bandwidth": "~10 GHz (~35 ps class)",
                    "responsivity": "~0.85–0.95 A/W @ 1550 nm",
                    "detectivity": "often > 5×10¹¹ Jones (vendor)",
                },
                "caveats": [
                    "Not a KG literature novelty route",
                    "Lattice-matched In₀.₅₃Ga₀.₄₇As absorbs 1550 nm; fixed composition",
                ],
                "actions": [
                    "Use as performance floor vs novel GeSn experiments",
                    "Examples: Hamamatsu G8931-20 or OSI InGaAs PIN/APD; reverse bias per datasheet (~1–5 V typical)",
                ],
            }
        )

    routes.append(
        {
            "id": "kg_literature_audit",
            "layer": "L1_kg_audit",
            "title": "KG partial-match leaders (literature audit only — not fab recommendation)",
            "kg_dependency": "full",
            "caveats": [
                "Leaders may be QD / PL / MWIR QDIP — check route_feasibility penalties",
                "Absence in KG ≠ physical impossibility for GeSn or commercial III-V",
            ],
            "actions": [
                "Use for gap table and citation anchors",
                "Do not treat as sole fabrication priority when engineering routes exist",
            ],
        }
    )

    return {
        "domain": domain,
        "target_wavelength_nm": wl,
        "routes": routes,
        "guidance": (
            "L1 KG audit can conclude 'no single DOI meets all targets' while L3 routes "
            "remain actionable. Compatibility rules forbid stacked epitaxy, not standalone GeSn."
        ),
    }


def format_engineering_routes_markdown(
    pack: Dict[str, Any],
    *,
    lang: str = "en",
) -> str:
    routes = pack.get("routes") or []
    if not routes:
        return "_No engineering routes generated._"

    if lang == "en":
        lines = [
            "#### Engineering routes (L3 — **independent of KG closure**)",
            "_KG audit may say 'no data'; these paths remain for fabrication/procurement._",
            "",
        ]
        for i, r in enumerate(routes, 1):
            layer = r.get("layer", "—")
            lines.append(f"**{i}. [{layer}] {r.get('title', '—')}**")
            if r.get("compatibility_note"):
                lines.append(f"- Compatibility: {r['compatibility_note']}")
            for c in r.get("caveats") or []:
                lines.append(f"- ⚠ {c}")
            ga = r.get("ga_result")
            if ga:
                px = ga.get("proxies") or {}
                vars_ = ga.get("variables") or {}
                comp = ", ".join(
                    f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                    for k in ("x_sn", "eps_biaxial_percent", "W_depl_nm", "L_wg_um", "A_active_um2")
                    if k in vars_
                )
                lines.append(
                    f"- GA composition/structure: `{ga.get('formula')}` | Eg≈{ga.get('band_gap_ev')} eV"
                )
                if comp:
                    lines.append(f"- GA variables: {comp}")
                lines.append(
                    f"- GA proxies: τ≈{px.get('response_time_ps', '—')} ps | "
                    f"Id≈{px.get('dark_current_nA', '—')} nA | "
                    f"D*≈{px.get('detectivity_Jones', '—')} Jones"
                )
                if ga.get("all_device_targets_met") is False:
                    lines.append("- GA proxy: **not all device targets met** — expected for GeSn")
            specs = r.get("representative_specs")
            if specs:
                lines.append(
                    "- Benchmark: "
                    + "; ".join(f"{k}: {v}" for k, v in specs.items())
                )
            for a in r.get("actions") or []:
                lines.append(f"- → {a}")
            lines.append("")
        return "\n".join(lines).strip()

    lines = [
        "#### 工程路线（L3 — **不依赖 KG 闭包**）",
        "_KG 审计可说「无数据」；以下路径仍可用于外延/采购决策。_",
        "",
    ]
    for i, r in enumerate(routes, 1):
        lines.append(f"**{i}. [{r.get('layer')}] {r.get('title', '—')}**")
        for c in r.get("caveats") or []:
            lines.append(f"- ⚠ {c}")
        lines.append("")
    return "\n".join(lines).strip()
