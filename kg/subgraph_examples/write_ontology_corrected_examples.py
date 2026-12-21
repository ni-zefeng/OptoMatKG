#!/usr/bin/env python
"""Write ontology-corrected figure examples (canonical drawing rules)."""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent

# Canonical rules (for manuscript figures), as clarified by the user:
# 1. Characterization = test technique/instrument ONLY (XPS, XRD, photocurrent).
# 2. Property = intrinsic material attributes (band structure, resistivity, bandgap...).
# 3. Material -[:HAS_STRUCTURE]-> Structure (micro/nano morphology).
# 4. Property|Performance -[:TEST_BY]-> Characterization  (not System HAS_CHARACTERIZATION).
# 5. Every Material in the drawn subgraph should have a Property (and preferably TEST_BY) chain.

EXAMPLES = [
    {
        "id": "A",
        "title": "Heterojunction photodetector (ontology-corrected)",
        "doi": "10.1002/adfm.201504464",
        "note": (
            "Rewritten for figure drawing under the canonical 10-type ontology. "
            "Neo4j import currently attaches Structure under Device and Characterization under System; "
            "this example uses the manuscript closed chain for illustration."
        ),
        "tree": """Study (10.1002/adfm.201504464)
  ├─[HAS_PROCESS]→ Process (Magnetron Sputtering & Annealing)
  ├─[HAS_PROCESS]→ Process (Hydrothermal Growth)
  ├─[HAS_PROCESS]→ Process (Chemical Etching)
  ├─[HAS_PROCESS]→ Process (Electrode Deposition)
  └─[HAS_SYSTEM]→ System (Photodetector: n-Si(111)/TiO₂ Nanorod Arrays Heterojunction PD)
       ├─[CONSIST_OF]→ Material (n-Si(111) Wafer | mp-149)
       │    ├─[HAS_PROPERTY]→ Property (Electrical resistivity: 8–13 Ω·cm)
       │    │    └─[TEST_BY]→ Characterization (Four-probe / wafer datasheet)
       │    └─[HAS_PROPERTY]→ Property (Doping type: n-type, As-doped)
       ├─[CONSIST_OF]→ Material (TiO₂ | mp-2657)
       │    ├─[HAS_STRUCTURE]→ Structure (Nanorod array on Si)
       │    ├─[HAS_PROPERTY]→ Property (Seed-layer thickness: ~100–200 nm)
       │    │    └─[TEST_BY]→ Characterization (SEM / profile metrology)
       │    └─[HAS_PROPERTY]→ Property (Valence-band offset ΔE_V: ~2.5 eV)
       │         └─[TEST_BY]→ Characterization (XPS)
       ├─[CONSIST_OF]→ Material (Ag Electrodes | mp-124)
       │    └─[HAS_PROPERTY]→ Property (Active electrode area: 25 mm²)
       │         └─[TEST_BY]→ Characterization (Geometric design / deposition mask)
       ├─[HAS_PERFORMANCE]→ Performance (Responsivity: >0.1 A W⁻¹ @ −4 V)
       │    └─[TEST_BY]→ Characterization (Photocurrent measurement)
       └─[HAS_PERFORMANCE]→ Performance (EQE: >40 % @ −4 V)
            └─[TEST_BY]→ Characterization (Photocurrent measurement)""",
        "fixes_vs_previous": [
            "Band structure / XPS interface results → Property (ΔE_V), technique → Characterization (XPS)",
            "Nanorod morphology split out as Structure under Material (TiO₂)",
            "Ag electrodes given Property + TEST_BY chain",
            "Removed System-HAS_CHARACTERIZATION; all techniques hang from Property/Performance via TEST_BY",
        ],
    },
    {
        "id": "B",
        "title": "AlGaAs/GaAs TJS LED (ontology-checked)",
        "doi": "10.1002/crat.2170270306",
        "note": "Original clean example B already largely obeyed device-level System; corrected Structure/TEST_BY ends.",
        "tree": """Study (10.1002/crat.2170270306)
  ├─[HAS_PROCESS]→ Process (Liquid Phase Epitaxy)
  ├─[HAS_PROCESS]→ Process (Photolithography / Wet Etching)
  └─[HAS_SYSTEM]→ System (LED: Direct-connecting AlGaAs/GaAs TJS LED)
       ├─[CONSIST_OF]→ Material (GaAs active / substrate | mp-2534)
       │    ├─[HAS_STRUCTURE]→ Structure (Five-layer TJS stack)
       │    └─[HAS_PROPERTY]→ Property (Bandgap: 1.42 eV)
       │         └─[TEST_BY]→ Characterization (Optical / I–V spectroscopy)
       ├─[CONSIST_OF]→ Material (AlGaAs cladding | mp-2172)
       │    └─[HAS_PROPERTY]→ Property (Role: lower cladding layer)
       ├─[CONSIST_OF]→ Material (SiO₂ film)
       │    └─[HAS_PROPERTY]→ Property (Passivation / isolation film)
       ├─[HAS_PERFORMANCE]→ Performance (Light-output power: >3 mW/facet)
       │    └─[TEST_BY]→ Characterization (Optical power meter / L–I)
       └─[HAS_PERFORMANCE]→ Performance (Breakdown voltage: ~6.5 V)
            └─[TEST_BY]→ Characterization (I–V curve)""",
        "fixes_vs_previous": [
            "Cross-sectional morphology moved from Characterization → Structure",
            "TEST_BY ends at Characterization (technique), not free text dumped into System",
        ],
    },
    {
        "id": "C",
        "title": "AlGaInN blue–violet laser diode (ontology-checked)",
        "doi": "10.1002/pssa.200303325",
        "note": "Facet coating remains Characterization only when used as TEST_BY technique/process-metrology, not as a System dump.",
        "tree": """Study (10.1002/pssa.200303325)
  ├─[HAS_PROCESS]→ Process (Facets coating: AR / HR films)
  ├─[HAS_PROCESS]→ Process (p-side-down mount on AlN / Cu heatsink)
  └─[HAS_SYSTEM]→ System (Laser: AlGaInN blue–violet LD, 10 µm stripe on GaN)
       ├─[CONSIST_OF]→ Material (GaN substrate | mp-804)
       │    ├─[HAS_STRUCTURE]→ Structure (Single broad-area 10 µm stripe cavity)
       │    └─[HAS_PROPERTY]→ Property (Substrate thickness: 325 µm)
       │         └─[TEST_BY]→ Characterization (Metrology / SEM)
       ├─[CONSIST_OF]→ Material (AlGaInN epi / chip layers | mp-661)
       │    └─[HAS_PROPERTY]→ Property (Acceptor activation energy: 0.9 eV)
       ├─[HAS_PERFORMANCE]→ Performance (Threshold current I_th: 0.14 A)
       │    └─[TEST_BY]→ Characterization (L–I–V measurement)
       ├─[HAS_PERFORMANCE]→ Performance (Slope efficiency: 1.1 W/A)
       │    └─[TEST_BY]→ Characterization (L–I–V measurement)
       └─[HAS_PERFORMANCE]→ Performance (Operating point: 1.06 A / 5.79 V @ 0.94 W)
            └─[TEST_BY]→ Characterization (L–I–V measurement)""",
        "fixes_vs_previous": [
            "Stripe / cavity geometry → Structure under Material",
            "Facet AR/HR kept as Process (fabrication), not Characterization content dump",
            "All Performance metrics TEST_BY L–I–V Characterization",
        ],
    },
]


def main() -> None:
    md = [
        "# Ontology-corrected KG figure examples\n",
        "## Drawing rules (canonical)\n",
        "| Entity | Stores | Must NOT store |",
        "| --- | --- | --- |",
        "| **Characterization** | Test technique / instrument (XPS, XRD, photocurrent) | Measured attribute results (band structure, phase names as properties) |",
        "| **Property** | Intrinsic material attributes | Device metrics under bias / wavelength |",
        "| **Structure** | Micro/nano morphology (nanorod array, MQW stack, stripe cavity) | Chemical identity of the material |",
        "| **Performance** | Device metrics under conditions | Pure material intrinsic constants |",
        "| **Measurement** *(if shown)* | Standardized numeric record row | Method name alone |",
        "",
        "## Edge rules\n",
        "- `Material -[:HAS_STRUCTURE]-> Structure`",
        "- `Material -[:HAS_PROPERTY]-> Property`",
        "- `Property|Performance -[:TEST_BY]-> Characterization`",
        "- **Forbidden for figures:** `System -[:HAS_CHARACTERIZATION]-> …`",
        "- Every drawn Material should carry at least one Property (+ TEST_BY when known)",
        "",
        "## Neo4j vs figure ontology (important)\n",
        "Current large graph import often uses `Device-HAS_STRUCTURE` and `System-HAS_CHARACTERIZATION`, "
        "with `TEST_BY` ending at `Measurement`. For **manuscript figure examples**, we follow the "
        "canonical closed chain above (aligned with your corrections and the paper text "
        "`Material → Structure → Property → Performance`).\n",
    ]

    json_out = []
    for ex in EXAMPLES:
        md.append(f"## Example {ex['id']}: {ex['title']}\n")
        md.append(f"- **DOI**: `{ex['doi']}`")
        md.append(f"- **Note**: {ex['note']}")
        md.append("- **Fixes vs previous draft**:")
        for f in ex["fixes_vs_previous"]:
            md.append(f"  - {f}")
        md.append("\n```")
        md.append(ex["tree"])
        md.append("```\n")
        json_out.append(ex)

    (OUT / "clean_examples_ontology_corrected.md").write_text("\n".join(md), encoding="utf-8")
    (OUT / "clean_examples_ontology_corrected.json").write_text(
        json.dumps(json_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("wrote", OUT / "clean_examples_ontology_corrected.md")


if __name__ == "__main__":
    main()
