#!/usr/bin/env python
"""
CatGraphExtraction 端到端测试（改进版）

流程：
  PDF/全文 → 预处理 + Table/Figure 强制保留
  → 双路并行抽取（Chemical/Synthesis | Testing/Characterization）
  → 合并 + 后处理（DOI 注入、样品级 System 拆分）
  → Qwen 宽松评判 → 自动修正一轮 → 终稿 JSON

PyCharm：修改 RUN_* 后直接 Run。
  RUN_MODE = "single" | "batch"
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_PKG = Path(__file__).resolve().parent
ROOT = _PKG.parent.parent.parent
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from dotenv import load_dotenv

from catgraph_pipeline import (  # noqa: E402
    apply_judge_corrections,
    build_extraction_context,
    count_entities,
    extract_doi,
    extract_preserved_artifacts,
    merge_investigator_outputs,
    postprocess_extraction,
)

_LOCAL_ENV = ROOT / "tests" / "modelcompare" / ".env"
load_dotenv(_LOCAL_ENV if _LOCAL_ENV.is_file() else ROOT / ".env", override=True)
for _pv in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_pv, None)

# =============================================================================
RUN_MODE = "single"          # single | batch
RUN_JSON = Path(r"D:\2025年文献\10.1002adem.201200298.json")
RUN_PDF: Optional[Path] = Path(r"D:\2025年文献\10.1002adem.201200298.pdf")
RUN_PAPER_DIR = Path(r"D:\2025年文献")
PAPER_ID_EXCLUDE = {"test001"}


def discover_paper_ids(paper_dir: Optional[Path] = None, *, exclude: Optional[set] = None) -> List[str]:
    """从文献目录自动发现 PDF（无需配套 JSON）。"""
    root = paper_dir or RUN_PAPER_DIR
    skip = exclude if exclude is not None else PAPER_ID_EXCLUDE
    return sorted(p.stem for p in root.glob("*.pdf") if p.stem not in skip)


RUN_PAPER_IDS = discover_paper_ids()
RUN_OUTPUT_DIR: Optional[Path] = None
EXTRACTOR_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "qwen-plus")
MAX_INPUT_CHARS = 80_000
MAX_TOKENS = 8192
MAX_CORRECTION_ROUNDS = 1
# =============================================================================

PREPROCESS_SYSTEM = """\
You are a materials-science literature preprocessor.
Keep ONLY paragraphs relevant to THIS paper's:
- material/device systems, composition, microstructure
- synthesis / manufacturing / post-processing
- characterization methods and measured data
- intrinsic properties and performance metrics

ALWAYS preserve verbatim any Table or Figure caption blocks provided in [PRESERVED ...] sections.

Remove: affiliations, funding, generic unrelated theory, references list, copyright, headers/footers.

Output JSON ONLY:
{
  "doi": "if found else empty",
  "title": "paper title",
  "kept_sections": ["Abstract", "Experimental", ...],
  "removed_reasons": ["funding", "references", ...],
  "filtered_text": "relevant paragraphs (tables already preserved separately)"
}
"""

ONTOLOGY_BRIEF = """\
Ontology (one Study per paper, indexed by DOI):
- Study: a single paper indexed by unique DOI.
- System: overall material or device research configuration (morphology, service environment, functional attributes).
- Material: specific chemical components and structural classification.
- Process: manufacturing and post-processing operation steps.
- Device: finished optoelectronic component fabricated via recorded processes.
- Structure: micro- and nano-scale structural characteristics of materials/devices.
- Property: intrinsic material features.
- Characterization: experimental test methods.
- Performance: device output under specific working conditions.
- Measurement: standardized test data from characterization experiments.
"""

# 10 类本体 — 评判混淆矩阵 per_category 必须与之一一对应
ONTOLOGY_CATEGORY_KEYS = [
    "study",
    "system",
    "material",
    "process",
    "device",
    "structure",
    "property",
    "characterization",
    "performance",
    "measurement",
]

ONTOLOGY_CATEGORY_LABELS = {
    "study": "Study",
    "system": "System",
    "material": "Material",
    "process": "Process",
    "device": "Device",
    "structure": "Structure",
    "property": "Property",
    "characterization": "Characterization",
    "performance": "Performance",
    "measurement": "Measurement",
}

_PER_CAT_TEMPLATE = ",\n      ".join(
    f'"{k}": {{"tp": N, "fp": N, "fn": N}}' for k in ONTOLOGY_CATEGORY_KEYS
)

JUDGE_SYSTEM = (
    "You are a lenient LLM-as-judge for materials-science KG extraction quality.\n"
    + ONTOLOGY_BRIEF
    + f"""
Compare extraction JSON vs source text. This is the ONLY evaluation — no human gold labels.

LENIENT rules:
- Accept paraphrased entity names if the fact is grounded in source.
- Do NOT merge ontology types in per_category — use exactly these 10 keys:
  {", ".join(ONTOLOGY_CATEGORY_KEYS)}
- Flag only clear hallucinations, >5% numeric errors, or missing major sample systems / table rows.
- Score generously when most table metrics and sample IDs are captured.

Per-category counting guide (each grounded fact = one unit):
- study: DOI, title, objective correctness (typically tp=1 or fn=1 per paper if wrong/missing)
- system: each sample/system configuration (e.g. 11SiC, S1) — one fact per system
- material: each chemical component entry
- process: each synthesis/manufacturing step
- device: each finished device/test article entity
- structure: each micro/nano structure attribute
- property: each intrinsic material property (composition, d50, density, etc.)
- characterization: each experimental method/procedure (XRD, SEM, LFA, ...)
- performance: each device/output metric under conditions (sensitivity, conductivity, ...)
- measurement: each numeric test datum row (value+unit+conditions); distinct from performance when raw data vs derived metric

Output JSON ONLY:
{{
  "overall_pass": true/false,
  "score": 0-100,
  "summary": "...",
  "entity_coverage": {{
    "study": true/false,
    "systems": N,
    "materials": N,
    "processes": N,
    "devices": N,
    "structures": N,
    "properties": N,
    "characterizations": N,
    "performances": N,
    "measurements": N
  }},
  "issues": [{{"severity": "high|medium|low", "item": "...", "suggestion": "..."}}],
  "corrections": [
    {{"action": "add|fix|remove", "target": "node id or system name", "fixed": {{...}}}}
  ],
  "confusion_matrix": {{
    "tp": N,
    "fp": N,
    "fn": N,
    "per_category": {{
      {_PER_CAT_TEMPLATE}
    }}
  }},
  "stats": {{"nodes": N, "systems_found": N, "metrics_with_values": N}}
}}

Confusion matrix rules (LLM-as-judge):
- TP = extracted facts you accept as grounded (judge does NOT think wrong).
- FP = extracted facts you reject (hallucination, wrong number, wrong sample).
- FN = important grounded facts in source but missing from extraction.
- Sum of per_category tp/fp/fn should match overall tp/fp/fn.
- If unsure, lean lenient → count as TP.

Pass if score >= 85 and no high-severity FP. Provide corrections only for fixable gaps.
"""
)

SYNTH_INVESTIGATOR_SYSTEM = (
    "You are the Chemical/Synthesis Investigator for materials-science KG extraction.\n"
    + ONTOLOGY_BRIEF
    + """
Extract synthesis, composition, materials, processes, systems, devices, structures, and intrinsic properties.

Node types: Study, System, Material, Process, Device, Structure, Property

Output JSON ONLY:
{
  "study": {"doi": "...", "title": "...", "objective": "..."},
  "nodes": [{"id": "n1", "type": "...", "name": "...", "attributes": {...}}],
  "edges": [{"source": "n1", "target": "n2", "relation": "HAS_PROCESS|CONSISTS_OF|RAW_MATERIAL|..."}],
  "synthesis": [{"step_order": 1, "process_name": "...", "details": "..."}],
  "investigated_systems": [
    {
      "system_name": "EXACT sample ID from Table 1 (e.g. 11SiC, 22SiC — ONE system per row)",
      "components": [
        {"material_name": "ZrB2", "properties": [{"name": "volume fraction", "value": "...", "unit": "vol%"}]}
      ],
      "characterizations": [],
      "performances": [],
      "measurements": []
    }
  ]
}

Rules:
- ONE investigated_system per sample/composition row in tables (do NOT merge 11SiC/22SiC into one parent).
- Include all composition numbers from tables.
- Ground facts in text only.
"""
)

TEST_INVESTIGATOR_SYSTEM = (
    "You are the Testing/Characterization Investigator for materials-science KG extraction.\n"
    + ONTOLOGY_BRIEF
    + """
Extract characterization methods, performance metrics, and measurement data.

Node types: Characterization, Performance, Measurement, Property (measured), Structure

Output JSON ONLY:
{
  "study": {"doi": "...", "title": "...", "objective": "..."},
  "nodes": [{"id": "n1", "type": "...", "name": "...", "attributes": {...}}],
  "edges": [{"source": "n1", "target": "n2", "relation": "HAS_CHARACTERIZATION|HAS_PERFORMANCE|TEST_BY|..."}],
  "synthesis": [],
  "investigated_systems": [
    {
      "system_name": "EXACT sample ID (11SiC, 22SiC, Sample S1, ...)",
      "components": [],
      "characterizations": [{"name": "...", "method": "...", "details": "..."}],
      "performances": [{"name": "thermal conductivity", "value": "92.57", "unit": "W/m·K", "temperature": "25°C", "source": "Table 2"}],
      "measurements": [{"name": "...", "value": "...", "unit": "...", "method": "...", "conditions": "..."}]
    }
  ]
}

Rules:
- Expand EVERY numeric row in tables into performances or measurements (one entry per temperature/metric row).
- ONE investigated_system per sample ID.
- Include method, unit, temperature/conditions when present.
"""
)

CORRECTION_SYSTEM = """\
You are a knowledge-graph corrector. Apply the judge's corrections to the extraction JSON.
Output the FULL corrected extraction JSON (same schema as input).
Rules:
- Apply every correction in the list.
- Do not remove correct existing facts.
- Ensure each sample in tables has its own investigated_system.
- Expand table metrics into performances/measurements with values.
Return JSON ONLY.
"""


def _has_high_severity_issues(judge: dict) -> bool:
    for issue in judge.get("issues") or []:
        if str(issue.get("severity") or "").lower() == "high":
            return True
    return False


def normalize_judge_confusion_matrix(judge: dict, stats: Optional[dict] = None) -> dict:
    """将评判模型输出的 TP/FP/FN 规范化为混淆矩阵（评判即金标准）。"""
    raw = judge.get("confusion_matrix") if isinstance(judge.get("confusion_matrix"), dict) else {}
    st = stats or {}
    if raw.get("tp") is not None:
        tp = int(raw.get("tp", 0))
        fp = int(raw.get("fp", 0))
        fn = int(raw.get("fn", 0))
        per_cat = dict(raw.get("per_category") or {})
    else:
        issues = judge.get("issues") or []
        corrections = judge.get("corrections") or []
        fp = sum(
            1
            for i in issues
            if str(i.get("severity") or "").lower() in ("high", "medium")
        )
        fp += sum(1 for c in corrections if str(c.get("action") or "").lower() in ("remove", "fix"))
        fn = sum(1 for c in corrections if str(c.get("action") or "").lower() == "add")
        fn += sum(
            1
            for i in issues
            if any(k in str(i.get("item") or "").lower() for k in ("miss", "missing", "absent", "lack"))
        )
        total = int(st.get("metrics_with_values") or st.get("nodes") or 0)
        tp = max(0, total - fp)
        per_cat = {}

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "overall": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        },
        "per_category": per_cat,
        "eval_mode": "llm_judge",
    }


def build_judge_eval_record(judge: dict, stats: dict) -> dict:
    matrix = normalize_judge_confusion_matrix(judge, stats)
    return {
        "score": judge.get("score"),
        "overall_pass": judge.get("overall_pass"),
        "summary": judge.get("summary"),
        "entity_coverage": judge.get("entity_coverage") or {},
        "issues": judge.get("issues") or [],
        "confusion_matrix": matrix,
    }


def _needs_correction(judge: dict) -> bool:
    score = float(judge.get("score") or 0)
    if score >= 85 and judge.get("overall_pass") and not _has_high_severity_issues(judge):
        if not judge.get("corrections"):
            return False
        # 仅有 low 级 issues 时不强制修正
        issues = judge.get("issues") or []
        if issues and all(str(i.get("severity") or "").lower() == "low" for i in issues):
            return False
    return bool(judge.get("corrections")) or (
        not judge.get("overall_pass") or score < 85
    )


def _read_pdf_text(pdf_path: Path, max_chars: int) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    parts: List[str] = []
    for page in reader.pages:
        parts.append(page.extract_text() or "")
        if sum(len(p) for p in parts) > max_chars:
            break
    text = "\n".join(parts)
    return text[:max_chars] if len(text) > max_chars else text


def _load_paper_text(json_path: Path, pdf_path: Optional[Path], max_chars: int) -> Tuple[str, str]:
    if pdf_path and pdf_path.is_file():
        return _read_pdf_text(pdf_path, max_chars), f"pdf:{pdf_path.name}"
    data = json.loads(json_path.read_text(encoding="utf-8"))
    text = str(data.get("query") or "").strip()
    if not text:
        raise RuntimeError(f"无 PDF 且 JSON 无 query: {json_path}")
    return text[:max_chars], f"json.query:{json_path.name}"


def _parse_json_obj(raw: str) -> dict:
    raw = (raw or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw).strip()
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    decoder = json.JSONDecoder()
    j = raw.find("{")
    if j >= 0:
        try:
            obj, _ = decoder.raw_decode(raw[j:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return {}


def _client_deepseek():
    from openai import OpenAI

    key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("LLM_API_KEY")
    url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    if not key:
        raise RuntimeError("未找到 DEEPSEEK_API_KEY")
    return OpenAI(api_key=key, base_url=url, timeout=180.0), EXTRACTOR_MODEL


def _client_judge():
    from openai import OpenAI

    key = os.getenv("JUDGE_API_KEY") or os.getenv("qwen_API_KEY") or os.getenv("OPENAI_API_KEY")
    url = os.getenv(
        "JUDGE_BASE_URL",
        os.getenv("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
    )
    if not key:
        raise RuntimeError("未找到评判 API Key")
    return OpenAI(api_key=key, base_url=url, timeout=180.0), JUDGE_MODEL


def _chat(
    client,
    model: str,
    system: str,
    user: str,
    *,
    max_tokens: int = MAX_TOKENS,
    extra_body: Optional[dict] = None,
    timeout: float = 180,
) -> str:
    for attempt in range(1, 4):
        try:
            kwargs: Dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "timeout": timeout,
            }
            if extra_body:
                kwargs["extra_body"] = extra_body
            resp = client.chat.completions.create(**kwargs)
        except Exception as exc:
            print(f"  [WARN] {model} attempt {attempt} error: {exc}", flush=True)
            time.sleep(2.0)
            continue
        msg = resp.choices[0].message
        raw = (msg.content or "").strip()
        if not raw:
            raw = str(getattr(msg, "reasoning_content", None) or "").strip()
        if raw:
            return raw
        print(f"  [RETRY] {model} empty attempt {attempt}", flush=True)
        time.sleep(1.5)
    return ""


def _paper_paths(paper_id: str) -> Tuple[Path, Optional[Path]]:
    jp = RUN_PAPER_DIR / f"{paper_id}.json"
    pp = RUN_PAPER_DIR / f"{paper_id}.pdf"
    entry = jp if jp.is_file() else (pp if pp.is_file() else jp)
    return entry, pp if pp.is_file() else None


def _run_dual_extract(client, model: str, context: str, out_dir: Path) -> dict:
    """并行双路 Investigator 抽取。"""

    def _one(label: str, system: str) -> Tuple[str, dict, str]:
        raw = _chat(
            client,
            model,
            system,
            f"Paper context:\n\n{context}\n\nReturn JSON only.",
            max_tokens=MAX_TOKENS,
        )
        (out_dir / f"03_{label}_raw.txt").write_text(raw, encoding="utf-8")
        return label, _parse_json_obj(raw), raw

    results: Dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [
            pool.submit(_one, "synth", SYNTH_INVESTIGATOR_SYSTEM),
            pool.submit(_one, "test", TEST_INVESTIGATOR_SYSTEM),
        ]
        for fut in as_completed(futs):
            label, parsed, _ = fut.result()
            results[label] = parsed
            print(f"  [{label}] nodes={len(parsed.get('nodes') or [])} "
                  f"systems={len(parsed.get('investigated_systems') or [])}")

    merged = merge_investigator_outputs(results.get("synth") or {}, results.get("test") or {})
    (out_dir / "03_merged_raw.json").write_text(
        json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return merged


def _run_judge(j_client, j_model: str, context: str, extraction: dict, out_dir: Path, tag: str) -> dict:
    user = (
        f"SOURCE (24k):\n{context[:24000]}\n\n"
        f"EXTRACTION:\n{json.dumps(extraction, ensure_ascii=False)[:24000]}\n\n"
        "Lenient review. Return JSON only."
    )
    raw = _chat(j_client, j_model, JUDGE_SYSTEM, user, max_tokens=4096)
    (out_dir / f"04_judge_{tag}_raw.txt").write_text(raw, encoding="utf-8")
    judge = _parse_json_obj(raw)
    (out_dir / f"04_judge_{tag}.json").write_text(
        json.dumps(judge, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return judge


def _run_llm_correction(
    client,
    model: str,
    context: str,
    extraction: dict,
    judge: dict,
    out_dir: Path,
    tag: str,
) -> dict:
    user = (
        f"SOURCE (20k):\n{context[:20000]}\n\n"
        f"CURRENT EXTRACTION:\n{json.dumps(extraction, ensure_ascii=False)[:20000]}\n\n"
        f"JUDGE CORRECTIONS:\n{json.dumps(judge.get('corrections') or [], ensure_ascii=False)}\n\n"
        f"JUDGE ISSUES:\n{json.dumps(judge.get('issues') or [], ensure_ascii=False)}\n\n"
        "Return full corrected extraction JSON."
    )
    raw = _chat(client, model, CORRECTION_SYSTEM, user, max_tokens=MAX_TOKENS)
    (out_dir / f"05_correction_{tag}_raw.txt").write_text(raw, encoding="utf-8")
    corrected = _parse_json_obj(raw)
    if corrected.get("nodes") or corrected.get("investigated_systems"):
        return corrected
    return apply_judge_corrections(extraction, judge)


def run_pipeline(json_path: Path, pdf_path: Optional[Path], out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    paper_id = json_path.stem

    print(f"\n{'='*60}\n  Paper: {paper_id}")
    raw_text, text_src = _load_paper_text(json_path, pdf_path, MAX_INPUT_CHARS)
    (out_dir / "01_raw_text.txt").write_text(raw_text, encoding="utf-8")

    doi_hint = extract_doi(raw_text)
    artifacts = extract_preserved_artifacts(raw_text)
    (out_dir / "01_artifacts.json").write_text(
        json.dumps(artifacts, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"  text={len(raw_text)} chars ({text_src}) doi={doi_hint} tables/figs={len(artifacts)}")

    ds_client, ds_model = _client_deepseek()

    print(f"  [1/5] Preprocess ({ds_model}) …")
    pre_raw = _chat(
        ds_client,
        ds_model,
        PREPROCESS_SYSTEM,
        f"DOI hint: {doi_hint or 'unknown'}\n\nPaper:\n{raw_text}\n\nReturn JSON only.",
    )
    (out_dir / "02_preprocess_raw.txt").write_text(pre_raw, encoding="utf-8")
    pre = _parse_json_obj(pre_raw)
    filtered = str(pre.get("filtered_text") or raw_text)
    doi = doi_hint or extract_doi(filtered) or (pre.get("doi") or None)
    title = pre.get("title")
    context = build_extraction_context(filtered, artifacts, str(doi) if doi else None)
    (out_dir / "02_context.txt").write_text(context, encoding="utf-8")
    print(f"  filtered={len(filtered)} ctx={len(context)} sections={pre.get('kept_sections', [])}")

    print(f"  [2/5] Dual extract ({ds_model}) …")
    merged = _run_dual_extract(ds_client, ds_model, context, out_dir)

    print("  [3/5] Postprocess …")
    extraction = postprocess_extraction(merged, doi=str(doi) if doi else None, title=title)
    stats_before = count_entities(extraction)
    (out_dir / "03_extraction.json").write_text(
        json.dumps(extraction, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"  nodes={stats_before['nodes']} systems={stats_before['systems']} "
          f"metrics={stats_before['metrics_with_values']}")

    print(f"  [4/5] Judge ({JUDGE_MODEL}) …")
    j_client, j_model = _client_judge()
    judge = _run_judge(j_client, j_model, context, extraction, out_dir, "v1")
    judge_initial = judge
    score = judge.get("score")
    print(f"  score={score} pass={judge.get('overall_pass')} corrections={len(judge.get('corrections') or [])}")

    print(f"  [5/5] Self-check correction …")
    final = extraction
    judge_final = judge
    for rnd in range(1, MAX_CORRECTION_ROUNDS + 1):
        if not _needs_correction(judge):
            print(f"  skip correction (score={judge.get('score')} pass={judge.get('overall_pass')})")
            break
        final = _run_llm_correction(ds_client, ds_model, context, final, judge, out_dir, f"r{rnd}")
        final = postprocess_extraction(final, doi=str(doi) if doi else None, title=title)
        judge = _run_judge(j_client, j_model, context, final, out_dir, f"v{rnd+1}")
        judge_final = judge
        print(f"  round {rnd}: score={judge.get('score')} nodes={len(final.get('nodes') or [])} "
              f"systems={len(final.get('investigated_systems') or [])}")

    stats_final = count_entities(final)
    (out_dir / "05_extraction_final.json").write_text(
        json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    judge_eval = build_judge_eval_record(judge_final, stats_final)
    (out_dir / "judge_eval.json").write_text(
        json.dumps(judge_eval, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    cm = judge_eval["confusion_matrix"]["overall"]
    print(
        f"  judge-matrix: TP={cm['tp']} FP={cm['fp']} FN={cm['fn']} "
        f"P={cm['precision']:.3f} R={cm['recall']:.3f} F1={cm['f1']:.3f}"
    )

    summary = {
        "paper_id": paper_id,
        "text_source": text_src,
        "doi": doi,
        "raw_chars": len(raw_text),
        "context_chars": len(context),
        "artifacts_count": len(artifacts),
        "extractor_model": ds_model,
        "judge_model": j_model,
        "stats_before_judge": stats_before,
        "stats_final": stats_final,
        "judge_score_initial": judge_initial.get("score"),
        "judge_score_final": judge_final.get("score"),
        "judge_pass_final": judge_final.get("overall_pass"),
        "judge_entity_coverage": judge_final.get("entity_coverage") or {},
        "judge_issues": judge_final.get("issues") or [],
        "judge_confusion_matrix": judge_eval["confusion_matrix"],
        "correction_rounds": MAX_CORRECTION_ROUNDS,
        "elapsed_sec": round(time.time() - t0, 1),
        "output_dir": str(out_dir),
    }
    (out_dir / "pipeline_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"  => FINAL nodes={stats_final['nodes']} systems={stats_final['systems']} "
          f"metrics={stats_final['metrics_with_values']} score={judge_final.get('score')}")
    return summary


def _write_batch_report(out_root: Path, summaries: List[dict]) -> None:
    lines = [
        "# CatGraph Batch Report",
        "",
        f"Papers: {len(summaries)}",
        "",
        "| Paper | Nodes | Systems | Metrics | Judge | Pass | Time(s) |",
        "|-------|------:|--------:|--------:|------:|:----:|--------:|",
    ]
    for s in summaries:
        st = s.get("stats_final") or {}
        lines.append(
            f"| {s['paper_id']} | {st.get('nodes', 0)} | {st.get('systems', 0)} | "
            f"{st.get('metrics_with_values', 0)} | {s.get('judge_score_final', '—')} | "
            f"{'YES' if s.get('judge_pass_final') else 'NO'} | {s.get('elapsed_sec', 0)} |"
        )
    pooled_nodes = sum((s.get("stats_final") or {}).get("nodes", 0) for s in summaries)
    pooled_systems = sum((s.get("stats_final") or {}).get("systems", 0) for s in summaries)
    pooled_metrics = sum((s.get("stats_final") or {}).get("metrics_with_values", 0) for s in summaries)
    lines.extend([
        "",
        f"**Pooled:** nodes={pooled_nodes}, systems={pooled_systems}, metrics={pooled_metrics}",
    ])
    (out_root / "batch_report.md").write_text("\n".join(lines), encoding="utf-8")
    (out_root / "batch_summary.json").write_text(
        json.dumps({"papers": summaries, "pooled": {
            "nodes": pooled_nodes, "systems": pooled_systems, "metrics": pooled_metrics,
        }}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> int:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_root = RUN_OUTPUT_DIR or (_PKG.parent / "results" / f"catgraph_{stamp}")
    out_root.mkdir(parents=True, exist_ok=True)

    print("=== CatGraphExtraction Pipeline (v2) ===")
    print(f"  mode : {RUN_MODE}")
    print(f"  out  : {out_root}")

    summaries: List[dict] = []
    failures: List[str] = []

    if RUN_MODE == "batch":
        papers = RUN_PAPER_IDS
    else:
        papers = [RUN_JSON.stem]

    for i, pid in enumerate(papers, 1):
        print(f"\n[{i}/{len(papers)}]", end="")
        jp = RUN_PAPER_DIR / f"{pid}.json" if RUN_MODE == "batch" else RUN_JSON
        pp = RUN_PAPER_DIR / f"{pid}.pdf" if RUN_MODE == "batch" else RUN_PDF
        if not jp.is_file():
            failures.append(f"{pid}: json missing")
            continue
        pdf = pp if pp and pp.is_file() else None
        try:
            summaries.append(run_pipeline(jp, pdf, out_root / pid))
        except Exception as exc:
            failures.append(f"{pid}: {exc}")
            print(f"  [ERROR] {exc}")

    if len(papers) > 1 or RUN_MODE == "batch":
        _write_batch_report(out_root, summaries)

    if failures:
        print("\nFailures:", failures)
    print(f"\nReport: {out_root / 'batch_report.md' if summaries else out_root}")
    return 0 if summaries and not failures else (0 if summaries else 1)


if __name__ == "__main__":
    raise SystemExit(main())
