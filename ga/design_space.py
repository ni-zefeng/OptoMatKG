"""
通用设计空间：连续 / 整数 / 类别变量 → 解码为配方描述与化学式文本（不限定材料体系）。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from ga.bandgap_proxy import compute_bandgap_proxy, format_formula_label


@dataclass
class DesignVariable:
    name: str
    kind: str = "continuous"  # continuous | integer | categorical
    low: float = 0.0
    high: float = 1.0
    choices: List[str] = field(default_factory=list)
    unit: str = ""
    description: str = ""

    def decode(self, gene: float) -> Any:
        g = float(gene)
        if self.kind == "categorical":
            if not self.choices:
                return ""
            idx = int(round(g * (len(self.choices) - 1)))
            idx = max(0, min(len(self.choices) - 1, idx))
            return self.choices[idx]
        if self.kind == "integer":
            lo, hi = int(self.low), int(self.high)
            v = lo + int(round(g * (hi - lo)))
            return max(lo, min(hi, v))
        lo, hi = float(self.low), float(self.high)
        return lo + g * (hi - lo)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "low": self.low,
            "high": self.high,
            "choices": self.choices,
            "unit": self.unit,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DesignVariable":
        return cls(
            name=str(d.get("name") or "x"),
            kind=str(d.get("kind") or "continuous"),
            low=float(d.get("low", 0.0)),
            high=float(d.get("high", 1.0)),
            choices=list(d.get("choices") or []),
            unit=str(d.get("unit") or ""),
            description=str(d.get("description") or ""),
        )


@dataclass
class DesignSpace:
    """
    variables: 优化基因（归一化编码为 [0,1]，解码见 DesignVariable）
    material_pool: 候选化学式/材料名（用于加权组合或单选）
    composition_mode: weighted | dominant | vegard_binary | free_vars
    vegard_endmembers: [{formula, band_gap_ev}] 用于二元 Vegard 带隙代理
    bandgap_model: 带隙代理配置（vegard_binary / strained_vegard 等）
    process_choices: 可选工艺类别（categorical 变量可引用）
    metadata: 任意附加信息
    """

    variables: List[DesignVariable] = field(default_factory=list)
    material_pool: List[str] = field(default_factory=list)
    composition_mode: str = "weighted"
    vegard_endmembers: List[dict] = field(default_factory=list)
    bandgap_model: dict = field(default_factory=dict)
    process_choices: List[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @property
    def n_var(self) -> int:
        return max(1, len(self.variables))

    def decode_individual(self, genes: Sequence[float]) -> dict:
        """基因向量 → 可读设计 dict（formula_label, variables, ...）。"""
        genes = list(genes)
        while len(genes) < self.n_var:
            genes.append(0.5)
        decoded_vars = {
            v.name: v.decode(genes[i]) for i, v in enumerate(self.variables)
        }
        out: dict = {
            "variables": decoded_vars,
            "composition_mode": self.composition_mode,
        }

        if self.composition_mode == "vegard_binary" and len(self.vegard_endmembers) >= 2:
            x = float(
                decoded_vars.get(self.variables[0].name, 0.5)
                if self.variables
                else decoded_vars.get("x_sn", decoded_vars.get("x", 0.5))
            )
            a = self.vegard_endmembers[0]
            b = self.vegard_endmembers[1]
            fa, fb = a.get("formula", "A"), b.get("formula", "B")
            bg = compute_bandgap_proxy(decoded_vars, self)
            x = bg.get("alloy_fraction", x)
            out["formula"] = f"{fa}_{1-float(x):.3f}_{fb}_{float(x):.3f}"
            out["formula_label"] = format_formula_label(self, decoded_vars, bg)
            out["band_gap_proxy_ev"] = bg.get("band_gap_proxy_ev")
            out["band_gap_bulk_ev"] = bg.get("band_gap_bulk_ev")
            out["band_gap_strain_shift_ev"] = bg.get("band_gap_strain_shift_ev")
            out["strain_percent"] = bg.get("strain_percent")
            return out

        pool = [m for m in self.material_pool if m]
        if pool and self.composition_mode in ("weighted", "dominant"):
            n = min(len(pool), len(genes))
            raw = [max(1e-6, float(genes[i])) for i in range(n)]
            s = sum(raw)
            weights = [r / s for r in raw]
            if self.composition_mode == "dominant":
                idx = max(range(n), key=lambda i: weights[i])
                out["formula"] = pool[idx]
                out["formula_label"] = pool[idx]
                out["material_weights"] = {pool[i]: (1.0 if i == idx else 0.0) for i in range(n)}
            else:
                parts = [f"{pool[i]}({weights[i]:.2f})" for i in range(n)]
                out["formula_label"] = " + ".join(parts)
                out["formula"] = pool[weights.index(max(weights))]
                out["material_weights"] = {pool[i]: weights[i] for i in range(n)}
            return out

        label = ", ".join(f"{k}={v}" for k, v in decoded_vars.items())
        out["formula_label"] = label
        out["formula"] = label[:80]
        return out

    def to_dict(self) -> dict:
        return {
            "variables": [v.to_dict() for v in self.variables],
            "material_pool": self.material_pool,
            "composition_mode": self.composition_mode,
            "vegard_endmembers": self.vegard_endmembers,
            "bandgap_model": self.bandgap_model,
            "process_choices": self.process_choices,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DesignSpace":
        vars_raw = data.get("variables") or [{"name": "x", "kind": "continuous", "low": 0, "high": 1}]
        bandgap_model = dict(data.get("bandgap_model") or {})
        meta = dict(data.get("metadata") or {})
        if not bandgap_model and meta.get("bandgap_model"):
            bandgap_model = dict(meta["bandgap_model"])
        return cls(
            variables=[DesignVariable.from_dict(v) for v in vars_raw],
            material_pool=list(data.get("material_pool") or []),
            composition_mode=str(data.get("composition_mode") or "weighted"),
            vegard_endmembers=list(data.get("vegard_endmembers") or []),
            bandgap_model=bandgap_model,
            process_choices=list(data.get("process_choices") or []),
            metadata=meta,
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> "DesignSpace":
        return cls.from_dict(json.loads(text or "{}"))


def softmax(x: Sequence[float]) -> List[float]:
    if not x:
        return []
    m = max(x)
    ex = [math.exp(float(v) - m) for v in x]
    s = sum(ex) or 1.0
    return [e / s for e in ex]
