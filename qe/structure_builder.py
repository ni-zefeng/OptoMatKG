"""
从合金配比构建晶体结构（目前支持 GeSn 金刚石结构超胞）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from pymatgen.core import Lattice, Structure


@dataclass
class QEStructureSpec:
    """QE pw.x 所需结构信息。"""

    formula: str
    sn_fraction: float
    lattice_angstrom: List[List[float]]
    species: List[Tuple[str, float]]  # (symbol, mass_amu)
    positions_crystal: List[Tuple[str, float, float, float]]
    nat: int
    ntyp: int
    biaxial_strain_percent: float = 0.0

    def to_dict(self) -> dict:
        return {
            "formula": self.formula,
            "sn_fraction": self.sn_fraction,
            "lattice_angstrom": self.lattice_angstrom,
            "species": [{"symbol": s, "mass": m} for s, m in self.species],
            "positions_crystal": [
                {"symbol": s, "x": x, "y": y, "z": z} for s, x, y, z in self.positions_crystal
            ],
            "nat": self.nat,
            "ntyp": self.ntyp,
            "biaxial_strain_percent": self.biaxial_strain_percent,
        }


def _best_supercell_size(sn_fraction: float, min_atoms: int = 8, max_atoms: int = 64) -> int:
    """选 n×n×n 超胞，使 Sn 原子数最接近目标配比。"""
    best_n, best_err = 2, 1.0
    for n in range(2, 5):
        nat = 8 * n * n * n // 8  # diamond 2*n^3
        nat = 2 * n * n * n
        n_sn = round(sn_fraction * nat)
        err = abs(n_sn / nat - sn_fraction)
        if nat <= max_atoms and nat >= min_atoms and err < best_err:
            best_err = err
            best_n = n
    return best_n


def build_gesn_diamond_structure(
    sn_fraction: float,
    *,
    ge_lattice_a: float = 5.658,
    supercell_n: int | None = None,
    biaxial_strain_percent: float = 0.0,
) -> Structure:
    """
    以 Ge 金刚石为模板，有序替换 Sn，生成 Ge₁₋ₓSnₓ 超胞。

    biaxial_strain_percent: 双轴应变（%），负值=压缩；筛查阶段对立方胞等标缩放。
    """
    x = max(0.0, min(1.0, float(sn_fraction)))
    strain_scale = 1.0 + float(biaxial_strain_percent) / 100.0
    a0 = ge_lattice_a * strain_scale
    n = supercell_n or _best_supercell_size(x)
    prim = Structure(
        Lattice.cubic(a0),
        ["Ge", "Ge"],
        [[0, 0, 0], [0.25, 0.25, 0.25]],
    )
    struct = prim * [n, n, n]
    nat = len(struct)
    n_sn = int(round(x * nat))
    n_sn = max(0, min(nat, n_sn))

    # 按 z 坐标排序后替换，保证可复现
    sites = list(struct)
    order = sorted(range(nat), key=lambda i: sites[i].frac_coords[2])
    sn_indices = set(order[:n_sn])
    new_species = []
    for i, site in enumerate(struct):
        sym = "Sn" if i in sn_indices else "Ge"
        new_species.append(sym)
    struct = Structure(struct.lattice, new_species, struct.frac_coords)
    return struct


def structure_to_qe_spec(
    struct: Structure,
    sn_fraction: float,
    *,
    biaxial_strain_percent: float = 0.0,
) -> QEStructureSpec:
    species_set = sorted({str(s.specie) for s in struct})
    mass_map = {"Ge": 72.64, "Sn": 118.71, "Si": 28.085}
    species = [(sym, mass_map.get(sym, 1.0)) for sym in species_set]

    positions = []
    for site in struct:
        sym = str(site.specie)
        x, y, z = site.frac_coords
        positions.append((sym, float(x), float(y), float(z)))

    ge_n = sum(1 for s in struct if str(s.specie) == "Ge")
    sn_n = sum(1 for s in struct if str(s.specie) == "Sn")
    formula = f"Ge{ge_n}Sn{sn_n}"

    return QEStructureSpec(
        formula=formula,
        sn_fraction=sn_fraction,
        lattice_angstrom=struct.lattice.matrix.tolist(),
        species=species,
        positions_crystal=positions,
        nat=len(struct),
        ntyp=len(species_set),
        biaxial_strain_percent=biaxial_strain_percent,
    )


def vegard_bandgap_ge_sn(sn_fraction: float, *, eg_ge: float = 0.66, eg_sn: float = 0.0) -> float:
    x = max(0.0, min(1.0, float(sn_fraction)))
    return (1.0 - x) * eg_ge + x * eg_sn
