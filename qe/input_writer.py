"""
生成 Quantum ESPRESSO pw.x 输入文件（SCF / vc-relax）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from qe.structure_builder import QEStructureSpec

# PSLibrary / SSSP 常用赝势文件名（用户需自行下载到 pseudo_dir）
DEFAULT_PSEUDO = {
    "Ge": "Ge.pbe-dn-kjpaw_psl.1.0.0.UPF",
    "Sn": "Sn.pbe-dn-kjpaw_psl.1.0.0.UPF",
    "Si": "Si.pbe-n-kjpaw_psl.1.0.0.UPF",
    "Te": "Te.pbe-dn-kjpaw_psl.1.0.0.UPF",
    "Cd": "Cd.pbe-dn-kjpaw_psl.1.0.0.UPF",
    "Hg": "Hg.pbe-dn-kjpaw_psl.1.0.0.UPF",
}


def write_pw_scf_inputs(
    spec: QEStructureSpec,
    out_dir: Path,
    *,
    calculation: str = "vc-relax",
    ecutwfc: float = 50.0,
    ecutrho: float = 400.0,
    kpoints: tuple[int, int, int] = (6, 6, 6),
    pseudo_dir: str = "./pseudo",
    pseudo_map: Optional[dict] = None,
) -> Path:
    """写入 pw.in、structure.json、README.txt。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pmap = {**DEFAULT_PSEUDO, **(pseudo_map or {})}

    lines = [
        "&CONTROL",
        f"  calculation = '{calculation}'",
        "  restart_mode = 'from_scratch'",
        "  pseudo_dir = '{}'".format(pseudo_dir.replace("\\", "/")),
        "  outdir = './tmp'",
        "  tprnfor = .true.",
        "  tstress = .true.",
        "/",
        "&SYSTEM",
        f"  ibrav = 0",
        f"  nat = {spec.nat}",
        f"  ntyp = {spec.ntyp}",
        f"  ecutwfc = {ecutwfc}",
        f"  ecutrho = {ecutrho}",
        "  occupations = 'smearing'",
        "  smearing = 'mp'",
        "  degauss = 0.01",
        "/",
        "&ELECTRONS",
        "  conv_thr = 1.0d-8",
        "  mixing_beta = 0.3",
        "/",
    ]
    if calculation == "vc-relax":
        lines.extend(
            [
                "&IONS",
                "  ion_dynamics = 'bfgs'",
                "/",
                "&CELL",
                "  cell_dynamics = 'bfgs'",
                "  press = 0.0",
                "/",
            ]
        )

    lines.append("ATOMIC_SPECIES")
    for sym, mass in spec.species:
        upf = pmap.get(sym, f"{sym}.UPF")
        lines.append(f"  {sym}  {mass:.5f}  {upf}")

    lines.append("CELL_PARAMETERS angstrom")
    for row in spec.lattice_angstrom:
        lines.append(f"  {row[0]:16.9f} {row[1]:16.9f} {row[2]:16.9f}")

    lines.append("ATOMIC_POSITIONS crystal")
    for sym, x, y, z in spec.positions_crystal:
        lines.append(f"  {sym}  {x:16.9f} {y:16.9f} {z:16.9f}")

    kx, ky, kz = kpoints
    lines.append("K_POINTS automatic")
    lines.append(f"  {kx} {ky} {kz}  0 0 0")

    pw_path = out_dir / "pw.in"
    pw_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    (out_dir / "structure.json").write_text(
        json.dumps(spec.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    readme = f"""Quantum ESPRESSO 输入 — {spec.formula} (Sn fraction ≈ {spec.sn_fraction:.3f})

文件:
  pw.in          — pw.x 主输入
  structure.json — 结构元数据

运行前:
  1. 从 PSLibrary 下载赝势到 pseudo/ 目录:
     {', '.join(pmap.get(s, f'{s}.UPF') for s, _ in spec.species)}
  2. 在 WSL2 或 Linux 下执行:
     mpirun -np 4 pw.x < pw.in > pw.out 2> pw.err

带隙后处理:
  使用 bands.x 或从 SCF 本征值估算；合金建议对比 Vegard 代理值。

目标波长: 1550 nm (≈ 0.8 eV 光子能量)
"""
    (out_dir / "README.txt").write_text(readme, encoding="utf-8")
    return pw_path
