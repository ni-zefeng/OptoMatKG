"""无第三方依赖的 GeSn 超胞生成（仅用于预生成 QE 输入）。"""

from __future__ import annotations

from pathlib import Path


def diamond_supercell_ge_sn(sn_fraction: float, n: int = 2, a_ge: float = 5.658):
    a = a_ge * n
    prim = [(0, 0, 0), (0.25, 0.25, 0.25)]
    frac = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                shift = (i / n, j / n, k / n)
                for px, py, pz in prim:
                    frac.append(
                        (
                            (px + shift[0]) % 1.0,
                            (py + shift[1]) % 1.0,
                            (pz + shift[2]) % 1.0,
                        )
                    )
    nat = len(frac)
    n_sn = int(round(sn_fraction * nat))
    order = sorted(range(nat), key=lambda i: frac[i][2])
    symbols = []
    sn_set = set(order[:n_sn])
    ge_n = sn_n = 0
    for i in range(nat):
        if i in sn_set:
            symbols.append("Sn")
            sn_n += 1
        else:
            symbols.append("Ge")
            ge_n += 1
    lattice = [
        [a, 0.0, 0.0],
        [0.0, a, 0.0],
        [0.0, 0.0, a],
    ]
    positions = [(symbols[i], *frac[i]) for i in range(nat)]
    return lattice, positions, ge_n, sn_n, nat


def write_pw_minimal(out_dir: Path, sn_fraction: float, n: int = 2):
    lattice, positions, ge_n, sn_n, nat = diamond_supercell_ge_sn(sn_fraction, n=n)
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "&CONTROL",
        "  calculation = 'vc-relax'",
        "  restart_mode = 'from_scratch'",
        "  pseudo_dir = './pseudo'",
        "  outdir = './tmp'",
        "  tprnfor = .true.",
        "  tstress = .true.",
        "/",
        "&SYSTEM",
        "  ibrav = 0",
        f"  nat = {nat}",
        "  ntyp = 2",
        "  ecutwfc = 50.0",
        "  ecutrho = 400.0",
        "  occupations = 'smearing'",
        "  smearing = 'mp'",
        "  degauss = 0.01",
        "/",
        "&ELECTRONS",
        "  conv_thr = 1.0d-8",
        "  mixing_beta = 0.3",
        "/",
        "&IONS",
        "  ion_dynamics = 'bfgs'",
        "/",
        "&CELL",
        "  cell_dynamics = 'bfgs'",
        "  press = 0.0",
        "/",
        "ATOMIC_SPECIES",
        "  Ge  72.64000  Ge.pbe-dn-kjpaw_psl.1.0.0.UPF",
        "  Sn  118.71000  Sn.pbe-dn-kjpaw_psl.1.0.0.UPF",
        "CELL_PARAMETERS angstrom",
    ]
    for row in lattice:
        lines.append(f"  {row[0]:16.9f} {row[1]:16.9f} {row[2]:16.9f}")
    lines.append("ATOMIC_POSITIONS crystal")
    for sym, x, y, z in positions:
        lines.append(f"  {sym}  {x:16.9f} {y:16.9f} {z:16.9f}")
    lines.extend(["K_POINTS automatic", "  6 6 6  0 0 0"])
    (out_dir / "pw.in").write_text("\n".join(lines) + "\n", encoding="utf-8")
    readme = f"""Ge{{ge_n}}Sn{{sn_n}} 超胞 (目标 Sn 分数 ≈ {sn_fraction:.3f})

赝势 (PSLibrary PBE, 放入 pseudo/):
  Ge.pbe-dn-kjpaw_psl.1.0.0.UPF
  Sn.pbe-dn-kjpaw_psl.1.0.0.UPF

运行:
  mpirun -np 4 pw.x < pw.in > pw.out

验证目标: 1550 nm → 光子能量 ≈ 0.8 eV；对比 DFT 带隙与 Vegard 代理。
"""
    (out_dir / "README.txt").write_text(readme, encoding="utf-8")
    return ge_n, sn_n


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1] / "outputs" / "qe_runs" / "gesn_1550nm"
    for x, tag in [(0.22, "GeSn_x0p220_kg"), (0.18, "GeSn_x0p180_ga"), (0.25, "GeSn_x0p250_ga")]:
        write_pw_minimal(root / tag, x)
