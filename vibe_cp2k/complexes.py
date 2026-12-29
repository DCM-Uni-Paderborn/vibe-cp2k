"""Compile typed, covalently connected complexes into additive CHARMM PSF and PRM."""

import re
from itertools import combinations

import numpy as np

from .core import SYMBOL_TO_Z
from .forcefield import check_bonds


def compile_field(symbols, x, charge, cfg, folder):
    from vibeviewer.elements import standard_atomic_weight

    def rows(name):
        return [s.split() for s in cfg[name].splitlines() if s.strip()]

    def numbers(row):
        out = list(map(float, row))
        if not np.isfinite(out).all():
            raise ValueError("Invalid parameter")
        return out

    n = len(symbols)
    types = {}
    names = []
    charges = []
    for symbol, (kind, q, eps, r) in zip(symbols, rows("sites"), strict=True):
        q, eps, r = numbers([q, eps, r])
        key = kind.upper()
        if not re.fullmatch("[A-Z][A-Z0-9]{0,3}", key) or eps < 0 or r <= 0:
            raise ValueError("Check four-character types, ε ≥ 0 and Rmin/2 > 0")
        definition = symbol, eps, r
        if types.setdefault(key, definition) != definition:
            raise ValueError("Inconsistent atom type")
        names.append(key)
        charges.append(q)
    if abs(sum(charges) - charge) > 1e-5:
        raise ValueError("Site charges do not match the complex")
    bonds = [tuple(int(i) - 1 for i in row) for row in rows("connect")]
    if not bonds or any(len(b) != 2 for b in bonds):
        raise ValueError("Supply bonds, including coordination and covalent links")
    check_bonds(bonds, x, None, "NONE")
    edges = [set() for _ in symbols]
    for i, j in bonds:
        edges[i].add(j)
        edges[j].add(i)
    angles = [(i, j, k) for j, adj in enumerate(edges) for i, k in combinations(sorted(adj), 2)]
    torsions = [
        (i, j, k, l)
        for j, k in bonds
        for i in sorted(edges[j] - {k})
        for l in sorted(edges[k] - {j, i})
    ]
    impropers = []
    for row in rows("out_of_plane"):
        ids = tuple(int(i) - 1 for i in row)
        if (
            len(set(ids)) != 4
            or len(ids) != 4
            or min(ids) < 0
            or max(ids) >= n
            or not set(ids[1:]) <= edges[ids[0]]
        ):
            raise ValueError("Use four distinct bonded sites, central site first")
        if ids in impropers:
            raise ValueError("Repeated improper")
        impropers.append(ids)
    psf = ["PSF", "", "       1 !NTITLE", " REMARKS additive complex", "", f"{n:8} !NATOM"]
    for i, (s, k, q) in enumerate(zip(symbols, names, charges, strict=True), 1):
        m = standard_atomic_weight(SYMBOL_TO_Z[s])
        psf.append(f"{i:8} SYS  {1:<4} LIG  {s:<4} {k:<4} {q:14.8f}{m:14.6f}           0")
    prm = ["* Additive complex", "*"]
    for tag, label, key, width, items in [
        ("NBOND", "BONDS", "stretch", 2, bonds),
        ("NTHETA", "ANGLES", "bend", 3, angles),
        ("NPHI", "DIHEDRALS", "torsion", 4, torsions),
        ("NIMPHI", "IMPROPER", "improper", 4, impropers),
    ]:
        psf += ["", f"{len(items):8} !{tag}"]
        params = {}
        for row in rows(key):
            kinds = tuple(k.upper() for k in row[:width])
            pair = min(kinds, kinds[::-1])
            v = numbers(row[width:])
            if (
                len(v) != (3 if width == 4 else 2)
                or v[0] < 0
                or (width == 2 and v[1] <= 0)
                or (width == 3 and not 0 < v[1] <= 180)
                or (
                    width == 4
                    and (not v[1].is_integer() or (v[1] <= 0 if key == "torsion" else v[1] != 0))
                )
            ):
                raise ValueError(f"Check {label} parameters")
            if width == 4:
                v[1] = int(v[1])
            if pair in params and (key != "torsion" or v in params[pair]):
                raise ValueError("Duplicate bonded parameter")
            params.setdefault(pair, []).append(v)
        used = set()
        if items:
            prm.append(label)
        per = {2: 4, 3: 3, 4: 2}[width]
        for j in range(0, len(items), per):
            psf.append("".join(f"{i + 1:8}" for ids in items[j : j + per] for i in ids))
        for ids in items:
            kinds = tuple(names[i] for i in ids)
            pair = min(kinds, kinds[::-1])
            if pair not in params:
                raise ValueError(f"Missing {label} parameter for {' '.join(kinds)}")
            if pair not in used:
                prm.extend(" ".join([*kinds, *map(str, v)]) for v in params[pair])
                used.add(pair)
    psf += ["", "       0 !NDON", "", "       0 !NACC", "", "       0 !NNB", ""]
    psf += ["".join(f"{0:8}" for _ in range(min(n - i, 8))) for i in range(0, n, 8)]
    psf += ["", "       1       0 !NGRP NST2", "       0       0       0", ""]
    prm.append("NONBONDED")
    prm.extend(f"{k} 0.0 {-eps} {r}" for k, (_, eps, r) in types.items())
    prm += ["END", ""]
    (folder / "ligand.psf").write_text("\n".join(psf))
    (folder / "ligand.prm").write_text("\n".join(prm))
    return {
        "bonds": len(bonds),
        "angles": len(angles),
        "torsions": len(torsions),
        "impropers": len(impropers),
        "charge": charge,
        "types": names,
    }


def run(st, cfg, opts, folder, plan, charge, mult):
    from .coupling import BOHR
    from .learning import point

    symbols = [a.symbol for a in st.atoms]
    r = np.array([a.position for a in st.atoms])
    result = compile_field(symbols, r, charge, cfg, folder)
    settings = {
        "potential": "CHARMM PSF",
        "psf_path": str(folder / "ligand.psf"),
        "prm_path": str(folder / "ligand.prm"),
        "boundary": "NONE",
    }
    e, f = point(folder / "fist", st, settings, plan, charge, mult, method="FIST")
    result.update(fist_Ha=e, forces_Ha_bohr=f.tolist())
    if cfg["check"] == "Quickstep":
        eq, fq = point(folder / "qm", st, opts | {"boundary": "NONE"}, plan, charge, mult)
        result.update(
            qm_Ha=eq, force_rmse_eV_A=float(np.mean((f - fq) ** 2) ** 0.5 * 27.211386 / BOHR)
        )
    return result
