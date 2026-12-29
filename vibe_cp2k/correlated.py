"""Correlated occupation selection and the isolated periodic CASCI worker."""

import json
import subprocess
from contextlib import chdir
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def select(dm, indices, ne, enter, leave, previous):
    from .embedding import natural

    occ, u = natural(dm)
    if (
        not 0 < leave <= enter < 1
        or ne % 2
        or not 0 < ne < 2 * len(indices)
        or len(occ) != len(indices)
        or abs(occ.sum() - ne) > 1e-5
    ):
        raise ValueError("Check correlated pilot space and thresholds")
    # Keep occupied and virtual sectors separate when mapping to CP2K MO indices.
    split = ne // 2
    selected = []
    confidence = []
    for group in (np.arange(split), np.arange(split, len(occ))):
        scores = abs(u[np.ix_(group, group)]) ** 2
        a, b = linear_sum_assignment(-scores)
        for i, j in zip(group[a], group[b], strict=True):
            mo = indices[i]
            if j in (split - 1, split) or min(occ[j], 2 - occ[j]) >= (
                leave if mo in previous else enter
            ):
                selected.append(mo)
                confidence.append(float(abs(u[i, j]) ** 2))
    return sorted(selected), 2 * sum(i in selected for i in indices[:split]), confidence


def run(mode, xyz, cfg, opts, folder, plan, charge, mult):
    from .active import WORKER
    from .generator import build, geometry, options

    if mult != 1 or opts.get("spin") == "UKS":
        raise ValueError("Choose restricted singlets")
    if mode == "Periodic CASCI":
        if not cfg["box"]:
            raise ValueError("Provide the three-dimensional periodic cell")
        symbols, pos, cell, _, _ = geometry(xyz, options(opts | {"boundary": "XYZ"}))
        spec = dict(
            cfg,
            xyz=None,
            atoms=list(zip(symbols, pos.tolist(), strict=True)),
            cell=cell.tolist(),
            charge=charge,
        )
        (folder / "periodic.json").write_text(json.dumps(spec, allow_nan=False))
        subprocess.run([WORKER, "-IB", Path(__file__).resolve()], cwd=folder, check=True)
        return json.loads((folder / "periodic-result.json").read_text())
    from .active_path import _geometries
    from .electronic import calculate
    from .embedding import result

    ids = sorted(map(int, cfg["indices"].split()))
    nel = int(cfg["electrons"])
    rows = []
    previous = set()
    symbols = None
    for i, frame in enumerate(_geometries(cfg["path"])):
        elements = [a.symbol for a in frame.atoms]
        if symbols and symbols != elements:
            raise ValueError("Frame composition changed")
        symbols = elements

        def point(name, indices, electrons, i=i, frame=frame):
            wd = folder / f"frame-{i:05d}-{name}"
            wd.mkdir()
            values = opts | {
                "active": cfg["solver"],
                "as_selection": "Manual",
                "as_indices": " ".join(map(str, indices)),
                "as_electrons": electrons,
                "run": "ENERGY",
                "method": "Quickstep",
            }
            with chdir(wd):
                calculate(build(frame, values, charge, mult, ranks=plan.ranks), plan)
            return result(wd), wd

        pilot, wd = point("pilot", ids, nel)
        with np.load(wd / "casci.npz", allow_pickle=False) as data:
            chosen, n, weights = select(
                data["rdm1"], ids, nel, cfg["threshold"], cfg["retain"], previous
            )
        final = pilot if chosen == ids else point("selected", chosen, n)[0]
        rows.append(
            {
                "frame": i,
                "indices": chosen,
                "electrons": n,
                "assignment_weights": weights,
                "occupations": pilot["occupations"],
                "pilot_Ha": pilot["energy"],
                "energy_Ha": final["energy"],
                "changed": bool(previous and previous != set(chosen)),
            }
        )
        previous = set(chosen)
    if not rows:
        raise ValueError("Empty trajectory")
    return {
        "frames": rows,
        "selection": "natural occupations mapped onto canonical MO indices",
        "energy_Ha": [r["energy_Ha"] for r in rows],
    }


def periodic():
    from pyscf import fci
    from pyscf.pbc import gto, scf

    cfg = json.loads(Path("periodic.json").read_text())
    n, nel, m = (int(cfg[k]) for k in ("orbitals", "electrons", "mesh"))
    if (
        not 2 <= n <= 14
        or nel % 2
        or not 0 < nel < 2 * n
        or not 9 <= m <= 201
        or cfg["charge"] != 0
    ):
        raise ValueError("Check neutral periodic singlet, mesh and active size")
    cell = gto.M(
        atom=cfg["atoms"],
        a=cfg["cell"],
        unit="Angstrom",
        basis=cfg["basis"],
        pseudo=cfg["potential"],
        mesh=[m] * 3,
        verbose=3,
    )
    mf = scf.RHF(cell, exxdiv=None).run(conv_tol=1e-9)
    core = (cell.nelectron - nel) // 2
    if not mf.converged or core < 0 or core + n > mf.mo_coeff.shape[1]:
        raise ValueError("Unconverged periodic reference or unavailable bands")
    c = mf.mo_coeff[:, core : core + n]
    frozen = mf.mo_coeff[:, :core]
    dm = 2 * frozen @ frozen.T
    h = mf.get_hcore()
    v = mf.get_veff(cell, dm)
    e0 = cell.energy_nuc() + np.sum(dm * (h + 0.5 * v))
    h1 = c.T @ (h + v) @ c
    eri = mf.with_df.ao2mo(c, compact=False).reshape((n,) * 4)
    solver = fci.direct_spin0.FCI()
    e, ci = solver.kernel(h1, eri, n, nel, ecore=e0)
    if not solver.converged:
        raise ValueError("Periodic active space did not converge")
    occ = np.linalg.eigvalsh(solver.make_rdm1(ci, n, nel))[::-1]
    result = {
        "engine": "PySCF PBC RHF + CASCI (Gamma, exxdiv=None)",
        "reference_Ha": float(mf.e_tot),
        "energy_Ha": float(e),
        "occupations": occ.tolist(),
        "frozen": core,
    }
    Path("periodic-result.json").write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    periodic()
