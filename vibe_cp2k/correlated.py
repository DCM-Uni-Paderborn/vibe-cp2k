"""Correlated occupation selection and the isolated periodic CASCI worker."""

import json
import os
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
    from .active import CLIENTS, WORKER, worker_environment
    from .generator import build, geometry, options

    if (mult != 1 and mode != "Periodic CASCI") or opts.get("spin") == "UKS":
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
            spin=mult - 1,
            clients=str(CLIENTS),
        )
        (folder / "periodic.json").write_text(json.dumps(spec, allow_nan=False))
        command = [WORKER, "-IB", Path(__file__).resolve()]
        subprocess.run(
            command, cwd=folder, env=worker_environment(command, os.environ.copy()), check=True
        )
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
    kmesh = list(map(int, cfg.get("cas_kmesh", "1 1 1").split()))
    if len(kmesh) != 3 or min(kmesh) < 1:
        raise ValueError("Specify three positive k-point counts")
    nk = int(np.prod(kmesh))
    spin = cfg.get("spin", 0) * nk
    if (
        n < 2
        or (n < 3 if cfg.get("periodic_solver") == "block2 DMRG" else n > 63)
        or spin < 0
        or (nel - spin) % 2
        or spin > min(nel, 2 * n - nel)
        or not 0 < nel < 2 * n
        or not 9 <= m <= 201
        or cfg["charge"] != 0
    ):
        raise ValueError("Check neutral periodic spin sector, mesh and active size")
    cell = gto.M(
        atom=cfg["atoms"],
        a=cfg["cell"],
        unit="Angstrom",
        basis=cfg["basis"],
        pseudo=cfg["potential"],
        spin=cfg.get("spin", 0),
        mesh=[m] * 3,
        verbose=3,
    )
    if nk > 1:
        from pyscf.pbc.tools.k2gamma import k2gamma

        kpts = cell.make_kpts(kmesh)
        kmf = scf.KRHF(cell, kpts=kpts, exxdiv=None).run(conv_tol=1e-9)
        if not kmf.converged:
            raise ValueError("Unconverged Bloch reference")
        mf = k2gamma(kmf, kmesh=kmesh)
        cell = mf.cell
        cell.spin = spin
        cell.mesh = np.asarray(kmesh) * m
        mf.with_df.mesh = cell.mesh
        if np.max(np.abs(mf.mo_coeff.imag)) > 1.0e-8 or not np.allclose(
            mf.mo_coeff.real.T @ mf.get_ovlp() @ mf.mo_coeff.real,
            np.eye(mf.mo_coeff.shape[1]),
            atol=2e-6,
            rtol=0,
        ):
            raise ValueError("Folded orbitals must be real and orthonormal")
        mf.mo_coeff = mf.mo_coeff.real
        mf.e_tot = kmf.e_tot * nk
        mf.converged = True
    else:
        mf = scf.RHF(cell, exxdiv=None).run(conv_tol=1e-9)
    if (cell.nelectron - nel) % 2:
        raise ValueError("A frozen closed shell requires an even inactive electron count")
    core = (cell.nelectron - nel) // 2
    if not mf.converged or core < 0 or core + n > mf.mo_coeff.shape[1]:
        raise ValueError("Unconverged periodic reference or unavailable bands")
    c = mf.mo_coeff[:, core : core + n]
    frozen = mf.mo_coeff[:, :core]
    if np.any(mf.mo_occ[:core] != 2) or np.any(mf.mo_occ[core + n :] != 0):
        raise ValueError("Folded active space must include all partially occupied states")
    dm = 2 * frozen @ frozen.T
    h = mf.get_hcore()
    j, k = mf.get_jk(cell, dm)
    v = j - 0.5 * k
    e0 = cell.energy_nuc() + np.sum(dm * (h + 0.5 * v))
    h1 = c.T @ (h + v) @ c
    eri = mf.with_df.ao2mo(c, compact=False).reshape((n,) * 4)
    choice = cfg.get("periodic_solver", "PySCF FCI")
    ne = ((nel + spin) // 2, (nel - spin) // 2)
    if choice == "PySCF FCI":
        solver = fci.direct_spin1.FCI() if spin else fci.direct_spin0.FCI()
        if spin:
            solver = fci.addons.fix_spin_(solver, shift=1.0, ss=spin * (spin + 2) / 4)
        e, ci = solver.kernel(h1, eri, n, ne, ecore=e0)
        if not solver.converged:
            raise ValueError("Periodic active space did not converge")
        d, g = solver.make_rdm12(ci, n, ne)
    else:
        import importlib
        import sys

        sys.path.insert(0, cfg["clients"])
        dmrg = choice == "block2 DMRG"
        client = importlib.import_module("client-dmrg" if dmrg else "client-fci")
        flags = (
            ["--bond-dimension", str(int(cfg["periodic_bond"]))] if dmrg else ["--backend", "vibe"]
        )
        if spin:
            args = client.parse_args(flags + ["--uhf"] + (["--symmetry", "su2"] if dmrg else []))
            state, _ = client.prepare(np.stack([eri] * 3), ne, args, np.eye(n))(np.stack([h1, h1]))
            d = state.rdm1.sum(axis=0)
            g = state.rdm2.sum(axis=0) + state.rdm2[1].transpose(2, 3, 0, 1)
        else:
            state, _ = client.prepare(eri, ne, client.parse_args(flags))(h1)
            d, g = state.rdm1, state.rdm2
        e = state.energy + e0
    s2 = nel * (4 - nel) / 4 - 0.5 * np.einsum("pqqp", g)
    if not np.isclose(s2, spin * (spin + 2) / 4, atol=1.0e-6, rtol=0) or not np.isclose(
        e, e0 + np.sum(h1 * d) + 0.5 * np.sum(eri * g), atol=1.0e-7, rtol=0
    ):
        raise ValueError("Inconsistent periodic spin or active density")
    occ = np.linalg.eigvalsh(d)[::-1]
    np.savez_compressed("periodic-cas.npz", h1=h1, eri=eri, rdm1=d, rdm2=g, core=e0, coefficients=c)
    result = {
        "engine": "PySCF PBC folded CASCI (exxdiv=None)",
        "solver": choice,
        "kmesh": kmesh,
        "spin_square": float(s2),
        "per_cell_Ha": float(e / nk),
        "reference_Ha": float(mf.e_tot),
        "energy_Ha": float(e),
        "occupations": occ.tolist(),
        "frozen": core,
    }
    Path("periodic-result.json").write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    periodic()
