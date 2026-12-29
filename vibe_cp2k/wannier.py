"""Wannier90 interface for Gaussian Bloch archives. Use cell-periodic overlaps."""

import os
import shutil
import subprocess

import numpy as np

from .overlap import cross_overlap
from .populations import ANG, EV, States
from .solid import mesh


def overlap(st, left, right, shift, bands):
    k, _, _, c, _, _ = st.blocks[left]
    q, _, _, d, _, _ = st.blocks[right]
    s = cross_overlap(st.basis(k), st.basis(q + shift))
    a = c[:bands].reshape(bands, -1, len(s))
    b = d[:bands].reshape(bands, -1, len(s))
    return np.einsum("isa,ab,jsb->ij", a.conj(), s, b, optimize=True)


def path_points(vertices, count):
    v = np.asarray([line.split() for line in vertices.splitlines() if line.strip()], float)
    if v.ndim != 2 or len(v) < 2 or v.shape[1] != 3 or count < 1 or not np.isfinite(v).all():
        raise ValueError("Provide at least two fractional path vertices and one interval")
    return np.concatenate([*np.linspace(v[:-1], v[1:], count, endpoint=False, axis=1), v[-1:]])


def interpolate(path, points, nw):
    with path.open() as f:
        next(f)
        if int(next(f)) != nw:
            raise ValueError("Wrong number of Wannier functions")
        nr = int(next(f))
        weights = []
        while len(weights) < nr:
            weights.extend(map(int, next(f).split()))
        if len(weights) != nr or min(weights) < 1:
            raise ValueError("Invalid Wigner-Seitz multiplicity")
        hk = np.zeros((len(points), nw, nw), complex)
        for w in weights:
            h = np.full((nw, nw), np.nan, complex)
            for entry in range(nw * nw):
                x, y, z, i, j, re, im = next(f).split()
                r = (int(x), int(y), int(z))
                if entry == 0:
                    cell = r
                if cell != r or not (1 <= int(i) <= nw and 1 <= int(j) <= nw):
                    raise ValueError("Invalid real-space matrix block")
                h[int(i) - 1, int(j) - 1] = complex(float(re), float(im))
            hk += np.exp(2j * np.pi * (points @ r))[:, None, None] * h / w
    if not np.allclose(hk, hk.swapaxes(1, 2).conj(), atol=5e-5, rtol=0):
        raise ValueError("Non-Hermitian interpolated Hamiltonian")
    return np.linalg.eigvalsh(hk)


def run(mode, xyz, cfg, opts, folder, plan, charge, mult):
    from scipy.linalg import qr

    binary = shutil.which(os.environ.get("WANNIER90_EXECUTABLE", "wannier90.x"))
    if not binary:
        raise ValueError("Install Wannier90 or set WANNIER90_EXECUTABLE")
    st = States(cfg["qvf"])
    grid = mesh(st, int(cfg["spin"]))
    ids = list(grid.flat)
    kpoints = np.asarray([st.blocks[i][0] for i in ids])
    nw, nb, niter = map(int, (cfg["wann"], cfg["bands"], cfg["iterations"]))
    if (
        not 1 <= nw <= nb
        or niter < 1
        or any(len(st.blocks[i][3]) < nb or st.blocks[i][-1] is None for i in ids)
    ):
        raise ValueError("Check window, retained orbital count and iteration budget")
    points = path_points(cfg["path_k"], int(cfg["points"]))
    lines = [
        f"num_wann={nw}",
        f"num_bands={nb}",
        f"num_iter={niter}",
        f"dis_num_iter={niter}",
        "write_hr=true",
        "use_ws_distance=false",
        "mp_grid=" + " ".join(map(str, grid.shape)),
    ]
    if cfg["frozen"].strip():
        lo, hi = map(float, cfg["frozen"].split())
        if not np.isfinite([lo, hi]).all() or lo >= hi or nw == nb:
            raise ValueError("Use increasing frozen window bounds for disentanglement")
        lines.extend([f"dis_froz_min={lo}", f"dis_froz_max={hi}"])

    def rows(x):
        return [" ".join(f"{v:.15g}" for v in row) for row in x]

    lines += [
        "begin unit_cell_cart",
        "ang",
        *rows(st.cell * ANG),
        "end unit_cell_cart",
        "begin atoms_cart",
        "ang",
    ]
    lines.extend(
        f"{atom.symbol} {r}" for atom, r in zip(st.st.atoms, rows(st.xyz * ANG), strict=True)
    )
    lines += ["end atoms_cart", "begin kpoints", *rows(kpoints), "end kpoints"]
    (folder / "bands.win").write_text("\n".join(lines) + "\n")

    def launch(*args):
        with (folder / "wannier.log").open("a") as out:
            subprocess.run(
                [binary, *args, "bands"],
                cwd=folder,
                check=True,
                stdout=out,
                stderr=subprocess.STDOUT,
            )

    launch("-pp")
    lines = (
        (folder / "bands.nnkp")
        .read_text()
        .lower()
        .split("begin nnkpts")[1]
        .split("end nnkpts")[0]
        .split()
    )
    neighbours = int(lines.pop(0))
    pairs = np.asarray(lines, int).reshape(len(ids) * neighbours, 5)
    with (folder / "bands.mmn").open("w") as mmn:
        print("Cell periodic overlaps", file=mmn)
        print(nb, len(ids), neighbours, file=mmn)
        for i, j, *g in pairs:
            print(i, j, *g, file=mmn)
            for v in overlap(st, ids[i - 1], ids[j - 1], g, nb).T.flat:
                print(f"{v.real:.15g} {v.imag:.15g}", file=mmn)
    trials = [int(v) - 1 for v in cfg["trial"].split()]
    with (folder / "bands.amn").open("w") as amn, (folder / "bands.eig").open("w") as eig:
        print("Gaussian trial projections", file=amn)
        print(nb, len(ids), nw, file=amn)
        for ik, i in enumerate(ids, 1):
            k, _, _, c, _, e = st.blocks[i]
            basis = st.basis(k)
            s = cross_overlap(basis, basis)
            a = (c[:nb].conj().reshape(nb, -1, len(s)) @ s).reshape(nb, -1)
            if not trials:
                trials = qr(a[:nw], mode="economic", pivoting=True)[2][:nw].tolist()
            if (
                len(trials) != nw
                or min(trials) < 0
                or max(trials) >= a.shape[1]
                or np.linalg.matrix_rank(a[:, trials]) < nw
            ):
                raise ValueError(f"Select {nw} independent trial AO indices for the entire mesh")
            for j, col in enumerate(trials, 1):
                for band, v in enumerate(a[:, col], 1):
                    print(band, j, ik, v.real, v.imag, file=amn)
            for j, v in enumerate(e[:nb], 1):
                print(j, ik, v * EV, file=eig)
    launch()
    h = folder / "bands_hr.dat"
    out = (folder / "bands.wout").read_text(errors="replace")
    if not h.is_file() or "Final State" not in out:
        raise ValueError("Inspect bands.wout for localization errors")
    result = interpolate(h, points, nw)
    centers = []
    for line in out.rsplit("Final State", 1)[1].splitlines():
        if "WF centre and spread" in line:
            centers.append(
                [float(v) for v in line.split("(")[1].replace(",", " ").replace(")", " ").split()]
            )
    if len(centers) != nw:
        raise ValueError("Missing Wannier centres")
    return {
        "k": points.tolist(),
        "bands_eV": result.tolist(),
        "centres_A": [r[:3] for r in centers],
        "spreads_A2": [r[3] for r in centers],
        "disentangled": nb > nw,
        "trial_ao": [int(i + 1) for i in trials],
        "hamiltonian": "bands_hr.dat",
        "localization_converged": "convergence criteria satisfied" in out.lower(),
    }
