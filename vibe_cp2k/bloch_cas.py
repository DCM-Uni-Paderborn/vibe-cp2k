"""Correlate selected complex CP2K Bloch states in a fixed crystal-momentum sector."""

import tempfile
from itertools import combinations, product
from pathlib import Path

import numpy as np


def bare_pairs(phi, k, cell, nk):
    """Chemists' (pq|rs) on a uniform primitive grid, omitting only zero wavevector."""
    n, m = phi.shape[:2]
    vol = abs(np.linalg.det(cell))
    xyz = np.indices((m,) * 3).reshape(3, -1).T / m
    g = np.stack(np.meshgrid(*([np.fft.fftfreq(m) * m] * 3), indexing="ij"), axis=-1).reshape(-1, 3)
    b = 2 * np.pi * np.linalg.inv(cell).T
    groups = {}
    for p, q in product(range(n), repeat=2):
        shift = k[q] - k[p]
        key = tuple(np.round(shift - np.floor(shift + 0.5 + 1e-10), 9))
        groups.setdefault(key, []).append((p, q))
    eri = np.zeros((n,) * 4, complex)
    for shift, pairs in groups.items():
        g2 = np.sum(((g + shift) @ b) ** 2, axis=1)
        kernel = np.divide(4 * np.pi * vol / nk, g2, out=np.zeros_like(g2), where=g2 > 1.0e-16)
        phase = np.exp(-2j * np.pi * (xyz @ shift)).reshape((m,) * 3)
        f = np.array(
            [np.fft.fftn(phi[p].conj() * phi[q] * phase, norm="forward").ravel() for p, q in pairs]
        )
        v = (f * kernel) @ f.conj().T
        p, q = np.asarray(pairs).T
        eri[p[:, None], q[:, None], q, p] = v
    return (eri + eri.transpose(2, 3, 0, 1)) / 2


def project(bands, indices, m):
    from .partial import _basis

    wf = bands.wf
    if (
        bands.cell is None
        or not all(bands.st.pbc)
        or bands.meta.get("x_spinor")
        or getattr(wf, "n_spin", 0) != 1
    ):
        raise ValueError("Provide a complete restricted 3D CP2K Bloch wavefunction")
    nk = len(bands.blocks)
    mesh = np.array(wf.mesh, int)
    if np.prod(mesh) != nk or not all(abs(row[1] * nk - 1) < 1.0e-7 for row in bands.blocks):
        raise ValueError("Use the full uniform mesh")
    if len(set(indices)) != len(indices) or len(indices) < 2 or m < 7 or m % 2 != 1:
        raise ValueError("Choose distinct k:band pairs and an odd grid of at least seven points")
    grid = np.indices((m,) * 3).reshape(3, -1).T / m @ bands.cell
    phi = np.empty((len(indices), len(grid)), complex)
    k, eps, occ = [], [], []
    for i, j in indices:
        if not (1 <= i <= nk and 1 <= j <= len(bands.blocks[i - 1][3])):
            raise ValueError("Unavailable k point or band (indices start at 1)")
        point, _, _, _, o, e = bands.blocks[i - 1]
        k.append(point)
        eps.append(e[j - 1])
        occ.append(o[j - 1])
    occ = np.asarray(occ) / 2
    if not np.allclose(occ, occ.round(), atol=1.0e-7, rtol=0) or not 0 < sum(occ.round()) < len(
        indices
    ):
        raise ValueError("Include occupied and empty integer-occupation bands")
    occ = occ.round().astype(int)
    vol = abs(np.linalg.det(bands.cell))
    error = 0.0
    for i in sorted({i for i, j in indices}):
        point, _, _, c, _, _ = bands.blocks[i - 1]
        ix, mo = map(
            list, zip(*[(a, j - 1) for a, (b, j) in enumerate(indices) if b == i], strict=True)
        )
        for start in range(0, len(grid), 8192):
            s = slice(start, start + 8192)
            ao = _basis(grid[s], wf, bands.xyz, bands.cell, bands.st.pbc, False, point)[0]
            phi[ix, s] = c[mo] @ ao.T
        gram = phi[ix].conj() @ phi[ix].T * vol / len(grid)
        error = max(error, float(abs(gram - np.eye(len(mo))).max()))
    if error > 2.0e-3 or not np.isfinite(eps).all():
        raise ValueError(f"Check band data and increase grid (overlap error {error:.3g})")
    k = np.stack(k)
    numbers = (k - wf.kpoints[0]) * mesh
    if np.max(abs(numbers - numbers.round())) > 1.0e-7:
        raise ValueError("Incommensurate k points")
    v = bare_pairs(phi.reshape((-1, m, m, m)), k, bands.cell, nk)
    # Normal order the bare interaction around the CP2K determinant.
    potential = np.einsum("pqii,i->pq", v, 2 * occ) - np.einsum("piiq,i->pq", v, occ)
    h = np.diag(eps) - potential
    ref = (np.asarray(eps) + h.diagonal().real) @ occ
    return {
        "h": h,
        "v": v,
        "occ": occ,
        "k": k,
        "labels": numbers.round().astype(int) % mesh,
        "mesh": mesh,
        "reference": ref,
        "indices": indices,
        "overlap_error": error,
    }


def exact(h, v, occ, labels, mesh):
    """Spin-free generators E_pq on the reference momentum sector, M_s=0."""
    from math import comb

    from scipy.sparse import coo_matrix, eye, kron
    from scipy.sparse.linalg import eigsh

    n = len(h)
    ne = sum(occ)
    if comb(n, ne) ** 2 > 2_000_000:
        raise ValueError("Use block2 for larger determinant spaces")
    strings = list(combinations(range(n), ne))
    target = (2 * occ @ labels) % mesh
    basis = [
        sum(1 << int(i) for i in (*a, *(x + n for x in b)))
        for a, b in product(strings, repeat=2)
        if np.array_equal(labels[list(a + b)].sum(0) % mesh, target)
    ]
    dim = len(basis)
    if dim * n * n > 3_000_000:
        raise ValueError("Use block2 for this momentum sector")
    idx = {}
    row = []
    col = []
    vals = []
    for c, ket in enumerate(basis):
        for p, q, s in product(range(n), range(n), (0, n)):
            if not (ket >> (q + s)) & 1:
                continue
            mid = ket ^ (1 << (q + s))
            if (mid >> (p + s)) & 1:
                continue
            sign = (ket & ((1 << (q + s)) - 1)).bit_count() + (
                mid & ((1 << (p + s)) - 1)
            ).bit_count()
            dest = idx.setdefault(mid | (1 << (p + s)), len(idx))
            row.append((p * n + q, dest))
            col.append(c)
            vals.append((-1) ** sign)
    m = len(idx)
    e = coo_matrix((vals, ([i * m + j for i, j in row], col)), shape=(n * n * m, dim)).tocsr()
    work = v.swapaxes(0, 1).reshape(n * n, -1)
    one = h - 0.5 * np.einsum("pqqr->pr", v)
    identity = coo_matrix(
        (np.ones(dim), ([idx[k] for k in basis], np.arange(dim))), shape=(m, dim)
    ).tocsr()
    mat = identity.T @ kron(one.reshape(1, -1), eye(m), format="csr") @ e
    mat += 0.5 * e.T @ kron(work, eye(m), format="csr") @ e
    if abs(mat - mat.conj().T).max() > 1.0e-8:
        raise ValueError("Non-Hermitian projected Hamiltonian")
    val, u = (
        np.linalg.eigh(mat.toarray()) if dim <= 256 else eigsh(mat, k=1, which="SA", tol=1.0e-11)
    )
    dm = ((identity @ u[:, 0]).conj() @ (e @ u[:, 0]).reshape(-1, m).T).reshape(n, n)
    return float(val[0]), dm, dim


def tensor(h, v, occ, labels, mesh, bond, sweeps):
    """Use one cyclic symmetry per nontrivial mesh axis in complex block2."""
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes

    if len(h) < 3 or bond < 2 or sweeps < 5:
        raise ValueError("Provide >=3 states, >=2 bond dimension and >=5 sweeps")
    with tempfile.TemporaryDirectory(dir=".") as scratch:
        drv = DMRGDriver(
            scratch=scratch, symm_type=SymmetryTypes.SAny | SymmetryTypes.CPX, n_threads=1
        )
        try:
            axes = mesh > 1
            mods = mesh[axes]
            drv.set_symmetry_groups("U1Fermi", "U1", *(f"Z{m}" for m in mods))
            q = drv.bw.SX
            ks = labels[:, axes]
            target = q(int(2 * sum(occ)), 0, *map(int, (2 * occ @ ks) % mods))
            drv.initialize_system(n_sites=len(h), vacuum=q(), target=target, hamil_init=False)
            site = []
            for k in ks:
                site.append(
                    [
                        (q(), 1),
                        (q(1, -1, *map(int, k)), 1),
                        (q(1, 1, *map(int, k)), 1),
                        (q(2, 0, *map(int, (2 * k) % mods)), 1),
                    ]
                )
            a = np.zeros((4, 4))
            b = a.copy()
            a[2, 0] = a[3, 1] = b[1, 0] = 1
            b[3, 2] = -1
            ops = {"": np.eye(4), "c": a, "d": a.T, "C": b, "D": b.T}
            drv.ghamil = drv.get_custom_hamiltonian(site, [ops] * len(site), orb_dependent_ops="")

            # block2's default orbital labels combine via XOR. Crystal momenta
            # add modulo the respective mesh sizes, also across an MPO cut.
            def quanta(self, ref, expr, idxs, k):
                parts = [q(), q()]
                for j, (op, ix) in enumerate(zip(expr, idxs, strict=True)):
                    side = int(j >= k)
                    parts[side] = parts[side] + self.site_norm_ops[ix][op].info.delta_quantum
                return tuple(parts)

            type(drv.ghamil).get_string_quanta = quanta

            def mpo(h1, h2=None):
                x = drv.expr_builder()
                for s in ("cd", "CD"):
                    x.add_sum_term(s, np.ascontiguousarray(h1, dtype=complex))
                    if h2 is not None:
                        for t in ("cd", "CD"):
                            x.add_sum_term(
                                s[0] + t + s[1],
                                np.ascontiguousarray(h2.transpose(0, 2, 3, 1)),
                                factor=0.5,
                            )
                return drv.get_mpo(x.finalize(fermionic_ops="cdCD"), iprint=0)

            ham = mpo(h, v)
            psi = drv.get_random_mps(tag="BLOCH", bond_dim=bond)
            drv.dmrg(
                ham,
                psi,
                n_sweeps=sweeps,
                bond_dims=[bond],
                noises=[1e-5, 1e-6, 0],
                thrds=[1.0e-16],
                tol=0.0,
                twosite_to_onesite=sweeps - 2,
                iprint=0,
            )
            _, _, energies = drv.get_dmrg_results()
            e = energies.ravel()
            if abs(e[-1] - e[-2]) > 1.0e-8 or not np.isfinite(e).all():
                raise ValueError("Increase DMRG sweeps or bond dimension")
            dm = np.zeros_like(h)
            for i, j in zip(*np.where((labels[:, None] == labels).all(axis=2)), strict=True):
                if i <= j:
                    unit = np.zeros_like(h)
                    unit[i, j] = 1
                    dm[i, j] = drv.expectation(psi, mpo(unit), psi)
                    dm[j, i] = dm[i, j].conjugate()
            return float(e[-1].real), dm, 0
        finally:
            drv.finalize()


def run(mode, xyz, cfg, opts, folder, plan, charge, mult):
    import os
    import subprocess

    from .active import WORKER, worker_environment
    from .populations import States

    pairs = [tuple(map(int, t.split(":"))) for t in cfg["pairs"].split()]
    if any(len(p) != 2 for p in pairs) or int(cfg["grid"]) != cfg["grid"]:
        raise ValueError("Use k:band pairs and an integer grid")
    data = project(States(cfg["qvf"]), pairs, int(cfg["grid"]))
    args = [data[key] for key in ("h", "v", "occ", "labels", "mesh")]
    path = folder / "bloch-integrals.npz"
    np.savez_compressed(path, **data)
    if cfg["bloch_solver"] == "block2 DMRG":
        cmd = [
            WORKER,
            "-IB",
            Path(__file__).absolute(),
            str(int(cfg["periodic_bond"])),
            str(int(cfg["sweeps"])),
        ]
        subprocess.run(cmd, cwd=folder, env=worker_environment(cmd, os.environ.copy()), check=True)
        with np.load(folder / "bloch-density.npz") as result:
            e, d, dim = float(result["energy"]), result["density"], 0
    else:
        e, d, dim = exact(*args)
        np.savez_compressed(folder / "bloch-density.npz", density=d, energy=e)
    occ = data["occ"]
    if not np.allclose(d, d.T.conj()) or abs(np.trace(d) - 2 * sum(occ)) > 1.0e-7:
        raise ValueError("Bad Bloch occupations")
    return {
        "method": mode,
        "solver": cfg["bloch_solver"],
        "active_energy_Ha": e,
        "correction_Ha_per_cell": float((e - data["reference"]) / np.prod(data["mesh"])),
        "momentum_index": ((2 * occ @ data["labels"]) % data["mesh"]).tolist(),
        "sector_size": dim or None,
        "natural_occupations": np.linalg.eigvalsh(d)[::-1].tolist(),
        "overlap_error": data["overlap_error"],
    }


if __name__ == "__main__":
    import sys

    with np.load("bloch-integrals.npz") as archive:
        e, d, _ = tensor(
            *(archive[k] for k in ("h", "v", "occ", "labels", "mesh")), *map(int, sys.argv[1:])
        )
    np.savez_compressed("bloch-density.npz", density=d, energy=e)
