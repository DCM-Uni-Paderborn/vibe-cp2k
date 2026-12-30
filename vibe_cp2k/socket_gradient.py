"""Analytic derivative of a stationary CP2K HF/socket energy.

All one-body forces, the overlap derivative, the HF kernel and the FULL_GPW
pair potentials use the same CP2K build, orbitals, grids and geometry. No
displacements, molecular integral reconstruction or solver replay.
"""

import os
import re
import subprocess
from pathlib import Path

import numpy as np


def read_ao(path):
    with open(path, "rb") as f:
        n, ns, nat = map(int, np.fromfile(f, "i4", 3))
        if min(n, nat) < 1 or ns not in (1, 2):
            raise ValueError("Invalid response dimensions")
        sizes = np.fromfile(f, "i4", nat)
        if len(sizes) != nat or min(sizes) <= 0 or sum(sizes) != n:
            raise ValueError("Invalid AO centers")
        a = np.fromfile(f, "f8").reshape(1 + 2 * ns, n, n)
    if not np.isfinite(a).all() or not np.allclose(a, a.transpose(0, 2, 1), rtol=0, atol=1.0e-8):
        raise ValueError("Invalid symmetric AO matrix")
    return sizes, a[0], a[1::2], a[2::2]


def canonical(s, f, p):
    val, v = np.linalg.eigh(s)
    if val.min() < 1.0e-9:
        raise ValueError("Remove linear dependencies before solving the orbital response")
    x = v / np.sqrt(val)
    e, u = np.linalg.eigh(x.T @ f @ x)
    c = x @ u
    occ = np.diagonal(c.transpose(0, 2, 1) @ s @ p @ s @ c, axis1=-2, axis2=-1).round()
    ref = (c * occ[:, None, :]) @ c.transpose(0, 2, 1)
    if not np.allclose(ref, p, rtol=0, atol=1.0e-5) or not np.isin(occ, [0, 2 // len(f)]).all():
        raise ValueError("Expected converged canonical integer occupations")
    return e, c, occ


def cumulant(d, g):
    # G_s,pq,t,rs is the derivative with respect to the spin-block
    # pair integrals, before the factor 1/2. Symmetrize each pair.
    ns, m, _ = d.shape
    out = np.empty((ns, m, m, ns, m, m))
    for a in range(ns):
        for b in range(ns):
            ab = g if ns == 1 else (g[1].transpose(2, 3, 0, 1) if a > b else g[a + b])
            t = ab - np.einsum("pq,ij->pqij", d[a], d[b])
            if a == b:
                t += np.einsum("pj,qi->pqij", d[a], d[b]) * (ns / 2)
            out[a, :, :, b] = t
    out = (out + out.swapaxes(1, 2)) / 2
    out = (out + out.swapaxes(4, 5)) / 2
    return (out + out.transpose(3, 4, 5, 0, 1, 2)) / 2


def pair_gradient(path, sizes, d, g, v):
    """Contract GPW pair potentials with collocated AOs and nuclear derivatives."""
    ns, m, _ = d.shape
    with open(path, "rb") as f:
        ng, sp, na, n = map(int, np.fromfile(f, "i4", 4))
        (dv,) = np.fromfile(f, "f8", 1)
        if ng < 1 or (sp, na, n) != (ns, m, sum(sizes)) or not 0 < dv < np.inf:
            raise ValueError("Incompatible GPW response mesh")
        active = np.fromfile(f, "f8", ns * m * n).reshape(ns, m, n)
        offset = f.tell()
    grid = np.memmap(path, mode="r", offset=offset, dtype="f8", shape=(n, 4, ng))
    offset += grid.nbytes
    records = np.memmap(
        path, mode="r", offset=offset, dtype=[("index", "i4", 3), ("phi", "f8", ng)]
    )
    ids = np.asarray(records["index"], dtype=int) - 1
    if len(set(map(tuple, ids))) != len(ids) or any(
        not (0 <= a < ns and 0 <= i <= j < m) for a, i, j in ids
    ):
        raise ValueError("Invalid GPW orbital pair")
    a, i, j = ids.T
    weights = cumulant(d, g)[a, i, j] * (1 + (i != j))[:, None, None, None]
    out = np.zeros((ns, m, n, 4))
    check = np.zeros((len(a), ns, m, m))
    chunk = max(1, 2_000_000 // max(4 * n, len(a) + ns * m))
    for start in range(0, ng, chunk):
        sl = slice(start, min(ng, start + chunk))
        basis = np.ascontiguousarray(grid[:, :, sl])
        orbital = active @ basis[:, 0]
        pot = np.ascontiguousarray(records["phi"][:, sl]) * dv
        check += np.einsum("xg,spg,sqg->xspq", pot, orbital, orbital, optimize=True)
        for spin in range(ns):
            derivative = 2 * np.einsum(
                "xg,xpq,qg->pg", pot, weights[:, spin], orbital[spin], optimize=True
            )
            out[spin] += np.einsum("pg,udg->pud", derivative, basis, optimize=True)
    ref = np.zeros((ns, m, m, ns, m, m))
    ref[a, i, j] = ref[a, j, i] = check
    expected = [v] if ns == 1 else v
    for s1 in range(ns):
        for s2 in range(s1, ns):
            if not np.allclose(ref[s1, :, :, s2], expected[s1 + s2], atol=2.0e-8, rtol=0):
                raise ValueError("GPW pair potentials disagree with socket ERIs")
    nuclear = np.einsum("spud,spu->ud", out[:, :, :, 1:], active)
    return (
        active.transpose(0, 2, 1),
        out[:, :, :, 0].transpose(0, 2, 1),
        np.add.reduceat(nuclear, np.cumsum(sizes) - sizes, axis=0),
    )


def transpose(a):
    return a.swapaxes(-1, -2)


def adjoint(e, c, occ, y, kernel):
    """Enforce all off-diagonal canonical Fock conditions, including oo and vv."""
    ns, n = occ.shape
    s, i, j = np.where(np.broadcast_to(np.tril(np.ones((n, n), bool), -1), (ns, n, n)))
    gap = e[s, i] - e[s, j]
    residual = (y - transpose(y))[s, i, j]
    mixed = np.flatnonzero(occ[s, i] != occ[s, j])
    # In same-occupation blocks the response of the reference density vanishes.
    # An unisolated subspace with nonzero orbital torque is not differentiable.
    zero = abs(gap) < 1.0e-8
    if np.max(abs(residual[zero]), initial=0) > 1.0e-7 or zero[mixed].any():
        raise ValueError("Degenerate boundary in the active or occupied orbital space")
    z = -residual / np.where(zero, 1, gap)
    z[zero] = 0
    z[mixed] = 0
    if len(mixed):
        pert = np.zeros((len(mixed), ns, n, n))
        slot = np.arange(len(mixed)), s[mixed], i[mixed], j[mixed]
        pert[slot] = (occ[s, j] - occ[s, i])[mixed]
        response = transpose(c) @ kernel(c @ (pert + transpose(pert)) @ transpose(c)) @ c
        coupling = response[:, s, i, j]
        h = coupling[:, mixed] + np.diag(gap[mixed])
        z[mixed] = np.linalg.solve(h, -residual[mixed] - coupling @ z)
    zmo = np.zeros_like(y)
    zmo[s, i, j] = z / 2
    return c @ (zmo + transpose(zmo)) @ transpose(c)


def solve(folder, fock, force, reference=None):
    sizes, s, f, p = reference if reference is not None else read_ao(folder / "response-ao.bin")
    e, c, occ = canonical(s, f, p)
    with np.load(folder / "casci.npz", allow_pickle=False) as archive:
        d = archive["rdm1"].reshape(len(f), *archive["h1"].shape[-2:])
        active, dc, grad = pair_gradient(
            folder / "response-grid.bin", sizes, d, archive["rdm2"], archive["eri"]
        )
        one = archive["h1"].reshape(d.shape)
        v = archive["eri"]
    # Map into the full canonical basis without assuming signs or active ordering.
    r = transpose(c) @ s @ active
    if not np.allclose(transpose(r) @ r, np.eye(d.shape[1]), atol=1.0e-7):
        raise ValueError("Active orbitals must be orthonormal")
    core = occ[:, :, None] * np.eye(c.shape[-1])
    ref = transpose(r) @ core @ r
    core -= r @ ref @ transpose(r)
    if not np.allclose(core @ r, 0, atol=1.0e-6):
        raise ValueError("Active orbitals mix the occupied and virtual manifolds")
    dm = core + r @ d @ transpose(r)
    P = c @ dm @ transpose(c)
    fock_d = fock(P[None])[0]
    h = transpose(active) @ fock_d @ active
    for a in range(len(f)):
        for b in range(len(f)):
            ab = v if len(f) == 1 else (v[1].transpose(2, 3, 0, 1) if a > b else v[a + b])
            h[a] -= np.einsum("pqij,ij->pq", ab, d[b])
            if a == b:
                h[a] += np.einsum("piqj,ij->pq", ab, d[b]) * (len(f) / 2)
    if not np.allclose(h, one, atol=4.0e-6, rtol=0):
        raise ValueError(
            f"Converge the embedding density and HF reference before gradients ({np.max(abs(h - one)):.3g})"
        )
    y = 2 * transpose(c) @ fock_d @ c @ dm + transpose(c) @ dc @ transpose(r)
    # HF F[P] is affine. Polarization identities recover both its kernel
    # and the mixed force term exactly, with no small numerical increment.
    z = adjoint(e, c, occ, y, lambda perturb: fock(p + perturb) - fock(p[None]))
    plus, minus = fock(np.stack([p + z, p - z]))
    k = (plus - minus) / 2
    y += 2 * transpose(c) @ (f @ z + k @ p) @ s @ c
    if not np.allclose(y, transpose(y), atol=5.0e-6, rtol=0):
        raise ValueError(f"Orbital response residual {np.abs(y - transpose(y)).max():.3g}")
    w = c @ ((y + transpose(y)) / 4) @ transpose(c)
    zero = np.zeros_like(w)
    result = grad - force(P, w) - (force(p + z, zero) - force(p - z, zero)) / 2
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite active-space gradient")
    return result


def binary():
    from .response_io import select_engine

    return select_engine("ao")[0]


def response(folder, executable, env=None, *, protocol=None):
    """Run analytic force contractions at a fixed nuclear geometry."""
    import tempfile

    folder = Path(folder).resolve()
    body = (folder / "calculation.inp").read_text()
    if not re.search(r"(?im)^\s*&XC_FUNCTIONAL\s+NONE\s*$", body) or not re.search(
        r"(?im)^\s*FRACTION\s+1(?:\.0*)?\s*$", body
    ):
        raise ValueError("An affine Hartree-Fock kernel is required")
    base = re.sub(r"(?ims)^\s*&ACTIVE_SPACE\s*$.*?^\s*&END ACTIVE_SPACE\s*$", "\n", body)
    if base == body:
        raise ValueError("Missing embedded socket section")

    from .response_io import clean_environment, matrices, native_input, select_engine, write_density

    if protocol is None:
        protocol = select_engine("ao", executable)[1]
    native = protocol == "native"
    reference = matrices(folder) if native else read_ao(folder / "response-ao.bin")
    sizes = reference[0]

    def probe(batch, w=None):
        m, ns, n, _ = batch.shape
        text = base
        if w is not None:
            text = re.sub(r"RUN_TYPE\s+ENERGY\b", "RUN_TYPE ENERGY_FORCE", text)
            text = text.replace(
                "&END FORCE_EVAL",
                "&PRINT\n&FORCES ON\nFILENAME =response.forces\nNDIGITS 16\n&END FORCES\n&END PRINT\n&END FORCE_EVAL",
            )
        with tempfile.TemporaryDirectory(dir=folder, prefix=".response-") as work:
            dest = Path(work)
            probe_env = clean_environment(env or os.environ)
            if native:
                text = native_input(text, "FOCK" if w is None else "FORCE")
                write_density(dest, batch, w)
            else:
                with (dest / "response-input.bin").open("xb") as f:
                    np.array([n, ns, m], dtype="i4").tofile(f)
                    np.asarray(batch, "f8").tofile(f)
                    if w is not None:
                        np.asarray(w, "f8").tofile(f)
                probe_env["CP2K_AO_RESPONSE"] = "KERNEL" if w is None else "FORCE"
            (dest / "probe.inp").write_text(text)
            with (dest / "probe.log").open("w") as log:
                run = subprocess.run(
                    [str(executable), "-i", "probe.inp"],
                    cwd=dest,
                    env=probe_env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            if (
                run.returncode
                or not (
                    dest / ("response-matrices.dat" if native else "response-output.bin")
                ).is_file()
            ):
                (folder / "response-failure.log").write_bytes((dest / "probe.log").read_bytes())
                raise RuntimeError("CP2K response build required. See response-failure.log")
            if native:
                output = matrices(dest, batch.shape)
                if w is None:
                    return output
            elif w is None:
                return np.fromfile(dest / "response-output.bin", "f8").reshape(batch.shape)
            grad = np.array(
                [
                    list(map(float, row.split()[-3:]))
                    for row in (dest / "response.forces").read_text().splitlines()
                    if re.match(r"^\s*\d+\s+\d+\s+[A-Za-z]", row)
                ]
            )
            if grad.shape != (len(sizes), 3):
                raise ValueError("Missing or incomplete AO response forces")
            return grad

    return solve(folder, probe, lambda p, w: probe(p[None], w), reference)
