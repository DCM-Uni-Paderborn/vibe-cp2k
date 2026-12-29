"""Conservative fractional populations by routing charge up density gradients."""

from itertools import product

import numpy as np


def edges(rho, step, pbc, directions):
    for d in directions:
        src = tuple(
            slice(max(0, -v), n - max(0, v)) if not wrap else slice(None)
            for n, v, wrap in zip(rho.shape, d, pbc, strict=True)
        )
        climb = np.roll(rho, tuple(-v for v in d), axis=(0, 1, 2))[src] - rho[src]
        yield src, d, np.maximum(climb, 0) / np.dot(d @ step, d @ step)


def fractional(rho, step, pbc, roots):
    # Acyclic since charge only flows to strictly higher density. Batch all
    # currently ready nodes. This avoids an n_voxel by n_attractor array.
    directions = [d for d in product((-1, 0, 1), repeat=3) if any(d)]
    incoming = np.zeros(rho.shape, np.uint8)
    norm = np.zeros_like(rho, dtype=float)
    for src, d, weight in edges(rho, step, pbc, directions):
        norm[src] += weight
        incoming[src] += np.roll(rho, tuple(-v for v in d), axis=(0, 1, 2))[src] < rho[src]
    ready = np.flatnonzero(incoming.ravel() == 0)
    dims = np.array(rho.shape)
    periodic = np.asarray(pbc)
    length = np.linalg.norm(np.asarray(directions) @ step, axis=1) ** 2
    total = rho.astype(float).ravel().copy()
    f = rho.ravel()
    norm = norm.ravel()
    inc = incoming.ravel()
    processed = 0
    while ready.size:
        processed += len(ready)
        ready = ready[norm[ready] > 0]
        if not len(ready):
            break
        xyz = np.stack(np.unravel_index(ready, rho.shape), axis=1)
        scale = total[ready] / norm[ready]
        pending = []
        for d, d2 in zip(directions, length, strict=True):
            target = xyz + d
            keep = np.all(((target >= 0) & (target < dims)) | periodic, axis=1)
            idx = np.ravel_multi_index(target.T, rho.shape, mode="wrap")
            rise = f[idx] - f[ready]
            keep &= rise > 0
            j = idx[keep]
            total[j] += scale[keep] * rise[keep] / d2
            inc[j] -= 1
            pending.append(j[inc[j] == 0])
        ready = np.concatenate(pending)
    result = total[np.ravel_multi_index(roots.T, rho.shape)]
    if processed != rho.size or not np.isclose(result.sum(), rho.sum(), rtol=1e-10, atol=1e-12):
        raise ValueError("Density routing failed charge conservation")
    return result


def refine(st, folder, n, radius, passes, tol):
    from .populations import fields

    if not 0 <= passes <= 4 or n * 2**passes > 160 or tol <= 0:
        raise ValueError(
            "Use up to four doublings with final grid ≤160 and positive electron tolerance"
        )
    history = []
    previous = None
    for level in range(passes + 1):
        dim = n * 2**level
        result = fields(st, folder, dim, radius=radius, fractional=True)
        a = np.array([*result["populations_e"], result["unassigned_e"]])
        error = float(abs(a - previous).max()) if previous is not None else None
        history.append(
            {
                "grid": dim,
                "integral_e": result["integral_e"],
                "max_change_e": error,
                "unassigned_e": result["unassigned_e"],
                "atoms_e": a[:-1].tolist(),
            }
        )
        converged = (
            error is not None
            and error <= tol
            and abs(result["integral_e"] - result["expected_e"]) <= tol
        )
        if converged:
            break
        previous = a
    result.update(refinement=history, grid_converged=converged if passes else None)
    if passes and not converged:
        result.pop("charges_e", None)
        result["warning"] = (
            result.get("warning", "") + " Grid convergence was not reached."
        ).strip()
    return result
