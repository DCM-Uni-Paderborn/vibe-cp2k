"""Conservative mixing, continuous QM boundaries and homogeneous pressure control."""

import json

import numpy as np

from .dynamics import image

# CODATA conversion of Ha/angstrom**3 to GPa
GPA = 4359.744722206


def distance(r, a, b, cell, pbc, soft):
    """Minimum inter-group distance or a smooth log-sum-exp minimum, in angstrom."""
    if not 0 <= soft < np.inf or not len(a) or not len(b) or set(a) & set(b):
        raise ValueError("Check disjoint nonempty groups and distance smoothing")
    d = image(r[a, None, :] - r[b], cell, pbc)
    radius = np.linalg.norm(d, axis=-1)
    if radius.min() < 1.0e-9:
        raise ValueError("Overlapping switching sites")
    weights = np.zeros_like(radius)
    if soft:
        weights = np.exp((radius.min() - radius) / soft)
        value = radius.min() - soft * np.log(weights.sum())
        weights /= weights.sum()
    else:
        weights.flat[radius.argmin()] = 1
        value = radius.min()
    g = np.zeros_like(r, dtype=float)
    u = weights[:, :, None] * d / radius[:, :, None]
    g[a] = u.sum(1)
    g[b] = -u.sum(0)
    return value, g


def switch(r, g, inner, outer):
    if not 0 < inner < outer < np.inf:
        raise ValueError("Choose 0 < inner < outer radii")
    t = np.clip((r - inner) / (outer - inner), 0, 1)
    return (1 - t) ** 3 * (1 + 3 * t + 6 * t * t), (
        -30 * t * t * (1 - t) ** 2 / (outer - inner)
    ) * g


def mixed(r, cell, pbc, cfg, opts, point):
    """Nested near/far switches over arbitrary complete CP2K energy-force models."""
    from .generator import indices

    rows = json.loads(cfg["mix_models"])
    if not isinstance(rows, list) or len(rows) < 2:
        raise ValueError("Provide two or more models")
    remain = 1.0
    derivative = np.zeros_like(r, dtype=float)
    e = 0.0
    f = derivative.copy()
    parts = []
    for n, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) - {"settings", "switch", "offset_Ha"}:
            raise ValueError("Expected settings, optional offset_Ha and switch")
        settings = row["settings"]
        if not isinstance(settings, dict) or set(settings) & {"box", "boundary", "run"}:
            raise ValueError("The coupled driver controls cell, boundaries and run type")
        value = 1.0
        grad = np.zeros_like(f)
        if n < len(rows) - 1:
            a, b, lo, hi = row["switch"]
            i, j = [np.array(indices(str(spec), len(r)), int) - 1 for spec in (a, b)]
            value, grad = switch(
                *distance(r, i, j, cell, pbc, cfg.get("smooth_distance", 0)), lo, hi
            )
        elif "switch" in row:
            raise ValueError("Last model must cover the remaining weight without a switch")
        w = remain * value
        g = derivative * value + remain * grad
        derivative -= g
        remain *= 1 - value
        if w == 0 and not g.any():
            continue
        potential, force = point(r, opts | settings)
        aligned = potential - float(row.get("offset_Ha", 0))
        e += w * aligned
        f += w * force - aligned * g
        parts.append(
            {
                "model": n + 1,
                "weight": float(w),
                "energy_Ha": float(potential),
                "aligned_Ha": float(aligned),
            }
        )
    return e, f, parts


def pressure_step(energy, cell, kinetic, dt, cfg):
    """Symmetric homogeneous strain derivative at fixed reduced coordinates.

    Used for weak-coupling relaxation, not to sample an NPT distribution.
    """
    eps = float(cfg["strain"])
    rate = float(cfg["compressibility"]) * dt / float(cfg["cell_tau"])
    if not (0 < eps < 0.05 and 0 < rate < np.inf):
        raise ValueError("Check strain and pressure coupling")
    eye = np.eye(3)
    isotropic = cfg["cell_driver"] == "Isotropic"

    def diff(a):
        return (energy(eye + eps * a) - energy(eye - eps * a)) / (2 * eps)

    if isotropic:
        response = eye * ((np.trace(kinetic) - diff(eye)) / 3)
    else:
        response = kinetic.copy()
        for i, j in zip(*np.triu_indices(3), strict=True):
            basis = np.outer(eye[i], eye[j])
            response[j, i] = response[i, j] = kinetic[i, j] - diff((basis + basis.T) / 2)
    pressure = response * GPA / np.linalg.det(cell)
    change = eye + rate / 3 * (pressure - float(cfg["target_GPa"]) * eye)
    if not np.isfinite(change).all() or max(abs(np.linalg.eigvalsh(change) - 1)) > 0.03:
        raise ValueError("Excessive strain. Reduce time step or increase cell relaxation time")
    return change, pressure


def spin(cfg, atoms, default):
    """Optional multiplicity per whole QM selection, using one-based site sets."""
    table = json.loads(cfg.get("qm_spins", "") or "{}")
    if not isinstance(table, dict):
        raise TypeError("Provide a JSON map of QM atom lists to multiplicities")
    for key, value in table.items():
        if set(map(int, key.split())) == set(atoms):
            if type(value) is not int or value < 1:
                raise ValueError("Invalid multiplicity")
            return value
    return default
