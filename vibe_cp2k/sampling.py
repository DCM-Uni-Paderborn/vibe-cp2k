"""Multidimensional native CP2K bias potentials, WHAM and unbinned MBAR."""

import json
import re
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from .quickstep import section

SIZE = {"DISTANCE": 2, "ANGLE": 3, "TORSION": 4}
KB = 3.166811563455608e-6  # Hartree per kelvin


def configure(o, n):
    definitions = []
    bias = []
    umbrella = o.metadyn == "Umbrella"
    for i, line in enumerate(o.cv_rows.splitlines(), 1):
        key, *params = line.upper().split()
        if key not in SIZE or len(params) != SIZE[key] + 1 + umbrella:
            raise ValueError("Use distance, angle or torsion, atom indices, then width or target K")
        ids = list(map(int, params[: SIZE[key]]))
        values = list(map(float, params[SIZE[key] :]))
        if (
            len(set(ids)) != len(ids)
            or min(ids) < 1
            or max(ids) > n
            or not np.isfinite(values).all()
            or values[-1] <= 0
        ):
            raise ValueError("Check CV atoms, width or spring coefficient")
        definitions.append(section("COLVAR", section(key, "ATOMS " + " ".join(map(str, ids)))))
        if umbrella:
            bias.append(
                section(
                    "COLLECTIVE",
                    f"COLVAR {i}",
                    "INTERMOLECULAR T",
                    f"TARGET {values[0]:.14g}",
                    section("RESTRAINT", f"K {values[1]:.14g}"),
                )
            )
        else:
            bias.append(section("METAVAR", f"COLVAR {i}", f"SCALE {values[0]:.14g}"))
    if not definitions:
        raise ValueError("Provide at least one collective variable")
    if umbrella:
        block = section("CONSTRAINT", *bias)
    else:
        wt = o.metadyn == "Well-tempered"
        if wt and o.wt_gamma <= 1:
            raise ValueError("Choose γ > 1")
        block = section(
            "FREE_ENERGY",
            section(
                "METADYN",
                "DO_HILLS T",
                f"NT_HILLS {o.hill_steps}",
                f"WW [hartree] {o.hill_height:.14g}",
                f"WELL_TEMPERED T\nWTGAMMA {o.wt_gamma:.12g}" if wt else "",
                *bias,
                section("PRINT", section("COLVAR ON"), section("HILLS ON")),
            ),
        )
    return "\n".join(definitions), [block]


def wrap(d, periods):
    periods = np.asarray(periods, float)
    if periods.shape != (d.shape[-1],) or not np.isfinite(periods).all() or np.any(periods < 0):
        raise ValueError("Supply one period per CV, zero for non-periodic coordinates")
    safe = np.where(periods, periods, 1.0)
    return d - periods * np.rint(d / safe)


def axes(grid):
    result = []
    for a, b, n in grid:
        if not (np.isfinite([a, b, n]).all() and b > a and int(n) == n and n >= 1):
            raise ValueError("Specify min, max and positive bin count for each CV")
        result.append(np.linspace(a, b, int(n) + 1))
    if not result:
        raise ValueError("Missing grid")
    centers = [(x[1:] + x[:-1]) / 2 for x in result]
    return (
        result,
        centers,
        np.stack(np.meshgrid(*centers, indexing="ij"), -1).reshape(-1, len(result)),
    )


def deposited(text, grid, periods=None):
    """CP2K saves WT heights scaled to the free-energy surface in its restart."""
    body = text.upper()
    if re.search(
        r"(?m)^\s*&?(?:MULTIPLE_WALKERS|SLOW_GROWTH|HILLS_SHAPE|WALL|LAGRANGE|INTERVAL)\b", body
    ):
        raise ValueError("Choose Gaussian hills without walls, walkers or extended dynamics")
    _, centers, points = axes(grid)
    d = len(centers)
    periods = [0] * d if periods is None else periods
    count = re.findall(r"(?m)^\s*NHILLS_START_VAL\s+(\d+)\s*$", body)
    if len(count) != 1 or int(count[0]) < 1 or len(re.findall(r"(?m)^\s*&METAVAR\b", body)) != d:
        raise ValueError("Check grid dimension and number of hills")
    n = int(count[0])

    def values(kind, size):
        tag = "SPAWNED_HILLS_" + kind
        block = re.findall(r"&" + tag + r"\s+(.*?)\s*&END\s+" + tag + r"\b", body, re.DOTALL)
        if len(block) != 1:
            raise ValueError("Missing or repeated " + tag)
        a = np.array(block[0].replace("D", "E").split(), float)
        if a.size != n * size or not np.isfinite(a).all():
            raise ValueError("Incomplete hill history")
        return a.reshape(n, size)

    pos, scales, heights = values("POS", d), values("SCALE", d), values("HEIGHT", 1)
    if np.any(scales <= 0):
        raise ValueError("Hill widths must be positive")
    gamma = re.findall(r"(?m)^\s*WTGAMMA\s+(\S+)", body)
    factor = 1.0
    if re.search(r"(?m)^\s*WELL_TEMPERED(?:[ \t]+(?:T|TRUE|\.TRUE\.))?[ \t]*$", body):
        if len(gamma) != 1 or not float(gamma[0]) > 1:
            raise ValueError("Use a fixed WTGAMMA > 1 for bias reconstruction")
        factor = 1 - 1 / float(gamma[0])
    potential = np.zeros(len(points))
    for pos_i, s, h in zip(pos, scales, heights[:, 0], strict=True):
        potential += h * np.exp(-0.5 * np.square(wrap(points - pos_i, periods) / s).sum(axis=1))
    return {
        "hills": n,
        "axes_au": [x.tolist() for x in centers],
        "bias_Ha": (factor * potential).reshape([len(x) for x in centers]).tolist(),
        "free_energy_estimate_Ha": (potential.max() - potential)
        .reshape([len(x) for x in centers])
        .tolist(),
    }


def umbrella(windows, grid, temperature, method="MBAR", periods=None, *, tol=1e-10, maxiter=20000):
    """Single-temperature windows with common physical Hamiltonian and bias K Δs²."""
    edges, centers, bins = axes(grid)
    d = len(edges)
    periods = [0] * d if periods is None else periods
    kt = KB * float(temperature)
    if not windows or not 0 < kt < np.inf or method not in ("WHAM", "MBAR"):
        raise ValueError("Provide umbrella windows, temperature and WHAM or MBAR")
    records = []
    for w in windows:
        x = np.asarray(w["samples"], float)
        if d == 1 and x.ndim == 1:
            x = x[:, None]
        if x.ndim != 2 or x.shape[1] != d or not len(x) or not np.isfinite(x).all():
            raise ValueError("Each window needs finite sample rows, one column per CV")
        records.append(x)
    counts = np.array(list(map(len, records)))
    pos = np.vstack(records)
    targets = np.array([w["center"] for w in windows], float)
    k = np.array([w["K"] for w in windows], float)
    if (
        targets.shape != k.shape
        or k.shape != (len(windows), d)
        or np.any(k < 0)
        or not np.isfinite([k, targets]).all()
    ):
        raise ValueError("Check each center and K vector")
    hist = np.histogramdd(pos, bins=edges)[0].ravel()
    if hist.sum() != len(pos):
        raise ValueError("Grid must cover all samples")
    used = hist > 0
    points = bins[used] if method == "WHAM" else pos
    multiplicity = np.log(hist[used]) if method == "WHAM" else np.zeros(len(pos))
    u = np.array(
        [
            (np.square(wrap(points - c, periods)) * s).sum(axis=1) / kt
            for c, s in zip(targets, k, strict=True)
        ]
    )
    f = np.zeros(len(windows))

    def denominator(f):
        return logsumexp((np.log(counts) + f)[:, None] - u, axis=0)

    for it in range(1, maxiter + 1):
        new = -logsumexp(multiplicity - denominator(f) - u, axis=1)
        new -= new[0]
        change = np.max(abs(f - new))
        f = new
        if change < tol:
            break
    else:
        raise ValueError("Window offsets did not converge. Check overlap.")
    weights = np.exp(f[:, None] - u - denominator(f))
    overlap = ((weights * np.exp(multiplicity)) @ weights.T) * counts
    if len(windows) > 1 and np.sort(np.linalg.eigvals(overlap).real)[-2] > 1 - 1e-9:
        raise ValueError("Disconnected umbrella windows")
    logp = multiplicity - denominator(f)
    prob = np.exp(logp - logsumexp(logp))
    p = np.histogramdd(points, bins=edges, weights=prob)[0]
    energy = np.full_like(p, np.nan)
    energy[p > 0] = -kt * np.log(p[p > 0] / p.max())
    return {
        "method": method,
        "temperature_K": temperature,
        "iterations": it,
        "axes_au": [x.tolist() for x in centers],
        "probability": p.tolist(),
        "free_energy_Ha": np.where(p > 0, energy, None).tolist(),
        "window_offsets_Ha": (kt * f).tolist(),
        "counts": counts.tolist(),
        "overlap": overlap.tolist(),
    }


def evaluate(path):
    path = Path(path)
    config = json.loads(path.read_text())
    if "restart" in config:
        text = (path.parent / config.pop("restart")).read_text()
        return deposited(text, **config)
    for w in config["windows"]:
        if "file" in w:
            w["samples"] = np.loadtxt(
                path.parent / w.pop("file"),
                usecols=w.pop("columns", None),
                ndmin=2,
                skiprows=w.pop("skip", 0),
            )
    return umbrella(**config)
