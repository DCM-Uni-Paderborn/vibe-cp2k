"""Trajectory reductions with workspace independent of the number of frames."""

import itertools
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.stats import linregress

from .analysis import atom_mask, centers, groups
from .dynamics import array, rdf, unwrap
from .mdsource import source


def summary(src, key, start, stop, points):
    """Use every finite sample for moments. Only the plot is decimated."""
    if type(points) != int or points < 2:
        raise ValueError("Choose at least two plot points")
    wanted = iter(np.linspace(start, stop - 1, min(stop - start, points), dtype=int))
    target = next(wanted)
    frames, series = [], []
    mean = m2 = 0.0
    low = high = None
    n = size = 0
    for i, value in enumerate(src.scalars(key)):
        size += 1
        if not start <= i < stop:
            continue
        if i == target:
            frames.append(i + 1)
            series.append(value)
            target = next(wanted, None)
        if value is not None:
            v = float(value)
            if not np.isfinite(v):
                raise ValueError("Nonfinite time series")
            n += 1
            delta = v - mean
            mean += delta / n
            m2 += delta * (v - mean)
            low = v if low is None else min(low, v)
            high = v if high is None else max(high, v)
    if size != src.n or not n:
        raise ValueError(f"No aligned scalar series for {key}")
    return {
        "series": {key: series},
        "frames_1based": frames,
        "statistics": {
            key: {
                "count": n,
                "missing": stop - start - n,
                "mean": mean,
                "std": float(np.sqrt(m2 / (n - 1))) if n > 1 else None,
                "min": low,
                "max": high,
            }
        },
    }


def radial(src, first, second, ids, start, stop, block, bins, radius):
    if not all(src.pbc):
        raise ValueError("RDF needs a periodic 3D cell")
    if radius is None:
        # A first pass over just the cells gives a common NPT bin grid.
        radius = min(
            0.5 / np.linalg.norm(np.linalg.inv(row["lattice"]), axis=1).max()
            for row in src.batches(["lattice"], start, stop, block)
        )
    g = np.zeros(bins)
    coord = np.zeros(bins)
    for row in src.batches(["coords", "lattice"], start, stop, block):
        part = rdf(row["coords"], row["lattice"], first, second, bins, radius, ids)
        weight = len(row["coords"]) / (stop - start)
        g += np.asarray(part["g_r"]) * weight
        coord += np.asarray(part["coordination"]) * weight
    return {**part, "g_r": g.tolist(), "coordination": coord.tolist()}


def force_summary(src, first, start, stop, block):
    count = stop - start
    if "forces" not in src.members:
        raise ValueError("No saved forces")
    selected = np.flatnonzero(first) + 1
    total = 0.0
    peak = -1
    keys = ["coords", "forces"] if count == 1 else ["forces"]
    for row in src.batches(keys, start, stop, block):
        f = row["forces"][:, first]
        if count == 1:
            result = {
                "indices_1based": selected.tolist(),
                "position_A": row["coords"][:, first].tolist(),
                "forces_Ha_bohr": f.tolist(),
            }
        sq = np.sum(f * f, axis=-1)
        total += sq.sum()
        i, j = np.unravel_index(sq.argmax(), sq.shape)
        if sq[i, j] > peak:
            peak = sq[i, j]
            frame, atom = int(start + i + 1), int(selected[j])
        start += len(f)
    return (
        result
        if count == 1
        else {
            "rms_Ha_bohr": float(np.sqrt(total / (count * len(selected)))),
            "max_Ha_bohr": float(np.sqrt(peak)),
            "max_frame_1based": frame,
            "max_atom_1based": atom,
        }
    )


def paired(history, batch, limit):
    """For each delay, pair every new endpoint with its origin exactly once."""
    buf = batch if history is None else np.concatenate((history, batch))
    for k in range(min(limit + 1, len(buf))):
        begin = max(k, len(buf) - len(batch))
        yield k, buf[begin:], buf[begin - k : len(buf) - k]


def tail(history, batch, limit):
    if history is not None and len(batch) < limit:
        batch = np.concatenate((history, batch))
    return batch[-limit:].copy()


def transport_stream(src, first, ids, masses, start, stop, block, limit, fit, drift):
    n = stop - start
    if type(limit) != int or limit < 1 or n < 3:
        raise ValueError("Select at least three MD frames and a positive max_lag")
    if not getattr(src, "periodicity_known", True):
        raise ValueError("Specify a cell or explicitly set nonperiodic=true for XYZ transport")
    limit = min(n - 1, limit)
    saved = "velocities" in src.members
    keys = ["coords", "times"]
    if saved:
        keys.append("velocities")
    if any(src.pbc) or "lattice" in src.members:
        keys.append("lattice")
    tensor = np.zeros((limit + 1, 3, 3))
    vacf = np.zeros(min(limit + 1, n if saved else n - 1))
    lag = np.empty(limit + 1)
    fixed = not any(src.pbc) or all(src.pbc)
    prev = last = prior_t = history = vel_history = initial_cell = dt = None
    used = 0
    blocks = None
    if fit is not None:
        lo, hi = fit
        if not 0 <= lo < hi or not np.isfinite(hi):
            raise ValueError("Invalid diffusion fit")
    for row in src.batches(keys, start, stop, block):
        t = row["times"]
        if not used:
            zero = t[0]
        if used < len(lag):
            lag[used : used + len(t)] = t[: len(lag) - used] - zero
        intervals = np.diff(t if prior_t is None else np.r_[prior_t, t])
        prior_t = t[-1]
        if len(intervals):
            if dt is None:
                dt = intervals[0]
                if fit is not None:
                    end = min(limit, int(np.floor(hi / dt + 1.0e-9))) if dt > 0 else 0
                    count = min(16, n // (4 * end + 1))
                    if count >= 4:
                        sizes = np.full(count, n // count)
                        sizes[: n % count] += 1
                        edges = np.r_[0, sizes.cumsum()]
                        blocks = np.zeros((count, limit + 1))
            if intervals.min() <= 0 or not np.allclose(intervals, dt, rtol=1.0e-6, atol=1.0e-9):
                raise ValueError("Uniform strictly increasing MD times in fs required")
        x, v, c = row["coords"], row.get("velocities"), row.get("lattice")
        if c is not None:
            if initial_cell is None:
                initial_cell = c[0].copy()
            fixed = fixed and np.allclose(c, initial_cell, rtol=1.0e-8, atol=1.0e-8)
        if ids is not None:
            x, v = centers(x, v, c, src.pbc, ids, masses)
        else:
            x = x[:, first]
            if saved:
                v = v[:, first]
        particles = x.shape[1]
        if drift and particles < 2:
            raise ValueError("Drift removal needs at least two selected particles")
        # Carry the last wrapped and continuous positions across batch boundaries.
        wrapped = x[-1:].copy()
        if prev is not None:
            x = np.concatenate((prev, x))
            if c is not None:
                c = np.concatenate((c[:1], c))
        x = unwrap(x, c, src.pbc)
        x = x - x[0]
        if last is not None:
            x += last
        last, prev = x[-1].copy(), wrapped
        if drift:
            x -= x.mean(axis=1, keepdims=True)
        if not saved:
            v = np.diff(x, axis=0) / dt if len(x) > 1 else x[:0]
        elif drift:
            v = v - v.mean(axis=1, keepdims=True)
        if used:
            x = x[1:]
        for k, right, left in paired(history, x, limit):
            if not k:
                continue
            d = right - left
            flat = d.reshape(-1, 3)
            tensor[k] += flat.T @ flat
            if blocks is not None and k <= end:
                offset = used + len(x) - len(d)
                for j, (a, b) in enumerate(itertools.pairwise(edges)):
                    i0, i1 = max(a + k - offset, 0), min(b - offset, len(d))
                    if i0 < i1:
                        blocks[j, k] += np.square(d[i0:i1]).sum()
        for k, right, left in paired(vel_history, v, limit):
            if k < len(vacf):
                vacf[k] += np.sum(right * left)
        history = tail(history, x, limit)
        vel_history = tail(vel_history, v, limit)
        used += len(x)
    if used != n:
        raise ValueError("Incomplete trajectory")
    tensor /= ((n - np.arange(len(lag))) * particles)[:, None, None]
    msd = np.trace(tensor, axis1=1, axis2=2)
    vacf /= (n - (not saved) - np.arange(len(vacf))) * particles
    result = {
        "lag_fs": lag.tolist(),
        "msd_A2": msd.tolist(),
        "vacf_lag_fs": lag[: len(vacf)].tolist(),
        "vacf_A2_fs2": vacf.tolist(),
        "velocity_source": "saved" if saved else "finite differences",
        "mean_motion_removed": drift,
    }
    if ids is not None:
        result["molecular_centers"] = particles
    if saved and fixed:
        result["D_vacf_m2_s"] = (cumulative_trapezoid(vacf, lag, initial=0) * 1.0e-5 / 3).tolist()
    if fit is not None:
        mask = (lag >= lo) & (lag <= hi)
        if not fixed or hi > lag[-1] or mask.sum() < 3:
            raise ValueError(
                "Fit needs a fixed 3D cell or isolated system and at least three lags within max_lag"
            )
        line = linregress(lag[mask], msd[mask])
        if not np.isfinite(line.rvalue):
            raise ValueError("No variation in MSD")
        centered = lag[mask] - lag[mask].mean()
        coeff = np.einsum("i,ijk->jk", centered, tensor[mask]) / (centered @ centered) * 1.0e-5 / 2
        estimates = []
        if blocks is not None and int(np.flatnonzero(mask)[-1]) == end:
            for size, sums in zip(sizes, blocks, strict=True):
                values = sums[mask] / ((size - np.flatnonzero(mask)) * particles)
                estimates.append(float(linregress(lag[mask], values).slope * 1.0e-5 / 6))
        result.update(
            D_tensor_m2_s=coeff.tolist(),
            D_block_values_m2_s=estimates,
            D_block_se_m2_s=float(np.std(estimates, ddof=1) / np.sqrt(len(estimates)))
            if estimates
            else None,
            D_block_frames_min=n // len(estimates) if estimates else None,
            fit_fs=list(fit),
            D_3d_m2_s=float(line.slope * 1.0e-5 / 6),
            r_squared=float(line.rvalue**2),
            intercept_A2=float(line.intercept),
        )
    return result


def stream_md(
    path,
    kind="series",
    species="*",
    pair="*",
    start=0,
    stop=None,
    bins=100,
    radius=None,
    fit=None,
    drift=False,
    molecules="",
    masses=None,
    max_lag=64,
    block=64,
    observable="potential_Ha",
    points=512,
    atoms=None,
    interval=(0, 5),
    kelvin=300,
    **files,
):
    """Fixed block and delay lengths, regardless of the total trajectory length."""
    with source(Path(path), **files) as src:
        stop = src.n if stop is None else stop
        if (
            not all(type(v) == int for v in (start, stop, block, bins))
            or not 0 <= start < stop <= src.n
            or min(block, bins) < 1
        ):
            raise ValueError("Check frame interval, block size and bin count")
        if kind == "series":
            return summary(src, observable, start, stop, points)
        if kind == "distance":
            from .analysis import distance_profile

            keys = ["coords", "lattice"] if any(src.pbc) else ["coords"]
            return distance_profile(
                src.batches(keys, start, stop, block), src.pbc, atoms, interval, bins, kelvin
            )
        first = atom_mask(src.symbols, species)
        ids = groups(molecules, len(src.symbols)) if molecules.strip() else None
        if kind == "rdf":
            return radial(
                src, first, atom_mask(src.symbols, pair), ids, start, stop, block, bins, radius
            )
        if kind == "forces":
            return force_summary(src, first, start, stop, block)
        if kind != "transport":
            raise ValueError("Choose series, distance, rdf, transport or forces")
        if ids is not None:
            if species != "*":
                raise ValueError("Use * with complete molecular groups")
            if masses is None:
                try:
                    from vibeviewer.elements import STANDARD_ATOMIC_WEIGHTS
                except ImportError as exc:
                    raise ValueError("Supply masses or install Viewer for atomic weights") from exc
                from .core import SYMBOL_TO_Z

                masses = [STANDARD_ATOMIC_WEIGHTS[SYMBOL_TO_Z[s]] for s in src.symbols]
            masses = array(masses)
            if masses.shape != src.symbols.shape:
                raise ValueError("Supply one mass for each atom")
        return transport_stream(src, first, ids, masses, start, stop, block, max_lag, fit, drift)
