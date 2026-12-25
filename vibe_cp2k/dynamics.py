"""Trajectory numerics. Row cell vectors, angstroms, femtoseconds and GPa."""

from itertools import product

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.spatial import cKDTree
from scipy.stats import linregress


def array(values):
    a = np.asarray(values, dtype=float)
    if not a.size or not np.isfinite(a).all():
        raise ValueError("Expected finite, nonempty data")
    return a


def cell_metrics(cells):
    a = array(cells)
    vol = np.linalg.det(a)
    if a.ndim != 3 or a.shape[1:] != (3, 3) or np.any(vol <= 0):
        raise ValueError("Expected nonsingular right-handed cells")
    lengths = np.linalg.norm(a, axis=2)
    u = a / lengths[:, :, None]
    cosines = (u[:, [1, 2, 0]] * u[:, [2, 0, 1]]).sum(axis=-1)
    angles = np.degrees(np.arccos(np.clip(cosines, -1, 1)))
    return {
        "volume_A3": vol.tolist(),
        **{k + "_A": v.tolist() for k, v in zip("abc", lengths.T)},
        **{k + "_deg": v.tolist() for k, v in zip(("alpha", "beta", "gamma"), angles.T)},
    }


def image(d, cell, pbc):
    """Closest periodic image, including a finite search for skewed cells."""
    inv = np.linalg.inv(cell)
    f = d @ inv
    center = np.rint(f) * pbc
    result = d - center @ cell
    if np.allclose(cell @ cell.T, np.diag(np.diag(cell @ cell.T)), atol=1e-12, rtol=0):
        return result
    square = (result**2).sum(axis=-1)
    # A shorter vector must project inside these reciprocal-plane bounds.
    limits = np.floor(np.sqrt(square.max()) * np.linalg.norm(inv, axis=0) + 0.5).astype(int) * pbc
    base = result.copy()
    for shift in product(*(range(-i, i + 1) for i in limits)):
        trial = base - np.array(shift) @ cell
        norm = (trial**2).sum(axis=-1)
        improved = norm < square
        result[improved] = trial[improved]
        square[improved] = norm[improved]
    return result


def unwrap(coords, cells, pbc):
    x = array(coords)
    if not any(pbc):
        return x
    if cells is None or len(cells) != len(x):
        raise ValueError("Periodic trajectories need aligned cells")
    cell_metrics(cells)
    steps = np.diff(x, axis=0)
    boxes = np.asarray(cells)[1:]
    lengths = np.diagonal(boxes, axis1=1, axis2=2)
    if np.array_equal(boxes, lengths[:, :, None] * np.eye(3)):
        # Broadcast within a streaming block. Fractional displacements use
        # the destination cell, just like the skew-cell implementation.
        frac = steps / lengths[:, None, :]
        shifts = np.rint(frac) * pbc
        if np.any(
            np.isclose(np.abs(frac - shifts)[:, :, np.asarray(pbc, bool)], 0.5, atol=1e-9, rtol=0)
        ):
            raise ValueError("Ambiguous crossing of a half-cell. Sample more frequently.")
        steps -= shifts * lengths[:, None, :]
        return np.concatenate([x[:1], x[0] + steps.cumsum(axis=0)])
    for i, d in enumerate(steps):
        c = cells[i + 1]
        delta = image(d, c, pbc)
        if np.any(
            np.isclose(
                np.abs(delta @ np.linalg.inv(c))[:, np.array(pbc, bool)], 0.5, atol=1e-9, rtol=0
            )
        ):
            raise ValueError("Ambiguous crossing of a half-cell. Sample more frequently.")
        d[:] = delta
    return np.concatenate([x[:1], x[0] + steps.cumsum(axis=0)])


def rdf(coords, cells, first, second, bins=100, radius=None, groups=None):
    """Per-frame, finite-size-normalized RDF for a 3D periodic trajectory."""
    x = array(coords)
    cells = array(cells)
    volumes = cell_metrics(cells)["volume_A3"]
    a, b = np.flatnonzero(first), np.flatnonzero(second)
    labels = np.arange(len(first)) if groups is None else np.asarray(groups)
    if labels.shape != (x.shape[1],) or len(first) != len(labels) or len(second) != len(labels):
        raise ValueError("Check RDF groups and atom masks")
    _, ids = np.unique(labels, return_inverse=True)
    pairs = len(a) * len(b) - int(
        np.bincount(ids[a], minlength=len(ids)) @ np.bincount(ids[b], minlength=len(ids))
    )
    if pairs <= 0 or len(x) != len(cells) or int(bins) != bins or bins < 1:
        raise ValueError("Select two nonempty atom sets with distinct pairs and matching cells")
    bound = 0.5 / np.linalg.norm(np.linalg.inv(cells), axis=1).max()
    cutoff = float(radius) if radius is not None else bound
    if not 0 < cutoff <= bound * (1 + 1e-12):
        raise ValueError(f"RDF radius must be positive and at most {bound:g} Å")
    edges = np.linspace(0, cutoff, int(bins) + 1)
    shells = 4 * np.pi / 3 * np.diff(edges**3)
    g = np.zeros(len(shells))
    counts = g.copy()
    for frame, box, volume in zip(x, cells, volumes, strict=True):
        if np.array_equal(box, np.diag(np.diag(box))) and (box.diagonal() > 0).all():
            size = box.diagonal()
            trees = [cKDTree(np.mod(frame[ids], size) % size, boxsize=size) for ids in (a, b)]
            coo = trees[0].sparse_distance_matrix(trees[1], cutoff, output_type="coo_matrix")
            dist = coo.data[ids[a[coo.row]] != ids[b[coo.col]]]
        else:
            dist = np.concatenate(
                [
                    np.linalg.norm(
                        image(frame[b[ids[b] != ids[i]]] - frame[i], box, np.ones(3, bool)), axis=-1
                    )
                    for i in a
                    if np.any(ids[b] != ids[i])
                ]
            )
        hist = np.histogram(dist, bins=edges)[0]
        g += hist * volume / (pairs * shells)
        counts += hist
    return {
        "r_A": ((edges[:-1] + edges[1:]) / 2).tolist(),
        "g_r": (g / len(x)).tolist(),
        "coordination": (counts.cumsum() / (len(x) * len(a))).tolist(),
        "outer_radius_A": edges[1:].tolist(),
    }


def _correlation(a):
    flat = a.reshape(len(a), -1)
    n = next_fast_len(2 * len(a))
    power = np.zeros(n // 2 + 1)
    for j in range(0, flat.shape[1], 48):
        power += (abs(rfft(flat[:, j : j + 48], n, axis=0)) ** 2).sum(axis=1)
    return irfft(power, n)[: len(a)]


def _msd(x):
    n = len(x)
    squares = np.r_[0, np.cumsum((x * x).sum(axis=(1, 2)))]
    denom = x.shape[1] * np.arange(n, 0, -1)
    msd = (squares[n - np.arange(n)] + squares[n] - squares[:n] - 2 * _correlation(x)) / denom
    msd[0] = 0
    msd = np.maximum(msd, 0)
    return msd


def transport(coords, times, velocities=None, fit=None, drift=False):
    """All time origins. A fit window in fs must be selected explicitly."""
    x = array(coords)
    t = array(times)
    if x.ndim != 3 or x.shape[-1] != 3 or t.shape != (len(x),) or len(t) < 3:
        raise ValueError("Select at least three MD frames")
    dt = np.diff(t)
    if dt.min() <= 0 or not np.allclose(dt, dt[0], rtol=1e-6, atol=1e-9):
        raise ValueError("Uniform strictly increasing MD times in fs required")
    x = x - x[0]
    if drift:
        x -= x.mean(axis=1, keepdims=True)
    n = len(x)
    lag = t - t[0]
    msd = _msd(x)
    v = np.diff(x, axis=0) / dt[0] if velocities is None else array(velocities)
    if velocities is not None:
        if v.shape != x.shape:
            raise ValueError("Velocity shape mismatch")
        if drift:
            v = v - v.mean(axis=1, keepdims=True)
    result = {
        "lag_fs": lag.tolist(),
        "msd_A2": msd.tolist(),
        "vacf_lag_fs": lag[: len(v)].tolist(),
        "vacf_A2_fs2": (_correlation(v) / np.arange(len(v), 0, -1) / x.shape[1]).tolist(),
        "velocity_source": "saved" if velocities is not None else "finite differences",
        "mean_motion_removed": drift,
    }
    if velocities is not None:
        from scipy.integrate import cumulative_trapezoid

        result["D_vacf_m2_s"] = (
            cumulative_trapezoid(result["vacf_A2_fs2"], lag, initial=0) * 1.0e-5 / 3
        ).tolist()
    if fit is not None:
        lo, hi = fit
        mask = (lag >= lo) & (lag <= hi)
        if not 0 <= lo < hi <= lag[-1] or mask.sum() < 3:
            raise ValueError("Select at least three lags in the fit interval")
        slope, intercept, r, *_ = linregress(lag[mask], msd[mask])
        if not np.isfinite(r):
            raise ValueError("No variation in MSD")

        # Symmetric Einstein tensor. Off-diagonals follow by polarization.
        def component(values):
            ms = _msd(values)
            return linregress(lag[mask], ms[mask]).slope * 1e-5 / 2

        tensor = np.diag([component(x[..., i : i + 1]) for i in range(3)])
        for i, j in ((0, 1), (0, 2), (1, 2)):
            projected = (x[..., i : i + 1] + x[..., j : j + 1]) / np.sqrt(2)
            tensor[i, j] = tensor[j, i] = component(projected) - (tensor[i, i] + tensor[j, j]) / 2
        # Lag samples share origins. Estimate spread from disjoint blocks
        # on the time axis, never from a least-squares covariance matrix.
        last = int(np.flatnonzero(mask)[-1])
        count = min(16, n // (4 * last + 1))
        blocks = []
        if count >= 4:
            for chunk in np.array_split(x, count, axis=0):
                part = _msd(chunk - chunk[0])[: last + 1]
                block_fit = linregress(lag[mask], part[mask[: last + 1]])
                blocks.append(float(block_fit.slope * 1e-5 / 6))
        result.update(
            D_tensor_m2_s=tensor.tolist(),
            D_block_values_m2_s=blocks,
            D_block_se_m2_s=float(np.std(blocks, ddof=1) / np.sqrt(len(blocks)))
            if blocks
            else None,
            D_block_frames_min=n // count if blocks else None,
            fit_fs=list(fit),
            D_3d_m2_s=float(slope * 1e-5 / 6),
            r_squared=float(r**2),
            intercept_A2=float(intercept),
        )
    return result


def _stats(y):
    d = y - y.mean()
    c = _correlation(d)
    if c[0] <= np.finfo(float).tiny:
        g = 1.0
    else:
        # Positive sequence of paired autocorrelations.
        q = c[1 : 1 + 2 * ((len(c) - 1) // 2)].reshape(-1, 2).sum(axis=1) / c[0]
        g = max(1.0, 1.0 + 2.0 * q[: next((i for i, v in enumerate(q) if v <= 0), len(q))].sum())
    return float(len(y) / g)


def statistics(values, auto=False):
    y = array(values)
    if y.ndim != 1 or len(y) < 2:
        raise ValueError("At least two scalar samples required")
    starts = np.unique(np.linspace(0, len(y) // 2, 21, dtype=int)) if auto and len(y) >= 20 else [0]
    neff, first = max((_stats(y[i:]), -int(i)) for i in starts)
    first = -first
    sample = y[first:]
    sd = sample.std(ddof=1)
    return {
        "discard": first,
        "mean": float(sample.mean()),
        "std": float(sd),
        "effective_samples": neff,
        "standard_error": float(sd / np.sqrt(neff)),
        "limited_sampling": neff < 20,
    }


def stiffness(strain, stress):
    """Fit tensile stresses in GPa to engineering strain including an intercept."""
    x, y = array(strain), array(stress)
    if x.ndim != 2 or x.shape[1] != 6 or x.shape != y.shape:
        raise ValueError("Provide six strain and stress columns in xx yy zz yz xz xy order")
    design = np.column_stack([x, np.ones(len(x))])
    coef, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank != 7:
        raise ValueError("Six independent strains and a stress intercept required")
    c = coef[:6].T
    return {
        "stiffness_GPa": c.tolist(),
        "offset_GPa": coef[-1].tolist(),
        "max_asymmetry_GPa": float(np.abs(c - c.T).max()),
        "rms_residual_GPa": float(np.mean((design @ coef - y) ** 2) ** 0.5),
    }
