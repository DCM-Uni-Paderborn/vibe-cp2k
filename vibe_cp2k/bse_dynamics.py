"""Signed CP2K full-diagonalization records and moving-basis propagation."""

import numpy as np


def vectors(log):
    from .excitations import bse_lines

    data = bse_lines(log)
    if not data:
        raise ValueError("Missing BSE levels")
    mode = data["bse_diagonalization"].strip("-")
    e = np.array([row["energy_eV"] for row in data["bse_states"]])
    entries = {}
    expected = set()
    for line in log.splitlines():
        if not line.lstrip().startswith("BSE_VECTOR|"):
            continue
        _, label, channel, n, s, i, j, total, val = line.split()
        if label.strip("-") != mode:
            continue
        key = (int(n) - 1, channel, (int(s), int(i)), (int(s), int(j)))
        if (
            key in entries
            or channel not in ("=>", "<=")
            or min(map(int, [n, s, i, j])) < 1
            or int(n) > len(e)
        ):
            raise ValueError("Invalid or repeated BSE vector")
        entries[key] = float(val)
        expected.add(int(total))
    if len(expected) != 1:
        raise ValueError("Use full signed CP2K BSE vectors, not absolute weights")
    holes = sorted({x[2] for x in entries})
    electrons = sorted({x[3] for x in entries})
    size = sum(a[0] == b[0] for a in holes for b in electrons)
    if expected != {size} or len(entries) != size * len(e) * (1 if mode == "TDA" else 2):
        raise ValueError("Truncated BSE amplitudes")
    hmap = {x: i for i, x in enumerate(holes)}
    emap = {x: i for i, x in enumerate(electrons)}
    x = np.zeros((len(e), len(holes), len(electrons)))
    y = np.zeros_like(x)
    for (n, channel, i, j), value in entries.items():
        (x if channel == "=>" else y)[n, hmap[i], emap[j]] = value
    check_pair(x, y)
    return {
        "energies": e / 27.211386245981,
        "bse": x,
        "backward": y,
        "occupied": holes,
        "empty": electrons,
        "bse_mode": mode,
    }


def check_pair(x, y):
    if x.ndim != 3 or y.shape != x.shape or not x.size:
        raise ValueError("Invalid exciton basis")
    a, b = [t.reshape(len(x), -1) for t in (x, y)]
    if not (
        np.allclose(a.conj() @ a.T - b.conj() @ b.T, np.eye(len(a)), atol=1.0e-7, rtol=0)
        and np.allclose(a @ b.T, b @ a.T, atol=1.0e-7, rtol=0)
    ):
        raise ValueError("Invalid resonant / antiresonant normalization")


def packets(c, x, y):
    if x.ndim == 3:
        check_pair(x, y)
        x, y = (np.broadcast_to(z, (len(c), *z.shape)) for z in (x, y))
    elif x.ndim == 4 and len(x) == len(c) and y.shape == x.shape:
        for a, b in zip(x, y, strict=True):
            check_pair(a, b)
    else:
        raise ValueError("Expected one pair basis per frame or one static basis")
    if x.shape[1] != c.shape[1]:
        raise ValueError("Amplitude dimension mismatch")
    resonant = np.einsum("tk,tkia->tia", c, x)
    reverse = np.einsum("tk,tkia->tia", c, y)
    metric = np.sum(abs(resonant) ** 2 - abs(reverse) ** 2, axis=(1, 2))
    if not np.allclose(metric, 1, rtol=0, atol=1.0e-6):
        raise ValueError("Invalid exciton metric")
    # Positive normalized electron-hole probabilities for the forward channel.
    pair = resonant / np.linalg.norm(resonant, axis=(1, 2), keepdims=True)
    hole, s, electron = np.linalg.svd(pair, full_matrices=False)
    return {
        "hole_vectors": hole.swapaxes(-2, -1),
        "electron_vectors": electron,
        "weights": s**2,
        "hole_population": np.sum(abs(pair) ** 2, axis=2),
        "electron_population": np.sum(abs(pair) ** 2, axis=1),
        "backward_norm": np.sum(abs(reverse) ** 2, axis=(1, 2)),
    }


def moving(h, initial, dt, overlap):
    """Overlap is <old|new>. Polar transport with symmetric electronic half steps."""
    from .wavepacket import propagate

    h = np.asarray(h, complex)
    if len(h) < 2 or overlap.shape != (len(h) - 1, *h.shape[1:]) or not np.isfinite(overlap).all():
        raise ValueError("Provide one finite inter-frame overlap per interval")
    u, s, v = np.linalg.svd(overlap)
    if s.min() < 1.0e-7 or s.max() > 1 + 1.0e-5:
        raise ValueError("Lost or non-normalized state subspace")
    link = u @ v
    states = [initial]
    for i, unitary in enumerate(link):
        half = propagate(h[i : i + 1], states[-1], dt / 2)[-1]
        states.append(propagate(h[i + 1 : i + 2], unitary.conj().T @ half, dt / 2)[-1])
    return np.stack(states), link, s
