"""CP2K AO_MATRICES printout or a block-resolved NPZ in the QVF AO ordering."""

from pathlib import Path

import numpy as np


def read_print(path, n):
    # NDIGITS 14, headers retained. CP2K repeats KS matrices throughout SCF.
    titles = {
        "OVERLAP MATRIX": "S",
        "KOHN-SHAM MATRIX": "H",
        "KOHN-SHAM MATRIX FOR ALPHA SPIN": "alpha",
        "KOHN-SHAM MATRIX FOR BETA SPIN": "beta",
        "COMMUTATOR": "commutator",
    }
    matrices = {}
    comm = []
    m = None
    cols = None
    with Path(path).open() as stream:
        for line in stream:
            title = line.strip()
            if not title:
                continue
            if title in titles:
                key = titles[title]
                m = np.full((n, n), np.nan)
                cols = None
                if key == "commutator":
                    comm.append(m)
                else:
                    matrices[key] = m
                continue
            parts = title.split()
            if all(p.isdigit() for p in parts):
                cols = np.asarray(parts, int) - 1
                if (cols < 0).any() or (cols >= n).any():
                    raise ValueError("AO column outside the QVF basis")
                continue
            if cols is None or m is None or not parts[0].isdigit() or len(parts) < len(cols) + 2:
                raise ValueError("Expected CP2K AO_MATRICES with headers, S, KS and optional [H,r]")
            row = int(parts[0]) - 1
            if not 0 <= row < n or np.isfinite(m[row, cols]).any():
                raise ValueError("Unexpected or duplicate AO matrix row")
            m[row, cols] = [float(p.replace("D", "E")) for p in parts[-len(cols) :]]
    if comm:
        if len(comm) != 3:
            raise ValueError("Provide one calculation with three Cartesian commutators")
        matrices["velocity"] = 1j * np.stack(comm)
    return matrices


def operators(path, st, current=False):
    """Match the metric and check H C = S C epsilon before using any operator."""
    from .overlap import cross_overlap

    count = len(st.blocks)
    n = st.blocks[0][3].shape[-1]
    components = 2 if st.blocks[0][3].ndim == 3 else 1
    size = components * n
    if Path(path).suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            h, s = archive["H"], archive["S"]
            velocity = archive["velocity"] if current else None
            if any(k is not None for k, *_ in st.blocks):
                kpts = np.array([b[0] for b in st.blocks])
                if archive["k"].shape != kpts.shape or not np.allclose(
                    archive["k"], kpts, atol=1e-8, rtol=0
                ):
                    raise ValueError("Different k mesh or block order")
    else:
        if any(b[0] is not None for b in st.blocks):
            raise ValueError("Use block-resolved NPZ for Bloch matrices")
        m = read_print(path, n)
        labels = ["alpha", "beta"] if count == 2 else ["H"]
        if not {"S", *labels} <= m.keys() or current and "velocity" not in m:
            raise ValueError("Missing overlap, Kohn-Sham or requested commutator matrices")
        s = np.stack([m["S"]] * count)
        h = np.stack([m[key] for key in labels])
        velocity = np.stack([m["velocity"]] * count) if current else None
    if (
        h.shape != (count, size, size)
        or s.shape != (count, n, n)
        or current
        and velocity.shape != (count, 3, size, size)
    ):
        raise ValueError("AO matrix dimensions do not match wavefunction")
    for mat in [h, s, velocity] if current else [h, s]:
        if not np.isfinite(mat).all() or not np.allclose(
            mat, mat.swapaxes(-1, -2).conj(), rtol=0, atol=5e-8
        ):
            raise ValueError("Incomplete or non-Hermitian AO matrix")
    result = []
    for i, (k, _, _, c, _, e) in enumerate(st.blocks):
        basis = st.basis(k)
        metric = cross_overlap(basis, basis)
        if not np.allclose(s[i], metric, rtol=0, atol=1e-5):
            raise ValueError("Different AO basis, metric or ordering")
        if c.ndim not in (2, 3) or e is None or not np.isfinite(e).all():
            raise ValueError("Supply canonical orbitals for the AO Hamiltonian")
        metric = np.kron(np.eye(components), s[i])
        c = c.reshape(len(c), size)
        residual = np.max(np.abs(h[i] @ c.T - (metric @ c.T) * np.asarray(e)))
        if not np.isfinite(residual) or residual > 1.0e-4:
            raise ValueError(f"AO matrices and QVF fail the eigenvalue check ({residual:.3g} Ha)")
        result.append(
            (metric, h[i], None if not current else np.linalg.solve(metric[None], velocity[i]))
        )
    return result
