"""Wilson spectra and time-reversal parity on reciprocal planes."""

import numpy as np


def spectrum(matrices):
    """Unitary polar transport around one closed string."""
    acc = np.eye(matrices[0].shape[0], dtype=complex)
    for m in matrices:
        u, d, v = np.linalg.svd(m)
        if d.min() < 1.0e-7:
            raise ValueError("Singular Wilson link")
        acc = acc @ (u @ v)
    return np.sort((-np.angle(np.linalg.eigvals(acc)) / (2 * np.pi)) % 1)


def parity(centres):
    """Count hybrid Wannier centres crossed by the largest gap on a half torus."""
    if len(centres) < 3 or len(centres[0]) % 2:
        raise ValueError("Resolve a half plane of Kramers pairs")
    x = np.sort(np.array(centres) % 1, axis=1)
    gaps = np.diff(np.c_[x, x[:, 0] + 1], axis=1)
    for end in (gaps[0], gaps[-1]):
        if min(np.max(end[::2]), np.max(end[1::2])) > 1.0e-4:
            raise ValueError("Missing Kramers pairing on an invariant line")
    largest = gaps.argmax(axis=1)
    i = np.arange(len(x))
    mid = (x[i, largest] + gaps[i, largest] / 2) % 1
    count = 0
    for old, new, row in zip(mid[:-1], mid[1:], x[1:], strict=True):
        d = (new - old + 0.5) % 1 - 0.5
        a = (row - old + 0.5) % 1 - 0.5
        if np.min(abs(a)) < 1.0e-7:
            raise ValueError("Ambiguous Wilson crossing. Refine the mesh")
        count += np.count_nonzero((a > min(d, 0)) & (a < max(d, 0)))
    return int(count % 2), mid.tolist()


def tr_check(st, ids, n):
    from .overlap import cross_overlap

    for ij in np.ndindex(ids.shape):
        k, _, _, c, _, e = st.blocks[ids[ij]]
        other = st.blocks[ids[tuple(-a for a in ij)]]
        if (
            c.ndim != 3
            or c.shape[1] != 2
            or not np.allclose(k + other[0], np.rint(k + other[0]), atol=2e-6)
        ):
            raise ValueError("Z2 requires a TR-invariant spinor plane through a TRIM")
        t = c[:n, ::-1].conj().copy()
        t[:, 1] *= -1
        metric = cross_overlap(st.basis(-k), st.basis(-k))
        sew = np.einsum("isa,ab,jsb->ij", other[3][:n].conj(), metric, t, optimize=True)
        if not np.allclose(np.linalg.svd(sew, compute_uv=False), 1, atol=2e-4) or not np.allclose(
            e[:n], other[-1][:n], atol=1.0e-6, rtol=0
        ):
            raise ValueError("Time reversal does not map the selected bands onto their partners")
