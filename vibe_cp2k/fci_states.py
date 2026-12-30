"""Optional independent FCI replay of the final embedded Hamiltonian."""

import numpy as np


def solve(a):
    from pyscf.fci import direct_spin0, direct_uhf

    h, v = a["h1"], a["eri"]
    n = h.shape[-1]
    two = h.ndim == 3
    target = a["root_energies"]
    ne = tuple(round(x.trace()) for x in a["rdm1s"])
    solver = direct_uhf.FCI() if two else direct_spin0.FCI()
    energies, vecs = solver.kernel(
        h, v, n, ne, nroots=len(target), tol=1e-13, max_cycle=250, davidson_only=not two
    )
    if (
        not np.all(solver.converged)
        or len(target) < 2
        or not np.allclose(energies, target, atol=1.0e-8, rtol=0)
    ):
        raise ValueError("Final FCI roots do not match the embedding spectrum")
    # Fix the arbitrary sign within each nondegenerate eigenvector.
    for vec in vecs:
        if vec.ravel()[np.abs(vec).argmax()] < 0:
            vec *= -1

    def density(a, b):
        sp = solver.trans_rdm1s(a, b, n, ne)
        return np.asarray(sp) if two else np.asarray([sp[0] + sp[1]])

    d = np.stack([density(c, c) for c in vecs])
    t = np.stack([density(a, b) for i, a in enumerate(vecs) for b in vecs[i + 1 :]])
    ref = a["rdm1"] if two else a["rdm1"][None]
    count = int(a["averaged_roots"])
    if (
        not np.isfinite(t).all()
        or not np.allclose(t.trace(axis1=-2, axis2=-1), 0, atol=1.0e-8)
        or not np.allclose(d[:count].mean(axis=0), ref, atol=1.0e-7, rtol=0)
    ):
        raise ValueError("Transition trace or state-averaged density mismatch")
    np.savez_compressed("roots.npz", density=d, transition=t, energies=energies)


if __name__ == "__main__":
    with np.load("casci.npz", allow_pickle=False) as archive:
        solve(archive)
