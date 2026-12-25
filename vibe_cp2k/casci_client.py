"""Isolated worker for the selected vibe-qc Python installation."""

import argparse
import math
import sys

import numpy as np
from vibeqc.solvers import build_hamiltonian_matrix_unrestricted, casci, make_rdm12

sys.path.insert(0, sys.argv[1])
import embedding


def prepare(eri, nelec, args):
    n = len(eri)
    embedding.check_space(n, nelec)
    if math.comb(n, nelec[0]) ** 2 > 2500:
        raise ValueError("Space exceeds local dense CASCI limit")
    g = np.ascontiguousarray(eri.transpose(0, 2, 1, 3))

    def solve(h1):
        # CP2K owns the inactive contribution and supplies the dressed h1.
        ci = casci(
            h1,
            g,
            sum(nelec),
            n,
            n_core=0,
            nuclear_repulsion=0.0,
            ms2=0,
            backend="cpp",
            residual_tol=1e-12,
        )
        d, gamma = make_rdm12(ci.ci_coeffs, ci.determinants, n, backend="cpp")
        h = build_hamiltonian_matrix_unrestricted(ci.determinants, h1, g)
        residual = np.linalg.norm(h @ ci.ci_coeffs - ci.e_total * ci.ci_coeffs)
        spin2 = sum(nelec) * (4 - sum(nelec)) / 4 - 0.5 * np.einsum("pqqp", gamma)
        result = embedding.Solution(
            ci.e_total, d, gamma, ci.n_det, spin2, residual, (0.5 * d, 0.5 * d)
        )
        return embedding.validate(result, h1, eri, nelec, args, "vibe-qc CASCI"), {}

    return solve


def prepare_spin(eri, nelec, args, sab):
    """Retain separate alpha and beta MO spaces in the vibe-qc CI and RDM kernels.

    Disjoint indices in a doubled basis let the spin-summed RDM kernel return
    each spin block without assuming coincident alpha and beta orbitals.
    """
    from itertools import combinations, product

    n = eri.shape[1]
    na, nb = nelec
    if 2 * n > 63 or math.comb(n, na) * math.comb(n, nb) > 2500:
        raise ValueError("Open-shell space exceeds the dense vibe-qc worker. Choose PySCF FCI.")
    dets = list(product(combinations(range(n), na), combinations(range(n, 2 * n), nb)))
    a, b = slice(0, n), slice(n, 2 * n)
    g = np.zeros((2 * n,) * 4)
    g[a, a, a, a], g[a, a, b, b], g[b, b, b, b] = eri
    g[b, b, a, a] = eri[1].transpose(2, 3, 0, 1)
    g = g.transpose(0, 2, 1, 3)

    def solve(h1):
        h = np.zeros((2 * n, 2 * n))
        h[a, a], h[b, b] = h1
        matrix = build_hamiltonian_matrix_unrestricted(dets, h, g)
        eig, u = np.linalg.eigh(matrix)
        ci = u[:, 0]
        d, two = make_rdm12(ci, dets, 2 * n, backend="cpp")
        dm = np.array([d[a, a], d[b, b]])
        gamma = np.stack([two[a, a, a, a], two[a, a, b, b], two[b, b, b, b]])
        ms = (na - nb) / 2
        spin2 = ms**2 + (na + nb) / 2 - np.einsum("pqrs,ps,qr", gamma[1], sab, sab, optimize=True)
        residual = np.linalg.norm(matrix @ ci - eig[0] * ci)
        result = embedding.Solution(eig[0], dm, gamma, len(dets), spin2, residual, tuple(dm))
        embedding.check_unrestricted(result, h1, eri, nelec, args)
        return result, {"overlap_ab": sab}

    return solve


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    embedding.socket_options(parser)
    parser.add_argument("--uhf", action="store_true")
    args = parser.parse_args(["--output", "casci.npz", "--wait", "600", *sys.argv[2:]])
    embedding.connect(args, prepare_spin if args.uhf else prepare)
