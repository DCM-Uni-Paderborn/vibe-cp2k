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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    embedding.socket_options(parser)
    embedding.connect(parser.parse_args(["--output", "casci.npz", "--wait", "600"]), prepare)
