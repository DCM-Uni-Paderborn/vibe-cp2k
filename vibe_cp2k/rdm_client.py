"""Restricted singlet socket client using block2 or a site-selected RDM executable."""

import argparse
import os
import subprocess
import sys
import tempfile
from math import comb
from pathlib import Path

import numpy as np


def dmrg(h, eri, ne, *, bond=None, sweeps=None):
    from pyblock2.driver.core import DMRGDriver

    if len(h) < 3:
        raise ValueError(
            "block2 requires at least three orbitals for RDM evaluation. Use FCI for a two-orbital space."
        )
    bond = bond if bond is not None else int(os.environ.get("CP2K_DMRG_BOND", "128"))
    sweeps = sweeps if sweeps is not None else int(os.environ.get("CP2K_DMRG_SWEEPS", "16"))
    if bond < 2 or sweeps < 4:
        raise ValueError("Use bond dimension >=2 and at least four sweeps")
    with tempfile.TemporaryDirectory(dir=".") as scratch:
        driver = DMRGDriver(scratch=scratch, n_threads=1)
        try:
            driver.initialize_system(n_sites=len(h), n_elec=sum(ne), spin=ne[0] - ne[1])
            mpo = driver.get_qc_mpo(h.copy(), eri.copy(), iprint=0)
            ket = driver.get_random_mps(tag="GROUND", bond_dim=bond)
            energy = driver.dmrg(
                mpo,
                ket,
                n_sweeps=sweeps,
                bond_dims=[bond],
                noises=[1e-5, 1e-6, 0],
                thrds=[1e-14],
                tol=1e-11,
            )
            final = driver.dmrg(
                mpo,
                ket,
                n_sweeps=4,
                twosite_to_onesite=2,
                bond_dims=[bond],
                noises=[0],
                thrds=[1e-15],
                tol=1e-12,
            )
            drift = abs(energy - final)
            if drift > 1e-8:
                raise ValueError("DMRG sweep drift too large. Increase sweeps or bond dimension")
            d = driver.get_1pdm(ket).copy()
            g = driver.get_2pdm(ket).transpose(0, 3, 1, 2).copy()
            return final, d, g, drift
        finally:
            driver.finalize()


def external(h, eri, ne):
    exe = Path(os.environ.get("CP2K_RDM_EXECUTABLE", ""))
    if not exe.is_absolute() or not exe.is_file():
        raise ValueError("Configure CP2K_RDM_EXECUTABLE with a trusted absolute path")
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        np.savez(Path(tmp) / "integrals.npz", h1=h, eri=eri, nelec=ne)
        subprocess.run([exe, "integrals.npz", "solution.npz"], cwd=tmp, check=True)
        with np.load(Path(tmp) / "solution.npz", allow_pickle=False) as data:
            return float(data["energy"]), data["rdm1"], data["rdm2"], float(data["residual"])


def main():
    sys.path.insert(0, sys.argv[1])
    import embedding

    label = sys.argv[2]
    parser = argparse.ArgumentParser()
    embedding.socket_options(parser)
    args = parser.parse_args(["--wait", "600", *sys.argv[3:]])

    def prepare(eri, ne, args):
        embedding.check_space(len(eri), ne)

        def solve(h):
            method = dmrg if label == "block2 DMRG" else external
            energy, d, g, res = method(h, eri, ne)
            spin = sum(ne) * (4 - sum(ne)) / 4 - 0.5 * np.einsum("pqqp", g)
            if res < 0 or res > 1e-7:
                raise ValueError("Solver residual too large")
            state = embedding.Solution(
                energy, d, g, comb(len(h), ne[0]) ** 2, spin, res, (d / 2, d / 2)
            )
            return embedding.validate(state, h, eri, ne, args, label), {}

        return solve

    embedding.connect(args, prepare)


if __name__ == "__main__":
    main()
