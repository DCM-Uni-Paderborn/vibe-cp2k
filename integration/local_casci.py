"""Generate CASCI inputs and compare to CP2K's full determinant client."""

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from local_matrix import structure

from vibe_cp2k.active import CLIENTS, MARKER, QC
from vibe_cp2k.generator import build
from vibe_cp2k.runtime import DATA, ENGINE, SUITE, preflight


def reference_phases(a, b):
    """Align arbitrary real MO signs using only Hamiltonians in these tiny examples."""
    from itertools import product

    n = len(a["h1"])
    if n > 8:
        raise ValueError("Phase enumeration is limited to small regression cases")

    def error(signs):
        v = np.asarray((1, *signs))
        p = np.outer(v, v)
        q = p[:, :, None, None] * p
        return max(np.max(abs(a["h1"] - p * b["h1"])), np.max(abs(a["eri"] - q * b["eri"])))

    signs = min(product((1, -1), repeat=n - 1), key=error)
    if error(signs) > 1e-8:
        raise ValueError("Different active-space Hamiltonians")
    v = np.asarray((1, *signs))
    pair = np.outer(v, v)
    return pair, pair[:, :, None, None] * pair


def compare(root, n, indices):
    p = root / f"h{n}"
    p.mkdir(parents=True)
    s = structure("H" * n, [[0, 0, (i - (n - 1) / 2) * 1.5] for i in range(n)])
    data = build(
        s,
        {
            "electronic": "GAPW",
            "ae_basis": "6-31G*",
            "run": "ENERGY",
            "active": "vibe-qc CASCI",
            "as_electrons": n,
            "as_indices": indices,
            "box": "8 8 8",
            "cutoff": 300,
        },
    )
    assert MARKER in data
    (p / "calculation.inp").write_text(data)
    preflight(p)
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", CP2K_DATA_DIR=str(DATA))
    subprocess.run([SUITE / "bin/vibe-cp2k", "--omp", "2"], cwd=p, env=env, check=True, timeout=240)
    count = math.comb(len(indices.split()), n // 2) ** 2
    with subprocess.Popen(
        [ENGINE, "-i", "calculation.inp", "-o", "reference.out"], cwd=p, env=env
    ) as server:
        try:
            subprocess.run(
                [
                    QC,
                    "-B",
                    CLIENTS / "client-sci.py",
                    "--determinants",
                    str(count),
                    "--wait",
                    "60",
                    "--output",
                    "reference.npz",
                ],
                cwd=p,
                env=env,
                timeout=240,
                check=True,
            )
            assert server.wait(timeout=45) == 0
        finally:
            if server.poll() is None:
                server.terminate()

    def energy(file):
        return float(
            [
                row.split()[-1]
                for row in (p / file).read_text().splitlines()
                if "ENERGY| Total FORCE_EVAL" in row
            ][-1]
        )

    np.testing.assert_allclose(
        energy("calculation.out"), energy("reference.out"), rtol=0, atol=1e-8
    )
    with np.load(p / "casci.npz") as a, np.load(p / "reference.npz") as b:
        p2, p4 = reference_phases(a, b)
        for key, phase in (("energy", 1), ("rdm1", p2), ("rdm2", p4)):
            np.testing.assert_allclose(a[key], phase * b[key], atol=1e-7, rtol=0)
            print(p.name, key, float(np.max(abs(a[key] - phase * b[key]))), flush=True)


if __name__ == "__main__":
    compare(Path(sys.argv[1]), 2, "1 2")
    compare(Path(sys.argv[1]), 4, "1 2 3 4 5 6")
