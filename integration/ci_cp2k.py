"""Run numerical smoke tests against public CP2K, QVF and Viewer installations."""

import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from local_portable import CLI, check, check_ao, run_cp2k
from vibeviewer.qvf import QVFReader
from water_case import EXAMPLES

from vibe_cp2k.archive import validate_archive
from vibe_cp2k.evaluate import Request, evaluate
from vibe_cp2k.mdvalidate import validate_md
from vibe_cp2k.provenance import archive_job, verify


def molecule(folder, ranks, threads):
    folder.mkdir()
    with (folder / "calculation.inp").open("w") as stream:
        subprocess.run(
            [
                CLI,
                "--generate",
                EXAMPLES / "water.xyz",
                "--settings",
                EXAMPLES / "portable-water.json",
            ],
            cwd=folder,
            stdout=stream,
            check=True,
        )
    log = run_cp2k(folder, ranks, threads)
    (energy,) = [
        float(line.split()[-1]) for line in log.splitlines() if "ENERGY| Total FORCE_EVAL" in line
    ]
    print(f"H2O total energy {energy:.12f} Ha")
    np.testing.assert_allclose(energy, -17.2194204, atol=5e-6, rtol=0)
    archive = folder / "calculation.qvf"
    validate_archive(archive)
    with QVFReader(archive) as reader:
        check_ao(reader, "wf")
        wf = reader.read_wavefunction_gto("wf")
        np.testing.assert_array_equal(wf.occupations, [2, 2, 2, 2, 0, 0, 0])
        _, rho, electrons = evaluate(reader, reader.get_section("wf"), Request(grid=60))
        assert np.isfinite(rho).all() and rho.min() >= 0
        np.testing.assert_allclose(electrons, 8, atol=0.02, rtol=0)
        print(f"Integrated density {electrons:.6f} electrons")
    return energy


def main():
    with TemporaryDirectory() as work:
        root = Path(work)
        serial = molecule(root / "serial", 1, 1)
        bundle = archive_job(root / "serial" / "calculation.inp", root / "bundle")
        moved = bundle.rename(root / "relocated")
        verify(moved)
        print("Verified relocated water calculation and its material files")
        # Three-core runners exercise MPI and OpenMP separately without oversubscribing.
        threads = 2 if (os.cpu_count() or 1) >= 4 else 1
        layouts = [(2, 2)] if threads == 2 else [(1, 2), (2, 1)]
        for ranks, omp in layouts:
            parallel = molecule(root / f"parallel-{ranks}-{omp}", ranks, omp)
            np.testing.assert_allclose(parallel, serial, atol=1e-7, rtol=0)
        md = root / "md"
        md.mkdir()
        check(md, threads=threads, individual_orbitals=True)
        report = validate_md(md / "calculation-pos-1.qvf", budget=128)
        assert report["frames"] == 3 and report["electronic"], report
        print("Validated all three MD frames and their wavefunctions")


if __name__ == "__main__":
    main()
