"""Exercise the compiled QVF exporter and compare with independent CP2K density cubes."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from local_matrix import h2o, structure
from qvf.convert import _validated
from vibeviewer.qvf import QVFReader

from vibe_cp2k.evaluate import Request, evaluate, resolve
from vibe_cp2k.generator import build
from vibe_cp2k.trajectory import pack


def check_ao(reader, sid):
    meta = reader.read_json_member(sid, "mo_metadata")
    key = meta["x_density_matrix"]["section"]
    raw = reader.read_binary_member(key, "x_ao_density")
    dm = raw[..., 0] + 1j * raw[..., 1]
    if reader.get_section(sid).kind == "wavefunction.bloch":
        wf = reader.read_wavefunction_bloch(sid)
        c = wf.coefficients
        occ = wf.occupations
        expected = np.einsum("ksmi,ksm,ksmj->ksij", c, occ, c.conj())
    else:
        wf = reader.read_wavefunction_gto(sid)
        if wf.spin == "restricted":
            pairs = [(wf.mo_coefficients, wf.occupations)]
        else:
            pairs = [
                (wf.mo_coefficients_alpha, wf.alpha_occupations),
                (wf.mo_coefficients_beta, wf.beta_occupations),
            ]
        expected = np.array([[(v.T * f) @ v for v, f in pairs]])
    np.testing.assert_allclose(dm, expected, rtol=1.0e-10, atol=1.0e-10)
    np.testing.assert_allclose(dm, dm.swapaxes(-1, -2).conj(), atol=1.0e-12)


def check(folder):
    st = structure("OHH", h2o + np.asarray([2.4, 1.9, 1.8]), 4.7)
    settings = {
        "run": "MD",
        "ensemble": "NVE",
        "steps": 2,
        "dt": 0.4,
        "kmesh": "2 1 1",
        "cutoff": 190,
        "md_wavefunction": "Occupied",
        "wf_writer": "Native QVF + density matrix",
    }
    inp = build(st, settings, ranks=2).replace(
        "&QVF ON",
        "&E_DENSITY_CUBE ON\n STRIDE 2 2 2\n &EACH\n MD 1\n &END EACH\n &END E_DENSITY_CUBE\n &QVF ON",
    )
    (folder / "calculation.inp").write_text(inp)
    with (folder / "run.log").open("w") as log:
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from vibe_cp2k.runtime import main;main()",
                "--mpi",
                "2",
                "--omp",
                "2",
            ],
            cwd=folder,
            env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])},
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=240,
        )
    out = folder / "frames.qvf"
    pack(folder / "calculation.out", folder / "calculation-pos-1.xyz", out)
    _validated(out)
    with QVFReader(out) as reader:
        tr = reader.get_section("trajectory")
        for i in range(3):
            wf = resolve(reader, tr, i)
            check_ao(reader, wf.id)
            with (folder / f"calculation-ELECTRON_DENSITY-1_{i}.cube").open() as f:
                next(f)
                next(f)
                atoms = int(next(f).split()[0])
                shape = tuple(int(next(f).split()[0]) for _ in range(3))
                for _ in range(atoms):
                    next(f)
                ref = np.fromstring(f.read(), sep=" ").reshape(shape)
            _, rho, _ = evaluate(reader, wf, Request(grid=shape[0] + 1))
            relative = np.linalg.norm(rho[:-1, :-1, :-1] - ref) / np.linalg.norm(ref)
            print("step", i, "relative density error", relative)
            assert relative < 3.0e-5


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        check(Path(work))
