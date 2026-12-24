"""Small end-to-end mesh MD regression against independent CP2K density Cubes."""

import subprocess
import sys
from pathlib import Path
from unittest import TestCase

import numpy as np
from local_matrix import h2o, structure
from vibeviewer.qvf import QVFReader

from vibe_cp2k.archive import validate_archive
from vibe_cp2k.evaluate import Request, evaluate, resolve
from vibe_cp2k.generator import build
from vibe_cp2k.runtime import SUITE
from vibe_cp2k.trajectory import pack
from vibe_cp2k.volumes import cube_values


def run(folder, inp):
    (folder / "calculation.inp").write_text(inp)
    with (folder / "run.log").open("w") as stream:
        for cmd in (
            [SUITE / "bin/vibe-cp2k", "--mpi", "2", "--omp", "2"],
            [SUITE / "libexec/cp2k-results"],
        ):
            subprocess.run(cmd, cwd=folder, check=True, stdout=stream, stderr=subprocess.STDOUT)


def check_crystal(folder):
    # The log rounds each component to 2.715. Only MO_KP retains the full cell.
    from dataclasses import replace

    folder.mkdir()
    cell = (1 - np.eye(3)) * 2.715486
    silicon = structure(["Si", "Si"], [[0.0, 0.0, 0.0], [1.357743] * 3], 5.430972)
    silicon = replace(silicon, lattice_vectors=cell)
    inp = build(silicon, {"kmesh": "2 2 2", "properties": "Density", "cutoff": 220}, ranks=2)
    run(folder, inp)
    q = folder / "calculation.qvf"
    validate_archive(q)
    with QVFReader(q) as reader:
        np.testing.assert_allclose(reader.read_structure().lattice_vectors, cell, rtol=0, atol=6e-7)
        sid = next(s.id for s in reader.sections if s.kind == "volume.density")
        ref = reader.read_binary_member(sid, "data")
        _, rho, _ = evaluate(reader, reader.get_section("wf"), Request(grid=len(ref) + 1))
        relative = np.linalg.norm(rho[:-1, :-1, :-1] - ref) / np.linalg.norm(ref)
        print("Si relative density error", relative)
        assert relative < 2e-5


def check(folder):
    folder.mkdir(parents=True)
    st = structure("OHH", h2o + np.asarray([2.4, 1.9, 1.8]), 4.7)
    settings = {
        "run": "MD",
        "ensemble": "NVE",
        "steps": 2,
        "dt": 0.4,
        "kmesh": "2 1 1",
        "cutoff": 190,
        "md_wavefunction": "Occupied",
    }
    inp = build(st, settings, ranks=2)
    # Densities on CP2K's own grid for every step, for validation only.
    inp = inp.replace(
        "&MO_KP ON",
        "&E_DENSITY_CUBE ON\n STRIDE 2 2 2\n &EACH\n MD 1\n &END EACH\n &END E_DENSITY_CUBE\n &MO_KP ON",
    )
    run(folder, inp)
    q = folder / "calculation-pos-1.qvf"
    validate_archive(q)
    with QVFReader(q) as reader:
        section = reader.get_section("trajectory")
        for step in range(3):
            wf = resolve(reader, section, step)
            with (folder / f"calculation-ELECTRON_DENSITY-1_{step}.cube").open() as f:
                next(f)
                next(f)
                atoms = int(next(f).split()[0])
                shape = tuple(int(next(f).split()[0]) for _ in range(3))
                for _ in range(atoms):
                    next(f)
                ref = np.fromstring(cube_values(f.read()), sep=" ").reshape(shape)
            _, rho, _ = evaluate(reader, wf, Request(grid=shape[0] + 1))
            relative = np.linalg.norm(rho[:-1, :-1, :-1] - ref) / np.linalg.norm(ref)
            print("step", step, "relative density error", relative)
            assert relative < 3e-5
    log = folder / "calculation.out"
    xyz = folder / "calculation-pos-1.xyz"
    out = folder / "incomplete.qvf"
    original = folder / "calculation-orbitals-1_1.mokp"
    saved = original.read_bytes()
    try:
        original.rename(folder / "saved.mokp")
        with TestCase().assertRaisesRegex(ValueError, "Missing orbitals for step 1"):
            pack(log, xyz, out)
        original.write_bytes((folder / "calculation-orbitals-1_0.mokp").read_bytes())
        with TestCase().assertRaisesRegex(ValueError, "MD step 1"):
            pack(log, xyz, out)
        assert not out.exists()
    finally:
        if (folder / "saved.mokp").exists():
            (folder / "saved.mokp").replace(original)
        assert saved == original.read_bytes()


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    check(root)
    check_crystal(root / "silicon")
