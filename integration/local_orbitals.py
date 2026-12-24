"""One local GPW run, direct comparison to CP2K cubes and both orbital import paths."""

import io
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from local_reports import run, w
from vibeviewer.qvf import GridData, QVFReader
from vibeviewer.renderers.wavefunction import WavefunctionRenderer, _MolecularBox

from vibe_cp2k.volumes import cube_values
from vibe_cp2k.wavefunction import convert


def cube(path):
    with path.open() as stream:
        next(stream)
        next(stream)
        atom_count, *origin = next(stream).split()
        axes = np.array([list(map(float, next(stream).split())) for _ in range(3)])
        for _ in range(int(atom_count)):
            next(stream)
        shape = tuple(map(int, axes[:, 0]))
        values = np.fromstring(cube_values(stream.read()), sep=" ").reshape(shape)
    np.testing.assert_array_equal(np.array(origin, float), np.zeros(3))
    step = axes[:, 1:]
    np.testing.assert_array_equal(step, np.eye(3) * step[0, 0])
    x = np.arange(len(values)) * step[0, 0]
    grid = GridData(origin=np.zeros(3), voxel_vectors=step, shape=shape, units="bohr")
    return _MolecularBox(x, x, x, step.diagonal(), grid), values


def verify(reader, folder):
    box, density = cube(next(folder.glob("*-ELECTRON_DENSITY-*.cube")))
    _, reference = cube(next(folder.glob("*-ELF_S1-*.cube")))
    renderer = WavefunctionRenderer(reader.get_section("wf"), reader)
    with patch.object(renderer, "_field_box", return_value=box):
        _, rho, _ = renderer.evaluate_density(n_per_dim=len(density))
        _, elf = renderer.evaluate_elf(n_per_dim=len(density), convention="cp2k")
    relative = np.linalg.norm(rho - density) / np.linalg.norm(density)
    mask = density > 0.005
    mean = np.abs(elf - reference)[mask].mean()
    print("density relative L2", relative, "ELF MAE in occupied region", mean, flush=True)
    assert relative < 3e-4 and mean < 5e-4
    return rho


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    folder = root / "orbital-check"
    with run(
        root,
        folder.name,
        w,
        properties="Density + ELF + Hartree",
        cutoff=200,
        wavefunction="Occupied + 3 virtual",
    ) as reader:
        rho = verify(reader, folder)
    log = folder / "calculation.out"
    restart = folder / "calculation-RESTART.wfn"
    for source in (restart, folder / "calculation.molden"):
        with QVFReader(io.BytesIO(convert(log, source))) as reader:
            np.testing.assert_allclose(verify(reader, folder), rho, rtol=3e-5, atol=1e-9)
    damaged = folder / "incomplete.wfn"
    damaged.write_bytes(restart.read_bytes()[:-32])
    with np.testing.assert_raises(ValueError):
        convert(log, damaged)
    incorrect = folder / "unconverged.out"
    incorrect.write_text(log.read_text().replace("SCF run converged", "SCF run NOT converged"))
    with np.testing.assert_raises(ValueError):
        convert(incorrect, restart)
