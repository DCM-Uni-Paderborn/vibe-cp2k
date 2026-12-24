"""Evaluate the installed plugin and compare with CP2K's own Gaussian cube files."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from local_portable import run_cp2k
from scipy.ndimage import map_coordinates
from vibeviewer.qvf import QVFReader
from vibeviewer.units import BOHR_TO_ANGSTROM
from water_case import water

from vibe_cp2k.core import Atom, Structure
from vibe_cp2k.evaluate import Request, evaluate
from vibe_cp2k.generator import build
from vibe_cp2k.volumes import cube_values


def read_cube(folder, pattern):
    (path,) = folder.glob(f"calculation-{pattern}-1_0.cube")
    with path.open() as stream:
        next(stream)
        next(stream)
        count, *origin = next(stream).split()
        axes = np.array([next(stream).split() for _ in range(3)], float)
        for _ in range(int(count)):
            next(stream)
        ref = np.fromstring(cube_values(stream.read()), sep=" ").reshape(
            tuple(axes[:, 0].astype(int))
        )
    return np.array(origin, float), axes[:, 1:], ref


def compare_cube(folder, pattern, grid, values, *, orbital=False, elf=False):
    origin, axes, ref = read_cube(folder, pattern)
    assert grid.units == "angstrom" and np.isfinite(values).all()
    # Use CP2K's native grid in the common interior, excluding the interpolation boundary.
    # CP2K rounds cube vectors to six decimal places in bohr.
    ijk = np.indices(ref.shape).reshape(3, -1).T
    xyz = (ijk @ axes + origin) * BOHR_TO_ANGSTROM
    frac = (xyz - grid.origin) @ np.linalg.inv(grid.voxel_vectors)
    inside = ((frac >= 4) & (frac < np.array(grid.shape) - 5)).all(axis=1)
    if elf:
        inside &= ref.ravel() > 0.05
    assert inside.sum() > 1000
    target = ref.ravel()[inside]
    sample = map_coordinates(values, frac[inside].T, order=5)
    assert np.linalg.norm(target) > 1e-8
    if orbital and sample @ target < 0:
        sample = -sample
    error = np.linalg.norm(sample - target) / np.linalg.norm(target)
    print(pattern, "relative L2", error, "points", len(target), flush=True)
    return error


def molecule(folder, radical):
    with QVFReader(folder / "calculation.qvf") as reader:
        wf = reader.get_section("wf")

        (density,) = [section for section in reader.sections if section.kind == "volume.density"]
        _, _, expected = read_cube(folder, "ELECTRON_DENSITY")
        np.testing.assert_allclose(reader.read_volume_data(density.id), expected, rtol=1e-6, atol=0)

        def compare(field, pattern, **kwargs):
            grid, values, _ = evaluate(reader, wf, Request(field, 115, **kwargs))
            return compare_cube(
                folder, pattern, grid, values, orbital=field == "mo", elf=field == "elf"
            )

        assert compare("density", "ELECTRON_DENSITY") < 3e-4
        assert compare("mo", "WFN_00004_1", orbital=4, component="real") < 3e-4
        if radical:
            assert compare("spin", "SPIN_DENSITY") < 5e-4
        else:
            assert compare("elf", "ELF_S1", convention="cp2k") < 5e-3


def spinors(folder):
    # The two time-reversed k points are degenerate. CP2K can select either
    # one for the HOMO cube. Use that same k point for all four components.
    points = [k for k in (1, 2) if (folder / f"calculation-SPINOR_K{k}_8_N-1_0.cube").is_file()]
    assert points, "Missing CP2K spinor density cube for occupied band 8"
    kpoint = points[0]
    print("Comparing CP2K spinor 8 at k point", kpoint, flush=True)
    with QVFReader(folder / "calculation.qvf") as reader:
        wf = reader.get_section("wf")
        for key, component in zip("NXYZ", ("density", "mx", "my", "mz"), strict=True):
            grid, values, _ = evaluate(
                reader, wf, Request("spinor", 46, orbital=8, kpoint=kpoint, component=component)
            )
            ref = reference(folder, f"SPINOR_K{kpoint}_8_{key}", grid)
            assert np.linalg.norm(ref) > 1.0e-8
            error = np.linalg.norm(values - ref) / np.linalg.norm(ref)
            print("Spinor", key, "relative L2", error, flush=True)
            assert error < 1.0e-3


def reference(folder, pattern, grid):
    origin, axes, values = read_cube(folder, pattern)
    # Cube vectors are in bohr, whereas the QVF sampling grid is in angstrom.
    assert grid.units == "angstrom"
    xyz = (
        np.indices(grid.shape).reshape(3, -1).T @ grid.voxel_vectors + grid.origin
    ) / BOHR_TO_ANGSTROM
    frac = (xyz - origin) @ np.linalg.inv(axes)
    assert np.min(frac) > -0.01 and np.max(frac - np.array(values.shape)) < 0.01
    return map_coordinates(values, frac.T, order=5, mode="grid-wrap").reshape(grid.shape)


def calculate(folder, text):
    folder.mkdir()
    (folder / "calculation.inp").write_text(text)
    run_cp2k(folder, 1, 2)


def main():
    from vibeviewer.renderers.bloch import BlochWavefunctionRenderer

    from vibe_cp2k.runtime import capabilities

    with TemporaryDirectory() as work:
        root = Path(work)
        for radical in (False, True):
            st = water()
            if radical:
                st = Structure(st.atoms[:2], st.pbc, st.lattice_vectors)
            folder = root / ("hydroxyl" if radical else "water")
            text = build(
                st,
                {
                    "properties": "Density + ELF + Hartree",
                    "cutoff": 200,
                    "wavefunction": "Occupied + 3 virtual",
                    "orbital_cubes": "HOMO + LUMO",
                },
                mult=2 if radical else 1,
            )
            calculate(folder, text.replace("STRIDE 2 2 2", "STRIDE 1 1 1"))
            molecule(folder, radical)
        features = capabilities()
        if not (
            features["spinor_export"]
            and features["soc_data"]
            and hasattr(BlochWavefunctionRenderer, "evaluate_spin_density")
        ):
            print(
                "SOC cube comparison requires MO_KP SPINORS, GTH_SOC_POTENTIALS and Bloch fields."
            )
            return
        st = Structure(
            [Atom("I", np.zeros(3)), Atom("H", np.array([0.0, 0.0, 1.61]))],
            (True,) * 3,
            np.array([[4.5, 0.0, 0.0], [-2.25, 3.897114317, 0.0], [0.0, 0.0, 5.0]]),
        )
        text = build(
            st,
            {
                "soc": "Self-consistent",
                "kmesh": "2 1 1",
                "cutoff": 250,
                "wavefunction": "Occupied",
                "spinor_cubes": "HOMO + LUMO",
                "basis_by_element": '{"I":"SZV-MOLOPT-SR-GTH","H":"DZVP-MOLOPT-SR-GTH"}',
            },
        )
        folder = root / "soc"
        calculate(folder, text)
        spinors(folder)


if __name__ == "__main__":
    main()
