"""Check CP2K orbital series and independent slab and wire density grids."""

import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from local_portable import run_cp2k
from reference_fields import compare_cube, read_cube
from vibeviewer.qvf import QVFReader
from vibeviewer.units import BOHR_TO_ANGSTROM
from water_case import water

from vibe_cp2k.core import Atom, Structure
from vibe_cp2k.evaluate import Request, evaluate, resolve
from vibe_cp2k.generator import build
from vibe_cp2k.live import stage
from vibe_cp2k.partial import point_density
from vibe_cp2k.restarts import join
from vibe_cp2k.runtime import capabilities


def check_series(path, expected):
    with QVFReader(path) as r:
        t = r.get_section("trajectory")
        links = t.model_extra["x_wavefunction_frames"]
        assert len(links) == expected
        for i in range(expected):
            wf = resolve(r, t, i)
            assert np.isfinite(evaluate(r, wf, Request(grid=10))[1]).all()


def main():
    w = water()
    cell = Structure(
        [Atom(a.symbol, np.asarray(a.position) + 8) for a in w.atoms], (True,) * 3, np.eye(3) * 16
    )
    with TemporaryDirectory() as work:
        root = Path(work)

        def run(name, st, threads=1, **settings):
            folder = root / name
            folder.mkdir()
            (folder / "calculation.inp").write_text(build(st, {"cutoff": 120, **settings}))
            log = run_cp2k(folder, 1, threads)
            return folder, log

        ref = None
        for threads in (1, 2):
            folder, log = run(
                "lri" + str(threads),
                w,
                threads,
                cutoff=150,
                electronic="LRIGPW",
                run="ENERGY_FORCE",
            )
            with QVFReader(folder / "calculation.qvf") as r:
                assert r.read_wavefunction_gto("wf").n_ao > 0
            e = float(re.search(r"ENERGY\| .*?\[hartree\]\s+([-+.0-9Ee]+)", log)[1])
            f = np.array(
                [ln.split()[2:5] for ln in log.splitlines() if re.match(r"^\s*FORCES\| +\d+", ln)],
                float,
            )
            assert f.shape == (3, 3)
            if ref:
                np.testing.assert_allclose(e, ref[0], rtol=0, atol=1e-6)
                np.testing.assert_allclose(f, ref[1], rtol=0, atol=2e-5)
            ref = e, f
        for boundary in ("XY", "Z"):
            folder, _ = run(boundary, cell, run="ENERGY", boundary=boundary, properties="Density")
            with QVFReader(folder / "calculation.qvf") as reader:
                assert tuple(reader.read_structure().pbc) == tuple(a in boundary for a in "XYZ")
                wf = reader.get_section("wf")
                grid, v, charge = evaluate(reader, wf, Request("density", 113))
                assert abs(charge - 8) < 0.002, charge
                assert compare_cube(folder, "ELECTRON_DENSITY", grid, v) < 0.02
                for field in ("mo", "laplacian", "elf"):
                    assert np.isfinite(evaluate(reader, wf, Request(field, 17))[1]).all()
        export = capabilities()["mo_kp_export"]
        for boundary, mesh in (("XY", "2 1 1"), ("Z", "0 0 0.125 1\n0 0 -0.375 3")):
            lengths = np.array([5.0 if a in boundary else 11.0 for a in "XYZ"])
            st = Structure(
                [Atom(a.symbol, np.asarray(a.position) + lengths / 2) for a in w.atoms],
                (True,) * 3,
                np.diag(lengths),
            )
            folder, _ = run(
                boundary + "-k",
                st,
                run="ENERGY",
                boundary=boundary,
                kmesh=mesh,
                properties="Density",
                cutoff=170,
                wavefunction="Occupied" if export else "Off",
            )
            with QVFReader(folder / "calculation.qvf") as reader:
                origin, axes, cube = read_cube(folder, "ELECTRON_DENSITY")
                if not export:
                    print("MO_KP unavailable, verifying native density and boundary", boundary)
                    assert tuple(reader.read_structure().pbc) == tuple(a in boundary for a in "XYZ")
                    assert abs(cube.sum() * abs(np.linalg.det(axes)) - 8) < 0.05
                    assert not reader.has_section("wf")
                    continue
                xyz = (origin + np.indices(cube.shape).reshape(3, -1).T @ axes) * BOHR_TO_ANGSTROM
                density = point_density(reader, "wf", xyz)
                assert np.linalg.norm(density - cube.ravel()) < 2e-4 * np.linalg.norm(cube)
                wf = reader.get_section("wf")
                for f in ("nci", "laplacian", "elf", "mo"):
                    _, values, extra = evaluate(reader, wf, Request(f, 9))
                    assert np.isfinite(values).all()
                    if f == "nci":
                        _, rho, _ = evaluate(reader, wf, Request("density", 9))
                        np.testing.assert_allclose(abs(extra), rho, atol=1e-12)
        xyz = "calculation-pos-1.qvf"
        for kind, n in (("GEO_OPT", 3), ("CELL_OPT", 2), ("MD", 2)):
            opt = {"optimizer": "LBFGS"} if kind == "CELL_OPT" else {}
            folder, _ = run(
                kind,
                cell if opt else w,
                run=kind,
                md_wavefunction="Occupied",
                steps=n,
                iterations=n,
                **opt,
            )
            check_series(folder / xyz, n + int(kind == "MD"))
        restart = root / "continued"
        stage(folder, restart, 2)
        run_cp2k(restart, 1, 1)
        assert join([folder / xyz, restart / xyz], root / "joined.qvf") == 5
        check_series(root / "joined.qvf", 5)
        from vibe_cp2k.archive import validate_archive
        from vibe_cp2k.mdopen import load

        validate_archive(root / "joined.qvf")
        with load(root / "joined.qvf") as disk, QVFReader(root / "joined.qvf") as full:
            for i in (0, 4, 2, 3):
                a = resolve(disk, disk.get_section("trajectory"), i)
                b = resolve(full, full.get_section("trajectory"), i)
                for key in ("density", "elf", "mo"):
                    req = Request(key, 8)
                    np.testing.assert_array_equal(
                        evaluate(disk, a, req)[1], evaluate(full, b, req)[1]
                    )
        try:
            join([folder / xyz, folder / xyz], root / "bad.qvf")
        except ValueError as exc:
            assert "boundary" in str(exc)
        else:
            raise AssertionError("Overlapping runs accepted")
        assert not (root / "bad.qvf").exists()


if __name__ == "__main__":
    main()
