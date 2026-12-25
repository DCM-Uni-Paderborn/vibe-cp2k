"""Fresh CP2K full/reduced meshes, real-space densities and SOC Kramers pairs."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from local_portable import run_cp2k
from reference_fields import read_cube
from vibeviewer.qvf import QVFReader
from vibeviewer.units import BOHR_TO_ANGSTROM
from water_case import water

from vibe_cp2k.core import Atom, Structure
from vibe_cp2k.generator import build
from vibe_cp2k.partial import point_density
from vibe_cp2k.runtime import capabilities


def calculate(folder, structure, settings):
    folder.mkdir()
    (folder / "calculation.inp").write_text(build(structure, settings))
    run_cp2k(folder, 1, 1)
    return QVFReader(folder / "calculation.qvf")


def paired(root):
    cell = np.diag([5.0, 11.0, 5.0])
    system = Structure(
        [Atom(a.symbol, a.position + np.diag(cell) / 2) for a in water().atoms],
        (True, False, True),
        cell,
    )
    settings = {"cutoff": 170, "run": "ENERGY", "kmesh": "3 1 2", "properties": "Density"}
    records = []
    for label, method in [("full", "Full grid"), ("reduced", "Crystal symmetry")]:
        folder = root / label
        with calculate(folder, system, settings | {"k_reduction": method}) as r:
            wf = r.read_wavefunction_bloch("wf")
            assert len(wf.weights) == 6
            np.testing.assert_allclose(wf.weights, np.full(6, 1 / 6), atol=2e-8)
            if label == "reduced":
                assert r.read_json_member("wf", "kpoints")["x_reconstruction"]["irreducible"] < 6
            origin, axes, cube = read_cube(folder, "ELECTRON_DENSITY")
            points = (origin + np.indices(cube.shape).reshape(3, -1).T @ axes) * BOHR_TO_ANGSTROM
            rho = point_density(r, "wf", points)
            err = np.linalg.norm(rho - cube.ravel()) / np.linalg.norm(cube)
            nel = rho.sum() * abs(np.linalg.det(axes))
            assert err < 2e-4 and abs(nel - 8) < 0.01, (err, nel)
            for shift in cell[[0, 2]]:
                np.testing.assert_allclose(
                    point_density(r, "wf", points[::123] + shift),
                    rho[::123],
                    atol=1.0e-7,
                    rtol=2.0e-6,
                )
            records.append((r.manifest_json()["energies"]["total"]["value"], rho))
            print(label, "electrons", nel, "CP2K density relative L2", err, flush=True)
    de = abs(records[0][0] - records[1][0])
    dr = np.linalg.norm(records[0][1] - records[1][1]) / np.linalg.norm(records[0][1])
    print("full versus reduced", de, "Ha", dr, "relative density", flush=True)
    assert de < 2.0e-6 and dr < 5.0e-5


def spin_orbit(root):
    from vibe_cp2k.evaluate import Request, evaluate

    features = capabilities()
    if not (features["spinor_export"] and features["soc_data"]):
        raise RuntimeError("The SOC reference needs MO_KP SPINORS and GTH_SOC_POTENTIALS")
    st = Structure(
        [Atom("I", np.array([2.0, 2.0, 5.0])), Atom("H", np.array([2.0, 2.0, 6.61]))],
        (True, True, False),
        np.diag([4.5, 4.5, 12.0]),
    )
    config = {
        "soc": "Post-SCF",
        "kmesh": "3 1 1",
        "cutoff": 250,
        "run": "ENERGY",
        "wavefunction": "Occupied",
        "basis_by_element": '{"I":"SZV-MOLOPT-SR-GTH","H":"DZVP-MOLOPT-SR-GTH"}',
    }
    with calculate(root / "soc", st, config) as reader:
        wf = reader.read_wavefunction_bloch("wf")
        k = np.asarray(wf.kpoints)
        energies = np.asarray(wf.spinors.energies)
        center = np.argmin(np.linalg.norm(k, axis=1))
        assert np.allclose(k[center], 0)
        pairs = energies[center].reshape(-1, 2)
        side = energies[np.arange(3) != center]
        gamma = np.max(abs(pairs[:, 0] - pairs[:, 1]))
        tr = np.max(abs(side[0] - side[1]))
        print("SOC Gamma doublets", gamma, "Ha, k vs -k", tr, "Ha", flush=True)
        assert gamma < 1e-6 and tr < 1e-6
        np.testing.assert_allclose(
            np.dot(wf.weights, np.sum(wf.spinors.occupations, axis=1)), 8, atol=1.0e-6
        )
        # Sum over the occupied subspace. Phases and rotations of degenerate
        # eigenvectors must not change its charge or magnetization.
        section = reader.get_section("wf")

        def subspace(index):
            fields = []
            for component in ("density", "mx", "my", "mz"):
                total = 0.0
                for band, occupation in enumerate(wf.spinors.occupations[index], 1):
                    if occupation:
                        req = Request(
                            "spinor", 9, kpoint=index + 1, orbital=band, component=component
                        )
                        total = total + occupation * evaluate(reader, section, req)[1]
                fields.append(total)
            return np.asarray(fields)

        zero = subspace(int(center))
        p, q = [subspace(i) for i in range(3) if i != center]
        scale = np.max(np.abs(zero[0]))
        assert scale > 0
        residuals = (
            np.array([np.max(abs(zero[1:])), np.max(abs(p[0] - q[0])), np.max(abs(p[1:] + q[1:]))])
            / scale
        )
        print(
            "SOC normalized residuals M(Gamma), rho(k)-rho(-k), M(k)+M(-k)", residuals, flush=True
        )
        assert np.max(residuals) < 1e-5


if __name__ == "__main__":
    with TemporaryDirectory() as work:
        paired(Path(work))
        spin_orbit(Path(work))
