"""Collinear spin densities on explicit and symmetry-reconstructed Quickstep meshes."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from local_portable import run_cp2k
from vibeviewer.qvf import QVFReader

from vibe_cp2k.core import Atom, Structure
from vibe_cp2k.evaluate import Request, evaluate
from vibe_cp2k.generator import build
from vibe_cp2k.magnetism import analyse


def compare(root, label, atoms, cell, mult):
    results = []
    st = Structure([Atom(s, np.asarray(p)) for s, p in atoms], (True,) * 3, np.diag(cell))
    for mode in ("Full grid", "Crystal symmetry"):
        folder = root / (label + "-" + mode.split()[0])
        folder.mkdir(exist_ok=True)
        settings = {
            "kmesh": "2 2 2",
            "k_reduction": mode,
            "run": "ENERGY",
            "cutoff": 190,
            "spin": "UKS",
            "wavefunction": "Occupied",
        }
        if not (folder / "calculation.qvf").exists():
            (folder / "calculation.inp").write_text(build(st, settings, mult=mult))
            run_cp2k(folder, 1, 1)
        with QVFReader(folder / "calculation.qvf") as reader:
            section = reader.get_section("wf")
            group = analyse(
                reader, section, [(0.0, 0.0, 1.0)] + [(0.0, 0.0, 0.0)] * (len(atoms) - 1)
            )
            wf = reader.read_wavefunction_bloch("wf")
            assert wf.n_spin == 2 and len(wf.kpoints) == 8
            mesh = reader.read_json_member("wf", "kpoints")
            if mode == "Crystal symmetry":
                assert mesh["x_reconstruction"]["irreducible"] < 8
            energy = reader.manifest_json()["energies"]["total"]["value"]
            values = [
                evaluate(reader, section, Request(field, 17))[1] for field in ("density", "spin")
            ]
            assert np.linalg.norm(values[1]) > 1e-4
            results.append((energy, *values))
            print(label, mode, "BNS", group.bns, "E", energy)
    a, b = results
    err = [np.linalg.norm(x - y) / np.linalg.norm(x) for x, y in zip(a[1:], b[1:], strict=True)]
    print(
        label,
        "absolute energy deviation (Ha)",
        abs(a[0] - b[0]),
        "relative density/spin errors",
        err,
    )
    assert abs(a[0] - b[0]) < 2e-6 and max(err) < 2e-4


def main(root):
    compare(root, "N", [("N", [2.5] * 3)], [5.0] * 3, 4)
    compare(root, "NH", [("N", [2.5, 2.5, 2.5]), ("H", [2.5, 2.5, 3.54])], [5.0, 5.0, 6.0], 3)


if __name__ == "__main__":
    with TemporaryDirectory() as work:
        main(Path(work))
