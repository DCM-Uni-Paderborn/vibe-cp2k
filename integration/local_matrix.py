"""Opt-in short runs on this Mac. These smoke tests do not establish physical convergence."""

import os
import sys
from pathlib import Path
from subprocess import PIPE, STDOUT, run
from tempfile import TemporaryDirectory

import numpy as np
from qvf._cp2k import import_cp2k_out
from vibeviewer.elements import SYMBOL_TO_Z
from vibeviewer.qvf import Atom, StructureData

from vibe_cp2k.fields import MODELS
from vibe_cp2k.generator import build
from vibe_cp2k.runtime import SUITE

ROOT = Path(os.environ.get("VIBE_CP2K_PROJECT", Path(__file__).resolve().parents[2]))


def structure(names, xyz, side=None):
    return StructureData(
        [Atom(s, np.array(p), SYMBOL_TO_Z[s]) for s, p in zip(names, xyz, strict=True)],
        (bool(side),) * 3,
        np.eye(3) * side if side else None,
        None,
    )


h2o = np.array([[0, 0, 0], [0.757, 0, 0.586], [-0.757, 0, 0.586]])
w = structure("OHH", h2o)
periodic = structure("OHH", h2o + 8, 16.0)
d = structure("OHHOHH", np.vstack((h2o, h2o + [3.0, 0, 0])))
a = structure(["Ar", "Ar"], [[0, 0, 0], [3.75, 0, 0]], 15)
cu = structure(
    ["Cu"] * 32,
    np.loadtxt(
        ROOT / "src/cp2k-master/tests/Fist/regtest-mace/mace-test.xyz",
        skiprows=2,
        usecols=(1, 2, 3),
    ),
    7.23,
)
f = {"method": "FIST"}
lj = f | {"potential": "Lennard-Jones", "lj": "Ar 119.8 3.405 0"}
q = {"method": "QMMM", "qm_atoms": "1-3"}
tests = {
    "water": (w, f),
    "per": (periodic, f),
    "pint": (w, f | {"run": "PINT", "steps": 2}),
    "pile": (w, f | {"run": "PINT", "steps": 2, "pint_thermostat": "PILE"}),
    "lj": (a, lj | {"run": "ENERGY_FORCE"}),
    "md": (w, f | {"run": "MD", "steps": 2}),
    "npt": (a, lj | {"run": "MD", "steps": 2, "ensemble": "NPT_I"}),
    "opt": (w, f | {"run": "GEO_OPT", "iterations": 3}),
    "cell": (a, lj | {"run": "CELL_OPT", "iterations": 2}),
    "xtb": (w, {"electronic": "GFN2-xTB", "run": "ENERGY_FORCE"}),
    "d3": (w, {"dispersion": "DFTD3(BJ)", "run": "ENERGY_FORCE"}),
    "qmmm": (d, q),
    "qmgauss": (d, q | {"coupling": "GAUSS"}),
    "mace": (
        cu,
        f
        | {
            "potential": "MACE",
            "model": "MACE/MACE_scratch_run-3.model-cp2k.pth",
            "order": "Cu",
            "run": "ENERGY_FORCE",
        },
    ),
    "qs": (w, {"run": "ENERGY_FORCE"}),
    "nose": (w, f | {"run": "MD", "ensemble": "NVT", "thermostat": "NOSE", "steps": 2}),
    "stage": (w, f | {"run": "PINT", "transform": "STAGE", "steps": 2}),
    "deep": (periodic, f | {"run": "ENERGY_FORCE", "potential": "DeepMD · H₂O test"}),
    "qmforces": (d, q | {"coupling": "GAUSS", "run": "ENERGY_FORCE"}),
    "gfn1": (w, {"electronic": "GFN1-xTB", "run": "ENERGY_FORCE"}),
    "frozen": (w, f | {"run": "GEO_OPT", "iterations": 3, "frozen": "1"}),
    "pbc_pint": (periodic, f | {"run": "PINT", "steps": 2}),
    "nptf": (a, lj | {"run": "MD", "ensemble": "NPT_F", "steps": 2}),
    "vib": (w, f | {"run": "VIBRATIONAL_ANALYSIS"}),
    "cellg": (a, lj | {"run": "CELL_OPT", "iterations": 2, "optimizer": "LBFGS"}),
}


def example_xyz(relative, side):
    lines = (ROOT / "src/cp2k-master/tests" / relative).read_text().splitlines()
    atoms = [line.split() for line in lines[2 : 2 + int(lines[0])]]
    return structure([x[0] for x in atoms], [[float(v) for v in x[1:4]] for x in atoms], side)


def model_tests():
    flags = {"cutoff": 150, "run": "ENERGY_FORCE"}
    for mode in MODELS:
        if mode != "OFGPW":
            yield mode.replace(" · ", "-"), (w, flags | {"electronic": mode})
    for mode in ("PM6", "DFTB"):
        yield mode + "-xyz", (periodic, flags | {"electronic": mode})
    yield "DFTB-non", (w, flags | {"electronic": "DFTB", "scc": "Non-SCC"})
    for mode in ("OT", "Diagonalization", "LS_SCF", "Smearing"):
        yield mode, (w, flags | {"scf": mode, "walltime": "00:02:00", "seed": "1", "echo": "On"})
    yield "stress", (periodic, flags | {"stress": "ANALYTICAL"})
    for xc in ("PBE0", "B3LYP", "TPSS", "BEEFVDW", "HCTH120", "OLYP", "BP", "PADE", "LDA", "BLYP"):
        yield xc, (w, flags | {"xc": xc})
    solid = example_xyz("Fist/sample_xyz/Si_1000.xyz", 27.155)
    for model in ("STILLINGER_WEBER", "BAZANT", "EDIP", "LENOSKY", "TERSOFF"):
        yield (
            model,
            (solid, {"method": "EIP", "eip": model, "run": "MD", "ensemble": "NVE", "steps": 1}),
        )
    yield (
        "NNP",
        (example_xyz("NNP/coords/H2O-64.xyz", 12.42), {"method": "NNP", "run": "ENERGY_FORCE"}),
    )
    yield (
        "NNP-cluster",
        (w, {"method": "NNP", "nnp": "Protonated water cluster", "run": "ENERGY_FORCE"}),
    )


tests.update(model_tests())


def check(name):
    system, settings = tests[name]
    with TemporaryDirectory(prefix="cp2k-" + name + "-", dir=ROOT / "build/vibyverse") as work:
        directory = Path(work)
        text = build(system, settings)
        (directory / "calculation.inp").write_text(text)
        parallel = ["--omp", "2"]
        job = run(
            [SUITE / "bin/vibe-cp2k", *parallel],
            cwd=directory,
            stdout=PIPE,
            stderr=STDOUT,
            check=False,
            text=True,
            timeout=160,
        )
        out = directory / "calculation.out"
        log = out.read_text() if out.is_file() else ""
        if job.returncode or "PROGRAM ENDED AT" not in log:
            raise RuntimeError(f"{name}: {job.stdout[-700:]} {log[-1600:]}")
        report = import_cp2k_out(out, directory / "result.qvf")
        if settings.get("run") == "ENERGY_FORCE" and not report["forces"]:
            raise ValueError(f"{name}: missing forces")
        if name == "NNP":
            # tests/NNP/regtest-1/TEST_FILES.toml, M_INIT_ENERGY
            np.testing.assert_allclose(
                report["energy_hartree"], 3751.248119836647220, rtol=0, atol=1.0e-8
            )
        if name == "mace":
            np.testing.assert_allclose(
                report["energy_hartree"], -1532.363300232407482, rtol=0, atol=1.0e-9
            )
        if name == "water":
            np.testing.assert_allclose(report["energy_hartree"], 0, rtol=0, atol=1.0e-7)
        print(name, "ok", flush=True)


if __name__ == "__main__":
    for selected in sys.argv[1:] or tests:
        check(selected)
