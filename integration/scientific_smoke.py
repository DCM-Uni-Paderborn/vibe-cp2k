"""Short runs against an installed desktop wheel and a local CP2K binary."""

import argparse
import json
from pathlib import Path

import numpy as np

from vibe_cp2k.api import Plan, Structure
from vibe_cp2k.archive import validate_archive
from vibe_cp2k.learning import point
from vibe_cp2k.pipeline import execute


def smoke(root, examples):
    root.mkdir()
    plan = Plan(1, 1)
    h = examples / "active-h2.xyz"
    water = examples / "water.xyz"
    point(root / "single", Structure.from_xyz(water), {"cutoff": 180}, plan, 0, 1, True)
    wave = root / "single/calculation.qvf"
    assert not validate_archive(wave)
    index = 0

    def run(name, **values):
        nonlocal index
        index += 1
        spec = root / f"job-{index}.json"
        spec.write_text(
            json.dumps(
                {"protocol": name, "values": values, "settings": {"cutoff": 180}}, default=str
            )
        )
        job = root / f"run-{index}"
        row = execute(spec, job, plan, 0, 1)
        assert not validate_archive(job / "results.qvf")
        if (job / "fields.qvf").exists():
            assert not validate_archive(job / "fields.qvf")
        print(name, "OK", flush=True)
        return row

    assert abs(run("Löwdin", qvf=wave)["electrons"] - 8) < 1.0e-4
    assert np.isfinite(run("Bond populations", qvf=wave)["ICOHP_eV"])
    assert run("Density difference", qvf=wave, other=wave, grid=20)["L1_e"] < 1.0e-10
    assert max(run("Electronic currents", qvf=wave, grid=20)["peak_abs_au"].values()) < 1.0e-10
    assert abs(run("Bader", qvf=wave, grid=48)["integral_e"] - 8) < 0.1
    assert abs(sum(run("Hirshfeld", xyz=water)["charges_e"])) < 0.005
    loc = run("Wannier", xyz=water, output="Spreads and cubes")
    assert loc["converged"] and len(loc["spread_berry"]) == len(loc["cubes"]) == 4
    assert not run("PLUMED", xyz=water)["executed"]
    assert run("Reaction network", path=h)["frames"] == 1
    assert run("CP2K training data", path=h)["labels"] == 1
    assert run("Compare orbitals", qvf=wave, other=wave, grid=20)["density"]["L1_e"] < 1e-10
    assert run("Input advisor", xyz=water)["native_check"]
    print(index, "scientific workflows passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    smoke(args.folder.absolute(), Path(__file__).resolve().parents[1] / "examples")
