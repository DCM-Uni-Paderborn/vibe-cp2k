"""Compare saved model calculations with independent PBE calculations at identical geometries."""

import argparse
import json
from pathlib import Path

import numpy as np
from local_portable import run_cp2k
from vibeviewer.qvf import QVFReader

from vibe_cp2k.core import Atom, Structure
from vibe_cp2k.generator import build
from vibe_cp2k.model_validation import compare_sample


def study(dataset, folder):
    results = []
    for i, ref in enumerate(json.loads(dataset.read_text())["samples"]):
        case = folder / f"strain-{i}"
        case.mkdir(parents=True, exist_ok=True)
        settings = {
            "run": "ENERGY_FORCE",
            "stress": "ANALYTICAL",
            "cutoff": 300,
            "wavefunction": "Off",
        }
        if ref["method"].upper() == "MACE":
            settings.update(scf="Smearing", mos=50, etemp=1000)
        st = Structure(
            [Atom(s, np.array(p)) for s, p in zip(ref["symbols"], ref["positions_A"], strict=True)],
            (True,) * 3,
            np.array(ref["cell_A"]),
        )
        body = build(st, settings)
        inp = case / "calculation.inp"
        out = case / "calculation.qvf"
        if not out.exists():
            inp.write_text(body)
            run_cp2k(case, 1, 2)
        elif inp.read_text() != body:
            raise ValueError("Reference settings changed, use a new directory")
        with QVFReader(out) as q, QVFReader(dataset.parent / ref["archive"]) as prediction:
            forces = q.read_forces("forces")
            energy = q.manifest_json()["energies"]["total"]
            assert energy["units"] == "hartree" and forces.stress is not None
            actual = q.read_structure()
            np.testing.assert_allclose(
                [a.position for a in actual.atoms], ref["positions_A"], atol=2.0e-6, rtol=0.0
            )
            np.testing.assert_allclose(actual.lattice_vectors, ref["cell_A"], atol=2.0e-6, rtol=0.0)
            sample = ref | {
                "energy_Ha": energy["value"],
                "forces_Ha_bohr": -forces.gradient,
                "stress_Ha_bohr3": forces.stress,
            }
            results.append(compare_sample(prediction, sample))
    e, f, s = map(np.asarray, zip(*results, strict=True))
    # Absolute energies have different atomic references. Cancel a single
    # composition-specific offset using the unstrained configuration.
    metrics = {
        "reference": "Quickstep PBE, Gamma, 300 Ry",
        "frames": len(results),
        "offset_Ha_per_atom": float(e[0]),
        "relative_energy_max_Ha_per_atom": float(np.max(abs(e - e[0]))),
        "force_rmse_Ha_bohr": float(np.sqrt(np.mean(f**2))),
        "stress_rmse_Ha_bohr3": float(np.sqrt(np.mean(s**2))),
    }
    text = json.dumps(metrics, indent=2, allow_nan=False)
    print(dataset.parent.name, text, flush=True)
    (folder / "comparison.json").write_text(text + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path, help="reference.json produced by model_references.py")
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    study(args.dataset, args.folder)
