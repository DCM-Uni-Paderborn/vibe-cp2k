"""Compare CP2K exports to external energies, atomic forces and Cauchy stresses."""

import json
import re
from pathlib import Path

import numpy as np

from .dynamics import array, image

KEYS = ("energy_Ha_per_atom", "force_Ha_bohr", "stress_Ha_bohr3")


def compare_sample(reader, ref):
    from .observables import read

    data = read(reader)
    method = ref["method"].upper()
    if method == "SIRIUS":
        if data.get("method") != method:
            raise ValueError("Reference and archive must both use SIRIUS")
    elif method not in ("MACE", "DEEPMD", "NEQUIP", "ALLEGRO") or data.get("potential") != method:
        raise ValueError("Reference potential and archive differ")
    if ref.get("model_sha256") and data.get("model_sha256") != ref["model_sha256"]:
        raise ValueError("Different model checksum")
    st = reader.read_structure()
    if not all(st.pbc) or ref["symbols"] != [a.symbol for a in st.atoms]:
        raise ValueError("Expected matching, ordered atoms and a periodic cell")
    lattice = array(ref["cell_A"])
    n = len(st.atoms)

    def checked(x, shape):
        v = array(x)
        if v.shape != shape:
            raise ValueError(f"Expected shape {shape}, got {v.shape}")
        return v

    if (
        lattice.shape != (3, 3)
        or np.linalg.det(lattice) <= 0
        or not np.allclose(lattice, st.lattice_vectors, atol=2.0e-6, rtol=0)
    ):
        raise ValueError("Reference cell mismatch")
    delta = checked(ref["positions_A"], (n, 3)) - [a.position for a in st.atoms]
    if np.max(abs(image(delta, lattice, np.ones(3, bool)))) > 2.0e-6:
        raise ValueError("Positions differ from the reference")
    energy = reader.manifest_json()["energies"]["total"]
    values = reader.read_forces("forces")
    if energy["units"] != "hartree" or values.gradient is None or values.stress is None:
        raise ValueError("Provide energy, forces and a full stress tensor")
    differences = (
        (checked(energy["value"], ()) - checked(ref["energy_Ha"], ())) / n,
        -checked(values.gradient, (n, 3)) - checked(ref["forces_Ha_bohr"], (n, 3)),
        checked(values.stress, (3, 3)) - checked(ref["stress_Ha_bohr3"], (3, 3)),
    )
    if not all(np.isfinite(v).all() for v in differences):
        raise ValueError("Nonfinite residual")
    return differences


def compare_backends(reference, candidate):
    """Compare two periodic exports without inferring which hardware was used."""
    from .observables import read

    data = read(reference)
    method = data.get("potential") or data.get("method")
    digest = data.get("model_sha256")
    if method not in ("MACE", "DEEPMD", "NEQUIP", "ALLEGRO", "SIRIUS"):
        raise ValueError("Choose MACE, DeepMD, NequIP, Allegro or SIRIUS results")
    if method != "SIRIUS" and (
        not isinstance(digest, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", digest)
    ):
        raise ValueError("Need a reference model checksum")
    st = reference.read_structure()
    e = reference.manifest_json()["energies"]["total"]
    forces = reference.read_forces("forces")
    if (
        not all(st.pbc)
        or e["units"] != "hartree"
        or forces.gradient is None
        or forces.stress is None
    ):
        raise ValueError("Need periodic reference energy, forces and stress")
    ref = {
        "method": method,
        "model_sha256": digest,
        "cell_A": st.lattice_vectors,
        "symbols": [a.symbol for a in st.atoms],
        "positions_A": [a.position for a in st.atoms],
        "energy_Ha": e["value"],
        "forces_Ha_bohr": -array(forces.gradient),
        "stress_Ha_bohr3": forces.stress,
    }
    differences = compare_sample(candidate, ref)
    return {
        "method": method,
        "atoms": len(st.atoms),
        "max_abs": {
            key: float(np.max(abs(value))) for key, value in zip(KEYS, differences, strict=True)
        },
    }


def validate_models(manifest):
    """Read an explicit local reference set. Never load a model or execute its code."""
    from vibeviewer.qvf import QVFReader

    path = Path(manifest)
    try:
        job = json.loads(path.read_text())
        if job["stress_sign"] != "tension-positive" or not job["reference"].strip():
            raise ValueError("Specify the reference and tension-positive stress convention")
        limits = {k: float(job["tolerance"][k]) for k in KEYS}
        if not all(np.isfinite(x) and x >= 0 for x in limits.values()) or not job["samples"]:
            raise ValueError("Supply finite nonnegative tolerances and at least one sample")
        rows = []
        totals = {k: [0.0, 0, 0.0] for k in KEYS}
        for sample in job["samples"]:
            archive = path.parent / sample["archive"]
            with QVFReader(archive) as reader:
                diff = compare_sample(reader, sample)
            errors = {}
            for key, delta in zip(KEYS, diff, strict=True):
                peak = float(np.max(abs(delta)))
                errors[key] = peak
                stats = totals[key]
                stats[0] += float(np.sum(delta**2))
                stats[1] += delta.size
                stats[2] = max(peak, stats[2])
            rows.append(
                {
                    "archive": sample["archive"],
                    "method": sample["method"],
                    "max_abs": errors,
                    "passed": all(errors[k] <= limits[k] for k in KEYS),
                }
            )
        return {
            "passed": all(s["passed"] for s in rows),
            "reference": job["reference"],
            "tolerance": limits,
            "samples": rows,
            "errors": {
                k: {"rmse": float(np.sqrt(ss / n)), "max_abs": m, "count": n}
                for k, (ss, n, m) in totals.items()
            },
        }
    except (AttributeError, TypeError, KeyError, IndexError) as exc:
        raise ValueError(f"Invalid model validation data: {exc}") from exc
