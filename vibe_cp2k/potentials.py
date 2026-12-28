"""Read self-describing model metadata without loading executable model code."""

import hashlib
import json
import pickletools
import zipfile
from pathlib import Path

import numpy as np

from .core import SYMBOL_TO_Z


def inspect_model(path):
    path = Path(path)
    with path.open("rb") as stream:
        result = {"file": path.name, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
    if not zipfile.is_zipfile(path):
        return result
    with zipfile.ZipFile(path) as z:
        extras = {}
        for item in z.infolist():
            if "/extra/" in item.filename and item.file_size < 32768:
                key = item.filename.rsplit("/", 1)[1]
                if key in ("type_names", "model_dtype", "r_max", "num_types"):
                    extras[key] = z.read(item).decode()
        if "type_names" in extras:
            modules = {part for path in z.namelist() for part in path.split("/")}
            family = (
                "Allegro" if "allegro" in modules else "NequIP" if "nequip" in modules else "MACE"
            )
            result.update(method=family, elements=extras.pop("type_names").split(), **extras)
        elif "frozen_model/data.pkl" in z.namelist():
            member = z.getinfo("frozen_model/data.pkl")
            if member.file_size > 8 * 1024 * 1024:
                return result
            # Inspect string literals only, never unpickle model objects.
            for _, value, _ in pickletools.genops(z.read(member)):
                if (
                    not isinstance(value, str)
                    or not value.startswith("{")
                    or '"type_map"' not in value
                ):
                    continue
                try:
                    data = json.loads(value)
                except ValueError:
                    continue
                if isinstance(data, dict) and isinstance(data.get("type_map"), list):
                    result.update(
                        method="DeepMD",
                        elements=data["type_map"],
                        descriptor=data.get("descriptor", {}).get("type"),
                    )
                    break
    if "elements" in result:
        names = result["elements"]
        if (
            not names
            or any(not isinstance(s, str) or s not in SYMBOL_TO_Z for s in names)
            or len(names) != len(set(names))
        ):
            raise ValueError("Invalid model element table")
    return result


def compare(paths):
    """Report differences on a common geometry, without assuming shared energy zeros."""
    from vibeviewer.qvf import QVFReader

    energies = []
    forces = []
    stresses = []
    for path in paths:
        with QVFReader(path) as r:
            st = r.read_structure()
            labels = [a.symbol for a in st.atoms]
            coord = np.array([a.position for a in st.atoms])
            if not energies:
                base = st
                names = labels
                positions = coord
            if (
                names != labels
                or tuple(base.pbc) != tuple(st.pbc)
                or not np.allclose(positions, coord, atol=1.0e-7, rtol=0)
                or (
                    any(st.pbc)
                    and not np.allclose(st.lattice_vectors, base.lattice_vectors, rtol=0, atol=1e-7)
                )
            ):
                raise ValueError("Model structures, atom order or cells differ")
            f = r.read_forces("forces")
            e = r.manifest_json()["energies"]["total"]
            if (
                e["units"] != "hartree"
                or not np.isfinite(e["value"])
                or f.gradient is None
                or not np.isfinite(f.gradient).all()
            ):
                raise ValueError("Missing or non-finite model results")
            energies.append(e["value"])
            forces.append(-np.asarray(f.gradient))
            if f.stress is not None:
                stresses.append(f.stress)
    if len(energies) < 2:
        raise ValueError("Supply two or more single points")
    spread = np.linalg.norm(np.std(forces, axis=0), axis=-1)
    result = {
        "models": len(energies),
        "energy_Ha": energies,
        "energy_range_per_atom_Ha": float(np.ptp(energies) / len(names)),
        "mean_force_Ha_bohr": np.mean(forces, axis=0).tolist(),
        "force_spread_Ha_bohr": spread.tolist(),
        "max_atom_1based": int(spread.argmax()) + 1,
    }
    if len(stresses) == len(energies):
        result["stress_std_au"] = np.std(stresses, axis=0).tolist()
    return result
