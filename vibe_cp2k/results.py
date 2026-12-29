"""Numerical CP2K results shared by Viewer and the command line."""

import numpy as np

from .observables import read
from .workflow_results import datasets


def quantities(reader):
    """Return labelled plot entries, without loading volumes, coordinates or orbital matrices."""
    if hasattr(reader, "md_path"):
        # File-backed trajectories already expose data via the streaming analysis tools.
        return {}
    manifest = reader.manifest_json()
    result = {}
    if reader.has_section("cp2k_results"):
        result.update(datasets(read(reader)))
    for key, entry in manifest.get("energies", {}).items():
        if isinstance(entry, dict) and isinstance(entry.get("value"), (int, float)):
            result[f"Energy / {key} ({entry.get('units', 'a.u.')})"] = (
                "index",
                np.array([entry["value"]]),
            )
    for section in manifest["sections"]:
        kind, sid, members = section["kind"], section["id"], section["members"]
        if "x_trajectory_frame" in section:
            continue

        def array(role, sid=sid):
            return np.asarray(reader.read_binary_member(sid, role), float)

        if kind == "forces":
            if "gradient" in members:
                force = -array("gradient")
                result.update(
                    datasets(
                        {
                            f"{sid} / force (Ha/bohr)": force,
                            f"{sid} / force norm (Ha/bohr)": np.linalg.norm(force, axis=1),
                        }
                    )
                )
            if "stress" in members:
                stress = array("stress")
                result.update(
                    datasets(
                        {
                            f"{sid} / stress (Ha/bohr³)": stress,
                            f"{sid} / pressure (Ha/bohr³)": -np.trace(stress) / 3,
                        }
                    )
                )
        elif kind == "atom_properties":
            for name, spec in members.items():
                if spec["format"] == "binary":
                    result.update(datasets({f"{sid} / {name}": array(name)}))
        elif kind == "trajectory" and "metadata" in members:
            meta = reader.read_json_member(sid, "metadata")
            y = meta.get("energies")
            if y:
                steps = section.get("x_cp2k_steps", range(len(y)))
                if len(steps) != len(y):
                    raise ValueError("Trajectory energies and step count disagree")
                result[f"{sid} / energy (Ha)"] = ("step", (np.asarray(steps), np.asarray(y, float)))
        elif kind.startswith("spectra.") and "spectrum" in members:
            spec = reader.read_json_member(sid, "spectrum")
            if "frequencies" in spec and "intensities" in spec:
                x, y = (
                    np.asarray(spec["frequencies"], float),
                    np.asarray(spec["intensities"], float),
                )
                if x.ndim != 1 or x.shape != y.shape:
                    raise ValueError(f"{sid}: incompatible spectrum axes")
                result[f"{sid} / intensity ({spec.get('y_units', 'a.u.')})"] = (
                    spec.get("x_units", "frequency"),
                    (x, y),
                )
        elif kind == "bands" and "eigenvalues" in members:
            eigen = array("eigenvalues")
            if eigen.ndim == 3:
                for spin, levels in enumerate(eigen, 1):
                    result.update(datasets({f"{sid} / spin {spin} energies (eV)": levels}))
        elif kind == "vibrations":
            meta = reader.read_json_member(sid, "metadata")
            result.update(datasets({f"{sid} / {k}": v for k, v in meta.items()}))
        elif kind in ("dos.total", "dos.projected") and "energies" in members:
            x = array("energies")
            for role in ("dos", "projections"):
                if role not in members:
                    continue
                values = array(role)
                if x.ndim != 1 or values.shape[-1] != len(x):
                    raise ValueError(f"{sid}: incompatible DOS axes")
                for index in np.ndindex(values.shape[:-1]):
                    label = ",".join(str(i + 1) for i in index)
                    result[f"{sid} / {role} [{label}]"] = ("energy (eV)", (x, values[index]))
    return result


def describe(reader, name=None):
    """List available numerical series or export one matrix or curve as JSON."""
    entries = quantities(reader)
    if name is None:
        return {"schema": "vibe-cp2k.results/1", "quantities": list(entries)}
    if name not in entries:
        raise ValueError("Unknown result. List the available names with --results FILE.")
    axis, values = entries[name]
    x, y = values if isinstance(values, tuple) else (None, values)

    def numbers(a):
        if a is None:
            return None
        return np.where(np.isfinite(a), a, None).tolist()

    return {
        "schema": "vibe-cp2k.results/1",
        "name": name,
        "axis": axis,
        "x": numbers(x),
        "values": numbers(y),
    }
