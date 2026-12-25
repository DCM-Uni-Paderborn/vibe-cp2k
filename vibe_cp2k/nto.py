"""Native TDDFPT pairs and the unrelaxed one-particle density on the CP2K grid."""

import re
import tempfile
from pathlib import Path

import numpy as np


def pairs(log, states):
    """Match the NTO eigenvalue tables to the same converged excitation spectrum."""
    if log.count("TDDFPT run converged") != 1 or log.count("Transition dipole (a.u.)") != 1:
        raise ValueError("Expected one converged TDDFPT spectrum")
    tables = {}
    current = None
    for line in log.splitlines():
        if m := re.fullmatch(r"\s*STATE NR\.\s+(\d+)\s+([-\d.]+)\s+eV\s*", line):
            current = int(m[1])
            if (
                not 1 <= current <= len(states)
                or current in tables
                or abs(states[current - 1]["energy_eV"] - float(m[2])) > 1.1e-5
            ):
                raise ValueError("NTO state and excitation spectrum disagree")
            tables[current] = []
        elif "Particle-Hole state:" in line:
            m = re.fullmatch(
                r"\s*Particle-Hole state:\s*(\d+)\s+Spin:\s*([12])\s+Eigenvalue:\s*([\d.]+)\s+Sum Eigv:\s*([\d.]+)\s*",
                line,
            )
            if not m or current is None or int(m[1]) != len(tables[current]) + 1:
                raise ValueError("Missing or invalid NTO pair index")
            weight = float(m[3])
            if not 0 <= weight <= 1 or not 0 <= float(m[4]) <= 1.00001:
                raise ValueError("Invalid NTO weight")
            tables[current].append({"pair": int(m[1]), "spin": int(m[2]), "weight": weight})
            if abs(sum(x["weight"] for x in tables[current]) - float(m[4])) > 5.1e-6 * (
                1 + len(tables[current])
            ):
                raise ValueError("Inconsistent NTO cumulative weight")
    return tables


def attach_ntos(builder, base, folder, body, log, states, project):
    from vibeviewer.qvf import QVFReader

    from .volumes import cube_field, matching

    match = re.search(r"(?is)&NTO_ANALYSIS\s+ON\b(.*?)&END", body)
    if not match or not re.search(r"(?im)^\s*CUBE_FILES\s+(?:T|TRUE)\s*$", match[1]):
        return
    selected = re.search(r"(?im)^[ \t]*STATE_LIST[ \t]+([\d \t]+)$", match[1])
    if not selected or any(base.read_structure().pbc):
        return
    tables = pairs(log, states)
    requested = list(map(int, selected[1].split()))
    if sorted(requested) != sorted(tables) or not requested:
        raise ValueError("Missing or unexpected TDDFPT state")
    ref = base.shown_structure_id
    grid = None
    with tempfile.TemporaryDirectory(dir=folder, prefix=".nto-") as work:

        def load(tag, quantity, expected=None):
            nonlocal grid
            candidates = [
                p
                for p in folder.glob(project + "-" + tag + "-*.cube")
                if p.is_file() and not p.is_symlink()
            ]
            if len(candidates) != 1:
                raise ValueError(f"Expected one CP2K {tag} grid")
            path = candidates[0]
            if expected:
                with path.open() as f:
                    next(f)
                    if " ".join(next(f).split()) != expected:
                        raise ValueError("NTO pair and Cube title disagree")
            dest = Path(work) / "field.qvf"
            cube_field(path, dest, quantity, "NONE", "CP2K")
            with QVFReader(dest) as r:
                if not matching(base, r):
                    raise ValueError("NTO structure mismatch")
                spec = r.read_json_member("volume", "grid")
                spec["structure_ref"] = ref
                if grid is not None and spec != grid:
                    raise ValueError("NTO and density grids differ")
                grid = spec
                data = r.read_volume_data("volume").astype(float)
            dest.unlink()
            if not np.isfinite(data).all():
                raise ValueError("Nonfinite NTO data")
            return data

        def store(sid, kind, label, data):
            kind = "volume." + kind
            builder.add_json(
                sid, kind, "grid", grid, section_extra={"label": label, "structure_ref": ref}
            )
            builder.add_binary(sid, kind, "data", data, "float64")

        ground = load("ELECTRON_DENSITY", "Electron density")
        voxel = abs(np.linalg.det(grid["voxel_vectors"]))
        for state, rows in tables.items():
            total = sum(x["weight"] for x in rows)
            if abs(total - 1) > 1.1e-6 + 5.1e-6 * len(rows):
                raise ValueError("NTO weights are incomplete. Request THRESHOLD 0.999999")
            delta = np.zeros_like(ground)
            for record in rows:
                j = record["pair"]
                for sign, role in ((-1, "Hole"), (1, "Particle")):
                    tag = f"NTO_{state:03d}{j:02d}_{role}_State"
                    amp = load(tag, "Orbital", f"Natural Transition Orbital {role} State {j}")
                    sid = f"nto_{state}_{j}_{role.lower()}"
                    record[role.lower()] = sid
                    norm = float(np.sum(amp**2) * voxel)
                    record[role.lower() + "_norm"] = norm
                    if norm <= 0:
                        raise ValueError("Empty NTO cube")
                    store(
                        sid,
                        "orbital",
                        f"NTO {state} · {role} {j} · spin {record['spin']} · λ {record['weight']:.5f}",
                        amp,
                    )
                    delta += sign * record["weight"] * amp**2
            diff = f"delta_rho_{state}"
            excited = f"rho_excited_{state}"
            store(diff, "difference", f"State {state} · Δρ (unrelaxed)", delta)
            store(excited, "density", f"State {state} · ρ (unrelaxed)", ground + delta)
            states[state - 1].update(
                nto_pairs=rows,
                unrelaxed_density=excited,
                difference_density=diff,
                integrated_difference_e=float(voxel * delta.sum()),
            )
