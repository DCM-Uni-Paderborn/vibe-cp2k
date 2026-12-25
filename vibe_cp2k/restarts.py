"""Join consecutive CP2K orbital trajectories, retaining the original boundary frame."""

import hashlib
import json
import shutil
import tempfile
import zipfile
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import numpy as np
from vibeviewer.qvf import QVFReader
from vibeviewer.qvf_writer import QVFArchiveBuilder

from .archive import validate_archive


def checkpoint_key(step, time, energy, coords, cell):
    digest = hashlib.sha256()
    for a in ((step, time, energy), coords, [] if cell is None else cell):
        data = np.asarray(a, dtype="<f8")
        if not np.isfinite(data).all():
            raise ValueError("Invalid checkpoint data")
        digest.update((data + 0.0).tobytes())
    return digest.hexdigest()


def previous_key(folder, first, periodic):
    from .trajectory import _xyz_frames

    xyz = folder / "checkpoint.xyz"
    if not xyz.is_file() or xyz.is_symlink():
        return None
    samples = list(_xyz_frames(xyz))
    if len(samples) != 1 or samples[0][0] + 1 != first:
        raise ValueError("Checkpoint does not precede the new trajectory")
    step, time, energy, _, coords, _ = samples[0]
    cell = None
    if periodic:
        path = folder / "checkpoint.cell"
        if not path.is_file() or path.is_symlink():
            return None
        values = np.loadtxt(path)
        if values.shape != (12,) or values[0] != step or abs(values[1] - time) > 5.01e-4:
            raise ValueError("Inconsistent checkpoint cell")
        cell = values[2:11]
    return checkpoint_key(step, time, energy, coords, cell)


def join(sources, output):
    output = Path(output)
    if len(sources) < 2 or output.suffix.lower() != ".qvf":
        raise ValueError("Supply at least two MD archives and a new .qvf destination")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    steps = []
    energies = []
    index = []
    sections = []
    arrays = {}
    diagnostics = {}
    histories = {}
    fields = {}
    signature = None
    seen = set()
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "joined.qvf"
        with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for path in sources:
                validate_archive(path)
                with QVFReader(path) as r, zipfile.ZipFile(path) as src:
                    root = r.manifest_json()
                    by_id = {s["id"]: s for s in root["sections"]}
                    t = by_id.get("trajectory", {})
                    meta = r.read_json_member("trajectory", "metadata")
                    frames = t.get("x_wavefunction_frames", [])
                    ids = [f["step"] for f in frames] if frames else t.get("x_cp2k_steps", [])
                    if r.has_edit_overlay:
                        raise ValueError("Join original MD archives before editing")
                    if (
                        t.get("x_cp2k_run_type") != "MD"
                        or len(ids) < 2
                        or ids != t.get("x_cp2k_steps")
                        or ids != list(range(ids[0], ids[0] + len(ids)))
                        or len(ids) != meta["n_frames"]
                    ):
                        raise ValueError("Expected contiguous CP2K MD frames")
                    st = r.read_json_member("structure", "structure")
                    data = {
                        k: r.read_binary_member("trajectory", k)
                        for k in ("coords", "times", "lattice")
                        if k in t["members"]
                    }
                    key = (
                        meta["symbols"],
                        st["pbc"],
                        sorted(data),
                        by_id[frames[0]["wavefunction"]]["kind"] if frames else None,
                        sorted(by_id.get("cp2k_results", {}).get("members", {})),
                        root.get("extensions"),
                    )
                    if "times" not in data or not np.all(np.diff(data["times"]) > 0):
                        raise ValueError("Expected increasing MD times")
                    if signature is None:
                        signature = key
                        arrays = {k: [] for k in data}
                    elif key != signature:
                        raise ValueError(
                            "Restart atoms, cells or wavefunction representation differ"
                        )
                    start = 0
                    if steps and not frames and ids[0] == steps[-1] + 1:
                        last = checkpoint_key(
                            steps[-1],
                            arrays["times"][-1][-1],
                            energies[-1],
                            arrays["coords"][-1][-1],
                            arrays["lattice"][-1][-1] if "lattice" in arrays else None,
                        )
                        if t.get("x_cp2k_previous") != last:
                            raise ValueError("Unverified restart geometry, time, energy or cell")
                        delta = data["times"][0] - arrays["times"][-1][-1]
                        if (
                            delta <= 0
                            or abs(delta - (data["times"][1] - data["times"][0])) > 1.1e-3
                        ):
                            raise ValueError("Inconsistent MD sampling across restart")
                    elif steps:
                        if ids[0] != steps[-1]:
                            raise ValueError("Restart must repeat exactly one boundary step")
                        if any(
                            not np.allclose(v[0], arrays[k][-1][-1], atol=1e-8, rtol=0)
                            for k, v in data.items()
                        ):
                            raise ValueError("Restart time, geometry or cell differs")
                        start = 1
                    if "cp2k_results" in by_id:
                        from .observables import read

                        values = read(r)
                        if values.get("step") != ids:
                            raise ValueError("Analysis and MD steps disagree")
                        series = {
                            k: v
                            for k, v in values.items()
                            if isinstance(v, list)
                            and k not in ("qm_atoms_1based", "element_order")
                            and len(v) == len(ids)
                        }
                        static = {k: v for k, v in values.items() if k not in series}
                        if steps and (diagnostics != static or histories.keys() != series.keys()):
                            raise ValueError("Restart model or saved observables differ")
                        diagnostics = static
                        for name, rows in series.items():
                            histories.setdefault(name, []).extend(rows[start:])
                        for name in by_id["cp2k_results"]["members"]:
                            if name == "metadata":
                                continue
                            vectors = r.read_binary_member("cp2k_results", name)
                            if vectors.shape != data["coords"].shape:
                                raise ValueError("Invalid MD restart vector history")
                            fields.setdefault(name, []).append(vectors[start:])
                    for k, v in data.items():
                        arrays[k].append(v[start:])
                    for s in root["sections"]:
                        if s["id"] in {"structure", "trajectory", "cp2k_results"}:
                            continue
                        i = s.get("x_trajectory_frame")
                        if type(i) != int or not 0 <= i < len(ids):
                            raise ValueError("Unassociated section in restart archive")
                        if i < start:
                            continue
                        s["x_trajectory_frame"] = len(steps) + i - start
                        sections.append(s)
                        for m in s["members"].values():
                            name = m["path"]
                            if (
                                name in seen
                                or not name.startswith("sections/")
                                or ".." in name.split("/")
                            ):
                                raise ValueError("Invalid or duplicate restart member")
                            seen.add(name)
                            with src.open(name) as a, z.open(name, "w", force_zip64=True) as b:
                                shutil.copyfileobj(a, b)
                    index.extend(frames[start:])
                    steps.extend(ids[start:])
                    energies.extend(meta["energies"][start:])
            builder = QVFArchiveBuilder()
            builder.add_json("structure", "structure", "structure", st)
            meta.update(energies=energies, n_frames=len(steps))
            builder.add_json(
                "trajectory",
                "trajectory",
                "metadata",
                meta,
                section_extra={
                    "structure_ref": "structure",
                    "x_cp2k_steps": steps,
                    **({"x_wavefunction_frames": index} if index else {}),
                    "x_cp2k_run_type": "MD",
                    "label": f"CP2K MD · {len(steps)} " + ("wavefunctions" if index else "frames"),
                },
            )
            for k, parts in arrays.items():
                builder.add_binary("trajectory", "trajectory", k, np.concatenate(parts), "float64")
            if histories:
                from .observables import attach

                attach(builder, diagnostics | histories)
                for name, parts in fields.items():
                    builder.add_binary(
                        "cp2k_results", "x_cp2k.analysis", name, np.concatenate(parts), "float64"
                    )
            for name, payload in builder.members():
                if name in seen:
                    raise ValueError("Conflicting trajectory member")
                z.writestr(name, payload)
            root["metadata"] = {
                "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "uuid": str(uuid4()),
            }
            root["source"] = {
                "program": "vibe-cp2k",
                "version": version("vibe-cp2k"),
                "calculation": "CP2K MD restart series",
            }
            root["sections"] = builder.manifest["sections"] + sections
            z.writestr(
                "manifest.json", json.dumps(root, allow_nan=False), compress_type=zipfile.ZIP_STORED
            )
        validate_archive(dest)
        output.hardlink_to(dest)
    return len(steps)
