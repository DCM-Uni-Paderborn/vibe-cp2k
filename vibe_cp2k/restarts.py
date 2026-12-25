"""Join consecutive CP2K orbital trajectories, retaining the original boundary frame."""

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
                    ids = [f["step"] for f in frames]
                    if (
                        t.get("x_cp2k_run_type") != "MD"
                        or len(ids) < 2
                        or ids != t.get("x_cp2k_steps")
                        or ids != list(range(ids[0], ids[0] + len(ids)))
                        or len(ids) != meta["n_frames"]
                    ):
                        raise ValueError("Expected contiguous CP2K MD wavefunction frames")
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
                        by_id[frames[0]["wavefunction"]]["kind"],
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
                    if steps:
                        if ids[0] != steps[-1]:
                            raise ValueError("Restart must repeat exactly one boundary step")
                        if any(
                            not np.allclose(v[0], arrays[k][-1][-1], atol=1e-8, rtol=0)
                            for k, v in data.items()
                        ):
                            raise ValueError("Restart time, geometry or cell differs")
                        start = 1
                    for k, v in data.items():
                        arrays[k].append(v[start:])
                    for s in root["sections"]:
                        if s["id"] in {"structure", "trajectory"}:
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
                    "x_wavefunction_frames": index,
                    "x_cp2k_run_type": "MD",
                    "label": f"CP2K MD · {len(steps)} wavefunctions",
                },
            )
            for k, parts in arrays.items():
                builder.add_binary("trajectory", "trajectory", k, np.concatenate(parts), "float64")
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
