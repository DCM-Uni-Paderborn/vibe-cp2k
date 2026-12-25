"""Combine CP2K MD segments without materialising a frame history."""

import hashlib
import json
import shutil
import sqlite3
import tempfile
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4
from zipfile import ZIP_DEFLATED, BadZipFile

import ijson
import numpy as np

from . import orbital_index
from .dynamics import array, cell_metrics
from .mdsource import VECTORS, Checked, QVFSource
from .orbital_index import encoded
from .zipindex import IndexedZip

TRAJ = "trajectory"
REPORT = "cp2k_results"


def header(archive):
    """Keep the small header, reducing the step list to a checked range."""
    root, first, count = orbital_index.index(archive)
    sections = {s["id"]: s for s in root["sections"]}
    kinds = {"structure": "structure", TRAJ: TRAJ, REPORT: "x_cp2k.analysis"}
    if len(sections) != len(root["sections"]) or any(
        key not in kinds or sec["kind"] != kinds[key] for key, sec in sections.items()
    ):
        raise ValueError("Unexpected or duplicate MD section")
    traj = sections[TRAJ]
    if (
        traj.get("x_cp2k_run_type") != "MD"
        or count < 2
        or "x_cp2k_steps" not in traj
        or traj.get("structure_ref") != "structure"
    ):
        raise ValueError("Expected contiguous CP2K MD frames")
    names = {"manifest.json"}
    for key, sec in sections.items():
        required = {
            "structure": {"structure"},
            TRAJ: {"metadata", "coords", "times"},
            REPORT: {"metadata"},
        }[key]
        optional = {"structure": set(), TRAJ: {"lattice"}, REPORT: set(VECTORS.values())}[key]
        if not required <= sec["members"].keys() <= required | optional:
            raise ValueError("Unsupported or incomplete MD members")
        for role, m in sec["members"].items():
            name = m["path"]
            if (
                not name.startswith("sections/")
                or ".." in name.split("/")
                or "\\" in name
                or name in names
                or not m.get("sha256")
                or role in ("metadata", "structure")
                and m["format"] != "json"
            ):
                raise ValueError("Invalid or duplicate restart member")
            names.add(name)
    for name in names:
        if not archive.db.execute(
            "UPDATE entry SET used=1 WHERE name=? AND used=0", (name,)
        ).rowcount:
            raise ValueError("Missing or repeated MD member")
    if archive.db.execute("SELECT 1 FROM entry WHERE used=0 LIMIT 1").fetchone():
        raise ValueError("Join original MD archives before editing")
    return root, sections, first, count


def value(events, event, v):
    if event not in ("start_array", "start_map"):
        return v
    builder = ijson.ObjectBuilder()
    builder.event(event, v)
    depth = 1
    while depth:
        event, v = next(events)
        builder.event(event, v)
        depth += int(event.startswith("start_")) - int(event.startswith("end_"))
    return builder.value


def column(events, file, key, first, n, skip):
    """Append JSON rows to a per-column spool, keeping at most one chunk."""
    count = 0
    chunk = []
    initial = last = None
    for event, v in events:
        if event == "end_array":
            break
        row = value(events, event, v)
        if key == "step" and (type(row) is not int or row != first + count):
            raise ValueError("Analysis and MD steps disagree")
        if key == "energies" and type(row) not in (int, float):
            raise ValueError("Missing or invalid MD energy")
        if count == 0:
            initial = row
        last = row
        if count >= skip:
            chunk.append(row)
        count += 1
        if len(chunk) == 1024:
            if file.tell():
                file.write(b",")
            file.write(encoded(chunk)[1:-1])
            chunk.clear()
    if count != n:
        raise ValueError(f"Incorrect number of values in {key}")
    if chunk:
        if file.tell():
            file.write(b",")
        file.write(encoded(chunk)[1:-1])
    return initial, last


def metadata(src, section, directory, columns, first, skip):
    static = {}
    seen = set()
    ends = {}
    with src.open(src.sections[section]["metadata"]) as stream:
        events = ijson.basic_parse(stream, use_float=True)
        if next(events)[0] != "start_map":
            raise ValueError("Expected MD metadata")
        for event, key in events:
            if event == "end_map":
                break
            if event != "map_key" or key in seen:
                raise ValueError("Invalid or duplicate MD property")
            seen.add(key)
            event, v = next(events)
            if event == "start_array" and key not in (
                "symbols",
                "pbc",
                "element_order",
                "qm_atoms_1based",
            ):
                dest = columns.setdefault(key, directory / f"{section}-{len(columns)}")
                with dest.open("ab") as out:
                    ends[key] = column(events, out, key, first, src.n, skip)
            else:
                static[key] = value(events, event, v)
        if next(events, None) is not None:
            raise ValueError("Unexpected trailing metadata")
    if section == TRAJ:
        if static.pop("n_frames") != src.n or static.get("kind") != "md" or "energies" not in ends:
            raise ValueError("Inconsistent MD metadata")
    elif "step" not in ends:
        raise ValueError("Missing analysis steps")
    return static, ends


def endpoints(src):
    """Read and authenticate every member. Keep only the two boundary frames."""
    start = end = None
    if src.static is not None:
        cell_metrics(src.static[None])
    block = min(256, max(2, 65536 // len(src.symbols)))
    offset = 0
    for batch in src.batches(list(src.members), 0, src.n, block):
        if "orbitals" in src.flags:
            orbital_index.check_geometry(src, batch, offset)
        offset += len(batch["coords"])
        times = batch["times"]
        if np.any(np.diff(times) <= 0) or (end and times[0] <= end["times"]):
            raise ValueError("Expected increasing MD times")
        if "lattice" in batch:
            cell_metrics(batch["lattice"])
        if start is None:
            start = {k: a[0].copy() for k, a in batch.items()}
            dt = times[1] - times[0]
        end = {k: a[-1].copy() for k, a in batch.items()}
    return start, end, dt


def boundary(previous, first, traj, start, dt):
    from .restarts import checkpoint_key

    if previous is None:
        return 0
    step, end = previous
    if first == step + 1:
        expected = checkpoint_key(
            step, end["times"], end["energy"], end["coords"], end.get("lattice")
        )
        if traj.get("x_cp2k_previous") != expected:
            raise ValueError("Unverified restart geometry, time, energy or cell")
        delta = start["times"] - end["times"]
        if delta <= 0 or abs(delta - dt) > 1.1e-3:
            raise ValueError("Inconsistent MD sampling across restart")
        return 0
    if first != step:
        raise ValueError("Restart must repeat exactly one boundary step")
    if any(not np.allclose(v, end[k], atol=1e-8, rtol=0) for k, v in start.items()):
        raise ValueError("Restart time, geometry, vectors or cell differs")
    return 1


def prepare(sources, folder, columns, output):
    previous = signature = None
    total = 0
    with (folder / "plan").open("xb") as plan:
        for path in sources:
            with IndexedZip(path, scratch=folder) as archive:
                root, sections, first, n = header(archive)
                src = QVFSource(archive)
                if src.n != n:
                    raise ValueError("Incorrect step count")
                with src.open(src.sections["structure"]["structure"]) as f:
                    structure = json.loads(f.read(-1))
                if array([a["position"] for a in structure["atoms"]]).shape != (
                    len(src.symbols),
                    3,
                ):
                    raise ValueError("Invalid structure")
                traj = sections[TRAJ]
                kind = (
                    orbital_index.parts(archive, 0)[2] if "x_wavefunction_frames" in traj else None
                )
                layout = (
                    kind,
                    src.symbols.tolist(),
                    src.pbc,
                    {k: v["dtype"] for k, v in src.members.items()},
                    root.get("extensions"),
                    src.static.tolist() if src.static is not None else None,
                )
                if previous is None:
                    base, predecessor, model = first, traj.get("x_cp2k_previous"), layout
                elif layout != model:
                    raise ValueError("Restart atoms, cells or member layouts differ")
                start, end, dt = endpoints(src)
                skip = boundary(previous, first, traj, start, dt)
                if kind:
                    if previous is not None and not skip:
                        raise ValueError("Electronic segments must share one boundary frame")
                    orbital_index.append(archive, output, folder, total, skip, n, kind)
                static, fields = {}, {}
                for section in (TRAJ, REPORT):
                    if section in sections:
                        static[section], edges = metadata(
                            src, section, folder, columns.setdefault(section, {}), first, skip
                        )
                        fields[section] = set(edges)
                        if section == TRAJ:
                            initial, end["energy"] = edges["energies"]
                            if skip and abs(initial - previous[1]["energy"]) > 1e-8:
                                raise ValueError("Restart energy differs")
                if previous is not None and signature != (static, fields):
                    raise ValueError("Restart model or saved observables differ")
                signature = static, fields
                previous = first + n - 1, end
                total += n - skip
                plan.write(encoded([str(path), skip, src.members]) + b"\n")
    traj.pop("x_cp2k_previous", None)
    if predecessor:
        traj["x_cp2k_previous"] = predecessor
    traj["label"] = f"CP2K MD · {total} " + ("wavefunctions" if kind else "frames")
    static[TRAJ]["n_frames"] = total
    root["metadata"] = {
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "uuid": str(uuid4()),
    }
    root["source"] = {
        "program": "vibe-cp2k",
        "version": version("vibe-cp2k"),
        "calculation": "CP2K MD restart series",
    }
    return root, sections, structure, static, range(base, base + total)


class Sink:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()

    def write(self, data):
        self.digest.update(data)
        return self.stream.write(data)


def binary(folder, out, role):
    # Reopen one segment at a time. Recheck the hashes on this second pass
    # so even inputs changed during assembly cannot contaminate the output.
    with (folder / "plan").open("rb") as plan:
        for row in plan:
            path, skip, members = json.loads(row)
            m = members[role]
            with IndexedZip(path, scratch=folder) as src, src.open(m["path"]) as data:
                checked = Checked(data, m)
                if skip:
                    stride = src.getinfo(m["path"]).file_size // m["shape"][0]
                    if len(checked.read(stride)) != stride:
                        raise ValueError("Truncated shared frame")
                while chunk := checked.read(262144):
                    out.write(chunk)
                checked.finish()


def write_metadata(out, static, columns):
    out.write(encoded(static)[:-1])
    comma = bool(static)
    for key, path in columns.items():
        out.write((b"," if comma else b"") + encoded(key) + b":[")
        with path.open("rb") as f:
            shutil.copyfileobj(f, out)
        out.write(b"]")
        comma = True
    out.write(b"}")


def write_archive(z, folder, root, sections, structure, static, steps, columns):
    for key, sec in sections.items():
        for name, m in sec["members"].items():
            if m["path"] in z.NameToInfo:
                raise ValueError("Duplicate trajectory member")
            with z.open(m["path"], "w", force_zip64=True) as f:
                out = Sink(f)
                if key == "structure":
                    out.write(encoded(structure))
                elif name == "metadata":
                    write_metadata(out, static[key], columns[key])
                else:
                    role = next((k for k, v in VECTORS.items() if v == name), name)
                    binary(folder, out, role)
                    m["shape"][0] = len(steps)
                m["sha256"] = out.digest.hexdigest()
    with z.open("manifest.json", "w", force_zip64=True) as f:
        root.pop("sections")
        f.write(encoded(root)[:-1] + b',"sections":[')
        for i, (key, sec) in enumerate(sections.items()):
            if i:
                f.write(b",")
            if key != TRAJ:
                f.write(encoded(sec))
                continue
            sec.pop("x_cp2k_steps")
            if "x_wavefunction_frames" in sec:
                sec.pop("x_wavefunction_frames")
                f.write(encoded(sec)[:-1] + b',"x_wavefunction_frames":[')
                with (folder / "links").open("rb") as links:
                    shutil.copyfileobj(links, f)
                f.write(b'],"x_cp2k_steps":[')
            else:
                f.write(encoded(sec)[:-1] + b',"x_cp2k_steps":[')
            for j in range(0, len(steps), 4096):
                if j:
                    f.write(b",")
                f.write(encoded(list(steps[j : j + 4096]))[1:-1])
            f.write(b"]}")
        if (folder / "parts").exists():
            with (folder / "parts").open("rb") as rows:
                shutil.copyfileobj(rows, f)
        f.write(b"]}")


def join_md(sources, output):
    try:
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            folder = Path(tmp)
            dest = folder / "joined.qvf"
            columns = {}
            with IndexedZip(
                dest, "x", scratch=folder, compression=ZIP_DEFLATED, compresslevel=2
            ) as z:
                root, sections, structure, static, steps = prepare(sources, folder, columns, z)
                write_archive(z, folder, root, sections, structure, static, steps, columns)
            with IndexedZip(dest, scratch=folder) as z:
                _, _, first, n = header(z)
                src = QVFSource(z)
                if first != steps.start or n != src.n or n != len(steps):
                    raise ValueError("Incorrect merged step range")
                if "orbitals" in src.flags:
                    for i in range(n):
                        _, parts, _ = orbital_index.parts(z, i)
                        for section in parts:
                            orbital_index.copy(z, section, None)
                for name in src.members:
                    src.layout(name)
                    with src.open(src.members[name]):
                        pass
                if REPORT in src.sections:
                    with src.open(src.sections[REPORT]["metadata"]):
                        pass
            output.hardlink_to(dest)
            return len(steps)
    except (
        BadZipFile,
        sqlite3.Error,
        ijson.JSONError,
        KeyError,
        IndexError,
        TypeError,
        StopIteration,
    ) as exc:
        raise ValueError(f"Invalid MD segment: {exc}") from exc
