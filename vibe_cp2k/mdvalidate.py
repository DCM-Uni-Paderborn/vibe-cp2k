"""Audit CP2K QVF trajectories with disk-backed indexes and bounded QVF windows."""

import hashlib
import io
import json
import math
import sqlite3
from contextlib import ExitStack
from copy import deepcopy
from zipfile import BadZipFile, ZipFile

import ijson
import numpy as np

from . import orbital_index
from .archive import validate_archive
from .checkpoint import notify
from .mdjoin import value
from .mdsource import QVFSource
from .orbital_index import encoded
from .zipindex import IndexedZip

STATIC = {"symbols", "pbc", "columns", "element_order", "qm_atoms_1based"}


def _metadata(src, sid, member, block):
    """Partition frame-aligned JSON arrays independently of their order on disk."""
    db = src.archive.db
    header = {}
    seen = set()
    with src.open(member) as stream:
        events = ijson.basic_parse(stream, use_float=True)
        if next(events)[0] != "start_map":
            raise ValueError("Expected trajectory metadata object")
        for event, key in events:
            if event == "end_map":
                break
            if event != "map_key" or key in seen:
                raise ValueError("Duplicate trajectory property")
            seen.add(key)
            event, val = next(events)
            if event != "start_array" or key in STATIC:
                header[key] = value(events, event, val)
                continue
            start = 0
            chunk = []
            for event, val in events:
                if event == "end_array":
                    break
                row = value(events, event, val)
                if key == "step" and type(row) is not int:
                    raise ValueError("Invalid analysis step")
                chunk.append(row)
                if len(chunk) == block or start + len(chunk) == src.n:
                    db.execute("INSERT INTO col VALUES(?,?,?,?)", (sid, start, key, encoded(chunk)))
                    start += len(chunk)
                    chunk.clear()
            if start != src.n or chunk:
                raise ValueError(f"Incorrect number of values in {key}")
        if next(events, None) is not None:
            raise ValueError("Trailing trajectory metadata")
    if sid == "trajectory" and (
        type(header.get("n_frames")) is not int or header["n_frames"] != src.n
    ):
        raise ValueError("Incorrect frame count")
    return header


def _prepare(src, root, stack, budget):
    db = src.archive.db
    db.execute("CREATE TABLE col(sid TEXT,i INTEGER,name TEXT,data BLOB,PRIMARY KEY(sid,i,name))")
    db.execute("UPDATE entry SET used=1 WHERE name='manifest.json'")
    headers, streams = {}, {}
    stride = 0
    for sec in root["sections"]:
        sid = sec["id"]
        for key, m in sec["members"].items():
            path = m["path"]
            if not db.execute("UPDATE entry SET used=1 WHERE name=? AND used=0", (path,)).rowcount:
                raise ValueError("Missing or repeated trajectory member")
            size = src.archive.getinfo(path).file_size
            if m.get("size", size) != size or not m.get("sha256"):
                raise ValueError(f"Missing digest or inconsistent size for {path}")
            if key == "metadata" and m["format"] == "json":
                headers[sid] = m
            elif sid == "structure" and m["format"] == "json":
                continue
            else:
                shape = m["shape"]
                if (
                    m["format"] != "binary"
                    or m["dtype"] not in ("float32", "float64")
                    or not shape
                    or shape[0] != src.n
                    or any(type(i) is not int or i < 1 for i in shape)
                ):
                    raise ValueError(f"Invalid frame data for {path}")
                dt = np.dtype(m["dtype"]).newbyteorder("<")
                width = dt.itemsize * math.prod(shape[1:])
                if width * src.n != size:
                    raise ValueError(f"Unexpected size for {path}")
                stride += width
                streams[path] = stack.enter_context(src.open(m)), width, dt
    if db.execute("SELECT 1 FROM entry WHERE used=0 LIMIT 1").fetchone():
        raise ValueError("Unreferenced file in trajectory")
    block = min(1024, max(1, budget // max(1, stride)))
    if db.execute("SELECT 1 FROM link LIMIT 1").fetchone():
        block = 1
    return streams, {sid: _metadata(src, sid, m, block) for sid, m in headers.items()}, block


def _window(src, root, streams, headers, start, count, previous):
    archive = src.archive
    db = archive.db
    steps = [
        v
        for (v,) in db.execute(
            "SELECT step FROM step WHERE i>=? AND i<? ORDER BY i", (start, start + count)
        )
    ]
    doc = deepcopy(root)
    batch = {}
    buf = io.BytesIO()
    with ZipFile(buf, "w") as out:
        for sec in tuple(doc["sections"]):
            sid = sec["id"]
            if sid == "structure":
                orbital_index.copy(archive, sec, out, legacy=True)
                continue
            if "x_cp2k_steps" in sec:
                sec["x_cp2k_steps"] = steps
            if "x_wavefunction_frames" in sec:
                link, parts, _ = orbital_index.parts(archive, start)
                sec["x_wavefunction_frames"] = [link]
                for part in parts:
                    part["x_trajectory_frame"] = 0
                    orbital_index.copy(archive, part, out)
                    doc["sections"].append(part)
            for key, m in sec["members"].items():
                path = m["path"]
                if key == "metadata":
                    obj = dict(headers[sid])
                    for column, data in db.execute(
                        "SELECT name,data FROM col WHERE sid=? AND i=?", (sid, start)
                    ):
                        obj[column] = json.loads(data)
                    if sid == "trajectory":
                        obj["n_frames"] = count
                    if steps and obj.get("step", steps) != steps:
                        raise ValueError(f"Analysis step mismatch at frame {start + 1}")
                    data = encoded(obj)
                else:
                    f, width, dt = streams[path]
                    data = f.read(count * width)
                    m["shape"][0] = count
                    values = np.frombuffer(data, dt).reshape(m["shape"])
                    if not np.isfinite(values).all():
                        raise ValueError(f"Nonfinite {key} near frame {start + 1}")
                    if sid == "trajectory":
                        batch[key] = values
                    if key == "times" and sec.get("x_cp2k_run_type", "MD") in (
                        "MD",
                        "i-PI",
                        "PINT",
                    ):
                        if (previous is not None and values[0] <= previous) or np.any(
                            np.diff(values) <= 0
                        ):
                            raise ValueError(f"Non-increasing time near frame {start + 1}")
                        previous = values[-1]
                m["sha256"] = hashlib.sha256(data).hexdigest()
                if "size" in m:
                    m["size"] = len(data)
                out.writestr(path, data)
        if len(doc["sections"]) > len(root["sections"]):
            orbital_index.check_geometry(src, batch, start)
        out.writestr("manifest.json", encoded(doc))
    buf.seek(0)
    return previous, validate_archive(buf)


def validate_md(path, *, budget=2**20, progress=None):
    """Check all bytes, frame links and windows. Memory includes one electronic frame."""
    warnings = {}
    try:
        with IndexedZip(path) as archive, ExitStack() as stack:
            root, _, n = orbital_index.index(archive, contiguous=False)
            src = QVFSource(archive)
            sections = {s["id"]: s for s in root["sections"]}
            traj = sections["trajectory"]
            if len(sections) != len(root["sections"]) or (
                ("x_cp2k_steps" in traj or "x_wavefunction_frames" in traj) and n != src.n
            ):
                raise ValueError("Duplicate section or inconsistent step count")
            if archive.db.execute(
                "SELECT 1 FROM step a JOIN step b ON b.i=a.i+1 WHERE b.step<=a.step LIMIT 1"
            ).fetchone():
                raise ValueError("Non-increasing CP2K steps")
            for key in src.members:
                src.layout(key)
            streams, headers, block = _prepare(src, root, stack, budget)
            previous = None
            for start in range(0, src.n, block):
                count = min(block, src.n - start)
                try:
                    previous, findings = _window(
                        src, root, streams, headers, start, count, previous
                    )
                except ValueError as exc:
                    raise ValueError(f"Frames {start + 1}–{start + count}: {exc}") from exc
                for item in findings:
                    warnings.setdefault(item["code"], item)
                notify(progress, "validate", start + count, src.n)
        return {
            "frames": src.n,
            "electronic": "x_wavefunction_frames" in traj,
            "findings": list(warnings.values()),
        }
    except (
        BadZipFile,
        sqlite3.Error,
        ijson.JSONError,
        KeyError,
        IndexError,
        TypeError,
        StopIteration,
        OverflowError,
    ) as exc:
        raise ValueError(f"Invalid CP2K trajectory: {exc}") from exc
