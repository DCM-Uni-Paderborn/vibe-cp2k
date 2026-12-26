"""Incremental QVF parsing and random access to per-step orbital sections."""

import hashlib
import io
import json
import math
import sqlite3
from zipfile import ZipFile

import ijson
import numpy as np

BASE = {"structure", "trajectory", "cp2k_results"}


def encoded(obj):
    return json.dumps(obj, allow_nan=False, separators=(",", ":")).encode()


def _item(events):
    builder = ijson.ObjectBuilder()
    builder.event("start_map", None)
    depth = 1
    while depth:
        _, event, v = next(events)
        builder.event(event, v)
        depth += int(event.startswith("start_")) - int(event.startswith("end_"))
    return builder.value


def _index(archive, contiguous):
    db = archive.db
    db.execute(
        "CREATE TABLE link(i INTEGER PRIMARY KEY, step INTEGER, geom TEXT UNIQUE, wf TEXT UNIQUE, data BLOB)"
    )
    db.execute("CREATE TABLE part(id TEXT PRIMARY KEY, frame INTEGER, data BLOB)")
    db.execute("CREATE INDEX frame_parts ON part(frame)")
    if not contiguous:
        db.execute("CREATE TABLE step(i INTEGER PRIMARY KEY, step INTEGER)")
    root = ijson.ObjectBuilder()
    base = []
    first = None
    count = links = 0
    with archive.open("manifest.json") as f:
        events = ijson.parse(f, use_float=True)
        for path, event, val in events:
            if path != "sections.item" or event != "start_map":
                root.event(event, val)
                continue
            section = ijson.ObjectBuilder()
            section.event(event, val)
            for path, event, val in events:
                if path == "sections.item.x_cp2k_steps.item":
                    if first is None:
                        first = val
                    if type(val) is not int or (contiguous and val != first + count):
                        raise ValueError("Expected contiguous CP2K MD frames")
                    if not contiguous:
                        db.execute("INSERT INTO step VALUES (?,?)", (count, val))
                    count += 1
                elif path == "sections.item.x_wavefunction_frames.item":
                    if event != "start_map":
                        raise ValueError("Invalid frame reference")
                    row = _item(events)
                    if type(row["step"]) is not int:
                        raise ValueError("Invalid electronic step")
                    db.execute(
                        "INSERT INTO link VALUES(?,?,?,?,?)",
                        (links, row["step"], row["structure"], row["wavefunction"], encoded(row)),
                    )
                    links += 1
                else:
                    section.event(event, val)
                    if path == "sections.item" and event == "end_map":
                        break
            sec = section.value
            if sec["id"] in BASE:
                # The two unbounded arrays above are now empty.
                base.append(sec)
            else:
                i = sec.get("x_trajectory_frame")
                if type(i) is not int or i < 0:
                    raise ValueError("Unassociated section in restart archive")
                db.execute("INSERT INTO part VALUES (?,?,?)", (sec["id"], i, encoded(sec)))
                for m in sec["members"].values():
                    if not db.execute(
                        "UPDATE entry SET used=1 WHERE name=? AND used=0", (m["path"],)
                    ).rowcount:
                        raise ValueError("Missing or repeated orbital member")
    header = root.value
    header["sections"] = base
    traj = next(s for s in header["sections"] if s["id"] == "trajectory")
    electronic = "x_wavefunction_frames" in traj
    if electronic and not contiguous and "x_cp2k_steps" not in traj:
        # Early electronic trajectories recorded the step on each link only.
        # Keep the separate, stricter restart-join contract unchanged.
        count = traj["members"]["coords"]["shape"][0]
        if (
            type(count) is not int
            or db.execute(
                "SELECT 1 FROM link a JOIN link b ON b.i=a.i+1 WHERE b.step<=a.step LIMIT 1"
            ).fetchone()
        ):
            raise ValueError("Invalid electronic frame sequence")
        db.execute("INSERT INTO step SELECT i,step FROM link")
    mismatch = "l.step!=?+l.i" if contiguous else "l.step!=(SELECT step FROM step WHERE i=l.i)"
    if electronic and (
        not count
        or links != count
        or db.execute(
            "SELECT 1 FROM link l LEFT JOIN part a ON l.geom=a.id AND l.i=a.frame "
            f"LEFT JOIN part b ON l.wf=b.id AND l.i=b.frame WHERE {mismatch} OR a.id IS NULL OR b.id IS NULL LIMIT 1",
            (first,) if contiguous else (),
        ).fetchone()
    ):
        raise ValueError("Incorrect step or missing linked frame section")
    if db.execute("SELECT 1 FROM part WHERE frame>=? LIMIT 1", (links,)).fetchone():
        raise ValueError("Unassociated section in restart archive")
    return header, first, count


def index(archive, *, contiguous=True):
    try:
        return _index(archive, contiguous)
    except (sqlite3.IntegrityError, OverflowError, StopIteration, KeyError, TypeError) as exc:
        raise ValueError("Invalid or duplicate orbital frame reference") from exc


def check_geometry(src, batch, start):
    """Match the orbital basis centers to positions before accepting a segment."""
    for offset, xyz in enumerate(batch["coords"]):
        i = start + offset
        row = src.archive.db.execute(
            "SELECT part.data FROM part JOIN link ON part.id=link.geom WHERE link.i=?", (i,)
        ).fetchone()
        member = json.loads(row[0])["members"]["structure"]
        st = json.loads(src.archive.read(member["path"]))
        atoms = st["atoms"]
        if (
            [a["symbol"] for a in atoms] != src.symbols.tolist()
            or tuple(st.get("pbc", [False] * 3)) != src.pbc
            or not np.allclose([a["position"] for a in atoms], xyz, atol=1e-6, rtol=0)
        ):
            raise ValueError(f"Orbital geometry differs at frame {i + 1}")
        if any(src.pbc):
            cell = batch["lattice"][offset] if "lattice" in batch else src.static
            if not np.allclose(st["lattice_vectors"], cell, atol=1e-7, rtol=0):
                raise ValueError(f"Orbital lattice differs at frame {i + 1}")


def parts(archive, i):
    row = archive.db.execute("SELECT data FROM link WHERE i=?", (i,)).fetchone()
    if not row:
        raise IndexError(i)
    link = json.loads(row[0])
    sections = [
        json.loads(r[0])
        for r in archive.db.execute("SELECT data FROM part WHERE frame=? ORDER BY rowid", (i,))
    ]
    refs = {s["id"]: s for s in sections}
    wf = refs[link["wavefunction"]]
    if (
        wf["kind"] not in ("wavefunction.gto", "wavefunction.bloch")
        or wf.get("structure_ref") != link["structure"]
        or refs[link["structure"]]["kind"] != "structure"
    ):
        raise ValueError("Inconsistent wavefunction link")
    for s in sections:
        if (
            s.get("structure_ref", link["structure"]) != link["structure"]
            or s.get("x_parent", wf["id"]) not in refs
        ):
            raise ValueError("Orbital reference crosses frames")
    return link, sections, wf["kind"]


def copy(archive, section, dest, *, legacy=False):
    """Authenticate input even when discarding a repeated boundary frame."""
    from contextlib import nullcontext

    for member in section["members"].values():
        path = member["path"]
        if (
            not path.startswith(("sections/", "structure/") if legacy else "sections/")
            or ".." in path.split("/")
            or "\\" in path
        ):
            raise ValueError("Invalid orbital member path")
        if member["format"] == "binary":
            nbytes = {"float64": 8, "float32": 4, "int32": 4, "int64": 8, "uint8": 1}[
                member["dtype"]
            ]
            if (
                any(type(n) is not int or n < 0 for n in member["shape"])
                or math.prod(member["shape"]) * nbytes != archive.getinfo(path).file_size
            ):
                raise ValueError("Incorrect orbital member shape")
        elif member["format"] != "json":
            raise ValueError("Unsupported orbital member")
        if dest and path in dest.NameToInfo:
            raise ValueError("Duplicate orbital member")
        digest = hashlib.sha256()
        with (
            archive.open(path) as src,
            dest.open(path, "w", force_zip64=True) if dest else nullcontext() as out,
        ):
            while chunk := src.read(262144):
                digest.update(chunk)
                if out:
                    out.write(chunk)
        if digest.hexdigest() != member["sha256"]:
            raise ValueError(f"Incorrect SHA-256 for {path}")


def append(archive, output, folder, offset, skip, n, kind):
    """Spool the link table and sections independently of ZIP member data."""
    with (folder / "links").open("ab") as links, (folder / "parts").open("ab") as rows:
        for i in range(n):
            link, sections, current = parts(archive, i)
            if current != kind:
                raise ValueError("Wavefunction representations differ")
            if i >= skip:
                if links.tell():
                    links.write(b",")
                links.write(encoded(link))
            for s in sections:
                copy(archive, s, output if i >= skip else None)
                if i >= skip:
                    s["x_trajectory_frame"] = offset + i - skip
                    rows.write(b"," + encoded(s))


class Links:
    """An indexed trajectory link list. Only a selected frame is unpacked."""

    def __init__(self, archive, header, n):
        self.archive = archive
        self.header = header
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if not 0 <= i < self.n:
            raise IndexError(i)
        row = self.archive.db.execute("SELECT data FROM link WHERE i=?", (int(i),)).fetchone()
        return json.loads(row[0])

    def frame(self, sid):
        row = self.archive.db.execute("SELECT frame FROM part WHERE id=?", (sid,)).fetchone()
        return row[0] if row else None

    def reader(self, i):
        from vibeviewer.qvf import QVFReader

        _, sections, _ = parts(self.archive, i)
        buf = io.BytesIO()
        with ZipFile(buf, "w") as out:
            for s in sections:
                copy(self.archive, s, out)
            root = {
                k: self.header[k]
                for k in ("qvf_version", "byte_order", "source", "extensions", "schema_uri")
                if k in self.header
            }
            out.writestr("manifest.json", encoded(root | {"sections": sections}))
        buf.seek(0)
        return QVFReader(buf)
