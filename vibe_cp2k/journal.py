"""Atomic integration steps and bounded-memory QVF assembly."""

import hashlib
import json
import sqlite3
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from .core import SYMBOL_TO_Z
from .coupling import BOHR
from .qvf_output import encoded


class Journal:
    def __init__(self, path, key):
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA cache_size=-4096")
        self.db.execute("CREATE TABLE IF NOT EXISTS job (id INTEGER PRIMARY KEY, digest TEXT)")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS frames (i INTEGER PRIMARY KEY,t REAL,e REAL,k REAL,vol REAL,x BLOB,v BLOB,f BLOB,cell BLOB,part TEXT,calls INT)"
        )
        self.db.execute("INSERT OR IGNORE INTO job VALUES (1,?)", (key,))
        self.db.commit()
        if self.db.execute("SELECT digest FROM job").fetchone()[0] != key:
            raise ValueError("Coupled trajectory inputs changed")

    def latest(self, n):
        row = self.db.execute(
            "SELECT i,x,v,f,cell,calls FROM frames ORDER BY i DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        return (
            row[0],
            *(
                np.frombuffer(b, "<f8").reshape(size, 3).copy()
                for b, size in zip(row[1:5], (n, n, n, 3), strict=True)
            ),
            row[5],
        )

    def append(self, i, t, e, k, x, v, f, cell, part, calls):
        buf = [np.ascontiguousarray(a, dtype="<f8").tobytes() for a in (x, v, f, cell)]
        if not np.isfinite([t, e, k]).all() or not all(
            np.isfinite(a).all() for a in (x, v, f, cell)
        ):
            raise ValueError("Nonfinite integration step")
        with self.db:
            self.db.execute(
                "INSERT INTO frames VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (i, t, e, k, float(np.linalg.det(cell)), *buf, encoded(part).decode(), calls),
            )

    def publish(self, dest, symbols, pbc, static):
        from vibeviewer.qvf_writer import structure_payload

        count = self.db.execute("SELECT count(*) FROM frames").fetchone()[0]
        n = len(symbols)
        first, box = self.db.execute("SELECT x,cell FROM frames ORDER BY i LIMIT 1").fetchone()
        atoms = [
            {"symbol": s, "atomic_number": SYMBOL_TO_Z[s], "position": r.tolist()}
            for s, r in zip(symbols, np.frombuffer(first, "<f8").reshape(n, 3), strict=True)
        ]
        structure = structure_payload(atoms, pbc, np.frombuffer(box, "<f8").reshape(3, 3).tolist())
        cols = {
            "step": "i",
            "time_fs": "t",
            "potential_Ha": "e",
            "kinetic_Ha": "k",
            "volume_A3": "vol",
        }
        if static.get("cell_relaxation") or static["method"] == "Dynamic MIXED":
            cols["coupling"] = "part"
        elif static["method"] == "Adaptive QM/MM":
            cols["partitions"] = "part"

        def column(k):
            # All column names come from the fixed lists above and below.
            for (row,) in self.db.execute("SELECT " + k + " FROM frames ORDER BY i"):
                yield row

        def meta(info, columns):
            yield encoded(info)[:-1]
            for key, col in columns.items():
                yield b"," + encoded(key) + b":["
                for i, item in enumerate(column(col)):
                    yield (b"," if i else b"") + (item.encode() if col == "part" else encoded(item))
                yield b"]"
            yield b"}"

        def binary(col):
            for value in column(col):
                if col == "f":
                    yield (np.frombuffer(value, "<f8") * BOHR).astype("<f8").tobytes()
                elif col == "t":
                    yield np.asarray(value, "<f8").tobytes()
                else:
                    yield value

        def section(key, kind, **extra):
            entry = {"id": key, "kind": kind, "members": {}, **extra}
            sections.append(entry)

            def add(name, chunks, shape=None):
                path = f"sections/{key}/{name}." + ("bin" if shape else "json")
                h = hashlib.sha256()
                with z.open(path, "w", force_zip64=True) as f:
                    for chunk in chunks:
                        h.update(chunk)
                        f.write(chunk)
                m = {"path": path, "format": "binary" if shape else "json", "sha256": h.hexdigest()}
                if shape:
                    m.update(dtype="float64", shape=shape)
                entry["members"][name] = m

            return add

        sections = []
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            archive = Path(tmp) / "trajectory.qvf"
            with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
                section("structure", "structure")("structure", [encoded(structure)])
                traj = section(
                    "trajectory", "trajectory", structure_ref="structure", label=static["method"]
                )
                traj(
                    "metadata",
                    meta({"symbols": symbols, "n_frames": count, "pbc": pbc}, {"energies": "e"}),
                )
                traj("coords", binary("x"), [count, n, 3])
                traj("times", binary("t"), [count])
                if any(pbc):
                    traj("lattice", binary("cell"), [count, 3, 3])
                obs = section(
                    "cp2k_results",
                    "x_cp2k.analysis",
                    critical=False,
                    structure_ref="structure",
                    label="CP2K observables",
                )
                obs("metadata", meta(static, cols))
                obs("x_velocities_A_fs", binary("v"), [count, n, 3])
                obs("x_forces_Ha_bohr", binary("f"), [count, n, 3])
                z.writestr(
                    "manifest.json",
                    encoded(
                        {
                            "qvf_version": 1,
                            "source": {
                                "program": "vibe-cp2k",
                                "version": "1.6.0",
                                "calculation": "Coupled dynamics",
                            },
                            "extensions": {"x_cp2k": {"critical": False, "version": "1.0"}},
                            "sections": sections,
                        }
                    ),
                )
            if not dest.exists():
                dest.hardlink_to(archive)
            else:
                from .qvf_output import digest

                if digest(dest) != digest(archive):
                    with zipfile.ZipFile(dest) as a, zipfile.ZipFile(archive) as b:
                        if a.testzip() or a.read("manifest.json") != b.read("manifest.json"):
                            raise ValueError("Different trajectory already present")
        if count <= 256:
            return json.loads(b"".join(meta(static, cols)))
        return {**static, "frames": count, "archive": dest.name}
