"""Write PINT data as QVF streams with a compact manifest and finite-size checks."""

import hashlib
import io
import json
import math
from copy import deepcopy
from importlib.metadata import version
from zipfile import ZipFile

import numpy as np

from .archive import validate_archive
from .checkpoint import notify
from .core import SYMBOL_TO_Z
from .mdjoin import Sink
from .orbital_index import encoded

INLINE = 1024
WINDOW = 1024 * 1024


def validate(path, progress=None):
    """Check the original manifest and every byte, then validate every frame in windows."""
    from contextlib import ExitStack

    from qvf.validate import run

    with ZipFile(path) as z, ExitStack() as stack:
        if sum(i.file_size for i in z.infolist()) <= WINDOW:
            validate_archive(path)
            return
        report = run(path, level="manifest")
        if not report["ok"]:
            raise ValueError(f"Invalid PINT manifest: {report['findings'][:2]}")
        root = json.loads(z.read("manifest.json"))
        static, streams = {}, {}
        n = root["sections"][1]["members"]["coords"]["shape"][0]
        stride = 0
        for sec in root["sections"]:
            for role, m in sec["members"].items():
                name = m["path"]
                if m["format"] == "json":
                    raw = z.read(name)
                    if hashlib.sha256(raw).hexdigest() != m["sha256"]:
                        raise ValueError("Corrupt PINT metadata")
                    static[name] = raw
                else:
                    width = 8 * math.prod(m["shape"][1:])
                    if (
                        m["shape"][0] != n
                        or m["dtype"] != "float64"
                        or z.getinfo(name).file_size != n * width
                    ):
                        raise ValueError("Inconsistent PINT layout")
                    streams[name] = (
                        stack.enter_context(z.open(name)),
                        width,
                        hashlib.sha256(),
                        m["sha256"],
                    )
                    stride += width
        block = max(1, WINDOW // stride)
        for start in range(0, n, block):
            count = min(n - start, block)
            part = deepcopy(root)
            bio = io.BytesIO()
            with ZipFile(bio, "w") as out:
                for sec in part["sections"]:
                    if "x_cp2k_steps" in sec:
                        sec["x_cp2k_steps"] = sec["x_cp2k_steps"][start : start + count]
                    for role, m in sec["members"].items():
                        name = m["path"]
                        if name in streams:
                            f, width, h, _ = streams[name]
                            raw = f.read(width * count)
                            if (
                                len(raw) != width * count
                                or not np.isfinite(np.frombuffer(raw, "<f8")).all()
                            ):
                                raise ValueError("Invalid PINT binary data")
                            h.update(raw)
                            m["shape"][0] = count
                        else:
                            raw = static[name]
                            if role == "metadata":
                                meta = json.loads(raw)
                                if sec["id"] == "trajectory":
                                    meta["n_frames"] = count
                                for key, seq in meta.items():
                                    if (
                                        isinstance(seq, list)
                                        and key not in ("symbols", "pbc", "columns")
                                        and len(seq) == n
                                    ):
                                        meta[key] = seq[start : start + count]
                                raw = encoded(meta)
                        m["sha256"] = hashlib.sha256(raw).hexdigest()
                        out.writestr(name, raw)
                out.writestr("manifest.json", encoded(part))
            bio.seek(0)
            with bio:
                validate_archive(bio)
            notify(progress, "Validate " + path.name, start + count, n)
        if any(f.read(1) or h.hexdigest() != expected for f, _, h, expected in streams.values()):
            raise ValueError("Incorrect PINT binary checksum")


def write(path, work, layout, kind, n, progress):
    """Use one binary time series table for long runs, preserving short-run JSON."""
    from vibeviewer.qvf_writer import structure_payload

    beads, symbols, pbc, columns = (layout[k] for k in ("beads", "symbols", "pbc", "columns"))
    na = len(symbols)
    rings = kind == "rings"
    bead = kind.startswith("bead")
    xyz = work / kind
    if rings:
        symbols = symbols * beads

    def last(file, rows):
        with file.open("rb") as f:
            f.seek(-rows * 24, 2)
            return np.frombuffer(f.read(rows * 24), "<f8").reshape(rows, 3)

    atoms = [
        {"symbol": s, "atomic_number": SYMBOL_TO_Z[s], "position": row.tolist()}
        for s, row in zip(symbols, last(xyz, len(symbols)), strict=True)
    ]
    structure = structure_payload(atoms, pbc, last(work / "lattice", 3) if any(pbc) else None)
    method = layout.get("method", "PINT")
    root = {
        "qvf_version": 1,
        "byte_order": "little",
        "source": {
            "program": "vibe-cp2k",
            "version": version("vibe-cp2k"),
            "calculation": "i-PI PIMD" if method == "i-PI" else "CP2K path integral MD",
        },
        "sections": [],
        "viewer_defaults": {"auto_open": ["trajectory"]},
        "extensions": {"x_cp2k": {"version": "1.0", "critical": False}},
    }
    report = {"method": method, "beads": beads, "representation": kind, "columns": columns}
    traj = {"symbols": symbols, "n_frames": n, "kind": "md", "pbc": pbc}
    label = "Ring polymers · replica links" if rings else "PINT " + kind
    if method == "i-PI":
        label = "i-PI rings"
    extra = {"label": label, "structure_ref": "structure", "x_cp2k_run_type": method}
    energy = work / (kind + "-energy" if bead else "energy")
    if n <= INLINE and n * (len(columns) + na) * 8 <= WINDOW:
        table = np.fromfile(work / "values", "<f8").reshape(n, -1)
        for j, key in enumerate(columns):
            report[key] = table[:, j].tolist()
        report["step"] = [int(v) for v in report["step"]]
        extra["x_cp2k_steps"] = report["step"]
        report["gyration_A"] = np.fromfile(work / "gyration", "<f8").reshape(n, na).tolist()
        traj["energies"] = np.fromfile(energy, "<f8").tolist()

    with ZipFile(path, "x") as z:

        def section(sid, tag, **options):
            spec = dict(id=sid, kind=tag, members={}, **options)
            root["sections"].append(spec)

            def add(name, data, *shape):
                binary = bool(shape)
                key = f"sections/{sid}/{name}." + ("bin" if binary else "json")
                with z.open(key, "w", force_zip64=True) as f:
                    out = Sink(f)
                    if binary:
                        if data.stat().st_size != 8 * math.prod(shape):
                            raise ValueError("Incomplete PINT output")
                        with data.open("rb") as src:
                            while chunk := src.read(1048576):
                                out.write(chunk)
                                notify(progress, "Write " + name, src.tell(), data.stat().st_size)
                    else:
                        out.write(encoded(data))
                m = {
                    "path": key,
                    "format": "binary" if binary else "json",
                    "sha256": out.digest.hexdigest(),
                }
                if binary:
                    m.update(shape=shape, dtype="float64")
                spec["members"][name] = m

            return add

        s = section("structure", "structure")
        s("structure", structure)
        if rings and beads > 1:
            s(
                "bonds",
                {
                    "pairs": [
                        {"i": b * na + k, "j": ((b + 1) % beads) * na + k, "order": 1}
                        for b in range(beads if beads > 2 else 1)
                        for k in range(na)
                    ]
                },
            )
        t = section("trajectory", "trajectory", **extra)
        t("metadata", traj)
        t("coords", xyz, n, len(symbols), 3)
        if any(pbc):
            t("lattice", work / "lattice", n, 3, 3)
        if "time_fs" in columns:
            t("times", work / "times", n)
        r = section(
            "cp2k_results",
            "x_cp2k.analysis",
            critical=False,
            structure_ref="structure",
            label="CP2K observables",
        )
        r("metadata", report)
        r("x_pint_values", work / "values", n, len(columns))
        r("x_pint_gyration", work / "gyration", n, na)
        r("x_pint_energy", energy, n)
        z.writestr("manifest.json", encoded(root))
    validate(path, progress)
