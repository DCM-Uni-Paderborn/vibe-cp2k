"""Cross-check path integral bead files against CP2K's centroid and gyration."""

import re
import tempfile
from contextlib import ExitStack, closing
from itertools import zip_longest
from pathlib import Path

import numpy as np

from .checkpoint import checkpoint, notify, resume, workspace
from .dynamics import cell_metrics, image
from .pint_archive import write
from .xmol import _numbers, _xyz_frames, cells


def normal_modes(delta):
    n = len(delta)
    powers = (np.abs(np.fft.rfft(delta, axis=0) / n) ** 2).sum(axis=-1)
    powers[1 : (n + 1) // 2] *= 2
    if not np.allclose(
        powers.sum(axis=0),
        np.mean((delta**2).sum(axis=-1), axis=0),
        rtol=1.0e-10,
        atol=1.0e-14,
    ):
        raise ValueError("PINT normal modes do not recover the variance")
    return np.sqrt(powers.mean(axis=1))


FIELDS = {
    "energy": [
        "kinetic_Ha",
        "virial_kinetic_Ha",
        "temperature_K",
        "potential_Ha",
        "conserved_Ha",
        "cpu_s",
    ],
    "action": ["link_action_au", "potential_action_au"],
}


def _table(path, width):
    with path.open() as f:
        for line in f:
            if row := line.split("#", 1)[0].strip():
                yield _numbers(row, width)


def _box(log):
    vectors = {}
    with log.open(errors="replace") as f:
        for line in f:
            if m := re.search(
                r"CELL\| Vector ([abc]) \[angstrom\]:\s+([^|]+)\|.\|\s*=\s*(\S+)", line
            ):
                v = np.array(_numbers(m[2], 3))
                vectors[m[1]] = v * float(m[3]) / np.linalg.norm(v) if np.linalg.norm(v) > 0 else v
            if m := re.search(r"CELL\| Periodicity\s+(\S+)", line):
                axes = m[1].upper()
                if axes == "NONE":
                    break
                if not set(axes) <= set("XYZ") or len(vectors) != 3:
                    raise ValueError("Incomplete PINT periodic cell")
                a = np.stack([vectors[k] for k in "abc"])
                cell_metrics(a[None])
                return [k in axes for k in "XYZ"], a
    return [False] * 3, None


def _spool(work, files, extras, pbc, static, block, progress):
    beads = len(files) - 1
    initial = _xyz_frames(files[0])
    with closing(initial):
        row = next(initial, None)
        if not row:
            raise ValueError("Empty PINT trajectory")
        names = row[3]
    fields = ["step"]
    if row[1] is not None or any(k in extras for k in FIELDS) or "cell" in extras:
        fields.append("time_fs")
    for k, labels in FIELDS.items():
        if k in extras:
            fields += labels
    if "energy" in extras:
        fields.append("virial_total_Ha")
    fields += ["mean_gyration_A", *(f"mode_{j}_rms_A" for j in range(1, beads // 2 + 1))]
    layout = {"beads": beads, "symbols": names, "pbc": pbc, "columns": fields}
    keys = ["centroid", "rings", "gyration", "values", "energy"]
    if "time_fs" in fields:
        keys.append("times")
    if any(pbc):
        keys.append("lattice")
    for j in range(beads):
        keys.extend([f"bead{j + 1}", f"bead{j + 1}-energy"])
    start, hashes = resume(work, keys)
    count = 0
    notify(progress, "Resume PINT" if start else "Read PINT", start)
    with ExitStack() as stack:
        writers = {
            key: stack.enter_context((work / key).open("ab" if start else "wb")) for key in keys
        }

        def put(key, data):
            buf = np.ascontiguousarray(data, dtype="<f8")
            if not np.isfinite(buf).all():
                raise ValueError(f"Nonfinite {key} value")
            raw = memoryview(buf).cast("B")
            writers[key].write(raw)
            hashes[key].update(raw)

        streams = [_xyz_frames(p) for p in files]
        for k, path in extras.items():
            if k == "cell":
                streams.append(cells(path))
            else:
                streams.append(_table(path, len(names) if k == "gyr" else len(FIELDS[k]) + 2))
        for stream in streams:
            stack.callback(stream.close)
        prev = -1
        prev_time = None
        for rows in zip_longest(*streams):
            if any(r is None for r in rows):
                raise ValueError("PINT histories differ in length")
            step, t, e, atoms, origin, _ = rows[0]
            group = rows[1 : beads + 1]
            if (
                step <= prev
                or step > 2**53
                or atoms != names
                or any(b[0] != step or b[1] != t or b[3] != atoms for b in group)
            ):
                raise ValueError("PINT step or atom order mismatch")
            prev = step
            data = {"step": step}
            cell = static
            ref = None
            for key, extra in zip(extras, rows[beads + 1 :], strict=True):
                if key == "gyr":
                    ref = extra
                    continue
                if extra[0] != step or (t is not None and abs(t - extra[1]) > 5e-4):
                    raise ValueError(f"PINT {key} steps or times disagree")
                t = extra[1]
                if key == "cell":
                    cell = extra[2]
                else:
                    data.update(zip(FIELDS[key], extra[2:], strict=True))
            if (t is None) != ("time_fs" not in fields) or (
                prev_time is not None and t <= prev_time
            ):
                raise ValueError("Inconsistent PINT time axis")
            prev_time = t
            count += 1
            if count <= start:
                continue
            delta = np.stack([b[4] for b in group]) - origin
            if cell is not None:
                cell_metrics(cell[None])
                delta = image(delta, cell, np.array(pbc, bool))
                put("lattice", cell)
            if np.max(abs(delta.mean(axis=0))) > 1e-6:
                raise ValueError(f"PINT centroid differs from bead average at step {step}")
            radii = np.sqrt(np.mean(np.sum(delta**2, axis=-1), axis=0))
            if ref is not None and not np.allclose(ref, radii, atol=1e-6, rtol=0):
                raise ValueError("Beads disagree with CP2K gyration radii")
            data["mean_gyration_A"] = radii.mean()
            for j, value in enumerate(normal_modes(delta)[1:], 1):
                data[f"mode_{j}_rms_A"] = value
            if "energy" in extras:
                data["virial_total_Ha"] = data["virial_kinetic_Ha"] + data["potential_Ha"]
            if t is not None:
                data["time_fs"] = t
                put("times", t)
            put("values", [data[k] for k in fields])
            put("gyration", radii)
            put("centroid", origin)
            put("energy", e)
            put("rings", origin + delta)
            for j, b in enumerate(group, 1):
                put(f"bead{j}", b[4])
                put(f"bead{j}-energy", b[2])
            if count % block == 0:
                checkpoint(work, count, writers, hashes)
                notify(progress, "Read PINT", count)
        if count < start or count < 2:
            raise ValueError("Incomplete PINT trajectory")
        checkpoint(work, count, writers, hashes)
        notify(progress, "Read PINT", count, count)
    return layout, count


def polymer(log, project, body, *, block=128, progress=None):
    """Align the centroid, bead files and optional CP2K diagnostic histories."""
    import os

    if (
        type(block) != int
        or block < 1
        or not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", project)
    ):
        raise ValueError("Invalid PINT block size or project")
    folder = log.parent
    section = re.search(r"(?ims)^\s*&PINT\b(.*?)^\s*&END\b", body)
    beads = re.search(r"(?im)^\s*P\s+(\d+)\b", section[1]) if section else None
    if not beads:
        return []
    n = int(beads[1])
    pbc, static = _box(log)
    published = []

    def bead_file(name):
        hits = [
            p
            for suffix in ("", ".gz", ".bz2")
            if (p := folder / (name + suffix)).is_file() and not p.is_symlink()
        ]
        if len(hits) != 1:
            raise ValueError(f"Incomplete PINT bead set or multiple copies of {name}")
        return hits[0]

    for xyz in folder.glob(project + "-centroid-pos-*.xyz*"):
        m = re.fullmatch(re.escape(project) + r"-centroid-pos-(\d+)\.xyz(?:\.gz|\.bz2)?", xyz.name)
        if not m or xyz.is_symlink():
            continue
        run = m[1]
        if not n or n > sum(1 for _ in folder.glob(f"{project}-pos-*-{run}.xyz*")):
            raise ValueError("Incomplete PINT bead set")
        files = [bead_file(f"{project}-centroid-pos-{run}.xyz")] + [
            bead_file(f"{project}-pos-{j + 1}-{run}.xyz") for j in range(n)
        ]
        targets = {
            "centroid": folder / f"{project}-centroid-pos-{run}.qvf",
            "rings": folder / f"{project}-rings-{run}.qvf",
        }
        targets.update(
            {f"bead{j}": folder / f"{project}-pos-{j}-{run}.qvf" for j in range(1, n + 1)}
        )
        pending = {k: p for k, p in targets.items() if not os.path.lexists(p)}
        if not pending:
            continue
        extras = {}
        for key in (*FIELDS, "gyr"):
            suffix = "centroid-gyr" if key == "gyr" else key
            path = folder / f"{project}-{suffix}-{run}.dat"
            if path.is_file() and not path.is_symlink():
                extras[key] = path
        if any(pbc):
            for prefix in (project + "-centroid", project):
                hist = folder / f"{prefix}-{run}.cell"
                if hist.is_file() and not hist.is_symlink():
                    extras["cell"] = hist
                    break
        with workspace(
            "pint", [log, *files, *extras.values()], {"n": n, "extras": list(extras)}, progress
        ) as (work, unchanged):
            layout, count = _spool(work, files, extras, pbc, static, block, progress)
            unchanged()
            with tempfile.TemporaryDirectory(dir=folder, prefix=".pint-") as tmp:
                for kind, dest in pending.items():
                    write(Path(tmp) / dest.name, work, layout, kind, count, progress)
                unchanged()
                for kind, dest in pending.items():
                    dest.hardlink_to(Path(tmp) / dest.name)
                    if kind == "centroid":
                        published.append(dest)
            import json

            journal = work / "checkpoint.json"
            for name in json.loads(journal.read_text())["files"]:
                if Path(name).name == name:
                    (work / name).unlink()
            journal.unlink()
    return published
