"""Read only complete log records and stage independent vq restarts."""

import math
import re
import shutil
import tempfile
from pathlib import Path


def tail(path, limit=262144):
    if not path.is_file() or path.is_symlink():
        return ""
    with path.open("rb") as f:
        start = max(0, f.seek(0, 2) - limit)
        f.seek(start)
        if start:
            f.readline()
        return f.read().rpartition(b"\n")[0].decode(errors="replace")


def newest(folder, pattern):
    candidates = [f for f in folder.glob(pattern) if f.is_file() and not f.is_symlink()]
    return max(candidates, key=lambda f: f.stat().st_mtime_ns, default=None)


def last_data(path, n):
    if path:
        for line in reversed(tail(path).splitlines()):
            if line.startswith("#"):
                continue
            try:
                row = [float(x) for x in line.split()]
            except ValueError:
                continue
            if len(row) >= n and all(map(math.isfinite, row)):
                return row


def snapshot(folder):
    log = folder / "calculation.out"
    if not log.exists() and not log.is_symlink() and not (folder / "calculation.inp").exists():
        log = folder / "cp2k.out"
    text = tail(log) if not log.is_symlink() else ""
    rows = []
    inside = False
    for line in text.splitlines():
        if "Step" in line and "Update method" in line:
            rows.clear()
            inside = True
            continue
        if not inside:
            continue
        if not line.strip() or "SCF run" in line:
            inside = False
            continue
        fields = line.split()
        if len(fields) >= 6 and fields[0].isdigit() and re.match("[a-zA-Z]", fields[1]):
            try:
                residual, energy, change = map(float, fields[-3:])
            except ValueError:
                continue
            if all(map(math.isfinite, (residual, energy, change))):
                rows.append((int(fields[0]), residual, energy))
    result = {}
    if rows:
        result.update(
            iteration=rows[-1][0],
            convergence=rows[-1][1],
            scf_energy=rows[-1][2],
            history=rows[-48:],
        )
    for name, pattern in (
        ("energy", r"ENERGY\| Total FORCE_EVAL.*?\]\s+(\S+)"),
        ("pressure", r"MD\|\s+Pressure\s+\[bar\]\s+(\S+)"),
        ("temperature", r"MD\|\s+Temperature\s+\[K\]\s+(\S+)"),
        ("step", r"MD\|\s+Step number\s+(\d+)"),
    ):
        m = re.findall(pattern, text)
        if m:
            try:
                v = float(m[-1])
            except ValueError:
                continue
            if math.isfinite(v):
                result[name] = v
    ener = last_data(newest(folder, "*.ener"), 6)
    if ener:
        result.update(
            step=int(ener[0]),
            time=ener[1],
            temperature=ener[3],
            potential=ener[4],
            conserved=ener[5],
        )
    cell = last_data(newest(folder, "*.cell"), 12)
    if cell:
        result.update(cell=cell[2:11], volume=cell[11], cell_step=int(cell[0]))
    else:
        vectors = re.findall(r"CELL\| Vector [abc] \[angstrom\]:\s+(\S+)\s+(\S+)\s+(\S+)", text)
        if len(vectors) >= 3:
            result["cell"] = [float(x) for row in vectors[-3:] for x in row]
    result["files"] = [
        p.name
        for p in sorted(folder.iterdir(), key=lambda f: f.name)
        if p.suffix.lower() in (".qvf", ".cube", ".xyz")
        and ".tmp." not in p.name
        and not p.is_symlink()
        and p.is_file()
        and p.stat().st_size > 0
    ]
    return result


def display(s):
    fields = [
        ("iteration", "SCF", ""),
        ("convergence", "Residual", ""),
        ("scf_energy", "SCF energy", "Ha"),
        ("energy", "Energy", "Ha"),
        ("step", "Step", ""),
        ("time", "Time", "fs"),
        ("temperature", "T", "K"),
        ("pressure", "P", "bar"),
        ("potential", "Potential", "Ha"),
        ("conserved", "Conserved", "Ha"),
        ("volume", "Volume", "Å³"),
    ]
    lines = [f"{label}  {s[k]:.10g} {unit}" for k, label, unit in fields if k in s]
    if "cell" in s:
        lines.append("Cell (Å)" + (" · step " + str(s["cell_step"]) if "cell_step" in s else ""))
        for i in range(0, 9, 3):
            lines.append(" ".join(f"{n:.5g}" for n in s["cell"][i : i + 3]))
    if s.get("history"):
        lines.append("SCF   residual      E (Ha)")
        lines.extend(f"{i:3}   {r:.2e}   {e:.9f}" for i, r, e in s["history"][-6:])
    return "\n".join(lines) or "Waiting for complete CP2K records"


def workspace(queue, job):
    record = queue.status(job, tail=0)
    # vq separates the execution directory (cwd) from optional scratch (workdir).
    cwd = record.get("cwd") or record.get("workdir")
    if record.get("program") != "cp2k" or not cwd or record.get("id", job) != job:
        raise ValueError("Select an available local CP2K job")
    path = Path(cwd)
    if not path.is_absolute() or path.is_symlink() or not path.is_dir():
        raise ValueError("The job directory is unavailable")
    return path, record["state"]


def stage(folder, dest, steps):
    """CP2K MD restarts count STEPS from STEP_START_VAL."""
    from .provenance import RECORD, verify

    record = (
        verify(folder) if (folder / RECORD).exists() or (folder / RECORD).is_symlink() else None
    )
    source = newest(folder, "*-*.restart")
    if (
        record
        and record.get("checkpoints")
        and (source is None or source.name not in record["checkpoints"])
    ):
        raise ValueError("Unrecorded restart file")
    if not source or steps < 1:
        raise ValueError("Select an MD checkpoint and a positive number of additional steps")
    text = source.read_text()
    if not re.search(r"(?im)^\s*RUN_TYPE\s+MD\b", text) or not re.search(
        r"(?im)^\s*STEP_START_VAL\s+\d+", text
    ):
        raise ValueError("The checkpoint is not a CP2K MD restart")
    if not re.search(r'(?im)^\s*PROJECT_NAME\s+"?[\w.-]+"?\s*$', text) or re.search(
        r"(?im)^\s*@|^\s*FILENAME\s+.*[/\\]", text
    ):
        raise ValueError("Stage inputs with custom paths manually")
    text, n = re.subn(r"(?im)^([ \t]*STEPS[ \t]+)\d+[ \t]*$", lambda m: m[1] + str(steps), text)
    if n != 1:
        raise ValueError("Expected one MD step count")
    dest.mkdir(parents=True, exist_ok=True)
    for path in folder.iterdir():
        if (
            path.is_file()
            and not path.is_symlink()
            and (
                path.name in (record or {}).get("materials", {})
                or path.suffix.lower()
                in (
                    ".wfn",
                    ".kp",
                    ".psf",
                    ".prm",
                    ".pot",
                    ".pdb",
                    ".upf",
                    ".dftd3",
                    ".json",
                    ".xml",
                    ".inc",
                    ".model",
                    ".pt",
                )
                or path.name.startswith(("BASIS", "GTH_", "POTENTIAL"))
            )
        ) and path.name not in ("solver.json", RECORD):
            shutil.copyfile(path, dest / path.name)
    # On a restart CP2K exports orbitals at the initial step but starts the
    # position and cell histories at the following step. Keep the actual checkpoint frame.
    start = int(re.search(r"(?im)^\s*STEP_START_VAL\s+(\d+)", text)[1])
    xyz = newest(folder, "*-pos-*.xyz")
    if xyz:
        try:
            frame = last_xyz(xyz)
        except ValueError:
            frame = b""
        if re.search(rb"(?m)^\s*i\s*=\s*" + str(start).encode() + rb"\s*,", frame):
            (dest / "checkpoint.xyz").write_bytes(frame)
            cell = xyz.with_name(re.sub(r"-pos-(\d+)\.xyz$", r"-\1.cell", xyz.name))
            row = last_data(cell, 12)
            if row and row[0] == start:
                (dest / "checkpoint.cell").write_text(
                    str(start) + " " + " ".join(map(str, row[1:])) + "\n"
                )
    (dest / "calculation.inp").write_text(text)


def restart(queue, job, plan, steps):
    folder, status = workspace(queue, job)
    if str(status).lower() not in (
        "failed",
        "completed",
        "cancelled",
        "canceled",
        "done",
        "finished",
        "timeout",
        "timed_out",
        "succeeded",
    ):
        raise ValueError("Wait until the original job stops before restarting")
    binary = queue.programs()["cp2k"]["binary"]
    with tempfile.TemporaryDirectory(prefix="cp2k-resume-") as work:
        stage(folder, Path(work), steps)
        return plan.submit(queue, binary, work, "vibe-viewer", "cp2k-resume")


def last_xyz(path):
    data = tail(path, 16 * 1024 * 1024).splitlines()
    for i in range(len(data) - 1, -1, -1):
        if not data[i].strip().isdigit():
            continue
        n = int(data[i])
        if n > 0 and i + n + 2 <= len(data):
            frame = data[i : i + n + 2]
            if all(len(r.split()) >= 4 for r in frame[2:]):
                return ("\n".join(frame) + "\n").encode()
    raise ValueError("No complete XYZ frame in the last 16 MiB")
