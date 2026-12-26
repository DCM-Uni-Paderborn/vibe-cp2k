"""Start a user-selected i-PI server and CP2K clients in isolated work directories."""

import contextlib
import os
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path

from .runtime import engine, limits


def resume_xml(xml, steps):
    """Continue an i-PI checkpoint in a fresh directory, preserving beads and RNG."""
    import xml.etree.ElementTree as ET

    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        raise ValueError("Invalid i-PI checkpoint XML") from exc
    if (
        root.tag != "simulation"
        or steps < 1
        or any(
            len(root.findall(key)) != 1
            for key in (
                "step",
                "total_steps",
                "system",
                "system/beads",
                "ffsocket",
                "ffsocket/address",
                "prng",
            )
        )
        or root.find("ffsocket").get("mode") != "unix"
    ):
        raise ValueError("Expected one Unix driver and a complete one-system i-PI checkpoint")
    last = int(root.findtext("step") or "-1")
    if last < 0 or int(root.findtext("total_steps") or "-1") < last:
        raise ValueError("Invalid i-PI checkpoint step")
    root.find("total_steps").text = str(last + steps)
    root.find("ffsocket/address").text = "{{SOCKET}}"
    return ET.tostring(root, encoding="unicode")


def launch(server, client, out, count=1, timeout=300, threads=1, more=None):
    if min(count, threads) < 1 or count * threads > limits()[0] or not 0 < timeout < float("inf"):
        raise ValueError("Check client count, thread limit and timeout")
    binary = shutil.which("i-pi")
    if not binary:
        raise ValueError("Install i-PI (ipi) and expose the i-pi executable")
    server, client, out = (Path(x).resolve() for x in (server, client, out))
    name = "vibe" + uuid.uuid4().hex[:16]
    # Unix socket location is fixed in the CP2K i-PI driver.
    socket = Path("/tmp") / ("ipi_" + name)
    if socket.exists() or socket.is_symlink():
        raise FileExistsError(socket)
    xml, inp = server.read_text(), client.read_text()
    if more is not None:
        xml = resume_xml(xml, more)
    if (
        "{{SOCKET}}" not in xml
        or "{{SOCKET}}" not in inp
        or not re.search(r"(?im)^\s*RUN_TYPE\s+DRIVER\b", inp)
    ):
        raise ValueError("Use {{SOCKET}} in both Unix socket templates and RUN_TYPE DRIVER")
    out.mkdir()
    (out / "server.xml").write_text(xml.replace("{{SOCKET}}", name))
    processes = []
    deadline = time.monotonic() + timeout
    with contextlib.ExitStack() as stack:

        def spawn(args, folder):
            log = stack.enter_context((folder / "process.log").open("xb"))
            processes.append(
                subprocess.Popen(
                    args,
                    cwd=folder,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env={**os.environ, "OMP_NUM_THREADS": str(threads)},
                )
            )

        try:
            spawn([binary, "server.xml"], out)
            while not socket.is_socket():
                if processes[0].poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f"No i-PI socket. Check {out / 'process.log'}")
                time.sleep(0.05)
            for i in range(count):
                path = out / f"client-{i + 1}"
                path.mkdir()
                cp = path / "calculation.inp"
                cp.write_text(inp.replace("{{SOCKET}}", name))
                spawn([str(engine(cp)), "-i", cp.name, "-o", "calculation.out"], path)
            while any(p.poll() is None for p in processes):
                if any(p.poll() not in (0, None) for p in processes):
                    raise RuntimeError("i-PI or CP2K failed. Check process.log")
                if time.monotonic() >= deadline:
                    raise RuntimeError("i-PI time limit reached")
                time.sleep(0.1)
            if any(p.returncode for p in processes):
                raise RuntimeError("i-PI/CP2K process failed")
        finally:
            for proc in reversed(processes):
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
            if (
                socket.is_socket()
                and not socket.is_symlink()
                and socket.stat().st_uid == os.getuid()
            ):
                socket.unlink()


def _columns(properties, beads):
    """Use headers, or the exact unit-stride checkpoint for restarted i-PI data."""
    import xml.etree.ElementTree as ET

    header = []
    from .xmol import text_stream

    with text_stream(properties) as stream:
        for line in stream:
            if line.startswith("# column") and "-->" in line:
                header.append(line.split("-->", 1)[1].split(":")[0].strip())
            elif line.strip() and not line.startswith("#"):
                break
    xml = properties.parent / "server.xml"
    expected = None
    root = None
    if xml.is_file():
        try:
            root = ET.fromstring(xml.read_text())
        except ET.ParseError as exc:
            raise ValueError("Invalid i-PI XML") from exc
        for key in ("system/beads", "system/initialize"):
            counts = root.findall(key)
            if len(counts) == 1 and (count := counts[0].get("nbeads")) and int(count) != beads:
                raise ValueError(f"Expected {count} i-PI beads, received {beads}")
    if not header:
        if root is None or any(
            len(root.findall(key)) != 1
            for key in ("output", "output/properties", "system/beads", "step", "total_steps")
        ):
            raise ValueError("Missing header or i-PI checkpoint properties")
        node = root.find("output/properties")
        name = root.find("output").get("prefix", "ipi") + "." + node.get("filename", "properties")
        if (
            properties.name not in (name, name + ".gz", name + ".bz2")
            or int(root.find("system/beads").get("nbeads", "0")) != beads
        ):
            raise ValueError("Output name or bead count differs from checkpoint")
        header = [s.strip() for s in (node.text or "").strip().strip("[]").split(",")]
        if int(node.get("stride", "1")) != 1:
            raise ValueError("Use a unit-stride continuation")
        expected = range(int(root.findtext("step")) + 1, int(root.findtext("total_steps")) + 1)
    order = ["step", "time{femtosecond}", "potential", "kinetic_cv", "temperature{kelvin}"]
    header = [
        s.removesuffix("{hartree}").removesuffix("{atomic_unit}")
        if s.startswith(("potential{", "kinetic_cv{"))
        else s
        for s in header
    ]
    if not set(order) <= set(header) or len(set(header)) != len(header):
        raise ValueError("Check i-PI property order and units")
    return expected, len(header), [header.index(s) for s in order]


def _frame(stream, step, index):
    import numpy as np

    from .core import SYMBOL_TO_Z
    from .xmol import _numbers

    label = f"i-PI bead {index}, step {step}"
    count = stream.readline().strip()
    if not count.isdecimal() or int(count) < 1:
        raise ValueError(f"{label}: missing frame or invalid atom count")
    m = re.search(
        r"CELL\(abcABC\):(.+?)Step:\s*(\d+)\s+Bead:\s*(\d+)\s+positions\{(angstrom|bohr|atomic_unit)\}\s+cell\{(angstrom|bohr|atomic_unit)\}",
        stream.readline(),
    )
    if not m or int(m[2]) != step or int(m[3]) != index:
        raise ValueError(f"{label}: step, bead or unit mismatch")
    a, b, c, alpha, beta, gamma = _numbers(m[1], 6)
    if min(a, b, c) <= 0 or not all(0 < angle < 180 for angle in (alpha, beta, gamma)):
        raise ValueError(f"{label}: invalid abcABC cell")
    ca, cb, cg = np.cos(np.deg2rad([alpha, beta, gamma]))
    sg = np.sin(np.deg2rad(gamma))
    y = (ca - cb * cg) / sg
    z2 = 1 - cb**2 - y**2
    if z2 <= 1e-12 or sg < 1e-6:
        raise ValueError(f"{label}: degenerate abcABC cell")
    from vibeviewer.units import BOHR_TO_ANGSTROM

    cell = np.array([[a, 0, 0], [b * cg, b * sg, 0], [c * cb, c * y, c * np.sqrt(z2)]])
    cell[np.abs(cell) < 1e-13] = 0
    if m[5] != "angstrom":
        cell *= BOHR_TO_ANGSTROM
    symbols = []
    coords = []
    for _ in range(int(count)):
        row = stream.readline().split(maxsplit=1)
        if len(row) != 2 or row[0] not in SYMBOL_TO_Z:
            raise ValueError(f"{label}: missing or invalid atom")
        symbols.append(row[0])
        coords.append(_numbers(row[1], 3))
    return cell, symbols, np.asarray(coords) * (1 if m[4] == "angstrom" else BOHR_TO_ANGSTROM)


def import_beads(properties, files, dest, *, progress=None, block=128):
    """Resume at a verified common frame boundary in the table and all bead files."""
    import json
    import tempfile

    import numpy as np

    from .checkpoint import checkpoint, notify, resume, workspace
    from .dynamics import image
    from .pint import normal_modes
    from .pint_archive import write
    from .xmol import _numbers

    if type(block) is not int or block < 1:
        raise ValueError("Choose a positive i-PI block length")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if (
        not files
        or len({p.resolve() for p in files}) != len(files)
        or not all(f.is_file() for f in files)
    ):
        raise ValueError("Missing or repeated i-PI bead files")
    xml = properties.parent / "server.xml"
    sources = [properties, *files] + ([xml] if xml.is_file() else [])
    n = len(files)
    columns = [
        "step",
        "time_fs",
        "potential_Ha",
        "virial_kinetic_Ha",
        "temperature_K",
        "virial_total_Ha",
        "mean_gyration_A",
        *(f"mode_{j}_rms_A" for j in range(1, n // 2 + 1)),
    ]
    with workspace("ipi", sources, {"beads": n, "format": 1}, progress) as (folder, unchanged):
        from .xmol import text_stream

        expected, width, order = _columns(properties, n)
        keys = ("values", "gyration", "energy", "rings", "lattice", "times")
        journal = folder / "checkpoint.json"
        count, hashes = resume(folder, keys)
        names, previous, prev_time = None, -1, None
        with contextlib.ExitStack() as stack:
            output = {
                key: stack.enter_context((folder / key).open("ab" if count else "wb"))
                for key in keys
            }
            samples = stack.enter_context(text_stream(properties))
            streams = [stack.enter_context(text_stream(f)) for f in files]
            inputs = [samples, *streams]
            if count:
                cursor = json.loads(journal.read_text())["cursor"]
                names, previous, prev_time = cursor["symbols"], cursor["step"], cursor["time"]
                widths = (len(columns), len(names), 1, n * len(names) * 3, 9, 1)
                if (
                    count < 0
                    or not names
                    or any(
                        output[k].tell() != 8 * count * width
                        for k, width in zip(keys, widths, strict=True)
                    )
                ):
                    raise ValueError("Inconsistent i-PI checkpoint sizes")
                for stream, offset in zip(inputs, cursor["offsets"], strict=True):
                    if (
                        type(offset) is not int
                        or not 0 <= offset <= os.fstat(stream.fileno()).st_size
                    ):
                        raise ValueError("Invalid i-PI checkpoint offset")
                    stream.seek(offset)
                notify(
                    progress, "Resume i-PI", count, len(expected) if expected is not None else None
                )

            def commit():
                unchanged()
                checkpoint(
                    folder,
                    count,
                    output,
                    hashes,
                    cursor={
                        "symbols": names,
                        "step": previous,
                        "time": prev_time,
                        "offsets": [stream.tell() for stream in inputs],
                    },
                )

            while line := samples.readline():
                line = line.split("#", 1)[0].strip()
                if not line:
                    continue
                raw = _numbers(line, width)
                row = [raw[j] for j in order]
                step = int(row[0])
                t = row[1]
                if (
                    row[0] != step
                    or step > 2**53
                    or step <= previous
                    or (prev_time is not None and t <= prev_time)
                ):
                    raise ValueError("Expected ordered i-PI steps and times")
                if expected is not None and (count >= len(expected) or step != expected[count]):
                    raise ValueError("Expected a complete i-PI continuation")
                previous, prev_time = step, t
                coordinates = []
                for index, stream in enumerate(streams):
                    cell, symbols, xyz = _frame(stream, step, index)
                    if names is None:
                        names = symbols
                    if index == 0:
                        box = cell
                    if names != symbols or not np.array_equal(box, cell):
                        raise ValueError(
                            f"i-PI bead {index}, step {step}: cell or atom order differs"
                        )
                    coordinates.append(xyz)
                x = np.array(coordinates)
                x = x[0] + image(x - x[0], box, np.ones(3, bool))
                if np.any(np.ptp((x - x[0]) @ np.linalg.inv(box), axis=0) >= 0.5 - 1e-12):
                    raise ValueError(f"Ambiguous periodic i-PI ring at step {step}")
                delta = x - x.mean(axis=0)
                gyr = np.sqrt((delta**2).sum(axis=-1).mean(axis=0))
                series = [*row, row[2] + row[3], gyr.mean(), *normal_modes(delta)[1:]]
                for key, value in (
                    ("values", series),
                    ("gyration", gyr),
                    ("energy", row[2]),
                    ("rings", x),
                    ("lattice", box),
                    ("times", t),
                ):
                    raw = np.asarray(value, dtype="<f8").tobytes()
                    output[key].write(raw)
                    hashes[key].update(raw)
                count += 1
                if count % block == 0:
                    commit()
                    notify(progress, "Read i-PI", count)
            if count < 2 or (expected is not None and count != len(expected)):
                raise ValueError("Incomplete i-PI trajectory")
            commit()
            for index, stream in enumerate(streams):
                if any(line.strip() for line in stream):
                    raise ValueError(f"i-PI bead {index}: unexpected trailing frames")
        notify(progress, "Read i-PI", count, count)
        layout = {
            "method": "i-PI",
            "beads": n,
            "symbols": names,
            "pbc": [True] * 3,
            "columns": columns,
        }
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".ipi-") as tmp:
            target = Path(tmp) / "rings.qvf"
            write(target, folder, layout, "rings", count, progress)
            unchanged()
            dest.hardlink_to(target)
        journal.unlink()
        for key in keys:
            (folder / key).unlink()
