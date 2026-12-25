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


def import_beads(properties, files, dest):
    """Match i-PI bead XYZ streams to step/time/potential/kinetic_cv/temperature tables."""
    import numpy as np
    from vibeviewer.qvf_writer import QVFArchiveBuilder, structure_payload

    from .archive import validate_archive
    from .core import SYMBOL_TO_Z
    from .dynamics import array, image
    from .observables import attach
    from .pint import aligned, normal_modes

    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    header = [
        line.split("-->", 1)[1].split(":")[0].strip()
        for line in properties.read_text().splitlines()
        if line.startswith("# column") and "-->" in line
    ]
    if not header:
        # i-PI resumes without headers. Only trust the matching checkpoint,
        # including its expected output name, bead count, stride, and step range.
        import xml.etree.ElementTree as ET

        xml = properties.parent / "server.xml"
        if not xml.is_file():
            raise ValueError("Missing header and checkpoint")
        try:
            root = ET.fromstring(xml.read_text())
        except ET.ParseError as exc:
            raise ValueError("Invalid i-PI XML") from exc
        if any(
            len(root.findall(key)) != 1
            for key in ("output", "output/properties", "system/beads", "step", "total_steps")
        ):
            raise ValueError("Missing i-PI checkpoint properties")
        node = root.find("output/properties")
        name = root.find("output").get("prefix", "ipi") + "." + node.get("filename", "properties")
        if properties.name != name or len(files) != int(
            root.find("system/beads").get("nbeads", "0")
        ):
            raise ValueError("Output name or bead count differs from checkpoint")
        header = [s.strip() for s in (node.text or "").strip().strip("[]").split(",")]
        stride = int(node.get("stride", "1"))
        if stride != 1 or not np.array_equal(
            np.loadtxt(properties, ndmin=2)[:, 0],
            np.arange(int(root.findtext("step")) + 1, int(root.findtext("total_steps")) + 1),
        ):
            raise ValueError("Use a complete, unit-stride continuation")
    if header != ["step", "time{femtosecond}", "potential", "kinetic_cv", "temperature{kelvin}"]:
        raise ValueError("Check i-PI property order and units")
    rows = array(np.loadtxt(properties, ndmin=2))
    steps = rows[:, 0].astype(int).tolist()
    aligned(properties, steps, 5)
    if len(steps) < 2 or np.any(np.diff(steps) <= 0) or np.any(np.diff(rows[:, 1]) <= 0):
        raise ValueError("Expected ordered i-PI samples")
    cells = []
    symbols = []
    beads = []
    for i, path in enumerate(files):
        xyz = []
        with path.open() as stream:
            for j, step in enumerate(steps):
                count = int(stream.readline())
                line = stream.readline()
                m = re.search(
                    r"CELL\(abcABC\):(.+?)Step:\s*(\d+)\s+Bead:\s*(\d+)\s+positions\{angstrom\}\s+cell\{angstrom\}",
                    line,
                )
                if not m or int(m[2]) != step or int(m[3]) != i:
                    raise ValueError("Step, bead or unit mismatch")
                a, b, c, alpha, beta, gamma = array(m[1].split())
                if min(a, b, c) <= 0 or (alpha, beta, gamma) != (90, 90, 90):
                    raise ValueError("Use orthogonal abcABC cells")
                box = np.diag([a, b, c])
                if i == 0:
                    cells.append(box)
                elif not np.array_equal(box, cells[j]):
                    raise ValueError("i-PI bead cells differ")
                atoms = [stream.readline().split() for _ in range(count)]
                names = [row[0] for row in atoms]
                if not symbols:
                    symbols = names
                if names != symbols or any(s not in SYMBOL_TO_Z for s in names):
                    raise ValueError("Bead atom order differs")
                xyz.append(array([row[1:] for row in atoms]))
            if stream.read().strip():
                raise ValueError("Unexpected trailing frames")
        beads.append(xyz)
    x = array(beads).swapaxes(0, 1)
    if x.shape != (len(steps), len(files), len(symbols), 3):
        raise ValueError("Incomplete i-PI trajectory")
    for frame, cell in zip(x, cells, strict=True):
        frame[:] = frame[0] + image(frame - frame[0], cell, np.ones(3, bool))
        if np.any(np.ptp(frame, axis=0) >= cell.diagonal() / 2):
            raise ValueError("Ambiguous periodic ring")
    delta = x - x.mean(axis=1, keepdims=True)
    b = QVFArchiveBuilder(program="i-PI", calculation="PIMD")
    positions = x.reshape(len(steps), -1, 3)
    atoms = [
        {"symbol": s, "atomic_number": SYMBOL_TO_Z[s], "position": p.tolist()}
        for s, p in zip(symbols * len(files), positions[-1], strict=True)
    ]
    b.add_json(
        "structure", "structure", "structure", structure_payload(atoms, [True] * 3, cells[-1])
    )
    pairs = [
        {"i": i * len(symbols) + a, "j": ((i + 1) % len(files)) * len(symbols) + a, "order": 1}
        for i in range(len(files) if len(files) > 2 else len(files) - 1)
        for a in range(len(symbols))
    ]
    if pairs:
        b.add_json("structure", "structure", "bonds", {"pairs": pairs})
    b.add_json(
        "trajectory",
        "trajectory",
        "metadata",
        {
            "symbols": symbols * len(files),
            "n_frames": len(steps),
            "pbc": [True] * 3,
            "energies": rows[:, 2].tolist(),
        },
        section_extra={"label": "i-PI rings", "structure_ref": "structure", "x_cp2k_steps": steps},
    )
    for key, values in (("coords", positions), ("lattice", cells), ("times", rows[:, 1])):
        b.add_binary("trajectory", "trajectory", key, np.asarray(values), "float64")
    attach(
        b,
        {
            "method": "i-PI",
            **{
                f"mode_{j}_rms_A": v.tolist()
                for j, v in enumerate(np.array([normal_modes(d) for d in delta]).T)
                if j
            },
            "virial_total_Ha": (rows[:, 2] + rows[:, 3]).tolist(),
            "representation": "rings",
            "beads": len(files),
            "step": steps,
            "time_fs": rows[:, 1].tolist(),
            "potential_Ha": rows[:, 2].tolist(),
            "virial_kinetic_Ha": rows[:, 3].tolist(),
            "temperature_K": rows[:, 4].tolist(),
            "gyration_A": np.sqrt((delta**2).sum(axis=-1).mean(axis=1)).tolist(),
        },
    )
    import tempfile

    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        f = Path(tmp) / "rings.qvf"
        b.write(f)
        validate_archive(f)
        dest.hardlink_to(f)
