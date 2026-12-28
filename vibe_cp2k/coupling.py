"""Fixed-cell MiMiC QM/MM. Commands belong to the installation, never to the deck."""

import math
import os
import re
import subprocess
import tempfile
import tomllib
from pathlib import Path

import numpy as np

from .core import SYMBOL_TO_Z

MARKER = "# VIBE_CP2K GROMACS "
AU_FS = 0.024188843265857
BOHR = 0.529177210903


def partners():
    from .runtime import SUITE

    base = SUITE / "libexec/mimic/bin"
    return tuple(
        Path(os.environ.get(key, base / name)).expanduser()
        for key, name in (("MIMIC_DRIVER", "coupled-md"), ("MIMIC_GROMACS", "gmx_mpi_d"))
    )


def ready():
    return all(p.is_absolute() and p.is_file() and os.access(p, os.X_OK) for p in partners())


def settings(text):
    rows = [
        row.strip()[len(MARKER) :].split()
        for row in text.splitlines()
        if row.strip().startswith(MARKER)
    ]
    if not rows:
        return None
    if (
        len(rows) != 1
        or len(rows[0]) not in (2, 5)
        or not re.search(r"(?im)^\s*RUN_TYPE\s+MIMIC\b", text)
    ):
        raise ValueError("Expected one MiMiC GROMACS directive with steps and dt (fs)")
    steps = int(rows[0][0])
    dt = float(rows[0][1])
    if not 0 <= steps <= 100000000 or not math.isfinite(dt) or dt <= 0:
        raise ValueError("Invalid MiMiC step count or time step")
    if len(rows[0]) == 5:
        temperature, gamma = map(float, rows[0][2:4])
        seed = int(rows[0][4])
        if not (0 < temperature < math.inf and 0 < gamma < math.inf and 0 < seed <= 2147483646):
            raise ValueError("Check Langevin temperature, friction and seed")
        return steps, dt, temperature, gamma, seed
    return steps, dt


def check(directory, ranks, threads, *, local=True):
    if ranks < 3 or threads != 1:
        raise ValueError(
            "MiMiC needs ≥3 total ranks (driver, CP2K and GROMACS) and one thread per rank"
        )
    if local and not ready():
        raise ValueError("Set MIMIC_DRIVER and MIMIC_GROMACS to the MCL-enabled programs")
    folder = Path(directory)
    for name in ("mimic.tpr", "mimic.toml", "mimic.initial"):
        p = folder / name
        if name == "mimic.initial" and not os.path.lexists(p):
            continue
        if p.is_symlink() or not p.is_file() or not p.stat().st_size:
            raise ValueError(
                f"Stage a regular {name} alongside calculation.inp in the input folder"
            )
    for name in ("mimic.frames", "mm.log", "mm.edr", "mimic.restart"):
        if os.path.lexists(folder / name):
            raise ValueError(f"Found {name}. Use a fresh input directory")
    with (folder / "mimic.toml").open("rb") as stream:
        config = tomllib.load(stream)
    if (
        not all(
            isinstance(config.get(key), dict)
            for key in ("box", "overlaps", "subsystems", "interactions")
        )
        or not all(key in config["subsystems"] for key in ("QM", "MM"))
        or "QMMM" not in config["interactions"]
        or config.get("dry_run")
    ):
        raise ValueError(
            "MiMiC requires box, overlaps, subsystems.QM, subsystems.MM and interactions.QMMM settings"
        )


def launch(cmd, mpi, plan, params):
    from .discovery import mpi_command

    check(Path.cwd(), plan.ranks, plan.threads)
    driver, gmx = partners()
    banner = subprocess.check_output([cmd[0], "--version"], text=True, timeout=20)
    if not re.search(r"(?im)^\s*cp2kflags:.*\bmimic\b", banner):
        raise ValueError("Select an MCL-enabled CP2K")
    prefix = mpi_command(mpi, plan.ranks)
    prefix[2] = "1"
    return [
        *prefix,
        str(driver),
        *map(str, params),
        ":",
        "-np",
        str(plan.ranks - 2),
        *cmd,
        ":",
        "-np",
        "1",
        str(gmx),
        "mdrun",
        "-s",
        "mimic.tpr",
        "-deffnm",
        "mm",
        "-ntomp",
        "1",
    ]


def frames(source, params):
    """Check the closed trajectory, atom order, times and cell before publication."""
    steps, dt = params[:2]
    if source.is_symlink() or not source.is_file():
        raise ValueError("Missing MiMiC driver frames")
    with source.open() as stream:
        head = stream.readline().split()
        if len(head) != 11 or not math.isclose(float(head[1]) * AU_FS, dt, rel_tol=1.0e-10):
            raise ValueError("Unexpected MiMiC time step or box")
        n = int(head[0])
        box = np.asarray(head[2:], float).reshape(3, 3) * BOHR
        if not 0 < n <= 10000000 or not np.isfinite(box).all() or np.linalg.det(box) <= 0:
            raise ValueError("Invalid MiMiC atom count or cell")
        numbers = None
        prior = None
        for i in range(steps + 1):
            row = stream.readline().split()
            if len(row) != 3:
                raise ValueError("Missing MiMiC frame")
            step = int(row[0])
            ep, ek = map(float, row[1:])
            if (
                step < 0
                or (prior is not None and step != prior + 1)
                or not np.isfinite([ep, ek]).all()
                or ek < 0
            ):
                raise ValueError("Invalid MiMiC step or energy")
            prior = step
            data = np.empty((n, 10))
            for j in range(n):
                entry = stream.readline().split()
                if len(entry) != 10:
                    raise ValueError("Incomplete MiMiC atom record")
                data[j] = entry
            if not np.isfinite(data).all() or (i and not np.array_equal(data[:, 0], numbers)):
                raise ValueError("Invalid or reordered MiMiC particles")
            numbers = data[:, 0].copy()
            yield box, step, ep, ek, data
        if any(line.strip() for line in stream):
            raise ValueError("Unexpected extra MiMiC frames")


def convert(log, params):
    from vibeviewer.qvf_writer import QVFArchiveBuilder

    from .run_results import save, series

    folder = log.parent
    target = log.with_suffix(".qvf")
    if os.path.lexists(target):
        return
    by_z = {v: k for k, v in SYMBOL_TO_Z.items()}
    ensemble = "Langevin" if len(params) == 5 else "NVE"
    total = "total_Ha" if ensemble == "Langevin" else "conserved_Ha"
    report = {
        "ensemble": ensemble,
        "method": "MiMiC · CP2K + GROMACS",
        "run_type": "MD",
        "step": [],
        "time_fs": [],
        "potential_Ha": [],
        "kinetic_Ha": [],
        total: [],
        "temperature_K": [],
    }
    if ensemble == "Langevin":
        report.update(bath_K=params[2], friction_per_ps=params[3], thermostat_seed=params[4])
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        dest = Path(temp)
        for i, (box, step, ep, ek, data) in enumerate(frames(folder / "mimic.frames", params)):
            if not i:
                if not all(z in by_z for z in data[:, 0]):
                    raise ValueError("Unknown element in coupled trajectory")
                symbols = [by_z[z] for z in data[:, 0]]
                shape = (params[0] + 1, len(symbols), 3)
                positions, velocity, forces = [
                    np.memmap(dest / k, mode="w+", dtype="<f8", shape=shape)
                    for k in ("xyz", "v", "f")
                ]
            for key, val in zip(
                ("step", "time_fs", "potential_Ha", "kinetic_Ha", total),
                (step, step * params[1], ep, ek, ep + ek),
                strict=True,
            ):
                report[key].append(val)
            report["temperature_K"].append(
                float(2 * ek / (3 * len(symbols) * 3.166811563455608e-6))
            )
            positions[i] = data[:, 1:4] * BOHR
            velocity[i] = data[:, 4:7] * BOHR / AU_FS
            forces[i] = data[:, 7:10]
        b = QVFArchiveBuilder(program="MiMiC", calculation="QM/MM")
        series(b, symbols, positions, report)
        from .observables import attach

        attach(b, report)
        for role, block in (("x_velocities_A_fs", velocity), ("x_forces_Ha_bohr", forces)):
            b.add_binary("cp2k_results", "x_cp2k.analysis", role, block, "float64")
        save(b, report, symbols, positions[0], box.tolist(), [True] * 3, target, attached=True)
        restart = folder / "mimic.restart"
        if not os.path.lexists(restart):
            with (dest / "restart").open("w") as stream:
                print(len(symbols), step, file=stream)
                np.savetxt(stream, data[:, :7], fmt=["%d"] + ["%.17g"] * 6)
            restart.hardlink_to(dest / "restart")
