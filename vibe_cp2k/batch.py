"""Independent calculations with a common structure or independent staged inputs."""

import json
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

from .core import Structure
from .generator import build
from .runtime import Plan, limits, preflight


def targets():
    try:
        from vibe_cp2k_site import queue_targets
    except ModuleNotFoundError as e:
        if e.name != "vibe_cp2k_site":
            raise
        return ["Local"]
    return ["Local", *queue_targets()]


def inputs(config, base):
    if "decks" in config:
        if {"xyz", "settings", "grid", "cases"} & config.keys():
            raise ValueError("Choose input directories or generate calculations from XYZ")
        for directory in config["decks"]:
            yield (base / directory).resolve(strict=True), {}
        return
    xyz = Structure.from_xyz(base / config["xyz"])
    settings = config.get("settings", {})
    grid = config.get("grid", {})
    cases = config.get("cases", [{}])
    if (
        not isinstance(cases, list)
        or not isinstance(settings, dict)
        or not isinstance(grid, dict)
        or not all(isinstance(v, list) and v for v in grid.values())
    ):
        raise ValueError("Provide settings, lists for each grid axis and a list of cases")
    for case in cases:
        for combination in product(*grid.values()):
            yield xyz, settings | case | dict(zip(grid, combination, strict=True))


def copy_deck(folder, src):
    if not src.is_dir() or not (src / "calculation.inp").is_file():
        raise ValueError("Choose an input directory with calculation.inp")
    for p in src.iterdir():
        if p.name.startswith("."):
            continue
        if p.is_symlink() or not p.is_file() or p.name in ("calculation.out", "calculation.qvf"):
            raise ValueError(f"Prepare a clean input folder. Check {p.name}")
        shutil.copyfile(p, folder / p.name)


def local(folder, plan):
    with (folder / "run.log").open("xb") as log:
        proc = subprocess.run(
            [
                sys.executable,
                "-P",
                "-u",
                "-c",
                "from vibe_cp2k.runtime import main; main()",
                "--mpi",
                str(plan.ranks),
                "--omp",
                str(plan.threads),
            ],
            check=False,
            cwd=folder,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
    if proc.returncode:
        raise RuntimeError(f"Calculation failed, see {folder / 'run.log'}")
    return energies(folder)


def energies(folder):
    energy = []
    with (folder / "calculation.out").open(errors="replace") as log:
        for line in log:
            if re.match(r"\s*ENERGY\|.*energy \[hartree\]", line, re.IGNORECASE):
                energy.append(float(line.split()[-1]))
    return {
        "energy_Ha": energy[-1] if energy else None,
        "archives": [p.name for p in folder.glob("*.qvf")],
    }


def execute(config, base, dest, plan, target="Local", parallel=1, prepare=False):
    """Validate all inputs before submitting. Persist every receipt independently."""
    base = Path(base)
    dest = Path(dest).absolute()
    if not isinstance(config, dict) or config.keys() - {
        "grid",
        "cases",
        "decks",
        "xyz",
        "settings",
        "charge",
        "multiplicity",
        "files",
    }:
        raise ValueError("Check batch keys")
    if target not in targets() or parallel < 1:
        raise ValueError("Select an available target and positive concurrency")
    if target == "Local" and not prepare:
        plan.validate()
        if parallel * plan.cpus > limits()[0] or parallel * plan.mem_mb > limits()[1]:
            raise ValueError("Concurrent calculations exceed the local allocation")
    dest.mkdir()
    rows = []
    for i, (source, values) in enumerate(inputs(config, base), 1):
        path = dest / f"case-{i:04d}"
        path.mkdir()
        if isinstance(source, Path):
            copy_deck(path, source)
        else:
            body = build(
                source,
                values,
                config.get("charge", 0),
                config.get("multiplicity", 1),
                ranks=plan.ranks,
            )
            (path / "calculation.inp").write_text(body)
        for name in config.get("files", []):
            p = base / name
            if p.is_symlink() or not p.is_file() or (path / p.name).exists():
                raise ValueError("Check companion files")
            shutil.copyfile(p, path / p.name)
        rows.append({"case": i, "directory": path.name, "settings": values, "state": "prepared"})
    if not rows:
        raise ValueError("Empty calculation series")
    if not prepare and target != "Local":
        from vibe_cp2k_site import check, submit

        for row in rows:
            check(dest / row["directory"], plan, target)
    if not prepare and target == "Local":
        for row in rows:
            path = dest / row["directory"]
            from .model_store import prepare as weights

            weights((path / "calculation.inp").read_text(), path)
            preflight(path)

    def launch(row):
        folder = dest / row["directory"]
        try:
            if not prepare:
                if target == "Local":
                    row.update(state="completed", **local(folder, plan))
                else:
                    row.update(
                        state="submitted",
                        job=str(submit(folder, plan, target, dest.name + "-" + folder.name)),
                    )
        except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
            row.update(state="failed", reason=str(exc))
        receipt = dest / (folder.name + ".json")
        receipt.write_text(json.dumps(row, indent=2, allow_nan=False))
        return row

    with ThreadPoolExecutor(max_workers=parallel if target == "Local" else 1) as pool:
        results = list(pool.map(launch, rows))
    report = {
        "target": target,
        "cases": results,
        "energy_Ha": [r.get("energy_Ha") for r in results],
    }
    output = dest / "series.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False))
    if any(row["state"] == "failed" for row in rows):
        raise RuntimeError(f"Some cases failed. Check {output} before resubmitting")
    return report


def run(args):
    src = args.series.absolute()
    if args.o == "calculation.out":
        raise ValueError("Choose a new series output directory")
    plan = Plan(args.mpi, args.omp, args.memory_mb, args.minutes)
    return execute(
        json.loads(src.read_text()),
        src.parent,
        args.o,
        plan,
        args.target,
        args.parallel,
        args.prepare_only,
    )
