"""Submit user-prepared CP2K folders independently from the displayed molecule."""

import re
import shutil
import tempfile
from pathlib import Path

from .runtime import SUITE, Plan, limits

LIBRARY = SUITE.parents[1] / "examples/vibyverse/cp2k-inputs"
GENERATE = "Current structure"


def catalog():
    names = []
    if LIBRARY.is_dir():
        for path in LIBRARY.iterdir():
            primary = path / "calculation.inp"
            if (
                re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}", path.name)
                and not path.is_symlink()
                and primary.is_file()
                and not primary.is_symlink()
            ):
                names.append(path.name)
    cores, memory = limits()
    return {"names": sorted(names), "cpus": cores, "memory": memory}


def folder(name):
    if name not in catalog()["names"]:
        raise ValueError("Select an existing folder in examples/vibyverse/cp2k-inputs")
    return LIBRARY / name


def submit_to(name, plan: Plan, source, execution):
    """Keep local launchers compatible with the original three-argument API."""
    if execution == "Local":
        return submit(name, plan, source)
    from .targets import submit as remote

    return remote(folder(name), plan, execution, source, "cp2k-" + name)


def submit(name, plan: Plan, source):
    from vibeviewer import vq_client

    directory = folder(name)
    plan.validate()
    queue = vq_client.backend()
    binary = (queue.programs().get("cp2k") or {}).get("binary")
    if not binary:
        raise ValueError("Register the local CP2K launcher in vq")
    with tempfile.TemporaryDirectory(prefix="vibe-cp2k-") as work:
        for path in directory.rglob("*"):
            rel = path.relative_to(directory)
            if any(part.startswith(".") for part in rel.parts):
                continue
            if path.is_symlink() or not (path.is_dir() or path.is_file()):
                raise ValueError(f"Only regular files and folders are supported ({rel})")
            if str(rel) in (
                "calculation.out",
                "calculation.qvf",
                "stdout.log",
                "stderr.log",
                "_vq",
            ):
                raise ValueError(f"Use an input-only folder. Found {rel}")
            if path.is_file():
                dest = Path(work) / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dest)
        return plan.submit(queue, binary, work, source, "cp2k-" + name)
