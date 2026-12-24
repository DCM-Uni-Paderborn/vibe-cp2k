"""Find installed CP2K commands and data without probing untrusted job folders."""

import os
import shutil
import sys
from pathlib import Path


def executable(name):
    candidate = Path(name).expanduser()
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return candidate.absolute()


def commands(suite, local, env=None):
    env = os.environ if env is None else env
    names = ("cp2k", "cp2k.psmp", "cp2k.popt", "cp2k.ssmp", "cp2k.sopt")
    if env.get("CP2K_EXECUTABLE"):
        value = env["CP2K_EXECUTABLE"]
        return [Path(shutil.which(value, path=env.get("PATH")) or value).expanduser().absolute()]
    folders = []
    if local:
        folders.append(suite / "bin")
    if env.get("CP2K_ROOT"):
        folders.append(Path(env["CP2K_ROOT"]).expanduser() / "bin")
    folders.extend(Path(f) for f in env.get("PATH", "").split(os.pathsep) if Path(f).is_absolute())
    folders.extend(
        [
            Path(sys.prefix) / "bin",
            Path("/opt/homebrew/bin"),
            Path("/usr/local/bin"),
            Path("/usr/bin"),
        ]
    )
    found = {}
    for folder in dict.fromkeys(folders):
        for name in names:
            path = executable(folder / name)
            if path:
                found.setdefault(path.resolve(), path)
    return list(found.values())


def data_dir(engine, suite, local, env=None):
    env = os.environ if env is None else env
    if env.get("CP2K_DATA_DIR"):
        return Path(env["CP2K_DATA_DIR"]).expanduser().absolute()
    choices = []
    if local and engine == suite / "bin/cp2k":
        choices.append(suite.parent / "cp2k-portable/share/cp2k/data")
        choices.append(suite.parent / "cp2k-master-tblite/share/cp2k/data")
    roots = [engine.parent.parent, engine.resolve().parent.parent]
    if env.get("CP2K_ROOT"):
        roots.append(Path(env["CP2K_ROOT"]).expanduser())
    for root in dict.fromkeys([*roots, Path(sys.prefix), Path("/usr/local"), Path("/usr")]):
        choices.extend([root / "share/cp2k/data", root / "share/cp2k", root / "data"])
    return next(
        (d for d in choices if (d / "BASIS_MOLOPT").is_file() and (d / "GTH_POTENTIALS").is_file()),
        choices[0],
    )


def mpi_command(launcher, ranks):
    """Select local MPI syntax for Open MPI and MPICH-compatible launchers."""
    import subprocess

    result = subprocess.run(
        [str(launcher), "--version"], check=False, capture_output=True, timeout=10, text=True
    )
    command = [str(launcher), "-np", str(ranks)]
    if any(v in (result.stdout + result.stderr).lower() for v in ("open mpi", "openrte", "prrte")):
        command += ["--host", f"localhost:{ranks}", "--bind-to", "none"]
    return command
