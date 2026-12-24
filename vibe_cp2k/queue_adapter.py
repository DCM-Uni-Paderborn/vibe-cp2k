"""Portable local vq entry points. All calculation data stay in the job directory."""

import os
import re
import subprocess
import sys
from pathlib import Path

from .runtime import ENGINE


def results():
    """Add QVF archives without replacing existing results or hiding the CP2K exit status."""
    from qvf.convert import import_cp2k_out

    from .trajectory import import_positions

    inp, log = Path("calculation.inp"), Path("calculation.out")
    if not inp.is_file() or not log.is_file():
        return
    text = log.read_text(errors="replace")
    if "PROGRAM ENDED AT" not in text:
        return

    def attempt(action, *args, **kwargs):
        try:
            action(*args, **kwargs)
            return True
        except Exception as exc:  # noqa: BLE001 - a postprocessor cannot fail a finished job
            print(f"QVF export unavailable ({exc}). Keeping native CP2K files.", file=sys.stderr)
            return False

    if Path("active.molden").is_file() and Path("solver.json").is_file():
        from .embedding import embedded

        if not os.path.lexists("embedded.qvf"):
            attempt(embedded, Path.cwd())
    primary = Path("calculation.qvf")
    if (
        not os.path.lexists(primary)
        and "ATOMIC COORDINATES IN ANGSTROM" in text.upper()
        and attempt(import_cp2k_out, log, primary)
        and re.search(r"(?m)GLOBAL\| Run type +(ENERGY(_FORCE)?|VIBRATIONAL_ANALYSIS) *$", text)
        and "SCF run NOT converged" not in text
    ):
        from .volumes import pack

        attempt(pack)
    if (
        Path("calculation-FINAL-1.xyz").is_file()
        and "Band task converged" in text
        and not os.path.lexists("calculation-band.qvf")
    ):
        from .reports import final_path

        attempt(final_path)
    for xyz in Path.cwd().glob("*-pos-[0-9]*.xyz"):
        target = xyz.with_suffix(".qvf")
        if not xyz.is_file() or xyz.is_symlink() or os.path.lexists(target):
            continue
        if re.search(r"(?m)GLOBAL\| Run type +MD *$", text) and re.search(
            r"(?i)FILENAME +orbitals", inp.read_text()
        ):
            from .trajectory import pack as pack_trajectory

            attempt(pack_trajectory, log, xyz, target)
        if not os.path.lexists(target):
            attempt(import_positions, log, xyz, target)


def runner():
    """vq can register this executable as cp2k, with no external helper scripts."""
    args = sys.argv[1:]
    if args[:1] == ["--vibe-parallel"]:
        if len(args) < 3:
            raise SystemExit("Expected MPI ranks and OpenMP threads")
        command = Path(sys.executable).with_name("vibe-cp2k")
        result = subprocess.run(
            [command, "--mpi", args[1], "--omp", args[2], *args[3:]], check=False
        )
        if not result.returncode:
            results()
        return result.returncode
    os.execv(ENGINE, [str(ENGINE), *args])
