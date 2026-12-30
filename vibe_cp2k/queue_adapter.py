"""Portable local vq entry points. All calculation data stay in the job directory."""

import os
import re
import subprocess
import sys
from pathlib import Path

from .provenance import input_text, orbital_requests
from .runtime import ENGINE


def results(inp=None, log=None, *, density=False):
    """Single post-run entry for the CLI, vq and desktop. Never fail a finished job."""
    try:
        if (
            inp is None
            and log is None
            and not any(os.path.lexists(name) for name in ("calculation.inp", "calculation.out"))
        ):
            from .sketch_results import export

            export(Path("cp2k.out"))
            return
        inp = Path("calculation.inp") if inp is None else Path(inp)
        log = Path("calculation.out") if log is None else Path(log)
        if inp.is_file() and log.is_file() and not log.is_symlink():
            collect(inp, log, density=density)
    except Exception as exc:  # noqa: BLE001 - optional postprocessing cannot fail a finished job
        print(f"QVF export unavailable ({exc}). Keeping the original CP2K files.", file=sys.stderr)


def orbital_source(folder, project, body, density):
    """Recognize the requested print key, not unrelated files from another run."""
    for tag, keys in orbital_requests(body):
        name = keys.get("FILENAME", "")
        if tag == "QVF":
            if re.fullmatch(r"=[a-zA-Z0-9_-][a-zA-Z0-9_.-]*\.qvf", name):
                return folder / name[1:]
            continue
        suffix = ".mokp" if tag == "MO_KP" else ".molden"
        if name.startswith("="):
            if not re.fullmatch(r"=[a-zA-Z0-9_.-]+", name) or name in {"=.", "=.."}:
                raise ValueError("Use a simple orbital filename")
            return folder / name[1:]
        if name and not re.fullmatch(r"[a-zA-Z0-9_.-]+", name):
            raise ValueError("Use a simple orbital prefix")
        prefix = project + ("-" + name if name else "")
        candidates = [
            p
            for p in folder.glob(prefix + "*" + suffix)
            if p.is_file()
            and not p.is_symlink()
            and (p.stem == prefix or p.stem.startswith(prefix + "-"))
        ]
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            raise ValueError("Ambiguous orbital files. Use a fresh calculation directory.")
    if density:
        return folder / (project + "-RESTART.wfn")
    return None


def collect(inp, log, *, density=False):
    import tempfile

    from qvf.convert import import_cp2k_out

    from .trajectory import import_positions
    from .trajectory import pack as pack_trajectory
    from .volumes import pack

    body = input_text(inp)
    density = density or bool(re.search(r"(?im)^\s*#\s*VIBE_CP2K\s+DENSITY_MATRIX\s*$", body))
    # CP2K writes output files relative to the job working directory.
    folder = log.parent
    project = None
    run = None
    done = 0
    failed = band = coords = False
    with log.open(errors="replace") as stream:
        for line in stream:
            if "GLOBAL|" in line:
                if m := re.search(r"GLOBAL\| Project name\s+(\S+)", line):
                    project = m[1]
                if m := re.search(r"GLOBAL\| Run type\s+(\S+)", line):
                    run = m[1]
            coords |= "ATOMIC COORDINATES IN ANGSTROM" in line.upper()
            done += int("PROGRAM ENDED AT" in line)
            failed |= "SCF run NOT converged" in line or "[ABORT]" in line
            band |= "Band task converged" in line
    if done != 1 or failed:
        return
    if "# VIBE_CP2K BSE_VECTORS" in body or re.search(
        r"(?im)^\s*PRINT_SIGNED_VECTORS\s+(T|TRUE|ON|YES|1)\b", body
    ):
        import numpy as np

        from .bse_dynamics import vectors

        archive = folder / "exciton.npz"
        if not os.path.lexists(archive):
            data = vectors(log.read_text(errors="replace"))
            with archive.open("xb") as stream:
                np.savez_compressed(stream, **data)
    project = project or "calculation"
    if run == "MD" and "# VIBE_CP2K SIRIUS_FIELDS PW" in body:
        from .pw_series import direct

        direct(log, project)
        return
    if run is None and re.search(r"(?im)^\s*RUN_TYPE\s+TMC\b", body):
        run = "TMC"
    if re.fullmatch(r"vsk_[0-9a-f]{32}", project) and any(folder.glob("*_cp2k_pbe_*.inp")):
        from .sketch_results import export

        export(log, expected=body)
        return
    if not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", project):
        raise ValueError("Use simple project names for automatic QVF conversion")
    if run == "MIMIC":
        from . import coupling

        if params := coupling.settings(body):
            coupling.convert(log, params)
        return
    if run in ("BSSE", "NEGF", "MC", "TMC", "TAMC"):
        from .run_results import convert

        convert(run, body, log, project)
        return
    if (
        folder.resolve() == Path.cwd()
        and Path("active.molden").is_file()
        and Path("solver.json").is_file()
    ):
        from .embedding import embedded

        if not os.path.lexists("embedded.qvf"):
            embedded(Path.cwd())
    if (
        band
        and folder.resolve() == Path.cwd()
        and Path("calculation-FINAL-1.xyz").is_file()
        and not os.path.lexists("calculation-band.qvf")
    ):
        from .reports import final_path

        final_path()
    if run == "PINT":
        from .pint import polymer

        centroids = polymer(log, project, body)
        if len(centroids) == 1 and not os.path.lexists(log.with_suffix(".qvf")):
            log.with_suffix(".qvf").hardlink_to(centroids[0])
        if centroids or any(folder.glob(project + "-centroid-pos-*.qvf")):
            return
    if (
        run in ("ENERGY", "ENERGY_FORCE")
        and not coords
        and re.search(r"(?im)^\s*METHOD\s+(?:MIXED|EMBED)\s*$", body)
    ):
        from .subsystems import archive

        primary = log.with_suffix(".qvf")
        if not os.path.lexists(primary):
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                source = Path(tmp) / "system.qvf"
                archive(body, log.read_text(errors="replace"), folder, project, source)
                primary.hardlink_to(source)
    if run not in ("MD", "GEO_OPT", "CELL_OPT", "BAND", "EHRENFEST_DYN", "MIMIC") and coords:
        primary = log.with_suffix(".qvf")
        if not os.path.lexists(primary):
            with tempfile.TemporaryDirectory(dir=folder, prefix=".result-") as work:
                tmp = Path(work) / "result.qvf"
                from .forcefield import atomic_log

                import_cp2k_out(atomic_log(log, body, work), tmp)
                if run == "RT_PROPAGATION" and "# vibe-cp2k delta pulse" in body:
                    from vibeviewer.qvf import QVFReader

                    from .archive import validate_archive
                    from .observables import attach
                    from .special import realtime
                    from .volumes import builder_for

                    with QVFReader(tmp) as reader:
                        builder = builder_for(reader)
                        attach(builder, realtime(body, log.read_text(errors="replace")))
                        tmp = Path(work) / "pulse.qvf"
                        builder.write(tmp)
                        validate_archive(tmp)
                if run in (
                    "ENERGY",
                    "ENERGY_FORCE",
                    "VIBRATIONAL_ANALYSIS",
                    "LR",
                    "LINEAR_RESPONSE",
                    "MTLR",
                ):
                    source = orbital_source(folder, project, body, density)
                    pack(
                        tmp,
                        log,
                        density=density,
                        project=project,
                        folder=folder,
                        source=source,
                        auto=False,
                        body=body,
                    )
                primary.hardlink_to(tmp)
    for xyz in sorted(folder.glob(project + "-pos-[0-9]*.xyz")):
        target = xyz.with_suffix(".qvf")
        if not xyz.is_file() or xyz.is_symlink() or os.path.lexists(target):
            continue
        if run in ("MD", "GEO_OPT", "CELL_OPT", "EHRENFEST_DYN"):
            electronic = any(
                keys.get("FILENAME") == "orbitals" for _, keys in orbital_requests(body)
            )
            pack_trajectory(
                log, xyz, target, density=density, positions_only=not electronic, body=body
            )
        else:
            import_positions(log, xyz, target)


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
        return result.returncode
    if "-i" in args:
        from .sketch_orbitals import arguments

        args = arguments(args)
    os.execv(ENGINE, [str(ENGINE), *args])
