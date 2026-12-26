"""Recognize native Sketcher Quickstep jobs and publish their verified QVF."""

import hashlib
import io
import math
import os
import re
import tempfile
from pathlib import Path

import numpy as np

from .archive import validate_archive
from .sketch_orbitals import NATIVE_NAME, PRINT_DECK, RUNS, with_orbitals

# This limit applies to the small writer input only, never the CP2K log.
_DECK_LIMIT = 32 * 1024 * 1024
_FRAME = re.compile(
    r'Lattice="([^"]+)" Properties=species:S:1:pos:R:3 pbc="([^"]+)" '
    r"Step=(\d+) Time=\S+ Energy=(\S+)"
)


def _deck(folder, project, run):
    # CP2K can truncate "Input file name". Recompute Sketcher's project token
    # from the original stem and exact deck, never a path taken from stdout.
    matches = []
    for path in folder.glob("*_cp2k_pbe_*.inp"):
        if path.is_symlink() or not path.is_file() or path.stat().st_size > _DECK_LIMIT:
            continue
        deck = path.read_bytes()
        key = f"  PROJECT {project}\n".encode()
        if deck.count(key) != 1 or f"  RUN_TYPE {run}\n".encode() not in deck:
            continue
        original = deck.replace(key, f"  PROJECT {path.stem}\n".encode(), 1)
        if "vsk_" + hashlib.sha256(original).hexdigest()[:32] == project:
            matches.append(deck.decode())
    if len(matches) != 1:
        raise ValueError("No unique matching native Sketcher input")
    return matches[0]


def _lines(log):
    """Stream CP2K records. Do not allocate an unbounded line from a damaged file."""
    with log.open("rb") as stream:
        while raw := stream.readline(1024 * 1024):
            if len(raw) == 1024 * 1024 and not raw.endswith(b"\n"):
                raise ValueError("Invalid CP2K record exceeding 1 MiB")
            yield raw.decode("utf-8", errors="replace")


def _records(lines, symbols, periodic):
    """Check all printed frames. The final SCF may repeat an optimized geometry."""
    step = -1
    energy = None
    previous = ""
    for line in lines:
        if line.lstrip().startswith("ENERGY| Total FORCE_EVAL"):
            energy = float(line.split()[-1])
        if not line.startswith("Lattice="):
            previous = line
            continue
        header = _FRAME.fullmatch(line.strip())
        if not header or previous.strip() != str(len(symbols)):
            raise ValueError("Bad Sketcher EXTXYZ frame")
        cell, flags, number, value = header.groups()
        if flags != ("T T T" if periodic else "F F F") or int(number) <= step:
            raise ValueError("Inconsistent periodicity or step in Sketcher EXTXYZ")
        if energy is None or not math.isclose(energy, float(value), rel_tol=0, abs_tol=1e-7):
            raise ValueError("Sketcher frame and CP2K energy disagree")
        step = int(number)
        lattice = np.asarray(cell.split(), dtype=float).reshape(3, 3)
        raw = [next(lines, "") for _ in symbols]
        rows = [row.split() for row in raw]
        if any(len(row) != 4 for row in rows) or [row[0] for row in rows] != symbols:
            raise ValueError("Sketcher EXTXYZ atom order changed")
        xyz = np.asarray([row[1:] for row in rows], dtype=float)
        if (
            not np.isfinite(lattice).all()
            or not np.isfinite(xyz).all()
            or not math.isfinite(energy)
        ):
            raise ValueError("Non-finite Sketcher EXTXYZ data")
        if periodic and np.linalg.det(lattice) <= 0:
            raise ValueError("Invalid Sketcher EXTXYZ cell")
        yield step, xyz, lattice, energy, previous + line + "".join(raw)
        energy = None
        previous = ""
    if step < 0 or energy is not None:
        raise ValueError("Missing final Sketcher optimization frame")


def _frames(text, symbols, periodic):
    for _, xyz, lattice, energy, _ in _records(io.StringIO(text), symbols, periodic):
        yield xyz, lattice, energy


# Retain CP2K's own records for the QVF structure reader and per-frame basis checks.
_KEEP = (
    "CELL| Vector",
    "CELL| Periodicity",
    "QS| Method:",
    "DFT| Charge",
    "DFT| Number of spin states",
    "Number of electrons:",
    "Number of orbital functions:",
    "BRILLOUIN|",
    "PROGRAM STARTED AT",
    "OPT| Step number",
)
_ID = re.compile(
    r"^ *(CP2K\| version string:|GLOBAL\| Project name|GLOBAL\| Run type|CP2K\| Input file name) +(\S+)"
)


def _scan(log, summary):
    """Read to EOF before accepting a final result, even after the completion banner."""
    headers = {}
    converged = last = completed = end = ""
    coords = False
    started = False
    opt = False
    with summary.open("w", encoding="utf-8") as out:
        for line in _lines(log):
            text = line.lstrip()
            if "ABORT" in line or "SCF run NOT converged" in line:
                raise ValueError("Unsuccessful native CP2K run")
            if match := _ID.match(line):
                if match[1] in headers or end:
                    raise ValueError("Expected one native CP2K calculation")
                headers[match[1]] = line
            elif "PROGRAM ENDED AT" in line:
                if end or not last or line.count("PROGRAM ENDED AT") != 1:
                    raise ValueError("Unexpected CP2K completion marker")
                end = line
            elif "PROGRAM STARTED AT" in line:
                if started or end:
                    raise ValueError("Repeated CP2K run")
                started = True
            elif "SCF run converged in" in line:
                converged = line
            elif re.search(r"(?:GEOMETRY|CELL) OPTIMIZATION COMPLETED", line):
                completed = line
            elif text.startswith("ENERGY| Total FORCE_EVAL"):
                if not converged or end or not math.isfinite(float(line.split()[-1])):
                    raise ValueError("Invalid or unconverged CP2K energy")
                last = completed + converged + line
                converged = ""
            elif text.startswith("MODULE QUICKSTEP: ATOMIC COORDINATES IN ANGSTROM"):
                coords = True
            elif coords and text and not (text[0].isdigit() or text.startswith("Atom")):
                coords = False
            if text.startswith("OPT| Step number"):
                opt = True
            if text.startswith("KPOINT_MO_DUMP|"):
                # The initial evaluation has no EXTXYZ record in the native writer.
                if opt or headers.get("GLOBAL| Run type", "").split()[-1:] == ["ENERGY"]:
                    out.write(line)
                continue
            if (
                coords
                or text.startswith(_KEEP)
                or _ID.match(line)
                or any(
                    flag in line
                    for flag in (
                        "PROGRAM STARTED AT",
                        "PROGRAM ENDED AT",
                        "SCF run converged in",
                        "ENERGY| Total FORCE_EVAL",
                        "OPTIMIZATION COMPLETED",
                    )
                )
            ):
                out.write(line)
    name = headers.get("GLOBAL| Project name", "").split()[-1:]
    run = headers.get("GLOBAL| Run type", "").split()[-1:]
    if not name or not NATIVE_NAME.fullmatch(name[0]) or not run or run[0] not in RUNS:
        return None
    if not end or converged:
        raise ValueError("Incomplete native CP2K result")
    staged = headers.get("CP2K| Input file name", "").split()[-1:] == [PRINT_DECK]
    return name[0], run[0], staged, "".join(headers.values()) + last, end


def _spool(log, work, project, symbols, periodic):
    """Translate EXTXYZ to the shared trajectory spool without inventing MD times."""
    xyz = work / f"{project}-pos-1.xyz"
    cell = work / f"{project}-1.cell"
    with xyz.open("w") as out, cell.open("w") as cells:
        cells.write("# step placeholder A B C volume\n")
        for i, (step, pos, lattice, energy, raw) in enumerate(
            _records(_lines(log), symbols, periodic), 1
        ):
            if step != i:
                raise ValueError("Missing native optimization step")
            out.write(f"{len(symbols)}\n i = {step}, E = {energy}\n")
            for symbol, row in zip(symbols, pos, strict=True):
                print(symbol, *row, file=out)
            if periodic:
                print(step, 0, *lattice.ravel(), np.linalg.det(lattice), file=cells)
    if not periodic:
        cell.unlink()
    return xyz, step, raw, pos, lattice


def _orbital_files(folder, work, project, count, kp):
    # CP2K prints the initial evaluation as _0 and the final one as _l.
    # Preserve both final calculations, even for equal printed positions.
    ext = "mokp" if kp else "molden"
    for step in range(1, count + 1):
        prefix = f"{project}-orbitals-1_"
        number = "l" if step == count else step
        source = folder / f"{prefix}{number}.{ext}"
        if source.is_symlink() or not source.is_file():
            raise ValueError(f"Missing native orbital file {source.name}")
        (work / f"{prefix}{step}.{ext}").hardlink_to(source)


def export(log: Path, *, expected=None):
    """Verify the original native input, optimization and optional orbital print deck."""
    output = log.with_suffix(".qvf")
    if os.path.lexists(output) or log.is_symlink() or not log.is_file():
        return
    original = log.stat()
    with tempfile.TemporaryDirectory(dir=log.parent, prefix=".result-") as tmp:
        work = Path(tmp)
        summary = work / log.name
        info = _scan(log, summary)
        if info is None:
            return
        project, run, electronic, evidence, end = info
        deck = _deck(log.parent, project, run)
        if expected is not None and expected != deck:
            raise ValueError("Staged CP2K input differs from the native Sketcher deck")
        if electronic:
            staged = log.parent / PRINT_DECK
            body = with_orbitals(deck, run)
            if (
                staged.is_symlink()
                or not staged.is_file()
                or staged.stat().st_size != len(body.encode())
                or staged.read_bytes() != body.encode()
            ):
                raise ValueError("Native orbital print deck has changed")
        from qvf.convert import import_cp2k_out
        from vibesketcher.document.cp2k_results import read_output
        from vibesketcher.document.results import MAX_RESULT_BYTES
        from vibeviewer.qvf import QVFReader

        archive = work / "structure.qvf"
        # Preserve the full set of single-point observables in ordinary logs.
        small = original.st_size <= MAX_RESULT_BYTES
        import_cp2k_out(log if small else summary, archive)
        with QVFReader(archive) as reader:
            initial = reader.read_structure()
        symbols = [a.symbol for a in initial.atoms]
        coords = re.search(r"&COORD\s+SCALED (?:TRUE|FALSE)\n(.*?)&END COORD", deck, re.DOTALL)
        if not coords:
            raise ValueError("Missing native Sketcher coordinates")
        requested = coords[1].splitlines()
        if symbols != [row.split()[0] for row in requested if row.strip()]:
            raise ValueError("CP2K atom sequence differs from the native input")
        periodic = any(initial.pbc)
        if periodic != ("PERIODIC XYZ" in deck):
            raise ValueError("CP2K periodicity differs from the native input")
        if run != "ENERGY":
            xyz, count, final, pos, lattice = _spool(log, work, project, symbols, periodic)
            evidence += final
        data = (evidence + end).encode()
        result = read_output(log.read_bytes() if small else data, deck, symbols, periodic=periodic)
        if run != "ENERGY":
            from .trajectory import pack

            if not np.array_equal(pos, result.xyz) or not np.array_equal(lattice, result.lattice):
                raise ValueError("Final geometry differs from Sketcher")
            if electronic:
                _orbital_files(log.parent, work, project, count, "&KPOINTS" in deck)
            archive = work / "optimization.qvf"
            pack(summary, xyz, archive, positions_only=not electronic, native_steps=True)
        elif electronic:
            from .queue_adapter import orbital_source
            from .volumes import pack as pack_fields

            source = orbital_source(log.parent, project, body, False)
            if not source or source.is_symlink() or not source.is_file():
                raise ValueError("Missing native orbital export")
            pack_fields(
                archive,
                summary,
                project=project,
                folder=log.parent,
                source=source,
                auto=False,
                body=body,
            )
            with QVFReader(archive) as reader:
                reader.get_section("wf")
        validate_archive(archive)
        current = log.stat()
        if any(
            getattr(current, key) != getattr(original, key)
            for key in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        ):
            raise ValueError("CP2K output changed during import")
        if not small:
            compact = log.with_name(log.stem + "-result.out")
            source = work / "verified.out"
            source.write_bytes(data)
            if not os.path.lexists(compact):
                compact.hardlink_to(source)
            elif (
                compact.is_symlink()
                or not compact.is_file()
                or compact.stat().st_size != len(data)
                or compact.read_bytes() != data
            ):
                raise FileExistsError(compact)
        output.hardlink_to(archive)
