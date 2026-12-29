"""Write QVF v1 from a CP2K single point or a workflow. Standard library only.

Run this file directly on a compute node without installing a Python package.
For wavefunctions use a CP2K build with the optional native DFT print key
or the orbital converters in vibe-cp2k. Never infer them from energies.
"""

import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
import tempfile
import uuid
import zipfile
from pathlib import Path


def encoded(obj):
    return json.dumps(obj, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode()


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(target, report, structure=None, *, source=None, extra=()):
    """Atomically publish a new ZIP archive. Preserve existing files on errors."""
    target = Path(target)
    manifest = {
        "qvf_version": 1,
        "source": source
        or {
            "program": "vibe-cp2k",
            "version": "1.0.0rc1",
            "calculation": report.get("protocol", "CP2K"),
        },
        "extensions": {"x_cp2k": {"critical": False, "version": "1.0"}},
        "sections": [],
    }
    if structure and isinstance(report.get("total_Ha"), (float, int)):
        manifest["energies"] = {"total": {"value": report["total_Ha"], "units": "hartree"}}
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        path = Path(tmp) / "archive"
        with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as z:

            def add(sid, kind, name, data, **meta):
                member = f"sections/{sid}/{name}.json"
                buf = encoded(data)
                z.writestr(member, buf)
                entry = {
                    "path": member,
                    "format": "json",
                    "sha256": hashlib.sha256(buf).hexdigest(),
                }
                manifest["sections"].append(dict(id=sid, kind=kind, members={name: entry}, **meta))

            attrs = {}
            if structure:
                add("structure", "structure", "structure", structure)
                attrs["structure_ref"] = "structure"
            add(
                "cp2k_results",
                "x_cp2k.analysis",
                "metadata",
                report,
                critical=False,
                label="CP2K observables",
                **attrs,
            )
            if structure and report.get("method") == "Quickstep" and "forces_Ha_bohr" in report:
                rows = report["forces_Ha_bohr"]
                if len(rows) != len(structure["atoms"]):
                    raise ValueError("Check number of forces")
                buf = b"".join(struct.pack("<3d", *(-float(x) for x in row)) for row in rows)
                member = "sections/forces/gradient.bin"
                z.writestr(member, buf)
                entry = {
                    "path": member,
                    "format": "binary",
                    "dtype": "float64",
                    "shape": [len(rows), 3],
                    "sha256": hashlib.sha256(buf).hexdigest(),
                }
                manifest["sections"].append(
                    {
                        "id": "forces",
                        "kind": "forces",
                        "structure_ref": "structure",
                        "members": {"gradient": entry},
                    }
                )
            for section in extra:
                manifest["sections"].append(section(z))
            z.writestr("manifest.json", encoded(manifest))
        target.hardlink_to(path)
    return target


def single_point(log, destination):
    """Read the printed geometry of a single completed Quickstep evaluation."""
    log = Path(log)
    text = log.read_text(errors="replace")
    runs = re.findall(r"(?m)^\s*GLOBAL\| Run type\s+(\S+)", text)
    energies = re.findall(r"(?m)^\s*ENERGY\| Total FORCE_EVAL .*?energy \[hartree\]\s+(\S+)", text)
    if (
        runs not in (["ENERGY"], ["ENERGY_FORCE"])
        or len(energies) != 1
        or "PROGRAM ENDED AT" not in text
        or "SCF run NOT converged" in text
        or "[ABORT]" in text
    ):
        raise ValueError("Provide one completed, converged single point with MEDIUM printing")
    body = text.split("MODULE QUICKSTEP: ATOMIC COORDINATES IN ANGSTROM")
    if len(body) != 2:
        raise ValueError("Expected one printed Quickstep coordinate table")
    atoms = []
    for line in body[1].splitlines():
        row = line.split()
        if len(row) >= 7 and row[0].isdigit() and row[3].isdigit():
            if int(row[0]) != len(atoms) + 1 or not re.fullmatch("[A-Z][a-z]?", row[2]):
                raise ValueError("Check element labels and atom order")
            atoms.append(
                {
                    "atomic_number": int(row[3]),
                    "symbol": row[2],
                    "position": list(map(float, row[4:7])),
                }
            )
        elif atoms:
            break
    if not atoms:
        raise ValueError("Missing coordinates")
    periodic = re.findall(r"(?m)^\s*CELL\| Periodicity\s+(\w+)", text)
    if len(periodic) != 1:
        raise ValueError("Expected one CP2K cell")
    pbc = [a in periodic[0] for a in "XYZ"]
    structure = {"atoms": atoms, "pbc": pbc, "dimensionality": sum(pbc)}
    if any(pbc):
        cell = re.findall(r"CELL\| Vector ([abc]) \[angstrom\]:\s+(\S+)\s+(\S+)\s+(\S+)", text)
        if [r[0] for r in cell] != list("abc"):
            raise ValueError("Incomplete cell")
        structure["lattice_vectors"] = [list(map(float, row[1:])) for row in cell]
    report = {
        "method": "Quickstep",
        "run_type": runs[0],
        "total_Ha": float(energies[0]),
        "log_sha256": digest(log),
        "geometry_source": "printed CP2K coordinates and cell (limited precision)",
    }
    version = re.search(r"CP2K\| version string:\s+CP2K version ([^\n]+)", text)
    source = {
        "program": "CP2K",
        "version": version[1].strip() if version else "unknown",
        "calculation": runs[0],
    }
    if runs == ["ENERGY_FORCE"]:
        if "FORCES| Atomic forces [hartree/bohr]" in text:
            rows = re.findall(
                r"(?m)^[ \t]*FORCES\|[ \t]+(\d+)[ \t]+(\S+)[ \t]+(\S+)[ \t]+(\S+)[ \t]+\S+[ \t]*$",
                text,
            )
            if len(rows) != len(atoms) or any(int(r[0]) != i + 1 for i, r in enumerate(rows)):
                raise ValueError("Check printed atom order and force count")
            report["forces_Ha_bohr"] = [list(map(float, row[1:])) for row in rows]
            return write(destination, report, structure, source=source)
        table = text.split("ATOMIC FORCES in [a.u.]")
        if len(table) != 2:
            raise ValueError("Request FORCE_EVAL / PRINT / FORCES to the log")
        rows = re.findall(
            r"(?m)^[ \t]*(\d+)\s+\d+\s+([A-Za-z]+)[ \t]+(\S+)[ \t]+(\S+)[ \t]+(\S+)[ \t]*$",
            table[1].split("SUM OF ATOMIC FORCES")[0],
        )
        if len(rows) != len(atoms) or any(
            int(r[0]) != i + 1 or r[1] != a["symbol"]
            for i, (r, a) in enumerate(zip(rows, atoms, strict=True))
        ):
            raise ValueError("Forces do not match coordinates")
        report["forces_Ha_bohr"] = [list(map(float, row[2:])) for row in rows]
    return write(destination, report, structure, source=source)


def native(executable, deck, log, dest, *, spinors=False, density=True, orbitals="ALL"):
    """Use a native writer only when explicitly selected and advertised."""
    version = subprocess.run(
        [executable, "--version"], capture_output=True, check=True, text=True
    ).stdout
    if not re.search(r"(?m)^\s*cp2kflags:.*\bqvf\b", version):
        raise ValueError("CP2K does not advertise native QVF. Use the log converter or vibe-cp2k.")
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*\.qvf", dest.name):
        raise ValueError("Choose a simple QVF filename")
    text = deck.read_text()
    hit = list(re.finditer(r"(?im)^[ \t]*&DFT[ \t]*$", text))
    if len(hit) != 1 or re.search(r"(?im)^\s*(&QVF\b|@|RUN_TYPE\s+(?!ENERGY(?:_FORCE)?\b))", text):
        raise ValueError("Use one inline DFT single point without an existing QVF print key")
    if orbitals not in ("ALL", "OCCUPIED"):
        raise ValueError("Check the native QVF orbital selection")
    if spinors and (orbitals != "ALL" or not re.search(r"(?im)^\s*&SOC\b", text)):
        raise ValueError("Native spinors require DFT/SOC and all orbitals")
    if re.search(r"(?im)^\s*&KPOINTS\b", text) and not re.search(
        r"(?im)^\s*FULL_GRID[ \t]+(?:T|ON|TRUE|YES|1)\b", text
    ):
        raise ValueError("Native QVF requires KPOINTS FULL_GRID T")
    name = "wavefunction-" + uuid.uuid4().hex + ".qvf"
    generated = dest.with_name(name)
    lines = text.splitlines()
    start = text[: hit[0].end()].count("\n")
    depth = 0
    idx = None
    for i, line in enumerate(lines[start + 1 :], start + 1):
        block = line.strip().upper()
        if block.startswith("&END"):
            if depth == 0:
                break
            depth -= 1
        elif block.startswith("&"):
            if depth == 0 and re.match(r"&PRINT\b", block):
                idx = i
            depth += 1
    key = f"&QVF ON\n FILENAME ={name}\n ORBITALS {orbitals}\n DENSITY_MATRIX {'T' if density else 'F'}\n SPINORS {'T' if spinors else 'F'}\n&END QVF"
    if idx is None:
        key = f"&PRINT\n{key}\n&END PRINT"
    lines.insert((idx if idx is not None else start) + 1, key)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        inp = Path(tmp).resolve() / "native.inp"
        inp.write_text("\n".join(lines) + "\n")
        subprocess.run(
            [executable, "-i", str(inp), "-o", str(log.resolve())], check=True, cwd=dest.parent
        )
    output = log.read_text(errors="replace")
    if (
        not generated.is_file()
        or "PROGRAM ENDED" not in output
        or "SCF run NOT converged" in output
        or "[ABORT]" in output
    ):
        raise ValueError("Native export incomplete")
    with zipfile.ZipFile(generated) as z:
        if z.testzip() or not any(
            s["kind"].startswith("wavefunction.")
            for s in json.loads(z.read("manifest.json"))["sections"]
        ):
            raise ValueError("Native output lacks an intact wavefunction")
    dest.hardlink_to(generated)
    generated.unlink()


def main():
    parser = argparse.ArgumentParser(
        description="Archive a finished CP2K Quickstep single point, or run one in its input directory"
    )
    parser.add_argument("source", type=Path, help="CP2K log, or an input deck with --engine")
    parser.add_argument("-o", type=Path, default=Path("result.qvf"))
    parser.add_argument("--engine", help="CP2K executable to run")
    parser.add_argument(
        "--native", action="store_true", help="Request native orbital export on a compatible build"
    )
    parser.add_argument(
        "--spinors", action="store_true", help="Include SOC coefficients in native output"
    )
    parser.add_argument(
        "--no-density", action="store_true", help="Skip the native AO density matrix"
    )
    parser.add_argument("--orbitals", choices=("ALL", "OCCUPIED"), help="Native orbitals to export")
    a = parser.parse_args()
    if not a.native and (a.spinors or a.no_density or a.orbitals):
        parser.error("Orbital controls require --native")
    if os.path.lexists(a.o):
        parser.error("Choose a new archive")
    log = a.source
    if a.engine:
        if a.o.resolve().parent != a.source.resolve().parent:
            parser.error("Write the archive beside the input")
        log = a.o.with_suffix(".out")
        if os.path.lexists(log):
            parser.error("Choose a new output name")
        if a.native:
            native(
                a.engine,
                a.source,
                log,
                a.o,
                spinors=a.spinors,
                density=not a.no_density,
                orbitals=a.orbitals or "ALL",
            )
            return
        subprocess.run(
            [a.engine, "-i", a.source.name, "-o", log.name], cwd=a.source.parent, check=True
        )
    elif a.native:
        parser.error("Supply --engine with --native")
    single_point(log, a.o)


if __name__ == "__main__":
    main()
