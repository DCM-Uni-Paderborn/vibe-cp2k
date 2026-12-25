"""Topology and parameter input for classical CP2K calculations."""

import math
from pathlib import Path

from .quickstep import quoted, section, token


def charmm(o, symbols, axes, charge):
    """Use a CHARMM PSF for connectivity and atom types. Keep coordinates in the host."""
    if axes not in {"NONE", "XYZ"}:
        raise ValueError("Use Custom MM for partially periodic electrostatics")
    paths = []
    for name in (o.psf_path, o.prm_path):
        path = Path(name)
        if not path.is_absolute() or not path.is_file() or any(c in name for c in '"#!\n\r@$'):
            raise ValueError("Select absolute paths to a local PSF and CHARMM parameter file")
        paths.append(quoted(name))
    with Path(o.psf_path).open() as stream:
        header = stream.readline().split()
        if header not in (["PSF"], ["PSF", "EXT"]):
            raise ValueError("Expected a text PSF")
        count = next((int(line.split()[0]) for line in stream if "!NATOM" in line), None)
        if count != len(symbols):
            raise ValueError("PSF and structure atom counts differ")
        types = []
        charges = []
        labels = {}
        for i, sym in enumerate(symbols, 1):
            row = stream.readline().split()
            if len(row) < 8 or int(row[0]) != i or not row[5][0].isalpha():
                raise ValueError("Select an ordered, text PSF with named CHARMM types")
            kind = token(row[5])
            if not math.isfinite(float(row[7])) or float(row[7]) <= 0:
                raise ValueError("Check PSF atomic masses")
            masses = {
                "H": 1.008,
                "C": 12.011,
                "N": 14.007,
                "O": 15.999,
                "F": 18.998,
                "Na": 22.99,
                "Mg": 24.305,
                "Si": 28.085,
                "P": 30.974,
                "S": 32.06,
                "Cl": 35.45,
                "Ar": 39.948,
            }
            if sym in masses and abs(float(row[7]) - masses[sym]) > 0.6:
                raise ValueError(
                    f"Check PSF mass and element at atom {i}. Use Custom MM for isotope or redistributed masses."
                )
            if labels.setdefault(kind.upper(), sym) != sym:
                raise ValueError("A PSF type maps to multiple elements")
            types.append(kind)
            charges.append(float(row[6]))
        if not math.isclose(sum(charges), charge, abs_tol=1e-5):
            raise ValueError("PSF and structure charges differ")
    fmt = "PSF" if "EXT" in header else "UPSF"
    topo = f"CONN_FILE_FORMAT {fmt}\nCONN_FILE_NAME " + paths[0]
    params = section("FORCEFIELD", "PARMTYPE CHM", "PARM_FILE_NAME " + paths[1])
    ewald = (
        section("EWALD", "EWALD_TYPE SPME", "ALPHA 0.44", "GMAX 32", "O_SPLINE 6")
        if axes == "XYZ"
        else section("EWALD", "EWALD_TYPE NONE")
    )
    return section("MM", params, section("POISSON", ewald)), topo, types


def lj_row(element, epsilon, sigma, charge):
    from .core import SYMBOL_TO_Z

    values = list(map(float, (epsilon, sigma, charge)))
    if (
        element not in SYMBOL_TO_Z
        or not all(map(math.isfinite, values))
        or values[0] < 0
        or values[1] <= 0
    ):
        raise ValueError("Check element, nonnegative ε, positive σ and charge")
    return element + " " + " ".join(map(str, values))


def atomic_log(log, body, work):
    """The FIST table contains MM type names. Resolve explicit KIND/ELEMENT pairs only."""
    import re

    if not re.search(r"(?im)^\s*METHOD\s+FIST\b", body):
        return log
    mapping = {}
    for name, element in re.findall(
        r"(?im)^[ \t]*&KIND[ \t]+(\S+)\s+ELEMENT[ \t]+([a-z]+)\s+&END\b", body
    ):
        if mapping.setdefault(name.upper(), element) != element:
            raise ValueError("Inconsistent MM kind mapping")
    if not mapping:
        return log
    copy = Path(work) / "elements.out"
    table = False
    with log.open(errors="replace") as src, copy.open("w") as dst:
        for line in src:
            if "MODULE FIST: ATOMIC COORDINATES IN ANGSTROM" in line:
                table = True
            elif table and (m := re.match(r"(\s*\d+\s+\d+\s+)(\S+)(?=\s+[-+.\d])", line)):
                line = m[1] + mapping.get(m[2].upper(), m[2]) + line[m.end() :]
            elif table and line.strip() and "Atom Kind Name" not in line:
                table = False
            dst.write(line)
    return copy
