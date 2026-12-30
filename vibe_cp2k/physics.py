"""Conservative checks of explicit CP2K settings, scoped to each force evaluation."""

import re
from pathlib import Path

from .edit import Block, parse


def sections(parent, key):
    return [
        c
        for c in parent.children
        if isinstance(c, Block)
        and c.name == key
        and c.argument not in {"OFF", "F", "FALSE", ".FALSE.", "NO", "0"}
    ]


def child(parent, *keys):
    for key in keys:
        parent = next(iter(sections(parent, key)), Block())
    return parent


def values(parent, key):
    for line in parent.children:
        if isinstance(line, str) and line:
            word, *tail = line.split()
            if word == key and tail:
                yield [s.strip("\"'") for s in tail]


def first(parent, key, default=""):
    return next(values(parent, key), [default])[0]


def aliases(dft, symbol, name, basis):
    """Expand aliases from explicit installed libraries only. Never open user paths."""
    from .inputs import DATA, _index

    key = "BASIS_SET_FILE_NAME" if basis else "POTENTIAL_FILE_NAME"
    kind = "BASIS" if basis else "POTENTIAL"
    names = {name}
    for words in values(dft, key):
        lib = words[0]
        if Path(lib).name != lib or kind not in lib or not (DATA / lib).is_file():
            continue
        try:
            names.update(_index(lib).get((symbol, name), ()))
        except (OSError, UnicodeError):
            continue
    return {int(m[1]) for alias in names if (m := re.search(r"-Q(\d+)$", alias.upper()))}


def check_kind(kind, dft, prefix, notes):
    label = kind.argument
    symbol = first(kind, "ELEMENT", label).capitalize()
    pot = first(kind, "POTENTIAL")
    if not pot or child(kind, "POTENTIAL").name:
        return
    prefix += f" &KIND {label}: "
    xc = child(dft, "XC", "XC_FUNCTIONAL").argument
    if xc in {"PBE", "BLYP", "PADE"} and pot.startswith("GTH-") and pot.split("-")[1] != xc:
        notes.append(prefix + f"check the reference functional for {pot} with {xc}.")
    for words in values(kind, "BASIS_SET"):
        if len(words) > 1 and words[0] != "ORB":
            continue
        basis = words[-1]
        if pot == "ALL" and "GTH" in basis.split("-"):
            raise ValueError(
                prefix + f"{basis} is a pseudopotential basis. Use an all-electron basis with ALL."
            )
        bq = aliases(dft, symbol, basis, True)
        pq = aliases(dft, symbol, pot, False)
        if bq and pq and bq.isdisjoint(pq):
            raise ValueError(prefix + f"conflicting basis and potential valences ({basis} / {pot})")
        if len(bq) > 1 or len(pq) > 1:
            notes.append(prefix + "ambiguous valence. Select explicit q-qualified aliases.")


def inspect(text):
    """Reject explicit conflicts and return actionable, non-blocking review notes."""
    code = re.sub(r"(?m)[!#].*$", "", text).upper()
    if re.search(r"(?m)^\s*@|\$", code):
        return ["Preprocessor input. Check the expanded FORCE_EVAL blocks separately."]
    try:
        root = parse(code)
    except (ValueError, IndexError):
        # The native parser handles includes, continuation lines and abbreviated input.
        if re.search(r"(?m)^\s*&FORCE_EVAL\b", code) and not re.search(r"(?m)^\s*&END\b", code):
            raise ValueError("Incomplete CP2K section. Check &END delimiters.") from None
        return ["Section layout could not be resolved. Check the native CP2K input."]
    run = first(child(root, "GLOBAL"), "RUN_TYPE")
    if first(child(root, "MOTION", "MD"), "ENSEMBLE") == "HYDROSTATICSHOCK":
        raise ValueError(
            "HYDROSTATICSHOCK is listed in the input schema but not implemented in the supported MD driver. Use a supported ensemble."
        )
    notes = []
    for i, fe in enumerate(sections(root, "FORCE_EVAL"), 1):
        method = first(fe, "METHOD", "QUICKSTEP")
        prefix = f"FORCE_EVAL {i} ({method})"
        dft = child(fe, "DFT")
        sub = child(fe, "SUBSYS")
        scf = child(dft, "SCF")
        k = child(dft, "KPOINTS")
        space = child(dft, "ACTIVE_SPACE")
        nel = first(space, "ACTIVE_ELECTRONS")
        norb = first(space, "ACTIVE_ORBITALS")
        if nel.isdigit() and norb.isdigit() and not 0 < int(nel) <= 2 * int(norb):
            raise ValueError(prefix + ": invalid electron count for the active orbitals")
        if space.name and k.name:
            notes.append(
                prefix + ": check socket k-point support or use Bloch CASCI on a full mesh."
            )
        if first(dft, "MULTIPLICITY") == "0":
            notes.append(
                prefix + ": check whether automatic spin selection matches the intended state."
            )
        if child(scf, "SMEAR").name and not first(scf, "ADDED_MOS"):
            notes.append(prefix + ": check empty-state coverage for the smearing tail.")
        if first(scf, "IGNORE_CONVERGENCE_FAILURE") in ("TRUE", "ON", "T", ".TRUE."):
            notes.append(
                prefix + ": unconverged energies and forces may be returned. Check each SCF cycle."
            )
        soc = child(dft, "SOC").name or child(dft, "QS", "SOC").name
        qvf = child(dft, "PRINT", "QVF")
        if qvf.name:
            yes = {"T", "TRUE", ".TRUE.", "YES", "ON", "1"}
            if k.name and first(k, "FULL_GRID") not in yes:
                raise ValueError(prefix + ": native QVF requires KPOINTS FULL_GRID T")
            if first(qvf, "SPINORS") in yes and (not soc or first(qvf, "ORBITALS", "ALL") != "ALL"):
                raise ValueError(prefix + ": QVF SPINORS requires DFT/SOC and ORBITALS ALL")
        if child(scf, "OT").name and (
            k.name or child(scf, "SMEAR").name or child(dft, "PRINT", "BAND_STRUCTURE").name or soc
        ):
            raise ValueError(
                prefix + ": for smearing, SOC or k-points use diagonalization instead of OT"
            )
        if k.name and child(dft, "PRINT", "MO_CUBES").name and not soc:
            raise ValueError(prefix + ": use MO_KP for k-points or MO_CUBES at Γ without &KPOINTS")
        if method == "EIP" and run in {"ENERGY", "ENERGY_FORCE"}:
            raise ValueError(prefix + ": EIP single points are unavailable. Use MD.")
        if method == "FIST" and dft.name:
            notes.append(prefix + ": FIST uses MM forces. Check whether you intended QMMM.")
        axes = first(child(sub, "CELL"), "PERIODIC")
        poisson = first(child(dft, "POISSON"), "PERIODIC")
        if axes and poisson and axes != poisson and method != "QMMM":
            notes.append(
                prefix + f": CELL is {axes}, POISSON is {poisson}. Verify electrostatic boundaries."
            )
        for scheme in values(k, "SCHEME"):
            if (
                axes
                and len(scheme) == 4
                and scheme[0] in {"MONKHORST-PACK", "MONKHORST_PACK", "MP"}
            ):
                for axis, n in zip("XYZ", scheme[1:], strict=True):
                    if axis not in axes and n.isdigit() and int(n) > 1:
                        notes.append(
                            prefix
                            + f": {n} k-points along nonperiodic {axis}. Usually one is enough."
                        )
        qs = first(child(dft, "QS"), "METHOD", "GPW")
        for kind in sections(sub, "KIND"):
            check_kind(kind, dft, prefix, notes)
            aux = {"LRIGPW": "LRI_AUX", "RIGPW": "RI_AUX"}.get(qs)
            if aux and not any(words[0] == aux for words in values(kind, "BASIS_SET")):
                notes.append(prefix + f": check the {aux} basis for {kind.argument} with {qs}.")
            if qs in {"PM6", "AM1", "PM3", "DFTB"} and first(kind, "BASIS_SET"):
                notes.append(
                    prefix
                    + f": {qs} uses its own parameters. Verify the explicit basis for {kind.argument}."
                )
    return list(dict.fromkeys(notes))


def report(notes):
    return (
        "CP2K syntax check passed. "
        + (" ".join(notes) + " " if notes else "")
        + "Verify the physics and numerical convergence separately."
    )
