"""Add optional orbital printing to a verified native deck without rewriting it."""

import os
import re
from pathlib import Path
from textwrap import indent

from .quickstep import orbital_print, section

PRINT_DECK = "vsk-orbitals.inp"
NATIVE_NAME = re.compile(r"vsk_[0-9a-f]{32}")
RUNS = ("ENERGY", "GEO_OPT", "CELL_OPT")


def with_orbitals(deck, run):
    """The project token covers the original deck. Only add the DFT print key."""
    end = "  &END DFT\n"
    if (
        run not in RUNS
        or deck.count(end) != 1
        or "  METHOD QUICKSTEP\n" not in deck
        or re.search(r"(?im)^\s*&MO_(KP|MOLDEN)\b", deck)
        or "&PRINT" in deck.partition(end)[0]
    ):
        raise ValueError("Expected the native Quickstep writer without orbital print keys")
    print_key = orbital_print(
        kpoints="&KPOINTS" in deck, series=None if run == "ENERGY" else run, last=run != "ENERGY"
    )
    block = indent(section("PRINT", print_key), "    ") + "\n"
    return deck.replace(end, block + end, 1)


def stage(path, *, paths=None):
    """Prepare a separate CP2K input only for the native writer in a fresh job."""
    from .sketch_results import _deck

    path = Path(path)
    folder = path.parent
    if (
        os.environ.get("VIBE_CP2K_NATIVE_ORBITALS", "").lower() in ("off", "no", "false", "0")
        or not path.match("*_cp2k_pbe_*.inp")
        or path.is_symlink()
        or not path.is_file()
    ):
        return path
    with path.open(encoding="utf-8") as src:
        header = src.read(512)
    name = re.search(r"(?m)^  PROJECT (\S+)$", header)
    run = re.search(r"(?m)^  RUN_TYPE (\S+)$", header)
    if not name or not NATIVE_NAME.fullmatch(name[1]) or not run or run[1] not in RUNS:
        return path
    deck = _deck(folder, name[1], run[1])
    if path.read_bytes() != deck.encode():
        raise ValueError("Original native input differs from the requested deck")
    if paths is None:
        from .schema import catalog

        paths = catalog()["paths"]
    kp = "&KPOINTS" in deck
    key = "MO_KP/AO_EXPORT_TYPE" if kp else "MO_MOLDEN/NLUMO"
    if f"FORCE_EVAL/DFT/PRINT/{key}" not in paths:
        return path
    if run[1] == "ENERGY":
        target = folder / ("calculation.mokp" if kp else "calculation.molden")
        if os.path.lexists(target):
            raise FileExistsError(target)
    elif any(folder.glob(name[1] + "-orbitals-*")):
        raise FileExistsError("Use a new job folder for native orbital export")
    body = with_orbitals(deck, run[1])
    staged = folder / PRINT_DECK
    with staged.open("x", encoding="utf-8") as out:
        out.write(body)
    return staged


def arguments(args):
    """Recognize only Sketcher's native command. Leave generic CP2K arguments alone."""
    if len(args) == 4 and args[0] == "-i" and args[2:] == ["-o", "cp2k.out"]:
        path = Path(args[1])
        if path.name == args[1] and path.match("*_cp2k_pbe_*.inp"):
            staged = stage(path)
            return ["-i", staged.name, *args[2:]]
    return args
