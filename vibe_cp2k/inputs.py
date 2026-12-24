"""Native Quickstep input generation for both UIs."""

from dataclasses import replace
from functools import lru_cache

import numpy as np

from .runtime import DATA


@lru_cache(maxsize=12)
def _index(filename):
    if not (DATA / filename).is_file():
        raise ValueError(f"Cannot find {filename} in CP2K_DATA_DIR ({DATA})")
    entries = {}
    for row in (DATA / filename).read_text().splitlines():
        bits = row.split("#")[0].split()
        if len(bits) > 1 and bits[0].isalpha():
            for alias in bits[1:]:
                entries.setdefault((bits[0], alias.upper()), set()).update(bits[1:])
    return entries


def potentials(symbols, settings, basis_file="BASIS_MOLOPT", potential_file="GTH_POTENTIALS"):
    method = (settings.method or "PBE").upper()
    basis = (settings.basis or "DZVP-MOLOPT-SR-GTH").upper()
    result = {}
    for symbol in sorted(set(symbols)):
        aliases = _index(basis_file).get((symbol, basis), set())
        valences = {part.rsplit("-q", 1)[1] for part in aliases if "-q" in part}
        if not valences and aliases and symbol in settings.potentials:
            explicit = settings.potentials[symbol]
            choices = _index(potential_file).get((symbol, explicit.upper()), set())
            if choices and any(
                name.endswith("-q" + explicit.rsplit("-q", 1)[-1]) for name in choices
            ):
                result[symbol] = explicit
                continue
        if len(valences) != 1:
            raise ValueError(f"Need an unambiguous {basis_file} basis for {symbol} ({basis})")
        charge = valences.pop()
        name = settings.potentials.get(symbol, f"GTH-{method}-q{charge}")
        names = _index(potential_file).get((symbol, name.upper()), set())
        if not any(n.endswith("-q" + charge) for n in names):
            raise ValueError(f"{symbol} needs a {potential_file} entry matching q{charge} ({name})")
        result[symbol] = name
    return result


def prepare(structure, settings):
    from vibeviewer.input_writers import write_input

    if settings.program != "CP2K":
        return write_input(structure, settings)
    if not structure.atoms:
        raise ValueError("CP2K needs at least one atom")
    selected = potentials([a.symbol for a in structure.atoms], settings)
    generated = not any(structure.pbc) and structure.lattice_vectors is None
    if generated:
        xyz = np.asarray([a.position for a in structure.atoms], dtype=float)
        # 5 angstrom of vacuum on each side, without moving the open document.
        extent = np.ptp(xyz, axis=0)
        side = np.ceil(extent.max() + 10.0)
        shift = (side - extent) / 2 - xyz.min(axis=0)
        atoms = [replace(a, position=a.position + shift) for a in structure.atoms]
        structure = replace(structure, atoms=atoms, lattice_vectors=np.eye(3) * side)
    bundle = write_input(structure, replace(settings, potentials=selected))
    if generated:
        text = f"# Isolated molecule centered in an automatic {side:g} angstrom box. Check convergence.\n"
        bundle = replace(
            bundle, files={**bundle.files, bundle.primary: text + bundle.files[bundle.primary]}
        )
    return bundle
