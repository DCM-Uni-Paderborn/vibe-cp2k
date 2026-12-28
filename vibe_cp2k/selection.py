"""Resolve compatible CP2K library entries for the current quantum region."""

import json
import re
from copy import copy
from pathlib import Path

from .core import Basis
from .fields import DEFAULTS
from .inputs import _index, potentials
from .quickstep import library, overrides, reference_xc, solver


def _files(key, name, *alternatives):
    """Treat user-selected paths as binding. Only search known installed alternatives."""
    choices = (name, *alternatives) if name == DEFAULTS[key] else (name,)
    for filename in dict.fromkeys(choices):
        try:
            yield library(filename)
        except ValueError:
            if len(choices) == 1:
                raise


def _options(o, key, symbol, special, *fallbacks):
    if symbol in special:
        return (special[symbol],)
    name = getattr(o, key)
    if name != DEFAULTS[key]:
        return (name,)
    return tuple(dict.fromkeys((name, *fallbacks)))


def _auxiliary(o, symbols, selected):
    lri = o.electronic == "LRIGPW"
    if not lri and o.electronic != "RIGPW":
        return {}
    key = "lri_basis" if lri else "ri_basis"
    entries = _index(library(getattr(o, key + "_file")))
    explicit = overrides(o.aux_by_element, symbols)
    result = {}
    for symbol in symbols:
        match = re.search(r"-q(\d+)$", selected[symbol], re.IGNORECASE)
        if not match:
            raise ValueError(f"{symbol} needs an explicit q-valence to select an auxiliary basis")
        q = int(match[1])
        extra = ("LRI-DZVP-MOLOPT-GTH-LARGE",) if lri else ("TZVP-MOLOPT-GGA-GTH",)
        for name in _options(o, key, symbol, explicit, *extra):
            variants = [name]
            if not lri and name.endswith("-GTH"):
                variants.insert(0, f"{name}-q{q}")
            for choice in variants:
                aliases = entries.get((symbol, choice.upper()), set())
                charges = {
                    int(m[1]) for a in aliases if (m := re.search(r"-q(\d+)$", a, re.IGNORECASE))
                }
                if aliases and (not charges or charges == {q}):
                    result[symbol] = choice
                    break
            if symbol in result:
                break
        if symbol not in result:
            raise ValueError(f"No compatible {key} for {symbol} q{q}. Select an auxiliary library.")
    return result


def _fit(o, symbols):
    ae = o.electronic == "GAPW"
    lri = o.electronic == "LRIGPW"
    xc = reference_xc(o)
    orbital = overrides(o.basis_by_element, symbols)
    user = overrides(o.gth, symbols)
    if ae and user:
        raise ValueError("GAPW with POTENTIAL ALL cannot use a GTH override")
    if not ae and xc in ("Custom XC", "Explicit") and set(user) != set(symbols):
        raise ValueError("Specify the GTH reference functional or a potential for each element")
    if ae:
        libs = _files("ae_file", o.ae_file, "BASIS_MOLOPT_UZH")
        pot = library("POTENTIAL")
    else:
        libs = _files("basis_file", o.basis_file, "BASIS_MOLOPT_UZH")
        pot = library(
            "GTH_SOC_POTENTIALS"
            if o.soc != "Off" and o.pseudo_file == "GTH_POTENTIALS"
            else o.pseudo_file
        )
    reasons = []
    for path in libs:
        entries = _index(path)
        basis, selected = {}, {}
        for element in symbols:
            if ae:
                names = _options(
                    o, "ae_basis", element, orbital, "DZVP-MOLOPT-GGA-ae", "TZVP-MOLOPT-GGA-ae"
                )
            elif lri:
                names = _options(o, "lri_orb", element, orbital)
            else:
                names = _options(
                    o,
                    "basis",
                    element,
                    orbital,
                    "DZVP-MOLOPT-GTH",
                    "TZVP-MOLOPT-GTH",
                    "DZVP-MOLOPT-GGA-GTH",
                    "TZVP-MOLOPT-GGA-GTH",
                )
            for name in names:
                if (element, name.upper()) not in entries:
                    continue
                if ae:
                    if "GTH" in name.upper() or (element, "ALL") not in _index(pot):
                        continue
                    potential = "ALL"
                else:
                    try:
                        potential = potentials(
                            [element], Basis(method=xc, basis=name, potentials=user), path, pot
                        )[element]
                    except ValueError:
                        continue
                basis[element], selected[element] = name, potential
                break
            if element not in basis:
                reasons.append(
                    f"{element} in {Path(path).name} with {Path(pot).name} ({'ALL' if ae else xc})"
                )
                break
        else:
            aux = _auxiliary(o, symbols, selected)
            if ae:
                o.ae_file = path
            else:
                o.basis_file, o.pseudo_file = path, pot
                o.gth = json.dumps(selected)
            o.basis_by_element = json.dumps(basis)
            o.aux_by_element = json.dumps(aux)
            return "".join(
                f"# {s}: {basis[s]} / {selected[s]}" + (f" / {aux[s]}" if s in aux else "") + "\n"
                for s in symbols
            )
    raise ValueError(
        "No compatible basis/potential pair for "
        + (", ".join(reasons) or "the installed libraries")
        + ". Check element coverage and valence or use explicit overrides."
    )


def configure(o, symbols, axes, mult):
    """Called after resolving link atoms and periodicity, before emitting any DFT input."""
    elements = list(dict.fromkeys(symbols))
    if o.spin == "Auto":
        o.spin = "UKS" if mult > 1 else "RKS"
    if o.scf == "Auto":
        o.scf = "Diagonalization"
    if o.poisson == "Auto":
        o.poisson = "PERIODIC" if axes == "XYZ" else "ANALYTIC"
    solver(o, axes)
    if o.kmesh and axes == "NONE":
        raise ValueError("k points require periodic axes. Clear the grid for an isolated molecule.")
    if o.scf in ("OT", "LS_SCF") and (o.kmesh or o.band_path or o.soc != "Off"):
        raise ValueError("Choose automatic SCF or diagonalization for k points, bands and SOC")
    if o.run == "RT_PROPAGATION" and o.kick != "Off" and (axes != "NONE" or o.electronic != "GPW"):
        raise ValueError("The pulse preset needs isolated GPW")
    if o.auto_setup == "Match model":
        detail = _fit(o, elements)
    else:
        if (
            o.electronic != "GPW"
            or o.soc != "Off"
            or o.admm != "Off"
            or o.mom != "Off"
            or o.scf == "LS_SCF"
            or o.correlation != "None"
            or o.tddft != "Off"
            or o.kick != "Off"
        ):
            raise ValueError(
                "Automatic model selection starts from GPW without SOC or special electronic methods. Use Match model for this selection."
            )
        explicit = ("basis", "basis_file", "pseudo_file", "pseudo_xc", "gth", "basis_by_element")
        if any(getattr(o, name) != DEFAULTS[name] for name in explicit) or o.xc == "Custom XC":
            raise ValueError("Use Match model to keep explicit basis, potential or XC settings")
        test = copy(o)
        try:
            detail = _fit(test, elements)
        except ValueError as exc:
            test = copy(o)
            test.electronic = "GAPW"
            try:
                detail = _fit(test, elements)
            except ValueError as other:
                raise ValueError(f"GPW: {exc} GAPW: {other}") from other
            detail = (
                "# GPW coverage incomplete. Selected all-electron GAPW. Review core resolution.\n"
                + detail
            )
        vars(o).update(vars(test))
    return f"# Automatic setup: {o.electronic}, {o.spin}, {o.scf}, {o.poisson} ({axes})\n" + detail
