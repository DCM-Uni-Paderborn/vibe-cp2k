"""Quickstep basis, auxiliary basis, semiempirical and tight-binding parameters."""

import json
import re
from functools import lru_cache
from itertools import product
from pathlib import Path
from textwrap import indent

from .core import SYMBOL_TO_Z, Basis
from .fields import NDDO
from .inputs import DATA, _index, potentials
from .runtime import SOURCE


def section(name, *lines):
    body = "\n".join(str(line).strip() for line in lines if str(line).strip())
    return f"&{name}\n" + indent(body, "  ") + f"\n&END {name.split()[0]}"


def orbital_print(
    *, kpoints, series=None, virtual=0, legacy=False, spinors=False, last=False, stride=1
):
    """Use one portable print contract for the editor and native Sketcher jobs."""
    file = "orbitals" if series else ("=calculation.mokp" if kpoints else "=calculation.molden")
    return section(
        "MO_KP ON" if kpoints else "MO_MOLDEN ON",
        "FILENAME " + file,
        "ADD_LAST SYMBOLIC" if last else "",
        "" if legacy else "UNIT BOHR",
        "NDIGITS 16",
        "SPINORS T" if spinors else "",
        "AO_EXPORT_TYPE GTO_BASIS" if kpoints else "GTO_KIND SPHERICAL",
        "" if kpoints or legacy else f"MARK_GHOST T\nWRITE_CELL T\nWRITE_PSEUDO T\nNLUMO {virtual}",
        section("EACH", f"{series} {stride}") if series else "",
    )


def token(value):
    if not re.fullmatch(r"[A-Za-z0-9_+*(),.:=-]+", value):
        raise ValueError(f"Invalid CP2K name {value!r}")
    return value


def library(filename):
    path = Path(filename).expanduser()
    if not path.is_absolute():
        path = DATA / token(filename)
    if not path.is_file() or any(c in str(path) for c in ('"', "\n", "\r", "#", "!", "$")):
        raise ValueError(f"Choose a CP2K data file or an absolute path: {filename}")
    return str(path) if Path(filename).expanduser().is_absolute() else filename


def quoted(name):
    return '"' + name + '"' if any(c.isspace() for c in name) else name


def overrides(text, symbols):
    obj = json.loads(text or "{}")
    if not isinstance(obj, dict) or not all(isinstance(v, str) for v in obj.values()):
        raise ValueError("Use JSON with element symbols and names as text")
    if unknown := set(obj) - set(symbols):
        raise ValueError("Unknown element in overrides: " + ", ".join(sorted(unknown)))
    return {k: token(v) for k, v in obj.items()}


def reference_xc(o):
    if o.pseudo_xc != "Auto":
        return o.pseudo_xc
    return {
        "SKALA": "PBE",
        "PBE0": "PBE",
        "B3LYP": "BLYP",
        "TPSS": "PBE",
        "BEEFVDW": "PBE",
        "LDA": "PADE",
    }.get(o.xc, o.xc)


def basis_sections(o, symbols, extras=None):
    ae = o.electronic == "GAPW"
    basis_file = library(o.ae_file if ae else o.basis_file)
    pot_file = library("POTENTIAL" if ae else o.pseudo_file)
    orbital = overrides(o.basis_by_element, symbols)
    potential = overrides(o.gth, symbols)
    aux = overrides(o.aux_by_element, symbols)
    extra = ""
    names = [basis_file]
    if o.electronic in ("LRIGPW", "RIGPW"):
        lri = o.electronic == "LRIGPW"
        aux_name = "LRI_AUX" if lri else "RI_AUX"
        aux_file = library(o.lri_basis_file if lri else o.ri_basis_file)
        if aux_file not in names:
            names.append(aux_file)
    kinds = []
    default_basis = o.ae_basis if ae else o.lri_orb if o.electronic == "LRIGPW" else o.basis
    for el in dict.fromkeys(symbols):
        basis = token(orbital.get(el, default_basis))
        if (el, basis.upper()) not in _index(basis_file):
            raise ValueError(f"No {basis} for {el} in {basis_file}")
        if ae:
            if (el, "ALL") not in _index(pot_file):
                raise ValueError(f"Missing ALL potential for {el}")
            if "GTH" in basis.upper():
                raise ValueError(f"{el} needs an all-electron basis for GAPW with POTENTIAL ALL")
            pot = "ALL"
        else:
            reference = reference_xc(o)
            if reference in {"Explicit", "Custom XC"} and el not in potential:
                raise ValueError(
                    f"Specify a matching pseudopotential for {el} in the potential mapping"
                )
            settings = Basis(method=reference, basis=basis, potentials=potential)
            pot = potentials([el], settings, basis_file, pot_file)[el]
        if o.electronic in ("LRIGPW", "RIGPW"):
            name = token(aux.get(el, o.lri_basis if lri else o.ri_basis))
            entries = _index(aux_file)
            # Some UZH releases list only the valence-qualified GTH name.
            if not lri and el not in aux and (el, name.upper()) not in entries:
                valence = re.search(r"-q\d+$", pot, re.IGNORECASE)
                if valence and name.upper().endswith("-GTH"):
                    name += valence[0]
            if (el, name.upper()) not in entries:
                raise ValueError(f"No {aux_name} basis {name} for {el} in {aux_file}")
            extra = f"BASIS_SET {aux_name} {name}"
        kinds.append(
            section(
                "KIND " + el,
                "BASIS_SET " + ("ORB " if extra or (extras or {}).get(el) else "") + basis,
                extra,
                "POTENTIAL " + token(pot),
                *(extras or {}).get(el, []),
            )
        )
    files = ["BASIS_SET_FILE_NAME " + quoted(x) for x in names]
    files.append("POTENTIAL_FILE_NAME " + quoted(pot_file))
    return files, "\n".join(kinds)


@lru_cache(maxsize=1)
def _se_parameters(source, modified):
    """Read CP2K's own per-element parameter flags. MNDO-d extends MNDO."""
    text = source.read_text().upper()
    result = {}
    for model in NDDO:
        name = model.replace("-", "") + "_DEFAULT_PARAMETER"
        body = text.split("SUBROUTINE " + name + "(", 1)[-1].split("END SUBROUTINE", 1)[0]
        if "SELECT CASE (Z)" not in body:
            continue
        chunks = re.split(r"(?m)^\s*CASE\s*\(([^)]*)\)", body)
        supported = {
            int(k)
            for k, v in zip(chunks[1::2], chunks[2::2], strict=True)
            if k.isdigit() and re.search(r"SEP%DEFINED\s*=\s*\.TRUE\.", v)
        }
        if supported:
            result[model] = supported
    if "MNDOD" in result and "MNDO" in result:
        result["MNDOD"].update(result["MNDO"])
    return result


def check_se(model, symbols):
    source = SOURCE / "src/semi_empirical_parameters.F"
    if source.is_file():
        supported = _se_parameters(source, source.stat().st_mtime_ns).get(model)
        if supported and (
            missing := sorted({el for el in symbols if SYMBOL_TO_Z[el] not in supported})
        ):
            raise ValueError(f"CP2K has no built-in {model} parameters for " + ", ".join(missing))


def dftb(o, symbols, periodic):
    scc = o.scc in ("SCC", "Custom SCC")
    if o.scc.startswith("Custom"):
        base = Path(o.sk_dir).expanduser()
        if not base.is_absolute() or any(c in str(base) for c in ('"', "\n", "\r", "#", "!", "$")):
            raise ValueError("Choose an absolute Slater–Koster directory")
        folder, filename = str(base), token(o.sk_list)
    else:
        folder = "DFTB/" + ("scc" if scc else "nonscc")
        filename = ("scc" if scc else "nonscc") + "_parameter"
        base = DATA / folder
    table = base / filename
    if not table.is_file():
        raise ValueError(f"Slater–Koster pair list not found: {table}")
    pairs = {}
    for row in table.read_text().splitlines():
        bits = row.split("#")[0].split()
        if len(bits) >= 3:
            pairs[tuple(bits[:2])] = base / bits[2]
    for pair in product(sorted(set(symbols)), repeat=2):
        if pair not in pairs or not pairs[pair].is_file():
            raise ValueError(f"Missing DFTB pair {'–'.join(pair)} in {table}")
    return section(
        "DFTB",
        "SELF_CONSISTENT " + ("T" if scc else "F"),
        "DO_EWALD " + ("T" if periodic and scc else "F"),
        section("PARAMETER", "PARAM_FILE_PATH " + quoted(folder), "PARAM_FILE_NAME " + filename),
    )


def tight_binding(o, symbols, axes, common):
    mode = o.electronic
    periodic = axes == "XYZ"
    if axes not in ("NONE", "XYZ"):
        raise ValueError("Set up partial periodicity explicitly with a custom DFT block")
    poisson = ""
    if o.method == "QMMM" and o.coupling == "GAUSS":
        if mode in NDDO:
            raise ValueError(f"{mode} has no GAUSS coupling in CP2K. Choose COULOMB or NONE")
        common.insert(0, section("MGRID", "COMMENSURATE"))
    if mode in NDDO:
        check_se(mode, symbols)
        method = mode
        qs = section(
            "SE",
            "ANALYTICAL_GRADIENTS " + o.se_gradients,
            "PERIODIC " + ("EWALD" if periodic else "NONE"),
            o.se_extra,
        )
        guess = "ATOMIC"
        if periodic:
            if o.se_gmax % 2 == 0:
                raise ValueError("Ewald GMAX must be odd")
            poisson = section(
                "POISSON",
                section(
                    "EWALD",
                    "EWALD_TYPE EWALD",
                    f"GMAX {o.se_gmax}",
                    section("MULTIPOLES", "MAX_MULTIPOLE_EXPANSION QUADRUPOLE"),
                ),
            )
    elif mode == "DFTB":
        method = "DFTB"
        qs = dftb(o, symbols, periodic)
        guess = "CORE"
        if periodic and o.scc in ("SCC", "Custom SCC"):
            poisson = section("POISSON", section("EWALD", "EWALD_TYPE SPME"))
    else:
        method = "xTB"
        if mode.endswith("native"):
            gfn = mode[3]
            qs = section("XTB", "GFN_TYPE " + gfn, "DO_EWALD " + ("T" if periodic else "F"))
            guess = "NONE" if gfn == "0" else "MOPAC"
            if periodic:
                poisson = section("POISSON", section("EWALD", "EWALD_TYPE SPME"))
        else:
            qs = section(
                "XTB", "GFN_TYPE TBLITE", section("TBLITE", "METHOD " + mode.split("-")[0])
            )
            guess = "MOPAC"
    scf = scf_section(o, guess)
    if mode == "GFN1-xTB · native" and "UKS T" in common and o.scf == "Auto" and not o.extra_dft:
        damping = section("MIXING", "METHOD BROYDEN_MIXING", "ALPHA 0.1")
        scf = scf.replace("&END SCF", damping + "\n&END SCF")
    if o.minimal_orbitals != "Off":
        if periodic or o.scf not in ("Auto", "Diagonalization") or o.extra_dft:
            raise ValueError(
                "Select an isolated system with diagonalization and no extra DFT block"
            )
        scf = scf.replace("&END SCF", "  ADDED_MOS -1\n&END SCF")
        spatial = o.minimal_orbitals.startswith("Spatial fields")
        if o.minimal_orbitals.endswith("frontier maps"):
            common.append("# VIBE_CP2K FRONTIER")
        if spatial:
            if o.printing not in ("MEDIUM", "HIGH", "DEBUG"):
                raise ValueError("Spatial fields need MEDIUM or higher print level")
            common.append("# VIBE_CP2K SPATIAL " + mode)
            if mode == "DFTB":
                from .minimal import dftb_input

                common.append(dftb_input(o, symbols))
        common.append(
            section(
                "PRINT",
                section("BASIS_SET_FILE ON", "FILENAME minimal.basis")
                if spatial and mode != "DFTB"
                else "",
                section("MULLIKEN ON"),
                section(
                    "MO ON",
                    "EIGENVALUES T",
                    "EIGENVECTORS T",
                    "OCCUPATION_NUMBERS T",
                    "NDIGITS 10",
                    section("EACH", "QS_SCF 0"),
                ),
            )
        )
    return section(
        "DFT", *common, section("QS", "METHOD " + method, qs), poisson, scf, o.extra_dft
    ), ""


def scf_section(o, guess="", *, bloch_virtual=0):
    controls = [f"EPS_SCF {o.eps:g}", f"MAX_SCF {o.max_scf}"]
    if o.active != "Off":
        controls.extend([f"ADDED_MOS {o.as_virtual}", "EPS_EIGVAL 1E-9"])
    elif o.mom != "Off":
        controls.append("ADDED_MOS -1")
        if o.mom != "Reference":
            spin = o.mom.upper()
            controls.append(
                section("MOM ON", f"DEOCC_{spin} {o.mom_from}", f"OCC_{spin} {o.mom_to}")
            )
    elif bloch_virtual and o.scf != "Smearing":
        controls.append(f"ADDED_MOS {bloch_virtual}")
    if o.scf in ("OT", "LS_SCF") and o.kmesh:
        raise ValueError(f"{o.scf} requires the Γ point here. Clear the k-point grid.")
    if o.electronic == "OFGPW" and (
        o.scf in ("OT", "LS_SCF") or o.guess == "SPARSE" or o.kmesh or o.properties != "None"
    ):
        raise ValueError(
            "Experimental OFGPW needs Γ, conventional diagonalization and no DFT property export"
        )
    if o.scf == "LS_SCF":
        if o.electronic != "GPW":
            raise ValueError("Use GPW for the linear-scaling preset")
        if o.ls_mix > 1 or o.ls_filter >= 1:
            raise ValueError("Choose LS mixing up to 1 and a filter below 1")
        return section(
            "LS_SCF",
            *controls,
            "PURIFICATION_METHOD " + o.purify,
            f"EPS_FILTER {o.ls_filter:.12g}",
            f"MIXING_FRACTION {o.ls_mix:.12g}",
            "REPORT_ALL_SPARSITIES T" if o.ls_report == "On" else "",
        )
    if o.guess != "Auto":
        guess = o.guess
    if guess:
        controls.append("SCF_GUESS " + guess)
    if o.scf == "OT":
        controls.append(
            section(
                "OT",
                "MINIMIZER " + o.minimizer,
                "PRECONDITIONER " + o.preconditioner if o.preconditioner != "AUTO" else "",
            )
        )
    if o.scf in ("Diagonalization", "Smearing"):
        controls.extend([section("DIAGONALIZATION ON"), section("MIXING", "METHOD " + o.mixing)])
    if o.scf == "Smearing":
        controls.extend(
            [
                f"ADDED_MOS {-1 if bloch_virtual == -1 else max(o.mos, bloch_virtual)}",
                section("SMEAR ON", "METHOD " + o.smear, f"ELECTRONIC_TEMPERATURE [K] {o.etemp:g}"),
            ]
        )
    if o.outer == "On":
        controls.append(section("OUTER_SCF", f"EPS_SCF {o.eps:g}"))
    return section("SCF", *controls)


def solver(o, axes):
    choice = o.poisson
    if choice == "Auto":
        choice = "PERIODIC" if axes == "XYZ" else "ANALYTIC"
    if choice == "PERIODIC" and axes != "XYZ":
        raise ValueError("PERIODIC electrostatics requires XYZ")
    if choice == "MULTIPOLE" and axes != "NONE":
        raise ValueError("MULTIPOLE electrostatics requires an isolated system")
    if choice == "ANALYTIC" and axes == "XYZ":
        raise ValueError("ANALYTIC is for nonperiodic or partially periodic cells")
    if choice == "WAVELET" and axes not in {"NONE", "XZ", "XYZ"}:
        raise ValueError("Use NONE, XZ or XYZ for WAVELET")
    return section("POISSON", "PERIODIC " + axes, "POISSON_SOLVER " + choice)
