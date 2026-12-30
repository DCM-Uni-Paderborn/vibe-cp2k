"""Generate native CP2K sections from one explicit, current structure."""

import math
import re
from itertools import combinations_with_replacement
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import methods
from .core import SYMBOL_TO_Z
from .edit import apply
from .fields import DEFAULTS, FIELDS, GRID, RUN_ALIASES, RUNS, XTB, installed_fields
from .quickstep import (
    basis_sections,
    library,
    orbital_print,
    quoted,
    scf_section,
    section,
    solver,
    tight_binding,
    token,
)


def numbers(text):
    vals = [float(v) for v in re.split(r"[,\s]+", text.strip()) if v]
    if not all(map(math.isfinite, vals)):
        raise ValueError("Only finite numerical values are supported")
    return vals


def integer(v):
    if not re.fullmatch(r"[+-]?[0-9]+", str(v).strip()):
        raise ValueError(f"Expected an integer, got {v!r}")
    return int(v)


def migrate(values):
    """Normalize old run and writer spellings without modifying the source mapping."""
    if not isinstance(values, dict):
        raise TypeError("Expected a JSON object")
    if unknown := set(values) - DEFAULTS.keys():
        raise ValueError("Unknown CP2K settings: " + ", ".join(sorted(unknown)))
    raw = dict(values)
    if "run" in raw:
        if not isinstance(raw["run"], str):
            raise ValueError("Expected RUN_TYPE as text")
        raw["run"] = RUN_ALIASES.get(raw["run"], raw["run"])
    writer = raw.get("wf_writer", "")
    if writer in ("Portable + density matrix", "Native QVF", "Native QVF + density matrix"):
        raw["wf_writer"] = "Portable"
        if writer.endswith("matrix"):
            raw.setdefault("wf_density", "On")
    return raw


def options(values):
    raw = DEFAULTS | migrate(values)
    if type(raw["pressure_gpa"]) in (int, float):
        raw["pressure_gpa"] = str(raw["pressure_gpa"])
    result = dict(DEFAULTS)
    extended = raw["method"] not in FIELDS[0]["options"] or raw["run"] not in RUNS
    for f in installed_fields() if extended else FIELDS:
        if not all(raw[k] in vs for k, vs in f["when"].items()):
            continue
        key = f["key"]
        v = raw[key]
        try:
            if f["options"] and v not in f["options"]:
                raise ValueError("unsupported choice")
            if f["kind"] == "number":
                v = (
                    integer(v)
                    if type(f["default"]) is int
                    and key not in {"cutoff", "temp", "pressure", "tau", "rcut"}
                    else float(v)
                )
                if (
                    not math.isfinite(v)
                    or (key in {"replica", "qm_gmax"} and v < 0)
                    or (key not in {"replica", "qm_gmax", "qm_charge", "pressure"} and v <= 0)
                ):
                    raise ValueError("check numerical range")
            else:
                if not isinstance(v, str):
                    raise ValueError("expected text")
                v = v.strip()
            result[key] = v
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError(f"{f['label']}: {error}") from None
    if raw["method"] == "SIRIUS" and raw["sirius_spin"] != result["sirius_spin"]:
        raise ValueError(
            "This SIRIUS build does not support SITE_MOMENT. Check CP2K_SIRIUS_EXECUTABLE."
        )
    return SimpleNamespace(**result)


def indices(text, count):
    selected = set()
    for part in re.split(r"[,\s]+", text.strip()):
        if not part:
            continue
        if not re.fullmatch(r"\d+(?:-\d+)?", part):
            raise ValueError("Use 1-based indices like 1-3, 5")
        a, *b = map(int, part.split("-"))
        last = b[0] if b else a
        if not 1 <= a <= last <= count:
            raise ValueError(f"Index outside 1–{count}: {part}")
        selected.update(range(a, last + 1))
    return sorted(selected)


def line(vals):
    return " ".join(f"{v:.12f}" for v in vals)


def cell_section(cell, axes):
    return section(
        "CELL", *(a + " " + line(v) for a, v in zip("ABC", cell, strict=True)), f"PERIODIC {axes}"
    )


def geometry(structure, o):
    signs = [a.symbol for a in structure.atoms]
    if not signs or any(s not in SYMBOL_TO_Z for s in signs):
        raise ValueError("Choose a structure with known elements")
    xyz = np.array([a.position for a in structure.atoms], float)
    if xyz.shape != (len(signs), 3) or not np.isfinite(xyz).all():
        raise ValueError("Invalid Cartesian coordinates")
    pbc = "".join(axis for axis, yes in zip("XYZ", structure.pbc, strict=True) if yes) or "NONE"
    axes = pbc if o.boundary == "Structure" else o.boundary
    box = numbers(o.box)
    if box:
        if len(box) not in (3, 9) or (len(box) == 3 and min(box) <= 0):
            raise ValueError("Give 3 positive lengths or 9 lattice entries in Å")
        cell = np.diag(box) if len(box) == 3 else np.array(box).reshape(3, 3)
    else:
        cell = structure.lattice_vectors
    note = ""
    if cell is None:
        if axes != "NONE":
            raise ValueError("Periodic coordinates require explicit cell vectors or lengths (Å)")
        size = np.ptp(xyz, axis=0)
        side = math.ceil(size.max() + 10)
        cell = np.eye(3) * side
        xyz += (side - size) / 2 - xyz.min(axis=0)
        note = f"# Isolated molecule centered in an automatic {side} angstrom box. Check convergence.\n"
    cell = np.asarray(cell, float)
    if cell.shape != (3, 3) or not np.isfinite(cell).all() or np.linalg.det(cell) <= 1.0e-10:
        raise ValueError("The simulation cell must be finite, nonsingular and right-handed")
    if o.k_reduction.startswith("Crystal symmetry") and np.max(np.abs(np.triu(cell, 1))) > 1e-12:
        if o.k_reduction.endswith("rotate cell"):
            if o.run not in ("ENERGY", "ENERGY_FORCE", "MD"):
                raise ValueError("Rotating the crystal requires ENERGY, ENERGY_FORCE or MD")
            canonical = np.linalg.cholesky(cell @ cell.T)
            xyz = xyz @ np.linalg.solve(cell, canonical)
            cell = canonical
            note += "# Rotated cell and positions to CP2K axes. Use these axes for additional vector inputs.\n"
        else:
            note += "# CP2K may restrict this orientation to time reversal. Select Crystal symmetry with cell rotation for canonical axes.\n"
    return signs, xyz, cell, axes, note


def electronic(o, symbols, axes, charge, mult, cell=None):
    soc = o.soc != "Off"
    if soc:
        if (
            o.method != "Quickstep"
            or axes == "NONE"
            or mult != 1
            or o.spin == "UKS"
            or o.electronic not in ("GPW", "GAPW · GTH", "GAPW_XC")
            or o.run not in ("ENERGY", "ENERGY_FORCE", "MD")
            or o.scf not in ("Auto", "Diagonalization", "Smearing")
            or o.active != "Off"
            or o.correlation != "None"
            or o.band_path
        ):
            raise ValueError(
                "SOC export needs a periodic cell, restricted GTH DFT, diagonalization and a single integration set"
            )
        if o.k_reduction.startswith("Crystal"):
            raise ValueError(
                "CP2K SOC accepts Full grid or Time reversal. Apply magnetic operations in the viewer."
            )
        o.kmesh = o.kmesh or "1 1 1"
        if o.pseudo_file == "GTH_POTENTIALS":
            o.pseudo_file = "GTH_SOC_POTENTIALS"
        common_soc = section(
            "SOC", "SELF_CONSISTENT " + ("T" if o.soc == "Self-consistent" else "F")
        )
    if o.electronic == "Custom DFT":
        if not o.dft:
            raise ValueError("Supply the contents of the DFT section")
        return section("DFT", o.dft), o.kinds
    electrons = sum(SYMBOL_TO_Z[x] for x in symbols) - charge
    if mult < 1 or electrons < 1 or mult - 1 > electrons or (electrons - mult + 1) % 2:
        raise ValueError("Check charge and multiplicity for the quantum region")
    if mult > 1 and o.spin == "RKS":
        raise ValueError("RKS requires multiplicity 1")
    spin = "UKS T" if mult > 1 or o.spin == "UKS" else "UKS F"
    if o.active != "Off" and o.as_selection == "Canonical ROKS":
        spin = "ROKS T"
    common = [f"CHARGE {charge}", f"MULTIPLICITY {mult}", spin]
    if o.guess in ("RESTART", "HISTORY_RESTART"):
        if not Path(o.wfn).expanduser().is_absolute():
            raise ValueError("Select an absolute WFN restart path for the new job directory")
        common.append("WFN_RESTART_FILE_NAME " + quoted(library(o.wfn)))
    if o.kick != "Off":
        if (
            axes != "NONE"
            or o.rt_steps < 4
            or o.printing not in ("MEDIUM", "HIGH")
            or o.extra_motion
            or o.extra_dft
        ):
            raise ValueError(
                "For a molecular pulse choose isolated boundaries, at least four steps, MEDIUM or HIGH print level and no extra DFT/MOTION blocks"
            )
        direction = " ".join("1" if k == o.kick else "0" for k in "XYZ")
        common.extend(
            [
                "# vibe-cp2k delta pulse",
                section("PRINT", section("MOMENTS", "PERIODIC F")),
                section(
                    "REAL_TIME_PROPAGATION",
                    "APPLY_DELTA_PULSE T",
                    "DELTA_PULSE_DIRECTION " + direction,
                    f"DELTA_PULSE_SCALE {o.kick_scale:.12g}",
                    "EPS_ITER 1.e-8",
                    "MAX_ITER 30",
                    "INITIAL_WFN SCF_WFN",
                    "MAT_EXP PADE",
                    "PERIODIC F",
                    "PROPAGATOR ETRS",
                ),
            ]
        )
    if o.infrared == "On":
        if axes != "NONE":
            raise ValueError("The molecular IR preset needs nonperiodic boundaries")
        common.append(section("PRINT", section("MOMENTS", "PERIODIC F")))
    if o.electronic not in GRID:
        return tight_binding(o, symbols, axes, common)
    additions, extras = methods.additions(o, symbols, axes)
    files, kinds = basis_sections(o, symbols, extras)
    for extra in additions:
        if extra not in files:
            files.append(extra)
    if o.active != "Off":
        from .active import block

        total = electrons
        if o.electronic == "GPW":
            charges = dict(re.findall(r"(?s)&KIND (\w+)\s+.*?POTENTIAL\s+\S+-q(\d+)", kinds))
            if set(charges) != set(symbols):
                raise ValueError("Use explicit -q valences for GPW CASCI")
            total = sum(int(charges[s]) for s in symbols) - charge
        if getattr(o, "hf_reference", False):
            o.as_virtual = -1
        else:
            common.append(block(o, total, axes, mult, len(symbols)))
    if o.mom != "Off":
        if o.wavefunction == "Off" or o.printing not in ("MEDIUM", "HIGH", "DEBUG"):
            raise ValueError("MOM requires a wavefunction export at MEDIUM print level or higher")
        common.append("# vibe-cp2k MOM = " + o.mom)
        if axes != "NONE" or o.spin != "UKS" or o.soc != "Off":
            raise ValueError("MOM requires a molecular UKS reference without spin-orbit coupling")
        if o.mom != "Reference":
            if o.guess != "RESTART":
                raise ValueError("Select RESTART and the matching UKS ground-state WFN for MOM")
            charges = dict(re.findall(r"(?s)&KIND (\w+)\s+.*?POTENTIAL\s+\S+-q(\d+)", kinds))
            if set(charges) != set(symbols):
                raise ValueError("Use explicit -q valences to check MOM indices")
            total = sum(int(charges[s]) for s in symbols) - charge
            filled = (total + (mult - 1) * (1 if o.mom == "Alpha" else -1)) // 2
            if not o.mom_from <= filled < o.mom_to:
                raise ValueError(
                    "Choose one occupied and one virtual UKS orbital in the selected spin channel"
                )
    if o.bse != "Off" and (mult != 1 or o.spin == "UKS" or o.run != "ENERGY"):
        raise ValueError("Use a closed-shell GW reference and ENERGY for the BSE builder")
    wf = methods.correlation(o, axes)
    if o.electronic == "OFGPW" and o.of_grid:
        if not 8 <= int(o.of_grid) <= 256 or o.printing not in ("MEDIUM", "HIGH", "DEBUG"):
            raise ValueError("Choose 8..256 grid points and MEDIUM or higher output")
        common.append(f"# VIBE_CP2K OF_GRID {int(o.of_grid)}")
    if o.electronic == "OFGPW" and o.of_functional != "Custom":
        if (
            o.xc_block
            or o.correlation != "None"
            or o.spin == "UKS"
            or mult != 1
            or o.active != "Off"
        ):
            raise ValueError(
                "Choose only one orbital-free functional, restricted spin and no orbital correlation"
            )
        kin, xc = {
            "TF + Dirac exchange": ("LDA_K_TF", "LDA_X"),
            "TFvW + Dirac exchange": ("GGA_K_TFVW", "LDA_X"),
            "APBE + PBE": ("GGA_K_APBE", "PBE"),
        }[o.of_functional]
        o.xc_block = section("XC_FUNCTIONAL", section(kin), section(xc))
    if o.xc == "SKALA":
        from .model_store import resolve

        if o.electronic not in ("GPW", "GAPW", "GAPW · GTH") or o.method != "Quickstep":
            raise ValueError("Use SKALA native grid with GPW or GAPW")
        model = resolve(o.skala, "SKALA")
        if o.skala.startswith("@"):
            model = Path(model).name
        if not model or re.search(r"""[\s"'#!]""", model):
            raise ValueError("Check SKALA model name")
        o.xc_block = section(
            "XC_FUNCTIONAL", section("SKALA_NATIVE", "MODEL " + model, "ATOM_PARTITION SMOOTH")
        )
    functional = o.xc_block or section("XC_FUNCTIONAL " + o.xc)
    if o.correlation == "RI-MP2" or o.active != "Off":
        functional = section("XC_FUNCTIONAL NONE") + "\n" + section("HF", "FRACTION 1.0")

    method = o.electronic.split(" · ")[0]
    qs = section(
        "QS",
        "METHOD " + method,
        o.gapw_options,
        "LS_SCF T" if o.scf == "LS_SCF" else "",
        section("LRIGPW", "SHG_LRI_INTEGRALS T") if method == "LRIGPW" else "",
    )
    if method == "OFGPW" and o.xc != "Custom XC":
        raise ValueError(
            "OFGPW is experimental. Supply an explicit Custom XC block including the kinetic functional, and appropriate local potentials."
        )
    if o.xc in ("PBE0", "B3LYP") and axes != "NONE":
        if (
            axes != "XYZ"
            or o.kmesh
            or o.method != "Quickstep"
            or o.active != "Off"
            or o.correlation != "None"
            or cell is None
        ):
            raise ValueError(
                "Use periodic Γ-point Quickstep or specify the exchange interaction in Custom XC"
            )
        height = float(1 / np.max(np.linalg.norm(np.linalg.inv(cell), axis=0)))
        radius = float(o.hfx_cutoff) if o.hfx_cutoff else 0.49 * height
        if not 0 < radius < height / 2 or o.hfx_screen >= 1:
            raise ValueError(
                "Use an exchange radius below half the smallest cell height and screening below 1"
            )
        functional += "\n" + section(
            "HF",
            "FRACTION " + ("0.25" if o.xc == "PBE0" else "0.20"),
            section("SCREENING", f"EPS_SCHWARZ {o.hfx_screen:.12g}"),
            section(
                "INTERACTION_POTENTIAL",
                "POTENTIAL_TYPE TRUNCATED",
                f"CUTOFF_RADIUS [angstrom] {radius:.14g}",
                "T_C_G_DATA t_c_g.dat",
            ),
        )
    if o.xc == "Custom XC" and not o.xc_block:
        raise ValueError("Supply the contents of &XC")
    series = o.run in ("MD", "GEO_OPT", "CELL_OPT")
    export = o.md_wavefunction if series else o.wavefunction
    if not (
        (o.run in ("ENERGY", "ENERGY_FORCE") or series)
        and o.method == "Quickstep"
        and o.electronic in ("GPW", "GAPW", "GAPW · GTH", "GAPW_XC", "LRIGPW", "RIGPW")
        and o.printing in ("MEDIUM", "HIGH", "DEBUG")
        and o.scf != "LS_SCF"
    ):
        if series and export != "Off":
            raise ValueError("Step orbitals require a supported Gaussian Quickstep calculation")
        export = "Off"
    virtual = {"Off": 0, "Occupied": 0, "Occupied + 3 virtual": 3, "All available": -1}[export]
    if o.band_path:
        if axes == "NONE":
            raise ValueError("Band paths require a periodic cell")
        o.kmesh = o.kmesh or "1 1 1"
    kpoints = ""
    if o.kmesh:
        if axes == "NONE":
            raise ValueError("k points require at least one periodic axis")
        from .boundaries import check_kpoints

        periodic = [axis in axes for axis in "XYZ"]
        rows = [row.split() for row in o.kmesh.splitlines() if row.strip()]
        if len(rows) == 1 and len(rows[0]) == 3:
            grid = [integer(v) for v in rows[0]]
            if min(grid) < 1:
                raise ValueError("Use three positive k-point grid sizes")
            check_kpoints(periodic, mesh=grid)
            scheme = "SCHEME MONKHORST-PACK " + " ".join(map(str, grid))
        else:
            points = []
            for row in rows:
                values = list(map(float, row))
                if len(values) != 4 or not all(map(math.isfinite, values)) or values[3] <= 0:
                    raise ValueError("Enter kx ky kz and a positive weight per k point")
                check_kpoints(periodic, points=[values[:3]])
                points.append("KPOINT " + " ".join(map(str, values)))
            scheme = "SCHEME GENERAL\n" + "\n".join(points)
        reduction = "SYMMETRY F\nFULL_GRID T\nWAVEFUNCTIONS COMPLEX"
        if o.k_reduction != "Full grid":
            if o.band_path:
                raise ValueError("Use the full grid for a band path")
            if (
                scheme.startswith("SCHEME GENERAL")
                and o.k_reduction.startswith("Crystal symmetry")
                and len({float(row[3]) for row in rows}) > 1
            ):
                raise ValueError(
                    "CP2K crystal reduction of GENERAL needs a closed set with equal weights"
                )
            reduction = "SYMMETRY T\nFULL_GRID F\nVERBOSE T\nWAVEFUNCTIONS COMPLEX"
            if o.k_reduction == "Time reversal":
                reduction += "\nINVERSION_SYMMETRY_ONLY T"
        if soc and o.k_reduction == "Time reversal":
            reduction = "SYMMETRY F\nFULL_GRID F\nWAVEFUNCTIONS COMPLEX"
        kpoints = section("KPOINTS", scheme, reduction)
    elif o.k_reduction != "Full grid":
        raise ValueError("Enter k points or choose Full grid")
    native = inline_spinors = legacy_molden = False
    density = o.wf_density == "On"
    spinors = soc and o.wf_spinors != "Off"
    if export == "Off" and (density or (soc and o.wf_spinors == "On")):
        raise ValueError(
            "Enable orbital output at MEDIUM print level or higher to include a density matrix or spinors"
        )
    if export != "Off":
        from .schema import ENGINE, MO_KP_SPINORS, catalog, supports_qvf

        if o.target != "Local":
            caps = o.execution_profile
        elif ENGINE.is_file():
            paths = catalog()["paths"]
            caps = {
                "native_qvf": supports_qvf(paths),
                "mo_kp_export": "FORCE_EVAL/DFT/PRINT/MO_KP/AO_EXPORT_TYPE" in paths,
                "mo_molden_nlumo": "FORCE_EVAL/DFT/PRINT/MO_MOLDEN/NLUMO" in paths,
                "mo_kp_spinors": MO_KP_SPINORS in paths,
            }
        else:
            caps = {}
        reason = ""
        if not caps.get("native_qvf"):
            reason = "the selected CP2K does not advertise the QVF print key"
        elif o.k_reduction != "Full grid":
            reason = "the native writer requires Full grid"
        elif virtual and o.scf == "OT":
            reason = "native virtual orbitals require diagonalization"
        elif o.xc == "SKALA":
            reason = "the separate model runtime needs portable output"
        if o.wf_writer == "Native" and reason:
            raise ValueError(
                "Cannot write native QVF because " + reason + ". Use Portable or Automatic."
            )
        native = o.wf_writer != "Portable" and not reason
        if not native:
            if o.kmesh and not caps.get("mo_kp_export", True):
                raise ValueError(
                    "This CP2K lacks MO_KP export. Set wavefunction output to Off or select a newer CP2K."
                )
            legacy_molden = not o.kmesh and not caps.get("mo_molden_nlumo", True)
            inline_spinors = spinors and caps.get("mo_kp_spinors", False)
            if soc and o.wf_spinors == "On" and not inline_spinors:
                raise ValueError(
                    "The selected CP2K lacks MO_KP SPINORS. Choose a compatible target or disable spinors."
                )
        if legacy_molden and virtual and o.scf == "OT":
            raise ValueError("Virtual orbitals with this MO_MOLDEN require diagonalization")
    extra_mos = virtual if o.kmesh or legacy_molden or native else 0
    curves = bool(o.kmesh and "PDOS" in o.properties and not series)
    if curves:
        from .schema import ENGINE, catalog

        curves = (
            not ENGINE.is_file()
            or "FORCE_EVAL/DFT/PRINT/DOS/CURVE/ENERGY_ZERO" in catalog()["paths"]
        )
        if curves and extra_mos != -1:
            extra_mos = max(extra_mos, o.band_virtual)
    scf = scf_section(o, bloch_virtual=-1 if soc else extra_mos)
    vdw = ""
    if o.dispersion != "None":
        pair = section(
            "PAIR_POTENTIAL",
            "TYPE " + o.dispersion,
            "PARAMETER_FILE_NAME dftd3.dat",
            "REFERENCE_FUNCTIONAL " + o.xc,
        )
        vdw = section("VDW_POTENTIAL", "POTENTIAL_TYPE PAIR_POTENTIAL", pair)
    results = []
    if o.ao_export != "Off":
        if o.kmesh or o.run not in ("ENERGY", "ENERGY_FORCE") or o.electronic not in GRID:
            raise ValueError("For AO matrix export select a Gaussian Γ single point")
        results.append(
            section(
                "AO_MATRICES ON",
                "FILENAME =ao.dat",
                "NDIGITS 14",
                "OVERLAP T",
                "KOHN_SHAM_MATRIX T",
                "COMMUTATOR_HR T" if o.ao_export == "Overlap, KS and velocity" else "",
            )
        )
    stride = o.md_stride if o.run == "MD" else 1
    if export != "Off" and native:
        results.append(
            section(
                "QVF ON",
                "FILENAME orbitals" if series else "FILENAME =wavefunction.qvf",
                "ORBITALS ALL" if virtual or spinors else "ORBITALS OCCUPIED",
                "DENSITY_MATRIX T" if density else "DENSITY_MATRIX F",
                "SPINORS T" if spinors else "SPINORS F",
                section("EACH", f"{o.run} {stride}") if series else "",
            )
        )
    elif export != "Off":
        results.append(
            orbital_print(
                kpoints=bool(o.kmesh),
                series=o.run if series else None,
                virtual=virtual,
                legacy=legacy_molden,
                spinors=inline_spinors,
                stride=stride,
            )
        )
        if density:
            results.append("# VIBE_CP2K DENSITY_MATRIX")
        if spinors and not inline_spinors:
            results.append("# MO_KP contains only the scalar SOC reference in this build")
    cubes = o.spinor_cubes if soc else o.orbital_cubes
    if cubes != "None":
        count = 1 if cubes == "HOMO + LUMO" else 3
        results.append(
            section(
                "MO_CUBES",
                f"NHOMO {count}",
                f"NLUMO {count}",
                "STRIDE 1 1 1" if soc else "STRIDE 2 2 2",
                "WRITE_CUBE T",
            )
        )
    if o.band_path:
        if o.orbital_cubes != "None":
            raise ValueError("Choose either a band path or Γ-point orbital grids")
        from .spectra import path_sets

        results.append(
            section(
                "BAND_STRUCTURE",
                "FILE_NAME bands.bs",
                f"ADDED_MOS {o.band_virtual}" if not curves else "",
                *path_sets(o.band_path, periodic, o.band_steps),
            )
        )
    if curves:
        results.append(
            section(
                "DOS ON",
                f"NLUMO {o.band_virtual}",
                section("PDOS ON"),
                section("CURVE", "ENERGY_UNIT EV", "ENERGY_ZERO ABSOLUTE"),
            )
        )
    elif "PDOS" in o.properties:
        results.append(section("DOS", "NLUMO 3", section("PDOS", "COMPONENTS T")))
    if "density" in o.properties.lower() or (o.tddft == "On" and o.nto_states) or o.mom != "Off":
        total = o.gapw_grid == "TOTAL_DENSITY"
        results.append(
            section(
                "E_DENSITY_CUBE",
                "DENSITY_INCLUDE TOTAL_DENSITY" if total else "",
                "STRIDE 1 1 1"
                if total or (o.tddft == "On" and o.nto_states) or o.mom != "Off"
                else "STRIDE 2 2 2",
            )
        )
    for name in ("ELF", "Hartree"):
        if name in o.properties:
            key = "ELF_CUBE" if name == "ELF" else "V_HARTREE_CUBE"
            results.append(section(key, "STRIDE 2 2 2"))
    poisson = solver(o, axes)
    return section(
        "DFT",
        *files,
        qs,
        *common,
        section(
            "MGRID",
            f"CUTOFF {o.cutoff:g}",
            f"REL_CUTOFF {o.rel_cutoff:g}",
            "COMMENSURATE" if o.method == "QMMM" and o.coupling == "GAUSS" else "",
        ),
        poisson,
        scf,
        kpoints,
        common_soc if soc else "",
        section("PRINT", *results) if results else "",
        section("XC", functional, vdw, wf),
        o.extra_dft,
    ), kinds


def water_checks(signs, xyz, cell, axes, qm, *, electrolyte=False):
    oxy = [i for i, s in enumerate(signs) if s == "O"]
    hyd = [i for i, s in enumerate(signs) if s == "H"]
    if electrolyte:
        if set(signs) != {"Na", "Cl", "H", "O"} or signs.count("Na") != signs.count("Cl"):
            raise ValueError("Provide water and equal numbers of sodium and chloride ions")
        if any(signs[i - 1] in ("Na", "Cl") for i in qm):
            raise ValueError("Keep both ions in the MM region")
    if not oxy or len(hyd) != 2 * len(oxy) or (not electrolyte and len(signs) != 3 * len(oxy)):
        raise ValueError("The flexible H₂O force field only applies to neutral water molecules")
    inv = np.linalg.inv(cell)
    bonds = []
    counts = dict.fromkeys(oxy, 0)
    mask = [a in axes for a in "XYZ"]
    for i in hyd:
        d = xyz[oxy] - xyz[i]
        if axes != "NONE":
            scaled = d @ inv
            scaled[:, mask] -= np.rint(scaled[:, mask])
            d = scaled @ cell
        distances = np.linalg.norm(d, axis=1)
        k = int(np.argmin(distances))
        if not 0.55 < distances[k] < 1.32 or sum(distances < 1.32) != 1:
            raise ValueError(f"Ambiguous water connectivity at H atom {i + 1}")
        counts[oxy[k]] += 1
        bonds.append(f"ATOMS {oxy[k] + 1} {i + 1}")
        if (i + 1 in qm) != (oxy[k] + 1 in qm):
            raise ValueError("Select complete H₂O molecules for the QM region")
    if set(counts.values()) != {2}:
        raise ValueError("Each water oxygen needs two hydrogens")
    return section("GENERATE", "BONDPARM_FACTOR 0.01", section("BOND ADD", *bonds))


def classical(o, signs, xyz, cell, axes, qm, charge):
    elements = list(dict.fromkeys(signs))
    types = signs
    if o.potential in ("AMBER topology", "Amber14 from PDB", "OpenFF ligand", "Amber14 + OpenFF"):
        from .amber import amber

        return amber(o, signs, xyz, cell, axes, charge, qm)
    if o.potential == "CHARMM PSF":
        from .forcefield import charmm

        return charmm(o, signs, axes, charge, xyz, cell, qm)
    if o.potential == "Custom MM":
        if not o.mm:
            raise ValueError("Supply the contents of &MM")
        if o.types:
            types = [token(t) for t in o.types.split()]
            if len(types) != len(signs):
                raise ValueError("Supply one MM type per atom, in coordinate order")
            if o.method == "QMMM" and any(types[i - 1] != signs[i - 1] for i in qm):
                raise ValueError("Use elemental labels on QM atoms or provide a full template")
        return section("MM", o.mm), o.topology, types
    if axes not in {"XYZ", "NONE"}:
        raise ValueError("Use custom MM electrostatics for partial periodicity")
    electrolyte = o.potential in ("NaCl · flexible TIP3P", "NaCl · CHARMM TIP3P")
    modified = o.potential in ("Water · CHARMM TIP3P", "NaCl · CHARMM TIP3P")
    water = electrolyte or modified or o.potential == "Water · flexible"
    clauses = []
    pairs = []
    use_ewald = False
    if o.potential == "MACE · Cu test":
        if set(elements) != {"Cu"}:
            raise ValueError("The included MACE test model is for copper only")
        o.potential, o.model, o.order = "MACE", "MACE/MACE_scratch_run-3.model-cp2k.pth", "Cu"
    if o.potential == "DeepMD · H₂O test":
        water_checks(signs, xyz, cell, axes, set(qm))
        o.potential, o.model, o.order = "DeepMD", "DeePMD/water_dpa2.pth", "O H"
    if o.potential in ("MACE", "DeepMD", "Allegro", "NequIP"):
        from .model_store import resolve

        registered = o.model.startswith("@")
        o.model = resolve(o.model, o.potential)
        if charge:
            raise ValueError(
                "The model input has no charge setting. Use a matching neutral system."
            )
        if qm:
            raise ValueError("Provide an explicit QM/MM template for machine-learned potentials")
        if not o.model or any(c.isspace() for c in o.model) or any(c in o.model for c in '\n\r"#!'):
            raise ValueError("Provide a model file without spaces accessible on this Mac")
        from .potentials import inspect_model
        from .runtime import DATA

        source = Path(o.model)
        if not source.is_absolute():
            source = DATA / source
        metadata = inspect_model(source) if source.is_file() else {}
        names = metadata.get("elements", [])
        if names and (metadata["method"] != o.potential or not set(elements) <= set(names)):
            raise ValueError("Model type or elements differ from the structure")
        order = o.order.split() or [s for s in names if s in elements]
        if (
            len(order) != len(set(order))
            or not set(elements) <= set(order)
            or any(t not in SYMBOL_TO_Z for t in order)
        ):
            raise ValueError(
                "Specify the model's ordered element list including every structure element"
            )
        mapping = (
            "ATOMS_DEEPMD_TYPE " + " ".join(str((names or order).index(s)) for s in order)
            if o.potential == "DeepMD"
            else ""
        )
        if registered:
            o.model = source.name
        family = o.potential.upper()
        if o.potential in ("NequIP", "Allegro"):
            if names and names != order:
                raise ValueError("Use the deployed NequIP atom order")
            mapping = f"MODEL_TYPE {family}\nUNIT_ENERGY eV\nUNIT_FORCES eV*angstrom^-1\nUNIT_LENGTH angstrom"
            family = "NEQUIP"
        pairs.append(
            section(family, "ATOMS " + " ".join(order), mapping, f"POT_FILE_NAME {o.model}")
        )
    else:
        if water:
            if charge:
                raise ValueError("Flexible water requires total charge zero")
            if electrolyte and not modified and axes != "XYZ":
                raise ValueError("NaCl · flexible TIP3P requires a periodic cell")
            connectivity = water_checks(signs, xyz, cell, axes, set(qm), electrolyte=electrolyte)
            if (
                qm
                and o.coupling == "COULOMB"
                and o.electronic in ("PM6", "PM6-FM")
                and not modified
            ):
                choice = "NaCl" if electrolyte else "Water"
                raise ValueError(
                    f"{o.electronic}/MM with point charges can collapse at a QM H–MM O contact. "
                    f"This preset has no hydrogen repulsion. Review and select {choice} · CHARMM TIP3P "
                    "or supply validated Custom MM parameters."
                )
            if electrolyte or modified:
                if qm and o.qm_charge:
                    raise ValueError("Use a neutral QM region of complete water molecules")
                if axes == "XYZ":
                    heights = 1 / np.linalg.norm(np.linalg.inv(cell), axis=0)
                    if o.rcut <= 0 or 2 * o.rcut >= min(heights):
                        raise ValueError(
                            "Use a positive cutoff below half the smallest cell height"
                        )
                elif o.rcut <= 0:
                    raise ValueError("Use a positive cutoff")
            gas = 0.00831446261815324
            if modified:
                # CHARMM modified TIP3P, HT/OT/SOD/CLA from par_all27_prot_lipid.
                # Convert |epsilon| in kcal/mol and Rmin/2 in angstrom to K and sigma.
                params = {
                    atom: (epsilon * 4.184 / gas, 2 * radius / 2 ** (1 / 6), q)
                    for atom, epsilon, radius, q in (
                        ("O", 0.1521, 1.7682, -0.834),
                        ("H", 0.046, 0.2245, 0.417),
                        ("Na", 0.0469, 1.36375, 1),
                        ("Cl", 0.15, 2.27, -1),
                    )
                    if atom in elements
                }
            elif electrolyte:
                # OpenMM amber14/tip3p.xml. Convert kJ/mol to K and nm to angstrom.
                # CP2K CHARMM uses k*(x-x0)^2, OpenMM uses k*(x-x0)^2/2.
                params = {
                    "O": (0.635968 / gas, 3.150752406575124, -0.834),
                    "H": (0, 0, 0.417),
                    "Na": (0.3658460312 / gas, 2.439280690268249, 1),
                    "Cl": (0.148912744 / gas, 4.477656957373345, -1),
                }
            else:
                params = {"O": (78.198, 3.166, -0.8476), "H": (0, 0, 0.4238)}
            amber = electrolyte and not modified
            clauses.extend(
                [
                    section(
                        "BOND",
                        "KIND CHARMM",
                        "ATOMS O H",
                        "K [kcalmol*angstrom^-2] 553" if amber else "K [kcalmol*angstrom^-2] 450",
                        "R0 [angstrom] 0.9572",
                    ),
                    section(
                        "BEND",
                        "KIND CHARMM",
                        "ATOMS H O H",
                        "K [kcalmol*rad^-2] 100" if amber else "K [kcalmol*rad^-2] 55",
                        "THETA0 [deg] 104.52",
                    ),
                ]
            )
        else:
            params = {}
            for row in o.lj.splitlines():
                if not row.strip():
                    continue
                el, *rest = row.split()
                vals = numbers(" ".join(rest))
                if len(vals) != 3 or vals[0] < 0 or vals[1] <= 0 or el in params:
                    raise ValueError("Use a row per element, e.g. Ar 119.8 3.405 0")
                params[el] = vals
            if set(params) != set(elements):
                raise ValueError("Missing or extra LJ parameters. Required: " + ", ".join(elements))
            from .adaptive import particles

            clauses.extend(particles(o, params, xyz, cell, axes))
            elements.extend(s for s, _ in o.sites)
            if o.sites:
                clauses.append(section("SPLINE", "R0_NB [angstrom] 0.05"))
            if (
                abs(
                    sum(params[s][2] for s in signs)
                    + sum(params[s][2] for s, _ in o.sites)
                    - charge
                )
                > 1e-5
            ):
                raise ValueError("The partial charges do not match the total charge")
        for el in elements:
            clauses.append(section("CHARGE", "ATOM " + el, f"CHARGE {params[el][2]:g}"))
        use_ewald = axes == "XYZ" and any(v[2] for v in params.values())
        for a, b in combinations_with_replacement(elements, 2):
            eps = math.sqrt(params[a][0] * params[b][0])
            sigma = (params[a][1] + params[b][1]) / 2
            pairs.append(
                section(
                    "LENNARD-JONES",
                    f"ATOMS {a} {b}",
                    f"EPSILON [K_e] {eps:.12g}",
                    f"SIGMA [angstrom] {sigma or 1:.12g}",
                    f"RCUT [angstrom] {o.rcut:g}",
                )
            )
    ewald = (
        section("EWALD", "EWALD_TYPE SPME", "ALPHA 0.44", "GMAX 32", "O_SPLINE 6")
        if use_ewald
        else section("EWALD", "EWALD_TYPE NONE")
    )
    mm = section(
        "MM",
        section("FORCEFIELD", *clauses, section("NONBONDED", *pairs)),
        section("POISSON", ewald),
    )
    return (
        mm,
        ("CONN_FILE_FORMAT GENERATE\n" + connectivity if water else "CONN_FILE_FORMAT OFF"),
        types,
    )


def force_model(o, signs, axes):
    if o.method == "EIP":
        if o.run in ("ENERGY", "ENERGY_FORCE"):
            raise ValueError("This CP2K build cannot run EIP single points. Select MD for silicon.")
        if set(signs) != {"Si"}:
            raise ValueError("The CP2K EIP presets describe silicon")
        return section("EIP", "EIP_MODEL " + o.eip)
    if o.method in ("MIXED", "EMBED"):
        if not o.multi or "&FORCE_EVAL" not in o.extra.upper():
            raise ValueError(
                f"{o.method} needs a coupling block and component FORCE_EVAL sections. Use the template for independent geometries."
            )
        return section(o.method, o.multi)
    if o.method != "NNP":
        return ""
    if o.nnp == "Custom NNP":
        if not o.nnp_block:
            raise ValueError("Supply the contents of &NNP")
        return section("NNP", o.nnp_block)
    bulk = "NNP/bulkH2O-jcp2020-cnnp/nnp-"
    h, o_count = signs.count("H"), signs.count("O")
    if o.nnp.startswith("Bulk"):
        valid = set(signs) == {"H", "O"} and h == 2 * o_count and axes == "XYZ"
        paths = [bulk + str(i) for i in range(1, 9)]
    elif o.nnp == "Aqueous NaCl":
        valid = (
            set(signs) == {"H", "O", "Na", "Cl"}
            and h == 2 * o_count
            and signs.count("Na") == signs.count("Cl")
            and axes == "XYZ"
        )
        paths = ["NNP/NaClaq-cnnp/train_001"]
    else:
        helium = o.nnp == "H₃O⁺–He interaction"
        valid = (
            axes == "NONE"
            and set(signs) == ({"O", "H", "He"} if helium else {"O", "H"})
            and (
                h == 3 and o_count == 1
                if helium
                else (o_count == 1 and h == 2) or (1 <= o_count <= 4 and h == 2 * o_count + 1)
            )
        )
        paths = [
            "NNP/protH2OHelium-interaction-nnp" if helium else "NNP/protH2Ocluster-jctc2020-nnp"
        ]
    if not valid:
        raise ValueError("Check stoichiometry and periodicity for " + o.nnp)
    return section(
        "NNP",
        "NNP_INPUT_FILE_NAME " + paths[0] + "/input.nn",
        "SCALE_FILE_NAME " + paths[0] + "/scaling.data",
        *(section("MODEL", "WEIGHTS " + path + "/weights") for path in paths),
    )


def global_block(o):
    if o.walltime and not re.fullmatch(r"\d+(?::[0-5]\d:[0-5]\d)?", o.walltime):
        raise ValueError("Use seconds or HH:MM:SS for WALLTIME")
    if o.seed and not re.fullmatch(r"[+-]?\d+", o.seed):
        raise ValueError("SEED needs an integer")
    return section(
        "GLOBAL",
        "PROJECT calculation",
        "PRINT_LEVEL " + o.printing,
        "RUN_TYPE " + o.run,
        "WALLTIME " + o.walltime if o.walltime else "",
        "SEED " + o.seed if o.seed else "",
        "ECHO_INPUT T" if o.echo == "On" else "",
        o.extra_global,
    )


SHOCK = {"MSST", "MSST_DAMPED"}
CELL_DYNAMICS = SHOCK | {"NPT_I", "NPT_F", "NPE_F", "NPE_I", "NPT_IA"}


def bath(o):
    if o.ensemble == "LANGEVIN":
        return section("LANGEVIN", f"GAMMA {o.md_gamma:g}")
    if o.ensemble == "REFTRAJ":
        if not re.fullmatch(r"[a-zA-Z0-9_./ -]+", o.reftraj):
            raise ValueError("Check trajectory path")
        return section(
            "REFTRAJ",
            "TRAJ_FILE_NAME " + quoted(o.reftraj),
            "EVAL " + o.ref_eval,
            f"LAST_SNAPSHOT {o.steps}",
        )
    if o.ensemble in SHOCK:
        return section(
            "MSST",
            f"VSHOCK {o.shock_speed:g}",
            f"CMASS {o.shock_mass:g}",
            f"PRESSURE [bar] {o.pressure:g}",
            f"GAMMA {o.md_gamma:g}" if o.ensemble == "MSST_DAMPED" else "",
        )
    if o.ensemble not in {"NVT", "NVT_ADIABATIC", "NPT_I", "NPT_F", "NPT_IA"}:
        return ""
    t = o.thermostat
    args = [f"TIMECON [fs] {o.tau:g}"]
    if t == "GLE":
        a = np.array([row.split() for row in o.gle_matrix.splitlines() if row.strip()], float)
        if (
            a.ndim != 2
            or len(a) != a.shape[1]
            or not np.isfinite(a).all()
            or min(np.linalg.eigvalsh(a + a.T)) <= 0
        ):
            raise ValueError(
                "GLE requires a square drift matrix with positive definite symmetric part"
            )
        args = [f"NDIM {len(a)}", *("A_LIST " + " ".join(map(str, row)) for row in a)]
    elif t == "AD_LANGEVIN":
        args = [f"TIMECON_NH [fs] {o.tau:g}", f"TIMECON_LANGEVIN [fs] {o.tau:g}"]
    return section(
        "THERMOSTAT",
        "TYPE " + t,
        "REGION " + ("MASSIVE" if t == "GLE" else o.thermo_region),
        section(t, *args),
    )


def motion(o, ranks, locked, axes, blocks):
    parts = list(blocks)
    if o.kick != "Off":
        parts.append(section("MD", f"STEPS {o.rt_steps}", f"TIMESTEP [au_t] {o.rt_time:.12g}"))
    if o.run in ("GEO_OPT", "CELL_OPT"):
        load = ""
        if o.run == "CELL_OPT" and o.pressure_gpa:
            value = float(o.pressure_gpa)
            if not math.isfinite(value):
                raise ValueError("External pressure in GPa must be finite")
            load = f"EXTERNAL_PRESSURE [GPa] {value:.14g}"
        parts.append(
            section(o.run, "OPTIMIZER " + o.optimizer, "MAX_ITER " + str(o.iterations), load)
        )
    if o.run == "MD":
        thermo = bath(o)
        pressure = section("BAROSTAT") if o.ensemble in SHOCK else ""
        if o.ensemble.startswith(("NPT", "NPE")):
            baro = ""
            if o.ensemble.startswith("NPT"):
                if o.cell_thermostat == "SAME_AS_PARTICLE" and o.thermostat not in ("NOSE", "CSVR"):
                    raise ValueError("Select an explicit CSVR or NOSE cell thermostat")
                baro = section("THERMOSTAT", "TYPE " + o.cell_thermostat)
            pressure = section(
                "BAROSTAT",
                f"PRESSURE [bar] {o.pressure:g}",
                f"TIMECON [fs] {o.barostat_tau:g}",
                baro,
            )
        parts.append(
            section(
                "MD",
                "ENSEMBLE " + o.ensemble,
                f"STEPS {o.steps}",
                f"TIMESTEP [fs] {o.dt:g}",
                f"TEMPERATURE [K] {o.temp:g}",
                thermo,
                pressure,
            )
        )
    if o.run == "PINT":
        prep = o.replica or ranks // math.gcd(ranks, o.beads)
        if ranks % prep or (o.beads * prep) % ranks:
            raise ValueError(
                f"{ranks} MPI ranks cannot split {o.beads} beads into groups of {prep}. Set ranks per replica to 0 for automatic allocation."
            )
        thermo = {
            "NOSE": section("NOSE", "NNOS 3"),
            "NVE": "",
            "PILE": section("PILE", "LAMBDA 0.5", "TAU 1000"),
        }[o.pint_thermostat]
        if o.pint_thermostat == "PILE" and o.transform != "NORMAL":
            raise ValueError("PILE requires NORMAL transformation")
        parts.append(
            section(
                "PINT",
                f"P {o.beads}",
                f"PROC_PER_REPLICA {prep}",
                f"NUM_STEPS {o.steps}",
                f"DT {o.dt:g}",
                f"TEMP {o.temp:g}",
                f"NRESPA {o.respa}",
                "TRANSFORMATION " + o.transform,
                thermo,
            )
        )
    if o.run in ("GEO_OPT", "CELL_OPT", "MD"):
        stride = (
            o.md_stride
            if o.run == "MD" and o.method in ("FIST", "QMMM", "MIXED", "Quickstep")
            else 1
        )
        if stride > 1 and o.steps % stride:
            raise ValueError("Choose an MD output interval that divides the number of steps")
        each = section("EACH", f"{o.run} {stride}")
        parts.append(
            section(
                "PRINT",
                section("TRAJECTORY", "FORMAT XYZ", each),
                section("VELOCITIES", "FORMAT XYZ", "UNIT bohr*au_t^-1", each)
                if o.run == "MD" and o.vel_history == "On"
                else "",
                section("STRESS ON", each)
                if axes != "NONE"
                and (
                    o.stress in ("ANALYTICAL", "NUMERICAL")
                    or (
                        o.stress == "Auto"
                        and (o.run == "CELL_OPT" or (o.run == "MD" and o.ensemble in CELL_DYNAMICS))
                    )
                )
                else "",
                section("FORCES", "FORMAT XYZ", each) if o.force_history == "On" else "",
                section("CELL ON", each) if axes != "NONE" else "",
            )
        )
    if o.metadyn == "Umbrella" and (locked or getattr(o, "site_constraints", [])):
        raise ValueError("Combine umbrella and extra constraints in one native CONSTRAINT block")
    if getattr(o, "site_constraints", []):
        if locked:
            raise ValueError("Remove fixed atoms before using virtual sites")
        parts.append(section("CONSTRAINT", "CONSTRAINT_INIT T", *o.site_constraints))
    if locked:
        if o.run not in ("GEO_OPT", "CELL_OPT", "MD"):
            raise ValueError("Frozen atoms need MD or an optimization")
        parts.append(
            section(
                "CONSTRAINT",
                section(
                    "FIXED_ATOMS", "LIST " + " ".join(map(str, locked)), "COMPONENTS_TO_FIX XYZ"
                ),
            )
        )
    if o.method == "IPI":
        if not o.driver:
            raise ValueError("Specify the i-PI peer in MOTION / DRIVER")
        parts.append(section("DRIVER", o.driver))
    if o.extra_motion:
        parts.append(o.extra_motion)
    return section("MOTION", *parts) if parts else ""


def build(
    structure, values, charge=0, mult=1, frozen=(), ranks=1, *, hf_reference=False, target="Local"
):
    from .gpu import DIRECTIVE, LAYOUTS, layout
    from .physics import inspect

    text = _build(
        structure, values, charge, mult, frozen, ranks, hf_reference=hf_reference, target=target
    )

    if (
        values.get("bse_vectors") == "On"
        and values.get("bse", "Off") != "Off"
        and values.get("correlation") == "G0W0"
    ):
        from .response_io import select_engine, signed_input

        if target != "Local":
            from .targets import profile

            if not profile(target).get("signed_bse"):
                raise ValueError("Choose a target with native signed BSE vectors")
        if target != "Local" or select_engine("bse")[1] == "native":
            text = signed_input(text)
        text = "# VIBE_CP2K BSE_VECTORS\n" + text
    if values.get("as_gradient") == "On" and "# vibe-cp2k solver =" in text and integer(ranks) != 1:
        raise ValueError("Analytical socket gradients require one MPI rank")
    nodes = integer(values.get("nodes", 1))
    if nodes < 1 or integer(ranks) % nodes:
        raise ValueError("Select equal MPI ranks on each cluster node")
    if nodes > 1:
        text = f"# VIBE_CP2K NODES {nodes}\n" + text
    choice = values.get("gpu_layout", "Automatic")
    if choice != "Automatic":
        if layout(text):
            raise ValueError("Choose the GPU layout in either the input or the form")
        text = f"{DIRECTIVE} {LAYOUTS[choice]}\n" + text
    inspect(text)
    return text


def _build(
    structure, values, charge=0, mult=1, frozen=(), ranks=1, *, hf_reference=False, target="Local"
):
    o = options(values)
    o.target = target
    if target != "Local":
        from .targets import profile

        o.execution_profile = profile(target)
    o.hf_reference = hf_reference
    if hf_reference and (o.method != "Quickstep" or o.run != "ENERGY" or o.active == "Off"):
        raise ValueError("A path reference must match a molecular active-space calculation")
    ranks = integer(ranks)
    if ranks < 1:
        raise ValueError("At least one MPI rank is required")
    signs, xyz, cell, axes, note = geometry(structure, o)
    offset = xyz[0] - structure.atoms[0].position
    if o.solvent == "Water":
        if o.run == "BAND":
            raise ValueError("For NEB pack and equilibrate the complete endpoints separately")
        signs, xyz = methods.solvate(o, signs, xyz, cell, axes)
        note += f"# Initial packing with {o.nwater} additional waters. Relax and equilibrate before sampling.\n"
    from .response import configure

    response = configure(o, signs, mult)
    n = len(signs)
    locked = sorted(set(indices(o.frozen, n)) | {i + 1 for i in frozen})
    if any(i < 1 or i > n for i in locked):
        raise ValueError("Frozen atom outside current structure")

    def coord(labels):
        return section(
            "COORD", *(el + "  " + line(pos) for el, pos in zip(labels, xyz, strict=True))
        )

    cellblock = cell_section(cell, axes)
    if o.method == "MIXED" and (o.mix_first or o.mix_second or o.mix_more or o.mix_weights):
        from .subsystems import mixed

        return apply(mixed(structure, o, charge, mult, ranks, locked), o.xml_settings)
    if o.method == "EMBED" and o.embed_indices and not o.embed_source:
        from .subsystems import embed

        if locked:
            raise ValueError("Unfreeze atoms before generating EMBED")
        return apply(embed(structure, o, charge, mult, ranks), o.xml_settings)
    if o.method == "EMBED" and o.embed_source:
        import json

        from .subsystems import remap

        if locked or not re.search(
            r"(?im)^\s*RUN_TYPE\s+" + re.escape(o.run) + r"\s*$", o.embed_source
        ):
            raise ValueError("Match EMBED template run type and geometry")
        return apply(
            remap(
                o.embed_source,
                json.loads(o.embed_indices),
                signs,
                xyz,
                cellblock,
                rebuild=o.embed_map == "Rebuild",
                charges=json.loads(o.embed_charges) if o.embed_charges else None,
            ),
            o.xml_settings,
        )
    if o.method == "Template":
        if locked:
            raise ValueError(
                "Use the template to specify constraints. Unfreeze the selection first."
            )
        text = o.template
        linked = signs
        if o.atom_types:
            pairs = [pair.partition("=") for pair in o.atom_types.split()]
            if [name for name, _, _ in pairs] != list(signs):
                raise ValueError("Linked atom labels require the original atom order and elements")
            linked = [token(value) for _, _, value in pairs]
        for key, replacement in (("{{COORD}}", coord(linked)), ("{{CELL}}", cellblock)):
            if key not in text:
                raise ValueError(f"Template must contain {key} inside SUBSYS")
            text = text.replace(key, replacement)
        return apply(note + text + "\n", o.xml_settings)
    if axes not in {"XYZ", "NONE"} and o.method == "QMMM":
        raise ValueError("Partial periodicity in QMMM requires a custom template")
    stress = o.run == "CELL_OPT" or (o.run == "MD" and o.ensemble in CELL_DYNAMICS)
    if stress and axes != "XYZ":
        raise ValueError("Cell optimization or NPT requires three periodic axes")
    if (
        axes != "XYZ"
        and o.method in ("Quickstep", "QMMM")
        and o.electronic in GRID
        and o.poisson in ("Auto", "ANALYTIC")
        and not np.allclose(cell, np.diag(np.diag(cell)))
    ):
        raise ValueError("ANALYTIC electrostatics requires an axis-aligned orthorhombic cell")
    qm = indices(o.qm_atoms, n) if o.method == "QMMM" else []
    if o.method == "QMMM" and o.qm_groups:
        from .adaptive import select

        if o.run not in ("ENERGY", "ENERGY_FORCE"):
            raise ValueError(
                "Adaptive partitions change between snapshots. Use --adaptive-series for trajectories."
            )
        qm, o.qm_charge, _ = select(o, xyz, cell, axes, qm)
    if o.method == "QMMM" and not 0 < len(qm) < n:
        raise ValueError("Choose a nonempty QM region and leave atoms in the MM region")
    topology = o.potential in (
        "CHARMM PSF",
        "AMBER topology",
        "Amber14 from PDB",
        "OpenFF ligand",
        "Amber14 + OpenFF",
    )
    prepared = (
        classical(o, signs, xyz, cell, axes, qm, integer(charge)) if qm and topology else None
    )
    if prepared:
        note += o.boundary_summary
    from .subsystems import cuts

    caps = [r[3] for r in cuts(o.qm_links, qm, n)] if qm else []
    kinds = electrons = mm = top = qmmm = ""
    types = signs
    if o.method in ("Quickstep", "QMMM"):
        region = [signs[i - 1] for i in qm] + caps if qm else signs
        if o.auto_setup != "Manual":
            from .selection import configure

            note += configure(o, region, "NONE" if qm else axes, o.qm_mult if qm else integer(mult))
        electrons, kinds = electronic(
            o,
            region,
            "NONE" if qm else axes,
            o.qm_charge if qm else integer(charge),
            o.qm_mult if qm else integer(mult),
            cell,
        )
    if o.method in ("FIST", "QMMM"):
        mm, top, types = prepared or classical(o, signs, xyz, cell, axes, qm, integer(charge))
        if o.components == "On":
            if re.search(r"(?im)^\s*&PRINT\b", mm):
                raise ValueError(
                    "Configure DERIVATIVES and EWALD_INFO in the existing MM print section"
                )
            mm = (
                mm.removesuffix("&END MM")
                + section("PRINT", section("DERIVATIVES ON"), section("EWALD_INFO ON"))
                + "\n&END MM"
            )
        assigned = {}
        for label, el in zip(types, signs, strict=True):
            if assigned.setdefault(label, el) != el:
                raise ValueError("An MM atom type cannot mean two elements")
        kinds += "".join(
            "\n" + section("KIND " + label, "ELEMENT " + el)
            for label, el in assigned.items()
            if label != el
        )
    if qm:
        lengths = numbers(o.qm_box)
        if lengths and (len(lengths) != 3 or min(lengths) <= 0):
            raise ValueError("QM box needs three positive lengths")
        qcell = np.diag(lengths) if lengths else cell
        if not np.allclose(qcell, np.diag(np.diag(qcell))):
            raise ValueError("Specify orthorhombic QM cell lengths")
        groups = {}
        for i in qm:
            groups.setdefault(signs[i - 1], []).append(str(i))
        if o.coupling == "COULOMB" and o.electronic in GRID:
            raise ValueError("Grid methods need GAUSS or NONE coupling")
        if (
            axes == "XYZ"
            and o.electronic in ("PM6", "PM6-FM")
            and o.coupling == "COULOMB"
            and o.run == "MD"
        ):
            note += "# Check conserved-quantity drift for periodic PM6/MM point charges before production.\n"
        coupling = "ECOUPL " + o.coupling
        if o.coupling == "GAUSS":
            if o.electronic in ("DFTB", *XTB) and not re.search(
                r"(?im)^\s*NOCOMPATIBILITY\b", o.qm_extra
            ):
                coupling += "\nNOCOMPATIBILITY"
            if o.qm_center_grid == "On":
                if re.search(r"(?im)^\s*CENTER(?:_GRID)?\b", o.qm_extra):
                    raise ValueError(
                        "Specify QM centering only once in the form or extra QM/MM section"
                    )
                coupling += "\nCENTER_GRID T"
            if o.qm_gmax:
                if axes != "XYZ":
                    raise ValueError("Periodic GEEP requires XYZ boundaries and positive GMAX")
                if re.search(r"(?im)^\s*(?:&PERIODIC|NOCOMPATIBILITY)\b", o.qm_extra):
                    raise ValueError(
                        "Specify periodic GEEP in the form or the extra QM/MM section only once"
                    )
                coupling += "\nNOCOMPATIBILITY\n" + section("PERIODIC", f"GMAX {o.qm_gmax}")
            coupling += "\nUSE_GEEP_LIB 9"
        from .subsystems import links

        qmmm = section(
            "QMMM",
            coupling,
            cell_section(qcell, "NONE"),
            *(section("QM_KIND " + k, "MM_INDEX " + " ".join(ids)) for k, ids in groups.items()),
            *links(o.qm_links, qm, n),
            o.qm_extra,
        )
    if o.method == "SIRIUS":
        if charge or mult != 1:
            raise ValueError(
                "Use neutral cells and multiplicity 1 for SIRIUS. Specify spin orientation with site moments."
            )
        electrons, kinds = methods.sirius(o, signs, axes)
    colvar, blocks = methods.motion_blocks(o, signs, xyz, offset, ranks)
    if getattr(o, "sites", []):
        for label, pos in o.sites:
            kinds += "\n" + section("KIND " + label, "ELEMENT H", "MASS 0")
            types = [*types, label]
            xyz = np.vstack((xyz, pos))
    subsys = section(
        "SUBSYS", cellblock, coord(types), section("TOPOLOGY", top) if top else "", kinds, colvar
    )
    tensor = o.stress
    if stress and tensor in ("NONE", "DIAGONAL_ANALYTICAL", "DIAGONAL_NUMERICAL"):
        raise ValueError("Select a full stress tensor for variable-cell calculations")
    if stress and tensor == "Auto":
        tensor = "ANALYTICAL"
    if o.method == "FIST" and o.potential == "MACE" and tensor == "ANALYTICAL":
        from .potentials import inspect_model
        from .runtime import DATA, TORCH

        rev = TORCH.with_name("CP2K_REVISION")
        model_file = DATA / o.model
        if (
            rev.is_file()
            and rev.read_text().strip() == "42191ad0de039d617a418d279791b93225adaaab"
            and model_file.is_file()
            and inspect_model(model_file)["sha256"]
            == "e980aee67272e278d5305a3e69e1c466b2e136f160c13c289b894e14f1757d6f"
        ):
            note += "# Numerical MACE stress for this build: incompatible analytical virial rank.\n"
            tensor = "NUMERICAL"
    outputs = []
    if o.run == "ENERGY_FORCE":
        outputs.append(section("FORCES ON"))
    if tensor not in ("Auto", "NONE"):
        outputs.append(section("STRESS_TENSOR ON"))
    nto = ""
    if o.tddft == "On" and o.nto_states:
        states = indices(o.nto_states, o.nstates)
        if not states or max(states) > 999 or axes != "NONE":
            raise ValueError("Select molecular TDDFPT states 1..999 within NSTATES")
        nto = section(
            "PRINT",
            section(
                "NTO_ANALYSIS ON",
                "STATE_LIST " + " ".join(map(str, states)),
                "THRESHOLD 0.999999",
                "INTENSITY_THRESHOLD 0",
                "CUBE_FILES T",
                "STRIDE 1 1 1",
                "APPEND F",
            ),
        )
    model = force_model(o, signs, axes)
    force = section(
        "FORCE_EVAL",
        "METHOD " + o.method,
        "STRESS_TENSOR " + tensor if tensor != "Auto" else "",
        model,
        electrons,
        mm,
        qmmm,
        subsys,
        section("PRINT", *outputs) if outputs else "",
        section(
            "PROPERTIES",
            section("TDDFPT", f"NSTATES {o.nstates}", "MAX_ITER 60", "CONVERGENCE [eV] 0.001", nto),
        )
        if o.tddft == "On"
        else "",
        response,
        o.extra_force,
    )
    global_section = global_block(o)
    body = [
        global_section,
        force,
        motion(o, ranks, locked, axes, blocks),
        section("VIBRATIONAL_ANALYSIS", "DX 0.01", "INTENSITIES T" if o.infrared == "On" else "")
        if o.run == "VIBRATIONAL_ANALYSIS"
        else "",
        o.extra,
    ]
    from .runs import setup

    text = setup(
        note + "\n\n".join(v for v in body if v) + "\n",
        o,
        signs,
        xyz,
        axes,
        integer(charge),
        integer(mult),
        ranks,
    )
    return apply(text, o.xml_settings)


def generate(structure, values, **kwargs):
    from vibeviewer.input_writers import InputBundle

    text = build(structure, values, **kwargs)
    return InputBundle(
        "CP2K",
        "calculation.inp",
        {"calculation.inp": text},
        command=("cp2k", "-i", "calculation.inp", "-o", "calculation.out"),
    )
