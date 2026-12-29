"""Specialized Quickstep protocols on the editor geometry."""

import json
import re
import shutil
from contextlib import chdir
from pathlib import Path

import numpy as np

from .core import Structure
from .edit import parse, select
from .generator import build, indices
from .quickstep import section


def keyword(value, allowed=None):
    if not re.fullmatch(r"[a-zA-Z0-9_+.*()-]+", value) or (allowed and value not in allowed):
        raise ValueError("Invalid option or basis name")
    return value


def prepare_fde(cfg):
    from .active import WORKER

    if (
        not WORKER.is_absolute()
        or not WORKER.is_file()
        or not re.fullmatch(r"[/a-zA-Z0-9_.+-]+", str(WORKER))
    ):
        raise ValueError("Configure CP2K_SOLVER_PYTHON with PySCF in a path without spaces")
    st = Structure.from_xyz(cfg["fragment"])
    job = {
        "atoms": [[a.symbol, a.position.tolist()] for a in st.atoms],
        "charge": int(cfg["charge_a"]),
        "spin": int(cfg["spin_a"]),
        "basis": keyword(cfg["basis_a"]),
        "solver": keyword(cfg["solver"], ["PBE", "HF"]),
    }
    shutil.copyfile(Path(__file__).with_name("fde_client.py"), "subsystem.py")
    Path("subsystem.json").write_text(json.dumps(job, allow_nan=False))
    Path("subsystem.sh").write_text(f'exec "{WORKER}" -IB subsystem.py\n')
    cycles = int(cfg["cycles"])
    if cycles < 1 or not 0 < cfg["mixing"] <= 1:
        raise ValueError("Check FDE cycles and mixing")
    return (
        section(
            "FDE ON",
            'COMMAND "sh subsystem.sh"',
            f"MAX_FT_ITER {cycles}",
            "FREEZE_AND_THAW " + ("T" if cycles > 1 else "F"),
            f"DENSITY_MIXING {float(cfg['mixing'])}",
        )
        + "\n"
        + section(
            "KG_METHOD",
            section("XC", section("XC_FUNCTIONAL", section("KE_GGA", "FUNCTIONAL PBE"))),
        )
    )


def decorate(mode, text, cfg, n):
    tree = parse(text)
    fe = select(tree, "FORCE_EVAL")
    dft = select(fe, "DFT")
    qs = select(dft, "QS")

    def add(parent, raw):
        parent.children.extend(parse(raw).children)

    if mode == "CDFT":
        outer = select(select(dft, "SCF"), "OUTER_SCF")
        outer.argument = "ON"
        if not outer.children:
            outer.children.extend(["MAX_SCF 10", "EPS_SCF 1.e-6"])
        atoms = indices(cfg["atoms"], n)
        weights = list(map(float, cfg["coeff"].split())) or [1.0] * len(atoms)
        if not atoms or len(weights) != len(atoms) or not np.isfinite(weights).all():
            raise ValueError("Supply one weight per selected atom")
        add(
            qs,
            section(
                "CDFT",
                f"TARGET {float(cfg['target'])}",
                f"STRENGTH {float(cfg['strength'])}",
                "TYPE_OF_CONSTRAINT BECKE",
                section(
                    "ATOM_GROUP",
                    "ATOMS " + " ".join(map(str, atoms)),
                    "COEFF " + " ".join(map(str, weights)),
                    "CONSTRAINT_TYPE " + keyword(cfg["constraint"]),
                ),
                section("BECKE_CONSTRAINT", "CUTOFF_TYPE GLOBAL", "GLOBAL_CUTOFF 5.0"),
                section(
                    "OUTER_SCF ON",
                    "TYPE CDFT_CONSTRAINT",
                    "OPTIMIZER BISECT",
                    "EPS_SCF 1.e-4",
                    f"MAX_SCF {int(cfg['cycles'])}",
                ),
            ),
        )
    elif mode == "ALMO":
        sizes = list(map(int, cfg["fragments"].split()))
        if not sizes or min(sizes) < 1 or sum(sizes) != n:
            raise ValueError("Check ALMO fragment sizes")
        subsystem = select(fe, "SUBSYS")
        select(subsystem, "TOPOLOGY").children.append("CONNECTIVITY USER")
        coords = select(subsystem, "COORD")
        groups = np.repeat(np.arange(1, len(sizes) + 1), sizes)
        coords.children = [
            f"{row} frag{i} {i}"
            for row, i in zip([r for r in coords.children if r.strip()], groups, strict=True)
        ]
        qs.children.append("ALMO_SCF T")
        add(
            dft,
            section(
                "ALMO_SCF",
                "ALMO_ALGORITHM DIAG",
                "ALMO_SCF_GUESS ATOMIC",
                "DELOCALIZE_METHOD " + keyword(cfg["delocalize"]),
                f"XALMO_R_CUTOFF_FACTOR {float(cfg['radius'])}",
                "RETURN_ORTHOGONALIZED_MOS T",
                section("ALMO_OPTIMIZER_DIIS", "EPS_ERROR 1e-5", "MAX_ITER 100", "N_DIIS 5"),
            ),
        )
    elif mode == "Hirshfeld":
        add(select(dft, "PRINT"), section("HIRSHFELD ON"))
    elif mode == "Wannier":
        cubes = cfg.get("output") == "Spreads and cubes"
        add(
            dft,
            section(
                "LOCALIZE",
                "METHOD " + keyword(cfg["algorithm"]),
                "MAX_ITER 500",
                section(
                    "PRINT",
                    section("WANNIER_CENTERS", "FILENAME =centers.xyz"),
                    section("WANNIER_SPREADS ON", "FILENAME =spread.dat") if cubes else "",
                    section("WANNIER_CUBES ON", "STRIDE 2 2 2") if cubes else "",
                ),
            ),
        )
    elif mode == "SCCS":
        if not cfg["epsilon"] >= 1 or not 0 < cfg["mixing"] <= 1:
            raise ValueError("Check permittivity and mixing")
        add(
            dft,
            section(
                "SCCS ON",
                "METHOD ANDREUSSI",
                f"DIELECTRIC_CONSTANT {float(cfg['epsilon'])}",
                f"MIXING {float(cfg['mixing'])}",
                "EPS_SCF 0.03",
                "EPS_SCCS 1e-5",
                "MAX_ITER 200",
            ),
        )
    elif mode == "RESP":
        if not 0 < cfg["rmin"] < cfg["rmax"] or int(cfg["stride"]) < 1:
            raise ValueError("Check the two sphere radii and stride")
        constraints = [
            section(
                "CONSTRAINT", "ATOM_LIST " + " ".join(map(str, indices(row, n))), "EQUAL_CHARGES"
            )
            for row in cfg["equal"].splitlines()
            if row.strip()
        ]
        add(
            select(fe, "PROPERTIES"),
            section(
                "RESP",
                f"STRIDE {int(cfg['stride'])}",
                *constraints,
                section(
                    "SPHERE_SAMPLING",
                    f"AUTO_RMIN_SCALE {float(cfg['rmin'])}",
                    f"AUTO_RMAX_SCALE {float(cfg['rmax'])}",
                    "AUTO_VDW_RADII_TABLE UFF",
                ),
            ),
        )
    elif mode == "Frozen density embedding":
        add(dft, prepare_fde(cfg))
    else:
        raise ValueError("Unknown electronic method")
    return "\n".join(tree.lines()) + "\n"


def calculate(text, plan):
    Path("calculation.inp").write_text(text)
    plan.launch("calculation.inp", "calculation.out", convert=False, replace_process=False)
    log = Path("calculation.out").read_text(errors="replace")
    if "PROGRAM ENDED" not in log or "SCF run NOT converged" in log or "[ABORT]" in log:
        raise ValueError("Inspect the failed calculation in calculation.out")
    return log


def details(mode, log):
    result = {"method": mode}
    energies = re.findall(r"(?m)^\s*ENERGY\|.*?\[hartree\]\s+(\S+)", log)
    if energies:
        result["total_Ha"] = float(energies[-1])
    if mode == "CDFT":
        result["measured"] = list(
            map(float, re.findall(r"Current value of constraint\s*:\s*(\S+)", log))
        )
        result["multiplier_Ha"] = list(
            map(float, re.findall(r"Strength of constraint\s*:\s*(\S+)", log))
        )
        result["converged"] = "CDFT SCF loop converged" in log and "CDFT SCF loop FAILED" not in log
    if mode == "ALMO":
        result["iterations_Ha"] = list(
            map(float, re.findall(r"(?m)^\s*(?:X)?ALMO SCF\s+\w+\s+\d+\s+([-\d.]+)\s+", log))
        )
    if mode == "RESP":
        result["charges_e"] = [
            float(x) for x in re.findall(r"(?m)^\s*RESP\s+\d+\s+\S+\s+(\S+)", log)
        ]
        result["rms"] = float(re.search(r"\(RMS\) error of RESP fit:\s+(\S+)", log)[1])
    if mode == "SCCS":
        result["solvation_Ha"] = float(
            re.findall(r"SCCS\|\s+Solvation free energy\s+\[Hartree\]\s+(\S+)", log)[-1]
        )
    if mode == "Hirshfeld":
        block = log.split("Hirshfeld Charges")[-1].split("Total Charge")[0]
        rows = [r.split() for r in block.splitlines() if re.match(r"\s*\d+\s+\S+\s+\d+\s+", r)]
        if not rows or "Hirshfeld Charges" not in log:
            raise ValueError("Missing Hirshfeld populations")
        result["charges_e"] = [float(r[-1]) for r in rows]
        result["populations_e"] = [float(r[3]) - float(r[-1]) for r in rows]
    if mode == "Wannier":
        result["iterations"] = [
            int(x) for x in re.findall(r"Localization\s+for spin\s+\d+ converged in\s+(\d+)", log)
        ]
        result["converged"] = bool(result["iterations"]) and "NOT converged" not in log
        if Path("spread.dat").exists():
            spread = Path("spread.dat").read_text().splitlines()
            result["spread_berry"] = [
                list(map(float, row.split()[1:]))
                for row in spread
                if len(row.split()) == 3 and row.split()[0].isdigit()
            ]
            result["cubes"] = sorted(p.name for p in Path.cwd().glob("*loc*.cube"))
        lines = Path("centers.xyz").read_text().splitlines()
        n = int(lines[0])
        result["centers_A"] = [list(map(float, row.split()[1:4])) for row in lines[-n:]]
    if mode == "Frozen density embedding":
        result["fde_Ha"] = list(map(float, re.findall(r"E\(FDE\)\s*=\s*(\S+)", log)))
        result["subsystem"] = [
            json.loads(line) for line in Path("subsystem.jsonl").read_text().splitlines()
        ]
        result["converged"] = "did not converge" not in log and len(result["subsystem"]) > 1
    return result


def run(mode, xyz, cfg, opts, dest, plan, charge, mult):
    opts = opts | {"method": "Quickstep", "run": "ENERGY", "wavefunction": "Off"}
    if mode == "Frozen density embedding" and (
        mult != 1 or opts.get("electronic", "GPW") != "GPW" or not opts.get("box")
    ):
        raise ValueError(
            "Use a closed-shell GPW environment with explicit cell and common coordinates"
        )
    with chdir(dest):
        text = decorate(mode, build(xyz, opts, charge, mult, ranks=plan.ranks), cfg, len(xyz.atoms))
        return details(mode, calculate(text, plan))
