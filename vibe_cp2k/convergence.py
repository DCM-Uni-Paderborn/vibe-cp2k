"""Joint convergence on a ladder of numerical controls with one fixed physical model."""

import json
import re
from contextlib import chdir
from pathlib import Path

import numpy as np

UNITS = {
    "Energy": "Ha",
    "Forces": "Ha/bohr",
    "Stress": "bar",
    "Gap": "eV",
    "GW gap": "eV",
    "RPA": "Ha",
    "MP2": "Ha",
    "BSE": "eV",
    "Active energy": "Ha",
}


def ladder(opts, axes, budget):
    from .fields import GRID
    from .generator import options

    o = options(opts)
    method = o.method
    if not 3 <= budget <= 20:
        raise ValueError("Choose 3–20 levels")
    points = []
    for i in range(budget):
        row = {}
        if method in ("Quickstep", "QMMM"):
            row["eps"] = max(1.0e-13, o.eps * 10.0**-i)
            if o.electronic in GRID:
                row.update(cutoff=o.cutoff + 100 * i, rel_cutoff=o.rel_cutoff + 10 * i)
            if o.active == "block2 DMRG":
                row["dmrg_bond"] = o.dmrg_bond * (i + 1)
            if o.correlation in ("G0W0", "RI-RPA"):
                row["quadrature"] = o.quadrature + 8 * i
        if method == "SIRIUS":
            row.update(pw=o.pw + 4 * i, gk=o.gk + i)
        if method == "FIST":
            key = "amber_cutoff" if o.potential == "AMBER topology" else "rcut"
            if o.potential not in (
                "Lennard-Jones",
                "Water · flexible",
                "NaCl · flexible TIP3P",
                "Water · CHARMM TIP3P",
                "NaCl · CHARMM TIP3P",
                "AMBER topology",
            ):
                raise ValueError(
                    "Fixed force model. Provide a numerical ladder or check time-step drift in MD"
                )
            row[key] = getattr(o, key) + i
        mesh = o.sirius_grid if method == "SIRIUS" else o.kmesh if method == "Quickstep" else ""
        if mesh:
            row["sirius_grid" if method == "SIRIUS" else "kmesh"] = " ".join(
                str(int(v) + (i if d in axes else 0))
                for d, v in zip("XYZ", mesh.split(), strict=True)
            )
        if not row:
            raise ValueError("Supply explicit numerical levels for this method")
        points.append(row)
    return points


def observations(log, targets, n):
    from .automation import measurement

    results = {}
    for name in targets:
        if name == "Energy":
            entries = re.findall(r"(?m)^\s*ENERGY\|.*?\[hartree\]\s+(\S+)", log)
            if not entries:
                raise ValueError("No total energy")
            value = float(entries[-1])
        elif name == "Active energy":
            from .embedding import result

            value = result(Path.cwd())["energy"]
        elif name in ("Gap", "Stress", "Forces"):
            value = measurement(log, name, n)
        else:
            from .excitations import excited

            data = excited(log)
            if name == "BSE":
                value = [row["energy_eV"] for row in data.get("bse_states", [])]
            else:
                value = data.get(
                    {
                        "GW gap": "gw_gap_eV",
                        "MP2": "mp2_correlation_Ha",
                        "RPA": "rpa_correlation_Ha",
                    }[name]
                )
        a = np.asarray(value, float)
        if not a.size or not np.isfinite(a).all():
            raise ValueError("Missing or nonfinite " + name)
        results[name] = a
    return results


def changes(before, after):
    if set(before) != set(after) or any(v.shape != before[k].shape for k, v in after.items()):
        raise ValueError("Observable dimensions changed between levels")
    return {k: float(np.max(abs(v - before[k]))) for k, v in after.items()}


def run(mode, xyz, cfg, opts, folder, plan, charge, mult):
    from .advice import diagnose
    from .core import SYMBOL_TO_Z
    from .dynamics import image
    from .edit import parse, select
    from .electronic import calculate
    from .generator import build, geometry, options
    from .quickstep import section
    from .runtime import preflight

    targets = json.loads(cfg["targets"])
    stable = int(cfg["stable"])
    budget = int(cfg["budget"])
    if (
        not isinstance(targets, dict)
        or not targets
        or set(targets) - UNITS.keys()
        or not all(0 < float(v) < np.inf for v in targets.values())
        or stable != cfg["stable"]
        or budget != cfg["budget"]
        or not 1 <= stable < budget <= 20
    ):
        raise ValueError("Check observable tolerances, stability count and budget")
    o = options(opts)
    symbols, x, cell, axes, _ = geometry(xyz, o)
    pbc = [d in axes for d in "XYZ"]
    if o.method in ("Quickstep", "SIRIUS"):
        nel = sum(SYMBOL_TO_Z[s] for s in symbols) - charge
        if mult < 1 or nel < mult - 1 or (nel - mult + 1) % 2:
            raise ValueError("Charge and multiplicity violate electron parity")
    for i in range(len(x) - 1):
        if np.min(np.linalg.norm(image(x[i + 1 :] - x[i], cell, pbc), axis=1)) < 0.2:
            raise ValueError("Sites closer than 0.2 Å. Check units, images and duplicates")
    levels = (
        json.loads(cfg["levels"]) if cfg.get("levels", "").strip() else ladder(opts, axes, budget)
    )
    if not isinstance(levels, list) or not stable < len(levels) <= budget:
        raise ValueError("Check ladder size")
    allowed = {
        "eps",
        "cutoff",
        "rel_cutoff",
        "kmesh",
        "pw",
        "gk",
        "sirius_grid",
        "quadrature",
        "rcut",
        "amber_cutoff",
        "dmrg_bond",
        "dmrg_sweeps",
        "qm_gmax",
        "mos",
        "basis",
        "basis_by_element",
        "ae_basis",
        "hfx_cutoff",
    }
    if any(
        not isinstance(lev, dict) or not lev or lev.keys() != levels[0].keys() or set(lev) - allowed
        for lev in levels
    ):
        raise ValueError("Keep the same numerical keys and physical model across all levels")
    report = {
        "method": mode,
        "engine": o.method,
        "units": {k: UNITS[k] for k in targets},
        "tolerances": targets,
        "converged": False,
        "levels": [],
        "stable": 0,
    }
    previous = None
    seen = set()
    for i, row in enumerate(levels):
        here = folder / f"level-{i + 1}"
        here.mkdir()
        settings = (
            opts
            | row
            | {
                "wavefunction": "Off",
                "run": "ENERGY_FORCE" if {"Forces", "Stress"} & targets.keys() else "ENERGY",
            }
        )
        if "Stress" in targets:
            settings["stress"] = "ANALYTICAL"
        if "Gap" in targets:
            if mult != 1 or o.spin == "UKS":
                raise ValueError("Select a restricted gapped system")
            settings["scf"] = "Diagonalization"
        try:
            if any(pbc):
                heights = 1 / np.linalg.norm(np.linalg.inv(cell), axis=0)
                for key in ["rcut", "amber_cutoff", "hfx_cutoff"]:
                    if key in row and 2 * float(row[key]) >= min(heights[pbc]):
                        raise ValueError("Enlarge cell before increasing the real-space cutoff")
            text = build(xyz, settings, charge, mult, ranks=plan.ranks)
            if "Gap" in targets:
                tree = parse(text)
                dft = select(select(tree, "FORCE_EVAL"), "DFT")
                if "ADDED_MOS" not in text:
                    select(dft, "SCF").children.append("ADDED_MOS 2")
                select(dft, "PRINT").children.extend(
                    parse(
                        section("MO ON", "EIGENVALUES T", "OCCUPATION_NUMBERS T", "COEFFICIENTS F")
                    ).children
                )
                text = "\n".join(tree.lines()) + "\n"
            if text in seen:
                raise ValueError("No distinct CP2K input. Check inactive controls")
            seen.add(text)
            with chdir(here):
                Path("calculation.inp").write_text(text)
                notes = preflight(Path.cwd())
                current = observations(calculate(text, plan), targets, len(x))
            change = changes(previous, current) if previous is not None else {}
            ok = bool(change) and all(v <= float(targets[k]) for k, v in change.items())
            report["stable"] = report["stable"] + 1 if ok else 0
            report["levels"].append(
                {
                    "controls": row,
                    "values": {k: v.tolist() for k, v in current.items()},
                    "changes": change,
                    "notes": notes,
                }
            )
            previous = current
            if report["stable"] >= stable:
                report.update(converged=True, recommended_settings=settings)
                (folder / "recommended.inp").write_text(text)
                break
        except Exception as exc:
            path = here / "calculation.out"
            report.update(
                failed_level=i + 1,
                error=str(exc),
                action=diagnose(
                    path.read_text(errors="replace")[-5000:] if path.exists() else str(exc)
                ),
            )
            raise
        finally:
            (folder / "diagnosis.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report
