"""Convergence, dimer refinement and block uncertainties for scientific workflows."""

import re
from contextlib import chdir
from pathlib import Path

import numpy as np

from .dynamics import statistics
from .edit import parse, select
from .electronic import calculate
from .generator import build
from .quickstep import section


def resample(values, block, rng):
    """Circular moving blocks preserve within-block serial dependence."""
    n = len(values)
    if not 1 <= block <= n // 2:
        raise ValueError("Provide at least two blocks per window")
    starts = rng.integers(n, size=(n + block - 1) // block)
    return values[(starts[:, None] + np.arange(block)).ravel()[:n] % n]


def uncertainty(cfg):
    col = int(cfg["column"])
    skip = int(cfg["skip"])
    if col < 1 or skip < 0 or int(cfg["samples"]) < 2:
        raise ValueError("Check column, skip and samples")
    values = np.loadtxt(cfg["file"], usecols=col - 1, skiprows=skip, ndmin=1)
    report = statistics(values)
    block = int(cfg["block"]) or max(
        1, min(len(values) // 2, int(np.ceil(len(values) / report["effective_samples"])))
    )
    rng = np.random.default_rng(int(cfg["seed"]))
    means = np.array([resample(values, block, rng).mean() for _ in range(int(cfg["samples"]))])
    report.update(
        block=block,
        bootstrap_sigma=float(means.std(ddof=1)),
        ci95=np.percentile(means, [2.5, 97.5]).tolist(),
    )
    return report


def convergence(xyz, cfg, opts, plan, charge, mult):
    axis = cfg["axis"]
    points = [s.strip() for s in cfg["values"].splitlines() if s.strip()]
    stable = int(cfg["stable"])
    tol = float(cfg["tolerance"])
    if not 0 < stable < len(points) or not 0 < tol < np.inf or len(set(points)) != len(points):
        raise ValueError(
            "Use distinct successive settings, a positive tolerance and a valid stability count"
        )
    if axis not in ("cutoff", "rel_cutoff", "eps", "kmesh", "quadrature"):
        raise ValueError("Unknown scan")
    if axis == "quadrature" and opts.get("correlation") not in ("RI-RPA", "G0W0"):
        raise ValueError("Select RI-RPA or GW for quadrature studies")
    result = {"parameter": axis, "values": [], "energy_Ha": [], "change_Ha": [], "converged": False}
    seen = set()
    for i, setting in enumerate(points):
        current = opts | {"run": "ENERGY", axis: setting, "wavefunction": "Off"}
        text = build(xyz, current, charge, mult, ranks=plan.ranks)
        if text in seen:
            raise ValueError("The chosen settings generate identical input")
        seen.add(text)
        job = Path(f"point-{i + 1}")
        job.mkdir()
        with chdir(job):
            log = calculate(text, plan)
        energies = re.findall(r"(?m)^\s*ENERGY\|.*?\[hartree\]\s+(\S+)", log)
        if not energies:
            raise ValueError("Missing energy for convergence study")
        value = float(energies[-1])
        if axis == "quadrature":
            from .excitations import excited

            data = excited(log)
            value = (
                data["gw_gap_eV"] / 27.211386245988
                if current["correlation"] == "G0W0"
                else data["rpa_correlation_Ha"]
            )
            result["observable"] = (
                "GW gap" if current["correlation"] == "G0W0" else "RPA correlation"
            )
        if not np.isfinite(value):
            raise ValueError("Nonfinite convergence observable")
        result["values"].append(setting)
        if i:
            result["change_Ha"].append(abs(value - result["energy_Ha"][-1]))
        result["energy_Ha"].append(value)
        if i >= stable and max(result["change_Ha"][-stable:]) <= tol:
            result.update(converged=True, recommended=setting)
            break
    return result


def dimer(xyz, cfg, opts, plan, charge, mult):
    from .core import Structure

    settings = opts | {
        "run": "GEO_OPT",
        "optimizer": "CG",
        "iterations": int(cfg["steps"]),
        "wavefunction": "Off",
    }
    tree = parse(build(xyz, settings, charge, mult, ranks=plan.ranks))
    geo = select(select(tree, "MOTION"), "GEO_OPT")
    vector = ""
    if cfg["direction"].strip():
        v = np.asarray(cfg["direction"].split(), float).reshape(len(xyz.atoms), 3)
        if not np.isfinite(v).all() or not np.linalg.norm(v):
            raise ValueError("Check the dimer mode vector")
        vector = section("DIMER_VECTOR", *(" ".join(map(str, row)) for row in v))
    if int(cfg["rotation"]) < 1 or cfg["dr"] <= 0:
        raise ValueError("Check dimer rotation and separation")
    cg = section("CG", "MAX_STEEP_STEPS 0", section("LINE_SEARCH", "TYPE 2PNT"))
    rotation = section("ROT_OPT", "OPTIMIZER CG", f"MAX_ITER {int(cfg['rotation'])}", cg)
    dimer = section("DIMER", f"DR {float(cfg['dr'])}", "INTERPOLATE_GRADIENT", vector, rotation)
    geo.children.append("TYPE TRANSITION_STATE")
    geo.children.extend(
        parse(cg + "\n" + section("TRANSITION_STATE", "METHOD DIMER", dimer)).children
    )
    log = calculate("\n".join(tree.lines()) + "\n", plan)
    snapshots = Path("calculation-pos-1.xyz").read_text().splitlines()
    n = len(xyz.atoms)
    if len(snapshots) % (n + 2):
        raise ValueError("Incomplete dimer coordinates")
    final = Path("candidate.xyz")
    final.write_text("\n".join(snapshots[-n - 2 :]) + "\n")
    result = {
        "method": "Dimer",
        "converged": "GEOMETRY OPTIMIZATION COMPLETED" in log,
        "candidate": final.name,
        "energy_Ha": [float(x) for x in re.findall(r"(?m)^\s*ENERGY\|.*?\[hartree\]\s+(\S+)", log)],
    }
    if cfg["check"] == "Vibrational analysis":
        geometry = Structure(Structure.from_xyz(final).atoms, xyz.pbc, xyz.lattice_vectors)
        Path("curvature").mkdir()
        with chdir("curvature"):
            vib = calculate(
                build(
                    geometry,
                    opts | {"run": "VIBRATIONAL_ANALYSIS", "wavefunction": "Off"},
                    charge,
                    mult,
                    ranks=plan.ranks,
                ),
                plan,
            )
        freq = [
            float(f)
            for line in vib.splitlines()
            if "VIB|Frequency (cm^-1)" in line
            for f in line.split("cm^-1)")[-1].split()
        ]
        if not freq:
            raise ValueError("Check calculated frequencies")
        result.update(frequency_cm1=freq, imaginary_modes=sum(f < -20 for f in freq))
        result["first_order_saddle"] = result["converged"] and result["imaginary_modes"] == 1
    return result


def run(mode, xyz, cfg, opts, dest, plan, charge, mult):
    with chdir(dest):
        if mode == "Statistical uncertainty":
            return uncertainty(cfg)
        fn = dimer if mode == "Transition state" else convergence
        return fn(xyz, cfg, opts, plan, charge, mult)
