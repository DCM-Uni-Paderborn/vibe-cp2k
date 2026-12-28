"""Fixed-cell, selected-coordinate optimization of CP2K EMBED single points."""

import json
from contextlib import chdir
from pathlib import Path

import numpy as np


def relax(energy, initial, moving, delta, maxstep, tolerance, iterations):
    """Central differences and monotone line search, in Å and hartree."""
    if not (
        0 < maxstep <= 1 and 1e-5 <= delta <= 0.1 and 0 < tolerance < np.inf and 0 < iterations
    ):
        raise ValueError("Check maximum displacement, finite difference, tolerance and iterations")
    xyz = np.array(initial, float)
    value = energy(xyz)
    for step in range(iterations + 1):
        gradient = np.zeros_like(xyz)
        for i in moving:
            for j in range(3):
                shift = np.zeros_like(xyz)
                shift[i, j] = delta
                gradient[i, j] = (energy(xyz + shift) - energy(xyz - shift)) / (2 * delta)
        largest = np.linalg.norm(gradient, axis=1).max()
        if not np.isfinite([value, largest]).all():
            raise ValueError("Nonfinite EMBED energy or gradient")
        yield xyz.copy(), float(value), -gradient
        if largest <= tolerance or step == iterations:
            return
        scale = maxstep / largest
        for _ in range(12):
            trial = xyz - scale * gradient
            actual = energy(trial)
            if actual < value - 1e-4 * scale * np.square(gradient).sum():
                xyz, value = trial, actual
                break
            scale *= 0.5
        else:
            return


def optimize(structure, settings, dest, plan, atoms, charge=0, mult=1, *, delta=0.005):
    from vibeviewer.qvf import QVFReader
    from vibeviewer.qvf_writer import QVFArchiveBuilder

    from .core import Atom, Structure
    from .generator import build, geometry, indices, options
    from .observables import read
    from .run_results import save, series

    values = {"method": "EMBED", "run": "ENERGY", **settings}
    opt = values.pop("optimization", {})
    if (
        values["method"] != "EMBED"
        or values["run"] != "ENERGY"
        or values.get("embed_source")
        or not values.get("embed_indices")
    ):
        raise ValueError("Choose generated EMBED ENERGY components")
    symbols, initial, cell, axes, _ = geometry(structure, options(values))
    pbc = [a in axes for a in "XYZ"]
    values.update(boundary="Structure", box="")
    moving = indices(atoms, len(symbols))
    if not moving:
        raise ValueError("Select mobile atoms with --embed-forces. Other atoms remain fixed.")
    dest = Path(dest).absolute()
    dest.mkdir()
    counter = 0

    def energy(xyz):
        nonlocal counter
        st = Structure([Atom(s, r) for s, r in zip(symbols, xyz, strict=True)], tuple(pbc), cell)
        inp = build(st, values, charge, mult, ranks=plan.ranks)
        d = dest / f"energy-{counter:06d}"
        counter += 1
        d.mkdir()
        with chdir(d):
            Path("calculation.inp").write_text(inp)
            plan.launch("calculation.inp", "calculation.out")
            with QVFReader(Path("calculation.qvf")) as reader:
                report = read(reader)
            if report["method"] != "EMBED" or not np.isfinite(report["total_Ha"]):
                raise ValueError("Missing or nonfinite EMBED energy")
            return float(report["total_Ha"])

    tolerance = float(opt.get("tolerance_Ha_A", 1e-3))
    steps = int(opt.get("steps", 20))
    positions = []
    report = {
        "method": "EMBED",
        "run_type": "GEO_OPT",
        "step": [],
        "potential_Ha": [],
        "max_force_Ha_A": [],
        "mobile_atoms": moving,
        "forces_Ha_A": [],
    }
    with (dest / "geometry.xyz").open("x") as out:
        for i, (xyz, e, f) in enumerate(
            relax(
                energy,
                initial,
                np.asarray(moving) - 1,
                delta,
                float(opt.get("max_step_A", 0.05)),
                tolerance,
                steps,
            )
        ):
            positions.append(xyz)
            report["step"].append(i)
            report["potential_Ha"].append(e)
            report["forces_Ha_A"].append(f[np.asarray(moving) - 1].tolist())
            report["max_force_Ha_A"].append(float(np.linalg.norm(f, axis=1).max()))
            print(len(xyz), f"EMBED step {i}, E = {e:.15g} Ha", sep="\n", file=out)
            for s, p in zip(symbols, xyz, strict=True):
                print(s, *p.tolist(), file=out)
            out.flush()
    converged = report["max_force_Ha_A"][-1] <= tolerance
    report.update(
        converged=converged,
        evaluations=counter,
        stop="tolerance"
        if converged
        else "iterations"
        if len(positions) > steps
        else "line search",
    )
    builder = QVFArchiveBuilder(program="CP2K", calculation="EMBED")
    series(builder, symbols, np.asarray(positions), report)
    save(
        builder,
        report,
        symbols,
        positions[0],
        cell.tolist() if any(pbc) else None,
        pbc,
        dest / "optimization.qvf",
    )
    (dest / "optimization.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report
