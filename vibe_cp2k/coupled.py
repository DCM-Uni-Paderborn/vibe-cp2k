"""Restartable coupled trajectories with constrained distances and prescribed strain."""

import re
import shutil
import subprocess
from contextlib import chdir
from pathlib import Path

import numpy as np

from .core import SYMBOL_TO_Z, Atom, Structure
from .coupling import AU_FS, BOHR
from .dynamics import image
from .generator import build, geometry, indices, options
from .mixing import distance, mixed, pressure_step, spin, switch


def partitions(x, cell, pbc, core, groups, inner, outer, charge, floor=0.0, soft=0.0):
    """Quintic switch per whole group, including gradients of the mixing weights."""
    seen = set(core)
    active = list(core)
    transitions = []
    if not active or not 0 < inner < outer:
        raise ValueError("Check QM atoms and transition shell")
    for line in groups.splitlines():
        if not line.strip():
            continue
        q, atoms = line.split(maxsplit=1)
        group = indices(atoms, len(x))
        if not group or seen.intersection(group):
            raise ValueError("QM groups must be disjoint")
        seen.update(group)
        a = np.array(group) - 1
        b = np.array(core) - 1
        r, derivative = distance(x, a, b, cell, pbc, soft)
        if r <= inner:
            active += group
            charge += int(q)
        elif r < outer:
            w, grad = switch(r, derivative, inner, outer)
            transitions.append(((group, int(q), w, grad), ([], 0, 1 - w, -grad)))
    if not 0 <= floor < 0.5:
        raise ValueError("Choose a partition weight cutoff in [0,0.5)")
    if len(active) + sum(len(pair[0][0]) for pair in transitions) >= len(x):
        raise ValueError("Keep at least one permanent MM atom")

    def walk(i, atoms, q, w, g):
        if floor and w <= floor:
            return
        if i == len(transitions):
            if floor and w < 2 * floor:
                t = (w - floor) / floor
                factor = t * t * (3 - 2 * t)
                g = g * (factor + w * 6 * t * (1 - t) / floor)
                w *= factor
            yield sorted(atoms), q, w, g
            return
        for group, dq, wi, gi in transitions[i]:
            yield from walk(i + 1, atoms + group, q + dq, w * wi, g * wi + w * gi)

    def retained():
        return walk(0, active, charge, 1.0, np.zeros_like(x, float))

    if not floor:
        yield from retained()
        return
    norm = 0.0
    grad = np.zeros_like(x, float)
    for _, _, w, g in retained():
        norm += w
        grad += g
    if norm <= 1.0e-12:
        raise ValueError("Decrease cutoff to retain adaptive partitions")
    for atoms, q, w, g in retained():
        yield atoms, q, w / norm, (g - grad * (w / norm)) / norm


def gro_box(cell):
    """GROMACS stores the diagonal first, then xy, xz, yx, yz, zx and zy."""
    a = np.asarray(cell, float) / 10.0
    if (
        a.shape != (3, 3)
        or not np.isfinite(a).all()
        or np.min(np.diag(a)) <= 0
        or np.max(abs(np.triu(a, 1))) > 1.0e-10
        or abs(a[1, 0]) > a[0, 0] / 2
        or abs(a[2, 0]) > a[0, 0] / 2
        or abs(a[2, 1]) > a[1, 1] / 2
    ):
        raise ValueError("Supply a reduced lower triangular GROMACS cell")
    if np.allclose(a, np.diag(np.diag(a)), rtol=0, atol=1.0e-12):
        return np.diag(a)
    return a.ravel()[[0, 4, 8, 1, 2, 3, 5, 6, 7]]


def subtractive(r, symbols, selection, calculate):
    """Mechanical embedding for a complete neutral, closed-shell fragment."""
    ids = np.asarray(selection, int) - 1
    if not 0 < len(ids) < len(r) or len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= len(r):
        raise ValueError("Choose a proper, nonempty fragment")
    energy, force = calculate(r, symbols, "full")
    sub = [symbols[i] for i in ids]
    for label, sign in (("low", -1), ("high", 1)):
        e, g = calculate(r[ids], sub, label)
        energy += sign * e
        force[ids] += sign * g
    return energy, force


def project(x, v, masses, bonds, cell, pbc):
    """Mass-weighted SHAKE-style position projection and tangential velocities."""
    for velocity in (False, True):
        for _ in range(150):
            worst = 0.0
            for i, j, length in bonds:
                d = image((x[i] - x[j])[None], cell, pbc)[0]
                r = np.linalg.norm(d)
                if r < 1e-10:
                    raise ValueError("Coincident constrained atoms")
                u = d / r
                error = u @ (v[i] - v[j]) if velocity else r - length
                worst = max(worst, abs(error))
                corr = error * u / (1 / masses[i] + 1 / masses[j])
                a = v if velocity else x
                a[i] -= corr / masses[i]
                a[j] += corr / masses[j]
            if worst < 1e-10:
                break
        else:
            raise ValueError("Distance constraints did not converge")


def partner(folder, symbols, xyz, cell):
    """Rebuild the MM box for each geometry. Never reuse a stale TPR."""
    from .coupling import partners

    folder = Path(folder)
    lines = (folder / "ions.gro").read_text().splitlines()
    if int(lines[1]) != len(xyz):
        raise ValueError("Check GRO atom count")
    box = gro_box(cell)
    shutil.copyfile(folder / "mimic.toml", "mimic.toml")
    with open("state.gro", "x") as f:
        print(lines[0], len(xyz), sep="\n", file=f)
        for atom, r in zip(lines[2:-1], xyz, strict=True):
            print(atom[:20] + "".join(f"{z / 10:13.8f}" for z in r), file=f)
        print(*box, file=f)
    with open("grompp.log", "xb") as f:
        subprocess.run(
            [
                partners()[1],
                "grompp",
                "-f",
                folder / "coupled.mdp",
                "-p",
                folder / "ions.top",
                "-n",
                folder / "ions.ndx",
                "-c",
                "state.gro",
                "-o",
                "mimic.tpr",
            ],
            check=True,
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    with open("mimic.initial", "x") as f:
        print(len(xyz), 0, file=f)
        for s, r in zip(symbols, xyz, strict=True):
            print(SYMBOL_TO_Z[s], *(r / BOHR), 0, 0, 0, file=f)


def simulate(st, cfg, opts, dest, plan, charge, mult):
    from contextlib import closing

    from vibeviewer.elements import standard_atomic_weight
    from vibeviewer.qvf import QVFReader

    from .coupling import MARKER, frames
    from .journal import Journal
    from .observables import read
    from .qvf_output import digest

    mode = cfg["driver"]
    symbols, x, cell, axes, _ = geometry(st, options(opts))
    if mode == "MiMiC":
        axes = "XYZ"
    pbc = [a in axes for a in "XYZ"]
    if "cells" in cfg and cfg["cells"].strip() and not all(pbc):
        raise ValueError("Changing cells require XYZ periodicity")
    steps = int(cfg["steps"])
    dt = float(cfg["dt"])
    if not (0 <= steps == cfg["steps"] and 0 < dt < np.inf) or (steps == 0 and mode == "MiMiC"):
        raise ValueError("Check step count and time step")
    cells = [cell]
    for line in cfg["cells"].splitlines():
        if not line.strip():
            continue
        row = np.array(line.split(), float)
        a = np.diag(row) if len(row) == 3 else row.reshape(3, 3)
        if not np.isfinite(a).all() or np.linalg.det(a) <= 1e-9:
            raise ValueError("Use right-handed cells")
        cells.append(a)
    if len(cells) not in (1, steps + 1):
        raise ValueError("One cell per integration step required")
    relax = cfg.get("cell_driver", "Fixed or prescribed") != "Fixed or prescribed"
    if relax and (
        len(cells) > 1
        or not all(pbc)
        or mode not in ("Dynamic MIXED", "Adaptive QM/MM", "CP2K energy and forces")
        or cfg["constraints"].strip()
    ):
        raise ValueError(
            "Pressure relaxation requires an unconstrained fully periodic force, QM/MM or MIXED system without prescribed cells"
        )
    if relax and (
        cfg["cell_driver"] not in ("Isotropic", "Anisotropic") or not cfg["cell_tau"] > 0
    ):
        raise ValueError("Invalid pressure coupling")
    masses = np.array([standard_atomic_weight(SYMBOL_TO_Z[s]) for s in symbols], float)
    if not np.all(np.isfinite(masses) & (masses > 0)):
        raise ValueError("Missing mass")
    mass = masses[:, None] * 1822.888486209 * (AU_FS / BOHR) ** 2
    v = np.zeros_like(x)
    if cfg["velocities"].strip():
        v = np.array(cfg["velocities"].split(), float).reshape(x.shape)
    bonds = []
    for row in cfg["constraints"].splitlines():
        if not row.strip():
            continue
        a, b, d = row.split()
        i, j = int(a) - 1, int(b) - 1
        if i == j or not 0 <= min(i, j) <= max(i, j) < len(x) or not 0 < float(d) < np.inf:
            raise ValueError("Invalid distance constraint")
        bonds.append((i, j, float(d)))
    opts = opts | {"boundary": "Structure", "box": "", "run": "ENERGY_FORCE"}
    if mode == "Active space":
        if any(pbc):
            raise ValueError("Socket forces require molecular boundary conditions")
        opts.update(
            method="Quickstep",
            run="ENERGY",
            active=cfg["solver"],
            as_selection="Manual",
            as_electrons=int(cfg["electrons"]),
            as_indices=cfg["indices"],
            as_gradient="On" if cfg.get("gradient") == "Analytical" else "Off",
        )
    if mode == "EMBED":
        opts.update(method="EMBED", run="ENERGY")
        for key in ("embed_indices", "embed_multiplicities"):
            if cfg[key]:
                opts[key] = cfg[key]
    for key in ("psf_path", "prm_path", "amber_path", "ligand_path"):
        if cfg.get(key):
            opts[key] = str(cfg[key])
    records = []
    calls = 0

    def point(r, values):
        nonlocal calls
        while (dest / f"call-{calls:06d}").exists():
            calls += 1
        wd = dest / f"call-{calls:06d}"
        wd.mkdir()
        calls += 1
        atoms = [Atom(s, z) for s, z in zip(symbols, r, strict=True)]
        system = Structure(atoms, tuple(pbc), cell)
        if mode == "MiMiC":
            sel = indices(cfg["qm_atoms"], len(r))
            if not sel or not cfg["qm_box"]:
                raise ValueError("Specify QM selection and independent QM box")
            system = Structure([atoms[i - 1] for i in sel])
            values = values | {
                "method": "Quickstep",
                "run": "MIMIC",
                "boundary": "NONE",
                "box": cfg["qm_box"],
                "poisson": "MT",
                "wavefunction": "Off",
                "mimic_mode": "CP2K + GROMACS",
                "mimic_ensemble": "NVE",
                "mimic_steps": 1,
            }
        with chdir(wd):
            text = build(system, values, charge, mult, ranks=plan.ranks)
            if mode == "MiMiC":
                partner(cfg["mimic"], symbols, r, cell)
                text = text.replace(MARKER + "1 ", MARKER + "0 ")
            Path("calculation.inp").write_text(text)
            plan.launch(
                "calculation.inp",
                "calculation.out",
                convert=mode not in ("MiMiC", "Active space"),
                replace_process=False,
            )
            if mode == "Active space":
                from .embedding import result

                report = result(wd)
                return report["energy"], -np.asarray(
                    report["gradient_Ha_bohr"]
                ) / BOHR if "gradient_Ha_bohr" in report else None
            if mode == "MiMiC":
                ((box, _, energy, _, data),) = frames(
                    Path("mimic.frames"), (0, float(values.get("mimic_dt", 0.1)))
                )
                if not np.allclose(box, cell, atol=1.0e-5) or not np.allclose(
                    data[:, 1:4] * BOHR, r, atol=1e-5
                ):
                    raise ValueError("MiMiC partner geometry or cell mismatch")
                return energy, data[:, 7:10] / BOHR
            with QVFReader("calculation.qvf") as reader:
                if mode == "EMBED":
                    return float(read(reader)["total_Ha"]), None
                f = -reader.read_forces("forces").gradient / BOHR
                energies = re.findall(
                    r"(?m)^\s*ENERGY\|.*?\[hartree\]\s+(\S+)", Path("calculation.out").read_text()
                )
                if len(energies) != 1 or f.shape != r.shape:
                    raise ValueError("Expected one energy and one force per atom")
                return float(energies[0]), f

    previous = None

    def evaluate(r):
        nonlocal calls, previous
        if mode == "Molecular CASSCF":
            if any(pbc):
                raise ValueError("Molecular CASSCF requires isolated boundaries")
            from .orbital_relaxation import run

            while (dest / f"call-{calls:06d}").exists():
                calls += 1
            wd = dest / f"call-{calls:06d}"
            wd.mkdir()
            calls += 1
            data = run(symbols, r, cfg, wd, charge, mult, previous)
            previous = wd / "casscf.npz"
            records.append([data])
            return data["energy_Ha"], -np.array(data["gradient_Ha_bohr"]) / BOHR
        if mode == "Subtractive embedding":
            from .learning import point as gradient

            if any(pbc) or charge or mult != 1:
                raise ValueError("Choose isolated neutral singlets for subtractive embedding")

            def calc(coords, elements, label):
                nonlocal calls
                while (dest / f"call-{calls:06d}").exists():
                    calls += 1
                wd = dest / f"call-{calls:06d}"
                calls += 1
                obj = Structure([Atom(s, z) for s, z in zip(elements, coords, strict=True)])
                model = opts | {
                    "boundary": "NONE",
                    "box": " ".join(map(str, np.linalg.norm(cell, axis=1))),
                    "active": "Off",
                }
                if label == "high":
                    model["xc"] = cfg["cluster_xc"]
                return gradient(wd, obj, model, plan, 0, 1)

            energy, force = subtractive(r, symbols, indices(cfg["qm_atoms"], len(r)), calc)
            return energy, force / BOHR
        if mode in ("EMBED", "Active space"):
            if cfg.get("gradient") == "Analytical":
                if mode == "Active space":
                    return point(r, opts)
                from .dfet_gradient import run as projected

                if any(pbc) or len(cells) > 1:
                    raise ValueError("Projected DFET needs a fixed molecular cell")
                while (dest / f"call-{calls:06d}").exists():
                    calls += 1
                wd = dest / f"call-{calls:06d}"
                wd.mkdir()
                calls += 1
                system = Structure(
                    [Atom(s, z) for s, z in zip(symbols, r, strict=True)], tuple(pbc), cell
                )
                data = projected(system, opts, cfg, wd, plan, charge, mult)
                records.append([data])
                return data["energy_Ha"], -np.asarray(data["gradient_Ha_bohr"]) / BOHR
            delta = cfg["delta"]
            if not 1e-5 <= delta <= 0.1:
                raise ValueError("Check finite displacement in Å")
            f = np.zeros_like(r)
            for ij in np.ndindex(r.shape):
                d = np.zeros_like(r)
                d[ij] = delta
                f[ij] = (point(r - d, opts)[0] - point(r + d, opts)[0]) / (2 * delta)
            return point(r, opts)[0], f
        if mode == "Dynamic MIXED":
            energy, force, parts = mixed(r, cell, pbc, cfg, opts, point)
            records.append(parts)
            return energy, force
        if mode == "Adaptive QM/MM":
            core = indices(cfg["qm_atoms"], len(r))
            entries = [
                line.split(maxsplit=1) for line in exchange["groups"].splitlines() if line.strip()
            ]
            offsets = exchange["offsets_Ha"]
            reference = [
                (indices(a, len(r))[0], ref) for (_, a), ref in zip(entries, offsets, strict=True)
            ]
            e = 0.0
            f = np.zeros_like(r)
            components = []
            for atoms, q, w, g in partitions(
                r,
                cell,
                pbc,
                core,
                exchange["groups"],
                cfg["qm_enter"],
                cfg["qm_leave"],
                int(opts.get("qm_charge", 0)),
                float(cfg.get("partition_cutoff", 0)),
                cfg.get("smooth_distance", 0),
            ):
                value, force = point(
                    r,
                    opts
                    | {
                        "method": "QMMM",
                        "qm_atoms": " ".join(map(str, atoms)),
                        "qm_charge": q,
                        "qm_mult": spin(cfg, atoms, opts.get("qm_mult", 1)),
                        "qm_groups": "",
                    },
                )
                adjusted = value - sum(ref for first, ref in reference if first in atoms)
                e += w * adjusted
                f += w * force - adjusted * g
                components.append(
                    {
                        "atoms": atoms,
                        "weight": w,
                        "charge": q,
                        "multiplicity": spin(cfg, atoms, opts.get("qm_mult", 1)),
                        "energy_Ha": value,
                        "aligned_Ha": adjusted,
                    }
                )
            records.append(components)
            return e, f
        if mode != "CP2K energy and forces" and mode != "MiMiC":
            raise ValueError("Check interaction")
        return point(r, opts)

    spec = dest / "request.json"
    history = Journal(dest / "steps.sqlite", digest(spec) if spec.exists() else "standalone")
    with closing(history.db):
        last = history.latest(len(symbols))
        start = 0
        if last:
            previous, x, v, f, cell, calls = last
            start = previous + 1
            previous = (
                dest / f"call-{calls - 1:06d}" / "casscf.npz"
                if mode == "Molecular CASSCF"
                else None
            )
        else:
            project(x, v, masses, bonds, cell, pbc)
        exchange = {}
        if mode == "Adaptive QM/MM":
            from .exchange import prepare

            exchange = prepare(cfg, opts, symbols, x, cell, axes, charge, dest, point, bool(last))

        def strained(change):
            nonlocal cell
            old = cell
            try:
                cell = old @ change
                return evaluate(x @ change)[0]
            finally:
                cell = old
                records.clear()

        for i in range(start, steps + 1):
            pressure = None
            if i:
                before = cell
                if relax:
                    change, pressure = pressure_step(strained, cell, v.T @ (mass * v), dt, cfg)
                    cell = before @ change
                else:
                    cell = cells[i] if len(cells) > 1 else cells[0]
                v += 0.5 * dt * f / mass
                x = (x + dt * v) @ np.linalg.solve(before, cell)
                project(x, v, masses, bonds, cell, pbc)
            records.clear()
            e, f = evaluate(x)
            if i:
                v += 0.5 * dt * f / mass
                project(x, v, masses, bonds, cell, pbc)
            parts = records[-1] if records else []
            if relax:
                parts = {
                    "components": parts,
                    "previous_pressure_GPa": pressure.tolist() if pressure is not None else None,
                }
            history.append(
                i,
                i * dt,
                e,
                float(0.5 * np.sum(mass * v * v)),
                x,
                v,
                f,
                cell,
                parts,
                calls,
            )
        return history.publish(
            dest / "trajectory.qvf",
            symbols,
            pbc,
            {
                "method": mode,
                "run_type": "MD",
                "constraints": len(bonds),
                **(
                    {"gradient": cfg.get("gradient", "Central differences")}
                    if mode in ("EMBED", "Active space")
                    else {}
                ),
                **({"cell_relaxation": cfg["cell_driver"]} if relax else {}),
                "evaluations": calls,
                **exchange,
            },
        )
