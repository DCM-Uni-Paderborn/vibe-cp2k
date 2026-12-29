"""Restartable coupled trajectories with constrained distances and prescribed strain."""

import re
import shutil
import subprocess
from contextlib import chdir
from itertools import product
from pathlib import Path

import numpy as np

from .core import SYMBOL_TO_Z, Atom, Structure
from .coupling import AU_FS, BOHR
from .dynamics import image
from .generator import build, geometry, indices, options


def partitions(x, cell, pbc, core, groups, inner, outer, charge):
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
        d = image(x[a, None, :] - x[b], cell, pbc)
        radii = np.linalg.norm(d, axis=-1)
        i, j = np.unravel_index(radii.argmin(), radii.shape)
        r = radii[i, j]
        if r <= inner:
            active += group
            charge += int(q)
        elif r < outer:
            t = (r - inner) / (outer - inner)
            w = (1 - t) ** 3 * (1 + 3 * t + 6 * t * t)
            grad = np.zeros_like(x, float)
            grad[a[i]] = -30 * t * t * (1 - t) ** 2 / (outer - inner) * d[i, j] / r
            grad[b[j]] = -grad[a[i]]
            transitions.append(((group, int(q), w, grad), ([], 0, 1 - w, -grad)))
    for combination in product(*transitions):
        atoms = active.copy()
        q = charge
        weight = 1.0
        grad = np.zeros_like(x, float)
        for group, dq, w, g in combination:
            atoms.extend(group)
            q += dq
            grad = grad * w + weight * g
            weight *= w
        if len(atoms) == len(x):
            raise ValueError("Keep at least one permanent MM atom")
        yield sorted(atoms), q, weight, grad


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
    if (
        int(lines[1]) != len(xyz)
        or not np.allclose(cell, np.diag(np.diag(cell)))
        or np.min(np.diag(cell)) <= 0
    ):
        raise ValueError("Check GRO atom count and use a positive orthorhombic MiMiC cell")
    shutil.copyfile(folder / "mimic.toml", "mimic.toml")
    with open("state.gro", "x") as f:
        print(lines[0], len(xyz), sep="\n", file=f)
        for atom, r in zip(lines[2:-1], xyz, strict=True):
            print(atom[:20] + "".join(f"{z / 10:13.8f}" for z in r), file=f)
        print(*np.diag(cell) / 10, file=f)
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
    if not (0 < steps == cfg["steps"] and 0 < dt < np.inf):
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

                return result(wd)["energy"], None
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
        if mode in ("EMBED", "Active space"):
            delta = cfg["delta"]
            if not 1e-5 <= delta <= 0.1:
                raise ValueError("Check finite displacement in Å")
            f = np.zeros_like(r)
            for ij in np.ndindex(r.shape):
                d = np.zeros_like(r)
                d[ij] = delta
                f[ij] = (point(r - d, opts)[0] - point(r + d, opts)[0]) / (2 * delta)
            return point(r, opts)[0], f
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
            ):
                value, force = point(
                    r,
                    opts
                    | {
                        "method": "QMMM",
                        "qm_atoms": " ".join(map(str, atoms)),
                        "qm_charge": q,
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
        for i in range(start, steps + 1):
            if i:
                v += 0.5 * dt * f / mass
                before = cell
                cell = cells[i] if len(cells) > 1 else cells[0]
                x = (x + dt * v) @ np.linalg.solve(before, cell)
                project(x, v, masses, bonds, cell, pbc)
            records.clear()
            e, f = evaluate(x)
            if i:
                v += 0.5 * dt * f / mass
                project(x, v, masses, bonds, cell, pbc)
            history.append(
                i,
                i * dt,
                e,
                float(0.5 * np.sum(mass * v * v)),
                x,
                v,
                f,
                cell,
                records[-1] if records else [],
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
                "evaluations": calls,
                **exchange,
            },
        )
