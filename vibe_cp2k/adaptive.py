"""Whole-molecule adaptive QM regions and CP2K FIST particle extensions."""

import json
from contextlib import chdir
from pathlib import Path

import numpy as np

from .dynamics import image
from .quickstep import section


def select(o, xyz, cell, axes, core, previous=()):
    """Membership changes at snapshot boundaries, with a separate exit radius."""
    from .generator import indices

    if not core or not 0 < o.qm_enter <= o.qm_leave:
        raise ValueError("Provide permanent QM atoms and 0 < entry ≤ exit")
    selected = set(core)
    visited = set(core)
    charge = o.qm_charge
    active = []
    periodic = [a in axes for a in "XYZ"]
    fixed = xyz[np.array(core) - 1]
    for k, line in enumerate(o.qm_groups.splitlines(), 1):
        amount, atoms = line.split(maxsplit=1)
        group = indices(atoms, len(xyz))
        if not group or visited.intersection(group):
            raise ValueError("QM core and whole-molecule groups must be disjoint")
        visited.update(group)
        d = xyz[np.asarray(group) - 1, None, :] - fixed
        if any(periodic):
            d = image(d, cell, periodic)
        radius = o.qm_leave if k in previous else o.qm_enter
        if np.min(np.linalg.norm(d, axis=-1)) <= radius:
            selected.update(group)
            active.append(k)
            charge += int(amount)
        else:
            int(amount)
    if len(selected) >= len(xyz):
        raise ValueError("Adaptive QM would consume the entire MM region")
    return sorted(selected), charge, active


def series(trajectory, settings, dest, plan, frames="", charge=0, mult=1, *, execute=True):
    """Stream snapshots, including skipped frames in the hysteresis state."""
    from .core import Atom, Structure
    from .generator import build, geometry, indices, options
    from .mdsource import source

    if not settings.get("qm_groups") or settings.get("run", "ENERGY_FORCE") not in (
        "ENERGY",
        "ENERGY_FORCE",
    ):
        raise ValueError("Provide adaptive QM groups for ENERGY or ENERGY_FORCE")
    settings = {"run": "ENERGY_FORCE", **settings, "method": "QMMM"}
    dest = Path(dest).absolute()
    dest.mkdir()
    with source(Path(trajectory)) as src, (dest / "regions.jsonl").open("x") as fp:
        if (
            not getattr(src, "periodicity_known", True)
            and settings.get("boundary", "Structure") == "Structure"
        ):
            raise ValueError("Specify the boundary for bare XYZ")
        chosen = set(indices(frames, src.n)) if frames else None
        keys = ["coords"] + (["lattice"] if "lattice" in src.members else [])
        active = []
        for i, b in enumerate(src.batches(keys, 0, src.n, 1), 1):
            st = Structure(
                [Atom(str(a), x) for a, x in zip(src.symbols, b["coords"][0], strict=True)],
                src.pbc,
                b["lattice"][0] if "lattice" in b else None,
            )
            o = options(settings)
            _, xyz, cell, axes, _ = geometry(st, o)
            region, q, active = select(o, xyz, cell, axes, indices(o.qm_atoms, len(xyz)), active)
            if chosen is not None and i not in chosen:
                continue
            values = settings | {
                "qm_atoms": " ".join(map(str, region)),
                "qm_charge": q,
                "qm_groups": "",
            }
            inp = build(st, values, charge, mult, ranks=plan.ranks)
            path = dest / f"frame-{i}"
            path.mkdir()
            (path / "calculation.inp").write_text(inp)
            print(json.dumps({"frame": i, "atoms": region, "groups": active, "charge": q}), file=fp)
    if execute:
        with (dest / "regions.jsonl").open() as fp:
            for line in fp:
                with chdir(dest / f"frame-{json.loads(line)['frame']}"):
                    plan.launch("calculation.inp", "calculation.out")
    return dest / "regions.jsonl"


def particles(o, params, xyz, cell, axes):
    """The CP2K convention is A = C + wBC (B − C) + wDC (D − C)."""
    shells = []
    seen = set()
    o.sites = []
    o.site_constraints = []
    for line in o.polar_shells.splitlines():
        element, *values = line.split()
        q, f, k = map(float, values)
        if (
            element not in params
            or element in seen
            or not np.isfinite([q, f, k]).all()
            or not (q and 0 < f < 1 and k > 0)
        ):
            raise ValueError("Check shell type, charge, mass fraction and spring")
        seen.add(element)
        shells.append(
            section(
                "SHELL " + element,
                f"CORE_CHARGE {params[element][2] - q:.12g}",
                f"SHELL_CHARGE {q:.12g}",
                f"MASS_FRACTION {f:.12g}",
                f"SPRING [eV*angstrom^-2] {k:.12g}",
            )
        )
    for i, line in enumerate(o.virtual_sites.splitlines(), 1):
        b, c, d, w, v, q = line.split()
        ids = list(map(int, (b, c, d)))
        w, v, q = map(float, (w, v, q))
        if (
            len(set(ids)) != 3
            or min(ids) < 1
            or max(ids) > len(xyz)
            or not np.isfinite([w, v, q]).all()
        ):
            raise ValueError("Check virtual site parents, weights and charge")
        pb, pc, pd = xyz[np.asarray(ids) - 1]
        delta = np.array([pb - pc, pd - pc])
        if axes != "NONE" and not np.allclose(
            image(delta, cell, [a in axes for a in "XYZ"]), delta
        ):
            raise ValueError("Unwrap virtual site parents before dynamics")
        label = f"VS{i}"
        params[label] = (0.0, 1.0, q)
        o.sites.append((label, pc + w * delta[0] + v * delta[1]))
        o.site_constraints.append(
            section(
                "VIRTUAL_SITE",
                f"ATOMS {len(xyz) + i} {b} {c} {d}",
                "INTERMOLECULAR T",
                f"PARAMETERS {w:.14g} {v:.14g}",
            )
        )
    return shells
