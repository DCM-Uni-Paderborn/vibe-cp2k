"""Freeze molecular membership and energy origins at the initial geometry."""

import json

import numpy as np

from .generator import indices, options
from .mixing import spin


def components(n, bonds, charges, core, fixed):
    """Return one-based groups for entire freely exchanging molecules."""
    edges = [set() for _ in range(n)]
    for i, j in bonds:
        edges[i].add(j)
        edges[j].add(i)
    protected = set(core) | set(fixed)
    seen = set()
    groups = []
    for i in range(n):
        if i in seen:
            continue
        stack = [i]
        part = set()
        while stack:
            a = stack.pop()
            if a in part:
                continue
            part.add(a)
            stack.extend(edges[a] - part)
        seen.update(part)
        atoms = sorted(a + 1 for a in part)
        if protected.intersection(atoms):
            continue
        q = sum(charges[k] for k in part)
        if not np.isfinite(q) or abs(round(q) - q) > 1e-4:
            raise ValueError(f"Non-integral molecular charge near atom {i + 1}")
        groups.append(" ".join(map(str, [round(q), *atoms])))
    return "\n".join(groups)


def automatic(symbols, x, cell, axes, opts, charge, core, fixed):
    o = options(opts)
    if o.potential == "CHARMM PSF":
        from .forcefield import psf_topology

        *_, charges, bonds = psf_topology(o, symbols, axes, charge, x, cell)
    elif o.potential in ("AMBER topology", "Amber14 from PDB", "OpenFF ligand", "Amber14 + OpenFF"):
        from .amber import amber

        charges, bonds = amber(o, symbols, x, cell, axes, charge, topology_only=True)
    elif o.potential.startswith("Water") and list(symbols) == ["O", "H", "H"] * (len(x) // 3):
        charges = np.zeros(len(x))
        bonds = [(i, i + d) for i in range(0, len(x), 3) for d in (1, 2)]
    else:
        raise ValueError("Use a bonded PSF, AMBER topology, ordered water or manual charged groups")
    return components(len(x), bonds, charges, core, fixed)


def prepare(cfg, opts, symbols, x, cell, axes, charge, folder, point, restart):
    from .collective import water_groups

    n = len(x)
    core = indices(cfg["qm_atoms"], n)
    fixed = indices(cfg["fixed_mm"], n) if cfg["fixed_mm"].strip() else []
    if not core or set(core) & set(fixed):
        raise ValueError("Check permanent QM and MM atoms")
    path = folder / "exchange.json"
    if restart and path.exists():
        return json.loads(path.read_text())
    if restart and cfg["alignment"] == "Initial geometry":
        raise ValueError("Lost QM/MM energy references")
    groups = cfg["qm_groups"]
    if cfg["water"] == "Automatic molecules":
        groups = automatic(symbols, x, cell, axes, opts, charge, core, fixed)
    elif cfg["water"] == "Automatic water groups":
        groups = water_groups(symbols, core)
    seen = set(core + fixed)
    entries = []
    for row in groups.splitlines():
        if not row.strip():
            continue
        q, sel = row.split(maxsplit=1)
        atoms = indices(sel, n)
        if not atoms or seen.intersection(atoms):
            raise ValueError(
                "Exchange groups must be disjoint from permanent atoms and one another"
            )
        seen.update(atoms)
        entries.append((int(q), atoms))
    if not entries:
        raise ValueError("Set adaptive groups")
    offsets = list(map(float, cfg["offsets"].split()))
    if cfg["alignment"] == "Initial geometry":
        if offsets:
            raise ValueError("Choose either manual offsets or initial-geometry alignment")
        q0 = int(opts.get("qm_charge", 0))

        def energy(q, atoms):
            return point(
                x,
                opts
                | {
                    "method": "QMMM",
                    "qm_atoms": " ".join(map(str, sorted(atoms))),
                    "qm_charge": q,
                    "qm_mult": spin(cfg, atoms, opts.get("qm_mult", 1)),
                    "qm_groups": "",
                },
            )[0]

        if any(len(core) + len(atoms) == n for _, atoms in entries):
            raise ValueError("Keep a permanent MM molecule for the reference evaluations")
        origin = energy(q0, core)
        offsets = [energy(q0 + q, core + atoms) - origin for q, atoms in entries]
    elif cfg["water"] == "Automatic water groups" and len(offsets) == 1:
        offsets *= len(entries)
    if len(offsets) != len(entries) or not np.isfinite(offsets).all():
        raise ValueError("Supply the QM minus MM reference energy of each group in hartree")
    out = {"groups": groups, "offsets_Ha": offsets, "alignment": cfg["alignment"]}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, allow_nan=False))
    tmp.replace(path)
    return out
