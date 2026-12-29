"""Transparent GPW starting points with a native CP2K preflight."""

import json

import numpy as np


def mesh(cell, axes, spacing):
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Check reciprocal spacing")
    lengths = 2 * np.pi * np.linalg.norm(np.linalg.inv(cell).T, axis=1)
    return [
        int(np.ceil(b / spacing)) if axis in axes else 1
        for axis, b in zip("XYZ", lengths, strict=True)
    ]


def allocation(cores, atoms, nk):
    if cores < 1:
        raise ValueError("Choose a positive CPU budget")
    limit = min(cores, max(1, atoms // 8, nk))
    ranks = max(
        i for i in range(1, limit + 1) if cores % i == 0 and (nk == 1 or nk % i == 0 or i % nk == 0)
    )
    return {"ranks": ranks, "threads": min(8, cores // ranks)}


def run(mode, xyz, cfg, opts, folder, plan, charge, mult):
    from .core import SYMBOL_TO_Z
    from .dynamics import image
    from .electronic import keyword
    from .generator import build, geometry, options
    from .inputs import _index
    from .runtime import preflight

    level = ["Fast", "Balanced", "Tight"].index(cfg["quality"])
    boundary = keyword(cfg["periodic"])
    base = {
        "boundary": boundary,
        "box": cfg["box"],
        "run": "ENERGY_FORCE",
        "method": "Quickstep",
        "electronic": "GPW",
        "xc": "PBE",
    }
    symbols, x, cell, axes, _ = geometry(xyz, options(base))
    electrons = sum(SYMBOL_TO_Z[s] for s in symbols) - charge
    if electrons < mult - 1 or (electrons - mult + 1) % 2:
        raise ValueError("Charge and multiplicity violate electron parity")
    pbc = [a in axes for a in "XYZ"]
    if charge and any(pbc):
        raise ValueError(
            "Review neutralisation and finite-size corrections for charged periodic systems"
        )
    notes = []
    for i, r in enumerate(x[:-1]):
        distances = np.linalg.norm(image(x[i + 1 :] - r, cell, pbc), axis=1)
        if min(distances) < 0.3:
            raise ValueError("Overlapping atoms, including periodic images")
        if min(distances) < 0.6:
            notes.append(f"Check short contact near atom {i + 1}")
    idx = _index("BASIS_MOLOPT")
    choices = ["TZVP-MOLOPT-GTH", "DZVP-MOLOPT-GTH", "DZVP-MOLOPT-SR-GTH"][2 - level :]
    mapping = {}
    for s in sorted(set(symbols)):
        basis = next((k for k in choices if (s, k) in idx), None)
        if not basis:
            raise ValueError(
                f"No candidate MOLOPT basis for {s}. Choose a compatible library manually"
            )
        mapping[s] = basis
        if basis != choices[0]:
            notes.append(f"{s} uses available fallback {basis}")
    grid = mesh(cell, axes, cfg["spacing"])
    metal = cfg["system"] == "Metal"
    parallel = allocation(int(cfg["cores"]), len(x), int(np.prod(grid)))
    settings = base | {
        "basis_by_element": json.dumps(mapping),
        "cutoff": [300, 500, 700][level],
        "rel_cutoff": [40, 60, 80][level],
        "eps": [1e-5, 1e-6, 1e-8][level],
        "scf": "Smearing" if metal else "Diagonalization" if any(pbc) else "OT",
        "kmesh": " ".join(map(str, grid)) if any(pbc) else "",
    }
    if metal:
        settings["mos"] = max(8, len(x) // 2)
    text = build(xyz, settings, charge, mult, ranks=parallel["ranks"])
    (folder / "calculation.inp").write_text(text)
    notes.extend(preflight(folder))
    notes.append(
        "Converge basis, both cutoffs and k mesh against the intended observable. Benchmark the rank and thread split."
    )
    (folder / "settings.json").write_text(json.dumps(settings, indent=2))
    return {
        "settings": settings,
        "parallel": parallel,
        "mesh": grid,
        "notes": notes,
        "native_check": True,
    }
