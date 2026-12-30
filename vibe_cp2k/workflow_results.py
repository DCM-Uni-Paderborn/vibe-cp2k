"""Lossless numerical reports for the Viewer, including nested tables."""

import hashlib
import json
from html import escape
from pathlib import Path

import numpy as np

from .qvf_output import write

AXES = {
    "Electronic dynamics": "time_fs",
    "Exciton dynamics": "time_fs",
    "Landauer transport": "bias_V",
    "Bond populations": "energy_eV",
    "XAS": "excitation_eV",
    "RIXS": "excitation_eV",
    "Raman": "frequency_cm1",
    "NEGF": "bias_V",
    "Kubo": "mu-mu0[eV]",
    "Nonlinear optics": "output_eV",
    "Excitons": "excitation_eV",
}


def publish(folder, mode, data, source, xyz=None, settings=None, charge=0, mult=1):
    from .core import SYMBOL_TO_Z, Structure
    from .generator import geometry, options

    folder = Path(folder)
    structure = None
    if xyz is not None:
        deck = next(
            (
                p
                for p in (
                    folder / "calculation.inp",
                    folder / "crystal.inp",
                    folder / "point-1/calculation.inp",
                    folder / "bias-0/calculation.inp",
                )
                if p.is_file()
            ),
            None,
        )
        if deck:
            from .run_results import geometry as from_deck

            symbols, r, cell, pbc = from_deck(deck.read_text())
        else:
            if mode in ("Phonons", "Periodic CASCI"):
                settings = (settings or {}) | {"boundary": "XYZ"}
            symbols, r, cell, axes, _ = geometry(xyz, options(settings or {}))
            pbc = [k in axes for k in "XYZ"]
        if mode in (
            "Löwdin",
            "Electronic currents",
            "Density difference",
            "Bond populations",
            "Bader",
            "Compare orbitals",
            "Berry flux",
            "Wannier interpolation",
            "Fermi surface",
            "Compare engines",
        ):
            r = [a.position for a in xyz.atoms]
        if mode == "Transition state":
            final = Structure.from_xyz(folder / "candidate.xyz")
            if symbols != [a.symbol for a in final.atoms]:
                raise ValueError("Check dimer atom order")
            r = [a.position for a in final.atoms]
        atoms = [
            {"symbol": s, "atomic_number": SYMBOL_TO_Z[s], "position": list(map(float, q))}
            for s, q in zip(symbols, r, strict=True)
        ]
        structure = {"atoms": atoms, "pbc": pbc, "dimensionality": sum(pbc)}
        if any(pbc):
            structure["lattice_vectors"] = np.asarray(cell).tolist()
    record = {
        **data,
        "protocol": mode,
        "input_sha256": hashlib.sha256(source).hexdigest(),
        "x_units": {
            "energy": "Ha",
            "distance": "angstrom",
            "time": "fs",
            "frequency": "cm^-1",
            "excitation": "eV",
            "bias": "V",
            "current": "A",
            "charge": "e",
            "kpoint": "fractional",
        },
    }
    if structure:
        record.update(charge=charge, multiplicity=mult)
    return write(folder / "results.qvf", record, structure)


def datasets(data):
    """Expose all numeric leaves and tables, even for newly added methods."""
    out = {}

    def collect(d, prefix=""):
        axis = AXES.get(d.get("method"), "step")
        for key, v in d.items():
            name = prefix + key
            if isinstance(v, dict):
                collect(v, name + " / ")
                continue
            if isinstance(v, list) and v and isinstance(v[0], dict):
                for i, item in enumerate(v):
                    if isinstance(item, dict):
                        collect(item, f"{name} {i + 1} / ")
                continue
            if isinstance(v, (str, bool)) or v is None:
                continue
            try:
                a = np.asarray(v, dtype=float)
            except (TypeError, ValueError):
                continue
            if not a.size or not np.isfinite(a).any():
                continue
            if a.ndim == 0:
                a = a.reshape(1)
            if a.ndim >= 2:
                if a.ndim == 2:
                    out[name + " · map"] = (None, a)
                for num, idx in enumerate(np.ndindex(a.shape[1:])):
                    if num >= 64:
                        break
                    out[name + " [" + ",".join(str(i + 1) for i in idx) + "]"] = (
                        "row",
                        a[(slice(None), *idx)],
                    )
            else:
                if key == "raman_activity_density":
                    out[name] = ("raman_shift_cm1", (np.asarray(d["raman_shift_cm1"]), a))
                    continue
                x = d.get(axis)
                if isinstance(x, list) and axis != key and len(x) == len(a):
                    out[name] = (axis, (np.asarray(x, float), a))
                else:
                    out[name] = ("index", a)

    collect(data)
    return out


def draw(entry, name):
    from .analysis_panel import curve, picture

    axis, a = entry
    if axis is not None:
        x, y = a if isinstance(a, tuple) else (np.arange(1, len(a) + 1), a)
        if len(y) == 1:
            return picture(
                name[:52], f'<text x="20" y="126" font-size="26">{float(y[0]):.12g}</text>'
            ), name
        return curve(x, y, name[:50]), f"{name} · x = {axis}"
    m, n = a.shape
    low, high = np.nanmin(a), np.nanmax(a)
    k = max(1, (m + 139) // 140)
    h = max(1, (n + 319) // 320)
    cells = []
    for i in range(0, m, k):
        for j in range(0, n, h):
            if not np.isfinite(a[i, j]):
                continue
            f = (a[i, j] - low) / (high - low or 1)
            cells.append(
                f'<rect x="{30 + 370 * j / n:.3f}" y="{35 + 148 * i / m:.3f}" width="{370 * min(h, n - j) / n + 0.1:.3f}" height="{148 * min(k, m - i) / m + 0.1:.3f}" fill="hsl({218 - 190 * f:.1f},75%,{25 + 40 * f:.1f}%)"/>'
            )
    cells.append(
        f'<text x="26" y="206">{escape(f"min {low:.5g}    max {high:.5g}    {m} × {n}")}</text>'
    )
    return picture(name[:55], "".join(cells)), name + " · rows down, columns across"


def export_json(path, dest, xyz=None):
    """Convert saved numerical reports without changing the source calculation."""
    from .core import Structure

    source = Path(path).read_bytes()
    data = json.loads(source)
    if not isinstance(data, dict):
        raise TypeError("Expected a numerical JSON object")
    if not xyz:
        return write(
            dest,
            dict(
                data,
                protocol=data.get("protocol", data.get("method", "Analysis")),
                input_sha256=hashlib.sha256(source).hexdigest(),
            ),
        )
    from .core import SYMBOL_TO_Z

    s = Structure.from_xyz(xyz)
    return write(
        dest,
        dict(
            data,
            protocol=data.get("protocol", data.get("method", "Analysis")),
            input_sha256=hashlib.sha256(source).hexdigest(),
        ),
        {
            "atoms": [
                {
                    "symbol": a.symbol,
                    "atomic_number": SYMBOL_TO_Z[a.symbol],
                    "position": a.position.tolist(),
                }
                for a in s.atoms
            ],
            "pbc": [False] * 3,
            "dimensionality": 0,
        },
    )
