"""One checked geometry snapshot shared by both subsystem editors."""

import hashlib
import json

import numpy as np
from scipy.spatial import cKDTree

from .core import SYMBOL_TO_Z, Atom, Structure
from .generator import build, geometry, integer, options

KEYS = {
    "method",
    "qm_atoms",
    "qm_charge",
    "qm_mult",
    "qm_links",
    "qm_boundary",
    "qm_caps",
    "coupling",
    "mix_first",
    "mix_second",
    "mix_fraction",
    "mix_more",
    "mix_weights",
    "embed_source",
    "embed_indices",
    "embed_charges",
    "embed_map",
    "embed_cluster",
    "embed_multiplicities",
    "lj",
    "potential",
}


def model(structure, values, charge, mult, ranks=1, frozen=()):
    from vibeviewer.elements import COVALENT_RADII

    # Incomplete subsystem fields must not prevent opening the editor.
    settings = {k: values[k] for k in ("boundary", "box") if values.get(k)}
    symbols, xyz, cell, axes, _ = geometry(structure, options(settings))
    data = {
        "symbols": symbols,
        "xyz": xyz.tolist(),
        "cell": cell.tolist(),
        "axes": axes,
        "charge": integer(charge),
        "multiplicity": integer(mult),
        "ranks": integer(ranks),
        "values": values,
        "frozen": list(frozen),
    }
    data["revision"] = hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    radii = np.array([COVALENT_RADII.get(SYMBOL_TO_Z[x], 0.77) for x in symbols])
    bonds = []
    cutoff = 2.4 * max(radii)
    if axes == "NONE":
        pairs = cKDTree(xyz).query_pairs(cutoff)
    else:
        # A Cartesian neighbour closer than cutoff lies inside these fractional bounds.
        inv = np.linalg.inv(cell)
        distances = cutoff * np.linalg.norm(inv, axis=0)
        coords = xyz @ inv
        periodic = np.array([a in axes for a in "XYZ"])
        coords[:, periodic] %= 1
        coords[:, ~periodic] -= np.min(coords[:, ~periodic], axis=0)
        side = np.where(periodic, 1, np.max(coords, axis=0) + 2 * distances + 1)
        pairs = cKDTree(coords, boxsize=side).query_pairs(np.linalg.norm(distances))
    if pairs:
        from .dynamics import image

        idx = np.array(sorted(pairs))
        a, b = idx.T
        dr = xyz[b] - xyz[a]
        if axes != "NONE":
            dr = image(dr, cell, periodic)
        for i, j, r in zip(a, b, np.linalg.norm(dr, axis=1), strict=True):
            if 0.3 < r <= 1.2 * (radii[i] + radii[j]):
                bonds.append([int(i) + 1, int(j) + 1, round(float(r), 5)])
    data["bonds"] = bonds
    psf = (
        values.get("potential") == "CHARMM PSF"
        and values.get("psf_path")
        and values.get("prm_path")
    )
    amber_file = values.get("potential") == "AMBER topology" and values.get("amber_path")
    if psf or amber_file:
        from .dynamics import image
        from .forcefield import psf_topology

        if psf:
            _, _, _, charges, edges = psf_topology(
                options(values), symbols, axes, charge, xyz, cell
            )
        else:
            from .amber import amber

            charges, edges = amber(
                options(values), symbols, xyz, cell, axes, charge, topology_only=True
            )
        data["charges"] = charges
        data["bonds"] = []
        for i, j in edges:
            dr = xyz[j] - xyz[i]
            if axes == "XYZ":
                dr = image(dr[None], cell, np.ones(3, bool))[0]
            data["bonds"].append([i + 1, j + 1, round(float(np.linalg.norm(dr)), 5)])
        data.pop("revision")
        data["revision"] = hashlib.sha256(
            json.dumps(data, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
    return data


def edit(data, structure, values, charge, mult, ranks=1, frozen=()):
    snapshot = model(structure, values, charge, mult, ranks, frozen)
    if data["action"] == "regions":
        return snapshot
    if data.get("revision") != snapshot["revision"]:
        raise ValueError("The geometry or settings changed. Reopen the subsystem editor.")
    delta = data["changes"]
    if (
        not isinstance(delta, dict)
        or set(delta) - KEYS
        or delta.get("method") not in ("QMMM", "MIXED", "EMBED")
    ):
        raise ValueError("Unexpected subsystem settings")
    raw = build(structure, values | delta, charge, mult, frozen, ranks)
    return {
        "text": raw,
        "values": delta,
        "message": "Updated subsystems for the current structure.",
    }


def sketch_geometry(data, document):
    from vibesketcher.inputs.base import first_conformer

    if document.revision != data["document_revision"]:
        raise ValueError("Document changed. Reopen the subsystem editor.")
    if data.get("solid"):
        solid = next((x for x in document.periodic_structures if x.id == data["solid"]), None)
        if not solid or any(s.occupancy != 1 or s.disorder_group for s in solid.sites):
            raise ValueError("Choose an ordered structure with full site occupancy")
        cell = np.asarray(solid.lattice_angstrom, dtype=float)
        structure = Structure(
            [Atom(s.symbol, np.asarray(s.fractional) @ cell) for s in solid.sites], solid.pbc, cell
        )
        charge, mult = solid.charge or 0, solid.multiplicity or 1
    else:
        species = next((s for s in document.species if s.id == data["species"]), None)
        if not species or not species.conformers:
            raise ValueError("Select exactly one molecule with a 3D conformer")
        conf = first_conformer(species)
        structure = Structure(
            [Atom(s, np.asarray(r)) for s, r in zip(conf.symbols, conf.xyz_angstrom, strict=True)]
        )
        charge, mult = species.charge, species.multiplicity
    return structure, charge, mult


def sketch(data, document):
    structure, charge, mult = sketch_geometry(data, document)
    return edit(data, structure, data["values"], charge, mult, data["ranks"])
