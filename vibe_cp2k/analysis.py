"""Read a QVF trajectory for numerical analysis without launching CP2K."""

import numpy as np

from .dynamics import array, cell_metrics, rdf, statistics, transport, unwrap
from .observables import read


def frame_data(reader):
    st = reader.read_structure()
    meta = reader.read_json_member("trajectory", "metadata")
    t = reader.get_section("trajectory")
    coords = array(reader.read_binary_member("trajectory", "coords"))
    symbols = np.array(meta["symbols"])
    meta.setdefault("n_frames", len(coords))
    if coords.shape != (meta["n_frames"], len(symbols), 3):
        raise ValueError("Invalid coordinates")
    cells = None
    if "lattice" in t.members:
        cells = array(reader.read_binary_member("trajectory", "lattice"))
    elif any(st.pbc) and st.lattice_vectors is not None:
        cells = np.broadcast_to(st.lattice_vectors, (len(coords), 3, 3))
    time = array(reader.read_binary_member("trajectory", "times")) if "times" in t.members else None
    return coords, symbols, st.pbc, cells, time, meta


def curves(reader):
    report = read(reader) if reader.has_section("cp2k_results") else {}
    meta = reader.read_json_member("trajectory", "metadata")
    count = meta.get("n_frames") or reader.get_section("trajectory").members["coords"].shape[0]
    if "lattice" in reader.get_section("trajectory").members:
        report.update(cell_metrics(reader.read_binary_member("trajectory", "lattice")))
    if "energies" in meta and "potential_Ha" not in report:
        report["energy"] = meta["energies"]
    keys = {}
    for k, v in report.items():
        if (
            isinstance(v, list)
            and len(v) == count
            and any(type(a) in (float, int) for a in v)
            and all(a is None or type(a) in (float, int) for a in v)
            and k != "qm_atoms_1based"
        ):
            keys[k] = v
    if "stress_GPa" in report:
        for i, j in ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)):
            keys[f"sigma_{'xyz'[i]}{'xyz'[j]}_GPa"] = [
                None if a is None else a[i][j] for a in report["stress_GPa"]
            ]
    return keys


def vectors(reader, key):
    if reader.has_section("cp2k_results") and key in reader.get_section("cp2k_results").members:
        return array(reader.read_binary_member("cp2k_results", key))
    return None


def groups(text, count):
    from .generator import indices

    text = text.strip()
    if text.startswith("size "):
        size = int(text.split(maxsplit=1)[1])
        if size < 1 or count % size:
            raise ValueError("Molecule size must divide the total atom count")
        return np.arange(count) // size
    ids = np.full(count, -1)
    for i, chunk in enumerate(text.split("|")):
        selected = np.asarray(indices(chunk, count), int) - 1
        if not len(selected) or np.any(ids[selected] != -1):
            raise ValueError("Supply disjoint, nonempty molecule groups")
        ids[selected] = i
    if np.any(ids < 0):
        raise ValueError("Assign every atom to a molecule")
    return ids


def centers(x, v, cell, pbc, labels, masses):
    from .dynamics import image

    _, anchor, idx = np.unique(labels, return_index=True, return_inverse=True)
    if not np.isfinite(masses).all() or min(masses) <= 0:
        raise ValueError("Need a positive mass for each site")
    weight = masses / np.bincount(idx, weights=masses)[idx]
    pos = np.zeros((len(x), len(anchor), 3))
    vel = None if v is None else np.zeros_like(pos)
    if any(pbc) and cell is None:
        raise ValueError("Periodic centers need aligned cell vectors")
    for j, row in enumerate(x):
        ref = row[anchor]
        d = row - ref[idx]
        if any(pbc):
            d = image(d, cell[j], np.asarray(pbc, bool))
            frac = d @ np.linalg.inv(cell[j])
            lo = np.full_like(ref, np.inf)
            hi = np.full_like(ref, -np.inf)
            np.minimum.at(lo, idx, frac)
            np.maximum.at(hi, idx, frac)
            if np.any((hi - lo)[:, np.asarray(pbc, bool)] >= 0.5 - 1.0e-10):
                raise ValueError(
                    "Molecule spans half the cell. Use compact groups or explicitly unwrapped data"
                )
        pos[j] = ref
        np.add.at(pos[j], idx, weight[:, None] * d)
        if v is not None:
            np.add.at(vel[j], idx, weight[:, None] * v[j])
    return pos, vel


def atom_mask(s, value):
    if value and value[0].isdigit():
        from .generator import indices

        return np.isin(np.arange(1, len(s) + 1), indices(value, len(s)))
    keep = np.ones(len(s), bool) if value == "*" else s == value
    if not keep.any():
        raise ValueError("No atoms of type " + value)
    return keep


def distance_profile(batches, pbc, atoms, interval, bins, kelvin):
    """Relative -RT ln P(r) for equal-weight equilibrium samples in equal-width bins."""
    from .dynamics import image

    if (
        not isinstance(atoms, (tuple, list))
        or len(atoms) != 2
        or any(type(a) is not int or a <= 0 for a in atoms)
        or atoms[0] == atoms[1]
    ):
        raise ValueError("Choose two distinct atom numbers (1-based)")
    if (
        type(bins) is not int
        or not 2 <= bins <= 100000
        or not isinstance(interval, (tuple, list))
        or len(interval) != 2
        or any(type(x) not in (int, float) or not np.isfinite(x) for x in (*interval, kelvin))
        or not 0 <= interval[0] < interval[1]
        or kelvin <= 0
    ):
        raise ValueError("Check distance interval, bin count and temperature")
    edges = np.linspace(*interval, bins + 1)
    counts = np.zeros(bins, dtype=np.int64)
    total = 0
    a, b = (i - 1 for i in atoms)
    for batch in batches:
        xyz = batch["coords"]
        if max(a, b) >= xyz.shape[1]:
            raise ValueError("Atom number exceeds trajectory size")
        delta = xyz[:, a] - xyz[:, b]
        if any(pbc):
            if batch.get("lattice") is None:
                raise ValueError("Missing periodic cell")
            for j, cell in enumerate(batch["lattice"]):
                if not np.isfinite(cell).all() or abs(np.linalg.det(cell)) < 1e-12:
                    raise ValueError("Invalid periodic cell")
                delta[j : j + 1] = image(delta[j : j + 1], cell, pbc)
        distance = np.linalg.norm(delta, axis=1)
        if not np.isfinite(distance).all():
            raise ValueError("Invalid distance")
        total += len(distance)
        counts += np.histogram(distance, bins=edges)[0]
    if not counts.any():
        raise ValueError("No distances in the selected range")
    scale = 0.00831446261815324 * kelvin
    peak = counts.max()
    return {
        "atoms": list(atoms),
        "temperature_K": kelvin,
        "frames": total,
        "distance_A": ((edges[1:] + edges[:-1]) / 2).tolist(),
        "counts": counts.tolist(),
        "free_energy_kJ_mol": [float(scale * np.log(peak / n)) if n else None for n in counts],
    }


def analyze(
    reader,
    kind="series",
    species="*",
    pair="*",
    start=0,
    stop=None,
    bins=100,
    radius=None,
    fit=None,
    drift=False,
    auto=False,
    molecules="",
    masses=None,
    atoms=None,
    interval=(0, 5),
    kelvin=300,
):
    if not reader or not reader.has_section("trajectory"):
        raise ValueError("Open a QVF trajectory")
    n = (
        reader.read_json_member("trajectory", "metadata").get("n_frames")
        or reader.get_section("trajectory").members["coords"].shape[0]
    )
    if (
        type(start) is not int
        or (stop is not None and type(stop) is not int)
        or not 0 <= start < (stop if stop is not None else n) <= n
    ):
        raise ValueError("Check frame interval")
    window = slice(start, stop)
    if kind == "series":
        data = {k: v[window] for k, v in curves(reader).items()}
        return {
            "series": data,
            "statistics": {
                k: statistics(v, auto)
                for k, v in data.items()
                if "times" in reader.get_section("trajectory").members
                and k not in ("step", "time_fs")
                and len(v) > 1
                and None not in v
            },
        }
    x, s, pbc, c, t, _ = frame_data(reader)
    x = x[window]
    if c is not None:
        c = c[window]

    if kind == "distance":
        return distance_profile([{"coords": x, "lattice": c}], pbc, atoms, interval, bins, kelvin)
    ids = groups(molecules, len(s)) if molecules.strip() else None

    first = atom_mask(s, species)
    if kind == "rdf":
        if not all(pbc) or c is None:
            raise ValueError("RDF needs a 3D periodic volume")
        return rdf(x, c, first, atom_mask(s, pair), bins, radius, ids)
    if kind == "transport":
        if t is None:
            raise ValueError("No MD times for this trajectory")
        if fit is not None and any(pbc) and not all(pbc):
            raise ValueError("The 3D diffusion fit requires three transport directions")
        if fit is not None and c is not None and not np.allclose(c, c[0], rtol=1e-8, atol=1e-8):
            raise ValueError("For D select a stationary fixed-cell production window")
        vel = vectors(reader, "x_velocities_A_fs")
        if vel is not None:
            vel = vel[window]
        if ids is not None:
            if species != "*":
                raise ValueError(
                    "Use * with molecular centers. Define complete groups in molecule order"
                )
            if masses is None:
                from vibeviewer.elements import STANDARD_ATOMIC_WEIGHTS

                from .core import SYMBOL_TO_Z

                masses = [STANDARD_ATOMIC_WEIGHTS[SYMBOL_TO_Z[name]] for name in s]
            if np.shape(masses) != (len(s),):
                raise ValueError("Supply one mass for each atom")
            x, vel = centers(x, vel, c, pbc, ids, array(masses))
        else:
            x = x[:, first]
            if vel is not None:
                vel = vel[:, first]
        if drift and x.shape[1] < 2:
            raise ValueError("Drift removal needs at least two selected particles")
        result = transport(unwrap(x, c, pbc), t[window], vel, fit, drift)
        if (
            any(pbc)
            and not all(pbc)
            or c is not None
            and not np.allclose(c, c[0], rtol=1.0e-8, atol=1.0e-8)
        ):
            result.pop("D_vacf_m2_s", None)
        if ids is not None:
            result["molecular_centers"] = x.shape[1]
        return result
    if kind == "forces":
        forces = vectors(reader, "x_forces_Ha_bohr")
        if forces is None:
            raise ValueError("Enable Save force vectors for the calculation")
        return {
            "indices_1based": (np.flatnonzero(first) + 1).tolist(),
            "position_A": x[:, first].tolist(),
            "forces_Ha_bohr": forces[window][:, first].tolist(),
        }
    raise ValueError("Choose series, rdf, transport or forces")
