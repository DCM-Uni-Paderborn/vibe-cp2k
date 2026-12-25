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

    def mask(value):
        keep = np.ones(len(s), bool) if value == "*" else s == value
        if not keep.any():
            raise ValueError("No atoms of type " + value)
        return keep

    first = mask(species)
    if kind == "rdf":
        if not all(pbc) or c is None:
            raise ValueError("RDF needs a 3D periodic volume")
        return rdf(x, c, first, mask(pair), bins, radius)
    if kind == "transport":
        if t is None:
            raise ValueError("No MD times for this trajectory")
        if fit is not None and any(pbc) and not all(pbc):
            raise ValueError("The 3D diffusion fit requires three transport directions")
        if fit is not None and c is not None and not np.allclose(c, c[0], rtol=1e-8, atol=1e-8):
            raise ValueError("For D select a stationary fixed-cell production window")
        vel = vectors(reader, "x_velocities_A_fs")
        if vel is not None:
            vel = vel[window][:, first]
        return transport(unwrap(x[:, first], c, pbc), t[window], vel, fit, drift)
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
