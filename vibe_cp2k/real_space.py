"""Density amplitudes for OFGPW and frozen-orbital frontier densities."""

import re
from types import SimpleNamespace

import numpy as np

from .partial import BOHR_TO_ANGSTROM, _basis


def field(builder, sid, title, grid, values, kind="volume.density"):
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite reconstructed field")
    builder.add_json(
        sid,
        kind,
        "grid",
        grid,
        section_extra={"label": title, "structure_ref": grid["structure_ref"]},
    )
    builder.add_binary(sid, kind, "data", values, "float64")


def sample(st, shells, n, coef, ref):
    xyz = np.array([a.position for a in st.atoms]) / BOHR_TO_ANGSTROM
    periodic = np.array(st.pbc, bool)
    if periodic.any():
        lattice = np.asarray(st.lattice_vectors) / BOHR_TO_ANGSTROM
        origin = np.zeros(3)
    else:
        origin = xyz.min(axis=0) - 7.0
        lattice = np.diag(np.ptp(xyz, axis=0) + 14.0)
    vectors = lattice / (n - 1 + periodic)[:, None]
    shape = (n,) * 3
    grid = {
        "shape": list(shape),
        "origin": origin.tolist(),
        "voxel_vectors": vectors.tolist(),
        "periodic": periodic.tolist(),
        "includes_endpoint": False,
        "structure_ref": ref,
    }
    wf = SimpleNamespace(n_ao=coef.shape[1], shells=[SimpleNamespace(**s) for s in shells])
    values = np.empty((len(coef), n**3))
    step = max(1, min(32000, 2_000_000 // wf.n_ao))
    for start in range(0, n**3, step):
        stop = min(start + step, n**3)
        idx = np.stack(np.unravel_index(np.arange(start, stop), shape), axis=-1)
        basis = _basis(idx @ vectors + origin, wf, xyz, lattice, periodic, False)[0]
        values[:, start:stop] = (basis @ coef.T).T ** 2
    return grid, values.reshape((-1, *shape))


def ofgpw(builder, base, folder, project, text, body):
    from .observables import keyword
    from .runtime import DATA
    from .wavefunction import _restart, orbital_info

    marker = re.findall(r"(?m)^\s*# VIBE_CP2K OF_GRID (\d+)\s*$", body)
    if not marker:
        return {}
    if len(marker) != 1 or not 8 <= (n := int(marker[0])) <= 256:
        raise ValueError("Check OFGPW grid dimensions")
    st = base.read_structure()
    info = orbital_info(text, st, orbital_free=True)
    name = keyword(body, "BASIS_SET_FILE_NAME")
    path = folder / f"{project}-RESTART.wfn"
    if path.is_symlink() or not path.is_file() or not name:
        raise ValueError("OFGPW fields require the matching WFN and basis file")
    library = folder / name if (folder / name).is_file() else DATA / name
    with path.open("rb") as f:
        shells, channels = _restart(
            f, st.atoms, info.kinds, text, info.nao, info.electrons, library
        )
    if any(len(x.coefficients) != 1 for x in channels):
        raise ValueError("Expected one OFGPW density amplitude per spin")
    grid, values = sample(
        st, shells, n, np.vstack([x.coefficients for x in channels]), base.shown_structure_id
    )
    values *= np.array(info.electrons)[:, None, None, None]
    rho = values.sum(axis=0)
    dv = abs(np.linalg.det(grid["voxel_vectors"]))
    if not np.allclose(values.sum(axis=(1, 2, 3)) * dv, info.electrons, rtol=0.005):
        raise ValueError("OFGPW density integral disagrees with electron count. Refine the grid.")
    field(builder, "of_density", "OFGPW · electron density", grid, rho)
    if len(channels) == 2:
        field(
            builder, "of_spin", "OFGPW · spin density", grid, values[0] - values[1], "volume.spin"
        )
    tf = 0.3 * (3 * np.pi**2) ** (2 / 3) * rho ** (5 / 3)
    field(builder, "of_tf", "Thomas–Fermi reference · Ha/bohr³", grid, tf, "volume.generic")
    return {"of_grid_electrons": float(rho.sum() * dv), "tf_reference_Ha": float(tf.sum() * dv)}


def frontier(builder, st, ref, shells, meta, matrices):
    for name, c in matrices.items():
        spin = name.removeprefix("mo_coefficients").strip("_")
        channel = meta[spin] if spin else meta
        occ = np.array(channel["occupations"])
        e = np.array(channel["energies"])
        filled = occ > 1e-6
        if not filled.any() or filled.all():
            continue
        masks = [
            np.isclose(e, value, atol=1e-7, rtol=0) & mask
            for value, mask in [(e[filled].max(), filled), (e[~filled].min(), ~filled)]
        ]
        selected = [c[m] for m in masks]
        grid, values = sample(st, shells, 48, np.vstack(selected), ref)
        split = len(selected[0])
        h = values[:split].mean(axis=0)
        l = values[split:].mean(axis=0)
        for label, v, kind in [
            ("HOMO", h, "density"),
            ("LUMO", l, "density"),
            ("LUMO_minus_HOMO", l - h, "difference"),
        ]:
            sid = ("frontier_" + label + "_" + spin).lower().rstrip("_")
            field(
                builder,
                sid,
                f"{label.replace('_', ' ')} · {spin} frozen orbital density",
                grid,
                v,
                "volume." + kind,
            )
