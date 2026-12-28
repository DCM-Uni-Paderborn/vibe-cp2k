"""SIRIUS Bloch coefficients in an optional QVF extension, indexed by mesh point."""

import math

import numpy as np

KIND = "x_cp2k.pw"
SID = "pw"


def available(reader, section):
    return (
        section.kind == "bands"
        and section.id == "bands"
        and reader.has_section(SID)
        and reader.get_section(SID).kind == KIND
    )


def attach(builder, folder, full):
    mesh, points, energy, occupation, grids = full
    path = folder / "sirius.pw"
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing complete SIRIUS plane-wave export")
    length = path.stat().st_size
    with path.open("rb") as f:
        header = np.fromfile(f, "<i4", 5).tolist()
        if len(header) != 5 or header[0] != 7122:
            raise ValueError("Check SIRIUS plane-wave adapter version")
        _, nk, nb, ns, reduced = header
        if (
            (nk, nb) != energy.shape
            or nk != math.prod(mesh)
            or ns != (2 if len(grids) > 1 else 1)
            or reduced not in (0, 1)
            or (reduced and (ns != 1 or nk != 1 or not np.allclose(points[0, :3], 0)))
        ):
            raise ValueError("Expected complete consistent plane-wave mesh and spin channels")
        meta = {
            "version": 1,
            "mesh": mesh,
            "kpoints": points[:, :3].tolist(),
            "weights": points[:, 3].tolist(),
            "components": ns,
            "bands": nb,
            "gamma_reduced": bool(reduced),
            "coefficient_axes": ["band", "spinor", "G", "real_imag"],
            "structure_ref": "structure",
        }
        builder.add_json(
            SID,
            KIND,
            "metadata",
            meta,
            section_extra={
                "label": "SIRIUS · Bloch plane waves",
                "critical": False,
                "structure_ref": "structure",
            },
        )
        builder.add_binary(SID, KIND, "occupations", occupation, "float64")
        builder.add_binary(SID, KIND, "eigenvalues_Ha", energy, "float64")
        for i in range(nk):
            size = np.fromfile(f, "<i4", 1)
            if (
                not len(size)
                or (ng := int(size[0])) < 1
                or ng * (12 + 16 * nb * ns) > length - f.tell()
            ):
                raise ValueError("Truncated SIRIUS coefficients")
            g = np.fromfile(f, "<i4", 3 * ng).reshape(ng, 3)
            c = np.fromfile(f, "<f8", 2 * ns * nb * ng).reshape(nb, ns, ng, 2)
            if (
                not np.isfinite(c).all()
                or len(np.unique(g, axis=0)) != ng
                or np.any(np.max(abs(c), axis=(1, 2, 3)) == 0)
            ):
                raise ValueError("Invalid coefficients or repeated Miller indices")
            builder.add_binary(SID, KIND, f"g_{i}", g, "int32")
            builder.add_binary(SID, KIND, f"c_{i}", c, "float64")
        if f.read(1):
            raise ValueError("Trailing bytes after SIRIUS coefficients")
    return {"plane_wave_components": ns, "plane_wave_kpoints": nk}


def transform(g, coeff, k, lattice, n):
    """Sample a periodic part by inverse FFT and restore the full Bloch phase."""
    m = n - 1
    reciprocal = np.zeros((len(coeff), m, m, m), complex)
    for dest, row in zip(reciprocal, coeff, strict=True):
        np.add.at(dest, tuple((g % m).T), row)
    psi = np.fft.ifftn(reciprocal, axes=(1, 2, 3), norm="forward") / math.sqrt(
        abs(np.linalg.det(lattice))
    )
    psi = np.pad(psi, ((0, 0), (0, 1), (0, 1), (0, 1)), mode="wrap")
    for j, index in enumerate(np.ogrid[:n, :n, :n]):
        psi *= np.exp(2j * np.pi * k[j] * index / m)
    return psi


def evaluate(reader, req):
    from vibeviewer.qvf import GridData
    from vibeviewer.units import BOHR_TO_ANGSTROM

    from .magnetism import components, rotation

    meta = reader.read_json_member(SID, "metadata")
    n = req.grid
    i = req.kpoint - 1
    j = req.orbital - 1
    if req.track or req.operation or req.spin != "alpha":
        raise ValueError(
            "Select an exported mesh point without tracking, symmetry or a separate beta channel"
        )
    st = reader.read_structure()
    a = np.asarray(st.lattice_vectors)
    grid = GridData(
        origin=np.zeros(3), voxel_vectors=a / (n - 1), shape=(n, n, n), units="angstrom"
    )
    lattice = a / BOHR_TO_ANGSTROM
    if req.field in ("density", "mx", "my", "mz"):
        from scipy.signal import resample

        if req.field == "density":
            values = reader.read_volume_data("rho")
        else:
            if meta["components"] != 2 or req.angle:
                raise ValueError("Select a native spin-density component without rotation")
            values = reader.read_volume_data(req.field)
        for ax in range(3):
            values = resample(values, n - 1, axis=ax)
        values = np.pad(values, ((0, 1),) * 3, mode="wrap")
        return grid, values, float(values[:-1, :-1, :-1].mean() * abs(np.linalg.det(lattice)))
    if not 0 <= i < len(meta["kpoints"]) or not 0 <= j < meta["bands"]:
        raise ValueError("Choose a valid 1-based mesh point and band")
    g = reader.read_binary_member(SID, f"g_{i}")
    raw = reader.read_binary_member(SID, f"c_{i}")[j]
    ns = meta["components"]
    if (
        g.ndim != 2
        or g.shape[1] != 3
        or g.dtype.kind != "i"
        or raw.shape != (ns, len(g), 2)
        or not np.isfinite(raw).all()
    ):
        raise ValueError("Check the QVF plane-wave block")
    c = raw[..., 0] + 1j * raw[..., 1]
    if meta["gamma_reduced"]:
        keep = np.any(g != 0, axis=1)
        g = np.vstack((g, -g[keep]))
        c = np.hstack((c, c[:, keep].conj()))
    if ns == 2 and req.field == "spinor":
        c = rotation(req.axis, req.angle) @ c
    psi = transform(g, c, meta["kpoints"][i], lattice, n)
    if ns == 2 and req.field == "spinor":
        return grid, components(*psi)[req.component], None
    if ns == 1 and req.field == "mo":
        return (
            grid,
            {"real": psi[0].real, "imag": psi[0].imag, "magnitude": abs(psi[0])}[req.component],
            None,
        )
    raise ValueError("Select a scalar orbital or noncollinear spinor as appropriate")
