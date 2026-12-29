"""SIRIUS Bloch coefficients in an optional QVF extension, indexed by mesh point."""

import math

import numpy as np

KIND = "x_cp2k.pw"
SID = "pw"


def identifiers(section):
    suffix = (section.model_extra or {}).get("x_pw_suffix", "") if section.id != "bands" else ""
    return SID + suffix, suffix


def available(reader, section):
    return (
        section.kind == "bands"
        and (section.id == "bands" or (section.model_extra or {}).get("x_pw_suffix"))
        and reader.has_section(identifiers(section)[0])
        and reader.get_section(identifiers(section)[0]).kind == KIND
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


def block(reader, sid, meta, i):
    if not 0 <= i < len(meta["kpoints"]):
        raise ValueError("Choose a valid 1-based mesh point")
    g = reader.read_binary_member(sid, f"g_{i}")
    raw = reader.read_binary_member(sid, f"c_{i}")
    if (
        g.ndim != 2
        or g.shape[1] != 3
        or g.dtype.kind != "i"
        or raw.shape != (meta["bands"], meta["components"], len(g), 2)
        or not np.isfinite(raw).all()
    ):
        raise ValueError("Check the QVF plane-wave block")
    g = g.astype(np.int64)
    c = raw[..., 0] + 1j * raw[..., 1]
    if meta["gamma_reduced"]:
        keep = np.any(g != 0, axis=1)
        g = np.vstack((g, -g[keep]))
        c = np.concatenate((c, c[..., keep].conj()), axis=-1)
    return g, c


def derivatives(reader, sid, meta, lattice, req):
    """Spectral gradients in bohr. Use the spin-summed current-corrected ELF."""
    n = req.grid
    rho = np.zeros((n,) * 3)
    current = np.zeros((3, n, n, n), complex)
    kinetic = np.zeros_like(rho)
    occ = reader.read_binary_member(sid, "occupations")
    weights = np.array(meta["weights"])
    if (
        occ.shape != (len(meta["kpoints"]), meta["bands"])
        or not np.all(np.isfinite(occ))
        or not np.isclose(weights.sum(), 1)
        or not np.all(weights > 0)
    ):
        raise ValueError("Invalid plane-wave weights or occupations")
    reciprocal = 2 * np.pi * np.linalg.inv(lattice).T
    for i, k in enumerate(meta["kpoints"]):
        g, c = block(reader, sid, meta, i)
        q = (g + k) @ reciprocal
        for row, f in zip(c, occ[i], strict=True):
            if f <= 0:
                continue
            u = row * np.sqrt(f * weights[i])
            psi = transform(g, u, k, lattice, n)
            rho += (abs(psi) ** 2).sum(axis=0)
            for a in range(3):
                d = transform(g, u * (1j * q[:, a]), k, lattice, n)
                current[a] += (psi.conj() * d).sum(axis=0)
                kinetic += (abs(d) ** 2).sum(axis=0)
            if req.field == "laplacian":
                dd = transform(g, u * (-np.sum(q * q, axis=1)), k, lattice, n)
                kinetic += (psi.conj() * dd).real.sum(axis=0)
    if req.field == "laplacian":
        return 2 * kinetic
    safe = np.maximum(rho, 1e-10)
    excess = 0.5 * np.maximum(0, kinetic - (abs(current) ** 2).sum(axis=0) / safe)
    uniform = 0.3 * (3 * np.pi**2) ** (2 / 3) * safe ** (5 / 3)
    regular = req.convention == "cp2k"
    elf = 1 / (1 + ((excess + (2.87e-5 if regular else 0)) / uniform) ** 2)
    return np.where((rho <= 1e-10) | (regular & (elf < 1e-4)), 0.0, elf)


def symmetry(g, c, k, op, reverse):
    """Apply {R | t}, with optional time reversal, in fractional reciprocal coordinates."""
    from .magnetism import lift

    target = op.k(np.asarray(k), reverse)
    rotated = op.k(g, reverse)
    if not np.allclose(rotated, np.rint(rotated), rtol=0, atol=1e-8):
        raise ValueError("Symmetry does not preserve the reciprocal lattice")
    result = c.conj() if reverse else c
    if len(c) == 2:
        result = lift(op.cart, reverse) @ result
    phase = np.exp(-2j * np.pi * ((rotated + target) @ op.translation))
    return np.rint(rotated).astype(np.int64), result * phase, target


def evaluate(reader, section, req, tracked=None):
    from vibeviewer.qvf import GridData
    from vibeviewer.units import BOHR_TO_ANGSTROM

    from .magnetism import analyse, components, rotation

    sid, suffix = identifiers(section)
    meta = reader.read_json_member(sid, "metadata")
    n = req.grid
    i = (tracked.kpoint if tracked else req.kpoint) - 1
    j = req.orbital - 1
    if req.spin != "alpha" or req.track and tracked is None:
        raise ValueError("Check the spin channel and preceding tracking steps")
    st = reader.read_structure(reader.named_structure_ref(section.id))
    a = np.asarray(st.lattice_vectors)
    grid = GridData(
        origin=np.zeros(3), voxel_vectors=a / (n - 1), shape=(n, n, n), units="angstrom"
    )
    lattice = a / BOHR_TO_ANGSTROM
    if req.field in ("elf", "laplacian"):
        return grid, derivatives(reader, sid, meta, lattice, req), None
    if req.field in ("density", "mx", "my", "mz"):
        from scipy.signal import resample

        if req.field == "density":
            values = reader.read_volume_data("rho" + suffix)
        else:
            if meta["components"] != 2:
                raise ValueError("Select a magnetic calculation")
            if req.angle:
                from scipy.spatial.transform import Rotation

                rotation(req.axis, req.angle)
                r = Rotation.from_rotvec(
                    np.deg2rad(req.angle) * np.asarray(req.axis) / np.linalg.norm(req.axis)
                ).as_matrix()
                values = sum(
                    w * reader.read_volume_data(key + suffix)
                    for w, key in zip(r["xyz".index(req.field[1])], ("mx", "my", "mz"), strict=True)
                )
            else:
                values = reader.read_volume_data(req.field + suffix)
        for ax in range(3):
            values = resample(values, n - 1, axis=ax)
        values = np.pad(values, ((0, 1),) * 3, mode="wrap")
        return grid, values, float(values[:-1, :-1, :-1].mean() * abs(np.linalg.det(lattice)))
    g, states = block(reader, sid, meta, i)
    if not 0 <= j < len(states):
        raise ValueError("Choose a valid band index")
    c = states[j] if tracked is None else tracked.coefficients.reshape(states[j].shape)
    k = meta["kpoints"][i]
    if req.operation:
        group = analyse(reader, section, req.moments)
        if req.operation > len(group.operations):
            raise ValueError("Operation outside this magnetic group")
        g, c, k = symmetry(g, c, k, *group.operations[req.operation - 1])
    if len(c) == 2 and req.field == "spinor":
        c = rotation(req.axis, req.angle) @ c
    psi = transform(g, c, k, lattice, n)
    if len(c) == 2 and req.field == "spinor":
        return grid, components(*psi)[req.component], None
    if len(c) == 1 and req.field == "mo":
        return (
            grid,
            {"real": psi[0].real, "imag": psi[0].imag, "magnitude": abs(psi[0])}[req.component],
            None,
        )
    raise ValueError("Select a scalar orbital or noncollinear spinor as appropriate")
