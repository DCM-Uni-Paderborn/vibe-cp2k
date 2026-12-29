"""CP2K second-variational spinors in the Gaussian Bloch basis of a QVF."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from .extensions import SPINOR_KIND
from .magnetism import action, analyse, components, lift, rotation
from .wavefunction import _numbers

KEY = "x_spinor_coefficients"
COMPONENTS = (
    "density",
    "mx",
    "my",
    "mz",
    "up-real",
    "up-imag",
    "down-real",
    "down-imag",
    "magnitude",
)


def expansion(path, points, energies, ne):
    """Read Cartesian up/down rows, indexed by k point, spinor, spin and scalar MO."""
    nk, ns, n = energies.shape
    if not path.is_file() or path.is_symlink() or ns != 1:
        raise ValueError(
            f"SOC requires the matching SOC_SPINORS file {path.name} and restricted MO_KP"
        )
    with path.open() as stream:
        if stream.readline().split() != ["#", "CP2K_SOC_MO", "1", str(n), str(nk)]:
            raise ValueError("Incompatible SOC_SPINORS dimensions")
        mix = np.empty((nk, 2 * n, 2, n), complex)
        eps = np.empty((nk, 2 * n))
        occ = np.empty_like(eps)
        for k in range(nk):
            row = stream.readline().split()
            if row[:2] != ["K", str(k + 1)] or not np.allclose(
                _numbers(" ".join(row[2:]), 4), points[k], atol=6e-7, rtol=0
            ):
                raise ValueError("SOC and scalar k points disagree")
            if not np.allclose(_numbers(stream.readline(), n), energies[k, 0], atol=2e-12, rtol=0):
                raise ValueError("SOC scalar eigenvalues differ from MO_KP")
            for j in range(2 * n):
                row = stream.readline().split()
                if row[:2] != ["B", str(j + 1)]:
                    raise ValueError("Missing or repeated SOC band")
                eps[k, j], occ[k, j] = _numbers(" ".join(row[2:]), 2)
                block = np.array([_numbers(stream.readline(), 4) for _ in range(n)])
                mix[k, j] = block.view(complex).T
            u = mix[k].reshape(2 * n, 2 * n)
            if not np.allclose(u @ u.conj().T, np.eye(2 * n), atol=1e-7, rtol=0):
                raise ValueError("Non-unitary spinor expansion")
        if stream.readline().strip() != "# END" or stream.read().strip():
            raise ValueError("Incomplete or repeated SOC_SPINORS data")
    if np.min(occ) < 0 or np.max(occ) > 1 + 1e-8 or abs(points[:, 3] @ occ.sum(axis=1) - ne) > 1e-6:
        raise ValueError("Wrong SOC occupations")
    return mix, eps, occ


def read_mokp_spinors(rows, k, n):
    """Read an embedded .mokp 2.2 block in the same gauge as its scalar MOs."""
    if rows.integers("BEGIN_SPINORS") != [k + 1]:
        raise ValueError("Missing or repeated spinor k point")
    eps = rows.vector("SPINOR_EIGENVALUES", 2 * n)
    occ = rows.vector("SPINOR_OCCUPATIONS", 2 * n)
    rows.pop("# SPINOR_COEFFICIENTS")
    mix = np.empty((2 * n, 2, n), complex)
    for j in range(2 * n):
        for m in range(n):
            pair = _numbers(rows.pop(), 4)
            mix[j, 0, m] = complex(pair[0], pair[1])
            mix[j, 1, m] = complex(pair[2], pair[3])
    if rows.integers("END_SPINORS") != [k + 1]:
        raise ValueError("Unclosed spinor block")
    u = mix.reshape(2 * n, 2 * n)
    if not np.allclose(u @ u.conj().T, np.eye(2 * n), atol=1e-7, rtol=0):
        raise ValueError("Non-unitary MO_KP spinors. Check the file and use NDIGITS 16.")
    return mix, eps, occ


def attach(
    builder,
    sid,
    meta,
    source,
    points,
    scalar_energies,
    ne,
    amplitudes,
    cell,
    provenance,
    kp,
    structure_ref,
    embedded=None,
):
    if embedded is None:
        mix, eps, occ = expansion(Path(source).with_suffix(".sokp"), points, scalar_energies, ne)
    else:
        mix, eps, occ = embedded
        if (
            np.min(occ) < 0
            or np.max(occ) > 1 + 1e-8
            or abs(points[:, 3] @ occ.sum(axis=1) - ne) > 1e-6
        ):
            raise ValueError("Wrong MO_KP spinor occupations")
    n = mix.shape[1]
    c = np.empty((len(amplitudes), n, 2, amplitudes.shape[-1]), complex)
    owners = []
    for j in range(len(c)):
        if provenance:
            i, idx, rev = provenance["mapping"][j]
            r = (
                cell.T
                @ np.asarray(provenance["operations"][idx]["rotation"])
                @ np.linalg.inv(cell.T)
            )
            # Scalar Bloch functions already carry the spatial action and K.
            u = lift(r, rev) @ (mix[i].conj() if rev else mix[i])
        else:
            i, u = j, mix[j]
        owners.append(i)
        c[j] = u @ amplitudes[j, 0]
    builder.set_root(
        "extensions",
        {
            **builder.manifest.get("extensions", {}),
            SPINOR_KIND.partition(".")[0]: {"version": "1.0", "critical": False},
        },
    )
    from qvf.spinors import Spinors, encode

    meta["x_spinor"], members = encode(
        sid,
        Spinors(c, eps[owners], occ[owners]),
        source="CP2K MO_KP SPINORS" if embedded is not None else "CP2K SOC_SPINORS",
    )
    if sid == "wf":
        add_bands(builder, structure_ref, kp, eps[owners], occ[owners])
    for name, array in members.items():
        builder.add_binary(
            sid + "_spinors",
            SPINOR_KIND,
            name,
            array,
            "float64",
            section_extra={"x_parent": sid},
        )


def add_bands(builder, structure_ref, kp, eps, occ):
    """Expose the same SOC spectrum for native and portable archives."""
    if eps.ndim != 2 or len(kp) != len(eps) or occ.shape != eps.shape:
        raise ValueError("Inconsistent k points and spinor energy or occupation dimensions")
    n = eps.shape[1]
    from vibeviewer.units import HARTREE_TO_EV

    bands = {"spinor": True, "n_spin": 1, "n_kpoints": len(kp), "n_bands": n, "kpoints": kp}
    builder.add_json(
        "spinor_bands",
        "bands",
        "kpath",
        bands,
        section_extra={
            "structure_ref": structure_ref,
            "label": "SOC energies · integration points in file order",
        },
    )
    builder.add_binary("spinor_bands", "bands", "eigenvalues", eps[None] * HARTREE_TO_EV)
    builder.add_binary("spinor_bands", "bands", "occupations", occ[None])


def states(reader, section, data):
    spinors = getattr(data, "spinors", None)
    if spinors is None and not hasattr(data, "spinors"):
        ref = reader.read_json_member(section.id, "mo_metadata").get("x_spinor")
        if ref is not None:
            from qvf.spinors import ROLES, decode, validate_link

            if not isinstance(ref, dict) or not reader.has_section(ref.get("section", "")):
                raise ValueError("Missing linked spinors")
            target = reader.get_section(ref["section"])
            validate_link(section.id, ref, target.kind, (target.model_extra or {}).get("x_parent"))
            tensors = [reader.read_binary_member(target.id, role) for role in ROLES]
            if any(arr.dtype != np.dtype("float64") for arr in tensors):
                raise ValueError("Expected float64 spinor tensors")
            spinors = decode(
                *tensors,
                nk=len(data.kpoints),
                nao=data.n_ao,
                bands=ref["bands"],
                weights=data.weights,
                electrons=reader.read_json_member(section.id, "basis").get("n_electrons"),
            )
    if spinors is not None:
        return spinors.coefficients, spinors.energies, spinors.occupations
    # Embed collinear Bloch states in a fixed z basis. Alpha first, then beta.
    if len(set(data.n_mo_per_k)) != 1:
        raise ValueError("Collinear spinors require the same band count at all k points")
    n = data.n_mo_per_k[0]
    c = np.zeros((len(data.kpoints), 2 * n, 2, data.n_ao), complex)
    c[:, :n, 0] = data.coefficients[:, 0, :n]
    c[:, n:, 1] = data.coefficients[:, -1, :n]

    def pair(values):
        return np.concatenate([values[:, s, :n] for s in (0, -1)], axis=1)

    return c, pair(data.energies), pair(data.occupations) * (0.5 if data.n_spin == 1 else 1)


def with_data(renderer, data):
    """Evaluate a rotated state without mutating the renderer or its cache."""
    from vibeviewer.renderers.bloch import BlochWavefunctionRenderer

    class Projection(BlochWavefunctionRenderer):
        def load(self):
            return data

    return Projection(renderer.section, renderer.reader)


def projected(renderer, req):
    """Use the scalar field engine on the two projections of every occupied spinor."""
    data = renderer.load()
    c, e, f = states(renderer.reader, renderer.section, data)
    project = {
        "mx": np.array([[1, 1], [1, -1]]) / np.sqrt(2),
        "my": np.array([[1, -1j], [1, 1j]]) / np.sqrt(2),
    }.get(req.field, np.eye(2))
    basis = project @ rotation(req.axis, req.angle)

    def repeat(a):
        return np.repeat(a[:, None, :], 2, axis=1)

    projected_data = replace(
        data,
        spin="unrestricted",
        coefficients=np.swapaxes(basis @ c, 1, 2),
        energies=repeat(e),
        occupations=repeat(f),
        n_mo_per_k=[e.shape[1]] * len(e),
    )

    return with_data(renderer, projected_data)


def orbital(renderer, req, tracked):
    from vibeviewer.renderers.bloch import bvk_cells

    data = renderer.load()
    reader, section = renderer.reader, renderer.section
    k = (tracked.kpoint if tracked else req.kpoint) - 1
    j = req.orbital - 1
    if k >= len(data.kpoints):
        raise ValueError("Unavailable k point")
    if tracked:
        row = tracked.coefficients
    else:
        c, _, _ = states(reader, section, data)
        if j >= c.shape[1]:
            raise ValueError(f"Only {c.shape[1]} spinors available")
        row = c[k, j]
    if req.operation:
        group = analyse(reader, section, req.moments)
        if req.operation > len(group.operations):
            raise ValueError("Unknown magnetic operation")
        op, rev = group.operations[req.operation - 1]
        shells = reader.read_json_member(section.id, "basis")["shells"]
        points = data.kpoints.copy()
        points[k], row = action(row, op, rev, points[k], shells)
        renderer = with_data(renderer, replace(data, kpoints=points))
    st = reader.read_structure(data.structure_id)
    if not all(st.pbc) or not hasattr(renderer, "evaluate_density"):
        from .partial import spinor_grid

        return spinor_grid(
            reader, section, renderer.load(), k, rotation(req.axis, req.angle) @ row, req
        )
    amplitudes = []
    for part in rotation(req.axis, req.angle) @ row:
        grid, psi, missing = renderer.evaluate(k, 0, 0, n_per_dim=req.grid, coefficients=part)
        if missing:
            raise ValueError("Unsupported shell in spinor")
        amplitudes.append(psi * np.sqrt(bvk_cells(data, [True] * 3)))
    return grid, components(*amplitudes)[req.component], None
