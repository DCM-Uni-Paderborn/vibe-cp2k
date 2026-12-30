"""Spatial fields of real CI transitions in the original orthonormal active basis."""

import numpy as np

from .partial import BOHR_TO_ANGSTROM, _basis

FIELDS = {
    "transition": "Transition density",
    "nto_hole": "NTO · hole",
    "nto_particle": "NTO · particle",
}


def available(reader, section):
    return (
        section.kind == "wavefunction.gto"
        and (section.id == "wf" or section.id.startswith("root_"))
        and any(
            item.id == "ci_states" and item.kind == "x_cp2k.states"
            for item in getattr(reader, "sections", ())
        )
    )


def roots(reader):
    m = reader.read_json_member("ci_states", "metadata")
    e = np.array(m["energies_Ha"], dtype=float)
    if (
        m.get("convention") != "D[p,q] = <bra|a†_q a_p|ket>"
        or m.get("pairs") != "bra < ket, lexicographic"
        or e.ndim != 1
        or len(e) < 2
        or not np.isfinite(e).all()
    ):
        raise ValueError("Invalid CI roots or transition convention")
    return e


def pair(reader, initial, final):
    n = len(roots(reader))
    if not (0 <= initial < n and 0 <= final < n and initial != final):
        raise ValueError("Select two different available CI roots (numbered from zero)")
    i, j = sorted((initial, final))
    c = reader.read_binary_member("ci_states", "active_coefficients")
    d = reader.read_binary_member("ci_states", "transition_rdm1")
    if (
        c.ndim != 3
        or not c.size
        or c.shape[0] not in (1, 2)
        or d.shape != (n * (n - 1) // 2, *c.shape[:2], c.shape[1])
        or np.iscomplexobj(c)
        or np.iscomplexobj(d)
        or not np.isfinite(c).all()
    ):
        raise ValueError(
            "Expected real spin-resolved CI transition matrices and active coefficients"
        )
    t = d[i * (2 * n - i - 1) // 2 + j - i - 1]
    if not np.isfinite(t).all() or not np.allclose(t.trace(axis1=1, axis2=2), 0, atol=1.0e-8):
        raise ValueError("Invalid transition trace or nonfinite matrix")
    return c, t if initial < final else t.transpose(0, 2, 1)


def nto(t, index):
    # <initial|a†_q a_p|final> has particle rows and hole columns.
    u, s, vh = np.linalg.svd(t)
    if index < 1 or index > len(s) or s[index - 1] <= max(1.0, s[0]) * len(s) * np.finfo(float).eps:
        raise ValueError("Choose a nonzero natural transition pair, starting at 1")
    p, h = u[:, index - 1], vh[index - 1]
    sign = np.sign(h[np.argmax(abs(h))])
    return p * sign, h * sign, s[index - 1] ** 2


def evaluate(reader, section, req):
    from vibeviewer.qvf import GridData

    if not available(reader, section) or getattr(reader, "has_edit_overlay", False):
        raise ValueError("Open an unedited embedded QVF with CI transitions")
    c, t = pair(reader, *req.roots)
    wf = reader.read_wavefunction_gto("wf")
    st = reader.read_structure(wf.structure_ref)
    if (
        any(st.pbc)
        or c.shape[2] != wf.n_ao
        or reader.named_structure_ref(section.id) != wf.structure_ref
    ):
        raise ValueError("Transition and molecular basis do not match")
    xyz = np.asarray([a.position for a in st.atoms]) / BOHR_TO_ANGSTROM
    n = req.grid
    shape = (n,) * 3
    origin = xyz.min(axis=0) - 7
    lattice = np.diag(np.ptp(xyz, axis=0) + 14)
    step = lattice / (n - 1)
    values = np.empty(n**3)
    weight = None
    if req.field != "transition":
        spin = int(req.spin == "beta")
        if spin >= len(c):
            raise ValueError("Only a spin-summed transition is present")
        particle, hole, weight = nto(t[spin], req.orbital)
        coeff = (particle if req.field == "nto_particle" else hole) @ c[spin]
    chunk = max(1, min(32000, 2_000_000 // max(wf.n_ao, c.shape[1])))
    for start in range(0, n**3, chunk):
        sl = slice(start, min(start + chunk, n**3))
        pts = (
            np.stack(np.unravel_index(np.arange(sl.start, sl.stop), shape), axis=-1) @ step + origin
        )
        a = _basis(pts, wf, xyz, lattice, np.zeros(3, bool), False)[0]
        if weight is None:
            values[sl] = 0
            for coef, matrix in zip(c, t, strict=True):
                phi = a @ coef.T
                values[sl] += np.einsum("ij,ij->i", phi @ matrix, phi)
        else:
            values[sl] = a @ coeff
    grid = GridData(
        origin=origin * BOHR_TO_ANGSTROM,
        voxel_vectors=step * BOHR_TO_ANGSTROM,
        shape=shape,
        units="angstrom",
    )
    aux = float(np.linalg.det(step) * values.sum()) if weight is None else float(weight)
    return grid, values.reshape(shape), aux
