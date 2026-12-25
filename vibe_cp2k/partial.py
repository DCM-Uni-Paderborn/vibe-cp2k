"""Bloch and Gamma fields for slabs and wires. Sum images only on periodic axes."""

from itertools import combinations_with_replacement, product

import numpy as np
from vibeviewer.qvf import GridData
from vibeviewer.units import BOHR_TO_ANGSTROM

from .gaussians import angular_terms, primitive_norm

_PAIRS = tuple(combinations_with_replacement(range(3), 2))


def _basis(points, wf, centers, lattice, pbc, derivatives, k=None, hessian=False):
    """Spherical AO values, Cartesian gradients and Laplacians in bohr."""
    inv = np.linalg.inv(lattice)
    frac = points @ inv
    bounds = frac.min(axis=0), frac.max(axis=0)
    width = 10 if hessian else 5 if derivatives else 1
    out = np.zeros((width, len(points), wf.n_ao), dtype=complex if k is not None else float)
    offset = 0
    for shell in wf.shells:
        if not shell.pure:
            raise ValueError("Partial periodicity requires spherical Gaussian shells")
        origin = centers[shell.center]
        terms = angular_terms(shell)
        degree = int(shell.l)
        # Exponential tail beyond the largest angular-polynomial maximum.
        radius = np.sqrt((50 + 4 * degree) / min(shell.exponents))
        ext = radius * np.linalg.norm(inv, axis=0)
        center = origin @ inv
        ranges = [
            range(int(np.ceil(lo - c - e)), int(np.floor(hi - c + e)) + 1) if flag else (0,)
            for lo, hi, c, e, flag in zip(*bounds, center, ext, pbc, strict=True)
        ]
        exps = np.asarray(shell.exponents)
        norm = np.array(
            [primitive_norm(degree, a) * c for a, c in zip(exps, shell.coefficients, strict=True)]
        )
        for shift in product(*ranges):
            delta = points - (origin + np.asarray(shift) @ lattice)
            r2 = np.einsum("ij,ij->i", delta, delta)
            keep = np.flatnonzero(r2 <= radius**2)
            if not len(keep):
                continue
            xyz = delta[keep].T
            radial = np.exp(-r2[keep, None] * exps)
            phase = np.exp(2j * np.pi * (k @ shift)) if k is not None else 1
            f = (radial @ norm) * phase
            if derivatives:
                df = (radial @ (-2 * exps * norm)) * phase
                ddf = (radial @ (4 * exps**2 * norm)) * phase
                lap = (2 * degree + 3) * df + r2[keep] * ddf
            powers = [[v**i for i in range(degree + 1)] for v in xyz]
            for j, polynomial in enumerate(terms, offset):
                for weight, a, b, c in polynomial:
                    v = weight * powers[0][a] * powers[1][b] * powers[2][c]
                    out[0, keep, j] += f * v
                    if derivatives:
                        if not hessian:
                            out[4, keep, j] += lap * v
                        angular = []
                        for axis, power in enumerate((a, b, c)):
                            ex = [a, b, c]
                            ex[axis] -= 1
                            dv = (
                                weight
                                * power
                                * powers[0][ex[0]]
                                * powers[1][ex[1]]
                                * powers[2][ex[2]]
                                if power
                                else 0
                            )
                            out[axis + 1, keep, j] += v * df * xyz[axis] + f * dv
                            angular.append(dv)
                        if hessian:
                            for q, (x, y) in enumerate(_PAIRS, 4):
                                ex = [a, b, c]
                                factor = ex[x]
                                ex[x] -= 1
                                factor *= ex[y]
                                ex[y] -= 1
                                d2v = (
                                    weight
                                    * factor
                                    * powers[0][ex[0]]
                                    * powers[1][ex[1]]
                                    * powers[2][ex[2]]
                                    if factor
                                    else 0
                                )
                                out[q, keep, j] += (
                                    ddf * xyz[x] * xyz[y] * v
                                    + f * d2v
                                    + df
                                    * (
                                        xyz[x] * angular[y]
                                        + xyz[y] * angular[x]
                                        + (v if x == y else 0)
                                    )
                                )
        offset += len(terms)
    if offset != wf.n_ao:
        raise ValueError("Gaussian shell sizes differ from the orbital coefficient count")
    return out


def _channels(wf, req, row):
    restricted = wf.spin == "restricted"
    for spin in ["alpha"] if restricted else ["alpha", "beta"]:
        if req.field in ("elf", "mo") and req.spin != spin:
            continue
        occ = np.asarray(wf.occupations if restricted else getattr(wf, spin + "_occupations"))
        coeff = wf.mo_coefficients if restricted else getattr(wf, "mo_coefficients_" + spin)
        if req.field == "mo":
            if req.orbital > len(occ):
                raise ValueError("Orbital outside the available range")
            yield np.asarray(row if row is not None else coeff[req.orbital - 1])[None, :], None
        else:
            if req.field == "spin" and spin == "beta":
                occ = -occ
            if req.field == "elf" and restricted and req.convention == "becke":
                occ = occ / 2
            active = occ != 0
            yield np.asarray(coeff)[active], occ[active]


def _mesh(wf, st):
    from .boundaries import check_kpoints

    check_kpoints(st.pbc, mesh=wf.mesh, points=wf.kpoints)
    weights = np.asarray(wf.weights, float)
    if (
        weights.shape != (len(wf.kpoints),)
        or np.any(weights <= 0)
        or not np.isclose(weights.sum(), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError("A complete weighted k-point set is required")
    if wf.mesh is not None:
        grid = np.asarray(wf.mesh, int)
        nodes = (wf.kpoints - wf.kpoints[0]) * grid
        if (
            min(grid) < 1
            or np.prod(grid) != len(weights)
            or not np.allclose(nodes, np.rint(nodes), atol=1e-5, rtol=0)
            or len(np.unique(np.rint(nodes) % grid, axis=0)) != len(weights)
        ):
            raise ValueError("Incomplete Bloch mesh")
    return weights


def _groups(wf, st, req, row, meta):
    """Apply k weights to populations, before summing densities and derivatives."""
    if wf.spin == "restricted" and (
        req.field == "spin" or (req.field in ("mo", "elf") and req.spin == "beta")
    ):
        raise ValueError("Spin channel unavailable")
    if not hasattr(wf, "kpoints"):
        if (
            req.kpoint != 1
            or any(st.pbc)
            and (meta.get("x_gamma_only") is not True or np.any(meta.get("k_point", [0, 0, 0])))
        ):
            raise ValueError("Expected complete Gamma-only data")
        yield None, list(_channels(wf, req, row))
        return
    if not meta.get("x_complete_mesh"):
        raise ValueError("Incomplete Bloch integration set")
    weights = _mesh(wf, st)
    if req.field == "mo":
        i = req.kpoint - 1
        if i >= len(weights) or req.orbital > wf.n_mo_per_k[i]:
            raise ValueError("Unavailable k point or orbital")
        v = row if row is not None else wf.coefficients[i, int(req.spin == "beta"), req.orbital - 1]
        scale = np.sqrt(np.prod(wf.mesh)) if wf.mesh is not None else 1
        yield wf.kpoints[i], [(np.asarray(v)[None, :] / scale, None)]
        return
    for i, (point, weight) in enumerate(zip(wf.kpoints, weights, strict=True)):
        channels = []
        for spin in range(wf.n_spin):
            if req.field == "elf" and spin != int(req.spin == "beta"):
                continue
            occ = wf.occupations[i, spin] * weight
            if req.field in ("spin", "mx", "my", "mz") and spin:
                occ = -occ
            if req.field == "elf" and wf.n_spin == 1 and req.convention == "becke":
                occ = occ / 2
            use = occ != 0
            channels.append((wf.coefficients[i, spin, use], occ[use]))
        yield point, channels


def _values(points, wf, st, lattice, centers, groups, req):
    n = len(points)
    second = req.field == "nci"
    deriv = req.field in ("laplacian", "elf", "nci")
    rho = np.zeros(n)
    if deriv:
        gradient = np.zeros((3, n))
        tau = np.zeros(n)
        if second:
            hess = np.zeros((n, 3, 3))
    for k, channels in groups:
        basis = _basis(points, wf, centers, lattice, st.pbc, deriv, k, second)
        for coeff, occ in channels:
            psi = basis @ coeff.T
            mo = psi[0]
            if req.field == "mo":
                return {"real": mo.real, "imag": mo.imag, "magnitude": np.abs(mo)}[req.component][
                    :, 0
                ], None
            rho += np.abs(mo) ** 2 @ occ
            if not deriv:
                continue
            grad = psi[1:4]
            if req.field == "laplacian":
                tau += 2 * ((np.sum(np.abs(grad) ** 2, axis=0) + (mo.conj() * psi[4]).real) @ occ)
                continue
            gradient += 2 * np.einsum("dij,ij,j->di", grad, mo.conj(), occ).real
            if second:
                for q, (x, y) in enumerate(_PAIRS, 4):
                    hess[:, x, y] += 2 * (
                        (grad[x].conj() * grad[y] + mo.conj() * psi[q]).real @ occ
                    )
                    hess[:, y, x] = hess[:, x, y]
            else:
                tau += np.sum(np.abs(grad) ** 2, axis=0) @ occ
    if req.field == "nci":
        s = np.linalg.norm(gradient, axis=0) / (
            2 * (3 * np.pi**2) ** (1 / 3) * np.maximum(rho, 1e-8) ** (4 / 3)
        )
        return np.where(rho > 1e-8, s, 100.0), np.sign(np.linalg.eigvalsh(hess)[:, 1]) * rho
    if req.field == "laplacian":
        return tau, None
    if req.field == "elf":
        safe = np.maximum(rho, 1e-10)
        excess = tau - 0.25 * np.sum(gradient**2, axis=0) / safe
        if req.convention == "cp2k":
            ratio = (0.5 * excess + 2.87e-5) / (0.3 * (3 * np.pi**2) ** (2 / 3) * safe ** (5 / 3))
        else:
            ratio = excess / (0.6 * (6 * np.pi**2) ** (2 / 3) * safe ** (5 / 3))
        field = 1 / (1 + ratio**2)
        field[field < 1e-4 if req.convention == "cp2k" else rho < 1e-10] = 0
        return field, None
    return rho, None


def _sample_points(reader, sid, req, wf, row, xyz=None):
    st = reader.read_structure(wf.structure_id if hasattr(wf, "kpoints") else wf.structure_ref)
    meta = reader.read_json_member(sid, "mo_metadata")
    lattice = np.asarray(st.lattice_vectors) / BOHR_TO_ANGSTROM if any(st.pbc) else np.eye(3)
    centers = np.asarray([a.position for a in st.atoms]) / BOHR_TO_ANGSTROM
    groups = list(_groups(wf, st, req, row, meta))
    n = req.grid
    size = n**3 if xyz is None else len(xyz)
    result = np.empty(size)
    colour = np.empty(size) if req.field == "nci" else None
    width = {"nci": 10, "elf": 5, "laplacian": 5}.get(req.field, 1)
    batch = max(1, min(16384, 1_000_000 // (width * wf.n_ao)))
    for start in range(0, size, batch):
        stop = min(start + batch, size)
        if xyz is None:
            idx = np.stack(np.unravel_index(np.arange(start, stop), (n, n, n)), axis=1)
            points = (idx / (n - 1)) @ lattice
        else:
            points = xyz[start:stop]
        values, colors = _values(points, wf, st, lattice, centers, groups, req)
        result[start:stop] = values
        if colour is not None:
            colour[start:stop] = colors
    if xyz is not None:
        return result
    grid = GridData(
        origin=np.zeros(3),
        voxel_vectors=np.asarray(st.lattice_vectors) / (n - 1),
        shape=(n, n, n),
        units="angstrom",
    )
    field = result.reshape(grid.shape)
    extra = colour.reshape(grid.shape) if colour is not None else None
    if req.field == "density":
        weights = np.ones(n)
        weights[[0, -1]] = 0.5
        extra = float(
            np.einsum("ijk,i,j,k", field, weights, weights, weights)
            * abs(np.linalg.det(lattice))
            / (n - 1) ** 3
        )
    return grid, field, extra


def sample(reader, section, req, row=None, data=None):
    wf = reader.read_wavefunction_gto(section.id) if data is None else data
    return _sample_points(reader, section.id, req, wf, row)


def point_density(reader, sid, xyz):
    """Sample spherical Gaussian orbital densities at arbitrary Cartesian points."""
    from .evaluate import Request

    if not reader.has_section(sid) or reader.get_section(sid).kind not in (
        "wavefunction.gto",
        "wavefunction.bloch",
    ):
        raise ValueError("Choose a Gaussian orbital section")
    if getattr(reader, "has_edit_overlay", False):
        raise ValueError("Select the original unedited structure")
    meta = reader.read_json_member(sid, "mo_metadata")
    if meta.get("x_scalar_reference_only"):
        raise ValueError("A scalar reference cannot represent this spinor state")
    if reader.get_section(sid).kind == "wavefunction.bloch":
        wf = reader.read_wavefunction_bloch(sid)
        if "x_spinor" in meta:
            from vibeviewer.renderers.bloch import BlochWavefunctionRenderer

            from .spinor import projected

            wf = projected(
                BlochWavefunctionRenderer(reader.get_section(sid), reader), Request()
            ).load()
    else:
        wf = reader.read_wavefunction_gto(sid)
    points = np.asarray(xyz, dtype=float) / BOHR_TO_ANGSTROM
    if points.ndim != 2 or points.shape[1] != 3 or not points.size or not np.isfinite(points).all():
        raise ValueError("Supply finite x y z coordinates in angstrom")
    return _sample_points(reader, sid, Request(), wf, None, points)


def spinor_grid(reader, section, wf, k, coeff, req):
    """Use the same cell, phase and per-cell normalization as the spin density."""
    from .magnetism import components

    st = reader.read_structure(wf.structure_id)
    from .boundaries import check_kpoints

    check_kpoints(st.pbc, points=[wf.kpoints[k]])
    lattice = np.asarray(st.lattice_vectors) / BOHR_TO_ANGSTROM
    centers = np.asarray([a.position for a in st.atoms]) / BOHR_TO_ANGSTROM
    n = req.grid
    grid = GridData(
        origin=np.zeros(3),
        voxel_vectors=np.asarray(st.lattice_vectors) / (n - 1),
        shape=(n, n, n),
        units="angstrom",
    )
    result = np.empty(n**3)
    batch = max(1, min(16384, 1_000_000 // wf.n_ao))
    for start in range(0, n**3, batch):
        stop = min(start + batch, n**3)
        idx = np.stack(np.unravel_index(np.arange(start, stop), grid.shape), axis=1)
        basis = _basis(
            (idx / (n - 1)) @ lattice, wf, centers, lattice, st.pbc, False, wf.kpoints[k]
        )[0]
        result[start:stop] = components(*(basis @ coeff.T).T)[req.component]
    return grid, result.reshape(grid.shape), None
