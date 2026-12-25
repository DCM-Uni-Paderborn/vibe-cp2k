"""Gamma-point fields for slabs and wires. Sum images only on periodic axes."""

from itertools import product

import numpy as np
from vibeviewer.qvf import GridData
from vibeviewer.units import BOHR_TO_ANGSTROM

from .gaussians import angular_terms, primitive_norm


def _basis(points, wf, centers, lattice, pbc, derivatives):
    """Real spherical AO values, Cartesian gradients and Laplacians in bohr."""
    inv = np.linalg.inv(lattice)
    frac = points @ inv
    bounds = frac.min(axis=0), frac.max(axis=0)
    out = np.zeros((5 if derivatives else 1, len(points), wf.n_ao))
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
            f = radial @ norm
            if derivatives:
                df = radial @ (-2 * exps * norm)
                lap = (2 * degree + 3) * df + r2[keep] * (radial @ (4 * exps**2 * norm))
            powers = [[v**i for i in range(degree + 1)] for v in xyz]
            for j, polynomial in enumerate(terms, offset):
                for weight, a, b, c in polynomial:
                    v = weight * powers[0][a] * powers[1][b] * powers[2][c]
                    out[0, keep, j] += f * v
                    if derivatives:
                        out[4, keep, j] += lap * v
                        for axis, k in enumerate((a, b, c)):
                            out[axis + 1, keep, j] += v * df * xyz[axis]
                            if k:
                                ex = [a, b, c]
                                ex[axis] -= 1
                                out[axis + 1, keep, j] += (
                                    f
                                    * weight
                                    * k
                                    * powers[0][ex[0]]
                                    * powers[1][ex[1]]
                                    * powers[2][ex[2]]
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


def sample(reader, section, req, row=None):
    wf = reader.read_wavefunction_gto(section.id)
    st = reader.read_structure(wf.structure_ref)
    if (
        not reader.read_json_member(section.id, "mo_metadata").get("x_gamma_only", False)
        or req.kpoint != 1
        or req.field not in ("mo", "density", "spin", "elf", "laplacian")
    ):
        raise ValueError("Unsupported partial-periodicity field or k point")
    if wf.spin == "restricted" and (
        req.field == "spin" or (req.field in ("mo", "elf") and req.spin == "beta")
    ):
        raise ValueError("Spin channel unavailable")
    n = req.grid
    lattice = np.asarray(st.lattice_vectors, dtype=float) / BOHR_TO_ANGSTROM
    centers = np.asarray([a.position for a in st.atoms]) / BOHR_TO_ANGSTROM
    grid = GridData(
        origin=np.zeros(3),
        voxel_vectors=np.asarray(st.lattice_vectors) / (n - 1),
        shape=(n, n, n),
        units="angstrom",
    )
    derivative = req.field in ("laplacian", "elf")
    channels = list(_channels(wf, req, row))
    result = np.empty(n**3)
    batch = max(1, min(16384, 16_000_000 // max(1, 8 * wf.n_ao * (10 if derivative else 2))))
    for start in range(0, n**3, batch):
        end = min(start + batch, n**3)
        idx = np.stack(np.unravel_index(np.arange(start, end), grid.shape), axis=1)
        basis = _basis((idx / (n - 1)) @ lattice, wf, centers, lattice, st.pbc, derivative)
        values = result[start:end]
        values.fill(0)
        for coeff, occ in channels:
            psi = basis @ coeff.T
            mo = psi[0]
            if req.field == "mo":
                values[:] = {"real": mo.real, "imag": mo.imag, "magnitude": np.abs(mo)}[
                    req.component
                ][:, 0]
                continue
            rho = (mo * mo) @ occ
            if not derivative:
                values += rho
                continue
            grad = psi[1:4]
            tau = np.einsum("dij,dij,j->i", grad, grad, occ)
            if req.field == "laplacian":
                values += 2 * (tau + (mo * psi[4]) @ occ)
                continue
            drho = 2 * np.einsum("dij,ij,j->di", grad, mo, occ)
            safe = np.maximum(rho, 1e-10)
            excess = tau - 0.25 * np.sum(drho**2, axis=0) / safe
            if req.convention == "cp2k":
                ratio = (0.5 * excess + 2.87e-5) / (
                    0.3 * (3 * np.pi**2) ** (2 / 3) * safe ** (5 / 3)
                )
            else:
                ratio = excess / (0.6 * (6 * np.pi**2) ** (2 / 3) * safe ** (5 / 3))
            values[:] = 1 / (1 + ratio**2)
            values[values < 1e-4 if req.convention == "cp2k" else rho < 1e-10] = 0
    field = result.reshape(grid.shape)
    integral = None
    if req.field == "density":
        weights = np.ones(n)
        weights[[0, -1]] = 0.5
        integral = float(
            np.einsum("ijk,i,j,k", field, weights, weights, weights)
            * abs(np.linalg.det(lattice))
            / (n - 1) ** 3
        )
    return grid, field, integral


def point_density(reader, sid, xyz):
    """Sample spherical Gaussian orbital densities at arbitrary Cartesian points."""
    from .evaluate import Request

    if not reader.has_section(sid) or reader.get_section(sid).kind != "wavefunction.gto":
        raise ValueError("Choose a Gaussian orbital section")
    if getattr(reader, "has_edit_overlay", False):
        raise ValueError("Select the original unedited structure")
    wf = reader.read_wavefunction_gto(sid)
    st = reader.read_structure(wf.structure_ref)
    meta = reader.read_json_member(sid, "mo_metadata")
    if any(st.pbc) and (
        meta.get("x_gamma_only") is not True or np.any(meta.get("k_point", [0, 0, 0]))
    ):
        raise ValueError("Point sampling requires a complete Gamma-only wavefunction")
    if meta.get("x_scalar_reference_only") or wf.spin not in ("restricted", "unrestricted"):
        raise ValueError("A scalar reference cannot represent this spinor state")
    points = np.asarray(xyz, dtype=float) / BOHR_TO_ANGSTROM
    if points.ndim != 2 or points.shape[1] != 3 or not points.size or not np.isfinite(points).all():
        raise ValueError("Supply finite x y z coordinates in angstrom")
    lattice = np.asarray(st.lattice_vectors) / BOHR_TO_ANGSTROM if any(st.pbc) else np.eye(3)
    centers = np.asarray([a.position for a in st.atoms]) / BOHR_TO_ANGSTROM
    channels = list(_channels(wf, Request("density"), None))
    result = np.zeros(len(points))
    batch = max(1, min(8192, 1_000_000 // wf.n_ao))
    for start in range(0, len(points), batch):
        sl = slice(start, start + batch)
        ao = _basis(points[sl], wf, centers, lattice, st.pbc, False)[0]
        for c, occ in channels:
            result[sl] += np.abs(ao @ c.T) ** 2 @ occ
    return result
