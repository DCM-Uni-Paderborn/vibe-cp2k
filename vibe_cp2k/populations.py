"""Gaussian QVF analysis. Row coefficients, atomic units, cell-normalised states."""

from itertools import product

import numpy as np

from .overlap import Basis, cross_overlap

EV = 27.211386245981
ANG = 0.529177210544


class States:
    def __init__(self, path):
        from vibeviewer.qvf import QVFReader

        from .partial import _mesh
        from .spinor import states

        with QVFReader(path) as r:
            ids = [s.id for s in r.sections if s.kind in ("wavefunction.gto", "wavefunction.bloch")]
            if len(ids) > 1:
                ids = [
                    sid
                    for sid in ids
                    if r.read_json_member(sid, "mo_metadata").get("orbital_kind") == "canonical"
                ]
            if len(ids) != 1:
                raise ValueError("Select one QVF with a single Gaussian wavefunction")
            sid = ids[0]
            sec = r.get_section(sid)
            st = self.st = r.read_structure(r.named_structure_ref(sid))
            self.xyz = np.array([a.position for a in st.atoms]) / ANG
            self.cell = np.array(st.lattice_vectors) / ANG if any(st.pbc) else None
            self.meta = m = r.read_json_member(sid, "mo_metadata")
            self.blocks = []
            if sec.kind.endswith("gto"):
                wf = self.wf = r.read_wavefunction_gto(sid)
                if any(st.pbc) and (not m.get("x_gamma_only") or np.any(m.get("k_point", [0] * 3))):
                    raise ValueError("Expected complete Gamma-only data")
                if wf.spin == "restricted":
                    self.blocks.append(
                        (None, 1.0, 0, wf.mo_coefficients, wf.occupations, wf.energies)
                    )
                else:
                    for s, label in [(1, "alpha"), (-1, "beta")]:
                        self.blocks.append(
                            (
                                None,
                                1.0,
                                s,
                                getattr(wf, "mo_coefficients_" + label),
                                getattr(wf, label + "_occupations"),
                                getattr(wf, label + "_energies"),
                            )
                        )
            else:
                wf = self.wf = r.read_wavefunction_bloch(sid)
                if not m.get("x_complete_mesh"):
                    raise ValueError("A full Bloch mesh is required")
                weights = _mesh(wf, st)
                spinors = states(r, sec, wf) if m.get("x_spinor") else None
                for i, (k, w) in enumerate(zip(wf.kpoints, weights, strict=True)):
                    if spinors:
                        self.blocks.append((k, w, 0, spinors[0][i], spinors[2][i], spinors[1][i]))
                    else:
                        n = wf.n_mo_per_k[i]
                        for j in range(wf.n_spin):
                            self.blocks.append(
                                (
                                    k,
                                    w,
                                    0 if wf.n_spin == 1 else 1 - 2 * j,
                                    wf.coefficients[i, j, :n],
                                    wf.occupations[i, j, :n],
                                    wf.energies[i, j, :n],
                                )
                            )
            if getattr(wf, "density_unavailable_reason", None):
                raise ValueError(wf.density_unavailable_reason)
            for _, _, _, c, o, _ in self.blocks:
                if (
                    o is None
                    or len(c) != len(o)
                    or not np.isfinite(c).all()
                    or not np.isfinite(o).all()
                    or np.min(o) < -1e-8
                ):
                    raise ValueError("Finite coefficients and occupations required")

    def basis(self, k):
        return Basis.from_structure(self.wf.shells, self.st, np.zeros(3) if k is None else k)

    def align(self, other):
        if (
            [a.symbol for a in self.st.atoms] != [a.symbol for a in other.st.atoms]
            or tuple(self.st.pbc) != tuple(other.st.pbc)
            or self.cell is not None
            and not np.allclose(self.cell, other.cell, atol=1e-5, rtol=0)
        ):
            raise ValueError("Match atom order, elements, periodicity and cell")
        delta = other.xyz - self.xyz
        if not np.allclose(delta, delta[0], atol=1e-4, rtol=0):
            raise ValueError("Geometries must coincide up to translation")
        return delta[0]


def population(st, p):
    result = {"populations_e": p.tolist(), "electrons": float(p.sum())}
    z = st.meta.get("x_effective_charges")
    if z is not None and np.shape(z) == p.shape:
        result["charges_e"] = (z - p).tolist()
    return result


def project(c, s):
    if c.ndim != 2:
        raise ValueError("Choose scalar collinear orbitals for AO partitions")
    cs = s @ c.T
    if not np.allclose(c.conj() @ cs, np.eye(len(c)), atol=2e-4, rtol=0):
        raise ValueError("Nonorthogonal MO set. Check the basis and coefficient convention")
    d, u = np.linalg.eigh(s)
    if d.min() < -1e-8:
        raise ValueError("Indefinite overlap")
    return (u * np.sqrt(np.maximum(0, d))) @ (u.conj().T @ c.T), cs


def analyze(st, pair=None, sigma=0.15, matrices=None):
    centers = np.concatenate([np.repeat(sh.center, 2 * sh.l + 1) for sh in st.wf.shells])
    spinors = st.blocks[0][3].ndim == 3
    if spinors:
        centers = np.tile(centers, 2)
    pop = np.zeros(len(st.xyz))
    if pair:
        i, j = map(int, pair.split())
        if not 1 <= i <= len(pop) or not 1 <= j <= len(pop) or i == j or not sigma > 0:
            raise ValueError("Check atom pair and broadening")
        a, b = centers == i - 1, centers == j - 1
    rows = []
    full = True
    for idx, (k, w, spin, c, o, e) in enumerate(st.blocks):
        basis = st.basis(k)
        s = matrices[idx][0] if matrices else cross_overlap(basis, basis)
        if spinors:
            c = c.reshape(len(c), -1)
            if not matrices:
                s = np.kron(np.eye(2), s)
        v, cs = project(c, s)
        pop += np.bincount(centers, np.abs(v) ** 2 @ (np.asarray(o) * w), minlength=len(pop))
        if pair:
            if (
                e is None
                or not np.isfinite(e).all()
                or st.meta.get("orbital_kind") not in ("canonical", "molecular")
            ):
                raise ValueError("COHP requires canonical eigenstates with eigenvalues")
            full &= len(c) == len(s)
            h = matrices[idx][1] * EV if matrices else (cs * (np.asarray(e) * EV)) @ cs.conj().T

            def contribution(m, c=c):
                return 2 * ((c[:, a].conj() @ m[a][:, b]) * c[:, b]).sum(axis=1).real

            rows.extend(
                zip(
                    np.asarray(e) * EV,
                    contribution(s),
                    contribution(h),
                    np.asarray(o) * w,
                    np.full(len(c), w * (2 if spin == 0 and not spinors else 1)),
                    strict=True,
                )
            )
    out = population(st, pop)
    if rows:
        e, coop, cohp, occ, weight = np.array(rows).T
        x = np.linspace(
            e.min() - 5 * sigma,
            e.max() + 5 * sigma,
            min(10000, max(301, int(6 * np.ptp(e) / sigma) + 61)),
        )
        spectra = np.zeros((2, len(x)))
        for energy, v, z in zip(e, np.array([coop, cohp]).T, weight, strict=True):
            spectra += (
                v[:, None]
                * z
                * np.exp(-0.5 * ((x - energy) / sigma) ** 2)
                / (np.sqrt(2 * np.pi) * sigma)
            )
        out.update(
            method="Bond populations",
            pair=[i, j],
            hamiltonian="supplied AO matrices"
            if matrices
            else "complete"
            if full
            else "projected onto exported states",
            energy_eV=x.tolist(),
            COOP_per_eV=spectra[0].tolist(),
            COHP=spectra[1].tolist(),
            ICOOP=float(coop @ occ),
            ICOHP_eV=float(cohp @ occ),
        )
    return out


def basins(rho, step, pbc):
    """On-grid steepest ascent. Each edge increases density strictly."""
    if rho.ndim != 3 or not np.isfinite(rho).all():
        raise ValueError("Expected finite 3D density")
    parent = np.arange(rho.size).reshape(rho.shape)
    best = np.zeros_like(rho, float)
    for d in product((-1, 0, 1), repeat=3):
        if not any(d):
            continue
        slope = (np.roll(rho, tuple(-v for v in d), axis=(0, 1, 2)) - rho) / np.linalg.norm(
            d @ step
        )
        for ax, x in enumerate(d):
            if x and not pbc[ax]:
                slope.swapaxes(0, ax)[-1 if x > 0 else 0] = 0
        take = slope > best
        best[take] = slope[take]
        idx = np.argwhere(take)
        parent[take] = np.ravel_multi_index((idx + d).T, rho.shape, mode="wrap")
    p = parent.ravel()
    while not np.array_equal(p, p[p]):
        p = p[p]
    roots, labels = np.unique(p, return_inverse=True)
    return np.array(np.unravel_index(roots, rho.shape)).T, labels.reshape(rho.shape)


def currents(values, occ, spin):
    """Return n, paramagnetic number current, and spin flux J[a,i] in a.u."""
    psi = values[0]
    rho = np.einsum("pns,n,pns->p", psi.conj(), occ, psi).real
    flux = np.einsum("pns,n,ipnt->stip", psi.conj(), occ, values[1:4], optimize=True)
    j = flux.trace(axis1=0, axis2=1).imag
    js = np.zeros((3, *j.shape))
    if psi.shape[-1] == 1:
        js[2] = spin * j / 2
    else:
        js[0] = (flux[0, 1] + flux[1, 0]).imag / 2
        js[1] = (flux[1, 0] - flux[0, 1]).real / 2
        js[2] = (flux[0, 0] - flux[1, 1]).imag / 2
    return np.vstack([rho, j, js.reshape(9, -1)])


def sample(st, pts, flux=False, matrices=None, vector=None):
    from .partial import _basis

    total = np.zeros((13 if flux else 1, len(pts)))
    cell = st.cell if st.cell is not None else np.eye(3)
    for index, (k, w, spin, c, o, _) in enumerate(st.blocks):
        o = np.asarray(o)
        keep = o > 0
        if not keep.any():
            continue
        b = _basis(pts, st.wf, st.xyz, cell, st.st.pbc, flux, k)
        coef = c[keep].reshape(keep.sum(), -1, c.shape[-1])
        values = np.einsum("ipa,nsa->ipns", b[:4], coef, optimize=True)
        if flux:
            if matrices or vector is not None:
                values = values.astype(complex, copy=False)
                if matrices:
                    # currents() takes the imaginary part, hence i v in place of grad.
                    vcoef = (
                        (matrices[index][2] @ coef.reshape(len(coef), -1).T)
                        .transpose(0, 2, 1)
                        .reshape(3, *coef.shape)
                    )
                    values[1:4] = 1j * np.einsum("pa,insa->ipns", b[0], vcoef, optimize=True)
                if vector is not None:
                    values[1:4] += 1j * vector[:, None, None, None] * values[0]
            total += currents(values, w * o[keep], spin)
        else:
            total[0] += np.square(np.abs(values[0])).sum(axis=2) @ (w * o[keep])
    return total


def fields(
    st,
    folder,
    n,
    other=None,
    flux=False,
    radius=0.6,
    *,
    fractional=False,
    matrices=None,
    vector=None,
):
    from vibeviewer.qvf_writer import QVFArchiveBuilder, structure_payload

    from .real_space import field

    if not 8 <= n <= 160 or radius <= 0:
        raise ValueError("Grid must be 8–160 and radius positive")
    shift = st.align(other) if other else None
    origin = np.zeros(3) if st.cell is not None else st.xyz.min(axis=0) - 7
    lattice = st.cell if st.cell is not None else np.diag(np.ptp(st.xyz, axis=0) + 14)
    pbc = list(map(bool, st.st.pbc))
    step = lattice / n
    dv = abs(np.linalg.det(step))
    shape = (n,) * 3
    data = np.empty((13 if flux else 1, n**3))
    for start in range(0, n**3, 2048):
        end = min(start + 2048, n**3)
        pts = origin + np.stack(np.unravel_index(np.arange(start, end), shape), axis=-1) @ step
        data[:, start:end] = sample(st, pts, flux, matrices, vector)
        if other:
            data[:, start:end] -= sample(other, pts + shift)
    rho = data[0].reshape(shape)
    result = {"integral_e": float(rho.sum() * dv), "L1_e": float(np.abs(rho).sum() * dv)}
    atoms = [
        {"position": a.position.tolist(), "symbol": a.symbol, "atomic_number": int(a.atomic_number)}
        for a in st.st.atoms
    ]
    b = QVFArchiveBuilder(program="vibe-cp2k", calculation="Gaussian fields")
    b.add_json(
        "structure", "structure", "structure", structure_payload(atoms, pbc, st.st.lattice_vectors)
    )
    grid = {
        "shape": list(shape),
        "origin": origin.tolist(),
        "voxel_vectors": step.tolist(),
        "periodic": pbc,
        "includes_endpoint": False,
        "structure_ref": "structure",
    }
    field(
        b,
        "rho",
        "Density difference" if other else "Electron density",
        grid,
        rho,
        "volume.difference" if other else "volume.density",
    )
    if flux:
        result["velocity"] = "AO projection of i[H,r]" if matrices else "paramagnetic"
        if vector is not None:
            result["uniform_A_au"] = vector.tolist()
        names = ["j_" + i for i in "xyz"] + ["spin_" + a + "_" + i for a in "xyz" for i in "xyz"]
        for name, val in zip(names, data[1:], strict=True):
            field(b, name, name + " · a.u.", grid, val.reshape(shape), "volume.generic")
        result["peak_abs_au"] = dict(zip(names, np.abs(data[1:]).max(axis=1).tolist(), strict=True))
    elif not other:
        roots, labels = basins(rho, step, pbc)
        centers = origin + roots @ step
        if fractional:
            from .partition import fractional as distribute

            charge = distribute(rho, step, pbc, roots) * dv
        else:
            charge = np.bincount(labels.ravel(), rho.ravel()) * dv
        pop = np.zeros(len(atoms))
        owners = []
        for pt, q in zip(centers, charge, strict=True):
            diff = pt - st.xyz
            if st.cell is not None:
                from .dynamics import image

                diff = image(diff, lattice, pbc)
            dist = np.linalg.norm(diff, axis=1) * ANG
            i = dist.argmin()
            if dist[i] <= radius:
                pop[i] += q
                owners.append(int(i + 1))
            else:
                owners.append(0)
        assigned = population(st, pop)
        expected = sum(w * np.sum(o) for _, w, _, _, o, _ in st.blocks)
        result["expected_e"] = float(expected)
        if (
            len(set(owners) - {0}) != len(pop)
            or charge.sum() - pop.sum() > 1.0e-4
            or abs(expected - charge.sum()) > 0.005 * expected
        ):
            assigned.pop("charges_e", None)
            result["warning"] = (
                "Unresolved or non-nuclear attractors. Refine the grid and check the core density before assigning charges."
            )
        result.update(
            assigned,
            basins_e=charge.tolist(),
            attractors_A=(centers * ANG).tolist(),
            atom=owners,
            unassigned_e=float(charge.sum() - pop.sum()),
            non_nuclear=[
                {"position_A": (pt * ANG).tolist(), "electrons": float(q)}
                for pt, q, owner in zip(centers, charge, owners, strict=True)
                if not owner and q > 1e-8
            ],
            partition="fractional uphill flux, 26 neighbours"
            if fractional
            else "26-neighbour on-grid Bader approximation",
        )
        field(b, "basin", "Basin index", grid, labels + 1, "volume.generic")
    b.write(folder / "fields.qvf")
    return result


def run(mode, xyz, cfg, opts, folder, plan, charge, mult):
    st = States(cfg["qvf"])
    matrices = None
    vector = None
    if cfg.get("ao"):
        from .ao_matrices import operators

        matrices = operators(cfg["ao"], st, mode == "Electronic currents")
    if mode == "Bader":
        from .partition import refine

        return refine(st, folder, int(cfg["grid"]), cfg["radius"], int(cfg["refine"]), cfg["tol"])
    if cfg.get("vector"):
        vector = np.asarray(cfg["vector"].split(), float)
        if vector.shape != (3,) or not np.isfinite(vector).all():
            raise ValueError("Supply three finite components of a uniform vector potential")
    if mode in ("Löwdin", "Bond populations"):
        return analyze(st, cfg.get("pair"), cfg.get("sigma"), matrices)
    return fields(
        st,
        folder,
        int(cfg["grid"]),
        States(cfg["other"]) if mode == "Density difference" else None,
        mode == "Electronic currents",
        cfg.get("radius", 0.6),
        matrices=matrices,
        vector=vector,
    )
