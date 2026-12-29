"""Finite displacements, periodic Gaussian subspaces and crystal builders."""

from itertools import pairwise, product

import numpy as np

from .core import SYMBOL_TO_Z, Atom, Structure
from .generator import geometry, options
from .populations import ANG, EV, States


def triplet(text):
    v = np.array(text.split(), int)
    if v.shape != (3,):
        raise ValueError("Supply three integers")
    return v


def frequencies(fc, images, masses, q):
    """Signed cm^-1 from Ha/angstrom² and atomic mass units."""
    h = np.einsum("r,rij->ij", np.exp(2j * np.pi * (images @ q)), fc)
    weights = np.repeat(np.sqrt(masses), 3)
    d = (h + h.conj().T) / 2 / np.outer(weights, weights)
    e, v = np.linalg.eigh(d)
    scale = np.sqrt(4.3597447222e-18 / 1e-20 / 1.6605390666e-27) / (2 * np.pi * 2.99792458e10)
    return np.sign(e) * np.sqrt(abs(e)) * scale, v / weights[:, None]


def effective_hamiltonian(reference, state):
    """Transport a Γ eigenspace by the unitary polar factor of its overlap."""
    from .overlap import cross_overlap

    if len(reference.blocks) != 1 or len(state.blocks) != 1:
        raise ValueError("Choose restricted Gamma states")
    c = reference.blocks[0][3]
    b = state.blocks[0][3]
    e = state.blocks[0][-1]
    if e is None or c.shape != b.shape or c.ndim != 2:
        raise ValueError("Use the same canonical band window")
    s = cross_overlap(reference.basis(None), state.basis(None))
    u, d, v = np.linalg.svd(c.conj() @ s @ b.T)
    if d.min() < 0.9 or d.max() > 1.002:
        raise ValueError("Γ subspace changed. Check displacements and export more states")
    rot = u @ v
    return (rot * np.asarray(e)) @ rot.conj().T


def phonons(cfg, opts, folder, plan, charge, mult, s, r, cell, rep):
    from vibeviewer.elements import standard_atomic_weight

    from .learning import point

    dx = cfg["displacement"]
    vertices = np.array(cfg["path_q"].split(), float).reshape(-1, 3)
    n, m = int(cfg["points"]), int(cfg["dos"])
    eph = cfg["coupling"] != "Off"
    if (
        not 0 < dx <= 0.2
        or not 1 <= n <= 1000
        or not 1 <= m <= 40
        or len(vertices) < 2
        or not np.isfinite(vertices).all()
    ):
        raise ValueError("Check displacement, q vertices and sampling")
    finite = cfg["coupling"] == "Commensurate k + q"
    if finite and charge:
        raise ValueError("Choose a neutral supercell")
    if eph and ((np.prod(rep) > 1 and not finite) or opts.get("kmesh") or mult != 1):
        raise ValueError("Use a singlet Γ reference and 1×1×1 for band derivatives")
    cells = np.array(list(product(*(range(k) for k in rep))))
    coords = (r[None] + (cells @ cell)[:, None]).reshape(-1, 3)
    dof = 3 * len(s)
    fc = np.empty((len(cells), dof, dof))
    derivatives = []
    reference = None
    if cfg["coupling"] == "Projected matrices" or finite:
        base = Structure(
            [Atom(a, b) for a, b in zip(s * len(cells), coords, strict=True)],
            (True,) * 3,
            rep[:, None] * cell,
        )
        point(
            folder / "reference",
            base,
            opts | {"box": "", "boundary": "Structure"},
            plan,
            charge,
            mult,
            True,
        )
        reference = States(folder / "reference/calculation.qvf")
    for j in range(dof):
        f = []
        bands = []
        for sign in (-1, 1):
            x = coords.copy()
            x.flat[j] += sign * dx
            st = Structure(
                [Atom(a, b) for a, b in zip(s * len(cells), x, strict=True)],
                (True,) * 3,
                rep[:, None] * cell,
            )
            job = folder / f"axis-{j}-{sign:+d}"
            _, force = point(
                job, st, opts | {"box": "", "boundary": "Structure"}, plan, charge, mult, eph
            )
            f.append(force)
            if eph:
                state = States(job / "calculation.qvf")
                if len(state.blocks) != 1 or state.blocks[0][4] is None:
                    raise ValueError("Expected one Γ spin channel")
                bands.append(
                    effective_hamiltonian(reference, state)
                    if reference
                    else np.asarray(state.blocks[0][-1])
                )
        fc[:, j, :] = ((f[0] - f[1]) / (2 * dx * ANG)).reshape(len(cells), -1)
        if eph:
            derivatives.append((bands[1] - bands[0]) * EV / (2 * dx))
    # Split Nyquist images evenly between the two shortest translations.
    shifts = []
    weights = []
    for pos, block in zip(cells, fc, strict=True):
        possible = [
            (x, x - k) if 2 * x == k else (x - k if 2 * x > k else x,)
            for x, k in zip(pos, rep, strict=True)
        ]
        images = list(product(*possible))
        shifts.extend(images)
        weights.extend([block / len(images)] * len(images))
    shifts = np.asarray(shifts)
    weights = np.asarray(weights)
    masses = [standard_atomic_weight(SYMBOL_TO_Z[a]) for a in s]
    np.savez(folder / "force-constants.npz", shifts=shifts, fc_Ha_A2=weights, masses=masses)

    def spectrum(q):
        return frequencies(weights, shifts, masses, q)

    path = np.vstack(
        [
            *(np.linspace(a, b, n, endpoint=False) for a, b in pairwise(vertices)),
            vertices[-1],
        ]
    )
    samples = np.concatenate([spectrum(np.array(index) / m)[0] for index in np.ndindex(m, m, m)])
    hist, edges = np.histogram(samples, bins=120)
    out = {
        "q": path.tolist(),
        "frequency_cm1": [spectrum(q)[0].tolist() for q in path],
        "dos_cm1": ((edges[1:] + edges[:-1]) / 2).tolist(),
        "dos": (hist / np.diff(edges) / m**3).tolist(),
        "sum_rule_error_Ha_A2": float(abs(fc.sum(axis=0).reshape(dof, -1, 3).sum(axis=1)).max()),
    }
    out["warnings"] = []
    if np.prod(rep) == 1:
        out["warnings"].append(
            "One cell cannot resolve dispersion. All q points have the same eigenvalues."
        )
    if out["sum_rule_error_Ha_A2"] > 0.01:
        out["warnings"].append(
            "Large acoustic sum-rule residual. Refine cutoffs, displacements and electronic convergence before interpreting modes."
        )
    if finite:
        from .elph import finite as coupling

        out.update(coupling(reference, cells, rep, derivatives, spectrum, folder))
    elif eph:
        freq, v = spectrum(np.zeros(3))
        modes = np.tensordot(v.real.T, derivatives, axes=1)
        if reference:
            # Convert ℏ/(2ω) to Å² amu and omit zero and imaginary modes.
            keep = freq > 1.0
            zpm = (
                np.sqrt(
                    1.054571817e-34 / (4 * np.pi * 2.99792458e10 * freq[keep] * 1.6605390666e-27)
                )
                * 1.0e10
            )
            coupling = modes[keep] * zpm[:, None, None]
            np.savez(
                folder / "gamma-coupling.npz",
                mode=np.flatnonzero(keep) + 1,
                frequency_cm1=freq[keep],
                g_eV=coupling,
                derivative=modes,
            )
            out["mode_1based"] = (np.flatnonzero(keep) + 1).tolist()
            out["max_abs_g_eV"] = np.max(np.abs(coupling), axis=(1, 2)).tolist()
            modes = np.diagonal(modes, axis1=1, axis2=2).real
        out.update(gamma_cm1=freq.tolist(), deformation_eV_per_A_sqrt_amu=modes.tolist())
    return out


def link(matrix):
    phase, log = np.linalg.slogdet(matrix)
    if not np.isfinite(log) or np.linalg.svd(matrix, compute_uv=False).min() < 1.0e-7:
        raise ValueError("Singular band overlap. Refine the mesh or choose an isolated subspace")
    return phase


def curvature(links):
    x, y = links
    plaquette = x * np.roll(y, -1, axis=0) * np.conj(np.roll(x, -1, axis=1) * y)
    return -np.angle(plaquette)


def mesh(st, spin):
    if not hasattr(st.wf, "kpoints"):
        raise ValueError("A full Bloch mesh is required")
    pts = np.asarray(st.wf.kpoints)
    rep = np.array([len(np.unique(a.round(7))) for a in pts.T])
    nodes = (pts - pts[0]) * rep
    idx = np.rint(nodes).astype(int) % rep
    if (
        np.prod(rep) != len(pts)
        or not np.allclose(nodes, np.rint(nodes), atol=2e-6, rtol=0)
        or len(np.unique(idx, axis=0)) != len(pts)
    ):
        raise ValueError("Expected an unreduced uniform mesh")
    ns = len(st.blocks) // len(pts)
    if not 1 <= spin <= ns:
        raise ValueError("Missing spin channel")
    grid = np.empty(tuple(rep), int)
    grid[tuple(idx.T)] = np.arange(len(pts)) * ns + spin - 1
    return grid


def topology(st, cfg, grid):
    from .wilson import parity, spectrum, tr_check

    axes = ["xy", "yz", "zx"].index(cfg.get("axes", "xy"))
    order = np.roll(np.arange(3), -axes)
    grid = grid.transpose(order)
    n = int(cfg["bands"])
    plane = int(cfg["plane"]) - 1
    if not 0 <= plane < grid.shape[2] or min(grid.shape[:2]) < 2 or n < 1:
        raise ValueError("Select a resolved plane and band count")
    ids = grid[:, :, plane]
    z2 = cfg.get("time_reversal") == "Z2"
    if z2:
        if min(ids.shape) < 4 or any(m % 2 for m in ids.shape):
            raise ValueError("Use an even Gamma-centred mesh of at least 4 × 4")
        origin = st.blocks[ids[0, 0]][0][order[:2]] * ids.shape
        if not np.allclose(origin, np.rint(origin), atol=1.0e-6):
            raise ValueError("Choose a Gamma-centred grid")
        ids = np.roll(ids, np.rint(origin).astype(int), axis=(0, 1))
        tr_check(st, ids, n)
    strings = np.empty((*ids.shape, n, n), complex)
    from .overlap import cross_overlap

    links = np.empty((2, *ids.shape), complex)
    gaps = []
    for i, j in np.ndindex(ids.shape):
        k, _, _, c, _, e = st.blocks[ids[i, j]]
        if e is None or len(e) <= n or e[n] - e[n - 1] < 1e-7:
            raise ValueError("Missing bands or closing direct gap")
        gaps.append(e[n] - e[n - 1])
        for a in range(2):
            k1 = k + np.eye(3)[order[a]] / ids.shape[a]
            other = st.blocks[ids[(i + (a == 0)) % len(ids), (j + (a == 1)) % ids.shape[1]]][3]
            s = cross_overlap(st.basis(k), st.basis(k1))
            l = c[:n].reshape(n, -1, len(s))
            r = other[:n].reshape(n, -1, len(s))
            m = np.einsum("isa,ab,jsb->ij", l.conj(), s, r, optimize=True)
            links[a, i, j] = link(m)
            if a == 0:
                strings[i, j] = m
    phase = curvature(links)
    reciprocal = 2 * np.pi * np.linalg.inv(st.cell * ANG).T
    area = np.linalg.norm(np.cross(*reciprocal[order[:2]])) / ids.size
    centres = [spectrum(strings[:, j]).tolist() for j in range(ids.shape[1])]
    extra = {
        "wilson_centres": centres,
        "axes": cfg.get("axes", "xy"),
        "transverse_k": [float(st.blocks[i][0][order[1]]) for i in ids[0]],
    }
    if z2:
        if abs(phase.sum()) > 1.0e-5:
            raise ValueError("Nonzero Chern number on TR plane")
        extra["z2"], extra["gap_centre"] = parity(centres[: ids.shape[1] // 2 + 1])
    return {
        **extra,
        "chern": float(phase.sum() / (2 * np.pi)),
        "flux_rad": phase.tolist(),
        "berry_A2": (phase / area).tolist(),
        "min_gap_eV": float(min(gaps) * EV),
        "max_abs_flux_rad": float(abs(phase).max()),
    }


def fermi(st, grid, mu, folder):
    import pyvista as pv

    if min(grid.shape) < 2 or not np.isfinite(mu):
        raise ValueError("Select a 3D mesh and a finite Fermi level")
    bands = min(len(st.blocks[i][-1]) for i in grid.flat)
    energies = (
        np.array([st.blocks[i][-1][:bands] for i in grid.flat]).reshape(*grid.shape, bands) * EV
    )
    reciprocal = 2 * np.pi * np.linalg.inv(st.cell * ANG).T
    surfaces = []
    for band, en in enumerate(np.moveaxis(energies, -1, 0), 1):
        if not en.min() + 1e-8 < mu < en.max() - 1e-8:
            continue
        vol = pv.ImageData(dimensions=np.array(grid.shape) + 1, spacing=1 / np.array(grid.shape))
        vol["E"] = np.pad(en, [(0, 1)] * 3, mode="wrap").ravel(order="F")
        surface = vol.contour([mu], scalars="E")
        surface.points = (surface.points + st.wf.kpoints[0]) @ reciprocal
        path = folder / f"band-{band}.obj"
        surface.save(path)
        surfaces.append({"band": band, "area_inv_A2": float(surface.area), "mesh": path.name})
    return {"mu_eV": mu, "surfaces": surfaces, "bands": bands}


def run(mode, xyz, cfg, opts, folder, plan, charge, mult):
    if "qvf" in cfg:
        st = States(cfg["qvf"])
        grid = mesh(st, int(cfg["spin"]))
        return (
            topology(st, cfg, grid) if mode == "Berry flux" else fermi(st, grid, cfg["mu"], folder)
        )
    if not cfg["box"]:
        raise ValueError("Supply the crystal cell in angstrom")
    s, r, cell, _, _ = geometry(xyz, options(opts | {"boundary": "XYZ"}))
    rep = triplet(cfg["repeat"])
    if min(rep) < 1:
        raise ValueError("Check repeat counts")
    if mode == "Phonons":
        return phonons(cfg, opts, folder, plan, charge, mult, s, r, cell, rep)
    from ase import Atoms
    from ase.build import surface

    from .generator import build

    a = Atoms(s, positions=r, cell=cell, pbc=True)
    op = cfg["operation"]
    if op == "Surface":
        if int(cfg["layers"]) < 1 or cfg["vacuum"] <= 0 or rep[2] != 1:
            raise ValueError("Specify positive layers and vacuum. Use one repeat along z")
        a = surface(
            a, triplet(cfg["hkl"]), int(cfg["layers"]), vacuum=cfg["vacuum"], periodic=False
        )
    a = a.repeat(rep)
    if op == "Interstitial":
        q = np.array(cfg["position"].split(), float).reshape(3)
        a.append(cfg["element"])
        a.positions[-1] = q @ a.cell.array
    elif op != "Surface":
        i = int(cfg["site"]) - 1
        if not 0 <= i < len(a):
            raise ValueError("Invalid atom index")
        if op == "Vacancy":
            del a[i]
        else:
            a[i].symbol = cfg["element"]
    if not len(a):
        raise ValueError("Empty crystal")
    a.write(folder / "crystal.xyz", format="xyz")
    model = Structure([Atom(x.symbol, x.position.copy()) for x in a], tuple(a.pbc), a.cell.array)
    text = build(model, opts | {"box": "", "boundary": "Structure"}, charge, mult, ranks=plan.ranks)
    (folder / "crystal.inp").write_text(text)
    return {
        "structure": "crystal.xyz",
        "input": "crystal.inp",
        "cell_A": a.cell.array.tolist(),
        "pbc": a.pbc.tolist(),
        "atoms": len(a),
    }
