"""Weighted CI and state-averaged MPS socket client. Run inside the selected solver environment."""

import importlib
import json
import sys
import tempfile
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np


def averaged(states, transition, weights, eri, h, ne, args, sab, extra):
    import embedding as api

    n = eri.shape[-1]
    count = comb(n, ne[0]) * comb(n, ne[1])
    energy, d, g, spin, residual = map(np.asarray, zip(*states, strict=True))

    def check(e, d1, d2, s, r):
        state = api.Solution(
            float(e), d1, d2, count, float(s), float(r), tuple(d1) if args.uhf else (d1 / 2, d1 / 2)
        )
        if args.uhf:
            api.check_unrestricted(state, h, eri, ne, args)
        else:
            api.validate(state, h, eri, ne, args, "Multistate")
        return state

    for row in states:
        check(*row)
    if not np.isfinite(energy).all() or len(weights) != len(states):
        raise ValueError("Incomplete state manifold")
    avg = check(*(np.tensordot(weights, z, axes=1) for z in [energy, d, g, spin]), max(residual))
    if args.uhf:
        extra["overlap_ab"] = sab
    if transition is not None:
        t = np.stack([transition(i, j) for i, j in combinations(range(len(states)), 2)])
        if not np.isfinite(t).all() or not np.allclose(t.trace(axis1=-2, axis2=-1), 0, atol=1.0e-8):
            raise ValueError("Nonorthogonal transition or nonfinite matrix")
        np.savez_compressed(
            "roots.npz",
            density=d if args.uhf else d[:, None],
            transition=t,
            energies=energy,
            source=args.backend,
        )
    extra.update(
        root_energies=energy,
        root_residuals=residual,
        root_spin_square=spin,
        root_weights=weights,
        averaged_roots=np.count_nonzero(weights),
    )
    print("Active roots (Ha)", energy, "weights", weights, flush=True)
    return avg, extra


def pyscf(h, v, ne, args, sab, weights, save):
    from embedding import unrestricted_state
    from pyscf.fci import direct_spin0, direct_uhf

    n = v.shape[-1]
    f = direct_uhf.FCI() if args.uhf else direct_spin0.FCI()
    e, vec = f.kernel(
        h, v, n, ne, nroots=len(weights), tol=1.0e-13, max_cycle=250, davidson_only=not args.uhf
    )
    if not np.all(f.converged):
        raise ValueError("FCI roots not converged")
    eff = f.absorb_h1e(h, v, n, ne, 0.5)
    states = []
    for val, c in zip(e, vec, strict=True):
        if c.ravel()[abs(c).argmax()] < 0:
            c *= -1
        if args.uhf:
            d, g, spin = unrestricted_state(f, c, n, ne, sab)
        else:
            d, g = f.make_rdm12(c, n, ne)
            spin = f.spin_square(c, n, ne)[0]
        states.append((val, d, g, spin, np.linalg.norm(f.contract_2e(eff, c, n, ne) - val * c)))

    def pair(i, j):
        a, b = f.trans_rdm1s(vec[i], vec[j], n, ne)
        return np.stack((a, b)) if args.uhf else (a + b)[None]

    return averaged(states, pair if save else None, weights, v, h, ne, args, sab, {})


def vibe(h, v, ne, args, sab, weights, save):
    import vibe_ci as ci
    from embedding import spin_square
    from scipy.sparse.linalg import LinearOperator, eigsh

    n = v.shape[-1]
    a, b = [ci.spin_excitations(n, k) for k in ne]
    na, nb = a.shape[1], b.shape[1]

    def excitations(x):
        mat = x.reshape(na, nb)
        return np.stack(
            [(a @ mat).reshape(n, n, na, nb), (b @ mat.T).reshape(n, n, nb, na).swapaxes(2, 3)]
        )

    if not args.uhf:
        g = ci.physicists(v)
        action = ci.prepare_sigma(v, g, ne)
        answer = ci.casci(
            h,
            g,
            sum(ne),
            n,
            ms2=0,
            nroots=args.search_roots,
            backend="cpp",
            residual_tol=min(1.0e-11, args.residual_tol),
        )

        def mv(x):
            return action(x, h)

        vec = answer.ci_coeffs_all.T
        energies = answer.e_totals
    else:
        if n > 31:
            raise ValueError(
                "Separate spin orbitals require at most 31 spatial orbitals in vibe-qc"
            )
        action = ci.prepare_sigma(v[0], ci.physicists(v[0]), ne)
        # Add normal ordered same-spin and mixed corrections to the
        # shared-orbital Hamiltonian action in the vibe-qc determinant order.
        cross = v[1] - v[0]
        same = (v[2] - v[0]) / 2
        one = h[1] - h[0] - np.einsum("prrq->pq", same)

        def mv(x):
            alpha, beta = excitations(x)
            db = np.einsum("pqij,ijab->pqab", same, beta, optimize=True)
            db += np.einsum("ijpq,ijab->pqab", cross, alpha, optimize=True)
            db += one[:, :, None, None] * x.reshape(na, nb)
            return action(x, h[0]) + (b.T @ db.transpose(1, 0, 3, 2).reshape(-1, na)).T.ravel()

        dim = na * nb
        if len(weights) > dim:
            raise ValueError("Too many spin roots")
        if dim <= 2 * len(weights) + 1:
            energies, vec = np.linalg.eigh(np.stack([mv(x) for x in np.eye(dim)]))
        else:
            op = LinearOperator((dim, dim), matvec=mv, dtype=float)
            energies, vec = eigsh(
                op,
                k=len(weights),
                which="SA",
                tol=1.0e-13,
                v0=np.random.default_rng(42).standard_normal(dim),
            )
        vec = vec.T
    states = []
    roots = []
    for idx, (val, c) in enumerate(zip(energies, vec, strict=True)):
        c = np.array(c, order="C", copy=True)
        if c[abs(c).argmax()] < 0:
            c *= -1
        if args.uhf:
            d, g = ci.spin_densities(c, a, b, n)
            spin = spin_square(g[1], ne, sab)
        else:
            d, g, spin = ci.densities(c, answer.determinants, n, sum(ne))
            if abs(spin) > args.spin_tol:
                continue
        states.append((val, d, g, spin, np.linalg.norm(mv(c) - val * c)))
        roots.append((idx, c))
        if len(states) == len(weights):
            break
    if len(roots) != len(weights):
        raise ValueError("Increase the singlet search space to include all requested roots")

    def pair(i, j):
        t = np.einsum("spqab,ab->sqp", excitations(roots[j][1]), roots[i][1].reshape(na, nb))
        return t if args.uhf else t.sum(axis=0, keepdims=True)

    return averaged(
        states,
        pair if save else None,
        weights,
        v,
        h,
        ne,
        args,
        sab,
        {"root_indices": [x[0] for x in roots]},
    )


def restore(folder, path, sector):
    from zipfile import ZipFile

    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("state.json"))
        files = manifest["files"]
        required = {"CP2K-mps_info.bin", "F.MMPS.CP2K.-1"}
        required.update(f"F.MMPS-WFN.CP2K.{i}" for i in range(sector[-1]))
        if manifest["sector"] != sector or not required.issubset(files):
            raise ValueError("Incompatible or incomplete multistate MPS checkpoint")
        for name in files:
            if name != Path(name).name or name in (".", ".."):
                raise ValueError("Invalid MPS checkpoint member")
            archive.extract(name, folder)


def dmrg(h, v, ne, args, sab, weights, save, warm):
    from importlib.metadata import version

    from embedding import spin_square
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes

    cp = importlib.import_module("client-dmrg")
    n = v.shape[-1]
    if n < 3:
        raise ValueError("Use at least three orbitals for block2")
    nr = len(weights)
    if nr > comb(n, ne[0]) * comb(n, ne[1]) - (
        comb(n, ne[0] + 1) * comb(n, ne[1] - 1) if not args.uhf else 0
    ):
        raise ValueError("Requested more DMRG roots than available")
    if args.uhf and args.symmetry == "su2":
        raise ValueError("For multiple open-shell roots use SZ or Auto")
    mode = "SZ" if args.uhf else "SU2"
    sector = [version("block2"), mode, n, *ne, nr]
    with tempfile.TemporaryDirectory(dir=".") as scratch:
        driver = DMRGDriver(scratch=scratch, n_threads=args.threads, symm_type=SymmetryTypes[mode])
        try:
            driver.initialize_system(n_sites=n, n_elec=sum(ne), spin=ne[0] - ne[1])
            one, two = (tuple(h.copy()), tuple(v.copy())) if args.uhf else (h.copy(), v.copy())
            mpo = driver.get_qc_mpo(one, two, iprint=0)
            if args.restart:
                restore(Path(scratch), args.restart, sector)
                ket = driver.load_mps("CP2K", nroots=nr)
                ket = driver.adjust_mps(ket, dot=2)[0]
            else:
                ket = driver.get_random_mps(
                    tag="CP2K", bond_dim=warm[0][0] if warm else args.bond_dimension, nroots=nr
                )
            # If only the ground-state density is sent, retain the excited roots
            # in the renormalized basis with equal internal optimization weights.
            ket.weights = type(ket.weights)(
                list(weights if np.all(weights > 0) else np.ones(nr) / nr)
            )
            stages = warm + [[args.bond_dimension, args.sweeps]]
            bonds = [bond for bond, sweeps in stages for _ in range(sweeps)]
            driver.dmrg(
                mpo,
                ket,
                n_sweeps=len(bonds),
                bond_dims=bonds,
                thrds=[1.0e-16],
                noises=[1.0e-5, 1.0e-6, 0],
                twosite_to_onesite=len(bonds) - 2,
                tol=0.0,
                iprint=0,
            )
            _, discard, energies = driver.get_dmrg_results()
            drift = abs(energies[-1] - energies[-2])
            loss = float(discard[-3])
            if (
                not np.isfinite(energies).all()
                or not np.isfinite(loss)
                or max(drift) > args.energy_tol
                or (args.max_discarded_weight is not None and loss > args.max_discarded_weight)
            ):
                raise ValueError(
                    f"Unconverged DMRG manifold, drift {max(drift):g}, discarded {loss:g}"
                )
            driver.align_mps_center(ket, 0)
            roots = [driver.split_mps(ket, i, f"STATE{i}") for i in range(nr)]
            states = []
            for i, psi in enumerate(roots):
                if args.uhf:
                    d, g = cp.spin_densities(driver, psi)
                    cp.check_contractions(d, g, ne)
                    spin = spin_square(g[1], ne, sab)
                else:
                    d = np.array(driver.get_1pdm(psi))
                    g = np.array(driver.get_2pdm(psi)).transpose(0, 3, 1, 2)
                    spin = sum(ne) * (4 - sum(ne)) / 4 - 0.5 * np.einsum("pqqp", g)
                states.append((energies[-1, i], d, g, spin, drift[i]))

            def pair(i, j):
                t = np.array(driver.get_trans_1pdm(roots[i], roots[j]))
                return t.swapaxes(-1, -2) if args.uhf else t.T[None]

            extra = {
                "symmetry": mode,
                "bond_dimension": args.bond_dimension,
                "sweep_energies": energies,
                "residual_kind": "sweep_energy_change",
                "discarded_weight": loss,
                "restarted": bool(args.restart),
            }
            result = averaged(states, pair if save else None, weights, v, h, ne, args, sab, extra)
            if args.checkpoint:
                folder = Path(scratch) / "snapshot"
                folder.mkdir()
                ket.info.save_data(str(folder / "CP2K-mps_info.bin"))
                ket.info.copy_mutable(str(folder))
                ket.copy_data(str(folder))
                cp.save_mps(folder, args.checkpoint, sector)
                args.restart = args.checkpoint
            return result
        finally:
            driver.finalize()


def main():
    directory, kind, config = sys.argv[1:4]
    sys.path.insert(0, directory)
    client = importlib.import_module("client-" + kind)
    args = client.parse_args(sys.argv[4:])
    cfg = json.loads(config)
    n = cfg["roots"]
    w = np.asarray(
        cfg.get("weights", np.ones(n) / n if cfg.get("average") else np.eye(1, n)[0]), float
    )
    if (
        n < 2
        or w.shape != (n,)
        or not np.isfinite(w).all()
        or min(w) < 0
        or not np.isclose(sum(w), 1.0, atol=1.0e-12, rtol=0)
    ):
        raise ValueError("Invalid root weights")

    def prepare(v, ne, args, sab=None):
        def solve(h):
            data = h, v, ne, args, sab, w, cfg.get("transitions")
            if kind == "dmrg":
                return dmrg(*data, cfg.get("schedule", []))
            return (vibe if args.backend == "vibe" else pyscf)(*data)

        return solve

    client.connect(args, prepare)


if __name__ == "__main__":
    main()
