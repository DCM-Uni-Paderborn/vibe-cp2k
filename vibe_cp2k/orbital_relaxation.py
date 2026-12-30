"""Orbital-optimised molecular active spaces in an isolated PySCF worker."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


def block_solver(mol, bond, sweeps):
    from pyscf import ao2mo, fci
    from rdm_client import dmrg

    class Solver(fci.direct_spin1.FCISolver):
        def kernel(self, h1, h2, norb, nelec, ci0=None, ecore=0, **kw):
            eri = ao2mo.restore(1, h2, norb)
            energy, d, g, err = dmrg(h1, eri, nelec, bond=bond, sweeps=sweeps)
            verify(d, g, nelec, h1, eri, energy)
            self.drift = max(self.drift, err)
            self.converged = True
            return energy + ecore, (d, g)

        def make_rdm1(self, ci, *args, **kwargs):
            return ci[0]

        def make_rdm12(self, ci, *args, **kwargs):
            return ci

        def spin_square(self, ci, norb, nelec, *args, **kwargs):
            s = (nelec[0] - nelec[1]) / 2
            return s * (s + 1), 2 * s + 1

    solver = Solver(mol)
    solver.drift = 0.0
    return solver


def verify(d, g, ne, h, eri, e):
    n = sum(ne)
    occ = np.linalg.eigvalsh(d)
    s = (ne[0] - ne[1]) / 2
    checks = [
        abs(np.trace(d) - n),
        np.abs(d - d.T).max(),
        max(0, -occ.min(), occ.max() - 2),
        abs(n * (4 - n) / 4 - 0.5 * np.einsum("pqqp", g) - s * (s + 1)),
        np.abs(np.einsum("pqrr->pq", g) - (n - 1) * d).max(),
        abs((d * h).sum() + 0.5 * (g * eri).sum() - e),
    ]
    if not np.isfinite(checks).all() or max(checks) > 2.0e-6:
        raise ValueError(f"Inconsistent active-space RDMs or state spin {checks}")


def worker(cfg):
    from pyscf import ao2mo, gto, lib, mcscf, scf
    from pyscf.tools import molden

    lib.num_threads(cfg["threads"])

    def molecule(r):
        return gto.M(
            atom=list(zip(cfg["symbols"], r, strict=True)),
            unit="Angstrom",
            charge=cfg["charge"],
            spin=cfg["mult"] - 1,
            basis=cfg["cas_basis"],
            verbose=0,
        )

    mol = molecule(cfg["xyz"])
    mf = scf.RHF(mol)
    charges = cfg.get("charges", [])
    if charges:
        from pyscf import qmmm

        sites = np.asarray(charges, float)
        if (
            sites.shape != (len(charges), 4)
            or not np.isfinite(sites).all()
            or np.min(np.linalg.norm(sites[:, None, :3] - np.asarray(cfg["xyz"]), axis=2)) < 1.0e-6
        ):
            raise ValueError("Use finite x y z q point charges away from QM nuclei")
        mf = qmmm.mm_charge(mf, sites[:, :3], sites[:, 3], unit="Angstrom")
    mf.conv_tol = 1e-11
    mf.kernel()
    if not mf.converged:
        raise ValueError("Unconverged molecular reference")
    idx = cfg["orbitals"]
    nel = cfg["electrons"]
    if (
        (nel - mol.spin) % 2
        or not mol.spin <= nel <= 2 * len(idx) - mol.spin
        or nel > mol.nelectron
        or min(idx) < 1
        or max(idx) > mf.mo_coeff.shape[1]
    ):
        raise ValueError("Check CAS spin, active electrons and one-based orbitals")
    mc = mcscf.CASSCF(mf, len(idx), nel)
    mc.conv_tol = 1.0e-10
    mc.conv_tol_grad = 2.0e-6
    mc.max_cycle_macro = 100
    mc.canonicalization = False
    s = mol.spin / 2
    if cfg["cas_solver"] == "block2 DMRG":
        mc.fcisolver = block_solver(mol, cfg["bond_dimension"], cfg["sweeps"])
    else:
        mc.fix_spin_(shift=1.0, ss=s * (s + 1))
        mc.fcisolver.conv_tol = 1e-12
    mo = mc.sort_mo(idx)
    if cfg.get("previous"):
        with np.load(cfg["previous"], allow_pickle=False) as z:
            prev = molecule(z["xyz"])
            if z["mo"].shape != mo.shape:
                raise ValueError("Changed active-space dimension")
            mo = mcscf.project_init_guess(mc, z["mo"], prev_mol=prev)
    mc.mc2step(mo)
    if not mc.converged:
        raise ValueError("CASSCF did not converge")
    d, g = mc.fcisolver.make_rdm12(mc.ci, mc.ncas, mc.nelecas)
    h, core = mc.get_h1eff()
    eri = ao2mo.restore(1, mc.get_h2eff(), mc.ncas)
    verify(d, g, mc.nelecas, h, eri, mc.e_tot - core)
    grad = mc.nuc_grad_method().kernel()
    environment = {}
    if charges:
        derivative = mf.nuc_grad_method()
        mm = derivative.grad_nuc_mm() + derivative.grad_hcore_mm(mc.make_rdm1())
        if not np.allclose(grad.sum(0) + mm.sum(0), 0, atol=1.0e-6, rtol=0):
            raise ValueError("Embedded forces violate translation invariance")
        environment = {"sites_A_e": charges, "site_gradient_Ha_bohr": mm.tolist()}
    occ, u = np.linalg.eigh(d)
    sl = slice(mc.ncore, mc.ncore + mc.ncas)
    natural = mc.mo_coeff.copy()
    natural[:, sl] = natural[:, sl] @ u[:, ::-1]
    occupancy = np.zeros(natural.shape[1])
    occupancy[: mc.ncore] = 2
    occupancy[sl] = occ[::-1]
    molden.from_mo(mol, "natural.molden", natural, occ=occupancy)
    np.savez(
        "casscf.npz",
        mo=mc.mo_coeff,
        xyz=cfg["xyz"],
        rdm1=d,
        rdm2=g,
        h1=h,
        eri=eri,
        core_Ha=core,
        gradient=grad,
    )
    return {
        **environment,
        "method": "Molecular CASSCF",
        "solver": cfg["cas_solver"],
        "basis": cfg["cas_basis"],
        "energy_Ha": float(mc.e_tot),
        "gradient_Ha_bohr": grad.tolist(),
        "occupations": occ[::-1].tolist(),
        "spin_square": s * (s + 1),
        "max_sweep_drift_Ha": getattr(mc.fcisolver, "drift", None),
    }


def run(symbols, r, cfg, folder, charge, mult, previous=None):
    from .active import WORKER
    from .generator import indices

    options = {
        k: cfg[k] for k in ("cas_basis", "cas_solver", "electrons", "bond_dimension", "sweeps")
    }
    for k in ("electrons", "bond_dimension", "sweeps"):
        if int(options[k]) != options[k] or options[k] < 1:
            raise ValueError(f"Check {k}")
        options[k] = int(options[k])
    if options["cas_solver"] not in ("FCI", "block2 DMRG"):
        raise ValueError("Unknown variational solver")
    options.update(
        charges=[
            list(map(float, row.split()))
            for row in cfg.get("cas_charges", "").splitlines()
            if row.strip()
        ],
        xyz=np.asarray(r).tolist(),
        orbitals=indices(cfg["indices"], 100000),
        symbols=list(symbols),
        charge=charge,
        mult=mult,
        threads=max(1, int(os.environ.get("OMP_NUM_THREADS", "1"))),
        previous=str(previous) if previous else None,
    )
    if not options["orbitals"]:
        raise ValueError("Choose active orbitals")
    with (folder / "solver.log").open("w") as log:
        proc = subprocess.run(
            [WORKER, "-IB", Path(__file__).absolute()],
            cwd=folder,
            input=json.dumps(options),
            check=False,
            text=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    if proc.returncode:
        raise ValueError("Molecular solver failed. " + (folder / "solver.log").read_text()[-360:])
    return json.loads((folder / "state.json").read_text())


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    result = worker(json.load(sys.stdin))
    Path("state.json").write_text(json.dumps(result, allow_nan=False))
