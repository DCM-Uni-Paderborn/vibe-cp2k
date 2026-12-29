"""PySCF subsystem in the CP2K FDE grid potential. Launched by CP2K in an isolated job."""

import json
from pathlib import Path

import numpy as np


def blocks(path, chunk=8192):
    from itertools import islice

    with open(path) as f:
        n = int(f.readline())
        if n < 1:
            raise ValueError("Empty embedding grid")
        for start in range(0, n, chunk):
            lines = list(islice(f, min(chunk, n - start)))
            a = np.array([row.split() for row in lines], float)
            if (
                a.shape != (min(chunk, n - start), 5)
                or not np.isfinite(a).all()
                or (a[:, 3] <= 0).any()
            ):
                raise ValueError("Invalid CP2K integration grid")
            yield a
        if f.read().strip():
            raise ValueError("Trailing integration data")


def main():
    from pyscf import dft, gto, scf

    job = json.loads(Path("subsystem.json").read_text())
    mol = gto.M(
        atom=job["atoms"],
        unit="Angstrom",
        charge=job["charge"],
        spin=job["spin"],
        basis=job["basis"],
        verbose=0,
    )
    if job["solver"] == "HF":
        mf = scf.UHF(mol) if mol.spin else scf.RHF(mol)
    elif job["solver"] == "PBE":
        mf = dft.UKS(mol) if mol.spin else dft.RKS(mol)
        mf.xc = "pbe"
    else:
        raise ValueError("Choose PBE or HF")
    potential = np.zeros((mol.nao, mol.nao))
    for g in blocks("EMBPOT"):
        ao = mol.eval_gto("GTOval_sph", g[:, :3].copy())
        potential += ao.T @ ((g[:, 3] * g[:, 4])[:, None] * ao)
    core = mf.get_hcore() + potential
    mf.get_hcore = lambda *args: core
    energy = mf.kernel()
    if not mf.converged:
        raise ValueError("Subsystem SCF did not converge")
    dm = np.asarray(mf.make_rdm1())
    if dm.ndim == 3:
        dm = dm.sum(axis=0)
    trace = float(np.trace(dm @ potential))
    integral = 0.0
    with open("EMBRHOA", "x" if not Path("EMBRHOA").exists() else "w") as out:
        with open("EMBPOT") as f:
            out.write(f.readline())
        for g in blocks("EMBPOT"):
            ao = mol.eval_gto("GTOval_sph", g[:, :3].copy())
            rho = np.sum((ao @ dm) * ao, axis=1)
            integral += float(g[:, 3] @ rho)
            np.savetxt(out, rho, fmt="%.15e")
    if (
        not np.isfinite([integral, energy, trace]).all()
        or abs(integral - mol.nelectron) > 0.05 * mol.nelectron
    ):
        raise ValueError("Check grid cutoff and subsystem coordinates inside the cell")
    with open("EMBRES", "w") as out:
        print(energy, trace, mol.energy_nuc(), mol.nelectron, mol.natm, sep="\n", file=out)
        for z, r in zip(mol.atom_charges(), mol.atom_coords(), strict=True):
            print(z, *r, file=out)
    with open("subsystem.jsonl", "a") as out:
        print(
            json.dumps({"energy_Ha": energy, "embedding_Ha": trace, "grid_electrons": integral}),
            file=out,
        )


if __name__ == "__main__":
    main()
