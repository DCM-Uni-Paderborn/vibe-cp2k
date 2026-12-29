"""Molecular PBE single points and cross-engine QVF state matching."""

import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def compare(first, second, folder, n):
    from .overlap import cross_overlap
    from .populations import States, fields

    a, b = States(first), States(second)
    shift = a.align(b)
    if a.cell is not None or len(a.blocks) != len(b.blocks):
        raise ValueError("Choose molecular QVFs with matching spin channels")
    left = a.basis(None)
    right = b.basis(None)
    right.centers -= shift
    metric = cross_overlap(left, right)
    result = []
    for (_, _, spin, x, o, e), (_, _, _, y, p, f) in zip(a.blocks, b.blocks, strict=True):
        proj = abs(x.conj() @ metric @ y.T) ** 2
        if not np.isfinite(proj).all() or proj.max() > 1.002:
            raise ValueError("Check QVF orbital normalisation")
        idx, jdx = linear_sum_assignment(-proj)
        result.append(
            {
                "spin": spin,
                "first": (idx + 1).tolist(),
                "second": (jdx + 1).tolist(),
                "overlap_squared": proj[idx, jdx].tolist(),
                "first_electrons": float(sum(o)),
                "second_electrons": float(sum(p)),
            }
        )
    return {"orbitals": result, "density": fields(a, folder, n, other=b)}


def orca_input(symbols, pos, basis, charge, mult):
    if not re.fullmatch(r"[a-zA-Z0-9+()*.-]+", basis):
        raise ValueError("Choose a single basis name")
    lines = [f"! PBE {basis} TightSCF EnGrad", f"* xyz {int(charge)} {int(mult)}"]
    lines.extend(s + " " + " ".join(map(str, x)) for s, x in zip(symbols, pos, strict=True))
    return "\n".join([*lines, "*", ""])


def orca(folder, existing, symbols, positions, basis, charge):
    n = len(symbols)
    from vibeviewer.converters import convert_to_qvf

    from .core import SYMBOL_TO_Z
    from .populations import ANG

    out = existing or folder / "molecule.out"
    if not existing:
        engine = Path(os.environ.get("ORCA_EXECUTABLE", ""))
        if not engine.is_absolute() or not engine.is_file():
            raise ValueError("Set ORCA_EXECUTABLE or choose a completed ORCA output")
        with out.open("w") as log:
            subprocess.run([engine, "molecule.inp"], cwd=folder, stdout=log, check=True)
        subprocess.run(
            [engine.with_name("orca_2json"), "molecule.gbw", "-json"], cwd=folder, check=True
        )
    text = out.read_text(errors="replace")
    if "ORCA TERMINATED NORMALLY" not in text or "SCF NOT CONVERGED" in text:
        raise ValueError("Incomplete ORCA job")
    if existing and not (
        re.search(r"Exchange Functional\s+Exchange\s+\.+\s+PBE\b", text)
        and re.search(r"Correlation Functional\s+Correlation\s+\.+\s+PBE\b", text)
        and re.search(r"Total Charge\s+Charge\s+\.+\s+" + str(int(charge)) + r"\b", text)
        and re.search(r"Multiplicity\s+Mult\s+\.+\s+1\b", text)
        and re.search("basis: " + re.escape(basis) + r"\s", text, re.IGNORECASE)
    ):
        raise ValueError("Check existing ORCA functional, basis, charge and singlet multiplicity")
    coords = np.array(
        [
            line.split()
            for line in out.with_suffix(".engrad").read_text().splitlines()
            if not line.startswith("#") and len(line.split()) == 4
        ],
        float,
    )
    if coords.shape != (n, 4) or not np.array_equal(
        coords[:, 0], [SYMBOL_TO_Z[s] for s in symbols]
    ):
        raise ValueError("Check atom order in ORCA gradient")
    delta = coords[:, 1:] * ANG - positions
    if not np.allclose(delta, delta[0], rtol=0, atol=5e-5):
        raise ValueError("ORCA forces refer to a different geometry")
    data = [
        float(line)
        for line in out.with_suffix(".engrad").read_text().splitlines()
        if line.strip() and not line.startswith("#") and len(line.split()) == 1
    ]
    if len(data) != 2 + 3 * n or data[0] != n or not np.isfinite(data).all():
        raise ValueError("Check ORCA gradients")
    energies = re.findall(r"FINAL SINGLE POINT ENERGY\s+(\S+)", text)
    if len(energies) != 1 or abs(float(energies[0]) - data[1]) > 1e-7:
        raise ValueError("Expected matching ORCA output and gradient")
    (folder / "calculation.qvf").write_bytes(convert_to_qvf(out, format_name="orca").getvalue())
    return data[1], -np.array(data[2:]).reshape(n, 3)


def single_process(env):
    """The standalone vibe-qc child is outside CP2K's Slurm step."""
    out = env.copy()
    for key in ("SLURM_PROCID", "SLURM_LOCALID", "SLURM_STEP_ID", "SLURM_STEP_NUM_TASKS"):
        out.pop(key, None)
    return out


def molecular():
    from ase import Atoms
    from ase.units import Bohr, Hartree
    from vibeqc.ase import VibeQC

    cfg = json.loads(Path("molecule.json").read_text())
    a = Atoms(cfg.pop("symbols"), positions=cfg.pop("positions"))
    a.calc = VibeQC(**cfg)
    f = a.get_forces()
    e = a.get_potential_energy()
    np.savez("forces.npz", energy=e / Hartree, forces=f * Bohr / Hartree)


def run(mode, xyz, cfg, opts, folder, plan, charge, mult):
    if mode == "Compare orbitals":
        return compare(cfg["qvf"], cfg["other"], folder, int(cfg["grid"]))
    from vibeviewer.input_generator import generate_input

    from .active import QC
    from .core import Structure
    from .generator import build
    from .learning import point

    if mult != 1:
        raise ValueError("Choose a restricted singlet for the common PBE calculation")
    symbols = [a.symbol for a in xyz.atoms]
    r = np.array([a.position for a in xyz.atoms])
    basis = cfg["basis"]
    text = orca_input(symbols, r, basis, charge, mult)
    atoms = [{"symbol": s, "position": x.tolist()} for s, x in zip(symbols, r, strict=True)]
    q = folder / "vibe-qc"
    o = folder / "orca"
    q.mkdir()
    o.mkdir()
    (o / "molecule.inp").write_text(text)
    (q / "molecule.py").write_text(
        generate_input(
            atoms,
            basis=basis,
            method="rks",
            functional="PBE",
            charge=charge,
            multiplicity=mult,
            output="calculation",
        )
    )
    config = {
        "basis": basis,
        "functional": "PBE",
        "charge": charge,
        "multiplicity": mult,
        "symbols": symbols,
        "positions": r.tolist(),
    }
    (q / "molecule.json").write_text(json.dumps(config))
    settings = {
        "boundary": "NONE",
        "run": "ENERGY_FORCE",
        "electronic": "GAPW",
        "ae_basis": cfg["cp_basis"],
        "xc": "PBE",
        "cutoff": opts.get("cutoff", 400),
        "wavefunction": "All available",
    }
    if cfg["engines"] == "Prepare inputs":
        (folder / "calculation.inp").write_text(
            build(xyz, settings, charge, mult, ranks=plan.ranks)
        )
        return {"inputs": ["calculation.inp", "vibe-qc/molecule.py", "orca/molecule.inp"]}
    ref = folder / "cp2k"
    energy, force = point(ref, Structure(xyz.atoms), settings, plan, charge, mult, True)
    result = {
        "CP2K": {
            "energy_Ha": energy,
            "forces_Ha_bohr": force.tolist(),
            "basis": settings["ae_basis"],
        }
    }

    def record(label, wd, e, f):
        if not np.isfinite(e) or not np.isfinite(f).all() or f.shape != force.shape:
            raise ValueError("Invalid engine result")
        paths = list(wd.rglob("*.qvf"))
        if len(paths) != 1:
            raise ValueError("Expected one molecular QVF")
        data = compare(ref / "calculation.qvf", paths[0], wd, int(cfg["grid"]))
        result[label] = data | {
            "basis": basis,
            "energy_Ha": e,
            "delta_Ha": e - energy,
            "forces_Ha_bohr": f.tolist(),
            "force_rms_Ha_bohr": float(np.sqrt(np.mean((f - force) ** 2))),
        }

    if cfg["engines"] != "CP2K and ORCA":
        with (q / "molecule.log").open("w") as log:
            for script in ("molecule.py", Path(__file__).resolve()):
                subprocess.run(
                    [QC, "-IB", script],
                    cwd=q,
                    env=single_process(os.environ),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        with np.load(q / "forces.npz", allow_pickle=False) as data:
            record("vibe-qc", q, float(data["energy"]), data["forces"])
    if cfg["engines"] != "CP2K and vibe-qc":
        record("ORCA", o, *orca(o, cfg["orca"], symbols, r, basis, charge))
    return result


if __name__ == "__main__":
    molecular()
