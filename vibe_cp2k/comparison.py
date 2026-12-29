"""Molecular HF and DFT single points and cross-engine QVF state matching."""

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
        if abs(sum(o) - sum(p)) > 1.0e-4:
            raise ValueError("Compare the same electrons and spin channels")
        idx, jdx = linear_sum_assignment(-proj)
        result.append(
            {
                "spin": spin,
                "energy_delta_eV": (
                    (np.asarray(f)[jdx] - np.asarray(e)[idx]) * 27.211386245981
                ).tolist()
                if e is not None and f is not None
                else None,
                "first": (idx + 1).tolist(),
                "second": (jdx + 1).tolist(),
                "overlap_squared": proj[idx, jdx].tolist(),
                "first_electrons": float(sum(o)),
                "second_electrons": float(sum(p)),
            }
        )
    return {"orbitals": result, "density": fields(a, folder, n, other=b)}


FUNCTIONALS = ("PBE", "BLYP", "PBE0", "B3LYP", "HF")


def cp_basis(basis, requested):
    if requested != "Match":
        return requested
    return "Ahlrichs-" + basis if basis.lower().startswith("def2-") else basis


def orca_input(symbols, pos, basis, charge, mult, functional="PBE"):
    if functional not in FUNCTIONALS:
        raise ValueError("Unsupported comparison model")
    if not re.fullmatch(r"[a-zA-Z0-9+()*.-]+", basis):
        raise ValueError("Choose a single basis name")
    lines = [f"! {functional} {basis} TightSCF EnGrad", f"* xyz {int(charge)} {int(mult)}"]
    lines.extend(s + " " + " ".join(map(str, x)) for s, x in zip(symbols, pos, strict=True))
    return "\n".join([*lines, "*", ""])


def orca(folder, existing, symbols, positions, basis, charge, mult=1, functional="PBE"):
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
    if not (
        re.search(r"Total Charge\s+Charge\s+\.+\s+" + str(int(charge)) + r"\b", text)
        and re.search(r"Multiplicity\s+Mult\s+\.+\s+" + str(int(mult)) + r"\b", text)
    ):
        raise ValueError("Check ORCA charge and multiplicity")
    if existing:
        # Match the echoed single-point command, including hybrid versus pure PBE.
        lines = re.findall(r"(?m)^\s*\|\s*\d+>\s*!\s*([^\n]*)", text)
        labels = " ".join(lines).upper().split()
        if (
            functional not in labels
            or basis.upper() not in labels
            or len(set(labels).intersection(FUNCTIONALS)) != 1
            or re.search(r"(?im)^\s*\|\s*\d+>\s*%(method|basis|cpcm)\b", text)
        ):
            raise ValueError(
                "Check existing ORCA functional and basis. Use unmodified explicit method and basis keywords"
            )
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
    from .core import SYMBOL_TO_Z, Structure
    from .generator import build
    from .learning import point

    functional = cfg["functional"]
    ne = sum(SYMBOL_TO_Z[a.symbol] for a in xyz.atoms) - charge
    if mult < 1 or ne < mult - 1 or ne < 1 or (ne - mult + 1) % 2:
        raise ValueError("Check charge and multiplicity")
    hf = functional == "HF"
    method = ("r" if mult == 1 else "u") + ("hf" if hf else "ks")
    symbols = [a.symbol for a in xyz.atoms]
    r = np.array([a.position for a in xyz.atoms])
    basis = cfg["basis"]
    text = orca_input(symbols, r, basis, charge, mult, functional)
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
            method=method,
            functional="" if hf else functional,
            charge=charge,
            multiplicity=mult,
            output="calculation",
        )
    )
    config = {
        "basis": basis,
        "functional": None if hf else functional,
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
        "ae_basis": cp_basis(basis, cfg["cp_basis"]),
        "ae_file": (opts.get("ae_file") if cfg["cp_basis"] != "Match" else None)
        or (
            "EMSL_BASIS_SETS"
            if cp_basis(basis, cfg["cp_basis"]).lower().startswith("ahlrichs-")
            else "BASIS_SET"
        ),
        "xc": "Custom XC" if hf else functional,
        "xc_block": "&XC_FUNCTIONAL NONE\n&END XC_FUNCTIONAL\n&HF\n FRACTION 1\n&END HF"
        if hf
        else "",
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
            "functional": functional,
            "multiplicity": mult,
            "charge": charge,
            "basis_names_match": settings["ae_basis"].lower() == cp_basis(basis, "Match").lower(),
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
            "functional": functional,
            "multiplicity": mult,
            "charge": charge,
            "energy_Ha": e,
            "delta_forces_Ha_bohr": (f - force).tolist(),
            "delta_Ha": e - energy,
            "delta_mHa": (e - energy) * 1000,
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
        record("ORCA", o, *orca(o, cfg["orca"], symbols, r, basis, charge, mult, functional))
    return result


if __name__ == "__main__":
    molecular()
