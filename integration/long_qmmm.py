"""Run or audit three QM/MM segments of 35 ps each, or 5 fs each with --smoke."""

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from vibe_cp2k.mdstats import audit_energy
from vibe_cp2k.xmol import XMOLSource

STEPS = 70000
RESTART = "calculation-1.restart"
INPUT = "calculation.inp"


def run(folders, executable, *, smoke=False):
    if any(p.exists() for p in folders[1:]) or any(p.name != INPUT for p in folders[0].iterdir()):
        raise ValueError("Run in a fresh input directory with two unused continuation paths")
    reference((folders[0] / INPUT).read_text(), smoke=smoke)
    previous = None
    for folder in folders:
        if previous:
            folder.mkdir()
            shutil.copyfile(previous / RESTART, folder / INPUT)
            shutil.copyfile(
                previous / "calculation-RESTART.wfn", folder / "calculation-RESTART.wfn"
            )
        subprocess.run([executable, "-i", INPUT, "-o", "calculation.out"], cwd=folder, check=True)
        check_log(folder, 10 if smoke else STEPS)
        previous = folder


def check_log(folder, steps):
    converged = coupled = ended = 0
    with (folder / "calculation.out").open() as stream:
        for line in stream:
            if "SCF run NOT converged" in line or "[ABORT]" in line:
                raise ValueError(f"{folder}: failed CP2K calculation")
            if "SCF run converged in" in line:
                converged += 1
            if "QM/MM Electrostatic energy:" in line:
                energy = float(line.split()[-1])
                if not np.isfinite(energy):
                    raise ValueError(f"{folder}: invalid embedding energy")
                coupled += int(energy != 0)
            ended += int("PROGRAM ENDED AT" in line)
    if ended != 1 or converged != steps + 1 or coupled != steps + 1:
        raise ValueError(f"{folder}: incomplete SCF or electrostatic embedding history")


def water_distances(coords, lattice, *, periodic=True):
    """Use minimum images only for the periodic reference."""
    side = 15.6404 if periodic else 96.0
    if not np.allclose(lattice, np.eye(3) * side, rtol=0, atol=1e-5):
        raise ValueError("Unexpected solvent cell")
    delta = coords[:, 1:3, None, :] - coords[:, None, :378:3, :]
    if periodic:
        delta -= side * np.rint(delta / side)
    distances = np.linalg.norm(delta, axis=-1)
    bonded = distances[:, :, 0]
    contact = distances[:, :, 1:]
    if not (bonded.min() > 0.55 and bonded.max() < 1.32 and contact.min() > 1):
        raise ValueError("Unexpected QM water dissociation or short QM H–MM O contact")
    return float(bonded.max()), float(contact.min())


def check_frames(folder, first, last, *, periodic, stride=100):
    source = XMOLSource(
        folder / "calculation-pos-1.xyz",
        cell=str(folder / "calculation-1.cell"),
        velocities=folder / "calculation-vel-1.xyz",
        forces=folder / "calculation-frc-1.xyz",
    )
    if list(source.symbols) != ["O", "H", "H"] * 126 + ["Na", "Cl"]:
        raise ValueError(f"{folder}: unexpected atom order")
    expected = range(first, last + 1, stride)
    if source.n != len(expected):
        raise ValueError(f"{folder}: incomplete XYZ history")
    for actual, step in zip(source.scalars("step"), expected, strict=True):
        if actual != step:
            raise ValueError(f"{folder}: expected step {step}, got {actual}")
    index = 0
    longest, closest = 0, np.inf
    for batch in source.batches(source.members, 0, source.n, 16):
        bond, contact = water_distances(batch["coords"], batch["lattice"], periodic=periodic)
        longest, closest = max(bond, longest), min(contact, closest)
        for t in batch["times"]:
            if abs(t - expected[index] * 0.5) > 0.00051:
                raise ValueError(f"{folder}: unexpected frame time")
            index += 1
    return index, longest, closest


def reference(deck, *, smoke=False):
    settings = {
        "DFTB": ("SELF_CONSISTENT T", "ECOUPL GAUSS"),
        "GPW": (
            "&XC_FUNCTIONAL PBE",
            "CUTOFF 300",
            "NGRIDS 2",
            "CENTER_GRID T",
            "NOCOMPATIBILITY",
            "&PERIODIC",
            "GMAX 1.0",
            "ECOUPL GAUSS",
            "EXTRAPOLATION ASPC",
            "EXTRAPOLATION_ORDER 3",
        ),
        "PM6": (
            "ANALYTICAL_GRADIENTS T",
            "ECOUPL COULOMB",
            "EPSILON [K_e] 42.0921407225",
            "SIGMA [angstrom] 1.77529387564",
        ),
    }
    methods = re.findall(r"(?im)^\s*&QS\s+METHOD\s+(\S+)", deck)
    if len(methods) != 1 or methods[0].upper() not in settings:
        raise ValueError("Expected one DFTB, PM6 or GPW reference")
    model = methods[0].upper()
    for setting in (
        "METHOD QMMM",
        "ENSEMBLE NVT",
        "TYPE CSVR",
        "TEMPERATURE [K] 300",
        "MM_INDEX 1",
        "MM_INDEX 2 3",
        "TIMESTEP [fs] 0.5",
        f"STEPS {10 if smoke else STEPS}",
        "EPS_SCF 1e-08" if model == "GPW" else "EPS_SCF 1e-07",
        *settings[model],
    ):
        if not re.search(rf"(?im)^\s*{re.escape(setting)}\s*$", deck):
            raise ValueError(f"Missing reference setting {setting}")
    return model


def check(folders, *, smoke=False):
    steps, stride = (10, 5) if smoke else (STEPS, 100)
    if len(folders) != 3:
        raise ValueError("Supply the three consecutive segments")
    deck = (folders[0] / INPUT).read_text()
    model = reference(deck, smoke=smoke)
    subsystem = deck.partition("&SUBSYS")[2].partition("&END CELL")[0]
    boundary = re.findall(r"(?m)^\s*PERIODIC\s+(XYZ|NONE)\s*$", subsystem)
    if boundary not in (["XYZ"], ["NONE"]):
        raise ValueError("Missing or unsupported reference boundary")
    periodic = boundary == ["XYZ"]
    if not periodic and (model != "PM6" or "EWALD_TYPE NONE" not in deck):
        raise ValueError("Unexpected isolated reference model")
    result = audit_energy(
        [p / "calculation-1.ener" for p in folders],
        0 if smoke else 5000.0,
        minimum_ps=None if smoke else 100,
    )
    if (
        result["first_step"] != 0
        or result["last_step"] != 3 * steps
        or result["stride"] != 1
        or result["sample_interval_fs"] != 0.5
        or (not smoke and abs(result["temperature_mean_K"] - 300) > 5)
        or (not smoke and abs(result["conserved_drift_Ha_per_ps"]) > 1e-4)
    ):
        raise ValueError(f"Reference step, time, temperature or drift outside tolerance: {result}")
    frames = 0
    longest, closest = 0, np.inf
    for i, folder in enumerate(folders):
        if i and (folders[i - 1] / RESTART).read_bytes() != (folder / INPUT).read_bytes():
            raise ValueError(f"{folder}: input differs from preceding restart")
        last = steps * (i + 1)
        if not re.search(rf"(?m)^\s*STEP_START_VAL\s+{last}\s*$", (folder / RESTART).read_text()):
            raise ValueError(f"{folder}: wrong checkpoint step")
        check_log(folder, steps)
        size, bond, contact = check_frames(
            folder, i * steps + (stride if i else 0), last, periodic=periodic, stride=stride
        )
        frames += size
        longest, closest = max(longest, bond), min(closest, contact)
    return dict(
        result,
        model=model,
        periodic=periodic,
        frames=frames,
        scf_evaluations=3 * (steps + 1),
        protocol="smoke" if smoke else "100 ps production",
        max_qm_oh_A=longest,
        min_qm_h_mm_o_A=closest,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs=3)
    parser.add_argument("--run", type=Path, help="CP2K binary. Omit for read-only validation")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Test restarts without long-run thermal and drift criteria",
    )
    args = parser.parse_args()
    if args.run:
        run(args.folders, args.run.resolve(strict=True), smoke=args.smoke)
    print(json.dumps(check(args.folders, smoke=args.smoke), indent=2, allow_nan=False))
