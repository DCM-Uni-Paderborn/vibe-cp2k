"""Run or audit three consecutive 35 ps SCC-DFTB/MM segments in explicit solvent."""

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


def run(folders, executable):
    if any(p.exists() for p in folders[1:]) or any(p.name != INPUT for p in folders[0].iterdir()):
        raise ValueError("Run in a fresh input directory with two unused continuation paths")
    previous = None
    for folder in folders:
        if previous:
            folder.mkdir()
            shutil.copyfile(previous / RESTART, folder / INPUT)
            shutil.copyfile(
                previous / "calculation-RESTART.wfn", folder / "calculation-RESTART.wfn"
            )
        subprocess.run([executable, "-i", INPUT, "-o", "calculation.out"], cwd=folder, check=True)
        check_log(folder, STEPS)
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


def check_frames(folder, first, last):
    source = XMOLSource(
        folder / "calculation-pos-1.xyz",
        cell=str(folder / "calculation-1.cell"),
        velocities=folder / "calculation-vel-1.xyz",
        forces=folder / "calculation-frc-1.xyz",
    )
    if list(source.symbols) != ["O", "H", "H"] * 126 + ["Na", "Cl"]:
        raise ValueError(f"{folder}: unexpected atom order")
    expected = range(first, last + 1, 100)
    if source.n != len(expected):
        raise ValueError(f"{folder}: incomplete XYZ history")
    for actual, step in zip(source.scalars("step"), expected, strict=True):
        if actual != step:
            raise ValueError(f"{folder}: expected step {step}, got {actual}")
    index = 0
    for batch in source.batches(source.members, 0, source.n, 16):
        for t in batch["times"]:
            if abs(t - expected[index] * 0.5) > 0.00051:
                raise ValueError(f"{folder}: unexpected frame time")
            index += 1
    return index


def check(folders):
    if len(folders) != 3:
        raise ValueError("Supply the three consecutive segments")
    deck = (folders[0] / INPUT).read_text()
    for setting in (
        "METHOD QMMM",
        "METHOD DFTB",
        "SELF_CONSISTENT T",
        "ECOUPL GAUSS",
        "ENSEMBLE NVT",
    ):
        if not re.search(rf"(?im)^\s*{setting}\s*$", deck):
            raise ValueError(f"Missing reference setting {setting}")
    result = audit_energy([p / "calculation-1.ener" for p in folders], 5000.0, minimum_ps=100)
    if (
        result["first_step"] != 0
        or result["last_step"] != 3 * STEPS
        or result["stride"] != 1
        or result["sample_interval_fs"] != 0.5
        or abs(result["temperature_mean_K"] - 300) > 5
        or abs(result["conserved_drift_Ha_per_ps"]) > 1e-4
    ):
        raise ValueError(f"Reference step, time, temperature or drift outside tolerance: {result}")
    frames = 0
    for i, folder in enumerate(folders):
        if i and (folders[i - 1] / RESTART).read_bytes() != (folder / INPUT).read_bytes():
            raise ValueError(f"{folder}: input differs from preceding restart")
        last = STEPS * (i + 1)
        if not re.search(rf"(?m)^\s*STEP_START_VAL\s+{last}\s*$", (folder / RESTART).read_text()):
            raise ValueError(f"{folder}: wrong checkpoint step")
        check_log(folder, STEPS)
        frames += check_frames(folder, i * STEPS + (100 if i else 0), last)
    return dict(result, frames=frames, scf_evaluations=3 * (STEPS + 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs=3)
    parser.add_argument("--run", type=Path, help="CP2K binary. Omit for read-only validation")
    args = parser.parse_args()
    if args.run:
        run(args.folders, args.run.resolve(strict=True))
    print(json.dumps(check(args.folders), indent=2, allow_nan=False))
