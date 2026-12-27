"""Prepare explicit-solvent FIST and QM/MM references using a local CP2K checkout."""

import argparse
import re
from pathlib import Path

import numpy as np

from vibe_cp2k.core import Atom, Structure
from vibe_cp2k.generator import build

SIDE = 15.6404
DISPLACEMENT = 0.001


def solution(source):
    text = (source / "benchmarks/QS/H2O-128.inp").read_text()
    records = text.split("&COORD", 1)[1].split("&END", 1)[0].strip().splitlines()
    if [row.split()[0] for row in records] != ["O"] * 128 + ["H"] * 256:
        raise ValueError(
            "Expected CP2K H2O-128 with 128 oxygen coordinates followed by 256 hydrogens"
        )
    xyz = np.array([row.split()[1:4] for row in records], float)

    def image(v):
        return v - np.rint(v / SIDE) * SIDE

    oxy = xyz[:128]
    owners = np.linalg.norm(image(xyz[128:, None, :] - oxy[None, :, :]), axis=-1).argmin(axis=1)
    if not np.all(np.bincount(owners, minlength=128) == 2):
        raise ValueError("Cannot assign the benchmark water molecules")
    dist = np.linalg.norm(image(oxy - oxy[0]), axis=-1)
    chloride = np.argmax(dist)
    atoms = []
    for i in np.argsort(dist):
        if i in (0, chloride):
            continue
        atoms.append(Atom("O", oxy[i].copy()))
        for j in np.flatnonzero(owners == i) + 128:
            atoms.append(Atom("H", oxy[i] + image(xyz[j] - oxy[i])))
    atoms.extend([Atom("Na", oxy[0].copy()), Atom("Cl", oxy[chloride].copy())])
    return Structure(atoms, (True,) * 3, np.eye(3) * SIDE)


def prepare(source, dest, *, dftb=False):
    st = solution(source)
    dest.mkdir(parents=True, exist_ok=False)
    common = {"potential": "NaCl · flexible TIP3P", "rcut": 6.5}

    def save(name, **settings):
        folder = dest / name
        folder.mkdir()
        (folder / "calculation.inp").write_text(build(st, common | settings))

    for ens in ("NPT_I", "NVT"):
        save(
            ens,
            method="FIST",
            run="MD",
            ensemble=ens,
            steps=20000,
            dt=0.5,
            stress="ANALYTICAL",
            pressure=1,
            force_history="On",
            vel_history="On",
            md_stride=20,
            temp=300,
        )
    # First water in the sodium solvation shell. No covalent bond is broken.
    qm = {
        "method": "QMMM",
        "qm_atoms": "1-3",
        "qm_box": "7.5 7.5 7.5",
        "coupling": "GAUSS",
        "cutoff": 300,
        "eps": 1e-7,
    }
    if dftb:
        qm["electronic"] = "DFTB"
        save(
            "solvated",
            **qm,
            run="MD",
            ensemble="NVT",
            steps=70000,
            dt=0.5,
            temp=300,
            md_stride=100,
            force_history="On",
            vel_history="On",
            printing="LOW",
        )
    else:
        save("solvated", **qm, run="MD", ensemble="NVT", steps=500, dt=0.5)
    save("equilibrium", **qm, run="ENERGY_FORCE")
    for number in (1, 379):
        xyz = st.atoms[number - 1].position
        x = xyz[0]
        for direction in (-1, 1):
            xyz[0] = x + direction * DISPLACEMENT
            save(f"shift-{number}-{direction}", **qm, run="ENERGY_FORCE")
        xyz[0] = x


def check(dest):
    def output(label):
        text = (dest / label / "calculation.out").read_text()
        if "PROGRAM ENDED" not in text or "SCF run NOT converged" in text:
            raise ValueError(f"{label} needs a completed and converged calculation")
        return text

    def energy(number, direction):
        text = output(f"shift-{number}-{direction}")
        rows = [
            float(row.split()[-1])
            for row in text.splitlines()
            if row.strip().startswith("ENERGY| Total")
        ]
        if len(rows) != 1 or not np.isfinite(rows[0]):
            raise ValueError("Expected a single finite QM/MM energy")
        return rows[0]

    text = output("equilibrium")
    for number in (1, 379):
        matches = re.findall(rf"(?m)^\s*FORCES\|\s+{number}\s+(\S+)", text)
        if len(matches) != 1:
            raise ValueError("Need one atomic force table in current CP2K format")
        numerical = (energy(number, -1) - energy(number, 1)) * 0.529177210903 / (2 * DISPLACEMENT)
        error = abs(float(matches[0]) - numerical)
        print(f"atom {number} |ΔFx| = {error:.6g} Ha/bohr")
        if not error <= 1.0e-5:
            raise ValueError("QM/MM force outside tolerance")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--source",
        type=Path,
        help="Generate fresh inputs from a CP2K checkout. Omit to check finished force calculations.",
    )
    parser.add_argument(
        "--dftb",
        action="store_true",
        help="Prepare SCC-DFTB forces and a 35 ps QM/MM segment for the long regression",
    )
    args = parser.parse_args()
    if args.source:
        prepare(args.source, args.directory, dftb=args.dftb)
    elif args.dftb:
        parser.error("--dftb requires --source")
    else:
        check(args.directory)
