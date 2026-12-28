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


def droplet(st):
    """Keep waters intact when selecting the nearest image around sodium."""
    xyz = np.array([a.position for a in st.atoms])
    xyz = xyz - xyz[-2]
    xyz[:-2] -= np.repeat(SIDE * np.rint(xyz[:-2:3] / SIDE), 3, axis=0)
    xyz[-1] -= SIDE * np.rint(xyz[-1] / SIDE)
    atoms = [Atom(a.symbol, r + 48) for a, r in zip(st.atoms, xyz, strict=True)]
    return Structure(atoms, (False,) * 3, np.eye(3) * 96)


def prepare(source, dest, *, dftb=False, pm6=False, gpw=False, smoke=False):
    if smoke and not (dftb or pm6 or gpw):
        raise ValueError("Select a QM/MM model for the smoke test")
    if sum((dftb, pm6, gpw)) > 1:
        raise ValueError("Choose only one reference model")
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
    if gpw:
        qm.update(
            eps=1e-8,
            qm_center_grid="On",
            qm_gmax=1.0,
            xml_settings="FORCE_EVAL/DFT/MGRID/NGRIDS = 2",
        )
    if dftb:
        qm["electronic"] = "DFTB"
    if pm6:
        st = droplet(st)
        qm.update(electronic="PM6", potential="NaCl · CHARMM TIP3P", coupling="COULOMB", rcut=40)
    stride = 5 if smoke else 100
    md = (
        {"xml_settings": f"MOTION/PRINT/&CELL = ON\nMOTION/PRINT/CELL/EACH/MD = {stride}"}
        if pm6
        else {}
    )
    if dftb or pm6 or gpw:
        save(
            "solvated",
            **qm,
            run="MD",
            ensemble="NVT",
            steps=10 if smoke else 70000,
            dt=0.5,
            temp=300,
            md_stride=stride,
            force_history="On",
            vel_history="On",
            printing="LOW",
            **md,
            gapw_options="EXTRAPOLATION ASPC\nEXTRAPOLATION_ORDER 3" if gpw else "",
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
    models = parser.add_mutually_exclusive_group()
    models.add_argument(
        "--pm6", action="store_true", help="Prepare an isolated PM6/MM droplet with CHARMM TIP3P"
    )
    models.add_argument(
        "--gpw", action="store_true", help="Prepare a 35 ps GPW/PBE segment with ASPC"
    )
    models.add_argument(
        "--dftb",
        action="store_true",
        help="Prepare SCC-DFTB forces and a 35 ps QM/MM segment for the long regression",
    )
    parser.add_argument("--smoke", action="store_true", help="Prepare a ten-step restart test")
    args = parser.parse_args()
    if args.smoke and not (args.source and (args.dftb or args.pm6 or args.gpw)):
        parser.error("--smoke requires --source and a QM/MM model")
    if args.source:
        prepare(
            args.source,
            args.directory,
            dftb=args.dftb,
            pm6=args.pm6,
            gpw=args.gpw,
            smoke=args.smoke,
        )
    elif args.dftb or args.pm6 or args.gpw:
        parser.error("Model selection requires --source")
    else:
        check(args.directory)
