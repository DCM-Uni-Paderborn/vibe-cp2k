"""Cross-check FIST NVE against direct, shifted Lennard-Jones pair sums and a restart."""

import argparse
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from vibe_cp2k.core import Atom, Structure
from vibe_cp2k.generator import build
from vibe_cp2k.live import stage
from vibe_cp2k.mdopen import load
from vibe_cp2k.mdvalidate import validate_md
from vibe_cp2k.restarts import join

ARCHIVE = "calculation-pos-1.qvf"
CUTOFF = 8.5
SIGMA = 3.405
EPSILON_K = 119.8


def reference(positions, box, kelvin, bohr):
    """Minimum image, one evaluation per unordered pair, no neighbour list or splines."""
    energy = 0.0
    forces = np.zeros_like(positions)
    shift = (SIGMA / CUTOFF) ** 6
    epsilon = EPSILON_K / kelvin
    for i, origin in enumerate(positions[:-1]):
        delta = origin - positions[i + 1 :]
        delta -= box * np.rint(delta / box)
        r2 = np.einsum("ij,ij->i", delta, delta)
        inside = np.flatnonzero(r2 < CUTOFF**2)
        r2 = r2[inside]
        t = (SIGMA**2 / r2) ** 3
        energy += 4 * epsilon * np.sum(t * (t - 1) - shift * (shift - 1))
        pair = 24 * epsilon * bohr * (t * (2 * t - 1) / r2)[:, None] * delta[inside]
        forces[i] += pair.sum(axis=0)
        forces[i + 1 + inside] -= pair
    return energy, forces


def deck(side, steps):
    """Keep initial data independent of rank-local random number generators."""
    rng = np.random.default_rng(42)
    xyz = (np.indices((side,) * 3).reshape(3, -1).T + 0.5) * 4
    xyz += rng.uniform(-0.12, 0.12, xyz.shape)
    velocities = rng.normal(0, 5e-5, xyz.shape)
    velocities -= velocities.mean(axis=0)
    structure = Structure([Atom("Ar", x) for x in xyz], (True,) * 3, np.eye(3) * side * 4)
    text = build(
        structure,
        {
            "method": "FIST",
            "potential": "Lennard-Jones",
            "lj": f"Ar {EPSILON_K} {SIGMA} 0",
            "run": "MD",
            "ensemble": "NVE",
            "steps": steps,
            "temp": 60,
            "rcut": CUTOFF,
        },
    )
    lines = "\n".join("      " + " ".join(f"{v:.15e}" for v in row) for row in velocities)
    return (
        text.replace(
            "    &FORCEFIELD\n",
            "    &FORCEFIELD\n      &SPLINE\n        EPS_SPLINE 1.0E-11\n      &END SPLINE\n",
        )
        .replace("    &END COORD\n", f"    &END COORD\n    &VELOCITY\n{lines}\n    &END VELOCITY\n")
        .replace(
            "    &TRAJECTORY\n",
            "    &FORCES ON\n      FORMAT XYZ\n    &END FORCES\n    &VELOCITIES ON\n      FORMAT XYZ\n    &END VELOCITIES\n    &TRAJECTORY\n",
        )
    )


def execute(folder, ranks, threads):
    cli = Path(sys.executable).with_name("vibe-cp2k")
    subprocess.run(
        [cli, "--mpi", str(ranks), "--omp", str(threads)], check=True, cwd=folder, timeout=300
    )


def samples(folder, key, count):
    with (folder / f"calculation-{key}-1.xyz").open() as stream:
        while header := stream.readline():
            assert int(header) == count
            next(stream)
            yield np.array([next(stream).split()[1:4] for _ in range(count)], dtype=float)


def verify_run(folder, layout, side):
    log = (folder / "calculation.out").read_text()
    assert "PROGRAM ENDED AT" in log
    labels = ("Total number of message passing processes", "Number of threads for this process")
    for label, count in zip(labels, layout, strict=True):
        assert re.search(rf"GLOBAL\| {label}\s+{count}\b", log), (label, count)
    # Use the conversion constants reported by the tested CP2K release.
    kelvin = float(re.search(r"\[a\.u\.\] -> \[K\]\s+(\S+)", log)[1])
    bohr = float(re.search(r"\[Bohr\] -> \[Angstrom\]\s+(\S+)", log)[1])
    table = np.loadtxt(folder / "calculation-1.ener", ndmin=2)
    positions, forces, velocities = [
        np.stack(list(samples(folder, key, side**3))) for key in ("pos", "frc", "vel")
    ]
    assert len(positions) == len(forces) == len(velocities) == len(table)
    errors = []
    for i in sorted({0, len(table) - 1}):
        energy, exact = reference(positions[i], side * 4, kelvin, bohr)
        errors.append((abs(table[i, 4] - energy) / side**3, np.abs(forces[i] - exact).max()))
    e, f = np.max(errors, axis=0)
    assert e < 1e-10 and f < 1e-8, (e, f)
    print(folder.name, layout, f"max endpoint errors {e:.3g} Ha/atom, {f:.3g} Ha/bohr")
    return table, positions, forces, velocities


def audit(root, side, steps, parallel, runner=execute):
    if side < 5 or steps < 4:
        raise ValueError("Use side >= 5 and at least four steps")
    full, left, right = [root / name for name in ("full", "initial", "restart")]
    split = steps // 2
    for folder, count in ((full, steps), (left, split)):
        folder.mkdir()
        (folder / "calculation.inp").write_text(deck(side, count))
    runner(full, 1, 1)
    runner(left, *parallel)
    stage(left, right, steps - split)
    restart = (1, max(2, parallel[1]))
    runner(right, *restart)
    ref = verify_run(full, (1, 1), side)
    a = verify_run(left, parallel, side)
    b = verify_run(right, restart, side)
    assert len(ref[0]) == steps + 1 and len(a[0]) == split + 1
    assert b[0][0, 0] in (split, split + 1)
    offset = int(b[0][0, 0] == split)
    for k, tol in enumerate((2e-8, 2e-9, 2e-9, 2e-9)):
        actual = np.concatenate((a[k], b[k][offset:]))
        expected = ref[k]
        if k == 0:
            actual, expected = actual[:, :6], expected[:, :6]
        np.testing.assert_allclose(actual, expected, rtol=0, atol=tol)
    drift = np.ptp(ref[0][:, 5]) / side**3
    assert drift < 1e-8, drift
    merged = root / "merged.qvf"
    assert join([left / ARCHIVE, right / ARCHIVE], merged) == steps + 1
    for path in (full / ARCHIVE, merged):
        assert validate_md(path, budget=4096)["frames"] == steps + 1
        with load(path) as reader:
            for i, (row, coords) in enumerate(zip(ref[0], ref[1], strict=True)):
                np.testing.assert_allclose(reader.arrays["coords"][i], coords, atol=2e-9, rtol=0)
                np.testing.assert_allclose(reader.arrays["time_fs"][i], row[1], atol=1e-8, rtol=0)
                np.testing.assert_allclose(reader.arrays["energy"][i], row[4], atol=2e-8, rtol=0)
    print(
        f"{side**3} atoms, {steps + 1} frames, NVE drift {drift:.3g} Ha/atom, restart and QVF agree"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", type=int, default=5)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--mpi", type=int, default=2)
    parser.add_argument("--omp", type=int, default=1)
    args = parser.parse_args()
    with TemporaryDirectory() as work:
        audit(Path(work), args.side, args.steps, (args.mpi, args.omp))
