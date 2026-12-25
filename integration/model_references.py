"""Opt-in local reference tests. Only execute the two known CP2K regression models."""

import argparse
import ctypes as ct
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from vibe_cp2k.core import Atom, Structure
from vibe_cp2k.generator import build
from vibe_cp2k.potentials import inspect_model
from vibe_cp2k.runtime import DATA, TORCH

MODELS = {
    "MACE": (
        "MACE/MACE_scratch_run-3.model-cp2k.pth",
        "e980aee67272e278d5305a3e69e1c466b2e136f160c13c289b894e14f1757d6f",
    ),
    "DeepMD": (
        "DeePMD/water_dpa2.pth",
        "3308634b15f55e237e67053ed3535d29824400863c3e1aaac9cb09457b2bbea5",
    ),
}

# Match the conversion factors in the CP2K build under test (2006 constants).
EV = 2 * 10973731.568527 * 6.62606896e-34 * 299792458 / 1.602176487e-19
BOHR = 0.52917720859


def mace(path, info, symbols):
    import torch
    from ase import Atoms
    from ase.neighborlist import neighbor_list

    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    module = torch.jit.load(str(path), map_location="cpu")

    def evaluate(x, cell):
        atoms = Atoms(symbols, positions=x, cell=cell, pbc=True)
        i, j, shifts = neighbor_list("ijS", atoms, float(info["r_max"]))
        p = torch.tensor(x, requires_grad=True)
        result = module(
            {
                "pos": p,
                "cell": torch.tensor(cell),
                "edge_index": torch.tensor(np.array([i, j]), dtype=torch.long),
                "edge_cell_shift": torch.tensor(shifts, dtype=p.dtype),
                "atom_types": torch.tensor(
                    [info["elements"].index(s) for s in symbols], dtype=torch.long
                ),
            }
        )
        return (
            result["atomic_energy"].sum().item(),
            result["forces"].detach().numpy().reshape(-1, 3),
            result["virial"].detach().numpy().reshape(3, 3),
        )

    return evaluate, lambda: None


def deepmd(path, info, symbols):
    os.environ.setdefault("DP_INTRA_OP_PARALLELISM_THREADS", "1")
    os.environ.setdefault("DP_INTER_OP_PARALLELISM_THREADS", "1")
    default = TORCH.parent / ("libdeepmd_c.dylib" if sys.platform == "darwin" else "libdeepmd_c.so")
    lib = ct.CDLL(os.environ.get("DEEPMD_C_LIBRARY", str(default)))
    lib.DP_NewDeepPot.argtypes = [ct.c_char_p]
    lib.DP_NewDeepPot.restype = ct.c_void_p
    lib.DP_DeepPotCompute.argtypes = [ct.c_void_p, ct.c_int] + [ct.c_void_p] * 8
    lib.DP_DeepPotCompute.restype = None
    lib.DP_DeleteDeepPot.argtypes = [ct.c_void_p]
    lib.DP_DeleteDeepPot.restype = None
    model = lib.DP_NewDeepPot(os.fsencode(path))
    if not model:
        raise RuntimeError("Cannot load DeepMD model")
    n = len(symbols)
    types = np.array([info["elements"].index(s) for s in symbols], np.int32)

    def evaluate(x, cell):
        args = [
            np.ascontiguousarray(x, dtype=np.float64),
            types,
            np.ascontiguousarray(cell, dtype=np.float64),
            np.full(1, np.nan),
            np.full((n, 3), np.nan),
            np.full((3, 3), np.nan),
            np.zeros(n),
            np.zeros((n, 9)),
        ]
        lib.DP_DeepPotCompute(model, n, *[a.ctypes.data for a in args])
        if not all(np.isfinite(a).all() for a in args[3:6]):
            raise ValueError("DeepMD evaluation failed")
        return args[3][0], args[4], args[5]

    return evaluate, lambda: lib.DP_DeleteDeepPot(model)


def geometry(name):
    if name == "DeepMD":
        return (
            ["O", "H", "H"],
            np.array([[8.0, 8.0, 8.0], [8.757, 8.0, 8.586], [7.243, 8.0, 8.586]]),
            16.0,
        )
    offsets = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    x = np.vstack([offsets + v for v in np.ndindex(2, 2, 2)]) * 3.615 + 0.28
    return ["Cu"] * len(x), x, 7.23


def run(root, name):
    relative, checksum = MODELS[name]
    path = DATA / relative
    meta = inspect_model(path)
    if meta["sha256"] != checksum:
        raise ValueError("Regression model checksum changed")
    symbols, initial, length = geometry(name)
    evaluate, close = (mace if name == "MACE" else deepmd)(path, meta, symbols)
    folder = Path(root) / name
    folder.mkdir(parents=True, exist_ok=True)
    job = {
        "reference": "TorchScript with ASE neighbours" if name == "MACE" else "DeepMD C API",
        "stress_sign": "tension-positive",
        "tolerance": {
            "energy_Ha_per_atom": 5.0e-9,
            "force_Ha_bohr": 2.0e-8,
            "stress_Ha_bohr3": 1.0e-9,
        },
        "samples": [],
    }
    cli = Path(sys.executable).with_name("vibe-cp2k")
    try:
        for i, strain in enumerate([0.0, -0.006, 0.009]):
            cell = np.eye(3) * length * (1 + strain)
            x = initial * (1 + strain)
            x[1] += np.array([0.019 - 0.009 * i, 0.005 * i, -0.003 * i])
            system = Structure(
                [Atom(s, p) for s, p in zip(symbols, x, strict=True)], (True,) * 3, cell
            )
            settings = {
                "method": "FIST",
                "potential": name,
                "order": " ".join(dict.fromkeys(symbols)),
                "model": relative,
                "run": "ENERGY_FORCE",
                "stress": "ANALYTICAL",
            }
            text = build(system, settings)
            case = folder / f"strain-{i}"
            case.mkdir(exist_ok=True)
            out = case / "calculation.qvf"
            if not out.exists():
                (case / "calculation.inp").write_text(text)
                subprocess.run([cli, "--omp", "1"], cwd=case, check=True, timeout=420)
            elif (case / "calculation.inp").read_text() != text:
                raise ValueError("Use a fresh reference directory")
            energy, force, virial = evaluate(x, cell)
            # Directional checks catch a shared sign or component convention error.
            disp = np.zeros_like(x)
            disp[1, 0] = 1.0e-4
            fd = -(evaluate(x + disp, cell)[0] - evaluate(x - disp, cell)[0]) / 2.0e-4
            strain_dir = np.diag([1.0e-5, 0.0, 0.0])
            plus = np.eye(3) + strain_dir
            minus = np.eye(3) - strain_dir
            xx = (
                -(evaluate(x @ plus, cell @ plus)[0] - evaluate(x @ minus, cell @ minus)[0])
                / 2.0e-5
            )
            np.testing.assert_allclose(fd, force[1, 0], atol=2.0e-5, rtol=2.0e-4)
            np.testing.assert_allclose(xx, virial[0, 0], atol=5.0e-5, rtol=3.0e-4)
            print(
                name,
                i,
                "finite differences",
                abs(fd - force[1, 0]),
                abs(xx - virial[0, 0]),
                flush=True,
            )
            job["samples"].append(
                {
                    "method": name,
                    "model_sha256": checksum,
                    "archive": str(out.relative_to(folder)),
                    "symbols": symbols,
                    "positions_A": x.tolist(),
                    "cell_A": cell.tolist(),
                    "energy_Ha": energy / EV,
                    "forces_Ha_bohr": (force * BOHR / EV).tolist(),
                    "stress_Ha_bohr3": (-virial * BOHR**3 / EV / np.linalg.det(cell)).tolist(),
                }
            )
    finally:
        close()
    target = folder / "reference.json"
    target.write_text(json.dumps(job, allow_nan=False, indent=2))
    subprocess.run([cli, "--validate-models", target], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("method", choices=MODELS)
    args = parser.parse_args()
    run(args.folder, args.method)
