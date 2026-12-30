"""ASE models in the isolated ML environment. Units are eV and angstrom."""

import json
import os
from pathlib import Path

import numpy as np


def provider(family):
    from importlib import import_module

    if family not in ("NequIP", "DeepMD", "Allegro"):
        raise ValueError("Unsupported model family")
    name = os.environ.get("CP2K_ML_PROVIDER")
    if os.environ.get("CP2K_TRUST_ML") != "1":
        raise ValueError("Set CP2K_TRUST_ML=1 for trusted models")
    if name:
        return import_module(name)
    if __package__:
        return import_module(".trainers", __package__)
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        return import_module("trainers")
    finally:
        sys.path.pop(0)


def features(atoms, model):
    from ase.neighborlist import neighbor_list

    numbers = model["species"]
    idx = np.array([numbers.index(int(z)) for z in atoms.numbers])
    centers = np.asarray(model["centers"])
    width, radius = model["width"], model["cutoff"]
    size = len(numbers)
    cols = size + size * (size + 1) // 2 * len(centers)
    mat = np.zeros((1 + 3 * len(atoms), cols))
    mat[0, :size] = np.bincount(idx, minlength=size)
    i, j, d, v = neighbor_list("ijdD", atoms, radius)
    if np.any(d < 1e-8):
        raise ValueError("Coincident sites in radial fit")
    for a, b, r, x in zip(i, j, d, v, strict=True):
        # The directed neighbor list visits both directions, including periodic images.
        l, h = sorted((idx[a], idx[b]))
        start = size + (h * (h + 1) // 2 + l) * len(centers)
        window = slice(start, start + len(centers))
        phase = np.pi * r / radius
        env = 0.5 * (1 + np.cos(phase))
        gauss = np.exp(-0.5 * ((r - centers) / width) ** 2)
        mat[0, window] += 0.5 * env * gauss
        derivative = -gauss * (
            env * (r - centers) / width**2 + 0.5 * np.pi / radius * np.sin(phase)
        )
        mat[1 + 3 * a : 4 + 3 * a, window] += np.outer(x / r, derivative)
    return mat


def fit(path, cfg):
    from ase.io import iread

    if cfg["device"] != "cpu":
        raise ValueError("The radial model is a CPU fit")

    def frames():
        return iread(path, format="extxyz")

    z = sorted({int(i) for a in frames() for i in a.numbers})
    count = int(cfg["channels"])
    if not z or not 2 <= count <= 256:
        raise ValueError("Use labelled frames and 2–256 radial channels")
    radius = 5.0
    width = radius / count
    shift = np.random.default_rng(cfg["seed"]).uniform(0.1, 0.9)
    model = {
        "species": z,
        "centers": ((np.arange(count) + shift) * width).tolist(),
        "width": width,
        "cutoff": radius,
    }
    gram = rhs = None
    for a in frames():
        x = features(a, model)
        y = np.r_[a.info["REF_energy"], a.arrays["REF_forces"].ravel()]
        if not np.isfinite(y).all() or len(y) != len(x):
            raise ValueError("Check reference energies and forces")
        if gram is None:
            gram = 1.0e-7 * np.eye(x.shape[1])
            rhs = np.zeros(x.shape[1])
        gram += x.T @ x
        rhs += x.T @ y
    model["weights"] = np.linalg.solve(gram, rhs).tolist()
    return model


def calculator(path, device, family="MACE"):
    if family == "MACE":
        from mace.calculators import MACECalculator

        return MACECalculator(model_paths=str(path), device=device, default_dtype="float64")
    if family != "Radial ridge":
        return provider(family).calculator(family, Path(path), device)
    from ase.calculators.calculator import Calculator, all_changes

    model = json.loads(Path(path).read_text())

    class Radial(Calculator):
        implemented_properties = ("energy", "forces")

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            y = features(self.atoms, model) @ np.asarray(model["weights"])
            self.results = {"energy": float(y[0]), "forces": y[1:].reshape(-1, 3)}

    return Radial()


if __name__ == "__main__":
    cfg = json.loads(Path("fit.json").read_text())
    family = cfg["family"]
    output = Path("potential.model").absolute()
    path = Path(cfg.pop("path"))
    if family == "Radial ridge":
        output.write_text(json.dumps(fit(path, cfg), allow_nan=False))
    else:
        provider(family).train(family, path, output, cfg)
