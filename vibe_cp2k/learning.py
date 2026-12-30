"""Train an interatomic potential or label uncertain structures with converged Quickstep data."""

import json
import os
import re
import subprocess
from contextlib import chdir
from pathlib import Path

import numpy as np


def point(folder, st, settings, plan, charge, mult, wf=False, *, method="Quickstep"):
    from vibeviewer.qvf import QVFReader

    from .generator import build

    folder.mkdir()
    with chdir(folder):
        opts = settings | {
            "method": method,
            "run": "ENERGY_FORCE",
            "wavefunction": "All available" if wf else "Off",
        }
        text = build(st, opts, charge, mult, ranks=plan.ranks)
        Path("calculation.inp").write_text(text)
        plan.launch("calculation.inp", "calculation.out", convert=True, replace_process=False)
        log = Path("calculation.out").read_text(errors="replace")
        energies = re.findall(r"(?m)^\s*ENERGY\|.*?\[hartree\]\s+(\S+)", log)
        if (
            len(energies) != 1
            or "PROGRAM ENDED" not in log
            or "SCF run NOT converged" in log
            or "[ABORT]" in log
        ):
            raise ValueError("Expected one converged CP2K reference")
        with QVFReader("calculation.qvf") as reader:
            f = -np.array(reader.read_forces("forces").gradient)
        if (
            f.shape != (len(st.atoms), 3)
            or not np.isfinite(f).all()
            or not np.isfinite(float(energies[0]))
        ):
            raise ValueError("Invalid training label")
        return float(energies[0]), f


def extxyz(symbols, r, cell, pbc, e, f):
    lattice = " ".join(f"{x:.14g}" for x in cell.ravel())
    flags = " ".join("T" if x else "F" for x in pbc)
    rows = [
        str(len(symbols)),
        f'Lattice="{lattice}" Properties=species:S:1:pos:R:3:REF_forces:R:3 REF_energy={e:.16g} pbc="{flags}"',
    ]
    for s, x, v in zip(symbols, r, f, strict=True):
        rows.append(s + " " + " ".join(f"{a:.16g}" for a in [*x, *v]))
    return "\n".join(rows) + "\n"


def worker(family="MACE"):
    from .runtime import SUITE

    if family in ("NequIP", "Allegro", "DeepMD") and not os.environ.get("CP2K_ML_PROVIDER"):
        return Path(os.environ.get("CP2K_ML_PYTHON", SUITE / "ml-potentials/bin/python"))
    return Path(os.environ.get("CP2K_MACE_PYTHON", SUITE / "qc/bin/python"))


def worker_env(family):
    """Use the MPICH wheel's matching fabric libraries only in the DeepMD process."""
    if family != "DeepMD" or os.environ.get("CP2K_ML_PROVIDER"):
        return None
    libs = worker(family).absolute().parent.parent / "lib" / "mpich"
    if not (libs / "libfabric.so.1").is_file():
        return None
    paths = [str(libs)]
    if os.environ.get("LD_LIBRARY_PATH"):
        paths.append(os.environ["LD_LIBRARY_PATH"])
    return os.environ | {"LD_LIBRARY_PATH": os.pathsep.join(paths)}


def train(folder, path, cfg):
    if min(int(cfg["epochs"]), int(cfg["channels"])) < 1 or cfg["device"] not in ("cpu", "cuda"):
        raise ValueError("Check training configuration")
    family = cfg.get("family", "MACE")
    if family != "MACE":
        if family == "Radial ridge" and cfg.get("foundation"):
            raise ValueError("Radial ridge refits from labels, omit the foundation model")
        trusted(family)
        spec = {
            "family": family,
            "seed": int(cfg.get("seed", 17)),
            "path": str(Path(path).resolve()),
            "device": cfg["device"],
            "channels": int(cfg["channels"]),
            "epochs": int(cfg["epochs"]),
            "foundation": str(cfg.get("foundation") or ""),
        }
        (folder / "fit.json").write_text(json.dumps(spec))
        with (folder / "train.log").open("w") as log:
            subprocess.run(
                [worker(family), "-IB", Path(__file__).with_name("ml_backend.py").resolve()],
                cwd=folder,
                env=worker_env(family),
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        if (
            not (folder / "potential.model").is_file()
            or not (folder / "potential.model").stat().st_size
        ):
            raise ValueError("No potential.model output. Inspect train.log")
        return {"family": family, "model": "potential.model", "finetuned": bool(spec["foundation"])}
    command = [
        worker(),
        "-IB",
        "-m",
        "mace.cli.run_train",
        "--name=potential",
        "--train_file=" + str(path),
        "--energy_key=REF_energy",
        "--forces_key=REF_forces",
        "--E0s=average",
        "--valid_fraction=0.2",
        "--batch_size=2",
        "--valid_batch_size=1",
        "--max_num_epochs=" + str(int(cfg["epochs"])),
        "--device=" + cfg["device"],
        "--seed=" + str(int(cfg.get("seed", 17))),
        "--plot=False",
    ]
    if cfg["foundation"]:
        trusted()
        command += ["--foundation_model=" + str(cfg["foundation"]), "--multiheads_finetuning=False"]
    else:
        command += [
            "--model=MACE",
            "--num_channels=" + str(int(cfg["channels"])),
            "--max_L=1",
            "--r_max=5",
        ]
    with (folder / "train.log").open("w") as log:
        subprocess.run(command, cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True)
    if not (folder / "potential.model").is_file():
        raise ValueError("No potential.model output. Inspect train.log")
    return {
        "model": "potential.model",
        "epochs": int(cfg["epochs"]),
        "finetuned": bool(cfg["foundation"]),
    }


def trusted(family="MACE"):
    if family == "Radial ridge":
        return
    if family != "MACE":
        if family not in ("NequIP", "Allegro", "DeepMD") or os.environ.get("CP2K_TRUST_ML") != "1":
            raise ValueError("Set CP2K_TRUST_ML=1 only for trusted local models")
        return
    if os.environ.get("CP2K_TRUST_MACE") != "1":
        raise ValueError(
            "Model deserialization can execute code. Set CP2K_TRUST_MACE=1 only for trusted local models"
        )


def predict():
    import sys

    from ase import Atoms

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ml_backend import calculator

    sys.path.pop(0)

    args = json.loads(Path("committee.json").read_text())
    models = [
        calculator(path, args["device"], args.get("family", "MACE")) for path in args["models"]
    ]
    with open("structures.jsonl") as stream, open("predictions.jsonl", "w") as dest:
        for line in stream:
            atoms = Atoms(**json.loads(line))
            e, f = [], []
            for model in models:
                atoms.calc = model
                e.append(atoms.get_potential_energy())
                f.append(atoms.get_forces().tolist())
            dest.write(json.dumps({"e": e, "f": f}, allow_nan=False) + "\n")


def committee(e, f, threshold):
    f = np.array(f)
    if (
        len(e) != 2
        or f.ndim != 3
        or f.shape[0] != 2
        or f.shape[-1] != 3
        or not np.isfinite(f).all()
        or not np.isfinite(e).all()
        or not threshold >= 0
    ):
        raise ValueError("Invalid committee prediction")
    delta = float(np.linalg.norm(f[0] - f[1], axis=1).max())
    return delta, delta > threshold


def run(mode, xyz, cfg, opts, folder, plan, charge, mult):
    from .active_path import _geometries
    from .generator import geometry, options
    from .populations import ANG, EV
    from .qvf_output import digest

    family = cfg.get("family", "MACE")
    if mode in ("MACE training", "Potential training"):
        return train(folder, cfg["path"], cfg)
    active = mode == "Active learning"
    stride = int(cfg.get("stride", 1))
    if stride < 1:
        raise ValueError("Choose a positive stride")

    def frames():
        for i, st in enumerate(_geometries(cfg["path"])):
            if i % stride:
                continue
            symbols, r, cell, axes, _ = geometry(st, options(opts))
            yield i, st, symbols, r, cell, [a in axes for a in "XYZ"]

    if active:
        trusted(family)
        paths = [cfg["model_a"], cfg["model_b"]]
        if not all(paths) or digest(paths[0]) == digest(paths[1]):
            raise ValueError("Choose two distinct compatible models")
        (folder / "committee.json").write_text(
            json.dumps({"family": family, "device": cfg["device"], "models": list(map(str, paths))})
        )
        with (folder / "structures.jsonl").open("w") as f:
            for _, _, s, r, c, pbc in frames():
                f.write(
                    json.dumps(
                        {"symbols": s, "positions": r.tolist(), "cell": c.tolist(), "pbc": pbc},
                        allow_nan=False,
                    )
                    + "\n"
                )
        subprocess.run(
            [worker(family), "-IB", Path(__file__).resolve()],
            cwd=folder,
            env=worker_env(family),
            check=True,
        )
    labels = folder / "training.extxyz"
    rows = []
    with (
        labels.open("w") as file,
        (folder / "predictions.jsonl" if active else Path(os.devnull)).open() as stream,
    ):
        if active and cfg["retrain"] == "Yes" and cfg["base"]:
            import shutil

            with cfg["base"].open() as base:
                shutil.copyfileobj(base, file)
            file.write("\n")
        for i, st, s, r, c, pbc in frames():
            row = {"frame": i, "source": "CP2K"}
            label = True
            if active:
                pred = json.loads(next(stream))
                delta, label = committee(**pred, threshold=cfg["threshold"])
                row["force_disagreement_eV_A"] = delta
                row["source"] = "CP2K" if label else family
                row["energy_eV"] = float(np.mean(pred["e"]))
                row["forces_eV_A"] = np.mean(pred["f"], axis=0).tolist()
            if label:
                e, f = point(folder / f"label-{i:06d}", st, opts, plan, charge, mult)
                row.update(energy_eV=e * EV, forces_eV_A=(f * EV / ANG).tolist())
                file.write(extxyz(s, r, c, pbc, e * EV, f * EV / ANG))
            rows.append(row)
    if not rows:
        raise ValueError("No candidate frames")
    out = {
        "frames": rows,
        "labels": sum(r["source"] == "CP2K" for r in rows),
        "energy_eV": [r["energy_eV"] for r in rows],
    }
    if active and cfg["retrain"] == "Yes" and out["labels"]:
        out.update(train(folder, labels, cfg))
    return out


if __name__ == "__main__":
    predict()
