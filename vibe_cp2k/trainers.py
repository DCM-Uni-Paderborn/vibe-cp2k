"""Local force fits with the native NequIP, Allegro and DeePMD PyTorch backends."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def frames(path):
    from ase.io import iread

    for frame in iread(path, format="extxyz"):
        force = frame.arrays["REF_forces"]
        if (
            not len(frame)
            or force.shape != (len(frame), 3)
            or not np.isfinite(
                np.r_[
                    frame.info["REF_energy"],
                    force.ravel(),
                    frame.positions.ravel(),
                    frame.cell.array.ravel(),
                ]
            ).all()
        ):
            raise ValueError("Provide finite energy, force and geometry labels")
        yield frame


def graph(spec, device, weights=None):
    from nequip.data.transforms import ChemicalSpeciesToAtomTypeMapper, NeighborListTransform
    from nequip.integrations.ase import NequIPCalculator
    from nequip.utils.global_state import set_global_state

    set_global_state()
    m = spec["channels"]
    names = spec["species"]
    cutoff = spec["cutoff"]
    args = {
        "seed": spec["seed"],
        "model_dtype": "float64",
        "type_names": names,
        "r_max": cutoff,
        "avg_num_neighbors": spec["neighbors"],
        "per_type_energy_shifts": spec["shift"],
        "per_type_energy_scales": spec["scale"],
        "num_layers": 2,
        "l_max": 1,
    }
    if spec["family"] == "NequIP":
        from nequip.model import NequIPGNNModel

        model = NequIPGNNModel(**args, num_features=m, radial_mlp_width=2 * m)
    else:
        from allegro.model import AllegroModel

        model = AllegroModel(
            **args,
            num_scalar_features=m,
            num_tensor_features=m,
            radial_chemical_embed={
                "_target_": "allegro.nn.TwoBodyBesselScalarEmbed",
                "num_bessels": 8,
                "bessel_trainable": False,
                "polynomial_cutoff_p": 6,
            },
        )
    if weights is not None:
        model.load_state_dict(weights)
    transforms = [
        ChemicalSpeciesToAtomTypeMapper(model_type_names=names),
        NeighborListTransform(r_max=cutoff),
    ]
    return NequIPCalculator(model.eval(), device=device, transforms=transforms)


def load_graph(path, family, device):
    import torch

    data = torch.load(path, map_location="cpu", weights_only=True)
    spec = data["spec"]
    if spec["family"] != family:
        raise ValueError("Wrong graph model family")
    return graph(spec, device, data["state"]), spec


def fit_graph(family, path, output, cfg, names):
    import torch
    from ase.neighborlist import neighbor_list
    from nequip.data import AtomicDataDict as keys

    if cfg.get("foundation"):
        calc, spec = load_graph(cfg["foundation"], family, cfg["device"])
        if names != spec["species"]:
            raise ValueError("Foundation model and label species differ")
    else:
        count = edges = 0
        total = f2 = 0.0
        cutoff = 5.0
        for a in frames(path):
            count += len(a)
            edges += len(neighbor_list("i", a, cutoff))
            total += float(a.info["REF_energy"])
            f2 += float(np.sum(a.arrays["REF_forces"] ** 2))
        if not edges:
            raise ValueError("No edges inside the model cutoff")
        spec = {
            "family": family,
            "channels": cfg["channels"],
            "cutoff": cutoff,
            "seed": cfg["seed"],
            "species": names,
            "neighbors": edges / count,
            "shift": total / count,
            "scale": max(0.01, (f2 / (3 * count)) ** 0.5),
        }
        calc = graph(spec, cfg["device"])
    model = calc.model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    for epoch in range(cfg["epochs"]):
        scores = []
        for a in frames(path):
            optimizer.zero_grad(set_to_none=True)
            out = model(calc.atoms_to_data(a))
            force = out[keys.FORCE_KEY]
            target = force.new_tensor(a.arrays["REF_forces"])
            de = (out[keys.TOTAL_ENERGY_KEY].reshape(()) - float(a.info["REF_energy"])) / len(a)
            loss = (force - target).square().mean() + de.square()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
            scores.append(loss.detach().item())
        print(epoch + 1, np.mean(scores), flush=True)
    torch.save({"spec": spec, "state": model.cpu().state_dict()}, output)


def deep_data(path, names):
    """Separate systems by composition and boundary convention, keeping atom order."""
    groups = {}
    for frame in frames(path):
        if frame.pbc.any() and not frame.pbc.all():
            raise ValueError("DeepMD expects 3D periodic or isolated structures")
        atoms = tuple(names.index(s) for s in frame.get_chemical_symbols())
        groups.setdefault((atoms, bool(frame.pbc.all())), []).append(frame)
    systems = []
    for i, ((types, periodic), group) in enumerate(groups.items()):
        root = Path("system-" + str(i))
        systems.append(str(root.absolute()))
        folder = root / "set.000"
        folder.mkdir(parents=True)
        (root / "type.raw").write_text(" ".join(map(str, types)) + "\n")
        (root / "type_map.raw").write_text(" ".join(names) + "\n")
        if not periodic:
            (root / "nopbc").touch()
        for key, values in {
            "coord": [a.positions.ravel() for a in group],
            "force": [a.arrays["REF_forces"].ravel() for a in group],
            "energy": [a.info["REF_energy"] for a in group],
            "box": [a.cell.array.ravel() for a in group],
        }.items():
            np.save(folder / (key + ".npy"), np.asarray(values, float))
    return systems, sum(map(len, groups.values()))


def fit_deep(path, output, cfg, names):
    systems, count = deep_data(path, names)
    m = max(4, cfg["channels"])
    steps = count * cfg["epochs"]
    spec = {
        "model": {
            "type_map": names,
            "descriptor": {
                "type": "se_e2_a",
                "rcut": 5.0,
                "rcut_smth": 4.0,
                "sel": "auto",
                "neuron": [m, 2 * m],
                "axis_neuron": min(m, 8),
                "seed": cfg["seed"],
            },
            "fitting_net": {"neuron": [m, m, m], "seed": cfg["seed"]},
        },
        "learning_rate": {
            "type": "exp",
            "start_lr": 0.001,
            "stop_lr": 0.0001,
            "decay_steps": max(1, count),
        },
        "loss": {
            "type": "ener",
            "start_pref_e": 1.0,
            "limit_pref_e": 1.0,
            "start_pref_f": 1.0,
            "limit_pref_f": 1.0,
        },
        "training": {
            "training_data": {"systems": systems, "batch_size": 1},
            "numb_steps": steps,
            "seed": cfg["seed"],
            "disp_freq": count,
            "save_freq": steps,
        },
    }
    Path("deepmd.json").write_text(json.dumps(spec, indent=2))
    cmd = [str(Path(sys.executable).with_name("dp")), "--pt"]
    env = os.environ.copy()
    if cfg["device"] == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    args = []
    if cfg.get("foundation"):
        shutil.copyfile(cfg["foundation"], "previous.pth")
        args = ["--init-frz-model", "previous.pth"]
    subprocess.run([*cmd, "train", "deepmd.json", *args], check=True, env=env)
    subprocess.run([*cmd, "freeze", "-o", "frozen.pth"], check=True, env=env)
    Path("frozen.pth").replace(output)


def calculator(family, path, device):
    if family != "DeepMD":
        return load_graph(path, family, device)[0]
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from deepmd.calculator import DP

    with tempfile.TemporaryDirectory(dir=".") as scratch:
        model = Path(scratch) / "frozen.pth"
        shutil.copyfile(path, model)
        return DP(model=str(model.absolute()))


def train(family, path, output, cfg):
    if cfg["device"] == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise ValueError("No CUDA device available")
    names = sorted({symbol for a in frames(path) for symbol in a.get_chemical_symbols()})
    if not names:
        raise ValueError("Empty training set")
    if family == "DeepMD":
        fit_deep(path, output, cfg, names)
    else:
        fit_graph(family, path, output, cfg, names)
    check = next(frames(path))
    check.calc = calculator(family, output, cfg["device"])
    energy = check.get_potential_energy()
    force = check.get_forces()
    if (
        not np.isfinite(energy)
        or force.shape != check.positions.shape
        or not np.isfinite(force).all()
    ):
        raise ValueError("Reloaded model failed prediction")
    print("Reloaded", family, energy, np.linalg.norm(force), flush=True)
