"""Whole-molecule exchange, PLUMED inputs and trajectory analysis."""

import os
from collections import Counter
from contextlib import chdir
from pathlib import Path

import numpy as np


def water_groups(symbols, core):
    rows = []
    for i in range(len(symbols) - 2):
        ids = [i + 1, i + 2, i + 3]
        if symbols[i : i + 3] == ["O", "H", "H"]:
            if set(ids).intersection(core):
                if not set(ids).issubset(core):
                    raise ValueError("Keep each water molecule intact")
            else:
                rows.append("0 " + " ".join(map(str, ids)))
    return "\n".join(rows)


def reaction(frames, radii, cell, pbc, make, cut, persistence):
    from .dynamics import image

    if not 0 < make < cut or persistence < 1:
        raise ValueError("Check bond thresholds and persistence")
    old = set()
    counts = Counter()
    events = []
    network = Counter()
    nodes = {}
    i, j = np.triu_indices(len(radii), 1)
    sizes = radii[i] + radii[j]

    def state(edges):
        identity = tuple(sorted(edges))
        if identity not in nodes:
            nodes[identity] = len(nodes)
        return nodes[identity]

    n = 0
    for n, x in enumerate(frames, 1):
        dist = np.linalg.norm(image(x[i] - x[j], cell, pbc), axis=1)
        if not np.isfinite(dist).all():
            raise ValueError("Nonfinite coordinates")

        def pairs(mask):
            return set(zip((i[mask] + 1).tolist(), (j[mask] + 1).tolist(), strict=True))

        new = pairs(dist <= make * sizes) | (old & pairs(dist < cut * sizes))
        if n == 1:
            old = new
            state(old)
            continue
        counts = Counter({bond: counts[bond] + 1 for bond in new ^ old})
        change = {b for b, v in counts.items() if v >= persistence}
        if change:
            nxt = old ^ change
            u, v = state(old), state(nxt)
            network[u, v] += 1
            events.append(
                {
                    "frame": n - persistence,
                    "source": u,
                    "target": v,
                    "formed": sorted(change - old),
                    "broken": sorted(change & old),
                }
            )
            old = nxt
            for b in change:
                del counts[b]
    return {
        "frames": n,
        "states": list(nodes),
        "events": events,
        "edges": [{"source": u, "target": v, "count": k} for (u, v), k in network.items()],
    }


def surface(data, columns, weight, bins, temp):
    if (
        len(set(columns)) != 2
        or len(columns) != 2
        or min(columns) < 1
        or max(columns + [weight]) > data.shape[1]
        or weight < 0
        or not 2 <= bins <= 150
        or not temp > 0
        or not len(data)
        or not np.isfinite(data).all()
    ):
        raise ValueError("Check table, CV columns, temperature, bins and log weights")
    logw = data[:, weight - 1] if weight else np.zeros(len(data))
    hist, x, y = np.histogram2d(
        *data[:, np.array(columns) - 1].T, bins=bins, weights=np.exp(logw - logw.max())
    )
    f = np.full(hist.shape, None, object)
    use = hist > 0
    f[use] = -0.00831446261815324 * temp * np.log(hist[use] / hist.max())
    return {
        "axes": [((a[1:] + a[:-1]) / 2).tolist() for a in (x, y)],
        "surface_kJ_mol": f.tolist(),
        "samples": len(data),
    }


def table(folder):
    file = folder / "COLVAR"
    if not file.is_file():
        return {"colvar": False}
    with file.open() as stream:
        header = stream.readline().split()
    values = np.loadtxt(file, ndmin=2)
    if (
        header[:2] != ["#!", "FIELDS"]
        or not np.isfinite(values).all()
        or len(header) != values.shape[1] + 2
    ):
        raise ValueError("Invalid COLVAR")
    return {
        "colvar": True,
        "series": {key: col.tolist() for key, col in zip(header[2:], values.T, strict=True)},
    }


def run(mode, xyz, cfg, opts, folder, plan, charge, mult):
    if mode == "PLUMED replay":
        import subprocess

        if os.environ.get("CP2K_TRUST_PLUMED") != "1" or not 0 < cfg["dt"] < np.inf:
            raise ValueError(
                "Check time step and enable CP2K_TRUST_PLUMED=1 for trusted scripts only"
            )
        (folder / "plumed.dat").write_text(cfg["script"].strip() + "\n")
        box = np.array(cfg["box"].split(), float) if cfg["box"] else np.zeros(3)
        if (
            box.size not in (3, 9)
            or not np.isfinite(box).all()
            or (
                cfg["box"]
                and (box.min() <= 0 if len(box) == 3 else np.linalg.det(box.reshape(3, 3)) <= 0)
            )
        ):
            raise ValueError("Check replay box")
        with (folder / "driver.log").open("w") as log:
            subprocess.run(
                [
                    os.environ.get("PLUMED_EXECUTABLE", "plumed"),
                    "driver",
                    "--ixyz",
                    str(cfg["path"]),
                    "--box",
                    ",".join(map(str, box)),
                    "--length-units",
                    "A",
                    "--timestep",
                    str(cfg["dt"] / 1000),
                    "--plumed",
                    "plumed.dat",
                ],
                cwd=folder,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        return table(folder)
    if mode == "PLUMED":
        from .edit import parse, select
        from .electronic import calculate
        from .generator import build

        tree = parse(
            build(
                xyz,
                opts | {"run": "MD", "steps": int(cfg["steps"]), "metadyn": "Off"},
                charge,
                mult,
                ranks=plan.ranks,
            )
        )
        met = select(select(select(tree, "MOTION"), "FREE_ENERGY"), "METADYN")
        met.children.extend(["USE_PLUMED T", "PLUMED_INPUT_FILE ./plumed.dat"])
        text = "\n".join(tree.lines()) + "\n"
        (folder / "plumed.dat").write_text(cfg["script"].strip() + "\n")
        (folder / "calculation.inp").write_text(text)
        if cfg["action"] == "Run":
            if os.environ.get("CP2K_TRUST_PLUMED") != "1":
                raise ValueError(
                    "Review PLUMED actions and enable CP2K_TRUST_PLUMED=1 for trusted scripts only"
                )
            if launcher := os.environ.get("CP2K_PLUMED_LAUNCHER"):
                import subprocess

                plan.validate()
                runner = Path(launcher)
                if not runner.is_absolute() or not runner.is_file():
                    raise ValueError("Use an absolute trusted CP2K_PLUMED_LAUNCHER")
                subprocess.run(
                    [runner, "-i", "calculation.inp", "-o", "calculation.out"],
                    cwd=folder,
                    env=dict(
                        os.environ,
                        OMP_NUM_THREADS=str(plan.threads),
                        CP2K_PLUMED_RANKS=str(plan.ranks),
                    ),
                    check=True,
                )
                log = (folder / "calculation.out").read_text(errors="replace")
                if "PROGRAM ENDED" not in log or "SCF run NOT converged" in log or "[ABORT]" in log:
                    raise ValueError("Check PLUMED run in calculation.out")
            else:
                with chdir(folder):
                    calculate(text, plan)
        return {
            "input": "calculation.inp",
            "actions": "plumed.dat",
            "executed": cfg["action"] == "Run",
            **table(folder),
        }
    if mode == "Free energy surface":
        return surface(
            np.loadtxt(cfg["path"], ndmin=2),
            list(map(int, cfg["columns"].split())),
            int(cfg["weight"]),
            int(cfg["bins"]),
            cfg["temperature"],
        )
    from itertools import chain

    from vibeviewer.elements import covalent_radius

    from .active_path import _geometries
    from .core import SYMBOL_TO_Z
    from .generator import geometry, options

    stream = _geometries(cfg["path"])
    first = next(stream, None)
    if first is None:
        raise ValueError("Empty trajectory")
    symbols, _, cell, axes, _ = geometry(
        first, options(opts | {"boundary": opts.get("boundary", "XYZ" if cfg["box"] else "NONE")})
    )
    radii = np.array([covalent_radius(SYMBOL_TO_Z[s], 0.0) for s in symbols])
    if not radii.min() > 0:
        raise ValueError("Missing covalent radius")

    def positions():
        for frame in chain([first], stream):
            if [a.symbol for a in frame.atoms] != symbols:
                raise ValueError("Atom order changed")
            yield np.array([a.position for a in frame.atoms])

    return reaction(
        positions(),
        radii,
        cell,
        [a in axes for a in "XYZ"],
        cfg["form"],
        cfg["break"],
        int(cfg["persistence"]),
    )
