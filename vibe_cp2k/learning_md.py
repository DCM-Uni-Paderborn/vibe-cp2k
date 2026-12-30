"""Velocity Verlet with reference calls, held-out gates and atomic committee updates."""

import json
import shutil
import subprocess
import sys
import tempfile
from contextlib import closing, contextmanager
from pathlib import Path

import numpy as np


def identity(a):
    # Remove translation and rigid rotation, preserving element/atom order.
    return (
        tuple(a.numbers),
        tuple(a.pbc),
        tuple(a.cell.array.ravel().round(7)) if any(a.pbc) else (),
        tuple(a.get_all_distances(mic=any(a.pbc)).round(7).ravel()),
    )


def assess(models, train_file, validation):
    from ase.io import iread

    held = {}
    for atoms in iread(validation, format="extxyz"):
        held[identity(atoms)] = atoms
    if not held or any(identity(a) in held for a in iread(train_file, format="extxyz")):
        raise ValueError("Provide nonempty validation data independent of training geometries")
    rows = []
    for calc in models:
        es, fs = [], []
        for a in held.values():
            e = float(a.info["REF_energy"])
            f = np.asarray(a.arrays["REF_forces"])
            a.calc = calc
            es.append((a.get_potential_energy() - e) / len(a))
            fs.extend((a.get_forces() - f).ravel())
        rows.append([float(np.sqrt(np.mean(np.square(v)))) for v in (es, fs)])
    return {"count": len(held), "errors": rows}


def serve():
    import contextlib

    from ase import Atoms

    channel = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from ml_backend import calculator

        sys.path.pop(0)

        for line in sys.stdin:
            cfg = json.loads(line)
            if "models" in cfg:
                models = [
                    calculator(p, cfg["device"], cfg.get("family", "MACE")) for p in cfg["models"]
                ]
                result = assess(models, cfg["train"], cfg["validation"])
            else:
                a = Atoms(**cfg)
                e, f = [], []
                for calc in models:
                    a.calc = calc
                    e.append(a.get_potential_energy())
                    f.append(a.get_forces().tolist())
                result = {"e": e, "f": f}
            print(json.dumps(result, allow_nan=False), file=channel, flush=True)


@contextmanager
def evaluator(folder, family="MACE"):
    from .learning import worker, worker_env

    with (
        (folder / "prediction.log").open("a") as logfile,
        subprocess.Popen(
            [worker(family), "-IBu", Path(__file__).resolve()],
            cwd=folder,
            env=worker_env(family),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=logfile,
            text=True,
        ) as proc,
    ):

        def call(**data):
            print(json.dumps(data, allow_nan=False), file=proc.stdin, flush=True)
            line = proc.stdout.readline()
            if not line:
                raise ValueError(
                    "ML worker failed. Inspect prediction.log and the validation split"
                )
            return json.loads(line)

        try:
            yield call
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()


def acceptable(report, cfg):
    errors = np.asarray(report["errors"])
    return bool(
        report["count"]
        and errors.shape == (2, 2)
        and np.isfinite(errors).all()
        and (errors <= [cfg["max_e"], cfg["max_f"]]).all()
    )


def run(mode, xyz, cfg, opts, folder, plan, charge, mult):
    from vibeviewer.elements import standard_atomic_weight

    from .core import SYMBOL_TO_Z, Atom, Structure
    from .coupling import AU_FS, BOHR
    from .generator import geometry, options
    from .journal import Journal
    from .learning import committee, extxyz, point, train, trusted
    from .populations import EV
    from .qvf_output import digest

    family = cfg.get("family", "MACE")
    trusted(family)
    steps, dt, batch = int(cfg["steps"]), float(cfg["dt"]), int(cfg["batch"])
    if (
        steps != cfg["steps"]
        or batch != cfg["batch"]
        or steps < 1
        or batch < 1
        or not 0 < dt < np.inf
        or not np.isfinite([cfg[k] for k in ("max_e", "max_f", "temperature", "threshold")]).all()
        or min(cfg["max_e"], cfg["max_f"], cfg["temperature"], cfg["threshold"]) < 0
    ):
        raise ValueError("Check MD settings, uncertainty threshold and validation limits")
    if not cfg["base"] or not cfg["validation"] or bool(cfg["model_a"]) != bool(cfg["model_b"]):
        raise ValueError(
            "Provide training and separate validation data, plus either two initial models or neither"
        )
    symbols, x, cell, axes, _ = geometry(xyz, options(opts))
    pbc = [v in axes for v in "XYZ"]
    mass = (
        np.array([standard_atomic_weight(SYMBOL_TO_Z[s]) for s in symbols])[:, None]
        * 1822.888486209
        * (AU_FS / BOHR) ** 2
    )
    velocities = np.random.default_rng(int(cfg["seed"])).normal(size=x.shape) * np.sqrt(
        3.166811563e-6 * cfg["temperature"] / mass
    )
    velocities -= np.average(velocities, axis=0, weights=mass[:, 0])
    labels = folder / "training.extxyz"
    a, b = cfg["model_a"], cfg["model_b"]
    if a and digest(a) == digest(b):
        raise ValueError("Use distinct initial models")
    journal = Journal(folder / "steps.sqlite", digest(folder / "request.json"))

    def fit(previous, where):
        models = []
        for i in range(2):
            wd = where / f"member-{i}"
            wd.mkdir()
            train(
                wd,
                labels,
                cfg
                | {
                    "foundation": str(previous[i]) if previous and family != "Radial ridge" else "",
                    "seed": int(cfg["seed"]) + i,
                },
            )
            models.append(wd / "potential.model")
        return models

    with closing(journal.db), evaluator(folder, family) as call:

        def load(paths):
            return call(
                models=list(map(str, paths)),
                family=family,
                device=cfg["device"],
                train=str(labels),
                validation=str(cfg["validation"]),
            )

        history = [
            json.loads(r[0]) for r in journal.db.execute("SELECT part FROM frames ORDER BY i")
        ]
        with labels.open("w") as out:
            with cfg["base"].open() as base:
                shutil.copyfileobj(base, out)
                base.seek(0, 2)
                if base.tell():
                    with cfg["base"].open("rb") as stream:
                        stream.seek(-1, 2)
                        if stream.read() != b"\n":
                            out.write("\n")
            for record in history:
                if record.get("label"):
                    out.write(record["label"])
        start = 0
        calls = pending = 0
        if history:
            last = history[-1]
            start, x, velocities, f, cell, calls = journal.latest(len(symbols))
            start += 1
            pending = last["pending"]
            paths = [Path(p) if Path(p).is_absolute() else folder / p for p in last["models"]]
            if [digest(p) for p in paths] != last["hashes"]:
                raise ValueError("Active model changed during resume")
        elif a:
            paths = [a, b]
        else:
            paths = fit(None, Path(tempfile.mkdtemp(dir=folder, prefix="initial-")))

        def names():
            return [
                str(p.relative_to(folder)) if p.is_relative_to(folder) else str(p) for p in paths
            ]

        report = load(paths)
        valid = acceptable(report, cfg)
        initial = history[0]["initial"] if history else report
        for step in range(start, steps + 1):
            if step:
                velocities += 0.5 * dt * f / mass
                x += dt * velocities
            pred = call(symbols=symbols, positions=x.tolist(), cell=cell.tolist(), pbc=pbc)
            delta, uncertain = committee(**pred, threshold=cfg["threshold"])
            row = {"step": step, "disagreement_eV_A": delta, "source": family}
            if not step:
                row["initial"] = initial
            if uncertain or not valid:
                folder_i = Path(tempfile.mkdtemp(dir=folder, prefix=f"round-{step}-"))
                st = Structure(
                    [Atom(s, r) for s, r in zip(symbols, x, strict=True)], tuple(pbc), cell
                )
                energy, forces = point(
                    folder_i / "dft",
                    st,
                    opts | {"boundary": "Structure", "box": ""},
                    plan,
                    charge,
                    mult,
                )
                f = forces / BOHR
                row.update(source="CP2K", label=extxyz(symbols, x, cell, pbc, energy * EV, f * EV))
                with labels.open("a") as out:
                    out.write(row["label"])
                pending += 1
                calls += 1
            else:
                energy = float(np.mean(pred["e"])) / EV
                f = np.mean(pred["f"], axis=0) / EV
            if pending >= batch or (pending and step == steps):
                if row["source"] != "CP2K":
                    folder_i = Path(tempfile.mkdtemp(dir=folder, prefix=f"round-{step}-"))
                trial = fit(paths, folder_i)
                audit = load(trial)
                accepted = acceptable(audit, cfg)
                row.update(validation=audit, accepted=accepted)
                if accepted:
                    paths = trial
                    valid = True
                else:
                    valid = acceptable(load(paths), cfg)
                pending = 0
            if step:
                velocities += 0.5 * dt * f / mass
            row.update(pending=pending, models=names(), hashes=[digest(p) for p in paths])
            journal.append(
                step,
                step * dt,
                energy,
                float(0.5 * np.sum(mass * velocities**2)),
                x,
                velocities,
                f,
                cell,
                row,
                calls,
            )
            history.append(row)
        for path, target in zip(paths, ["committee-a.model", "committee-b.model"], strict=True):
            shutil.copyfile(path, folder / target)
        summary = {
            "method": mode,
            "family": family,
            "run_type": "MD",
            "labels": calls,
            "initial": initial,
            "initial_passed": acceptable(initial, cfg),
            "updates": [
                {k: row[k] for k in ("step", "accepted", "validation")}
                for row in history
                if "accepted" in row
            ],
            "sources": [r["source"] for r in history],
            "disagreement_eV_A": [r["disagreement_eV_A"] for r in history],
            "final_valid": valid,
            "models": ["committee-a.model", "committee-b.model"],
        }
        return journal.publish(folder / "trajectory.qvf", symbols, pbc, summary)


if __name__ == "__main__":
    serve()
