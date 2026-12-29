"""Ordered experiments, explicit file dependencies and verified checkpoints."""

import hashlib
import json
import re
import tempfile
from pathlib import Path

from .experiments import FORMS, run
from .qvf_output import digest, encoded


def steps(config):
    items = config.get("steps", [config])
    if not isinstance(items, list) or not items:
        raise ValueError("Provide at least one experiment")
    seen = set()
    for entry in items:
        name = entry.get("id", "single" if "steps" not in config else "")
        needs = entry.get("needs", [])
        if (
            not re.fullmatch("[a-zA-Z][a-zA-Z0-9_-]{0,62}", name)
            or name.casefold() in {s.casefold() for s in seen}
            or not isinstance(needs, list)
            or not all(n in seen for n in needs)
        ):
            raise ValueError("Use unique step IDs and list dependencies before their consumers")
        protocol = entry["protocol"]
        if protocol not in FORMS:
            raise ValueError("Select an available experiment")
        fields = {k for k, _, kind, _ in FORMS[protocol] if kind == "file"}
        values = dict(entry.get("values", {}))
        for key in fields:
            value = values.get(key)
            if value and value.startswith("@"):
                ref, _, leaf = value[1:].partition("/")
                if ref not in needs or not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", leaf):
                    raise ValueError("Use @step/filename from a declared dependency")
        seen.add(name)
        yield name, dict(entry, values=values), sorted(fields)


def sources(base, entry, fields, prior):
    hashes = {}
    for key in fields:
        value = entry["values"].get(key)
        if not value:
            continue
        if value.startswith("@"):
            step, leaf = value[1:].split("/")
            path = prior[step] / leaf
        else:
            path = base / Path(value).expanduser()
        if path.is_symlink() or not path.exists():
            raise ValueError(f"Missing or linked input {path.name}")
        path = path.resolve(strict=True)
        for part in sorted(path.rglob("*")) if path.is_dir() else [path]:
            if part.is_symlink() or not (part.is_file() or part.is_dir()):
                raise ValueError("Use regular input files")
            if part.is_file():
                hashes[f"{key}/{part.relative_to(path)}"] = digest(part)
        if key == "orca":
            for extra in orca_companions(path):
                hashes[key + extra.suffix] = digest(extra)
        entry["values"][key] = str(path)
    return hashes


SECONDARY = (
    "fields.qvf",
    "training.extxyz",
    "potential.model",
    "crystal.xyz",
    "crystal.inp",
    "settings.json",
    "force-constants.npz",
    "gamma-coupling.npz",
    "COLVAR",
    "ao.dat",
    "elph.npz",
    "casscf.npz",
    "natural.molden",
    "exchange.json",
    "ligand.psf",
    "ligand.prm",
    "bands_hr.dat",
    "committee-a.model",
    "committee-b.model",
)


def orca_companions(output):
    """Files used by the ORCA output reader, in the same folder and with the same stem."""
    for ext in (".json", ".engrad", ".gbw"):
        path = output.with_suffix(ext)
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError("Use regular ORCA companion files")
        if path.is_file():
            yield path
        elif ext != ".gbw":
            raise ValueError(f"Missing ORCA companion file {path.name}")


def verify_outputs(folder, done, protocol):
    """Validate a local or retrieved completed workflow before it can be reused."""
    archive = (
        "trajectory.qvf" if protocol in ("Coupled dynamics", "Learning dynamics") else "results.qvf"
    )
    required = {"results.json", archive}
    if not isinstance(done, dict) or not required <= done.keys() <= required.union(SECONDARY):
        raise ValueError("Missing or unexpected workflow result files")
    for leaf, sha in done.items():
        p = folder / leaf
        if p.is_symlink() or not p.is_file() or digest(p) != sha:
            raise ValueError(f"Changed output in {folder.name}: {leaf}")


def checkpoint(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(encoded(data))
    Path(f.name).replace(path)


def execute(spec, dest, plan, charge, mult, target="Local", resume=False):
    source = Path(spec).resolve(strict=True)
    root = Path(dest).absolute()
    config = json.loads(source.read_text())
    order = list(steps(config))
    if target != "Local":
        from .batch import targets

        if target not in targets():
            raise ValueError("Unknown workflow target")
        from vibe_cp2k_site import experiment

        return experiment(source, root, plan, charge, mult, target, resume)
    multi = "steps" in config
    if root.is_symlink() or (root.exists() and not resume):
        raise ValueError("Choose a new workflow directory or resume")
    if multi:
        root.mkdir(exist_ok=resume)
    prior = {}
    results = {}
    for name, item, fields in order:
        folder = root / name if multi else root
        receipt = folder / "checkpoint.json"
        files = sources(source.parent, item, fields, prior)
        key = hashlib.sha256(
            encoded(
                [
                    item,
                    files,
                    charge,
                    mult,
                    [digest(prior[dep] / "checkpoint.json") for dep in item.get("needs", [])],
                ]
            )
        ).hexdigest()
        if (
            any(
                (folder / f).is_symlink()
                for f in (
                    "request.json",
                    "checkpoint.json",
                    "results.json",
                    "results.qvf",
                    "trajectory.qvf",
                    "steps.sqlite",
                )
            )
            or folder.is_symlink()
        ):
            raise ValueError("Linked step directory")
        if folder.exists():
            if not resume or not receipt.is_file():
                raise ValueError(f"Unrecognized step folder {name}")
            previous = json.loads(receipt.read_text())
            if previous["key"] != key:
                raise ValueError(f"Workflow inputs changed at {name}")
            if previous.get("done"):
                verify_outputs(folder, previous["done"], item["protocol"])
                results[name] = json.loads((folder / "results.json").read_text())
                prior[name] = folder
                continue
            if item["protocol"] not in ("Coupled dynamics", "Learning dynamics"):
                old = Path(tempfile.mkdtemp(dir=folder.parent, prefix=f".{name}-partial-"))
                folder.rename(old / "attempt")
        folder.mkdir(exist_ok=True)
        checkpoint(receipt, {"key": key})
        specfile = folder / "request.json"
        checkpoint(specfile, item)
        results[name] = run(specfile, folder, plan, charge, mult, prepared=True)
        outputs = [
            "results.json",
            "trajectory.qvf"
            if item["protocol"] in ("Coupled dynamics", "Learning dynamics")
            else "results.qvf",
        ]
        outputs.extend(
            k for k in SECONDARY if (folder / k).is_file() and not (folder / k).is_symlink()
        )
        checkpoint(receipt, {"key": key, "done": {k: digest(folder / k) for k in outputs}})
        prior[name] = folder
    if not multi:
        return next(iter(results.values()))
    report = {"steps": list(results), "results": results}
    checkpoint(root / "results.json", report)
    return report
