"""An immutable local library. Only CP2K loads executable model content."""

import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from .potentials import inspect_model

FAMILIES = ("MACE", "DeepMD", "NequIP", "Allegro", "SKALA")


def root():
    base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
    return (
        Path(os.environ.get("VIBE_CP2K_MODELS", base / "vibe-cp2k/models")).expanduser().absolute()
    )


def entry(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", name):
        raise ValueError("Choose a simple model identifier")
    return root() / (name + ".json")


def register(name, source, method=None):
    """Pin one trusted file, without deserializing its weights or overwriting a pin."""
    record = entry(name)
    source = Path(source)
    if not source.is_file() or source.is_symlink() or not source.stat().st_size:
        raise ValueError("Choose a regular nonempty model file")
    info = inspect_model(source)
    method = method or info.get("method") or ("SKALA" if source.suffix == ".fun" else None)
    if method not in FAMILIES or method != info.get("method", method):
        raise ValueError("Check model family and metadata")
    if method == "SKALA" and source.suffix != ".fun":
        raise ValueError("Choose a SKALA .fun file")
    info.update(method=method, name=name)
    base = root()
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    suffix = ".fun" if method == "SKALA" else ".pt2" if source.suffix == ".pt2" else ".pth"
    info["suffix"] = suffix
    blob = base / (info["sha256"] + suffix)
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        if not blob.exists():
            copy = Path(tmp) / "weights"
            shutil.copyfile(source, copy)
            copy.chmod(0o400)
            try:
                os.link(copy, blob)
            except FileExistsError:
                pass
        verify(info, blob)
        meta = Path(tmp) / "metadata"
        meta.write_text(json.dumps(info, sort_keys=True, allow_nan=False))
        os.link(meta, record)
    return info


def verify(info, path):
    if path.is_symlink() or not path.is_file() or inspect_model(path)["sha256"] != info["sha256"]:
        raise ValueError("Registered weights missing or changed")
    return path


def library():
    return [
        json.loads(p.read_text())
        for p in sorted(root().glob("*.json"))
        if p.is_file() and not p.is_symlink()
    ]


def resolve(name, method):
    if not name.startswith("@"):
        return name
    info = json.loads(entry(name[1:]).read_text())
    if method != info["method"] or not re.fullmatch("[0-9a-f]{64}", info["sha256"]):
        raise ValueError("Check model identifier and family")
    suffix = info["suffix"]
    if suffix not in (".fun", ".pt2", ".pth"):
        raise ValueError("Check registered model extension")
    blob = root() / (info["sha256"] + suffix)
    return str(verify(info, blob))


def stage(name, folder):
    """Copy the exact registered bytes alongside an input for remote submission."""
    info = json.loads(entry(name).read_text())
    source = Path(resolve("@" + name, info["method"]))
    dest = Path(folder) / source.name
    with source.open("rb") as f, dest.open("xb") as g:
        shutil.copyfileobj(f, g)
    return verify(info, dest)


def prepare(text, folder):
    """Stage only hash-selected weights, never a path taken from an input deck."""
    for digest, suffix in re.findall(
        r"(?im)^[ \t]*(?:POT_FILE_NAME|MODEL)[ \t]+([a-f0-9]{64})\.(pth|fun|pt2)[ \t]*$", text
    ):
        leaf = f"{digest}.{suffix}"
        dest = Path(folder) / leaf
        info = {"sha256": digest}
        if os.path.lexists(dest):
            verify(info, dest)
            continue
        src = verify(info, root() / leaf)
        with tempfile.TemporaryDirectory(dir=folder) as work:
            tmp = Path(work) / leaf
            shutil.copyfile(src, tmp)
            verify(info, tmp)
            os.link(tmp, dest)
