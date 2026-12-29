"""Supported Python entry points and portable generator settings for version 1."""

import json
from pathlib import Path

from .core import Atom, Structure
from .generator import build, migrate, options
from .runtime import Plan, capabilities, preflight
from .targets import targets

__all__ = [
    "Atom",
    "Plan",
    "Structure",
    "build",
    "capabilities",
    "load_settings",
    "preflight",
    "read_results",
    "save_settings",
    "settings",
    "targets",
]
SCHEMA = "vibe-cp2k.settings/1"


def settings(document):
    """Load a versioned settings object or migrate the unversioned 0.x mapping."""
    if not isinstance(document, dict):
        raise TypeError("Expected a JSON object")
    if "schema" in document:
        if (
            document["schema"] != SCHEMA
            or set(document) != {"schema", "settings"}
            or not isinstance(document["settings"], dict)
        ):
            raise ValueError(f"Expected {SCHEMA} and a settings object")
        document = document["settings"]
    values = migrate(document)
    options(values)
    return values


def load_settings(path):
    return settings(json.loads(Path(path).read_text(encoding="utf-8")))


def save_settings(path, values):
    """Write a new file without replacing an earlier calculation's settings."""
    data = json.dumps(
        {"schema": SCHEMA, "settings": settings(values)},
        allow_nan=False,
        indent=2,
        ensure_ascii=False,
    )
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(data + "\n")


def read_results(path, name=None):
    """List result quantities or return one series. Requires the QVF reader."""
    try:
        from vibeviewer.qvf import QVFReader
    except ImportError as exc:
        raise RuntimeError(
            "Install the Viewer and QVF dependencies in requirements-desktop.txt to read results"
        ) from exc

    from .results import describe

    with QVFReader(path) as reader:
        return describe(reader, name)
