"""Opt-in extension for Sketcher's versioned document API."""

import json

from pydantic import Field
from vibesketcher import extension_api as api

from .sketch import writer


class Deck(api.Options):
    structure: str = Field(
        "", description="Species or periodic structure ID. Leave blank for a single 3D structure."
    )
    settings: str = Field("{}", description="CP2K generator settings as JSON")
    ranks: int = Field(1, ge=1, description="MPI ranks")
    target: str = Field(
        "Local", description="Execution profile used to select compatible print keys"
    )


def render(document, options):
    from .generator import build
    from .regions import sketch_geometry

    try:
        selected = [
            (key, item.id)
            for key, items in (
                ("solid", document.periodic_structures),
                ("species", document.species),
            )
            for item in items
            if (key == "solid" or item.conformers)
            and (not options.structure or item.id == options.structure)
        ]
        if len(selected) != 1:
            raise ValueError(
                "Select exactly one ordered periodic structure or molecule with a 3D conformer by ID"
            )
        key, identifier = selected[0]
        from .api import settings as validate

        settings = validate(json.loads(options.settings))
        shape, charge, mult = sketch_geometry(
            {key: identifier, "document_revision": document.revision}, document
        )
        return build(shape, settings, charge, mult, ranks=options.ranks, target=options.target)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        raise api.Refused(str(exc)) from exc


def export(document, options):
    return render(document, options).encode()


def preview(document, selection, options):
    return api.Report("CP2K input", text=render(document, options))


extension = api.Extension(
    name="vibe-cp2k",
    title="CP2K",
    api="1",
    exporters=(api.Exporter("input", "CP2K input", "inp", "text/plain", export, options=Deck),),
    commands=(
        api.Command(
            "preview",
            "Preview CP2K input",
            preview,
            options=Deck,
            description="Generate a CP2K deck from the current molecular conformer or periodic structure.",
        ),
    ),
    writers=(writer(),),
)
