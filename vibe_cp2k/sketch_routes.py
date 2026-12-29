"""HTTP endpoints served only while the optional writer is installed."""

from typing import Any, Literal

from fastapi import HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field
from vibesketcher.document import JobSpec


class CP2KToolRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["check", "template", "apply"]
    text: str
    path: str = ""
    value: str = ""


class PeriodicCP2KRequest(BaseModel):
    execution: str = "Local"
    model_config = ConfigDict(extra="forbid")
    structure: str
    revision: int
    spec: JobSpec
    minutes: int = Field(ge=1)
    submit: bool = False


class NativeCP2KRequest(BaseModel):
    execution: str = "Local"
    model_config = ConfigDict(extra="forbid")
    name: str
    ranks: int = Field(ge=1)
    threads: int = Field(ge=1)
    memory: int = Field(ge=1)
    minutes: int = Field(ge=1)


def routes(router, entry_or_404):
    @router.get("/cp2k-editor.js", tags=["inputs"])
    def cp2k_editor_code() -> Response:
        from vibe_cp2k.editor import script

        return Response(script(), media_type="application/javascript")

    @router.post("/cp2k-editor", tags=["inputs"])
    def cp2k_editor(data: dict[str, Any]) -> dict[str, Any]:
        from vibe_cp2k.editor import request

        if data.get("action") == "workflows":
            from .regions import sketch_geometry
            from .workflows import desktop, snapshot

            try:
                shape, charge, mult = sketch_geometry(
                    data, entry_or_404(data["identifier"]).document
                )
                return desktop(
                    snapshot(shape, data["values"], charge, mult, data["ranks"], data["threads"])
                )
            except (TypeError, ValueError, RuntimeError, OSError, KeyError) as exc:
                return {"error": str(exc)}
        if data.get("action") in ("regions", "apply_regions"):
            from .regions import sketch

            try:
                return sketch(data, entry_or_404(data["identifier"]).document)
            except (TypeError, ValueError, RuntimeError, OSError, KeyError) as exc:
                return {"error": str(exc)}
        return request(data)

    @router.get("/cp2k-inputs", tags=["queue"])
    def cp2k_catalog() -> dict[str, Any]:
        from vibe_cp2k.fields import installed_fields
        from vibe_cp2k.native import catalog
        from vibe_cp2k.schema import catalog as schema_catalog
        from vibe_cp2k.schema import topics

        from .targets import profile, targets

        return {
            **catalog(),
            "targets": {name: profile(name) for name in targets() if name != "Local"},
            "topics": topics(),
            "fields": installed_fields(),
            "revision": schema_catalog()["revision"],
        }

    @router.get("/cp2k-keywords", tags=["inputs"])
    def cp2k_keywords(query: str = "", offset: int = 0) -> dict[str, Any]:
        from vibe_cp2k.schema import search, summary

        result = search(query, max(0, offset))
        for item in result["items"]:
            item["help"] = summary(item)
        return result

    @router.post("/cp2k-tools", tags=["inputs"])
    def cp2k_tools(request: CP2KToolRequest) -> dict[str, str]:
        from vibe_cp2k.edit import make_template
        from vibe_cp2k.runtime import check_text
        from vibe_cp2k.schema import upsert

        try:
            if request.action == "check":
                return {"text": check_text(request.text)}
            if request.action == "template":
                return {"text": make_template(request.text)}
            return {"text": upsert(request.text, request.path, request.value)}
        except (ValueError, RuntimeError, OSError) as exc:
            raise HTTPException(422, {"errors": [str(exc)]}) from exc

    @router.post("/documents/{identifier}/cp2k-periodic", tags=["inputs"])
    def cp2k_periodic(identifier: str, request: PeriodicCP2KRequest) -> dict[str, str]:
        from vibe_cp2k.sketch import periodic

        document = entry_or_404(identifier).document
        if request.revision != document.revision:
            raise HTTPException(409, {"errors": ["Document changed, refresh and try again"]})
        solid = next((s for s in document.periodic_structures if s.id == request.structure), None)
        if (
            solid is None
            or not request.spec.engine_settings
            or set(request.spec.engine_settings) != {"cp2k"}
        ):
            raise HTTPException(422, {"errors": ["Select a periodic structure and CP2K settings"]})
        try:
            return periodic(solid, request.spec, request.minutes, request.submit, request.execution)
        except (ValueError, RuntimeError, OSError) as exc:
            raise HTTPException(422, {"errors": [str(exc)]}) from exc

    @router.post("/cp2k-inputs", tags=["queue"])
    def cp2k_submit(request: NativeCP2KRequest) -> dict[str, str]:
        from vibe_cp2k.native import submit_to
        from vibe_cp2k.runtime import Plan

        try:
            plan = Plan(request.ranks, request.threads, request.memory, request.minutes)
            return {"job": submit_to(request.name, plan, "vibe-sketcher", request.execution)}
        except (ValueError, RuntimeError, OSError) as exc:
            raise HTTPException(422, {"errors": [str(exc)]}) from exc
