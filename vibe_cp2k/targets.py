"""Public desktop routing protocol. Backend selection stays in the site adapter."""

import importlib
import re
from pathlib import Path


def _site():
    try:
        return importlib.import_module("vibe_cp2k_site")
    except ModuleNotFoundError as e:
        if e.name != "vibe_cp2k_site":
            raise
        return None


def targets():
    site = _site()
    choices = ["Local", *(site.queue_targets() if site else ())]
    if any(not isinstance(x, str) or not x.strip() for x in choices) or len(set(choices)) != len(
        choices
    ):
        raise ValueError("Provide unique, nonempty execution targets distinct from Local")
    return choices


def adapter(target):
    if target == "Local" or target not in targets():
        raise ValueError(f"Unknown remote CP2K target: {target}")
    return _site()


def profile(target):
    """Unknown/older remote builds never inherit the laptop's native QVF flag."""
    site = adapter(target)
    query = getattr(site, "cp2k_profile", None)
    if query is None:
        return {}
    data = query(target)
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError("Expected CP2K execution profile version 1")
    public = {"version": 1}
    for key in (
        "native_qvf",
        "signed_bse",
        "ao_response",
        "projected_dfet",
        "mo_molden_nlumo",
        "mo_kp_export",
        "mo_kp_spinors",
    ):
        if key in data and type(data[key]) is not bool:
            raise ValueError(f"Invalid capability {key} for {target}")
        if key in data:
            public[key] = data[key]
    for key in ("cpus_per_node", "min_memory_mb", "max_memory_mb", "max_minutes"):
        if key in data and (type(data[key]) is not int or data[key] < 1):
            raise ValueError(f"Invalid resource limit {key} for {target}")
        if key in data:
            public[key] = data[key]
    if public.get("max_memory_mb", public.get("min_memory_mb", 1)) < public.get("min_memory_mb", 1):
        raise ValueError(f"Inconsistent memory limits for {target}")
    return public


def validate(target, plan, nodes=1):
    if target == "Local":
        plan.validate()
        return
    p = profile(target)
    if (
        any(
            type(n) is not int or n < 1
            for n in (nodes, plan.ranks, plan.threads, plan.mem_mb, plan.minutes)
        )
        or plan.ranks % nodes
    ):
        raise ValueError("Check MPI ranks per node, threads, memory and wall time")
    if (
        p.get("cpus_per_node")
        and plan.ranks // nodes * plan.threads > p["cpus_per_node"]
        or p.get("min_memory_mb", 0) > plan.mem_mb
        or p.get("max_memory_mb", plan.mem_mb) < plan.mem_mb
        or p.get("max_minutes", plan.minutes) < plan.minutes
    ):
        raise ValueError(f"Job exceeds resource limits or is below minimum memory on {target}")


def check(folder, plan, target):
    from .provenance import input_text, orbital_requests

    folder = Path(folder)
    site = adapter(target)
    body = input_text(folder / "calculation.inp")
    matches = re.findall(r"(?im)^[ \t]*#[ \t]*VIBE_CP2K[ \t]+NODES[ \t]+(\d+)[ \t]*$", body)
    if len(matches) > 1:
        raise ValueError("Specify a single node count")
    validate(target, plan, int(matches[0]) if matches else 1)
    if any(tag == "QVF" for tag, _ in orbital_requests(body)) and not profile(target).get(
        "native_qvf"
    ):
        raise ValueError(f"{target} does not advertise native QVF. Select Portable or Automatic.")
    site.check(folder, plan, target)
    return site


def submit(folder, plan, target, source, name):
    folder = Path(folder)
    site = check(folder, plan, target)
    if hasattr(site, "submit_desktop"):
        return site.submit_desktop(folder, plan, target, source, name)
    return site.submit(folder, plan, target, name)
