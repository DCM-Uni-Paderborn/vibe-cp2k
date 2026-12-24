"""Model for the shared, lossless CP2K form and source editor."""

import re
from collections import defaultdict
from functools import lru_cache
from importlib.resources import files

from . import schema
from .fields import DEFAULTS, FIELDS
from .inputs import DATA, _index
from .runtime import check_text, limits


def script():
    return files("vibe_cp2k").joinpath("editor.js").read_text()


@lru_cache(maxsize=2)
def branches(signature):
    tree = defaultdict(list)
    for key in schema.catalog()["paths"]:
        tree[key.rpartition("/")[0]].append(key)
    return tree


def children(path):
    path = path.upper().replace("&", "")
    tree = branches(tuple(schema.fingerprint()))
    items = []
    for key in tree.get(path, ()):
        name = key.rpartition("/")[2]
        record = schema.details(key)
        items.append({"name": name, "path": key, "nested": key.replace("&", "") in tree, **record})
    return items


def libraries(potentials):
    return sorted(
        p.name
        for p in DATA.iterdir()
        if p.is_file()
        and (
            ("POTENTIAL" in p.name)
            if potentials
            else ("BASIS" in p.name and not p.name.endswith(".md"))
        )
    )


def choices(element, basis_file, potential_file, basis):
    # This endpoint serves only the programs' installed parameter tables.
    valence = set()
    orbital = set()
    for filename in basis_file:
        if filename not in libraries(False):
            continue
        table = _index(filename)
        for (symbol, _), names in table.items():
            if symbol == element:
                orbital.update(names)
        for name in table.get((element, basis.upper()), ()):
            if match := re.search(r"-q(\d+)$", name, re.IGNORECASE):
                valence.add(match[1])
    pots = set()
    if potential_file in libraries(True):
        for (symbol, _), names in _index(potential_file).items():
            if symbol != element:
                continue
            if valence and not any(
                re.search(r"-q(" + "|".join(valence) + r")$", n, re.IGNORECASE) for n in names
            ):
                continue
            if "GTH" in basis.upper() and "ALL" in names:
                continue
            pots.update(names)
    return {"basis": sorted(orbital), "potentials": sorted(pots), "valence": sorted(valence)}


# Keep the guided form for uncomplicated edits. Changes to the section layout,
# comments, external data or units use a lossless, structure-linked template.
SCALARS = {
    "GLOBAL/PRINT_LEVEL": "printing",
    "GLOBAL/WALLTIME": "walltime",
    "GLOBAL/SEED": "seed",
    "FORCE_EVAL/STRESS_TENSOR": "stress",
    "FORCE_EVAL/EIP/EIP_MODEL": "eip",
    "FORCE_EVAL/DFT/MGRID/CUTOFF": "cutoff",
    "FORCE_EVAL/DFT/MGRID/REL_CUTOFF": "rel_cutoff",
    "FORCE_EVAL/DFT/SCF/EPS_SCF": "eps",
    "FORCE_EVAL/DFT/SCF/MAX_SCF": "max_scf",
    "FORCE_EVAL/DFT/LS_SCF/EPS_SCF": "eps",
    "FORCE_EVAL/DFT/LS_SCF/MAX_SCF": "max_scf",
    "FORCE_EVAL/DFT/SCF/OT/MINIMIZER": "minimizer",
    "FORCE_EVAL/DFT/SCF/OT/PRECONDITIONER": "preconditioner",
    "FORCE_EVAL/DFT/SCF/ADDED_MOS": "mos",
    "FORCE_EVAL/DFT/SCF/MIXING/METHOD": "mixing",
    "FORCE_EVAL/DFT/SCF/SMEAR/METHOD": "smear",
    "FORCE_EVAL/DFT/POISSON/POISSON_SOLVER": "poisson",
    "MOTION/MD/STEPS": "steps",
    "MOTION/MD/TIMESTEP": "dt",
    "MOTION/MD/TEMPERATURE": "temp",
    "MOTION/PINT/NUM_STEPS": "steps",
    "MOTION/PINT/TEMP": "temp",
    "MOTION/PINT/DT": "dt",
    "MOTION/GEO_OPT/MAX_ITER": "iterations",
    "MOTION/CELL_OPT/MAX_ITER": "iterations",
    "MOTION/GEO_OPT/OPTIMIZER": "optimizer",
    "MOTION/CELL_OPT/OPTIMIZER": "optimizer",
}
BASIC = set(SCALARS) | {
    "GLOBAL/RUN_TYPE",
    "FORCE_EVAL/METHOD",
    "FORCE_EVAL/DFT/QS/METHOD",
    "FORCE_EVAL/DFT/CHARGE",
    "FORCE_EVAL/DFT/MULTIPLICITY",
    "FORCE_EVAL/DFT/UKS",
    "FORCE_EVAL/DFT/XC/&XC_FUNCTIONAL",
    "FORCE_EVAL/SUBSYS/KIND/BASIS_SET",
    "FORCE_EVAL/SUBSYS/KIND/POTENTIAL",
    "MOTION/MD/ENSEMBLE",
    "MOTION/PINT/P",
}


def layout(text):
    """Return original line positions, including repeated sections. Never reserialize values."""
    lines = text.splitlines()
    stack = []
    geometry = {}
    keys = {}
    for i, raw in enumerate(lines):
        line = raw.strip()
        if not line or line[0] in "#!@":
            continue
        name = line.split()[0].upper()
        if name == "&END":
            if not stack:
                raise ValueError(f"Line {i + 1}: unexpected &END")
            section, start = stack.pop()
            tail = line[4:].split("!")[0].split("#")[0].strip().upper()
            if tail and tail != section:
                raise ValueError(f"Line {i + 1}: expected &END {section}")
            if [x[0] for x in stack] == ["FORCE_EVAL", "SUBSYS"] and section in ("COORD", "CELL"):
                if section in geometry:
                    raise ValueError(
                        "Multiple subsystems. Use a template with explicit links for the primary geometry."
                    )
                geometry[section] = (start, i + 1)
        elif name.startswith("&"):
            stack.append((name[1:], i))
        else:
            keys[i] = "/".join([s[0] for s in stack] + [name])
    if stack:
        raise ValueError(f"Missing &END {stack[-1][0]}")
    return lines, geometry, keys


def compatibility(text):
    """Check explicit conflicts in a single, fully expanded force evaluation."""
    if re.search(r"(?m)^\s*@|\$", text):
        return
    code = re.sub(r"(?m)[!#].*$", "", text.upper())
    if len(re.findall(r"(?m)^\s*&FORCE_EVAL\b", code)) != 1:
        return

    def enabled(key):
        return re.search(r"(?m)^[ \t]*&" + key + r"[ \t]*(?:ON|TRUE|T|\.TRUE\.)?[ \t]*$", code)

    if enabled("OT") and (enabled("SMEAR") or enabled("KPOINTS") or enabled("BAND_STRUCTURE")):
        raise ValueError("For smearing or a k-point calculation use diagonalization instead of OT")
    if enabled("KPOINTS") and enabled("MO_CUBES") and not enabled("SOC"):
        raise ValueError("The orbital grid export needs a Γ-only calculation without &KPOINTS")
    if re.search(r"(?m)^\s*METHOD\s+EIP\b", code) and re.search(
        r"(?m)^\s*RUN_TYPE\s+ENERGY(_FORCE)?\b", code
    ):
        raise ValueError("EIP single points are unavailable. Use MD.")
    for kind in re.split(r"(?m)^\s*&KIND\s+", code)[1:]:
        block = re.split(r"(?m)^\s*&END\b", kind)[0]
        q = re.findall(r"(?m)^\s*(?:BASIS_SET\s+(?:ORB\s+)?|POTENTIAL\s+)\S+-Q(\d+)\b", block)
        if len(set(q)) > 1:
            raise ValueError(f"{kind.split()[0]} has conflicting basis and potential valences")


def commit(original, text, values):
    compatibility(text)
    if text == original:
        return {"values": {}, "message": "No changes."}
    before, old_geo, old_keys = layout(original)
    after, new_geo, new_keys = layout(text)
    if set(new_geo) != {"COORD", "CELL"} or old_geo.keys() != new_geo.keys():
        raise ValueError("Keep the linked &COORD and &CELL. Use Export to save a standalone input.")
    for key in old_geo:
        if before[slice(*old_geo[key])] != after[slice(*new_geo[key])]:
            raise ValueError(
                f"Change {key} in the structure or cell controls. Export keeps your standalone edits."
            )
    changes = {}
    config = DEFAULTS | {k: v for k, v in values.items() if k in DEFAULTS}
    direct = (
        not any(
            config.get(k)
            for k in (
                "extra",
                "extra_force",
                "extra_motion",
                "extra_dft",
                "extra_global",
                "xml_settings",
            )
        )
        and config["method"] != "Template"
    )
    if direct and len(before) == len(after):
        for i, (a, b) in enumerate(zip(before, after, strict=True)):
            if a == b:
                continue
            path = old_keys.get(i)
            field = SCALARS.get(path)
            if (
                not field
                or path != new_keys.get(i)
                or field in changes
                or len(b.split()) != 2
                or a.split()[0] != b.split()[0]
            ):
                break
            spec = next(f for f in FIELDS if f["key"] == field)
            if not all(config[k] in vs for k, vs in spec["when"].items()):
                break
            if field == "eps" and config["outer"] == "On":
                break
            value = b.split()[1]
            if spec["options"] and value not in spec["options"]:
                break
            if spec["kind"] == "number":
                try:
                    value = type(spec["default"])(value)
                except ValueError:
                    break
            changes[field] = value
        else:
            if changes:
                return {"values": changes, "message": "Updated " + ", ".join(changes)}
    # Avoid replacing unrelated atoms or losing MM type labels.
    start, end = new_geo["COORD"]
    from .core import SYMBOL_TO_Z

    types = [line.split()[0] for line in after[start + 1 : end - 1] if line.strip()]
    mapping = {el: el for el in SYMBOL_TO_Z}
    for block in re.split(r"(?im)^\s*&KIND\s+", text)[1:]:
        el = re.search(r"(?im)^\s*ELEMENT\s+(\w+)", re.split(r"(?im)^\s*&END\b", block)[0])
        if el:
            mapping[block.split()[0]] = el[1].capitalize()
    if any(label not in mapping for label in types):
        raise ValueError("Specify ELEMENT for each custom KIND to keep the atom labels linked.")
    atom_types = (
        " ".join(f"{mapping[t]}={t}" for t in types) if any(t != mapping[t] for t in types) else ""
    )
    for key, (a, b) in sorted(new_geo.items(), key=lambda pair: pair[1][0], reverse=True):
        after[a:b] = ["{{" + key + "}}"]
    if after and after[0].startswith("# Initial packing with "):
        after.pop(0)
    if after and after[0].startswith("# Isolated molecule centered"):
        after.pop(0)
    return {
        "values": {
            "method": "Template",
            "template": "\n".join(after),
            "atom_types": atom_types,
            "xml_settings": "",
        },
        "message": "Saved as a linked template. Current coordinates and cell are inserted at preview and run time.",
    }


def request(data):
    try:
        action = data["action"]
        if action == "start":
            return {
                "revision": schema.catalog()["revision"],
                "basic": sorted(BASIC),
                "limits": list(limits()),
                "basisFiles": libraries(False),
                "potentialFiles": libraries(True),
                "root": children(""),
            }
        if action == "children":
            return {"items": children(data["path"])}
        if action == "search":
            return schema.search(data["query"], max(0, int(data.get("offset", 0))))
        if action == "choices":
            return choices(data["element"], data["files"], data["pot"], data["basis"])
        if action == "check":
            compatibility(data["text"])
            return {"message": check_text(data["text"])}
        if action == "commit":
            return commit(data["original"], data["text"], data["values"])
        raise ValueError("Unknown editor operation")
    except (ValueError, TypeError, KeyError, OSError, RuntimeError) as error:
        return {"error": str(error)}
