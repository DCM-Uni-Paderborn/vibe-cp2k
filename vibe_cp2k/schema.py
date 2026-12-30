"""Look up sections, defaults, units and keywords from the installed CP2K binary."""

import gzip
import json
import os
import re
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree as ET

from .runtime import ENGINE, LOCAL, SUITE, sirius_engine, spinor_engine

MO_KP_SPINORS = "FORCE_EVAL/DFT/PRINT/MO_KP/SPINORS"

CACHE = Path(
    os.environ.get(
        "VIBE_CP2K_CACHE",
        SUITE / "share/vibe-cp2k"
        if LOCAL
        else Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "vibe-cp2k",
    )
)
PREFIX = SUITE.parent / (
    "cp2k-portable"
    if (SUITE.parent / "cp2k-portable/CP2K_REVISION").is_file()
    else "cp2k-master-tblite"
)
EXAMPLES = (
    "GLOBAL/RUN_TYPE",
    "FORCE_EVAL/METHOD",
    "FORCE_EVAL/DFT/MGRID/REL_CUTOFF",
    "FORCE_EVAL/DFT/SCF/EPS_SCF",
    "FORCE_EVAL/DFT/SCF/OT/MINIMIZER",
    "MOTION/MD/TIMESTEP",
    "FORCE_EVAL/DFT/PRINT/&E_DENSITY_CUBE",
    "FORCE_EVAL/DFT/PRINT/&ELF_CUBE",
)


def supports_qvf(paths):
    return all(
        "FORCE_EVAL/DFT/PRINT/" + key in paths
        for key in ("&QVF", "QVF/ORBITALS", "QVF/DENSITY_MATRIX", "QVF/SPINORS")
    )


def fingerprint():
    if not ENGINE.is_file():
        raise ValueError("Select an installed CP2K with CP2K_EXECUTABLE")
    companion = sirius_engine()
    from . import response_io

    overlay = response_io.fingerprint()
    if companion != ENGINE:
        paths = [companion, *sorted(companion.parent.glob("libcp2k.*"))]
        for path in paths:
            if path.is_file():
                stat = path.stat()
                overlay.extend((str(path), stat.st_mtime_ns, stat.st_size))
    if not LOCAL or not (PREFIX / "CP2K_REVISION").is_file() or ENGINE != SUITE / "bin/cp2k":
        special = spinor_engine()
        return [
            6,
            *overlay,
            str(ENGINE),
            ENGINE.stat().st_mtime_ns,
            ENGINE.stat().st_size,
            str(special),
            special.stat().st_mtime_ns if special else None,
        ]
    files = [ENGINE, PREFIX / "bin/cp2k.psmp", PREFIX / "lib/libcp2k.dylib"]
    if special := spinor_engine():
        files.append(special)
    return [
        7,
        *overlay,
        *(p.stat().st_mtime_ns for p in files),
        (PREFIX / "CP2K_REVISION").read_text().strip(),
    ]


def read_xml(xml):
    # Repeated sections (XC, print keys, etc.) share identical descriptions.
    root = ET.parse(xml).getroot()
    paths = {}
    entries = []
    seen = {}

    def add(path, node, section=False):
        param = node.find("SECTION_PARAMETERS") if section else node
        data = param.find("DATA_TYPE") if param is not None else None
        kind = data.get("kind") if data is not None else "section"
        choices = (
            {
                x.findtext("NAME"): x.findtext("DESCRIPTION", "")
                for x in data.findall("ENUMERATION/ITEM")
            }
            if data is not None
            else {}
        )
        if kind == "logical":
            choices = {"T": "On", "F": "Off"}
        record = {
            "kind": kind,
            "description": node.findtext("DESCRIPTION", "").strip(),
            "unit": param.findtext("DEFAULT_UNIT", "") if param is not None else "",
            "default": param.findtext("DEFAULT_VALUE", "") if param is not None else "",
            "usage": param.findtext("USAGE", "") if param is not None else "",
            "options": choices,
            "aliases": [tag.text for tag in node.findall("NAME")[1:]],
            "repeats": node.get("repeats") == "yes",
            "count": data.findtext("N_VAR", "") if data is not None else "",
        }
        sig = json.dumps(record, ensure_ascii=False)
        if sig not in seen:
            seen[sig] = len(entries)
            entries.append(record)
        paths[path.upper()] = seen[sig]

    def visit(node, prefix):
        for sub in node:
            if sub.get("removed") == "yes":
                continue
            if sub.tag == "SECTION":
                add(prefix + "&" + sub.findtext("NAME"), sub, True)
                visit(sub, prefix + sub.findtext("NAME") + "/")
            elif sub.tag in ("KEYWORD", "DEFAULT_KEYWORD"):
                add(prefix + sub.findtext("NAME"), sub)

    visit(root, "")
    if not paths or "GLOBAL/RUN_TYPE" not in paths:
        raise ValueError("Invalid CP2K XML input reference")
    return {
        "revision": root.findtext("COMPILE_REVISION"),
        "version": root.findtext("CP2K_VERSION"),
        "paths": paths,
        "entries": entries,
    }


@lru_cache(maxsize=1)
def _load(signature):
    CACHE.mkdir(parents=True, exist_ok=True)
    file = CACHE / "input.json.gz"
    try:
        with gzip.open(file, "rt") as stream:
            catalog = json.load(stream)
        if catalog["fingerprint"] == list(signature):
            return catalog
    except (OSError, ValueError, KeyError, EOFError):
        pass
    with tempfile.TemporaryDirectory(dir=CACHE, prefix="xml-") as work:
        subprocess.run(
            [str(ENGINE), "--xml"],
            cwd=work,
            timeout=90,
            check=True,
            capture_output=True,
            env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
        )
        data = read_xml(Path(work) / "cp2k_input.xml")
        special = sirius_engine()
        if special != ENGINE:
            other = Path(work) / "magnetic"
            other.mkdir()
            subprocess.run(
                [special, "--xml"],
                cwd=other,
                timeout=90,
                check=True,
                capture_output=True,
                env={**os.environ, "OMP_NUM_THREADS": "1"},
            )
            extra = read_xml(other / "cp2k_input.xml")
            # A different PW_DFT engine must advertise its own magnetic extension.
            data["paths"].pop("FORCE_EVAL/PW_DFT/SITE_MOMENT", None)
            for key, idx in extra["paths"].items():
                if key not in data["paths"] and key.startswith(
                    (
                        "FORCE_EVAL/PW_DFT/",
                        "FORCE_EVAL/DFT/PRINT/&SOC_SPINORS",
                        "FORCE_EVAL/DFT/PRINT/SOC_SPINORS/",
                    )
                ):
                    data["paths"][key] = len(data["entries"])
                    data["entries"].append(extra["entries"][idx])
        special = spinor_engine()
        if special and (
            os.environ.get("CP2K_SPINOR_EXECUTABLE") or MO_KP_SPINORS not in data["paths"]
        ):
            other = Path(work) / "spinors"
            other.mkdir()
            subprocess.run(
                [special, "--xml"],
                cwd=other,
                timeout=90,
                check=True,
                capture_output=True,
                env={**os.environ, "OMP_NUM_THREADS": "1"},
            )
            extra = read_xml(other / "cp2k_input.xml")
            if MO_KP_SPINORS not in extra["paths"] and os.environ.get("CP2K_SPINOR_EXECUTABLE"):
                raise ValueError("CP2K_SPINOR_EXECUTABLE does not support MO_KP SPINORS")
            if MO_KP_SPINORS in extra["paths"]:
                data["paths"][MO_KP_SPINORS] = len(data["entries"])
                data["entries"].append(extra["entries"][extra["paths"][MO_KP_SPINORS]])
        from . import response_io

        response_io.add_schema(data, Path(work))
        data["fingerprint"] = list(signature)
        temp = Path(work) / file.name
        with gzip.open(temp, "wt", compresslevel=3) as stream:
            json.dump(data, stream, separators=(",", ":"), ensure_ascii=False)
        temp.replace(file)
    return data


def catalog():
    return _load(tuple(fingerprint()))


def details(path):
    data = catalog()
    key = path.upper()
    if key not in data["paths"]:
        raise ValueError(f"Unknown CP2K path: {path}")
    return data["entries"][data["paths"][key]]


def topics():
    """Expose the installed top-level sections and common nested starting points."""
    paths = catalog()["paths"]
    preferred = [
        "GLOBAL",
        "FORCE_EVAL",
        "FORCE_EVAL/DFT",
        *(
            "FORCE_EVAL/DFT/" + name
            for name in [
                "QS",
                "SCF",
                "LS_SCF",
                "ALMO_SCF",
                "MGRID",
                "XC",
                "XC/XC_FUNCTIONAL",
                "POISSON",
                "KPOINTS",
                "PRINT",
                "RELATIVISTIC",
                "ACTIVE_SPACE",
                "AO_RESPONSE",
                "REAL_TIME_PROPAGATION",
                "EXCITED_STATES",
                "EFIELD",
                "PERIODIC_EFIELD",
                "XAS",
                "SCCS",
                "AUXILIARY_DENSITY_MATRIX_METHOD",
            ]
        ),
        *(
            "FORCE_EVAL/" + name
            for name in [
                "SUBSYS",
                "SUBSYS/KIND",
                "PROPERTIES",
                "PRINT",
                "MM",
                "MM/FORCEFIELD",
                "QMMM",
                "EIP",
                "NNP",
                "MIXED",
                "EMBED",
                "BSSE",
                "PW_DFT",
            ]
        ),
        "MOTION",
        "MOTION/GEO_OPT",
        "MOTION/CELL_OPT",
        "MOTION/MD",
        "MOTION/PINT",
        "MOTION/BAND",
        "MOTION/FREE_ENERGY",
        "MOTION/PRINT",
    ]
    preferred.extend(sorted(k[1:] for k in paths if k.startswith("&")))
    # Optional backends such as SIRIUS can leave empty section stubs in the XML.
    parents = {path.rpartition("/")[0] for path in paths}
    return [k for k in dict.fromkeys(preferred) if k in parents]


def search(query="", offset=0, limit=35):
    data = catalog()
    query = query.strip().upper().replace("CP2K_INPUT/", "").replace("%", "/")
    text = query.replace("&", "")
    bits = text.split()
    if text.endswith("/*"):
        prefix = text[:-1]
        hits = sorted(
            k for k in data["paths"] if k.startswith(prefix) and "/" not in k[len(prefix) :]
        )
    elif query:

        def score(key):
            plain = key.replace("&", "")
            return (
                plain != text,
                plain.split("/")[-1] != text,
                not plain.startswith(text + "/"),
                not plain.endswith("/" + text),
                plain.count("/"),
                len(plain),
                plain,
            )

        hits = [k for k in data["paths"] if all(t in k.replace("&", "") for t in bits)]
        hits.sort(key=score)
    else:
        hits = [*EXAMPLES, *(k for k in data["paths"] if "/" not in k)]
    return {
        "revision": data["revision"],
        "total": len(hits),
        "offset": offset,
        "items": [
            {"path": p, **data["entries"][data["paths"][p]]}
            for p in hits[offset : None if limit is None else offset + limit]
        ],
    }


def normalize_path(path):
    """Use [O] to identify a repeated section by parameter and @2 by position."""
    parts = path.strip().upper().replace("%", "/").removeprefix("CP2K_INPUT/").split("/")
    normalized = [re.split(r"\[|@", p)[0] for p in parts[:-1]]
    return "/".join([*normalized, parts[-1]])


def setting(path, value):
    path = path.strip().upper()
    value = value.strip()
    spec = details(normalize_path(path))
    if not value and spec["kind"] != "section":
        raise ValueError("Enter a keyword value")
    if "\n" in value or "\r" in value:
        raise ValueError("Use one value per line")
    if spec["kind"] == "section" and value:
        raise ValueError("This section takes no argument")
    return f"{path} = {value}".rstrip()


def upsert(text, path, value):
    line = setting(path, value)
    lines = text.splitlines()
    for pos, raw in enumerate(lines):
        if raw.partition("=")[0].strip().upper() == path.strip().upper():
            lines[pos] = line
            break
    else:
        lines.append(line)
    return "\n".join(lines)


def summary(record):
    meta = [record["kind"]]
    if record["default"]:
        meta.append("default " + record["default"])
    if record["unit"]:
        meta.append("unit " + record["unit"])
    if record["repeats"]:
        meta.append("repeatable")
    lines = [" · ".join(meta), record["description"], record["usage"]]
    lines.extend(f"{k} — {v}" for k, v in record["options"].items() if v)
    return "\n".join(filter(None, lines))
