"""Map ordered molecular subsystems and explicit QM/MM boundary bonds."""

import json
import re

import numpy as np

from .edit import Block, parse
from .quickstep import section


def links(text, qm, n):
    seen = set()
    out = []
    for row in text.splitlines():
        if not row.strip():
            continue
        fields = row.split()
        if len(fields) != 3:
            raise ValueError("Supply atom1 atom2 alpha for each covalent boundary bond")
        i, j = map(int, fields[:2])
        alpha = float(fields[2])
        if i not in qm:
            i, j = j, i
        if (
            not (i in qm and j not in qm and 1 <= j <= n and np.isfinite(alpha) and alpha > 0)
            or (i, j) in seen
        ):
            raise ValueError("Each unique IMOMM boundary bond must connect QM and MM atoms")
        seen.add((i, j))
        out.append(
            section("LINK", "LINK_TYPE IMOMM", f"QM_INDEX {i}", f"MM_INDEX {j}", f"ALPHA {alpha:g}")
        )
    return out


def _blocks(parent, key):
    return [b for b in parent.children if isinstance(b, Block) and b.name.upper() == key]


def mixed(structure, o, charge, mult, ranks):
    from .generator import build

    if o.run not in ("ENERGY", "ENERGY_FORCE") or o.extra or o.multi:
        raise ValueError("Use component settings only for MIXED single points")
    weight = float(o.mix_fraction)
    if not 0 <= weight <= 1:
        raise ValueError("First weight must be between zero and one")
    coord = []
    blocks = []
    for text in (o.mix_first, o.mix_second):
        settings = json.loads(text)
        if (
            not isinstance(settings, dict)
            or settings.get("method", "Quickstep") not in ("FIST", "NNP", "Quickstep", "QMMM")
            or settings.get("extra")
            or settings.get("xml_settings")
        ):
            raise ValueError("Choose one component per input")
        raw = build(
            structure,
            {**settings, "run": o.run, "boundary": o.boundary, "box": o.box},
            charge,
            mult,
            ranks=ranks,
        )
        (env,) = _blocks(parse(raw), "FORCE_EVAL")
        (sys,) = _blocks(env, "SUBSYS")
        shape = [list(b.lines()) for name in ("CELL", "COORD") for b in _blocks(sys, name)]
        if blocks and coord != shape:
            raise ValueError("MIXED requires matching coordinates and cells")
        coord = shape
        blocks.append("\n".join(env.lines()))
    coupling = section(
        "MIXED",
        "MIXING_TYPE GENMIX",
        section(
            "GENERIC",
            "MIXING_FUNCTION w*X+(1-w)*Y",
            "VARIABLES X Y",
            "PARAMETERS w",
            f"VALUES {weight:.15g}",
        ),
    )
    common = section("SUBSYS", *("\n".join(lines) for lines in coord))
    return (
        "\n\n".join(
            [
                section("GLOBAL", "PROJECT calculation", "RUN_TYPE " + o.run, "PRINT_LEVEL MEDIUM"),
                section("MULTIPLE_FORCE_EVALS", "FORCE_EVAL_ORDER 2 3", "MULTIPLE_SUBSYS F"),
                section(
                    "FORCE_EVAL",
                    "METHOD MIXED",
                    coupling,
                    common,
                    section("PRINT", section("FORCES ON")) if o.run == "ENERGY_FORCE" else "",
                ),
                *blocks,
            ]
        )
        + "\n"
    )


def remap(body, groups, symbols, xyz, cell):
    """Reuse a native EMBED mapping. Require explicit atom maps for every component."""
    root = parse(body)
    main, *parts = _blocks(root, "FORCE_EVAL")
    if len(parts) != len(groups) or not parts or not _blocks(main, "EMBED"):
        raise ValueError("Use one atom-index list per embedded FORCE_EVAL")
    for block, ids in zip([main, *parts], [list(range(1, len(symbols) + 1)), *groups], strict=True):
        if (
            not ids
            or any(type(k) != int or not 1 <= k <= len(symbols) for k in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("Use ordered 1-based subsystem atom lists")
        (sys,) = _blocks(block, "SUBSYS")
        (coord,) = _blocks(sys, "COORD")
        (c,) = _blocks(sys, "CELL")
        rows = [
            s.strip().split()
            for s in coord.children
            if isinstance(s, str) and s.strip() and not s.strip().startswith(("#", "!"))
        ]
        if len(rows) != len(ids) or any(
            len(row) != 4 or row[0] != symbols[k - 1] for row, k in zip(rows, ids)
        ):
            raise ValueError("Template element order differs from mapped structure")
        coord.children = [
            symbols[k - 1] + " " + " ".join(f"{p:.12f}" for p in xyz[k - 1]) for k in ids
        ]
        if any(
            isinstance(v, Block)
            or v.strip()
            and not re.match(r"^(ABC|A|B|C|PERIODIC)\s", v.strip(), re.IGNORECASE)
            for v in c.children
        ):
            raise ValueError("Use simple Cartesian EMBED cells")
        c.children = parse(cell).children[0].children
    return "\n".join(root.lines()) + "\n"


def archive(body, log, folder, project, path):
    """Read an inline, generated multilevel single point with no printed atom table."""
    from vibeviewer.qvf_writer import QVFArchiveBuilder, structure_payload

    from .archive import validate_archive
    from .core import SYMBOL_TO_Z
    from .observables import attach, keyword

    root = parse(body)
    main, *parts = _blocks(root, "FORCE_EVAL")
    (sys,) = _blocks(main, "SUBSYS")
    (c,) = _blocks(sys, "CELL")
    (coords,) = _blocks(sys, "COORD")
    rows = [row.split() for row in coords.children if isinstance(row, str) and row.strip()]
    if any(len(row) != 4 or row[0] not in SYMBOL_TO_Z for row in rows):
        raise ValueError("Expected inline Cartesian element coordinates")
    atoms = [
        {
            "symbol": row[0],
            "atomic_number": SYMBOL_TO_Z[row[0]],
            "position": list(map(float, row[1:])),
        }
        for row in rows
    ]
    cell = "\n".join(c.lines())
    box = np.array([list(map(float, keyword(cell, k).split())) for k in "ABC"])
    if box.shape != (3, 3) or keyword(cell, "SCALED") or keyword(cell, "UNIT"):
        raise ValueError("Use inline Cartesian cell vectors")
    pbc = [k in keyword(cell, "PERIODIC") for k in "XYZ"]
    method = keyword(body, "METHOD").upper()
    b = QVFArchiveBuilder(program="CP2K", calculation=method)
    b.add_json(
        "structure",
        "structure",
        "structure",
        structure_payload(atoms, pbc, box if any(pbc) else None),
    )
    pattern = r"ENERGY\| Total FORCE_EVAL\s+\(\s*(\w+)\s*\).*?\[hartree\]\s+(\S+)"
    tag, total = re.findall(pattern, log)[-1]
    if tag != method:
        raise ValueError("Mismatch between requested method and reported energy")
    b.set_root("energies", {"total": {"value": float(total), "units": "hartree"}})
    report = {"method": method, "total_Ha": float(total), "components": len(parts)}
    files = sorted(folder.glob(project + "-r-*.out"))
    for source in files:
        if source.is_symlink():
            continue
        rows = re.findall(pattern, source.read_text(errors="replace"))
        if rows:
            report[source.name + "_evaluations"] = [
                {"method": name, "energy_Ha": float(e)} for name, e in rows
            ]
            if (
                method == "MIXED"
                and len(files) == 1
                and len(rows) == 2
                and keyword(body, "MIXING_FUNCTION") == "w*X+(1-w)*Y"
            ):
                w = float(keyword(body, "VALUES"))
                expected = w * float(rows[0][1]) + (1 - w) * float(rows[1][1])
                if abs(expected - float(total)) > 1.0e-8:
                    raise ValueError("MIXED energy and component sum disagree")
                report["mixing_weight"] = w
    forces = re.findall(r"(?m)^\s*FORCES\|\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+\S+", log)
    if forces:
        if [int(row[0]) for row in forces] != list(range(1, len(atoms) + 1)):
            raise ValueError("Unexpected force indexing")
        b.add_binary(
            "forces",
            "forces",
            "gradient",
            -np.array([row[1:] for row in forces], float),
            "float64",
            section_extra={"structure_ref": "structure"},
        )
    attach(b, report)
    b.write(path)
    validate_archive(path)
