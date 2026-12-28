"""Map ordered molecular subsystems and explicit QM/MM boundary bonds."""

import json
import re

import numpy as np

from .edit import Block, parse
from .quickstep import section


def cuts(text, qm, n):
    """Orient each covalent boundary and include the actual capping element."""
    from .core import SYMBOL_TO_Z

    used = set()
    out = []
    for row in text.splitlines():
        if not row.strip():
            continue
        fields = row.split()
        if len(fields) not in (3, 4, 6):
            raise ValueError(
                "Supply atom1 atom2 alpha [element [FIST_scale QMMM_scale]] per boundary"
            )
        i, j = map(int, fields[:2])
        alpha = float(fields[2])
        cap = fields[3] if len(fields) > 3 else "H"
        scale = list(map(float, fields[4:]))
        if i not in qm:
            i, j = j, i
        if (
            not (i in qm and j not in qm and 1 <= j <= n and np.isfinite(alpha) and alpha > 0)
            or j in used
        ):
            raise ValueError(
                "Each unique IMOMM boundary bond must connect QM and MM atoms, with a distinct MM site"
            )
        if cap not in SYMBOL_TO_Z or not np.isfinite(scale).all():
            raise ValueError("Invalid capping element or charge factor")
        used.add(j)
        out.append((i, j, alpha, cap, scale))
    return out


def links(text, qm, n):
    return [
        section(
            "LINK",
            "LINK_TYPE IMOMM",
            f"QM_INDEX {i}",
            f"MM_INDEX {j}",
            f"ALPHA {alpha:.15g}",
            f"QM_KIND {cap}",
            *(f"{key}_SCALE_FACTOR {v:.15g}" for key, v in zip(("FIST", "QMMM"), scale)),
        )
        for i, j, alpha, cap, scale in cuts(text, qm, n)
    ]


def mapping(groups, method):
    """Factor ordered local-to-global maps into CP2K contiguous fragments."""
    fragments = {}
    entries = []
    for number, ids in enumerate(groups, 1):
        spans = []
        for i in ids:
            if spans and i == spans[-1][1] + 1:
                spans[-1] = (spans[-1][0], i)
            else:
                spans.append((i, i))
        refs = [str(fragments.setdefault(span, len(fragments) + 1)) for span in spans]
        entries.append(section(f"FORCE_EVAL {number}", "DEFINE_FRAGMENTS " + " ".join(refs)))
    return section(
        "MAPPING",
        *entries,
        section(
            "FORCE_EVAL_" + method,
            *(section(f"FRAGMENT {i}", f"{a} {b}") for (a, b), i in fragments.items()),
        ),
    )


def valid_group(ids, n):
    if (
        not isinstance(ids, list)
        or not ids
        or any(type(i) != int or not 1 <= i <= n for i in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Use unique, ordered 1-based subsystem atom lists")
    return ids


def _blocks(parent, key):
    return [b for b in parent.children if isinstance(b, Block) and b.name.upper() == key]


def mixed(structure, o, charge, mult, ranks, locked=()):
    from .core import Atom, Structure
    from .generator import build, cell_section, geometry, global_block, integer, line, motion

    if o.run not in ("ENERGY", "ENERGY_FORCE", "MD", "GEO_OPT") or o.extra or o.multi:
        raise ValueError("Use MIXED component settings with ENERGY, ENERGY_FORCE, GEO_OPT or MD")
    if o.run == "MD" and o.ensemble not in ("NVE", "NVT"):
        raise ValueError("MIXED dynamics needs a fixed cell. Select NVE or NVT.")
    more = json.loads(o.mix_more or "[]")
    if not isinstance(more, list):
        raise TypeError("Additional MIXED components must be a JSON list")
    components = [json.loads(o.mix_first or "{}"), json.loads(o.mix_second or "{}"), *more]
    if more or o.mix_weights:
        weights = [float(w) for w in o.mix_weights.replace(",", " ").split()]
        if (
            len(weights) != len(components)
            or not np.isfinite(weights).all()
            or min(weights) < 0
            or abs(sum(weights) - 1) > 1.0e-10
        ):
            raise ValueError("Provide one nonnegative weight per component with sum one")
        variables = [f"x{i}" for i in range(1, len(weights) + 1)]
        parameters = [f"w{i}" for i in range(1, len(weights) + 1)]
        generic = section(
            "GENERIC",
            "MIXING_FUNCTION "
            + "+".join(w + "*" + x for w, x in zip(parameters, variables, strict=True)),
            "VARIABLES " + " ".join(variables),
            "PARAMETERS " + " ".join(parameters),
            "VALUES " + " ".join(f"{w:.15g}" for w in weights),
        )
    else:
        weight = float(o.mix_fraction)
        if not 0 <= weight <= 1:
            raise ValueError("First weight must be between zero and one")
        generic = section(
            "GENERIC",
            "MIXING_FUNCTION w*X+(1-w)*Y",
            "VARIABLES X Y",
            "PARAMETERS w",
            f"VALUES {weight:.15g}",
        )
    labels, xyz, cell, axes, _ = geometry(structure, o)
    all_ids = list(range(1, len(labels) + 1))
    groups = []
    coord = []
    blocks = []
    for settings in components:
        if (
            not isinstance(settings, dict)
            or settings.get("method", "Quickstep") not in ("FIST", "NNP", "Quickstep", "QMMM")
            or settings.get("extra")
            or settings.get("xml_settings")
        ):
            raise ValueError("Choose one component per input")
        ids = valid_group(settings.pop("atoms", all_ids), len(labels))
        groups.append(ids)
        if settings.get("solvent", "Off") == "Water":
            raise ValueError("Solvate the complete structure before partitioning")
        component = Structure(
            [Atom(labels[i - 1], xyz[i - 1]) for i in ids], tuple(k in axes for k in "XYZ"), cell
        )
        q = integer(settings.pop("charge", charge))
        spin = integer(settings.pop("multiplicity", mult))
        raw = build(
            component,
            {
                **settings,
                "run": "ENERGY_FORCE" if o.run in ("MD", "GEO_OPT") else o.run,
                "boundary": o.boundary,
                "box": o.box,
            },
            q,
            spin,
            ranks=ranks,
        )
        (env,) = _blocks(parse(raw), "FORCE_EVAL")
        (sys,) = _blocks(env, "SUBSYS")
        shape = [list(b.lines()) for name in ("CELL", "COORD") for b in _blocks(sys, name)]
        if blocks and coord[0] != shape[0]:
            raise ValueError("MIXED requires matching cells")
        if len(shape) != 2 or len(_blocks(sys, "COORD")[0].children) != len(ids):
            raise ValueError("MIXED requires a fixed atom map")
        coord = shape
        blocks.append("\n".join(env.lines()))
    mapped = any(ids != all_ids for ids in groups)
    if set().union(*groups) != set(all_ids):
        raise ValueError("Every atom must belong to at least one MIXED component")
    coupling = section(
        "MIXED", "MIXING_TYPE GENMIX", mapping(groups, "MIXED") if mapped else "", generic
    )
    common = (
        section(
            "SUBSYS",
            cell_section(cell, axes),
            section("COORD", *(el + "  " + line(pos) for el, pos in zip(labels, xyz, strict=True))),
        )
        if mapped
        else section("SUBSYS", *("\n".join(lines) for lines in coord))
    )
    return (
        "\n\n".join(
            [
                global_block(o),
                section(
                    "MULTIPLE_FORCE_EVALS",
                    "FORCE_EVAL_ORDER " + " ".join(str(i + 2) for i in range(len(blocks))),
                    "MULTIPLE_SUBSYS T" if mapped else "MULTIPLE_SUBSYS F",
                ),
                section(
                    "FORCE_EVAL",
                    "METHOD MIXED",
                    coupling,
                    common,
                    section("PRINT", section("FORCES ON")) if o.run == "ENERGY_FORCE" else "",
                ),
                *blocks,
                motion(o, ranks, locked, axes, []),
            ]
        )
        + "\n"
    )


def embed(structure, o, charge, mult, ranks):
    """Generate CP2K's environment, cluster, reference, high-level cluster sequence."""
    from .core import SYMBOL_TO_Z, Atom, Structure
    from .generator import build, geometry, indices, integer

    if o.run != "ENERGY" or o.multi or o.extra:
        raise ValueError(
            "Use ENERGY for density embedding. CP2K provides no EMBED nuclear gradients."
        )
    labels, xyz, cell, axes, _ = geometry(structure, o)
    all_ids = list(range(1, len(labels) + 1))
    groups = json.loads(o.embed_indices)
    if not isinstance(groups, list) or len(groups) < 2:
        raise ValueError("Select at least two EMBED fragments")
    if sorted(i for group in groups for i in valid_group(group, len(labels))) != all_ids:
        raise ValueError("EMBED fragments must partition all atoms without overlap")
    n = len(groups)
    chosen = set(indices(o.embed_cluster or str(n), n))
    if not 0 < len(chosen) < n:
        raise ValueError("Select a nonempty high-level cluster and leave an environment")
    charges = json.loads(o.embed_charges) if o.embed_charges else [0] * n
    spins = json.loads(o.embed_multiplicities) if o.embed_multiplicities else [1] * n
    if any(not isinstance(a, list) or len(a) != n for a in (charges, spins)):
        raise ValueError("Provide one charge and multiplicity per EMBED fragment")
    # CP2K evaluates E(reference) + E(high cluster) - E(cluster) by role index.
    # Combine fragments into these roles before constructing the native map.
    env, cluster = [], []
    qe = qc = 0
    me = mc = 1
    for index, (group, q, m) in enumerate(zip(groups, charges, spins, strict=True), 1):
        q = 0 if q is None else integer(q)
        m = integer(m)
        electrons = sum(SYMBOL_TO_Z[labels[j - 1]] for j in group) - q
        if not 1 <= m <= electrons + 1 or (electrons - m + 1) % 2:
            raise ValueError(f"Check EMBED charge and multiplicity for fragment {index}")
        if index in chosen:
            cluster.extend(group)
            qc += q
            mc += m - 1
        else:
            env.extend(group)
            qe += q
            me += m - 1
    if me + mc - 1 != integer(mult):
        raise ValueError(
            "Match total multiplicity to aligned EMBED fragment spins or supply a native mapping"
        )
    if qe + qc != integer(charge):
        raise ValueError("EMBED fragment charges must match the system charge")
    common = json.loads(o.embed_settings or "{}")
    high = json.loads(o.embed_high or "{}")
    if not isinstance(common, dict) or not isinstance(high, dict):
        raise TypeError("Use JSON objects for EMBED settings")
    convergence = []
    for key in ("dens_conv_int", "dens_conv_max", "spin_dens_conv_int", "spin_dens_conv_max"):
        if key in common:
            limit = float(common.pop(key))
            if not np.isfinite(limit) or limit <= 0:
                raise ValueError("Use positive finite embedding density thresholds")
            convergence.append(f"{key.upper()} {limit:.15g}")
    allowed = {
        "xc",
        "basis",
        "basis_file",
        "basis_by_element",
        "pseudo_file",
        "gth",
        "pseudo_xc",
        "cutoff",
        "rel_cutoff",
        "eps",
        "max_scf",
        "scf",
        "poisson",
    }
    if (set(common) | set(high)) - allowed:
        raise ValueError(
            "Unsupported EMBED options. Use standard molecular Quickstep basis, functional, SCF and grid settings."
        )
    from .inputs import _index

    for symbol in set(labels):
        if (symbol, "RI_TZ") not in _index("BASIS_RI_cc-TZ"):
            raise ValueError(
                f"No RI_TZ embedding auxiliary basis for {symbol}. Use a native EMBED input."
            )
    if "gth" not in common and common.get("basis", "cc-TZ") == "cc-TZ":
        common.setdefault("pseudo_file", "GTH_POTENTIALS")
        aliases = {}
        for symbol in set(labels):
            names = [
                a
                for s, a in _index(common["pseudo_file"])
                if s == symbol and re.fullmatch("GTH-PBE-Q[0-9]+", a)
            ]
            if len(names) != 1:
                raise ValueError(f"Specify a unique GTH potential for {symbol}")
            aliases[symbol] = names[0].replace("-Q", "-q")
        common["gth"] = json.dumps(aliases)
    parts = []
    ordered = [env, cluster, all_ids, cluster]
    for i, (ids, q) in enumerate(zip(ordered, (qe, qc, charge, qc), strict=True)):
        st = Structure(
            [Atom(labels[j - 1], xyz[j - 1]) for j in ids], tuple(k in axes for k in "XYZ"), cell
        )
        opts = (
            {"scf": "OT", "basis_file": "BASIS_RI_cc-TZ", "basis": "cc-TZ"}
            | common
            | (high if i == 3 else {})
            | {"run": "ENERGY", "wavefunction": "Off", **({"spin": "UKS"} if mult > 1 else {})}
        )
        for key in ("gth", "basis_by_element"):
            if key in opts:
                table = json.loads(opts[key])
                if not isinstance(table, dict) or set(table) - set(labels):
                    raise ValueError(f"Bad EMBED settings for {key}")
                opts[key] = json.dumps(
                    {s: table[s] for s in {labels[j - 1] for j in ids} if s in table}
                )
        (fe,) = _blocks(parse(build(st, opts, q, (me, mc, mult, mc)[i], ranks=ranks)), "FORCE_EVAL")
        (dft,) = _blocks(fe, "DFT")
        (qs,) = _blocks(dft, "QS")
        qs.children.extend(["EPS_DEFAULT 1.0E-15", "EPS_PGF_ORB 1.0E-30"])
        if opts["basis_file"] != "BASIS_RI_cc-TZ":
            dft.children.append("BASIS_SET_FILE_NAME BASIS_RI_cc-TZ")
        for kind in _blocks(_blocks(fe, "SUBSYS")[0], "KIND"):
            kind.children.append("BASIS_SET RI_AUX RI_TZ")
        if i == 1:
            qs.children.append("CLUSTER_EMBED_SUBSYS T")
        if i == 2:
            (system,) = _blocks(fe, "SUBSYS")
            qs.children.append("REF_EMBED_SUBSYS T")
            fe.children.extend(
                parse(
                    section(
                        "PROPERTIES",
                        section(
                            "RESP",
                            section(
                                "SPHERE_SAMPLING",
                                "AUTO_RMAX_SCALE 3.0",
                                "AUTO_RMIN_SCALE 0.5",
                                "AUTO_VDW_RADII_TABLE CAMBRIDGE",
                            ),
                        ),
                    )
                ).children
            )
            qs.children.append(
                Block(
                    "OPT_EMBED",
                    children=[
                        "N_ITER 50",
                        "OPTIMIZER LEVEL_SHIFT",
                        "POT_GUESS RESP",
                        "GRID_OPT F",
                        "REG_LAMBDA 0.00001",
                        *convergence,
                    ],
                )
            )
        if i == 3:
            qs.children.append("HIGH_LEVEL_EMBED_SUBSYS T")
        parts.append("\n".join(fe.lines()))
    return (
        "\n\n".join(
            [
                section("GLOBAL", "PROJECT calculation", "RUN_TYPE ENERGY", "PRINT_LEVEL MEDIUM"),
                section("MULTIPLE_FORCE_EVALS", "FORCE_EVAL_ORDER 2 3 4 5", "MULTIPLE_SUBSYS T"),
                section(
                    "FORCE_EVAL",
                    "METHOD EMBED",
                    section("EMBED", "NGROUPS 1", mapping(ordered, "EMBED")),
                    "\n".join(system.lines()),
                ),
                *parts,
            ]
        )
        + "\n"
    )


def remap(body, groups, symbols, xyz, cell, *, rebuild=False, charges=None):
    """Reuse a native EMBED mapping. Require explicit atom maps for every component."""
    root = parse(body)
    main, *parts = _blocks(root, "FORCE_EVAL")
    if len(parts) != len(groups) or not parts or not _blocks(main, "EMBED"):
        raise ValueError("Use one atom-index list per embedded FORCE_EVAL")
    if rebuild:
        for ids in groups:
            valid_group(ids, len(symbols))
        (embed,) = _blocks(main, "EMBED")
        embed.children = [
            v for v in embed.children if not (isinstance(v, Block) and v.name.upper() == "MAPPING")
        ]
        embed.children.extend(parse(mapping(groups, "EMBED")).children)
    if charges is not None:
        if not isinstance(charges, list) or len(charges) != len(parts):
            raise ValueError("Specify one charge per EMBED component")
        for part, q in zip(parts, charges, strict=True):
            if q is None:
                continue
            if type(q) != int or len(_blocks(part, "DFT")) != 1:
                raise ValueError("A charge override requires an integer and a single DFT section")
            dft = _blocks(part, "DFT")[0]
            dft.children = [
                v
                for v in dft.children
                if not (isinstance(v, str) and re.match(r"^CHARGE\s", v, re.IGNORECASE))
            ]
            dft.children.insert(0, f"CHARGE {q}")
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
            if (
                method == "MIXED"
                and len(files) == 1
                and keyword(body, "MIXING_FUNCTION")
                == "+".join(f"w{i}*x{i}" for i in range(1, len(parts) + 1))
            ):
                weights = list(map(float, keyword(body, "VALUES").split()))
                expected = sum(w * float(row[1]) for w, row in zip(weights, rows, strict=True))
                if len(weights) != len(parts) or abs(expected - float(total)) > 1.0e-8:
                    raise ValueError("MIXED energy and component sum disagree")
                report["mixing_weights"] = weights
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


def embed_series(
    trajectory, selection, settings, dest, charge, mult, plan, *, force_atoms="", delta=0.005
):
    """Rescore selected snapshots without evolving nuclei on unavailable gradients."""
    import csv
    from contextlib import chdir
    from pathlib import Path

    from vibeviewer.qvf import QVFReader

    from .core import Atom, Structure
    from .generator import build, indices
    from .mdsource import source
    from .observables import read

    if (
        not isinstance(settings, dict)
        or settings.get("method", "EMBED") != "EMBED"
        or settings.get("run", "ENERGY") != "ENERGY"
    ):
        raise ValueError("Provide EMBED ENERGY settings")
    settings = settings | {"method": "EMBED", "run": "ENERGY"}
    if not selection.strip() or settings.get("embed_source"):
        raise ValueError("Select 1-based frames and specify EMBED fragments without a template")
    if force_atoms and (not np.isfinite(delta) or not 1e-5 <= delta <= 0.1):
        raise ValueError("Choose a finite displacement between 1e-5 and 0.1 Å")
    dest = Path(dest).absolute()
    plan.validate()
    with source(Path(trajectory)) as src:
        if (
            not getattr(src, "periodicity_known", True)
            and settings.get("boundary", "Structure") == "Structure"
        ):
            raise ValueError("Specify boundary NONE or periodicity and box for bare XYZ")
        chosen = indices(selection, src.n)
        atoms = indices(force_atoms, len(src.symbols)) if force_atoms else []
        if not chosen or "times" not in src.members:
            raise ValueError("Select frames from a timed trajectory")
        dest.mkdir()
        wanted = set(chosen)
        keys = ["coords", "times"] + (["lattice"] if "lattice" in src.members else [])
        # Finish reading the checked members before starting any calculation.
        for i, batch in enumerate(src.batches(keys, 0, src.n, 1), 1):
            if i not in wanted:
                continue
            st = Structure(
                [Atom(str(a), x) for a, x in zip(src.symbols, batch["coords"][0], strict=True)],
                src.pbc,
                batch["lattice"][0] if "lattice" in batch else None,
            )
            body = build(st, settings, charge, mult, ranks=plan.ranks)
            d = dest / f"frame-{i}"
            d.mkdir()
            (d / "calculation.inp").write_text(body)
            (d / "time_fs").write_text(str(float(batch["times"][0])))
            if atoms:
                # Generate both signs from the same unmodified geometry.
                for atom in atoms:
                    for axis in range(3):
                        for sign in (-1, 1):
                            offset = np.eye(3)[axis] * sign * delta
                            a = [
                                Atom(
                                    site.symbol,
                                    site.position + offset if j == atom else site.position,
                                )
                                for j, site in enumerate(st.atoms, 1)
                            ]
                            displaced = Structure(a, st.pbc, st.lattice_vectors)
                            sub = d / f"displace-{atom}-{'xyz'[axis]}-{sign:+d}"
                            sub.mkdir()
                            (sub / "calculation.inp").write_text(
                                build(displaced, settings, charge, mult, ranks=plan.ranks)
                            )
    with (dest / "energies.csv").open("x", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["frame", "time_fs", "embedded_energy_Ha"])
        for i in chosen:
            with chdir(dest / f"frame-{i}"):
                plan.launch("calculation.inp", "calculation.out")
                with QVFReader(Path("calculation.qvf")) as reader:
                    report = read(reader)
                if report["method"] != "EMBED" or not np.isfinite(report["total_Ha"]):
                    raise ValueError(f"No valid EMBED result at frame {i}")
                if atoms:
                    with Path("forces.csv").open("x", newline="") as stream:
                        forces = csv.writer(stream)
                        forces.writerow(
                            ["atom", "axis", "step_A", "minus_Ha", "plus_Ha", "force_Ha_bohr"]
                        )
                        for atom in atoms:
                            for axis in "xyz":
                                energies = []
                                for sign in (-1, 1):
                                    with chdir(f"displace-{atom}-{axis}-{sign:+d}"):
                                        plan.launch("calculation.inp", "calculation.out")
                                        with QVFReader(Path("calculation.qvf")) as reader:
                                            data = read(reader)
                                        if data["method"] != "EMBED" or not np.isfinite(
                                            data["total_Ha"]
                                        ):
                                            raise ValueError("Invalid displaced EMBED energy")
                                        energies.append(data["total_Ha"])
                                force = (energies[0] - energies[1]) * 0.529177210903 / (2 * delta)
                                forces.writerow([atom, axis, delta, *energies, force])
                                stream.flush()
                writer.writerow([i, Path("time_fs").read_text(), report["total_Ha"]])
                out.flush()
    return dest / "energies.csv"
