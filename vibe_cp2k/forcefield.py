"""Topology and parameter input for classical CP2K calculations."""

import math
from pathlib import Path

from .quickstep import quoted, section, token


def check_bonds(bonds, xyz, cell, axes):
    """Catch order mismatches without guessing connectivity or reordering atoms."""
    import numpy as np

    from .dynamics import image

    if not bonds:
        return
    pairs = np.sort(np.asarray(bonds, dtype=int), axis=1)
    if (
        np.any(pairs < 0)
        or np.any(pairs >= len(xyz))
        or np.any(pairs[:, 0] == pairs[:, 1])
        or len(np.unique(pairs, axis=0)) != len(pairs)
    ):
        raise ValueError("Invalid or repeated bond in topology")
    dr = xyz[pairs[:, 0]] - xyz[pairs[:, 1]]
    if axes == "XYZ":
        dr = image(dr, cell, np.ones(3, bool))
    distances = np.linalg.norm(dr, axis=1)
    bad = np.flatnonzero(~np.isfinite(distances) | (distances < 0.35) | (distances > 3.5))
    if bad.size:
        i, j = pairs[bad[0]] + 1
        raise ValueError(
            f"Check atom order and bond {i}-{j} ({distances[bad[0]]:.3f} Å). Use Custom MM for atypical bonds."
        )


def psf_topology(o, symbols, axes, charge, xyz, cell):
    """Read the actual PSF bond list and per-site charges in host atom order."""
    if axes not in {"NONE", "XYZ"}:
        raise ValueError("Use Custom MM for partially periodic electrostatics")
    paths = []
    for name in (o.psf_path, o.prm_path):
        path = Path(name)
        if not path.is_absolute() or not path.is_file() or any(c in name for c in '"#!\n\r@$'):
            raise ValueError("Select absolute paths to a local PSF and CHARMM parameter file")
        paths.append(quoted(name))
    with Path(o.psf_path).open() as stream:
        header = stream.readline().split()
        if header not in (["PSF"], ["PSF", "EXT"]):
            raise ValueError("Expected a text PSF")
        count = next((int(line.split()[0]) for line in stream if "!NATOM" in line), None)
        if count != len(symbols):
            raise ValueError("PSF and structure atom counts differ")
        types = []
        charges = []
        labels = {}
        for i, sym in enumerate(symbols, 1):
            row = stream.readline().split()
            if len(row) < 8 or int(row[0]) != i or not row[5][0].isalpha():
                raise ValueError("Select an ordered, text PSF with named CHARMM types")
            kind = token(row[5])
            if not math.isfinite(float(row[7])) or float(row[7]) <= 0:
                raise ValueError("Check PSF atomic masses")
            masses = {
                "H": 1.008,
                "C": 12.011,
                "N": 14.007,
                "O": 15.999,
                "F": 18.998,
                "Na": 22.99,
                "Mg": 24.305,
                "Si": 28.085,
                "P": 30.974,
                "S": 32.06,
                "Cl": 35.45,
                "Ar": 39.948,
            }
            if sym in masses and abs(float(row[7]) - masses[sym]) > 0.6:
                raise ValueError(
                    f"Check PSF mass and element at atom {i}. Use Custom MM for isotope or redistributed masses."
                )
            if labels.setdefault(kind.upper(), sym) != sym:
                raise ValueError("A PSF type maps to multiple elements")
            types.append(kind)
            charges.append(float(row[6]))
        if not math.isclose(sum(charges), charge, abs_tol=1e-5):
            raise ValueError("PSF and structure charges differ")
        nb = next((int(line.split()[0]) for line in stream if "!NBOND" in line), None)
        if nb is None or nb < 0:
            raise ValueError("Missing or invalid PSF bond count")
        indices = []
        while len(indices) < 2 * nb:
            row = stream.readline()
            if not row or "!" in row:
                raise ValueError("Truncated PSF bond table")
            indices.extend(int(v) - 1 for v in row.split())
        if len(indices) != 2 * nb:
            raise ValueError("Incorrect PSF bond count")
        bonds = list(zip(indices[::2], indices[1::2], strict=True))
        check_bonds(bonds, xyz, cell, axes)
    fmt = "PSF" if "EXT" in header else "UPSF"
    return fmt, paths, types, charges, bonds


def check_boundary(qm, links, bonds, charges, qm_charge, total):
    """One IMOMM link per cut, with separate classical and embedding charge balances."""
    from .subsystems import cuts

    q = set(qm)
    boundary = set()
    for a, b in bonds:
        i, j = a + 1, b + 1
        if (i in q) != (j in q):
            boundary.add((i, j) if i in q else (j, i))
    actual = cuts(links, q, len(charges))
    pairs = {(i, j) for i, j, *_ in actual}
    if pairs != boundary:
        raise ValueError(
            f"Topology boundary mismatch. Missing {sorted(boundary - pairs)}, extra {sorted(pairs - boundary)}"
        )
    factors = {j: scale or [1.0, 1.0] for _, j, _, _, scale in actual}
    classical = embedding = float(qm_charge)
    for j, c in enumerate(charges, 1):
        if j not in q:
            f, g = factors.get(j, (1.0, 1.0))
            classical += c * f
            embedding += c * f * g
    if not all(math.isclose(x, total, abs_tol=1e-5, rel_tol=0) for x in (classical, embedding)):
        raise ValueError(
            f"QM/MM charge mismatch. Expected {total}, QM plus FIST {classical:g}, QM plus embedding {embedding:g}. Review charges and link scales."
        )
    return classical, embedding


def _link_scales(values, correction):
    """Closest boundary charges to the originals with no sign flip or amplification."""
    import numpy as np

    q = np.asarray(values, dtype=float)
    if not np.isfinite(q).all() or not math.isfinite(correction):
        raise ValueError("Nonfinite link charges")
    if abs(correction) <= 1.0e-5:
        return np.ones(len(q))
    lo, hi = np.minimum(-q, 0.0), np.maximum(-q, 0.0)
    if not len(q) or not lo.sum() - 1.0e-6 <= correction <= hi.sum() + 1.0e-6:
        raise ValueError(
            "Cannot balance charges by reducing boundary charges alone. Change the QM selection or supply reviewed link factors."
        )
    # Lagrange multiplier for minimum squared change subject to bounds.
    left, right = lo.min(), hi.max()
    for _ in range(60):
        mid = (left + right) / 2
        if np.clip(mid, lo, hi).sum() < correction:
            left = mid
        else:
            right = mid
    change = np.clip((left + right) / 2, lo, hi)
    return np.clip(1 + np.divide(change, q, out=np.zeros_like(q), where=q != 0), 0, 1)


def cap_factor(pair, symbols, xyz, cell, axes):
    """Initial IMOMM geometry for a user-reviewed single bond, distances in Å."""
    import numpy as np

    from .dynamics import image

    i, j = pair
    a, b = symbols[i - 1], symbols[j - 1]
    # Approximate target X-H distances, used only to set the initial scale.
    target = {"C": 1.09, "N": 1.01, "O": 0.97, "S": 1.34, "Si": 1.48, "P": 1.42}
    radius = {"C": 0.76, "N": 0.71, "O": 0.66, "S": 1.05, "Si": 1.11, "P": 1.07}
    if a not in target or b not in target or xyz is None:
        raise ValueError(f"Provide an explicit cap for link {i}–{j}")
    vector = np.asarray(xyz[i - 1]) - xyz[j - 1]
    if axes == "XYZ":
        vector = image(vector[None], cell, np.ones(3, bool))[0]
    distance = np.linalg.norm(vector)
    ideal = radius[a] + radius[b]
    if not max(target[a], ideal * 0.94) < distance < ideal * 1.16:
        raise ValueError(f"Review short or stretched link {i}–{j} before capping")
    return distance / target[a]


def resolve_boundary(o, symbols, qm, bonds, charges, total, xyz=None, cell=None, axes="NONE"):
    """Resolve the actual topology before generating the QM basis and electron count."""
    from .subsystems import cuts

    q = set(qm)
    selected = math.fsum(charges[i - 1] for i in q)
    if o.qm_boundary != "Manual":
        missing = []
        factors = {}
        explicit = cuts(o.qm_links, q, len(symbols))
        keep = {(i, j) for i, j, *_ in explicit}
        for a, b in bonds:
            i, j = a + 1, b + 1
            if (i in q) == (j in q):
                continue
            if j in q:
                i, j = j, i
            if (i, j) in keep:
                continue
            factors[i, j] = 1.38
            if getattr(o, "qm_caps", "C–C only").startswith("From geometry"):
                factors[i, j] = cap_factor((i, j), symbols, xyz, cell, axes)
            elif symbols[i - 1] != "C" or symbols[j - 1] != "C":
                raise ValueError(
                    f"Check bond {i}–{j}. Specify cap and alpha for non-C–C cuts or move the boundary."
                )
            missing.append((i, j))
        if o.qm_boundary == "Auto links and integer charge":
            if abs(selected - round(selected)) > 1.0e-5:
                raise ValueError(
                    f"Selected MM charges sum to {selected:g} e. Specify an integer QM charge and review the boundary."
                )
            o.qm_charge = round(selected)
        scales = [1.0] * len(missing)
        if o.qm_boundary == "Auto links and balance charges":
            delta = (
                total - o.qm_charge - math.fsum(c for i, c in enumerate(charges, 1) if i not in q)
            )
            delta -= math.fsum(
                charges[j - 1] * (scale[0] - 1.0) for _, j, _, _, scale in explicit if scale
            )
            scales = _link_scales([charges[j - 1] for i, j in missing], delta)
        rows = [
            f"{i} {j} {factors[i, j]:.12g} H {factor:.15g} 1"
            for (i, j), factor in zip(missing, scales, strict=True)
        ]
        o.qm_links = "\n".join([o.qm_links, *rows]).strip()
    classical, embedding = check_boundary(qm, o.qm_links, bonds, charges, o.qm_charge, total)
    actual = cuts(o.qm_links, q, len(symbols))
    o.boundary_summary = (
        f"# QM/MM: {len(q)} QM atoms, topology charge {selected:.10g}, QM charge {o.qm_charge}, {len(actual)} links\n"
        f"# QM + MM charge: FIST {classical:.10g}, embedding {embedding:.10g}, system {total}\n"
    )
    if actual and o.qm_boundary != "Manual":
        o.boundary_summary += (
            "# Review generated cuts for single bonds, H caps, IMOMM alpha and charge scales.\n"
        )


def charmm(o, symbols, axes, charge, xyz, cell, qm=()):
    """Use a CHARMM PSF for connectivity and atom types. Keep coordinates in the host."""
    fmt, paths, types, charges, bonds = psf_topology(o, symbols, axes, charge, xyz, cell)
    if qm:
        resolve_boundary(o, symbols, qm, bonds, charges, charge, xyz, cell, axes)
    topo = f"CONN_FILE_FORMAT {fmt}\nCONN_FILE_NAME " + paths[0]
    params = section("FORCEFIELD", "PARMTYPE CHM", "PARM_FILE_NAME " + paths[1])
    ewald = (
        section("EWALD", "EWALD_TYPE SPME", "ALPHA 0.44", "GMAX 32", "O_SPLINE 6")
        if axes == "XYZ"
        else section("EWALD", "EWALD_TYPE NONE")
    )
    return section("MM", params, section("POISSON", ewald)), topo, types


def lj_row(element, epsilon, sigma, charge):
    from .core import SYMBOL_TO_Z

    values = list(map(float, (epsilon, sigma, charge)))
    if (
        element not in SYMBOL_TO_Z
        or not all(map(math.isfinite, values))
        or values[0] < 0
        or values[1] <= 0
    ):
        raise ValueError("Check element, nonnegative ε, positive σ and charge")
    return element + " " + " ".join(map(str, values))


def atomic_log(log, body, work):
    """The FIST table contains MM type names. Resolve explicit KIND/ELEMENT pairs only."""
    import re

    qmmm = bool(re.search(r"(?im)^\s*METHOD\s+QMMM\b", body))
    fixed_qs = bool(
        re.search(r"(?im)^\s*METHOD\s+(?:Quickstep|QS)\b", body)
        and re.search(r"(?im)^\s*RUN_TYPE\s+ENERGY(?:_FORCE)?\s*$", body)
    )
    if not qmmm and not fixed_qs and not re.search(r"(?im)^\s*METHOD\s+FIST\b", body):
        return log
    mapping = {}
    for name, element in re.findall(
        r"(?im)^[ \t]*&KIND[ \t]+(\S+)\s+ELEMENT[ \t]+([a-z]+)\s+&END\b", body
    ):
        if mapping.setdefault(name.upper(), element) != element:
            raise ValueError("Inconsistent MM kind mapping")
    ordered = []
    if qmmm or re.search(r"(?im)^\s*CONNECTIVITY\s+AMBER\s*$", body):
        coords = re.findall(r"(?ims)^\s*&COORD\s*\n(.*?)^\s*&END\b", body)
        if len(coords) == 1:
            from .core import SYMBOL_TO_Z

            ordered = [
                mapping.get(v.split()[0].upper(), v.split()[0])
                for v in coords[0].splitlines()
                if v.strip() and not v.strip().startswith(("#", "!"))
            ]
            if any(s not in SYMBOL_TO_Z for s in ordered):
                ordered = []
    # CP2K logs round vector components to three decimals. Carry the original
    # Cartesian input through the converter only for an unambiguous single cell.
    boxes = re.findall(r"(?ims)^\s*&CELL[ \t]*\n(.*?)^\s*&END\b", body)
    exact = {}
    if not qmmm and len(boxes) == 1:
        for axis, a, b, c in re.findall(
            r"(?im)^[ \t]*([ABC])[ \t]+([-+.0-9Ee]+)[ \t]+([-+.0-9Ee]+)[ \t]+([-+.0-9Ee]+)[ \t]*$",
            boxes[0],
        ):
            exact[axis.lower()] = [float(a), float(b), float(c)]
    if not mapping and not ordered and len(exact) != 3:
        return log
    copy = Path(work) / "elements.out"
    table = False
    with log.open(errors="replace") as src, copy.open("w") as dst:
        for line in src:
            if len(exact) == 3 and (
                match := re.match(
                    r"(\s*CELL\| Vector ([abc]) \[angstrom\]:\s+)([^|]+)(\|.\|\s*=\s*(\S+)\s*)$",
                    line,
                )
            ):
                components = list(map(float, match[3].split()))
                vector = exact[match[2]]
                if (
                    len(components) == 3
                    and all(
                        abs(x - y) <= 0.00050001 for x, y in zip(components, vector, strict=True)
                    )
                    and abs(math.hypot(*vector) - float(match[5])) <= 5.001e-7
                ):
                    line = match[1] + " ".join(f"{v:.12f}" for v in vector) + " " + match[4]
            if "MODULE FIST: ATOMIC COORDINATES IN ANGSTROM" in line:
                table = True
            elif table and (m := re.match(r"(\s*\d+\s+\d+\s+)(\S+)(?=\s+[-+.\d])", line)):
                index = int(m[1].split()[0]) - 1
                if ordered and not 0 <= index < len(ordered):
                    raise ValueError("Inconsistent MM atom count")
                sym = ordered[index] if ordered else mapping.get(m[2].upper(), m[2])
                line = m[1] + sym + line[m.end() :]
            elif table and line.strip() and "Atom Kind Name" not in line:
                table = False
            dst.write(line)
    return copy
