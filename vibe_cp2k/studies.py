"""Convergence and state continuity from ordered molecular QVF results."""

import hashlib
import itertools
import re

import numpy as np
from scipy.optimize import linear_sum_assignment
from vibeviewer.qvf import QVFReader

from .observables import read


def settings(body):
    """Fingerprint the static input, retaining geometry, spin, basis and XC."""
    if re.search(r"(?m)^\s*@", body):
        return {}
    values = {}
    static = []
    for line in body.splitlines():
        content = " ".join(line.split())
        if not content:
            continue
        match = re.fullmatch(
            r"(CUTOFF|REL_CUTOFF|RPA_NUM_QUAD_POINTS|EV_GW_ITER) ([\d.eE+-]+)", content
        )
        if match:
            name = match[1]
            val = float(match[2])
            if not np.isfinite(val) or val <= 0 or (name in values and values[name] != val):
                return {}
            values[name] = val
            static.append(name)
        else:
            static.append(content)
    return {
        "scan_parameters": values,
        "static_input_sha256": hashlib.sha256("\n".join(static).encode()).hexdigest(),
    }


def convergence(paths):
    if len(paths) < 2:
        raise ValueError("Choose two or more correlated calculations")
    rows = []
    ref = None
    for path in paths:
        with QVFReader(path) as r:
            v = read(r)
            if r.has_edit_overlay or not v.get("static_input_sha256"):
                raise ValueError("Use unedited QVFs with a correlation input fingerprint")
            key = next(
                (
                    k
                    for k in (
                        "evgw_gap_eV",
                        "gw_gap_eV",
                        "mp2_correlation_Ha",
                        "rpa_correlation_Ha",
                    )
                    if k in v
                ),
                None,
            )
            if not key:
                raise ValueError("Missing correlation result")
            if key == "evgw_gap_eV":
                keyname = "gw_gap_eV"
            else:
                keyname = key
            identity = v["static_input_sha256"], keyname
            if rows and identity != ref:
                raise ValueError("Geometry, reference or correlation model changed")
            ref = identity
            rows.append({"parameters": v["scan_parameters"], "value": v[key], "file": str(path)})
    varied = [k for k in rows[0]["parameters"] if len({r["parameters"].get(k) for r in rows}) > 1]
    if len(varied) != 1:
        raise ValueError("Vary one grid, quadrature or GW iteration parameter at a time")
    for prev, row in itertools.pairwise(rows):
        if row["parameters"][varied[0]] <= prev["parameters"][varied[0]]:
            raise ValueError("Sort input by increasing resolution")
        row["change"] = row["value"] - prev["value"]
    return {"quantity": keyname, "parameter": varied[0], "rows": rows}


def assign(previous, current, minimum):
    score = previous @ current.T
    i, j = linear_sum_assignment(-score)
    confidence = score[i, j]
    if len(j) != len(previous) or len(j) != len(current) or np.any(confidence < minimum):
        raise ValueError("Incomplete state set or poor difference-density overlap")
    if len(j) > 1:
        other = score.copy()
        other[i, j] = -np.inf
        if np.any(confidence - other.max(axis=1) < 1e-5) or np.any(
            confidence - other.max(axis=0)[j] < 1e-5
        ):
            raise ValueError("Ambiguous difference-density assignment")
    return j, confidence


def states(paths, minimum):
    if len(paths) < 2 or not 0 < minimum <= 1:
        raise ValueError("Choose at least two TDDFPT frames and an overlap in (0,1]")
    rows = []
    order = previous = None
    grid = None
    for path in paths:
        with QVFReader(path) as reader:
            st = reader.read_structure()
            symbols = [a.symbol for a in st.atoms]
            if reader.has_edit_overlay or any(st.pbc) or (rows and symbols != order):
                raise ValueError(
                    "Expected unedited molecules in a common orientation and atom order"
                )
            order = symbols
            roots = [s for s in read(reader).get("excitations", []) if s.get("difference_density")]
            if not roots:
                raise ValueError("Select TDDFPT archives with NTO difference densities")
            vectors = []
            for root in roots:
                sid = root["difference_density"]
                spec = reader.read_json_member(sid, "grid")
                if grid is not None and spec != grid:
                    raise ValueError("Use a common fixed grid for state tracking")
                grid = spec
                x = reader.read_volume_data(sid).astype(float).ravel()
                norm = np.linalg.norm(x)
                if not np.isfinite(norm) or norm <= 1e-12:
                    raise ValueError("Missing difference-density signal")
                vectors.append(x / norm)
            current = np.stack(vectors)
            if rows:
                ids, confidence = assign(previous, current, minimum)
            else:
                ids, confidence = np.arange(len(roots)), np.ones(len(roots))
            previous = current[ids]
            rows.append(
                [
                    {
                        "track": k + 1,
                        "state": roots[j]["state"],
                        "energy_eV": roots[j]["energy_eV"],
                        "overlap": float(s),
                    }
                    for k, (j, s) in enumerate(zip(ids, confidence, strict=True))
                ]
            )
    return rows
