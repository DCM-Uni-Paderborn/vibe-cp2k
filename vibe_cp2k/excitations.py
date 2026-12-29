"""Parse labelled scalar post-SCF quantities without reinterpreting SCF eigenvalues."""

import math
import re

import numpy as np


def gw_table(block):
    rows = re.findall(
        r"(?m)^\s*(\d+)\s*\(\s*(occ|vir)\s*\)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*$",
        block,
    )
    return [
        {
            "mo": int(i),
            "type": kind,
            "scf_eV": float(scf),
            "sigma_c_eV": float(c),
            "sigma_x_minus_vxc_eV": float(x),
            "gw_eV": float(qp),
        }
        for i, kind, scf, c, x, qp in rows
    ]


def bse_lines(log):
    """Match the energy and optical tables by eigenproblem and state index."""
    rows = re.findall(
        r"(?m)^\s*BSE\|\s+(\d+)\s+(Singlet|Triplet|UKS)\s+-(ABBA|TDA)-\s+(\S+)\s*$", log
    )
    if not rows:
        return {}
    spin, mode = rows[0][1:3]
    levels = []
    for i, channel, solver, e in rows:
        if (
            int(i) != len(levels) + 1
            or (channel, solver) != (spin, mode)
            or not np.isfinite(float(e))
        ):
            raise ValueError("Inconsistent BSE excitation table")
        levels.append({"state": int(i), "energy_eV": float(e)})
    props = re.findall(
        r"(?m)^[ \t]*BSE\|[ \t]+(\d+)[ \t]+-(ABBA|TDA)-[ \t]+(\S+)[ \t]+(\S+)[ \t]+(\S+)[ \t]+(\S+)[ \t]*$",
        log,
    )
    if props:
        for state, (i, solver, x, y, z, f) in zip(levels, props, strict=True):
            vector = list(map(float, (x, y, z)))
            if (
                int(i) != state["state"]
                or solver != mode
                or not np.isfinite([*vector, float(f)]).all()
                or float(f) < 0
            ):
                raise ValueError("BSE optical data do not match energy levels")
            state.update(dipole_au=vector, oscillator_strength=float(f))
    return {"bse_spin": spin, "bse_diagonalization": mode, "bse_states": levels}


def excited(log):
    data = bse_lines(log)
    for key, label in (
        ("mp2_opposite_spin_Ha", "MP2 Energy SO component (singlet)"),
        ("mp2_same_spin_Ha", "MP2 Energy SS component (triplet)"),
        ("mp2_correlation_Ha", "Second order perturbation energy"),
        ("rpa_correlation_Ha", "RI-RPA energy"),
        ("exact_exchange_Ha", "EXX energy"),
    ):
        vals = re.findall(
            r"(?m)^[ \t]*" + re.escape(label) + r"[ \t]*=[ \t]*([-\d.eE+]+)[ \t]*$", log
        )
        if len(vals) == 1:
            data[key] = float(vals[0])
    if "G0W0 results" in log:
        block = log.rsplit("G0W0 results", 1)[1]
        gap = re.search(r"G0W0 HOMO-LUMO gap \(eV\)\s+([-\d.]+)", block)
        if gap and "Sigx-vxc" in block[: gap.start()] and log.count("G0W0 results") == 1:
            levels = gw_table(block[: gap.start()])
            if levels and len({r["mo"] for r in levels}) == len(levels):
                data["gw_gap_eV"] = float(gap[1])
                data["gw_levels"] = levels
                if "Eigenvalue-selfconsistency cycle:" in block:
                    history = [{"iteration": 1, "gap_eV": float(gap[1]), "levels": levels}]
                    ids = [(row["mo"], row["type"]) for row in levels]
                    for i, chunk in enumerate(
                        block.split("Eigenvalue-selfconsistency cycle:")[1:], 2
                    ):
                        end = re.search(
                            r"HOMO-LUMO gap in evGW iteration\s+(\d+)\s+\(eV\)\s+([-\d.]+)", chunk
                        )
                        if (
                            not end
                            or int(end[1]) != i
                            or not re.match(r"\s*" + str(i) + r"\s", chunk)
                        ):
                            raise ValueError("Missing or out-of-order evGW iteration")
                        table = gw_table(chunk[: end.start()])
                        if ids != [(row["mo"], row["type"]) for row in table]:
                            raise ValueError("Incomplete evGW orbital table")
                        history.append({"iteration": i, "gap_eV": float(end[2]), "levels": table})
                    data["evgw_history"] = history
                    data["evgw_gap_eV"] = history[-1]["gap_eV"]
                    data["evgw_last_change_eV"] = history[-1]["gap_eV"] - history[-2]["gap_eV"]
    if "Transition dipole (a.u.)" in log:
        tail = log.rsplit("Transition dipole (a.u.)", 1)[1]
        states = []
        for line in tail.splitlines():
            if not re.match(r"^\s*TDDFPT\|\s+\d+\s+", line):
                if states:
                    break
                continue
            row = line.split()
            if len(row) != 7 or int(row[1]) != len(states) + 1:
                states = []
                break
            states.append(
                {
                    "state": int(row[1]),
                    "energy_eV": float(row[2]),
                    "dipole_au": list(map(float, row[3:6])),
                    "oscillator_strength": float(row[6]),
                    "transitions": [],
                }
            )
        if states:
            state = None
            for line in tail.partition("Excitation analysis")[2].splitlines():
                if m := re.fullmatch(r"\s*(\d+)\s+([-\d.]+)\s+eV\s*", line):
                    k = int(m[1])
                    if not 1 <= k <= len(states) or not np.isclose(
                        states[k - 1]["energy_eV"], float(m[2]), atol=1e-5
                    ):
                        break
                    state = states[k - 1]
                elif state and (m := re.fullmatch(r"\s*(\d+)\s+(\d+)\s+([-\d.eE+]+)\s*", line)):
                    state["transitions"].append(
                        {"occupied": int(m[1]), "virtual": int(m[2]), "amplitude": float(m[3])}
                    )
                elif state:
                    break
            data["excitations"] = states
    from .many_body import enrich

    return enrich(data, log)


def optical(values, width=0.25, shape="Gaussian", axis="Average"):
    """Area-normalized line shapes, oscillator strengths per eV."""
    states = values.get("bse_states") or values.get("excitations")
    if not states or not all("oscillator_strength" in s for s in states):
        raise ValueError("Choose BSE or TDDFPT data with oscillator strengths")
    if (
        shape not in ("Gaussian", "Lorentzian")
        or axis not in ("Average", "X", "Y", "Z")
        or not np.isfinite(width)
        or width <= 0
    ):
        raise ValueError("Choose a positive finite FWHM, line shape and polarization")
    e = np.array([s["energy_eV"] for s in states], float)
    f = np.array([s["oscillator_strength"] for s in states], float)
    if not np.isfinite([e, f]).all() or e.min() <= 0 or f.min() < 0:
        raise ValueError("Invalid optical transition")
    if axis != "Average":
        d = np.asarray([s.get("dipole_au", []) for s in states], float)
        if d.shape != (len(f), 3) or not np.isfinite(d).all():
            raise ValueError("Expected Cartesian transition dipoles")
        norm = (d * d).sum(axis=1)
        if np.any((f > 0) & (norm == 0)):
            raise ValueError("Insufficient printed dipole precision")
        f *= 3 * d[:, "XYZ".index(axis)] ** 2 / np.where(norm == 0, 1, norm)
    a = max(0, e.min() - 5 * width)
    b = e.max() + 5 * width
    if not np.isfinite(b) or (b - a) / width > 4000:
        raise ValueError("Increase FWHM for this optical range")
    grid = np.linspace(a, b, max(512, math.ceil(12 * (b - a) / width) + 1))
    y = np.zeros_like(grid)
    for center, weight in zip(e, f, strict=True):
        u = (grid - center) / width
        if shape == "Gaussian":
            c = 4 * math.log(2)
            y += weight * math.sqrt(c / math.pi) * np.exp(-c * u * u) / width
        else:
            y += weight * 2 / (math.pi * width * (1 + 4 * u * u))
    return {
        "energy_eV": grid.tolist(),
        "strength_per_eV": y.tolist(),
        "sum_f": float(f.sum()),
        "fwhm_eV": width,
        "shape": shape,
        "polarization": axis,
    }
