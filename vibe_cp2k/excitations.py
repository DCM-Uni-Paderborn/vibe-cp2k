"""Parse labelled scalar post-SCF quantities without reinterpreting SCF eigenvalues."""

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


def excited(log):
    data = {}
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
    return data
