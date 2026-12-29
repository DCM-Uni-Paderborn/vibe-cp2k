"""Correlated-state diagnostics kept separate from mean-field orbital energies."""

import re

import numpy as np

MODES = (
    "GW corrections",
    "GW convergence",
    "BSE transitions",
    "BSE gap offsets",
    "Correlation energies",
    "Natural occupations",
    "Active charge fluctuations",
)


def enrich(data, log):
    """Use only the printed amplitudes. CP2K normally suppresses small contributions."""
    if "gw_levels" in data:
        rows = data.get("evgw_history", [{"levels": data["gw_levels"]}])[-1]["levels"]
        for table in [data["gw_levels"], *(v["levels"] for v in data.get("evgw_history", []))]:
            for r in table:
                r["correction_eV"] = r["gw_eV"] - r["scf_eV"]
        occ = [r for r in rows if r["type"] == "occ"]
        vir = [r for r in rows if r["type"] == "vir"]
        if occ and vir:
            data["scf_window_gap_eV"] = min(r["scf_eV"] for r in vir) - max(
                r["scf_eV"] for r in occ
            )
            data["qp_window_gap_eV"] = min(r["gw_eV"] for r in vir) - max(r["gw_eV"] for r in occ)
    if "bse_states" in data:
        states = {s["state"]: s for s in data["bse_states"]}
        gap = data.get("evgw_gap_eV", data.get("gw_gap_eV"))
        for state in states.values():
            if gap is not None:
                state["qp_gap_minus_excitation_eV"] = gap - state["energy_eV"]
        block = log.split("Exciton descriptors from solving the BSE", 1)
        if len(block) > 1:
            for n, *row in re.findall(
                r"(?m)^[ \t]*BSE\|[ \t]+(\d+)" + r"[ \t]+([-\d.]+)" * 6 + r"[ \t]*$",
                block[1].split("We can restrict")[0],
            ):
                if int(n) in states:
                    states[int(n)]["exciton"] = dict(
                        zip(
                            (
                                "norm",
                                "centroid_distance_A",
                                "electron_spread_A",
                                "hole_spread_A",
                                "size_A",
                                "correlation",
                            ),
                            map(float, row),
                            strict=True,
                        )
                    )
        for n, m, j, value in re.findall(
            r"(?m)^[ \t]*BSE\|[ \t]+(\d+)[ \t]+-(ABBA|TDA)-[ \t]+(\d+)[ \t]+([\d.Ee+-]+)[ \t]*$",
            log,
        ):
            if int(n) in states and m == data["bse_diagonalization"].strip("-"):
                states[int(n)].setdefault("nto_weights", []).append(
                    {"index": int(j), "weight": float(value)}
                )
        for n, spin, i, direction, a, mode, value in re.findall(
            r"(?m)^\s*BSE\|\s+(\d+)\s+(?:([αβ])\s+)?(\d+)\s+(=>|<=)\s+(\d+)\s+-(TDA|ABBA)-\s+([\d.Ee+-]+)\s*$",
            log,
        ):
            state = states.get(int(n))
            if state is None or mode != data["bse_diagonalization"].strip("-"):
                continue
            state.setdefault("printed_components", []).append(
                {
                    **({"spin": "alpha" if spin == "α" else "beta"} if spin else {}),
                    "occupied": int(i),
                    "virtual": int(a),
                    "channel": "X" if direction == "=>" else "Y",
                    "magnitude": float(value),
                }
            )
        for state in states.values():
            if transitions := state.get("printed_components"):
                state["printed_norm_difference"] = sum(
                    (1 if t["channel"] == "X" else -1) * t["magnitude"] ** 2 for t in transitions
                )
        strengths = [
            s["oscillator_strength"] for s in states.values() if "oscillator_strength" in s
        ]
        if strengths:
            data["bse_printed_strength_sum"] = sum(strengths)
    if "mp2_correlation_Ha" in data:
        for key in ("Coulomb", "Exchange"):
            hit = re.findall(r"(?m)^\s*MP2 " + key + r" Energy\s*=\s*(\S+)", log)
            if len(hit) == 1:
                data["mp2_" + key.lower() + "_Ha"] = float(hit[0])
    if "rpa_correlation_Ha" in data and "exact_exchange_Ha" in data:
        data["exx_plus_rpa_correlation_Ha"] = data["rpa_correlation_Ha"] + data["exact_exchange_Ha"]
    return data


def diagnostics(occ, unrestricted):
    limit = 1.0 if unrestricted else 2.0
    n = np.clip(np.asarray(occ), 0.0, limit)
    defect = n * (limit - n)
    result = {
        "occupation_ceiling": limit,
        "nonidempotency": float(defect.sum()),
        "natural_fractionality": defect.tolist(),
    }
    if not unrestricted:
        result["effective_unpaired_electrons"] = result["nonidempotency"]
    return result


def plot(data, mode, index=0, frame=0):
    def series(y, label):
        return list(range(1, len(y) + 1)), y, label

    if mode == MODES[0] and data.get("gw_levels"):
        rows = data.get("evgw_history", [{"levels": data["gw_levels"]}])[-1]["levels"]
        return (
            [v["mo"] for v in rows],
            [v["gw_eV"] - v["scf_eV"] for v in rows],
            "QP − SCF (eV) · MO",
        )
    if mode == MODES[1] and data.get("evgw_history"):
        rows = data["evgw_history"]
        return (
            [v["iteration"] for v in rows],
            [v["gap_eV"] for v in rows],
            "evGW gap (eV) · iteration",
        )
    if mode == MODES[2] and 0 <= index < len(data.get("bse_states", [])):
        state = data["bse_states"][index]
        parts = state.get("printed_components", [])
        if parts:
            dominant = max(parts, key=lambda p: p["magnitude"])
            return series(
                [(1 if p["channel"] == "X" else -1) * p["magnitude"] ** 2 for p in parts],
                f"X², −Y² · state {state['state']} · largest {dominant['occupied']} → {dominant['virtual']}",
            )
    if (
        mode == MODES[3]
        and data.get("bse_states")
        and "qp_gap_minus_excitation_eV" in data["bse_states"][0]
    ):
        return series(
            [r["qp_gap_minus_excitation_eV"] for r in data["bse_states"]], "QP gap − Ω (eV) · state"
        )
    if mode == MODES[4]:
        for names, title in [
            (
                ("mp2_opposite_spin_Ha", "mp2_same_spin_Ha", "mp2_correlation_Ha"),
                "OS / SS / MP2 (Ha)",
            ),
            (("exact_exchange_Ha", "rpa_correlation_Ha"), "EXX / RPA correlation (Ha)"),
        ]:
            if all(key in data for key in names):
                return series([data[k] for k in names], title)
    if mode in MODES[5:]:
        key = "occupations" if mode == MODES[5] else "occupation_covariance"
        if key in data:
            arr = data[key][frame] if "step" in data else data[key]
            return series(arr if key == "occupations" else np.diag(arr), mode + " · orbital")
    raise ValueError("Select a matching correlated archive and state")
