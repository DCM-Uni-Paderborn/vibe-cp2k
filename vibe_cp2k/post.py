"""Periodic RI correlation on a gamma reference and spin-resolved exciton workflows."""

from contextlib import chdir

from .edit import parse, select
from .electronic import calculate
from .excitations import excited
from .generator import build
from .quickstep import section, token


def mesh(key, value):
    a = list(map(int, value.split()))
    if len(a) != 3 or min(a) < 1:
        raise ValueError("Check positive mesh dimensions")
    return key + " " + " ".join(map(str, a))


def run(mode, xyz, cfg, opts, dest, plan, charge, mult):
    opts = opts | {
        "method": "Quickstep",
        "run": "ENERGY",
        "wavefunction": "Off",
        "kmesh": "",
        "scf": "Diagonalization",
        "correlation": "None",
        "bse": "Off",
        "electronic": "GPW",
    }
    theory = cfg.get("theory", "G0W0")
    if mode == "Periodic correlation":
        opts["boundary"] = "XYZ"
        if theory == "RI-RPA":
            mesh("KPOINTS", cfg["mesh"])
            if 2 in map(int, cfg["mesh"].split()):
                raise ValueError(
                    "RI-RS-RPA needs odd counts or at least four points on each even axis"
                )
            opts["kmesh"] = cfg["mesh"]
    else:
        opts["boundary"] = "NONE"
    tree = parse(build(xyz, opts, charge, mult, ranks=plan.ranks))
    fe = select(tree, "FORCE_EVAL")
    dft = select(fe, "DFT")
    xc = select(dft, "XC")
    sub = select(fe, "SUBSYS")
    for item in sub.children if theory != "RI-RPA" else []:
        if getattr(item, "name", "") == "KIND":
            item.children.append("BASIS_SET RI_AUX " + token(cfg.get("aux_basis", "RI_DZVP-GTH")))
    if not any(isinstance(c, str) and "HFX_BASIS" in c for c in dft.children):
        dft.children.append("BASIS_SET_FILE_NAME HFX_BASIS")
    poles = int(cfg["poles"])
    if poles < 2:
        raise ValueError("Use at least two quadrature points")
    if mode == "Periodic correlation":
        if theory == "RI-MP2":
            if cfg["cut"] <= 0:
                raise ValueError("Provide positive truncation radius")
            xc.children = parse(
                section("XC_FUNCTIONAL NONE")
                + "\n"
                + section(
                    "HF",
                    "FRACTION 1",
                    section(
                        "INTERACTION_POTENTIAL",
                        "POTENTIAL_TYPE TRUNCATED",
                        f"CUTOFF_RADIUS [angstrom] {float(cfg['cut'])}",
                    ),
                )
            ).children
            wf = section("WF_CORRELATION", section("RI_MP2"))
        elif theory == "RI-RPA":
            scf = select(dft, "SCF")
            scf.children = [
                c for c in scf.children if not isinstance(c, str) or not c.startswith("ADDED_MOS")
            ]
            scf.children.append("ADDED_MOS -1")
            dft.children.append("SORT_BASIS EXP")
            wf = section(
                "WF_CORRELATION",
                section(
                    "RI_RS_RPA",
                    f"NUM_TIME_FREQ_POINTS {poles}",
                    section(
                        "RI_RS",
                        "TIKHONOV 1.e-8",
                        section("AUTO_RI", "RI_AO_RATIO 3"),
                        section(
                            "GRID_OPTIMIZATION",
                            "CUTOFF_ATOMIC_CLUSTER [angstrom] 2.5",
                            "MAX_ITER 20",
                            "RS_AO_RATIO 6",
                        ),
                    ),
                ),
            )
        elif theory == "G0W0":
            dft.children.append("SORT_BASIS EXP")
            gw = (
                section(
                    "GW",
                    f"CORR_OCC {int(cfg['occ'])}",
                    f"CORR_VIRT {int(cfg['virt'])}",
                    mesh("KPOINTS_SELF_ENERGY", cfg["sigma_mesh"]),
                    "RI_SIGMA_X",
                )
                if theory == "G0W0"
                else ""
            )
            wf = section(
                "WF_CORRELATION",
                section("INTEGRALS", "SIZE_LATTICE_SUM 2"),
                section("LOW_SCALING", mesh("KPOINTS", cfg["mesh"]), "REGULARIZATION_RI 1e-3"),
                section("RI_RPA", f"RPA_NUM_QUAD_POINTS {poles}", gw),
            )
        else:
            raise ValueError("Check periodic correlation method")
    else:
        n = int(cfg["states"])
        if n < 1:
            raise ValueError("Choose a positive excitation count")
        open_shell = mult != 1 or opts.get("spin") == "UKS"
        nto = (
            section(
                "NTO_ANALYSIS",
                "CUBE_FILES " + ("T" if cfg["nto"] == "Cubes" else "F"),
                f"NUM_PRINT_EXC_NTOS {n}",
            )
            if not open_shell and cfg["nto"] != "Off"
            else ""
        )
        bse = section(
            "BSE",
            "BSE_DIAG_METHOD FULLDIAG",
            "TDA " + ("ON" if cfg["model"] == "TDA" else "OFF"),
            f"NUM_PRINT_EXC {n}",
            "" if open_shell else f"NUM_PRINT_EXC_DESCR {n}\nPRINT_DIRECTIONAL_EXC_DESCR T",
            nto,
        )
        wf = section(
            "WF_CORRELATION",
            section(
                "RI_RPA",
                f"RPA_NUM_QUAD_POINTS {poles}",
                section("GW", "CORR_MOS_OCC -1", "CORR_MOS_VIRT -1", "SELF_CONSISTENCY G0W0", bse),
            ),
        )
    xc.children.extend(parse(wf).children)
    with chdir(dest):
        export = mode == "Excitons" and cfg.get("vectors") == "On"
        marker = "# VIBE_CP2K BSE_VECTORS\n" if export else ""
        text = marker + "\n".join(tree.lines()) + "\n"
        if export:
            from .response_io import select_engine, signed_input

            if select_engine("bse")[1] == "native":
                text = signed_input(text)
        log = calculate(text, plan)
        result = summarize(mode, theory, log)
        if export:
            import numpy as np

            from .bse_dynamics import vectors

            np.savez_compressed("exciton.npz", **vectors(log))
            result["signed_amplitudes"] = "exciton.npz"
        return result


def summarize(mode, theory, log):
    import re

    data = {"method": mode, "reference": theory, **excited(log)}
    if mode == "Excitons":
        states = data["bse_states"]
        data["excitation_eV"] = [s["energy_eV"] for s in states]
        if all("exciton" in s for s in states):
            data["exciton_size_A"] = [s["exciton"]["size_A"] for s in states]
        if states and all("printed_components" in state for state in states):
            for channel in ("X", "Y"):
                for spin in ("alpha", "beta", "restricted"):
                    rows = [
                        [
                            c
                            for c in state["printed_components"]
                            if c["channel"] == channel and c.get("spin", "restricted") == spin
                        ]
                        for state in states
                    ]
                    if any(rows):
                        data[f"printed_{spin}_{channel}_norm2"] = [
                            sum(c["magnitude"] ** 2 for c in row) for row in rows
                        ]
        if data.get("bse_spin") == "UKS":
            data["notice"] = "This CP2K version skips open-shell descriptors and NTOs"
    elif theory == "G0W0":
        data["direct_gap_eV"] = list(
            map(float, re.findall(r"GW direct gap at current kpoint \(eV\)\s+(\S+)", log))
        )
        data["gw_gap_eV"] = float(re.findall(r"GW bandgap \(eV\)\s+(\S+)", log)[-1])
        data["kpoints"] = [
            list(map(float, m))
            for m in re.findall(r"Kpoint\s+\d+\s+/\s+\d+\s+xkp =\s*(\S+)\s+(\S+)\s+(\S+)", log)
        ]
    elif theory == "RI-RPA":
        data["ri_rs_total_Ha"] = float(re.findall(r"RI-RS-RPA\| Total energy.*?:\s+(\S+)", log)[-1])
    return data
