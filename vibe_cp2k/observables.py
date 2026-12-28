"""Optional CP2K numerical records alongside standard QVF sections."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np


def attach(builder, report):
    json.dumps(report, allow_nan=False)
    builder.manifest.setdefault("extensions", {}).setdefault(
        "x_cp2k", {"version": "1.0", "critical": False}
    )
    builder.add_json(
        "cp2k_results",
        "x_cp2k.analysis",
        "metadata",
        report,
        section_extra={
            "label": "CP2K observables",
            "structure_ref": "structure",
            "critical": False,
        },
    )


def read(reader):
    if not reader or not reader.has_section("cp2k_results"):
        raise ValueError("No CP2K analysis in this archive")
    if reader.get_section("cp2k_results").kind != "x_cp2k.analysis":
        raise ValueError("Unexpected analysis section")
    return reader.read_json_member("cp2k_results", "metadata")


def keyword(body, name):
    hit = re.search(r"(?im)^[ \t]*" + name + r"[ \t]+([^#!\n]+)", body)
    return hit[1].strip().strip('"') if hit else ""


def model(builder, body, folder):
    from .runtime import DATA
    from .volumes import built_structure

    method = keyword(body, "METHOD").upper()
    if method not in ("FIST", "QMMM", "NNP", "EIP"):
        return {}, {}
    st = built_structure(builder, "structure")
    report = {"method": method}
    if method == "FIST":
        if m := re.search(r"(?m)^\s*# vibe-cp2k AMBER ([0-9a-f]{64}) (\d+)\s*$", body):
            report.update(potential="AMBER", topology_sha256=m[1], bonds=int(m[2]))
        elif keyword(body, "PARMTYPE").upper() == "CHM":
            report["potential"] = "CHARMM"
    if method == "EIP":
        report["potential"] = keyword(body, "EIP_MODEL")
    if method == "NNP":
        report["model_file"] = Path(keyword(body, "NNP_INPUT_FILE_NAME")).name
        report["model_count"] = len(re.findall(r"(?im)^\s*&MODEL\b", body))
    groups = {"all": list(range(len(st["atoms"])))}
    for kind in ("MACE", "DEEPMD", "NEQUIP"):
        block = re.search(r"(?ims)^\s*&" + kind + r"\b(.*?)^\s*&END\b", body)
        if block:
            report["potential"] = keyword(block[1], "MODEL_TYPE").upper() or kind
            report["element_order"] = keyword(block[1], "ATOMS")
            name = Path(keyword(block[1], "POT_FILE_NAME"))
            report["model_file"] = name.name
            for root in (folder, DATA):
                path = root / name
                if (
                    path.is_file()
                    and not path.is_symlink()
                    and path.resolve().is_relative_to(root.resolve())
                ):
                    with path.open("rb") as f:
                        report["model_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
                    break
    if method == "QMMM":
        report["coupling"] = keyword(body, "ECOUPL")
        report["link_count"] = len(re.findall(r"(?im)^\s*&LINK\b", body))
        qm = set()
        for block in re.findall(r"(?ims)^\s*&QM_KIND\b(.*?)^\s*&END\b", body):
            for row in re.findall(r"(?im)^[ \t]*MM_INDEX[ \t]+([^#!\n]+)", block):
                for tok in row.split():
                    if not tok.isdigit():
                        return report, groups
                    qm.add(int(tok) - 1)
        if qm and qm.issubset(groups["all"]):
            groups["qm"] = sorted(qm)
            groups["mm"] = sorted(set(groups["all"]) - qm)
            st["regions"] = [
                {"name": k.upper(), "role": k, "atoms": groups[k]}
                for k in ("qm", "mm")
                if groups[k]
            ]
            report["qm_atoms_1based"] = [i + 1 for i in groups["qm"]]
            builder.add_json("structure", "structure", "structure", st)
    return report, groups


def force_metrics(f, groups):
    if not np.isfinite(f).all() or f.shape != (len(groups["all"]), 3):
        raise ValueError("Invalid CP2K force array")
    result = {}
    for name, ids in groups.items():
        if ids:
            norms = np.linalg.norm(f[ids], axis=1)
            result[name + "_rms_Ha_per_bohr"] = float(np.sqrt(np.mean(norms**2)))
            result[name + "_max_Ha_per_bohr"] = float(np.max(norms))
            result[name + "_max_atom_1based"] = int(ids[np.argmax(norms)]) + 1
    return result


def single(builder, base, body, folder, text, project="calculation"):
    from .excitations import excited

    report, groups = model(builder, body, folder)
    if not report:
        from .response import collect

        values = excited(text)
        if keyword(body, "RUN_TYPE").upper() in {"LR", "LINEAR_RESPONSE", "MTLR"}:
            values.update(collect(text, folder, project))
        if any(key in values for key in ("rpa_correlation_Ha", "mp2_correlation_Ha", "gw_gap_eV")):
            from .studies import settings

            values.update(settings(body))
        if "mp2_correlation_Ha" in values and keyword(body, "SCALE_S") and keyword(body, "SCALE_T"):
            for name, key in [("opposite", "SCALE_S"), ("same", "SCALE_T")]:
                w = float(keyword(body, key))
                values[f"mp2_{name}_factor"] = w
                values[f"mp2_{name}_scaled_Ha"] = w * values[f"mp2_{name}_spin_Ha"]
            if (
                abs(
                    values["mp2_opposite_scaled_Ha"]
                    + values["mp2_same_scaled_Ha"]
                    - values["mp2_correlation_Ha"]
                )
                > 1e-8
            ):
                raise ValueError("Scaled MP2 pair energies do not sum to correlation")
        if re.search(r"(?im)^\s*METHOD\s+OFGPW\s*$", body):
            from .levels import orbital_free
            from .real_space import ofgpw

            values.update(orbital_free(text))
            values.update(ofgpw(builder, base, folder, project, text, body))
        if re.search(
            r"(?im)^\s*METHOD\s+(?:SIRIUS|DFTB|XTB|PM[36](?:-FM)?|AM1|MNDO[D]?|RM1|PDG|PNNL)\s*$",
            body,
        ):
            from .levels import levels

            spatial = re.findall(r"(?m)^[ \t]*# VIBE_CP2K SPATIAL ([^\n]+)$", body)
            values.update(levels(text, final_table=bool(spatial)))
            if keyword(body, "METHOD").upper() == "SIRIUS":
                from .pw_spectra import attach as attach_pw

                values.update(
                    attach_pw(
                        builder, body, folder, project, text, len(base.read_structure().atoms)
                    )
                )
            if spatial:
                from .minimal import attach_fields

                if len(spatial) != 1:
                    raise ValueError("Multiple spatial field requests in a single calculation")
                attach_fields(builder, base, folder, body, text, values, spatial[0].strip())
        if "# vibe-cp2k MOM =" in body:
            from .delta_scf import report_mom

            values.update(report_mom(body, text))
        if "&NTO_ANALYSIS" in body.upper():
            from .nto import attach_ntos

            attach_ntos(builder, base, folder, body, text, values.get("excitations", []), project)
        if values:
            attach(builder, {"method": "Quickstep", **values})
            return True
    if report:
        if report["method"] == "FIST" and "&DERIVATIVES" in body.upper():
            from .history import contributions

            rows = list(contributions(iter(text.splitlines(keepends=True))))
            if len(rows) == 1:
                report.update(rows[0])
        if report["method"] == "QMMM":
            terms = re.findall(r"(?m)QMMM\| QMMM Total Energy .*?:\s+(\S+)", text)
            total = re.findall(r"ENERGY\| Total FORCE_EVAL\s+\(\s*QMMM\s*\).*?\]\s+(\S+)", text)
            if terms and total:
                report["qm_with_coupling_Ha"] = float(terms[-1])
                report["mm_remainder_Ha"] = float(total[-1]) - float(terms[-1])
        if base.has_section("forces"):
            report.update(force_metrics(-base.read_forces("forces").gradient, groups))
        attach(builder, report)
        return True
    return False


def lines(report, frame=0):
    """Keep long numeric tables out of the reactive state sent to the browser."""
    out = []
    for name, value in report.items():
        if isinstance(value, list) and "step" in report and name != "qm_atoms_1based":
            if not 0 <= frame < len(value):
                raise ValueError("No matching CP2K result for this frame")
            value = value[frame]
        if name == "bse_states":
            for s in value[:100]:
                strength = (
                    f"   f = {s['oscillator_strength']:.5g}" if "oscillator_strength" in s else ""
                )
                out.append(f"BSE state {s['state']}   {s['energy_eV']:g} eV" + strength)
            continue
        if name == "excitations":
            for s in value[:100]:
                out.append(
                    f"State {s['state']}   {s['energy_eV']:g} eV   f = {s['oscillator_strength']:.5g}"
                )
                if "nto_pairs" in s:
                    out.append(f"    Unrelaxed ΔQ {s['integrated_difference_e']:.3g} e")
                    for pair in s["nto_pairs"][:10]:
                        out.append(
                            f"    NTO {pair['pair']} · spin {pair['spin']} · λ {pair['weight']:.5f}"
                        )
                for tr in s["transitions"][:4]:
                    out.append(f"    {tr['occupied']} → {tr['virtual']}   {tr['amplitude']:+.5g}")
            continue
        if name == "spin_orbitals":
            for spin, block in value.items():
                out.append(
                    f"{spin.title()} orbitals · {len(block['occupations'])} states · {sum(block['occupations']):g} electrons"
                )
            continue
        if name == "mo_coefficients":
            out.append(f"MO coefficient matrix · {len(value)} AOs × {len(value[0])} orbitals")
            continue
        if name == "evgw_history":
            out.append("GW gaps (eV) · " + " → ".join(f"{r['gap_eV']:.5f}" for r in value))
            continue
        if name == "gw_levels":
            for r in value[:100]:
                out.append(
                    f"MO {r['mo']} ({r['type']})   SCF {r['scf_eV']:.5g} → GW {r['gw_eV']:.5g} eV"
                )
            continue
        if isinstance(value, float):
            value = f"{value:.9g}"
        if isinstance(value, (list, dict)):
            value = json.dumps(value, ensure_ascii=False)
        out.append(f"{name.replace('_', ' ')}   {str(value)[:500]}")
    return "\n".join(out)


def bind(viewer):
    from . import host

    state = viewer.server.state
    state.cp_observables = ""

    @host.watch(viewer, "selected_section", "trajectory_frame", "section_list")
    def refresh(**kwargs):
        reader = getattr(viewer, "reader", None)
        state.cp_observables = ""
        if not reader or not getattr(reader, "has_section", lambda _: False)("cp2k_results"):
            return
        try:
            state.cp_observables = lines(
                read(reader), int(getattr(state, "trajectory_frame", 0) or 0)
            )
        except (ValueError, TypeError, KeyError, OSError) as exc:
            state.cp_observables = f"CP2K results unavailable · {exc}"

    viewer.ctrl.set("cp_inspect_results")(refresh)
    refresh()
