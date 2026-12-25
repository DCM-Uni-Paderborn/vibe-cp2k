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
    if method not in ("FIST", "QMMM"):
        return {}, {}
    st = built_structure(builder, "structure")
    report = {"method": method}
    groups = {"all": list(range(len(st["atoms"])))}
    for kind in ("MACE", "DEEPMD"):
        block = re.search(r"(?ims)^\s*&" + kind + r"\b(.*?)^\s*&END\b", body)
        if block:
            report["potential"] = kind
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
        values = excited(text)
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
        if base.has_section("forces"):
            report.update(force_metrics(-base.read_forces("forces").gradient, groups))
        attach(builder, report)
        return True
    return False


def dynamics(builder, body, xyz, steps):
    from .trajectory import _xyz_frames
    from .volumes import built_structure

    report, groups = model(builder, body, xyz.parent)
    if not report:
        return
    report["step"] = steps
    table = xyz.with_name(re.sub(r"-pos-(\d+)\.xyz$", r"-\1.ener", xyz.name))
    if table.is_file() and not table.is_symlink():
        data = np.loadtxt(table, ndmin=2)
        if data.shape[1] == 7 and np.all(np.isfinite(data)) and np.all(np.diff(data[:, 0]) > 0):
            ids = np.searchsorted(data[:, 0], steps)
            valid = ids < len(data)
            valid[valid] = data[ids[valid], 0] == np.array(steps)[valid]
            for j, label in enumerate(
                ("time_fs", "kinetic_Ha", "temperature_K", "potential_Ha", "conserved_Ha"), 1
            ):
                report[label] = [
                    float(data[i, j]) if ok else None for i, ok in zip(ids, valid, strict=True)
                ]
    forces = xyz.with_name(xyz.name.replace("-pos-", "-frc-"))
    if (
        forces.is_file()
        and not forces.is_symlink()
        and re.search(r"(?im)^\s*&FORCES\b", body)
        and not re.search(r"(?ims)^\s*&FORCES\b(?:(?!&END).)*?^\s*UNIT\b", body)
    ):
        names = [a["symbol"] for a in built_structure(builder, "structure")["atoms"]]
        values = {}
        for i, t, _, symbols, f, _ in _xyz_frames(forces):
            if symbols != names or i in values:
                raise ValueError("MD force steps or atoms differ")
            values[i] = (t, force_metrics(f, groups))
        for idx, i in enumerate(steps):
            if i not in values:
                continue
            t, metrics = values[i]
            actual = report["time_fs"][idx] if "time_fs" in report else None
            if t is not None and actual is not None and abs(t - actual) > 5e-4:
                raise ValueError("MD forces differ in time")
            for key, v in metrics.items():
                report.setdefault(key, [None] * len(steps))[idx] = v
    attach(builder, report)


def lines(report, frame=0):
    """Keep long numeric tables out of the reactive state sent to the browser."""
    out = []
    for name, value in report.items():
        if isinstance(value, list) and "step" in report and name != "qm_atoms_1based":
            if not 0 <= frame < len(value):
                raise ValueError("No matching CP2K result for this frame")
            value = value[frame]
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
