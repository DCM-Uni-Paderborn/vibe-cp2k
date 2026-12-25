"""Orbital-relaxed, single-determinant density differences for CP2K MOM jobs."""

import hashlib
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def report_mom(body, log):
    marker = re.findall(r"(?m)^\s*# vibe-cp2k MOM = (Reference|Alpha|Beta)\s*$", body)
    if len(marker) != 1 or "SCF run converged" not in log or "SCF run NOT converged" in log:
        raise ValueError("Expected one converged MOM job")
    channel = marker[0]
    values = {"mom_state": channel}
    if channel != "Reference":
        if "MOM enabled" not in log:
            raise ValueError("CP2K did not confirm MOM")
        for op, key in (("DEOCC", "mom_from"), ("OCC", "mom_to")):
            indices = re.findall(r"(?im)^\s*" + op + "_" + channel + r"\s+(\d+)\s*$", body)
            if len(indices) != 1:
                raise ValueError("Expected one MOM promotion in the selected spin channel")
            values[key] = int(indices[0])
    clean = re.sub(r"(?is)&MOM\s+ON\b.*?&END MOM\b", "", body)
    clean = "\n".join(
        line.strip()
        for line in clean.splitlines()
        if line.strip() and not re.match(r"(?i)^\s*(?:#|WFN_RESTART_FILE_NAME\b|SCF_GUESS\b)", line)
    )
    values["mom_reference"] = hashlib.sha256(clean.encode()).hexdigest()
    return values


def difference(reference, excited, dest):
    from vibeviewer.qvf import QVFReader

    from .archive import validate_archive
    from .observables import attach, read
    from .volumes import builder_for, matching

    if dest.suffix.lower() != ".qvf" or dest.exists() or dest.is_symlink():
        raise ValueError("Choose a new .qvf file for the difference")
    with QVFReader(reference) as gs, QVFReader(excited) as ex:
        ref, job = read(gs), read(ex)
        if (
            ref.get("mom_state") != "Reference"
            or job.get("mom_state") not in ("Alpha", "Beta")
            or not ref.get("mom_reference")
            or ref["mom_reference"] != job.get("mom_reference")
            or not matching(gs, ex)
            or any(gs.read_structure().pbc)
            or gs.read_json_member("wf", "basis") != ex.read_json_member("wf", "basis")
        ):
            raise ValueError(
                "Select the matching UKS reference and MOM state with identical basis, geometry and settings"
            )
        energies = []
        for r in (gs, ex):
            total = r.manifest_json()["energies"]["total"]
            if total["units"] != "hartree" or not np.isfinite(total["value"]):
                raise ValueError("Expected CP2K total energy in hartree")
            energies.append(total["value"])
        b = builder_for(ex)
        for kind in ("density", "spin"):

            def field(r, kind=kind):
                ids = [s.id for s in r.sections if s.kind == "volume." + kind]
                if len(ids) != 1:
                    raise ValueError("Expected one total and one spin density per calculation")
                return r.read_json_member(ids[0], "grid"), r.read_volume_data(ids[0])

            grid, a = field(gs)
            other, c = field(ex)
            if grid != other or not np.isfinite(a).all() or not np.isfinite(c).all():
                raise ValueError("MOM grids must be finite and identical")
            sid = "delta_scf_" + kind
            b.add_json(
                sid,
                "volume.difference",
                "grid",
                grid,
                section_extra={
                    "label": "ΔSCF · " + kind + " difference",
                    "structure_ref": ex.shown_structure_id,
                },
            )
            b.add_binary(sid, "volume.difference", "data", c - a, "float64")
            job[sid + "_integral_e"] = float(
                np.sum(c - a) * abs(np.linalg.det(grid["voxel_vectors"]))
            )
        job["delta_scf_Ha"] = energies[1] - energies[0]
        job["reference_energy_Ha"] = energies[0]
        attach(b, job)
        with TemporaryDirectory(dir=dest.parent, prefix=".mom-") as work:
            temp = Path(work) / dest.name
            temp.write_bytes(b.to_bytesio().getvalue())
            validate_archive(temp)
            dest.hardlink_to(temp)
