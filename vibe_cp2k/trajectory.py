"""Pair a CP2K position history with independently verifiable per-step orbitals."""

import inspect
import json
import re
import shutil
import sys
import tempfile
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
from qvf.convert import _validated, import_cp2k_xyz
from vibeviewer.qvf import QVFReader
from vibeviewer.qvf_writer import QVFArchiveBuilder, structure_payload

from .volumes import builder_for
from .wavefunction import add_orbitals, orbital_info


def import_positions(log, xyz, output):
    """Supply periodicity explicitly and match each varying cell by step and time."""
    text = log.read_text(errors="replace")
    axes = re.search(r"CELL\| Periodicity\s+(\S+)", text)
    kwargs = {}
    if axes and axes.group(1) != "NONE":
        history = xyz.with_name(re.sub(r"-pos-(\d+)\.xyz$", r"-\1.cell", xyz.name))
        kwargs = {"cell": log, "cell_format": "cp2k-out"}
        if history != xyz and history.is_file() and not history.is_symlink():
            parameters = inspect.signature(import_cp2k_xyz).parameters
            if "cell_history" in parameters:
                kwargs["cell_history"] = history
            elif "log" in parameters:
                kwargs = {"cell": history, "cell_format": "cp2k-cell", "log": log}
            else:
                raise ValueError("This QVF version cannot import a CP2K cell history")
        elif re.search(r"MD\| Ensemble Type\s+NPT", text):
            raise ValueError("Periodic NPT data need the matching cell history")
    return import_cp2k_xyz(xyz, output, **kwargs)


def native_frame(frame, sid, ref, st, source):
    """Relink the native sections after matching positions and lattice to this step."""
    with QVFReader(source) as reader:
        current = reader.read_structure()
        if (
            list(st.pbc) != list(current.pbc)
            or len(current.atoms) != len(st.atoms)
            or any(
                a.symbol != b.symbol or not np.allclose(a.position, b.position, atol=2e-5, rtol=0)
                for a, b in zip(st.atoms, current.atoms, strict=True)
            )
            or (
                any(st.pbc)
                and not np.allclose(st.lattice_vectors, current.lattice_vectors, atol=2e-5, rtol=0)
            )
        ):
            raise ValueError("Native QVF geometry differs from the MD step")
        kind = reader.get_section("wf").kind
        if kind == "wavefunction.gto":
            reader.read_wavefunction_gto("wf")
        elif kind == "wavefunction.bloch":
            reader.read_wavefunction_bloch("wf")
        else:
            raise ValueError("Missing native GTO/Bloch wavefunction")
        for sec in reader.manifest_json()["sections"]:
            original = sec["id"]
            if original == "structure":
                continue
            if original not in ("wf", "wf_density", "wf_spinors"):
                raise ValueError("Unrecognized native frame extension")
            target = sid + original[2:]
            props = {"structure_ref": ref} if original == "wf" else {"x_parent": sid}
            for role, member in sec["members"].items():
                if "shape" in member:
                    frame.add_binary(
                        target,
                        sec["kind"],
                        role,
                        reader.read_binary_member(original, role),
                        "float64",
                        section_extra=props,
                    )
                else:
                    value = reader.read_json_member(original, role)
                    if role == "basis":
                        value["structure_ref"] = ref
                    for key in ("x_spinor", "x_density_matrix"):
                        if key in value:
                            value[key]["section"] = sid + value[key]["section"][2:]
                    frame.add_json(target, sec["kind"], role, value, section_extra=props)


def pack(log, xyz, output):
    """Stream one electronic step at a time. Never modify a source file."""
    match = re.fullmatch(r"(.+)-pos-(\d+)\.xyz", xyz.name)
    if not match:
        raise ValueError("Select the original PROJECT-pos-N.xyz trajectory")
    project, run = match.groups()
    steps = [int(x) for x in re.findall(r"(?m)^\s*i\s*=\s*(\d+)\s*,", xyz.read_text())]
    if not steps or steps != sorted(set(steps)):
        raise ValueError("Expected distinct ascending MD step numbers")
    text = log.read_text(errors="replace")
    reported = [int(x) for x in re.findall(r"MD\| Step number\s+(\d+)", text)]
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".orbitals-") as work:
        base = Path(work) / "positions.qvf"
        positions = xyz
        checkpoint = xyz.with_name("checkpoint.xyz")
        if steps == reported and checkpoint.is_file() and not checkpoint.is_symlink():
            first = re.findall(r"(?m)^\s*i\s*=\s*(\d+)\s*,", checkpoint.read_text())
            if len(first) != 1 or int(first[0]) + 1 != steps[0]:
                raise ValueError("Restart geometry and trajectory have inconsistent steps")
            steps.insert(0, int(first[0]))
            positions = Path(work) / xyz.name
            with positions.open("wb") as target, xyz.open("rb") as frames:
                target.write(checkpoint.read_bytes())
                shutil.copyfileobj(frames, target)
            history = xyz.with_name(f"{project}-{run}.cell")
            if history.is_file() and not history.is_symlink():
                initial = xyz.with_name("checkpoint.cell")
                if not initial.is_file() or initial.is_symlink():
                    raise ValueError("Missing original cell for the restart geometry")
                rows = history.read_text().splitlines(keepends=True)
                header = rows.pop(0) if rows and rows[0].lstrip().startswith("#") else ""
                (Path(work) / history.name).write_text(header + initial.read_text() + "".join(rows))
        if not reported or steps[1:] != reported:
            raise ValueError("MD step numbers differ from the CP2K output")
        import_positions(log, positions, base)
        with QVFReader(base) as reader:
            builder = builder_for(reader)
            structure = reader.read_structure()
            traj = reader.read_trajectory("trajectory")
            cells = (
                reader.read_binary_member("trajectory", "lattice")
                if "lattice" in reader.get_section("trajectory").members
                else None
            )
            if len(steps) != len(traj.coords):
                raise ValueError("Trajectory step count differs from the coordinate count")
            pbc = re.findall(r"CELL\| Periodicity\s+(\S+)", text)
            if not pbc or pbc[0] != ("XYZ" if cells is not None else "NONE"):
                raise ValueError("MD orbital import needs matching periodicity and cell history")

            def geometry(i):
                atoms = [
                    replace(a, position=pos)
                    for a, pos in zip(structure.atoms, traj.coords[i], strict=True)
                ]
                return replace(
                    structure, atoms=atoms, lattice_vectors=cells[i] if cells is not None else None
                )

            native = xyz.with_name(f"{project}-orbitals-{run}_{steps[0]}.qvf").is_file()
            info = None if native else orbital_info(text, geometry(0), len(steps))
            ext = "qvf" if native else "mokp" if info.nk else "molden"
            index = []
            manifest = builder.manifest
            if native or info.soc:
                manifest.setdefault("extensions", {})["x_vibyverse"] = {
                    "version": "1.0",
                    "critical": False,
                }
            manifest["viewer_defaults"] = {"auto_open": ["trajectory"]}
            section = next(s for s in manifest["sections"] if s["id"] == "trajectory")
            section["x_wavefunction_frames"] = index
            section["label"] = f"CP2K MD · {len(steps)} wavefunctions"
            dest = Path(work) / "frames.qvf"
            with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as z:
                for path, data in builder.members():
                    z.writestr(path, data)
                for i, step in enumerate(steps):
                    source = xyz.with_name(f"{project}-orbitals-{run}_{step}.{ext}")
                    if not source.is_file() or source.is_symlink():
                        raise ValueError(f"Missing orbitals for step {step}: {source.name}")
                    st = geometry(i)
                    frame = QVFArchiveBuilder()
                    ref = f"geometry_{step}"
                    sid = f"wf_{step}"
                    payload = structure_payload(
                        [
                            {
                                "symbol": a.symbol,
                                "atomic_number": a.atomic_number,
                                "position": a.position.tolist(),
                            }
                            for a in st.atoms
                        ],
                        st.pbc,
                        st.lattice_vectors,
                    )
                    frame.add_json(ref, "structure", "structure", payload)
                    try:
                        if native:
                            native_frame(frame, sid, ref, st, source)
                        else:
                            add_orbitals(frame, sid, ref, st, replace(info, frame=i), source)
                    except (ValueError, OSError) as exc:
                        raise ValueError(f"MD step {step}: {exc}") from exc
                    index.append({"step": step, "structure": ref, "wavefunction": sid})
                    for sub in frame.manifest["sections"]:
                        sub["x_trajectory_frame"] = i
                        manifest["sections"].append(sub)
                    for path, data in frame.members():
                        z.writestr(path, data)
                z.writestr(
                    "manifest.json",
                    json.dumps(manifest, allow_nan=False),
                    compress_type=zipfile.ZIP_STORED,
                )
            _validated(dest)
            if output.exists() or output.is_symlink():
                raise FileExistsError(output)
            output.hardlink_to(dest)
    return len(steps)


if __name__ == "__main__":
    xyz = Path(sys.argv[1])
    try:
        count = pack(Path("calculation.out"), xyz, xyz.with_suffix(".qvf"))
        print(f"QVF includes {count} MD wavefunctions")
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"Keeping trajectory orbitals separate: {exc}", file=sys.stderr)
        sys.exit(1)
