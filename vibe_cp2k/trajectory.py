"""Pair a CP2K position history with independently verifiable per-step orbitals."""

import hashlib
import inspect
import json
import re
import sys
import tempfile
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
from qvf.convert import import_cp2k_xyz
from vibeviewer.qvf import QVFReader
from vibeviewer.qvf_writer import QVFArchiveBuilder, structure_payload

from vibe_cp2k.archive import validate_archive
from vibe_cp2k.provenance import cell_axes as _cell_axes

from .extensions import LEGACY_SPINOR_KIND, SPINOR_KIND
from .provenance import orbital_requests
from .volumes import builder_for
from .wavefunction import _numbers, add_orbitals, orbital_info
from .xmol import _xyz_frames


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


def native_frame(frame, sid, ref, st, source, *, density=False, body=""):
    """Relink the native sections after matching positions and lattice to this step."""
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"Missing native QVF file: {source.name}")
    validate_archive(source)
    with QVFReader(source) as reader:
        sections = {s.id: s.kind for s in reader.sections}
        key = next(
            (
                values
                for tag, values in orbital_requests(body)
                if tag == "QVF"
                and (
                    values.get("FILENAME") == "orbitals"
                    if sid != "wf"
                    else values.get("FILENAME") in (None, "orbitals", "=" + source.name)
                )
            ),
            {},
        )
        for keyword, name, required in (
            ("DENSITY_MATRIX", "wf_density", density),
            ("SPINORS", "wf_spinors", False),
        ):
            if (
                required
                or key.get(keyword, "").upper() in {"T", "TRUE", ".TRUE.", "ON", "YES", "1"}
            ) and name not in sections:
                raise ValueError(f"Missing requested {keyword} in {source.name}")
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
            # A newly assembled trajectory always writes the current spinor
            # kind, even when individual native frames used the older name.
            if original == "wf_spinors":
                if sec["kind"] not in (SPINOR_KIND, LEGACY_SPINOR_KIND):
                    raise ValueError("Unexpected native spinor section kind")
                sec["kind"] = SPINOR_KIND
                if sid == "wf":
                    from .spinor import add_bands

                    add_bands(
                        frame,
                        ref,
                        reader.read_json_member("wf", "kpoints")["kpoints"],
                        reader.read_binary_member(original, "x_spinor_energies"),
                        reader.read_binary_member(original, "x_spinor_occupations"),
                    )
            if original == "wf_density" and sec["kind"] != "x_vibyverse.density_matrix":
                raise ValueError("Unexpected native density matrix section kind")
            if sec["kind"].startswith("x_"):
                namespace = sec["kind"].split(".", 1)[0]
                frame.set_root(
                    "extensions",
                    {
                        **frame.manifest.get("extensions", {}),
                        namespace: {"version": "1.0", "critical": False},
                    },
                )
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
                    if (
                        role == "mo_metadata"
                        and "wf_spinors" not in sections
                        and re.search(r"(?im)^\s*&SOC\b", body)
                    ):
                        value["x_scalar_reference_only"] = True
                    for key in ("x_spinor", "x_density_matrix"):
                        if key in value:
                            value[key]["section"] = sid + value[key]["section"][2:]
                    frame.add_json(target, sec["kind"], role, value, section_extra=props)


def _prepare(
    log, xyz, work, reported, cell_name, *, optimization=None, native_steps=False, body=""
):
    """Spool the coordinates; only step metadata and cells scale with frame count."""
    from itertools import chain

    stream = _xyz_frames(xyz)
    initial = next(stream, None)
    if initial is None:
        raise ValueError("Empty XYZ trajectory")
    frames = chain([initial], stream)
    checkpoint = xyz.with_name("checkpoint.xyz")
    restart = (
        reported
        and initial[0] == reported[0]
        and checkpoint.is_file()
        and not checkpoint.is_symlink()
    )
    if restart:
        extra = list(_xyz_frames(checkpoint))
        if len(extra) != 1 or extra[0][0] + 1 != initial[0]:
            raise ValueError("Restart geometry and trajectory have inconsistent steps")
        frames = chain(extra, frames)
    steps, times, energies = [], [], []
    first = None
    with (work / "coords.bin").open("wb") as spool:
        for step, time, energy, symbols, coords, raw in frames:
            if symbols != initial[3] or (time is None) != (initial[1] is None):
                raise ValueError(f"Inconsistent symbols or times at MD step {step}")
            if steps and step <= steps[-1]:
                raise ValueError("Expected distinct ascending MD step numbers")
            steps.append(step)
            times.append(time)
            energies.append(energy)
            coords.tofile(spool)
            if first is None:
                first = raw
            last = raw
    if reported is not None and (not reported or steps[1:] != reported):
        raise ValueError("MD step numbers differ from the CP2K output")
    repeated = False
    if optimization:
        observed = [int(i) for i in re.findall(r"OPT\| Step number\s+(\d+)", log.read_text())]
        if native_steps:
            if observed != [step - 1 for step in steps]:
                raise ValueError("Native EXTXYZ and optimization steps differ")
        elif observed != steps and observed != [0, *steps]:
            repeated = (
                len(steps) > 1
                and observed in (steps[:-1], [0, *steps[:-1]])
                and steps[-1] == steps[-2] + 1
                and "GEOMETRY OPTIMIZATION COMPLETED" in log.read_text()
                and energies[-1] == energies[-2]
            )
            if not repeated:
                raise ValueError("Optimization steps differ from the CP2K output")
            with (work / "coords.bin").open("rb") as f:
                size = len(initial[3]) * 3 * 8
                f.seek(-2 * size, 2)
                if f.read(size) != f.read(size):
                    raise ValueError("Repeated optimization geometry differs")
    elif len(steps) < 2:
        raise ValueError("A trajectory requires at least two frames")
    # Use the QVF converter for the endpoint structure and periodicity. The
    # actual trajectory coordinates are streamed from the spool below.
    sample = work / xyz.name
    sample.write_text(first + last if len(steps) > 1 else first)
    history = xyz.with_name(cell_name)
    cells = None
    if history.is_file() and not history.is_symlink():
        cursor = 0
        cells = np.empty((len(steps), 3, 3))
        with history.open() as rows, (work / cell_name).open("w") as excerpt:
            excerpt.write(rows.readline())
            if restart:
                start = xyz.with_name("checkpoint.cell")
                if not start.is_file() or start.is_symlink():
                    raise ValueError("Missing original cell for the restart geometry")
                rows = chain(start.read_text().splitlines(keepends=True), rows)
            previous = -1
            for line in rows:
                if not line.strip():
                    continue
                data = line.split()
                if len(data) != 12 or not data[0].isdigit() or int(data[0]) <= previous:
                    raise ValueError("Expected distinct ascending CP2K cell rows")
                previous = int(data[0])
                if cursor >= len(steps) or previous < steps[cursor]:
                    continue
                if previous != steps[cursor]:
                    raise ValueError(f"Missing cell for MD step {steps[cursor]}")

                t, *abc, volume = _numbers(" ".join(data[1:]), 11)
                cells[cursor] = np.asarray(abc).reshape(3, 3)
                if volume <= 0 or not np.isclose(
                    abs(np.linalg.det(cells[cursor])), volume, rtol=1e-8, atol=0
                ):
                    raise ValueError(f"Inconsistent cell volume at MD step {previous}")
                if not optimization and (times[cursor] is None or abs(times[cursor] - t) > 5e-4):
                    raise ValueError(f"Cell time differs at MD step {previous}")
                if cursor in (0, len(steps) - 1):
                    excerpt.write(line.rstrip() + "\n")
                cursor += 1
            if cursor != len(steps):
                raise ValueError(f"Missing cell for MD step {steps[cursor]}")
    base = work / "positions.qvf"
    axes = _cell_axes(body) if cells is not None and not optimization else None
    if optimization:
        if repeated and cells is not None and not np.array_equal(cells[-1], cells[-2]):
            raise ValueError("Repeated optimization cell differs")
        # Optimization .cell files identify steps, with no physical time.
        periodic = re.search(r"CELL\| Periodicity\s+(\S+)", log.read_text())
        if optimization == "CELL_OPT" and cells is None:
            raise ValueError("CELL_OPT requires the per-step cell history")
        if cells is not None and not periodic:
            raise ValueError("Missing optimization cell periodicity")
        # Never pass a variable-cell log as the source of a fixed lattice.
        # The step-aligned cells have already been checked above.
        args = (
            {"cell": log, "cell_format": "cp2k-out"}
            if cells is None and periodic and periodic[1] != "NONE"
            else {}
        )
        import_cp2k_xyz(sample, base, **args)
        if periodic and cells is not None:
            axes = periodic[1]
    elif axes:
        # LOW logs may omit CELL entirely. The full aligned cell history
        # was already validated above, including the two sampled endpoints.
        import_cp2k_xyz(sample, base)
    else:
        import_positions(log, sample, base)
    with QVFReader(base) as reader:
        builder = builder_for(reader)
        structure = reader.read_structure()
        if axes and axes != "NONE":
            pbc = tuple(axis in axes for axis in "XYZ")
            structure = replace(structure, pbc=pbc, dim=sum(pbc), lattice_vectors=cells[-1])
            payload = reader.read_json_member("structure", "structure")
            payload["pbc"] = list(pbc)
            payload["lattice_vectors"] = cells[-1].tolist()
            builder.add_json("structure", "structure", "structure", payload)
        if len(steps) == 1:
            return steps, builder, structure, cells if any(structure.pbc) else None, False
        metadata = reader.read_json_member("trajectory", "metadata")
        metadata.update(n_frames=len(steps), energies=energies)
        if any(structure.pbc):
            metadata["pbc"] = list(structure.pbc)
        builder.add_json("trajectory", "trajectory", "metadata", metadata)
        if times[0] is not None:
            builder.add_binary("trajectory", "trajectory", "times", np.asarray(times), "float64")
        if any(structure.pbc):
            if cells is None:
                cells = np.broadcast_to(structure.lattice_vectors, (len(steps), 3, 3))
            builder.add_binary("trajectory", "trajectory", "lattice", cells, "float64")
        else:
            cells = None
    return steps, builder, structure, cells, repeated


def _md_summary(log, target):
    """Retain the complete header and the per-step records used to verify orbitals."""
    header = True
    table = False
    keep = (
        "MD| Step number",
        "OPT| Step number",
        "GEOMETRY OPTIMIZATION COMPLETED",
        "SCF run",
        "[ABORT]",
        "PROGRAM ENDED AT",
        "PROGRAM STARTED AT",
        "GLOBAL| Run type",
        "BRILLOUIN|",
        "KPOINT_MO_DUMP|",
        "Number of electrons:",
        "Number of orbital functions:",
        "SOC| Number of spinors",
        "QS| Method:",
        "DFT| Charge",
        "DFT| Number of spin states",
        "MD| Ensemble Type",
        "CELL| Periodicity",
    )
    with log.open(errors="replace") as source, target.open("w") as stream:
        for line in source:
            if "Wavevector Basis" in line:
                table = True
            if header or table or any(marker in line for marker in keep):
                stream.write(line)
            if "MD| Step number" in line or "OPT| Step number" in line:
                header = False
            if table and "*****" in line:
                table = False


def pack(log, xyz, output, *, density=False, positions_only=False, body="", native_steps=False):
    """Publish a validated, complete archive; keep one electronic frame in RAM."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    match = re.fullmatch(r"(.+)-pos-(\d+)\.xyz", xyz.name)
    if not match:
        raise ValueError("Select the original PROJECT-pos-N.xyz trajectory")
    project, run = match.groups()
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".orbitals-") as tmp:
        work = Path(tmp)
        summary = work / "md.out"
        _md_summary(log, summary)
        text = summary.read_text()
        kind = re.search(r"GLOBAL\| Run type\s+(\S+)", text)
        optimization = kind[1] if kind and kind[1] in ("GEO_OPT", "CELL_OPT") else None
        reported = (
            None
            if positions_only or optimization
            else [int(x) for x in re.findall(r"MD\| Step number\s+(\d+)", text)]
        )
        if reported and body:
            interval = re.search(
                r"(?ims)^[ \t]*&TRAJECTORY\b(?:(?!^[ \t]*&END).)*?^[ \t]*&EACH\b(?:(?!^[ \t]*&END).)*?^[ \t]*MD[ \t]+(\d+)\b",
                body,
            )
            stride = int(interval[1]) if interval else 1
            if stride < 1:
                raise ValueError("Trajectory interval must be positive")
            reported = [step for step in reported if step % stride == 0]
        steps, builder, structure, cells, repeated = _prepare(
            summary,
            xyz,
            work,
            reported,
            f"{project}-{run}.cell",
            optimization=optimization,
            native_steps=native_steps,
            body=body,
        )
        dest = work / "frames.qvf"
        with (work / "coords.bin").open("rb") as spool:

            def geometry(i):
                spool.seek(i * len(structure.atoms) * 3 * 8)
                positions = np.fromfile(spool, dtype="<f8", count=len(structure.atoms) * 3).reshape(
                    -1, 3
                )
                atoms = [
                    replace(a, position=pos)
                    for a, pos in zip(structure.atoms, positions, strict=True)
                ]
                return replace(
                    structure, atoms=atoms, lattice_vectors=cells[i] if cells is not None else None
                )

            prefix = f"{project}-orbitals-{run}_{steps[0]}"
            explicit = next(
                (tag for tag, keys in orbital_requests(body) if keys.get("FILENAME") == "orbitals"),
                None,
            )
            native = not positions_only and (
                explicit == "QVF"
                if explicit
                else xyz.with_name(prefix + ".qvf").is_file()
                and not any(
                    xyz.with_name(prefix + suffix).is_file() for suffix in (".molden", ".mokp")
                )
            )
            info = None if native or positions_only else orbital_info(text, geometry(0), len(steps))
            del text
            ext = "qvf" if native else "mokp" if info and info.nk else "molden"
            vector_files = {}
            if body:
                from .history import history

                vector_files = (
                    history(builder, body, xyz, steps, log, cells, optimization, work) or {}
                )
            if len(steps) == 1:
                if not positions_only:
                    source = xyz.with_name(f"{prefix}.{ext}")
                    if native:
                        native_frame(
                            builder,
                            "wf",
                            "structure",
                            geometry(0),
                            source,
                            density=density,
                            body=body,
                        )
                    else:
                        if not source.is_file() or source.is_symlink():
                            raise ValueError("Missing portable optimization orbitals")
                        add_orbitals(
                            builder, "wf", "structure", geometry(0), info, source, density=density
                        )
                builder.write(dest)
                validate_archive(dest)
                output.hardlink_to(dest)
                return 1
            index = []
            manifest = builder.manifest
            manifest["viewer_defaults"] = {"auto_open": ["trajectory"]}
            section = next(s for s in manifest["sections"] if s["id"] == "trajectory")
            if not positions_only:
                section["x_wavefunction_frames"] = index
                section["label"] = f"CP2K {optimization or 'MD'} · {len(steps)} wavefunctions"
            section["x_cp2k_steps"] = steps
            section["x_cp2k_run_type"] = optimization or (
                "EHRENFEST_DYN" if kind and kind[1] == "EHRENFEST_DYN" else "MD"
            )
            if positions_only and not optimization and steps[0] > 0:
                from .restarts import previous_key

                key = previous_key(xyz.parent, steps[0], any(structure.pbc))
                if key:
                    section["x_cp2k_previous"] = key
            member = section["members"]["coords"]
            member["shape"][0] = len(steps)
            spool.seek(0)
            member["sha256"] = hashlib.file_digest(spool, "sha256").hexdigest()
            with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as z:
                z.write(spool.name, member["path"])
                for path, data in builder.members():
                    if path in vector_files:
                        z.write(vector_files[path], path)
                    elif path != member["path"]:
                        z.writestr(path, data)
                for i, step in enumerate(steps if not positions_only else ()):
                    source = xyz.with_name(f"{project}-orbitals-{run}_{step}.{ext}")
                    # A converged optimizer can print the final geometry twice without another SCF.
                    # _prepare already compared energies, raw coordinates and cells.
                    if (
                        repeated
                        and i == len(steps) - 1
                        and not source.exists()
                        and not source.is_symlink()
                    ):
                        source = xyz.with_name(f"{project}-orbitals-{run}_{steps[-2]}.{ext}")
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
                            native_frame(frame, sid, ref, st, source, density=density, body=body)
                        else:
                            add_orbitals(
                                frame, sid, ref, st, replace(info, frame=i), source, density=density
                            )
                    except (ValueError, OSError) as exc:
                        raise ValueError(f"MD step {step}: {exc}") from exc
                    index.append({"step": step, "structure": ref, "wavefunction": sid})
                    for sub in frame.manifest["sections"]:
                        if sub["kind"].startswith("x_"):
                            namespace = sub["kind"].partition(".")[0]
                            manifest.setdefault("extensions", {}).setdefault(
                                namespace, {"version": "1.0", "critical": False}
                            )
                        sub["x_trajectory_frame"] = i
                        manifest["sections"].append(sub)
                    for path, data in frame.members():
                        z.writestr(path, data)
                z.writestr(
                    "manifest.json",
                    json.dumps(manifest, allow_nan=False),
                    compress_type=zipfile.ZIP_STORED,
                )
            if not optimization:
                from .mdvalidate import validate_md

                validate_md(dest)
            else:
                validate_archive(dest)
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
