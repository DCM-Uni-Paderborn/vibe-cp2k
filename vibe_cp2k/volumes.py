"""Portable scalar fields and DOS on a single, geometry-checked QVF calculation."""

import json
import re
import tempfile
from pathlib import Path

import numpy as np
from qvf.convert import import_cube
from vibeviewer.qvf import QVFReader
from vibeviewer.qvf_writer import QVFArchiveBuilder, member_path
from vibeviewer.units import BOHR_TO_ANGSTROM

from vibe_cp2k.archive import validate_archive

from . import host

QUANTITIES = {
    "Electron density": "volume.density",
    "Spin density": "volume.spin",
    "Difference density": "volume.difference",
    "Transition density": "volume.transition_density",
    "Orbital": "volume.orbital",
    "Electron localization (ELF)": "volume.elf",
    "Electrostatic potential": "volume.potential",
    "CP2K V_HARTREE (as written)": "volume.generic",
    "Other scalar field": "volume.generic",
}
AXES = ("NONE", "XYZ", "XY", "XZ", "YZ", "X", "Y", "Z")


def matching(reader, extra):
    if reader.has_edit_overlay or sum(s.kind == "structure" for s in reader.sections) != 1:
        return False
    a, b = reader.read_structure(), extra.read_structure()
    if (
        not a.atoms
        or a.pbc != b.pbc
        or [x.atomic_number for x in a.atoms] != [x.atomic_number for x in b.atoms]
    ):
        return False
    if any(a.pbc):
        if a.lattice_vectors is None or b.lattice_vectors is None:
            return False
        # The cell summary is rounded to three decimal places by CP2K.
        if not np.allclose(a.lattice_vectors, b.lattice_vectors, atol=6e-4, rtol=0):
            return False
    return np.allclose(
        [x.position for x in a.atoms], [x.position for x in b.atoms], atol=1.0e-5, rtol=0
    )


def builder_for(reader):
    manifest = reader.manifest_json()
    source = manifest["source"]
    builder = QVFArchiveBuilder(
        **{k: source[k] for k in ("program", "version", "calculation") if k in source}
    )
    for key in manifest.keys() - {"qvf_version", "source", "sections"}:
        builder.set_root(key, manifest[key])
    for section in manifest["sections"]:
        sid, kind = section["id"], section["kind"]
        extra = {k: v for k, v in section.items() if k not in ("members", "id", "kind")}
        for role, spec in section["members"].items():
            args = (sid, kind, role)
            if spec["format"] == "json":
                builder.add_json(*args, reader.read_json_member(sid, role), section_extra=extra)
            elif "dtype" in spec:
                builder.add_binary(
                    *args, reader.read_binary_member(sid, role), spec["dtype"], section_extra=extra
                )
            else:
                builder.add_bytes(
                    *args,
                    reader.read_member_bytes(spec["path"]),
                    media_type=spec.get("media_type", "application/octet-stream"),
                    section_extra=extra,
                )
    return builder


def built_structure(builder, ref):
    """The output geometry can be more precise than the CP2K stdout summary."""
    path = member_path(ref, "structure", binary=False)
    return json.loads(dict(builder.members())[path])


def add_sections(builder, base, extra, label):
    """Preserve original IDs for linked bands/DOS. Only independent volumes can be renamed."""
    if not matching(base, extra):
        raise ValueError(f"{label} has different coordinates, periodicity or atom order")
    used = {s["id"] for s in builder.manifest["sections"]}
    attached = []
    for section in extra.manifest_json()["sections"]:
        kind = section["kind"]
        if kind == "structure":
            continue
        props = {k: v for k, v in section.items() if k not in {"id", "kind", "members"}}
        sid = section["id"]
        if kind.startswith("volume."):
            basename = re.sub(r"[^a-z0-9_]+", "_", label.lower()).strip("_") or "field"
            sid = "field_" + basename
            i = 1
            while sid in used:
                i += 1
                sid = f"field_{basename}_{i}"
            props["label"] = label
        if sid in used:
            raise ValueError(f"Duplicate QVF section {sid}")
        if "structure_ref" in props:
            props["structure_ref"] = base.shown_structure_id
        for role, spec in section["members"].items():
            if spec["format"] == "json":
                data = json.loads(extra.read_member_bytes(spec["path"]))
                if role == "grid":
                    data["structure_ref"] = base.shown_structure_id
                    # QVF requires exact closure. CP2K rounds each Cube
                    # voxel separately. Only align periodic axes of a cell
                    # already matched above, without resampling the values.
                    if any(data.get("periodic", [])):
                        lattice = np.asarray(
                            built_structure(builder, base.shown_structure_id)["lattice_vectors"]
                        )
                        for axis, periodic in enumerate(data["periodic"]):
                            if periodic:
                                count = data["shape"][axis] - int(
                                    data.get("includes_endpoint", False)
                                )
                                data["voxel_vectors"][axis] = (
                                    lattice[axis] / (BOHR_TO_ANGSTROM * count)
                                ).tolist()
                builder.add_json(sid, kind, role, data, section_extra=props)
            else:
                builder.add_binary(
                    sid,
                    kind,
                    role,
                    extra.read_binary_member(section["id"], role),
                    spec["dtype"],
                    section_extra=props,
                )
        used.add(sid)
        attached.append(sid)
    return attached


# CP2K builds with fixed-width Fortran output may fill a whole column with
# a negative number. Separate adjacent columns without touching exponent signs.
_CUBE_BOUNDARY = re.compile(r"([EeDd][+-][0-9]{2,3})(?=[+-](?:[0-9]|\.[0-9]))")


def cube_values(text):
    return _CUBE_BOUNDARY.sub(r"\1 ", text)


def import_grid(path, destination, quickstep, **options):
    try:
        return import_cube(path, destination, **options)
    except ValueError:
        # Keep QVF in charge of all validation. Retry only when a CP2K
        # scalar grid actually contains touching columns. Preserve the source.
        if not quickstep or Path(path).stat().st_size > 64 * 1024**2:
            raise
        with tempfile.TemporaryDirectory(prefix="cp2k-cube-") as work:
            fixed = Path(work) / "field.cube"
            changed = False
            with Path(path).open(encoding="utf-8") as src, fixed.open("w", encoding="utf-8") as out:
                header = [src.readline() for _ in range(6)]
                if not header[2].split():
                    raise
                count = int(header[2].split()[0])
                if count <= 0:
                    raise
                out.writelines(header)
                for _ in range(count):
                    line = src.readline()
                    if not line:
                        raise
                    out.write(line)
                for line in src:
                    row = cube_values(line)
                    changed |= row != line
                    out.write(row)
            if not changed:
                raise
            return import_cube(fixed, destination, **options)


def cube_field(path, destination, quantity, axes, format_name):
    if axes not in AXES:
        raise ValueError("Select the periodic axes of this grid")
    with Path(path).open("rb") as stream:
        title = (stream.readline() + stream.readline()).decode("utf-8", "replace").upper()
    quickstep = format_name == "CP2K" or (format_name == "Auto" and "QUICKSTEP" in title)
    if quickstep and ("HARTREE POTENTIAL" in title or "V_HARTREE" in Path(path).name.upper()):
        if quantity not in ("Auto", "CP2K V_HARTREE (as written)", "Other scalar field"):
            raise ValueError(
                "Keep the CP2K Hartree field as written. It has the opposite sign to the electrostatic potential."
            )
        quantity = "CP2K V_HARTREE (as written)"
    if quantity == "Auto":
        patterns = (
            ("SPIN MAGNETISATION", "Spin density"),
            ("SPINOR DENSITY", "Other scalar field"),
            ("SPIN DENSITY", "Spin density"),
            ("ELF", "Electron localization (ELF)"),
            ("ELECTRON DENSITY", "Electron density"),
            ("SUM OF ALPHA AND BETA DENSITY", "Electron density"),
            ("ORBITAL", "Orbital"),
            ("WAVEFUNCTION", "Orbital"),
        )
        quantity = next((v for pattern, v in patterns if pattern in title), "Other scalar field")
    if quantity not in QUANTITIES:
        raise ValueError("Unknown cube field kind")
    import_grid(
        path,
        destination,
        quickstep,
        kind=QUANTITIES[quantity],
        periodic=tuple(a in axes for a in "XYZ"),
        includes_endpoint=not quickstep and format_name != "Grid without endpoint",
    )
    return quantity


def open_cube(viewer):
    state = viewer.server.state
    path = Path((state.scalar_cube_path or "").strip()).expanduser()
    try:
        if not path.is_file():
            raise ValueError("Choose an existing scalar cube file")
        axes = state.scalar_axes
        if axes == "From structure":
            axes = (
                "".join(
                    a for a, p in zip("XYZ", viewer.reader.read_structure().pbc, strict=True) if p
                )
                or "NONE"
            )
        with tempfile.TemporaryDirectory(prefix="vibe-cube-") as work:
            temp = Path(work) / "cube.qvf"
            label = cube_field(path, temp, state.scalar_quantity, axes, state.scalar_format)
            with QVFReader(temp) as extra:
                if matching(viewer.reader, extra):
                    builder = builder_for(viewer.reader)
                    sid = add_sections(builder, viewer.reader, extra, label)[0]
                    result = QVFReader(builder.to_bytesio())
                    message = f"{label} added to a new copy of this calculation"
                else:
                    import io

                    result = QVFReader(io.BytesIO(temp.read_bytes()))
                    sid = "volume"
                    message = "Geometry or cell differs, or the document has edits. Opened the cube separately."
        host.adopt(viewer, result)
        viewer.display.activate_section(sid)
        state.status_message = message
    except (ValueError, TypeError, OSError, RuntimeError) as exc:
        state.status_message = f"Cannot open cube: {exc}"


def pack(
    main=Path("calculation.qvf"),
    log=Path("calculation.out"),
    *,
    density=False,
    project="calculation",
    folder=None,
    source=None,
    auto=True,
    body="",
):
    """Run inside a fresh vq working directory after successful CP2K execution."""
    folder = folder or log.parent
    if not main.is_file() or main.is_symlink():
        return
    cubes = sorted(
        p
        for p in folder.glob(project + "-*.cube")
        if p.is_file()
        and not p.is_symlink()
        and re.fullmatch(
            re.escape(project)
            + r"-(?:SPINOR_K[0-9]+_[0-9_]+[NXYZ]|WFN_[0-9]+_[0-9]+|(?:TOTAL_)?ELECTRON_DENSITY|SPIN_DENSITY|ELF_S[0-9]+|v_hartree)-[0-9]+_[0-9]+\.cube",
            p.name,
            re.IGNORECASE,
        )
    )
    pdos = sorted(
        p
        for p in folder.glob(project + "-*.pdos")
        if p.is_file() and not p.is_symlink() and "_curve-" not in p.name
    )
    import sys

    from qvf.convert import import_cp2k_pdos

    from .reports import attach

    added = []
    with (
        tempfile.TemporaryDirectory(dir=main.parent, prefix=".fields-") as work,
        QVFReader(main) as base,
    ):
        builder = builder_for(base)
        if log.is_file():
            from . import wavefunction

            text = log.read_text(errors="replace")
            added.extend(attach(builder, base, text, folder, project))
            from .observables import single

            if single(builder, base, body, folder, text, project):
                added.append("cp2k_results")
            from .bloch import MOKP

            orbitals = source
            if auto and source is None:
                orbitals = folder / (MOKP if "BRILLOUIN|" in text else wavefunction.MOLDEN)
            if orbitals is not None and orbitals.suffix.lower() == ".qvf":
                from .trajectory import native_frame

                native_frame(
                    builder,
                    "wf",
                    "structure",
                    base.read_structure(),
                    orbitals,
                    density=density,
                    body=body,
                )
                added.append("wf")
            elif orbitals is not None and orbitals.is_file() and not orbitals.is_symlink():
                try:
                    added.append(
                        wavefunction.attach(builder, base, text, orbitals, density=density)
                    )
                except (ValueError, OSError) as exc:
                    if density:
                        raise
                    print(f"Keeping CP2K orbitals separately: {exc}", file=sys.stderr)
            elif density:
                raise ValueError(
                    "AO density requires compatible orbitals. Use --wavefunction with their CP2K output."
                )
        axes = (
            "".join(a for a, p in zip("XYZ", base.read_structure().pbc, strict=True) if p) or "NONE"
        )
        extras = []
        if pdos:
            output = Path(work) / "pdos.qvf"
            try:
                import_cp2k_pdos(pdos, output, structure=str(log), structure_format="cp2k-out")
                extras.append((output, "PDOS"))
            except (ValueError, OSError) as exc:
                print(f"PDOS kept separately: {exc}", file=sys.stderr)
        for i, cube in enumerate(cubes):
            output = Path(work) / f"field{i}.qvf"
            try:
                label = cube_field(cube, output, "Auto", axes, "CP2K")
                if "-TOTAL_ELECTRON_DENSITY-" in cube.name:
                    label = "GAPW total density · finite CP2K grid"
                if label == "Orbital" or "-SPINOR_" in cube.name:
                    with cube.open() as stream:
                        stream.readline()
                        label = " ".join(stream.readline().split("i.e.")[0].split())
                extras.append((output, label + " · " + cube.stem.removeprefix(project + "-")))
            except (ValueError, OSError) as exc:
                print(f"Keeping {cube.name}: {exc}", file=sys.stderr)
        for path, label in extras:
            with QVFReader(path) as extra:
                if matching(base, extra):
                    added.extend(add_sections(builder, base, extra, label))
                else:
                    target = log.parent / path.name
                    if not target.exists() and not target.is_symlink():
                        path.rename(target)
                    print(f"{label} kept separate (coordinates or cell differ)", file=sys.stderr)
        if added:
            output = Path(work) / "combined.qvf"
            output.write_bytes(builder.to_bytesio().getvalue())
            validate_archive(output)
            output.replace(main)
            print("QVF sections added:", ", ".join(added))


def setup_quickstep(viewer):
    """Prepare a density request. Only the normal vq confirmation submits it."""
    state = viewer.server.state
    state.cp2k_source = "Current structure"
    state.calc_engine = "CP2K"
    state.cpgen_method = "Quickstep"
    state.cpgen_electronic = "GPW"
    state.cpgen_run = "ENERGY_FORCE"
    state.cpgen_properties = state.density_outputs or "Density"
    state.cpgen_wavefunction = (
        getattr(state, "density_wavefunction", None) or "Occupied + 3 virtual"
    )
    if state.cpgen_wavefunction != "Off":
        if getattr(state, "cpgen_printing", None) in ("SILENT", "LOW"):
            state.cpgen_printing = "MEDIUM"
        if getattr(state, "cpgen_scf", None) == "LS_SCF" or (
            getattr(state, "cpgen_scf", None) == "OT"
            and (getattr(state, "cpgen_kmesh", "") or getattr(state, "cpgen_band_path", ""))
        ):
            state.cpgen_scf = "Auto"
    state.cpgen_orbital_cubes = (
        "None"
        if getattr(state, "cpgen_kmesh", "") or getattr(state, "cpgen_band_path", "")
        else getattr(state, "density_orbitals", "None") or "None"
    )
    state.calc_writer_preview = ""
    state.vq_submit_dialog = True


def controls(v, html, ctrl):
    from .field_panel import calculation_controls, source_controls

    source_controls(v, html, ctrl)
    with html.Div(v_if=("scalar_source === 'Cube file'",)):
        v.VTextField(
            v_model=("scalar_cube_path", ""),
            label="Cube file",
            density="compact",
            placeholder="Path to .cube or .cub",
            clearable=True,
        )
        v.VSelect(
            v_model=("scalar_quantity", "Auto"),
            items=("scalar_quantities", ["Auto", *QUANTITIES]),
            label="Field kind",
            density="compact",
        )
        v.VSelect(
            v_model=("scalar_axes", "From structure"),
            items=("scalar_axes_options", ["From structure", *AXES]),
            label="Periodic axes",
            density="compact",
        )
        v.VSelect(
            v_model=("scalar_format", "Auto"),
            items=(
                "scalar_formats",
                ["Auto", "CP2K", "Grid with endpoint", "Grid without endpoint"],
            ),
            label="Grid convention",
            density="compact",
        )
        html.Div(
            "Quickstep grids omit the endpoint. A different structure or cell opens separately.",
            classes="text-caption",
        )
        v.VBtn(
            "Open cube",
            click=ctrl.scalar_open,
            disabled=("!scalar_cube_path",),
            block=True,
            size="small",
        )
    calculation_controls(v, html, ctrl)


if __name__ == "__main__":
    pack()
