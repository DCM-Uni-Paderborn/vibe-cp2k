"""One field source per view. Launching and importing have independent prerequisites."""

from pathlib import Path

from . import host

CURRENT = "Current calculation"
NEW = "New calculation"
ORCA = "ORCA GBW / CIS"
ENGINES = ["vibe-qc", "CP2K", "ORCA"]


def reset_document(state):
    from .series_panel import reset_choices

    reset_choices(state)
    state.series_md = False
    state.scalar_source = CURRENT
    state.scalar_cube_path = state.scalar_qvf_path = ""
    state.scalar_cp2k_log = state.scalar_cp2k_orbitals = state.scalar_cp2k_basis = ""
    state.scalar_quantity = state.scalar_format = "Auto"
    state.scalar_axes = "From structure"
    state.orca_listed_gbw = state.orca_plot_gbw = ""
    state.orca_plot_kind = "density"
    state.orca_plot_state = state.orca_plot_orbital = 0
    state.orca_plot_vector = 1
    state.orca_plot_densities = []
    state.orca_plot_density = state.orca_plot_subtract = ""
    state.calc_writer_preview = state.calc_orca_preview = ""


def field_group(row):
    from vibeviewer.engine_plugins import field_group as group

    return group(row)


def local_engines(state):
    from vibeviewer.engine_plugins import local_engines as available

    return available(state)


def review(state, engines):
    """Describe the exact input and checks shared by all three calculation routes."""
    engine = state.calc_engine
    periodic = bool(state.is_periodic)
    rows = getattr(state, "section_list", None) or []
    selected = next(
        (r for r in rows if r.get("id") == getattr(state, "selected_section", None)), {}
    )
    geometry = "Periodic structure" if periodic else "Molecule"
    if selected.get("kind") in {"trajectory", "reaction.path"}:
        geometry += f" · frame {int(state.trajectory_frame or 0) + 1}"
    if getattr(state, "trajectory_playing", False):
        return False, "Pause playback to use this frame."
    if not any(row.get("kind") == "structure" and row.get("status") != "error" for row in rows):
        return False, "Open a structure to prepare a calculation."
    if engine == "ORCA" and periodic:
        return False, "The ORCA input writer requires an isolated molecule."
    if engine not in ENGINES or engine not in engines:
        return False, "Choose an available engine for this structure in the queue."
    if engine == "CP2K":
        bloch = bool(getattr(state, "cpgen_kmesh", "") or getattr(state, "cpgen_band_path", ""))
        if (
            getattr(state, "density_outputs", None) == "None"
            and getattr(state, "density_wavefunction", None) == "Off"
            and (bloch or getattr(state, "density_orbitals", None) == "None")
        ):
            return False, "Select at least one field or wavefunction."
    charge = getattr(state, "calc_charge", None)
    mult = getattr(state, "calc_multiplicity", None)
    if charge is not None and mult is not None:
        geometry += f" · charge {charge} · multiplicity {mult}"
    return True, geometry


def open_fields(viewer):
    """QVF fields from any engine retain the geometry and cell of their own archive."""
    from zipfile import BadZipFile

    from vibeviewer.qvf import QVFError, QVFReader

    state = viewer.server.state
    reader = None
    try:
        path = Path(state.scalar_qvf_path or "").expanduser()
        if path.suffix.lower() != ".qvf" or not path.is_file():
            raise ValueError("Select an existing .qvf file")
        reader = QVFReader(path)
        reader.read_structure()
        choices = []
        for section in reader.sections:
            row = {
                "kind": section.kind,
                "partial": reader.section_is_partial(section.id),
                "supported": True,
                "status": "ok",
            }
            group = field_group(row)
            if group:
                choices.append((group, section.id))
        if not choices:
            raise ValueError("No complete grid or wavefunction in this QVF")
        host.adopt(viewer, reader)
        reader = None
        state.scalar_source = CURRENT
        viewer.display.activate_section(choices[0][1])
    except (OSError, BadZipFile, QVFError, ValueError, TypeError, RuntimeError) as exc:
        state.status_message = f"Cannot open QVF fields: {exc}"
    finally:
        if reader is not None:
            reader.close()


def prepare(viewer):
    from .volumes import setup_quickstep

    state = viewer.server.state
    ok, message = review(state, local_engines(state))
    if not ok:
        state.status_message = message
        return
    state.calc_writer_preview = state.calc_orca_preview = ""
    if state.calc_engine == "CP2K":
        setup_quickstep(viewer)
    else:
        state.calc_template = "periodic" if state.is_periodic else "single_point"
        state.calc_orca_preview = ""
        state.vq_submit_dialog = True


def bind(viewer):
    from vibeviewer.orca_density import executable

    from . import series_panel

    series_panel.bind(viewer)
    state = viewer.server.state
    state.vq_local_checked = False
    state.vq_local_engines = []
    state.scalar_source = CURRENT
    state.scalar_orca_available = False
    state.orca_listed_gbw = ""

    @host.watch(viewer, "scalar_source", "vq_submit_dialog", "calc_orca_version", "is_periodic")
    def refresh(**kwargs):
        if state.scalar_source == ORCA:
            try:
                state.scalar_orca_available = bool(executable())
            except (ValueError, OSError):
                state.scalar_orca_available = False
        if state.scalar_source == NEW or state.vq_submit_dialog:
            state.vq_local_engines = local_engines(state)
            state.vq_local_checked = True
        else:
            state.vq_local_checked = False

    state.scalar_qvf_path = ""
    state.field_review = ""
    state.field_ready = False
    viewer.ctrl.set("open_qvf_fields")(lambda: open_fields(viewer))

    @host.watch(
        viewer,
        "scalar_source",
        "vq_local_engines",
        "selected_section",
        "section_list",
        "calc_engine",
        "is_periodic",
        "trajectory_frame",
        "trajectory_playing",
        "calc_charge",
        "calc_multiplicity",
        "density_outputs",
        "density_wavefunction",
        "density_orbitals",
        "cpgen_kmesh",
        "cpgen_band_path",
    )
    def update_review(**kwargs):
        if state.scalar_source == NEW:
            state.field_ready, state.field_review = review(state, state.vq_local_engines or [])

    @host.watch(viewer, "orca_plot_gbw")
    def clear_matrices(**kwargs):
        if state.orca_plot_gbw != state.orca_listed_gbw:
            state.orca_plot_densities = []
            state.orca_plot_density = state.orca_plot_subtract = ""

    @host.watch(viewer, "orca_plot_kind")
    def clear_reference(**kwargs):
        state.orca_plot_subtract = ""

    viewer.ctrl.set("open_cp2k_orbitals")(lambda: import_cp2k(viewer))
    viewer.ctrl.set("prepare_fields")(lambda: prepare(viewer))


def source_controls(v, html, ctrl):
    v.VCardTitle("Density & field plots")
    v.VSelect(
        v_model=("scalar_source", CURRENT),
        items=("scalar_sources", [CURRENT, "QVF file", "Cube file", "CP2K orbitals", ORCA, NEW]),
        label="Field source",
        density="compact",
        hide_details=True,
    )
    with html.Div(v_if=("scalar_source === 'QVF file'",), classes="mt-2"):
        v.VTextField(
            v_model=("scalar_qvf_path", ""),
            label="QVF file · any engine",
            clearable=True,
            density="compact",
        )
        html.Div(
            "Open the stored structure and fields together. No calculation is submitted.",
            classes="text-caption",
        )
        v.VBtn(
            "Open QVF fields",
            click=ctrl.open_qvf_fields,
            disabled=("!scalar_qvf_path",),
            block=True,
            size="small",
        )
    cp2k_import_controls(v, html, ctrl)
    with html.Div(v_if=("scalar_source === 'Current calculation'",), classes="mt-2"):
        html.Div(
            "No stored grids or supported wavefunctions. Import a field or prepare a calculation.",
            v_if=("!section_list.some(s => s.field_group)",),
            classes="text-caption",
        )
        for group, label in (("grids", "Stored grids"), ("waves", "Wavefunctions")):
            rows = f"section_list.filter(s => s.field_group === '{group}')"
            v.VSelect(
                v_if=(rows + ".length > 0",),
                label=label,
                items=(rows + ".map(s => ({title:s.field_title, value:s.id}))",),
                model_value=(
                    rows + ".some(s => s.id === selected_section) ? selected_section : null",
                ),
                update_modelValue=(ctrl.activate_section, "[$event]"),
                density="compact",
                hide_details=True,
                classes="mb-2",
            )
        html.Div(
            "Select a wavefunction to explore orbitals and derived fields below.",
            v_if=("section_list.some(s => s.field_group === 'waves')",),
            classes="text-caption",
        )
        from . import series_panel

        series_panel.controls(v, html, ctrl)
        v.VBtn(
            "Save calculation QVF",
            click=ctrl.save_calculation_fields,
            size="small",
            block=True,
            v_if=("section_list.some(s => s.field_group)",),
        )
        html.Div(
            "Includes stored data. Temporary plots are not added as grids.",
            v_if=("section_list.some(s => s.field_group)",),
            classes="text-caption",
        )
    html.Div(
        "GBW and CIS conversion requires orca_plot. Existing QVF and cube files open without ORCA.",
        v_if=("scalar_source === 'ORCA GBW / CIS' && !scalar_orca_available",),
        classes="text-caption mt-2",
    )


def calculation_controls(v, html, ctrl):
    from .fields import FIELDS, OUTPUTS, WAVEFUNCTIONS

    with html.Div(v_if=("scalar_source === 'New calculation'",), classes="mt-2"):
        v.VSelect(
            items=("field_engines", ENGINES),
            label="Calculation engine",
            model_value=("field_engines.includes(calc_engine) ? calc_engine : null",),
            update_modelValue="calc_engine = $event",
            density="compact",
        )
        html.Div("{{ field_review }}", v_if=("vq_local_checked",), classes="text-caption mb-2")
        with html.Div(v_if=("calc_engine === 'CP2K'",)):
            v.VSelect(
                v_model=("density_wavefunction", "Occupied + 3 virtual"),
                items=("density_wavefunction_choices", list(WAVEFUNCTIONS)),
                label="QVF wavefunction · Γ or k points",
                density="compact",
            )
            html.Div(
                "Evaluate orbitals and densities for molecules, wires, slabs and crystals. Weighted meshes require MO_KP. Use one mesh point along each open axis.",
                classes="text-caption mb-2",
            )
            for key in ("wf_writer", "wf_density", "wf_spinors"):
                field = next(f for f in FIELDS if f["key"] == key)
                v.VSelect(
                    v_model=("cpgen_" + key, field["default"]),
                    items=("density_choices_" + key, field["options"]),
                    label=field["label"],
                    v_if=(
                        "density_wavefunction !== 'Off'"
                        + (" && !!cpgen_soc && cpgen_soc !== 'Off'" if key == "wf_spinors" else ""),
                    ),
                    density="compact",
                )
            v.VSelect(
                v_model=("density_outputs", "None"),
                items=("density_choices", list(OUTPUTS)),
                label="Quickstep grids and PDOS",
                density="compact",
            )
            orbitals = next(f["options"] for f in FIELDS if f["key"] == "orbital_cubes")
            v.VSelect(
                v_model=("density_orbitals", "None"),
                items=("field_orbitals", list(orbitals)),
                label="Orbital grids · Γ only",
                density="compact",
                disabled=("!!cpgen_kmesh || !!cpgen_band_path",),
            )
            html.Div(
                "For k points use QVF wavefunctions. Orbital cubes need Γ. A band path can share a QVF with the mesh orbitals.",
                v_if=("!!cpgen_kmesh || !!cpgen_band_path",),
                classes="text-caption",
            )
            html.Div(
                "Prepare Quickstep GPW energy and forces with these outputs. Review settings before submitting.",
                classes="text-caption",
            )
        html.Div(
            "Prepare a single point with QVF output. Use the resulting wavefunction for available plots.",
            v_if=("calc_engine === 'vibe-qc'",),
            classes="text-caption",
        )
        html.Div(
            "Prepare a molecular single point. Import the resulting grids or use GBW / CIS with orca_plot.",
            v_if=("calc_engine === 'ORCA' && !is_periodic",),
            classes="text-caption",
        )
        html.Div("Checking queue programs…", v_if=("!vq_local_checked",), classes="text-caption")
        v.VBtn(
            "Review calculation",
            click=ctrl.prepare_fields,
            block=True,
            size="small",
            disabled=("!vq_local_checked || !field_ready",),
        )


def import_cp2k(viewer):
    """Open a new document. Never assign a restart to the displayed geometry."""
    import io

    from vibeviewer.qvf import QVFReader

    from .wavefunction import convert

    state = viewer.server.state
    try:
        log = Path(state.scalar_cp2k_log).expanduser()
        orbitals = Path(state.scalar_cp2k_orbitals).expanduser()
        basis = (
            Path(state.scalar_cp2k_basis).expanduser()
            if state.scalar_cp2k_basis and orbitals.suffix.lower() == ".wfn"
            else None
        )
        if orbitals.suffix.lower() == ".xyz":
            import tempfile

            from .trajectory import pack

            with tempfile.TemporaryDirectory(prefix="qvf-trajectory-") as work:
                qvf = Path(work) / "frames.qvf"
                pack(log, orbitals, qvf)
                result = QVFReader(io.BytesIO(qvf.read_bytes()))
        else:
            result = QVFReader(io.BytesIO(convert(log, orbitals, basis)))
        host.adopt(viewer, result)
        viewer.display.activate_section("trajectory" if result.has_section("trajectory") else "wf")
    except (OSError, ValueError, RuntimeError, TypeError) as exc:
        state.status_message = f"Cannot open CP2K orbitals: {exc}"


def cp2k_import_controls(v, html, ctrl):
    with html.Div(v_if=("scalar_source === 'CP2K orbitals'",), classes="mt-2"):
        html.Div(
            "Use the matching Quickstep output. For MD, select the position XYZ beside its step-resolved orbital files and cell history.",
            classes="text-caption mb-2",
        )
        v.VTextField(
            v_model=("scalar_cp2k_log", ""),
            label="CP2K output on this Mac",
            placeholder="/path/calculation.out",
            density="compact",
            clearable=True,
        )
        v.VTextField(
            v_model=("scalar_cp2k_orbitals", ""),
            label="Orbitals or MD position history",
            placeholder=".wfn, .molden, .mokp or -pos-N.xyz",
            density="compact",
            clearable=True,
        )
        with html.Div(v_if=("(scalar_cp2k_orbitals || '').toLowerCase().endsWith('.wfn')",)):
            html.Div(
                "A restart contains no geometry. Verify that the output and original basis match this restart. A named local CP2K basis library is used when left blank.",
                classes="text-caption",
            )
            v.VTextField(
                v_model=("scalar_cp2k_basis", ""),
                label="Original basis file (optional)",
                density="compact",
                clearable=True,
            )
        v.VBtn(
            "Open wavefunction",
            click=ctrl.open_cp2k_orbitals,
            disabled=("!scalar_cp2k_log || !scalar_cp2k_orbitals",),
            size="small",
            block=True,
        )
