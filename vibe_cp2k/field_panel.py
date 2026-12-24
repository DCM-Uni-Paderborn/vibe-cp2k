"""One field source per view. Launching and importing have independent prerequisites."""

import os
from pathlib import Path

CURRENT = "Current calculation"
NEW = "New calculation"
ORCA = "ORCA GBW / CIS"
ENGINES = ["vibe-qc", "CP2K", "ORCA"]


def reset_document(state):
    state.scalar_source = CURRENT
    state.scalar_cube_path = ""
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
    if not row["supported"] or row["partial"] or row["status"] == "error":
        return None
    if row.get("electronic_trajectory"):
        return "waves"
    if row["kind"].startswith("volume."):
        return "grids"
    if row["kind"] in ("wavefunction.gto", "wavefunction.bloch", "x_vibeqc.bloch_wavefunction"):
        return "waves"
    return None


def local_engines(state):
    from vibeviewer import programs, vq_client, vq_orca
    from vibeviewer.input_writer_panel import QUEUE_NAMES

    def executable(path):
        return bool(
            path and Path(path).is_absolute() and Path(path).is_file() and os.access(path, os.X_OK)
        )

    launch = []
    try:
        queue = vq_client.backend()
        entries = queue.programs()
        launch = [
            key
            for key, name in QUEUE_NAMES.items()
            if executable((entries.get(name) or {}).get("binary"))
        ]
        if "vibeqc" in entries:
            launch.append("vibe-qc")
        if not state.is_periodic:
            program = vq_orca.resolve(state.calc_orca_version, queue)
            if executable(program.binary):
                launch.append("ORCA")
    except (vq_client.QueueUnavailable, ValueError, OSError):
        pass
    if "vibe-qc" not in launch and programs.find("vibeqc") is not None:
        launch.append("vibe-qc")
    return launch


def prepare(viewer):
    from .volumes import setup_quickstep

    state = viewer.server.state
    if state.calc_engine not in ENGINES or state.calc_engine not in local_engines(state):
        state.status_message = "Select an available engine for this structure."
        return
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

    @viewer.lifecycle._watch_state(
        "scalar_source", "vq_submit_dialog", "calc_orca_version", "is_periodic"
    )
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

    @viewer.lifecycle._watch_state("orca_plot_gbw")
    def clear_matrices(**kwargs):
        if state.orca_plot_gbw != state.orca_listed_gbw:
            state.orca_plot_densities = []
            state.orca_plot_density = state.orca_plot_subtract = ""

    @viewer.lifecycle._watch_state("orca_plot_kind")
    def clear_reference(**kwargs):
        state.orca_plot_subtract = ""

    viewer.ctrl.set("open_cp2k_orbitals")(lambda: import_cp2k(viewer))
    viewer.ctrl.set("prepare_fields")(lambda: prepare(viewer))


def source_controls(v, html, ctrl):
    v.VCardTitle("Density & field plots")
    v.VSelect(
        v_model=("scalar_source", CURRENT),
        items=("scalar_sources", [CURRENT, "Cube file", "CP2K orbitals", ORCA, NEW]),
        label="Field source",
        density="compact",
        hide_details=True,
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
        has_structure = "section_list.some(s => s.kind === 'structure' && s.status !== 'error')"
        html.Div(
            "Open a structure to prepare a calculation.",
            v_if=("!" + has_structure,),
            classes="text-caption",
        )
        html.Div(
            "Pause playback to use this frame.",
            v_if=("trajectory_playing",),
            classes="text-caption",
        )
        with html.Div(v_if=("calc_engine === 'CP2K'",)):
            v.VSelect(
                v_model=("density_wavefunction", "Occupied + 3 virtual"),
                items=("density_wavefunction_choices", list(WAVEFUNCTIONS)),
                label="QVF wavefunction · Γ or k points",
                density="compact",
                disabled=("!!cpgen_band_path",),
            )
            html.Div(
                "Compute orbitals, density, ELF and other fields later from the QVF. Use an isolated molecule or a 3D Γ-only cell.",
                classes="text-caption mb-2",
            )
            v.VSelect(
                v_model=("density_outputs", "None"),
                items=("density_choices", [x for x in OUTPUTS if x != "PDOS"]),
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
                "For k points use QVF wavefunctions. Orbital cubes need Γ. Clear the band path to export orbitals.",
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
        html.Div(
            "The ORCA input writer requires an isolated molecule.",
            v_if=("calc_engine === 'ORCA' && is_periodic",),
            classes="text-caption",
        )
        html.Div("Checking local programs…", v_if=("!vq_local_checked",), classes="text-caption")
        html.Div(
            "{{ calc_engine }} is unavailable for this selection. Check the local vq program and version.",
            v_if=(
                "vq_local_checked && field_engines.includes(calc_engine) && !vq_local_engines.includes(calc_engine) && !(calc_engine === 'ORCA' && is_periodic)",
            ),
            classes="text-caption",
        )
        v.VBtn(
            "Review calculation",
            click=ctrl.prepare_fields,
            block=True,
            size="small",
            disabled=(
                "!vq_local_checked || trajectory_playing || !"
                + has_structure
                + " || !field_engines.includes(calc_engine) || !vq_local_engines.includes(calc_engine) || (calc_engine === 'CP2K' && density_outputs === 'None' && (((density_orbitals === 'None' || !!cpgen_kmesh) && density_wavefunction === 'Off') || !!cpgen_band_path))",
            ),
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
        viewer.files._adopt_reader(result)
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
