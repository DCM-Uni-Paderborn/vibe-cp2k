"""Optional desktop integrations. Factories are called by the respective host."""

from typing import Any

from . import native
from .runtime import Plan, limits
from .targets import submit, targets


def cp2k_source(v: Any, html: Any, ctrl: Any) -> None:
    v.VSelect(
        v_model=("cp2k_source", native.GENERATE),
        items=("cp2k_choices", [native.GENERATE, *native.catalog()["names"]]),
        v_if=("cp2k_choices.length > 1",),
        label="CP2K input",
        density="compact",
    )
    html.Div(
        "Run calculation.inp and its files from examples/vibyverse/cp2k-inputs/{{ cp2k_source }}. "
        "This uses the input folder's own geometry.",
        v_if=("cp2k_source !== 'Current structure'",),
        classes="text-caption",
    )

    from vibe_cp2k.viewer import controls

    controls(v, html, ctrl)


def cp2k_resources(v: Any, html: Any) -> None:
    cores, memory = limits()
    choices = targets()
    if len(choices) > 1:
        v.VSelect(
            v_model=("cp2k_target", "Local"),
            items=("cp2k_targets", choices),
            label="Run on",
            v_if=("typeof execution_options === 'undefined' || !execution_options",),
            density="compact",
        )
    html.Div(
        "Review the preview before submitting. "
        "Molecules without a cell are centered in an isolated box.",
        v_if=("cp2k_source === 'Current structure'",),
        classes="text-caption",
    )
    for field, initial, label in (
        ("cp2k_mpi", 1, "MPI ranks"),
        ("cp2k_omp", 4, "OpenMP threads per rank"),
        ("cp2k_mem", 4000, "Total memory (MB)"),
    ):
        v.VTextField(
            v_model=(field, initial), label=label, type="number", min=1, step=1, density="compact"
        )
    html.Div(
        "{{ cp2k_mpi * cp2k_omp }} CPUs requested. "
        f"Local vq limit {cores} CPUs and {memory} MB.",
        v_if=("!cp2k_target || cp2k_target === 'Local'",),
        classes="text-caption",
    )
    html.Div(
        "{{ cp2k_mpi * cp2k_omp }} CPUs · {{ cp2k_target }} · automatic Viewer import",
        v_if=("cp2k_target && cp2k_target !== 'Local'",),
        classes="text-caption",
    )


def _prepare(viewer):
    from vibeviewer.input_writers import InputBundle

    from .viewer import prepare_current

    name = getattr(viewer.server.state, "cp2k_source", None)
    if name and name != native.GENERATE:
        text = (native.folder(name) / "calculation.inp").read_text()
        return InputBundle("CP2K", "calculation.inp", {"calculation.inp": text})
    return prepare_current(viewer)


def _available():
    from . import schema
    from .runtime import ENGINE

    if not ENGINE.is_file():
        return False
    schema.catalog()
    return True


def engine():
    if not _available():
        return None

    from vibeviewer.engine_plugins import EnginePanel

    from .mdopen import script
    from .viewer import bind

    return EnginePanel(
        "CP2K",
        bind,
        _prepare,
        cp2k_source,
        script,
        lambda state: getattr(state, "cp2k_source", None) in (None, "", native.GENERATE),
        "cp2k_source === 'Current structure'",
        "vibe-cp2k",
    )


def _resources(state, minutes):
    from vibeviewer.engine_plugins import Resources

    from .generator import integer

    return Resources(
        integer(state.cp2k_mpi), integer(state.cp2k_omp), integer(state.cp2k_mem), minutes
    )


def _submit(viewer, queue, binary, folder, resources):
    plan = Plan(resources.ranks, resources.threads, resources.memory_mb, resources.minutes)
    source = getattr(viewer.server.state, "cp2k_source", None)
    target = getattr(viewer.server.state, "cp2k_target", None) or "Local"
    if source and source != native.GENERATE:
        job = native.submit_to(source, plan, "vibe-viewer", target)
    elif target != "Local":
        job = submit(folder, plan, target, "vibe-viewer", "cp2k-calculation")
    else:
        job = plan.submit(queue, binary, folder, "vibe-viewer", "cp2k-calculation")
    viewer.server.state.cp_job = job
    return job


def _result_priority(path):
    """Activate the moving system over a static companion or an individual bead."""
    if path.suffix.lower() != ".qvf":
        return 0
    if "-centroid-pos-" in path.name or path.name == "calculation-band.qvf":
        return 3
    if "-pos-" in path.name or path.name == "embedded.qvf":
        return 2
    return int(path.name in {"calculation.qvf", "cp2k.qvf"})


def launcher():
    if not _available():
        return None

    from vibeviewer import engine_plugins as host

    args = ("CP2K", "cp2k", _resources, cp2k_resources, _submit)
    if not hasattr(host, "JobOutput"):
        return host.LocalLauncher(*args)

    output = host.JobOutput(log="calculation.out", priority=_result_priority)
    return host.LocalLauncher(*args, output=output)


def _supports(reader, section, frame=None):
    from .evaluate import supported_fields

    return supported_fields(reader, section, frame)


def _sample(reader, section, request, tracked):
    from dataclasses import asdict

    from vibeviewer.engine_plugins import FieldGrid, FieldRequest

    from .evaluate import Request, evaluate, resolve

    if isinstance(request, FieldRequest):
        values = asdict(request)
        frame = values.pop("frame")
        if frame and section.kind != "trajectory":
            raise ValueError("A frame index requires a trajectory")
        section = resolve(reader, section, frame)
        request = Request(**values)

    grid, values, aux = evaluate(reader, section, request, tracked)
    unit = {
        "mo": "bohr^(-3/2)",
        "nto_hole": "bohr^(-3/2)",
        "nto_particle": "bohr^(-3/2)",
        "elf": "1",
        "laplacian": "bohr^-5",
        "nci": "1",
        "spinor": "bohr^-3"
        if request.component in {"density", "mx", "my", "mz"}
        else "bohr^(-3/2)",
    }.get(request.field, "bohr^-3")
    return FieldGrid(grid, values, unit, section.id, aux)


def fields():
    from vibeviewer.engine_plugins import FieldProvider

    from . import field_panel, mdopen, series_panel, volumes
    from .evaluate import frames

    def bind(viewer):
        field_panel.bind(viewer)
        mdopen.bind(viewer)
        viewer.ctrl.set("scalar_open")(lambda: volumes.open_cube(viewer))

    options = {}
    if hasattr(FieldProvider, "supports_frame"):
        options["supports_frame"] = _supports
    if hasattr(FieldProvider, "has_frames"):
        options["has_frames"] = lambda section: bool(frames(section))
    return FieldProvider(
        "CP2K",
        _supports,
        _sample,
        bind,
        volumes.controls,
        series_panel.activate,
        series_panel.clear,
        series_panel.draw_frame,
        field_panel.reset_document,
        **options,
    )
