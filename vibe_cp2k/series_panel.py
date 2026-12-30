"""Viewer controls for mesh-integrated fields and electronic MD frames."""

import asyncio
import math
import tempfile
from contextlib import contextmanager
from itertools import chain
from pathlib import Path
from weakref import WeakKeyDictionary

import numpy as np
from vibeviewer.qvf import GridData, QVFReader

from . import host, transitions
from .evaluate import FIELDS, LEVELS, Request, field_choices, frames, resolve
from .magnetism import analyse, choices, parse_moments
from .spinor import COMPONENTS

_sessions = WeakKeyDictionary()


@contextmanager
def _field_source(reader):
    if hasattr(reader, "field_source"):
        with reader.field_source() as source:
            yield source
    else:
        with reader.open_archive_copy() as stream, QVFReader(stream) as source:
            yield source


class Cache:
    """One field selection per plotter. Keep grids on disk, never in the browser."""

    def __init__(self, reader, sid, request):
        self.reader = reader
        self.sid = sid
        self.request = request
        self.temp = tempfile.TemporaryDirectory(prefix="qvf-grids-")
        self.completed = 0
        self.stopped = False

    def path(self, frame):
        return Path(self.temp.name) / f"{frame}.npz"

    def save(self, frame, result, note=""):
        grid, values, aux = result
        np.savez(
            self.path(frame),
            values=values,
            note=note,
            origin=grid.origin,
            vectors=grid.voxel_vectors,
            aux=[] if aux is None else aux,
        )
        self.completed += 1


def clear(plotter, state):
    cache = _sessions.pop(plotter, None)
    if cache:
        cache.stopped = True
        cache.temp.cleanup()
    state.series_busy = False
    state.series_progress = ""
    state.series_note = ""
    host.clear_surfaces(plotter)


def k_items(points):
    return [
        {"title": f"{i + 1} · ({x:g}, {y:g}, {z:g})", "value": i + 1}
        for i, (x, y, z) in enumerate(points)
    ]


def reset_choices(state):
    """Drop metadata from the previous electronic state, including hidden selectors."""
    state.series_enabled = False
    state.series_bloch = False
    state.series_unrestricted = False
    state.series_plane = False
    state.series_soc = False
    state.series_choices = []
    state.series_kitems = []
    state.series_roots = []
    state.series_summary = state.series_energy = state.series_group = ""
    state.series_frame_error = ""


def activate(reader, plotter, state, section):
    clear(plotter, state)
    reset_choices(state)
    state.series_md = False
    links = frames(section)
    partial = section.kind == "wavefunction.gto" and reader.read_json_member(
        section.id, "mo_metadata"
    ).get("x_cp2k_periodicity")
    from .plane_waves import available

    if (
        not links
        and section.kind != "wavefunction.bloch"
        and not transitions.available(reader, section)
        and not partial
        and not available(reader, section)
    ):
        return
    if links:
        state.scalar_source = "Current calculation"
    state.series_initial = 0
    state.series_final = 1
    state.series_md = bool(links)
    state.series_moments = ""
    state.series_group = ""
    state.series_operation = 0
    state.series_ops = [{"title": "Original", "value": 0}]
    state.series_axis = "0 0 1"
    state.series_angle = 0
    state.series_spin_component = "density"
    state.series_spin = "alpha"
    state.series_mode = "density"
    state.series_iso = LEVELS["density"]
    state.series_k = 1
    state.series_mo = 1
    state.series_track = bool(links)
    state.series_path = ""
    refresh_choices(reader, plotter, state, section)


def refresh_choices(reader, plotter, state, section):
    """A missing electronic step must not disable later frames or leave an old plot."""
    try:
        update_choices(reader, state, section)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError) as exc:
        reset_choices(state)
        state.series_frame_error = str(exc)
    state.series_enabled = bool(state.series_choices)
    if not state.series_enabled:
        host.clear_surfaces(plotter)


def update_choices(reader, state, section):
    """Select the same wavefunction on activation and when the displayed frame changes."""
    links = frames(section)
    index = int(getattr(state, "trajectory_frame", 0) or 0) if links else 0
    reset_choices(state)
    if getattr(reader, "has_edit_overlay", False):
        return
    wf = resolve(reader, section, index) if links else section
    options = field_choices(reader, wf)
    if not options:
        return
    from .plane_waves import available

    state.series_plane = False
    if available(reader, wf):
        from .plane_waves import identifiers

        state.series_plane = True
        meta = reader.read_json_member(identifiers(wf)[0], "metadata")
        state.series_bloch = True
        state.series_soc = meta["components"] == 2
        state.series_unrestricted = False
        state.series_mo_level = LEVELS["mo"]
        state.series_kitems = k_items(meta["kpoints"])
        state.series_summary = f"SIRIUS · {len(meta['kpoints'])} k points · {meta['bands']} bands"
        state.series_choices = options
        if state.series_mode not in {x["value"] for x in options}:
            state.series_mode = "density"
        return
    meta = reader.read_json_member(wf.id, "mo_metadata")
    state.series_bloch = wf.kind == "wavefunction.bloch"
    state.series_soc = "x_spinor" in meta
    state.series_unrestricted = meta.get("spin") == "unrestricted"
    if not state.series_unrestricted:
        state.series_spin = "alpha"
    state.series_mo_level = LEVELS["mo"]
    if state.series_bloch:
        kp = reader.read_json_member(wf.id, "kpoints")
        points = kp["kpoints"]
        state.series_mo_level = round(0.035 / math.sqrt(math.prod(kp.get("mesh") or [1])), 6)
        state.series_kitems = k_items(points)
        if int(state.series_k or 1) > len(points):
            state.series_k = 1
        summary = f"{len(points)} k points"
        if info := kp.get("x_reconstruction"):
            summary = f"{info['irreducible']} → {summary} · reconstructed"
        if state.series_soc:
            summary += f" · {meta['x_spinor']['bands']} SOC spinors per k"
        elif not any(item["value"] == "density" for item in options):
            summary += " · orbitals only"
        elif meta.get("x_scalar_reference_only"):
            summary += " · scalar reference only"
        else:
            summary += " · weighted sum for densities and ELF"
    else:
        state.series_k = 1
        summary = "One wavefunction per geometry" if links else "Γ · partially periodic cell"
    if transitions.available(reader, wf):
        e = transitions.roots(reader)
        state.series_roots = [
            {"title": f"Root {i} · {(v - e[0]) * 27.211386245981:.5f} eV", "value": i}
            for i, v in enumerate(e)
        ]
        summary = f"Active space · {len(e)} states · energies relative to root 0"
    if links:
        summary += f" · {len(links)} frames"
    state.series_summary = summary
    state.series_choices = options
    keys = {item["value"] for item in options}
    if state.series_mode not in keys:
        state.series_mode = "density" if "density" in keys else options[0]["value"]


def _draw(plotter, state, cache, frame, section):
    from vibeviewer.renderers.nci import COLOR_CLIM, build_nci_mesh, nci_colormap
    from vibeviewer.renderers.volume import build_isosurface_mesh

    host.clear_surfaces(plotter)
    if not cache.path(frame).is_file():
        state.series_note = "No computed grid for this step"
        return
    host.clear_surfaces(plotter, bloch=True)
    field = cache.request.field
    iso = float(state.series_iso)
    if not math.isfinite(iso) or iso <= 0:
        raise ValueError("Isovalue must be positive")
    with np.load(cache.path(frame), allow_pickle=False) as data:
        val, aux = data["values"], data["aux"]
        tracking_note = str(data["note"])
        grid = GridData(
            origin=data["origin"], voxel_vectors=data["vectors"], shape=val.shape, units="angstrom"
        )
    count = 0
    if field == "nci":
        mesh = build_nci_mesh(val, aux, grid, iso)
        if mesh is not None and mesh.n_points:
            plotter.add_mesh(
                mesh,
                scalars="color",
                cmap=nci_colormap(),
                clim=(-COLOR_CLIM, COLOR_CLIM),
                opacity=0.75,
                name=host.surface_name("nci"),
                show_scalar_bar=False,
            )
            count = 1
    else:
        signed = (
            (field == "spinor" and cache.request.component not in ("density", "magnitude"))
            or field in transitions.FIELDS
            or field in ("spin", "mx", "my", "mz", "laplacian")
            or (field == "mo" and cache.request.component != "magnitude")
        )
        for sign, color in [(1, "#2887D8"), (-1, "#DC704A")][: 2 if signed else 1]:
            mesh = build_isosurface_mesh(val, grid, sign * iso)
            if mesh is not None and mesh.n_points:
                plotter.add_mesh(
                    mesh,
                    color=color,
                    opacity=0.62,
                    name=host.surface_name(str(sign)),
                    show_scalar_bar=False,
                )
                count += 1
    note = FIELDS[field]
    if frames(section):
        note += f" · step {frames(section)[frame]['step']}"
    if tracking_note:
        note += " · " + tracking_note
    if field in transitions.FIELDS:
        i, j = cache.request.roots
        note += f" · {i} → {j}"
        if field != "transition":
            note += f" · pair {cache.request.orbital} · σ² {float(aux):.5g}"
    if field == "spinor":
        note += f" · {cache.request.component}"
    if field in ("transition", "spin", "density", "mx", "my", "mz"):
        note += f" · integral {float(aux):.4f} e"
    if count == 0:
        note += " · no surface at this isovalue"
    state.series_note = note
    state.status_message = note


def draw_frame(reader, plotter, state, section, frame):
    cache = _sessions.get(plotter)
    if cache and reader is cache.reader and section.id == cache.sid:
        try:
            _draw(plotter, state, cache, frame, section)
        except (ValueError, OSError, TypeError, RuntimeError) as exc:
            state.series_note = str(exc)


def _redraw(viewer):

    state = viewer.server.state
    section = viewer.reader.get_section(state.selected_section)
    draw_frame(
        viewer.reader,
        viewer.plotter,
        state,
        section,
        state.trajectory_frame if frames(section) else 0,
    )
    host.refresh(viewer.plotter)


async def compute(viewer, whole):
    reader, plotter, state = viewer.reader, viewer.plotter, viewer.server.state
    if not state.series_enabled or state.series_busy:
        return
    cache = None
    try:
        if reader.has_edit_overlay:
            raise ValueError("Use the original, unedited calculation")
        sid = state.selected_section
        section = reader.get_section(sid)
        spinor = state.series_mode == "spinor"
        magnetic = state.series_mode in ("spinor", "mx", "my", "mz")
        symmetry = spinor or (getattr(state, "series_plane", False) and state.series_mode == "mo")
        if symmetry and state.series_operation and whole and state.series_md:
            raise ValueError(
                "Select one frame for a magnetic operation. Indices can change during MD."
            )
        track = (state.series_mode == "mo" or spinor) and bool(state.series_track)
        path = ()
        if track and not state.series_md:
            path = tuple(int(x) for x in str(state.series_path or "").replace(",", " ").split()) + (
                int(state.series_k),
            )
        req = Request(
            state.series_mode,
            int(state.series_grid),
            state.series_spin,
            state.series_convention,
            int(state.series_k),
            int(state.series_mo),
            state.series_spin_component if spinor else state.series_component,
            track,
            float(state.series_degeneracy) if track else 1e-6,
            path,
            axis=tuple(map(float, state.series_axis.split())) if magnetic else (0.0, 0.0, 1.0),
            angle=float(state.series_angle) if magnetic else 0.0,
            moments=parse_moments(state.series_moments) if symmetry else (),
            operation=int(state.series_operation or 0) if symmetry else 0,
            roots=(int(state.series_initial), int(state.series_final))
            if state.series_mode in transitions.FIELDS
            else (0, 1),
        )
        if not math.isfinite(float(state.series_iso)) or float(state.series_iso) <= 0:
            raise ValueError("Enter a positive isovalue")
        cache = _sessions.get(plotter)
        if not cache or cache.request != req or cache.reader is not reader or cache.sid != sid:
            clear(plotter, state)
            cache = _sessions[plotter] = Cache(reader, sid, req)
        state.series_busy = True
        cache.stopped = False
        links = frames(section)
        count = len(links) or 1
        current = int(state.trajectory_frame) if links else 0
        if not 0 <= current < count:
            raise ValueError("Select an available trajectory frame")
        if req.track:
            from .tracking import Tracker

            tracker = Tracker(req)
            order = range(len(path) if path else (count if whole else current + 1))
        else:
            tracker = None
            order = [current]
        if whole and not req.track:
            order = chain([current], range(current), range(current + 1, count))
        _redraw(viewer)
        with _field_source(reader) as source:
            original = source.get_section(sid)
            for idx in order:
                if cache.stopped or _sessions.get(plotter) is not cache:
                    break
                i = 0 if path else idx
                wf = resolve(source, original, i)
                tracked = None
                if tracker:
                    state.series_progress = (
                        f"Tracking orbital {req.orbital} · {idx + 1} / {len(order)}"
                    )
                    state.flush()
                    tracked = await asyncio.to_thread(tracker.advance, source, wf, idx)
                    if cache.stopped or _sessions.get(plotter) is not cache:
                        break
                    if (path and idx < len(path) - 1) or (not path and not whole and i != current):
                        if not path:
                            source.drop_cached(wf.id)
                        continue
                if not cache.path(i).is_file():
                    state.series_progress = f"Computing frame {i + 1} of {count}"
                    state.flush()
                    from vibeviewer.engine_plugins import sample

                    data = await asyncio.to_thread(sample, "CP2K", source, wf, req, tracked)
                    result = data.grid, data.values, data.auxiliary
                    if (
                        cache.stopped
                        or _sessions.get(plotter) is not cache
                        or viewer.reader is not reader
                        or state.selected_section != sid
                        or reader.has_edit_overlay
                    ):
                        break
                    cache.save(i, result, tracked.note if tracked else "")
                source.drop_cached(wf.id)
                if i == (int(state.trajectory_frame) if links else 0):
                    _redraw(viewer)
                state.series_progress = f"{cache.completed} / {count} grids ready"
                state.flush()
                await asyncio.sleep(0)
        if cache.stopped and _sessions.get(plotter) is cache:
            state.series_progress = f"Stopped · {cache.completed} / {count} grids ready"
    except (
        ValueError,
        TypeError,
        RuntimeError,
        OSError,
        KeyError,
        IndexError,
        OverflowError,
    ) as exc:
        if cache is None or _sessions.get(plotter) is cache:
            state.series_progress = f"Could not compute field · {exc}"
    finally:
        if cache is None or _sessions.get(plotter) is cache:
            state.series_busy = False
            state.flush()


def bind(viewer):
    state = viewer.server.state
    reset_choices(state)
    state.series_enabled = state.series_busy = state.series_md = False
    state.series_k = state.series_mo = 1
    state.series_grid = 28
    state.series_mode = "density"
    state.series_convention = "becke"
    state.series_component = "magnitude"
    state.series_track = False
    state.series_degeneracy = 1e-6
    state.series_path = ""
    state.series_spin = "alpha"
    state.series_iso = 0.05

    state.series_plane = False
    state.series_soc = False
    state.series_ops = []
    state.series_operation = 0
    state.series_moments = state.series_group = state.series_energy = ""
    state.series_spin_component = "density"
    state.series_axis = "0 0 1"
    state.series_angle = 0

    def current():
        reader = viewer.reader
        section = reader.get_section(state.selected_section)
        return resolve(reader, section, int(state.trajectory_frame or 0) if frames(section) else 0)

    @host.watch(viewer, "trajectory_frame")
    def update_frame_fields(**kwargs):
        if not state.series_md:
            return
        section = viewer.reader.get_section(state.selected_section)
        if section is not None:
            refresh_choices(viewer.reader, viewer.plotter, state, section)

    def symmetry():
        state.series_operation = 0
        state.series_ops = [{"title": "Original", "value": 0}]
        try:
            wf = current()
            group = analyse(viewer.reader, wf, parse_moments(state.series_moments))
            from .magnetism import mesh

            k = mesh(viewer.reader, wf)[int(state.series_k) - 1]
            state.series_ops = state.series_ops + list(choices(group, k))
            state.series_group = group.label
        except (ValueError, TypeError, KeyError, IndexError, RuntimeError) as exc:
            state.series_group = str(exc)

    @host.watch(viewer, "series_moments", "series_k", "trajectory_frame")
    def reset_operation(**kwargs):
        if state.series_enabled and state.series_bloch:
            state.series_group = ""
            state.series_ops = [{"title": "Original", "value": 0}]
            state.series_operation = 0

    @host.watch(viewer, "series_mo", "series_k", "series_mode", "trajectory_frame", "series_soc")
    def levels(**kwargs):
        from vibeviewer.units import HARTREE_TO_EV

        state.series_energy = ""
        if not (state.series_enabled and state.series_soc and state.series_mode == "spinor"):
            return
        try:
            reader = viewer.reader
            from .plane_waves import available

            if available(reader, current()):
                idx = int(state.series_k) - 1, int(state.series_mo) - 1
                if min(idx) < 0:
                    return
                from .plane_waves import identifiers

                sid = identifiers(current())[0]
                energy = reader.read_binary_member(sid, "eigenvalues_Ha")[idx]
                occ = reader.read_binary_member(sid, "occupations")[idx]
                state.series_energy = (
                    f"Band {idx[1] + 1} · {energy * HARTREE_TO_EV:.5f} eV · occupation {occ:.4g}"
                )
                return
            ref = reader.read_json_member(current().id, "mo_metadata")["x_spinor"]
            idx = int(state.series_k) - 1, int(state.series_mo) - 1
            if min(idx) < 0:
                return
            energy, occ = (
                reader.read_binary_member(ref["section"], "x_spinor_" + name)[idx]
                for name in ("energies", "occupations")
            )
            state.series_energy = (
                f"Band {idx[1] + 1} · {energy * HARTREE_TO_EV:.5f} eV · occupation {occ:.4g}"
            )
        except (ValueError, TypeError, IndexError, KeyError):
            state.series_energy = "Select an available spinor"

    def run(whole=False):
        if state.series_busy:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(compute(viewer, whole))
        else:
            task = loop.create_task(compute(viewer, whole))
            _tasks.add(task)
            task.add_done_callback(_tasks.discard)

    def stop():
        cache = _sessions.get(viewer.plotter)
        if cache:
            cache.stopped = True
            state.series_progress = "Stopping after the current frame"

    def hide():
        clear(viewer.plotter, state)
        host.refresh(viewer.plotter)

    @host.watch(
        viewer,
        "series_mode",
        "series_k",
        "series_mo",
        "series_grid",
        "series_initial",
        "series_final",
        "series_component",
        "series_track",
        "series_degeneracy",
        "series_path",
        "series_convention",
        "series_spin",
        "series_spin_component",
        "series_operation",
        "series_angle",
        "series_axis",
        "series_moments",
    )
    def changed(**kwargs):
        if not state.series_enabled:
            return
        cache = _sessions.get(viewer.plotter)
        if cache and not state.series_busy:
            hide()
        if "series_mode" in kwargs and state.series_mode in LEVELS:
            state.series_iso = (
                state.series_mo_level if state.series_mode == "mo" else LEVELS[state.series_mode]
            )

    viewer.ctrl.set("series_symmetry")(symmetry)
    viewer.ctrl.set("series_compute")(run)
    viewer.ctrl.set("series_stop")(stop)
    viewer.ctrl.set("series_hide")(hide)


_tasks = set()


def controls(v, html, ctrl):
    opts = {
        "density": "compact",
        "hide_details": True,
        "disabled": ("series_busy",),
        "classes": "mb-2",
    }
    html.Div("{{ series_frame_error }}", v_if=("series_frame_error",), classes="text-caption")
    with html.Div(v_if=("series_enabled",), classes="mt-2 mb-3"):
        html.Div("{{ series_summary }}", classes="text-caption mb-2")
        v.VSelect(
            v_model=("series_mode",), items=("series_choices",), label="Computed field", **opts
        )
        with html.Div(v_if=("['transition','nto_particle','nto_hole'].includes(series_mode)",)):
            v.VSelect(
                v_model=("series_initial",),
                items=("series_roots",),
                label="Initial CI state",
                **opts,
            )
            v.VSelect(
                v_model=("series_final",), items=("series_roots",), label="Final CI state", **opts
            )
            v.VTextField(
                v_if=("series_mode !== 'transition'",),
                v_model=("series_mo",),
                label="NTO pair",
                type="number",
                min=1,
                **opts,
            )
            html.Div(
                "Signs depend on state phases. Degenerate pairs can rotate.", classes="text-caption"
            )
        with html.Div(v_if=("['spinor','mo'].includes(series_mode)",)):
            v.VSelect(
                v_if=("series_bloch",),
                v_model=("series_k",),
                items=("series_kitems",),
                label="k point",
                **opts,
            )
            v.VTextField(
                v_model=("series_mo",),
                label="Orbital number · 1-based",
                type="number",
                min=1,
                **opts,
            )
            v.VSelect(
                v_if=("series_mode === 'mo'",),
                v_model=("series_component",),
                items=("series_components", ["magnitude", "real", "imag"]),
                label="Orbital component",
                **opts,
            )
            with html.Div(v_if=("series_mode === 'spinor'",)):
                html.Div(
                    "{{ series_soc ? series_energy : 'Collinear embedding · alpha bands followed by beta bands' }}",
                    classes="text-caption mb-2",
                )
                v.VSelect(
                    v_model=("series_spin_component",),
                    items=("series_spin_components", list(COMPONENTS)),
                    label="Spinor component",
                    **opts,
                )
            with html.Div(
                v_if=("series_mode === 'spinor' || (series_plane && series_mode === 'mo')",)
            ):
                v.VTextarea(
                    v_model=("series_moments",),
                    rows=2,
                    label="Site moments · mx my mz per atom",
                    **opts,
                )
                html.Div(
                    "Declared order · empty means zero for restricted states. Operations transform the selected spinor.",
                    classes="text-caption mb-1",
                )
                v.VBtn(
                    "Analyse magnetic symmetry",
                    click=ctrl.series_symmetry,
                    size="small",
                    block=True,
                    disabled=("series_busy",),
                )
                html.Div("{{ series_group }}", classes="text-caption my-1")
                v.VSelect(
                    v_if=("series_ops.length > 1",),
                    v_model=("series_operation",),
                    items=("series_ops",),
                    label="Magnetic operation · T reverses time",
                    **opts,
                )
            v.VCheckbox(v_model=("series_track",), label="Track by overlap", **opts)
            with html.Div(v_if=("series_track",)):
                v.VTextField(
                    v_if=("!series_md",),
                    v_model=("series_path",),
                    label="Previous k indices in order · e.g. 1 4",
                    **opts,
                )
                v.VTextField(
                    v_model=("series_degeneracy",),
                    label="Degeneracy tolerance · hartree",
                    type="number",
                    min=0,
                    step=0.000001,
                    **opts,
                )
                html.Div(
                    "{{ series_md ? 'Start at the first MD frame. A jump includes all intermediate overlaps.' : 'The selected k point ends the path. Enter preceding indices above.' }}",
                    classes="text-caption mb-1",
                )
            html.Div(
                "Fixed band number. Orbital character and phase may change.",
                v_if=("!series_track",),
                classes="text-caption mb-1",
            )
        v.VSelect(
            v_if=(
                "series_unrestricted && ['elf','mo','nto_particle','nto_hole'].includes(series_mode)",
            ),
            v_model=("series_spin",),
            items=("series_spins", ["alpha", "beta"]),
            label="Spin channel",
            **opts,
        )
        v.VSelect(
            v_if=("series_mode === 'elf'",),
            v_model=("series_convention",),
            items=(
                "series_conventions",
                [
                    {"title": "Becke-Edgecombe", "value": "becke"},
                    {"title": "CP2K ELF_CUBE", "value": "cp2k"},
                ],
            ),
            label="ELF convention",
            **opts,
        )
        with html.Div(v_if=("['spinor','mx','my','mz'].includes(series_mode)",)):
            v.VTextField(v_model=("series_axis",), label="Spin axis · x y z", **opts)
            v.VTextField(
                v_model=("series_angle",), type="number", label="Active spin rotation (°)", **opts
            )
        v.VTextField(
            v_model=("series_grid",),
            label="Grid points / axis",
            type="number",
            min=2,
            max=120,
            **opts,
        )
        v.VTextField(
            v_model=("series_iso",),
            label="Isovalue",
            type="number",
            min=0.000001,
            step=0.001,
            **opts,
        )
        v.VBtn(
            "{{ series_md ? 'Compute frame' : 'Compute field' }}",
            click=(ctrl.series_compute, "[false]"),
            size="small",
            block=True,
            disabled=("series_busy",),
        )
        v.VBtn(
            "Compute trajectory",
            v_if=("series_md",),
            click=(ctrl.series_compute, "[true]"),
            size="small",
            block=True,
            color="primary",
            classes="mt-1",
            disabled=("series_busy",),
        )
        v.VBtn("Stop", v_if=("series_busy",), click=ctrl.series_stop, size="small")
        v.VBtn(
            "Clear grids",
            v_if=("!series_busy && series_note",),
            click=ctrl.series_hide,
            size="small",
        )
        html.Div("{{ series_progress }}", classes="text-caption mt-1")
        html.Div("{{ series_note }}", classes="text-caption")
