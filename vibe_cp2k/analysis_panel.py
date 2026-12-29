"""Interactive trajectory plots rendered locally without external JavaScript."""

import asyncio
import threading
from base64 import b64encode
from functools import partial
from html import escape
from pathlib import Path

import numpy as np

from . import many_body, response
from .analysis import analyze, curves
from .dynamics import statistics

MODES = [
    "History",
    "Workflow results",
    "RDF",
    "Coordination",
    "MSD",
    "VACF",
    "Green–Kubo",
    "Force projection",
    "Bead projection",
    "Spin projection",
    "Optical spectrum",
    *response.MODES,
    *many_body.MODES,
    "NEGF transmission",
    "Active pair entropy",
    "Active covariance",
    "Active spin covariance",
    "Distance free energy",
]
DEFAULTS = {
    "datasets": [],
    "dataset": "",
    "stream": False,
    "persist": True,
    "busy": False,
    "progress": "",
    "space": "",
    "frame_info": "",
    "file": "",
    "observable": "potential_Ha",
    "lag": 64,
    "block": 64,
    "cell": "",
    "velocities": "",
    "forces": "",
    "isolated": False,
    "mode": "History",
    "series": "potential_Ha",
    "element": "*",
    "molecules": "",
    "drift": False,
    "other": "*",
    "first": 1,
    "last": "",
    "fit": "",
    "plane": "XY",
    "bead": 1,
    "message": "",
    "image": "",
    "choices": [],
    "shape": "Gaussian",
    "fwhm": 0.25,
    "polarization": "Average",
    "transport": "Total",
    "slot": 1,
    "pair_ids": "1 2",
    "range": "0 5 50",
    "kelvin": 300,
}


def controls(v, html, ctrl):
    with html.Details(classes="mb-3"):
        html.Summary(
            "Trajectory, spectra, spin and convergence", style="cursor:pointer;font-weight:600"
        )
        v.VCheckbox(
            label="Large trajectory · stream from disk",
            v_model=("cp_plot_stream",),
            density="compact",
        )
        with html.Div(v_if="cp_plot_stream"):
            v.VTextField(
                label="QVF or CP2K position XYZ · absolute path",
                v_model=("cp_plot_file",),
                density="compact",
            )
            with html.Div(v_if="(cp_plot_file || '').toLowerCase().endsWith('.xyz')"):
                v.VCheckbox(
                    label="Isolated XYZ system", v_model=("cp_plot_isolated",), density="compact"
                )
                v.VTextField(
                    label="CP2K .cell file · absolute path",
                    v_model=("cp_plot_cell",),
                    v_if="!cp_plot_isolated",
                    density="compact",
                )
                for key, label in (
                    ("velocities", "Velocity XYZ · bohr per atomic time"),
                    ("forces", "Force XYZ · Ha/bohr"),
                ):
                    v.VTextField(label=label, v_model=("cp_plot_" + key,), density="compact")
            v.VCheckbox(
                label="Keep verified index for reopening",
                v_model=("cp_plot_persist",),
                density="compact",
            )
            v.VBtn(
                "Open for playback",
                size="small",
                click=ctrl.cp_plot_open,
                disabled=("cp_plot_busy",),
            )
            v.VBtn(
                "Pause indexing",
                size="small",
                click=ctrl.cp_plot_pause,
                v_if="cp_plot_busy && cp_plot_persist",
            )
            html.Div("{{ cp_plot_space }}", classes="text-caption", v_if="cp_plot_space")
            html.Div("{{ cp_plot_progress }}", classes="text-caption", v_if="cp_plot_progress")
            html.Div("{{ cp_plot_frame_info }}", classes="text-caption", v_if="cp_plot_frame_info")
            with html.Div(classes="d-flex ga-2"):
                v.VTextField(
                    label="Frames per block",
                    type="number",
                    v_model=("cp_plot_block",),
                    density="compact",
                )
                v.VTextField(
                    label="Max lag (steps)",
                    type="number",
                    v_model=("cp_plot_lag",),
                    v_if="['MSD','VACF','Green–Kubo'].includes(cp_plot_mode)",
                    density="compact",
                )
        v.VSelect(
            label="Analysis",
            items=("cp_plot_modes", MODES),
            v_model=("cp_plot_mode",),
            density="compact",
        )
        v.VSelect(
            label="Calculation result · quantity or matrix",
            items=("cp_plot_datasets",),
            v_model=("cp_plot_dataset",),
            v_if="cp_plot_mode === 'Workflow results'",
            density="compact",
        )
        v.VSelect(
            label="Observable",
            items=("cp_plot_choices",),
            v_model=("cp_plot_series",),
            v_if="cp_plot_mode === 'History' && !cp_plot_stream",
            density="compact",
        )
        v.VTextField(
            label="Series key · e.g. potential_Ha or mean_gyration_A",
            v_model=("cp_plot_observable",),
            v_if="cp_plot_stream && cp_plot_mode === 'History'",
            density="compact",
        )
        with html.Div(v_if="cp_plot_mode === 'Optical spectrum'"):
            v.VSelect(
                label="Line shape",
                items=("cp_plot_shapes", ["Gaussian", "Lorentzian"]),
                v_model=("cp_plot_shape",),
                density="compact",
            )
            v.VSelect(
                label="Polarization",
                items=("cp_plot_axes", ["Average", "X", "Y", "Z"]),
                v_model=("cp_plot_polarization",),
                density="compact",
            )
            v.VTextField(
                label="FWHM (eV)", v_model=("cp_plot_fwhm",), type="number", density="compact"
            )
        v.VSelect(
            v_if="cp_plot_mode === 'NEGF transmission'",
            label="Spin channel",
            items=("cp_plot_channels", ["Total", "Alpha", "Beta"]),
            v_model=("cp_plot_transport",),
            density="compact",
        )
        v.VTextField(
            v_if="cp_plot_mode === 'Active covariance' || cp_plot_mode === 'Active spin covariance' || cp_plot_mode.startsWith('MTLR') || cp_plot_mode === 'BSE transitions'",
            label="Active slot, response site or state (1-based)",
            v_model=("cp_plot_slot",),
            type="number",
            density="compact",
        )
        with html.Div(v_if="cp_plot_mode === 'Distance free energy'"):
            for name, label in (
                ("pair_ids", "Two atom IDs (1-based)"),
                ("range", "Min and max (Å), bins"),
                ("kelvin", "Temperature (K)"),
            ):
                v.VTextField(label=label, v_model=("cp_plot_" + name,), density="compact")
        with html.Div(
            classes="d-flex ga-2",
            v_if="!['Optical spectrum','NEGF transmission','Spin projection','Active pair entropy','Active covariance'].includes(cp_plot_mode)",
        ):
            for name, label in (("first", "First frame (1-based)"), ("last", "Last (blank = end)")):
                v.VTextField(
                    label=label, v_model=("cp_plot_" + name,), type="number", density="compact"
                )
        with html.Div(
            classes="d-flex ga-2",
            v_if="!['Optical spectrum','NEGF transmission','Spin projection','Active pair entropy','Active covariance','History','Distance free energy'].includes(cp_plot_mode)",
        ):
            v.VTextField(
                label="Element, atom IDs or *", v_model=("cp_plot_element",), density="compact"
            )
            v.VTextField(
                label="Partner, atom IDs or *",
                v_model=("cp_plot_other",),
                v_if="['RDF','Coordination'].includes(cp_plot_mode)",
                density="compact",
            )
        v.VTextField(
            label="Molecules · size 3 or 1-3 | 4-6 · exclude internal pairs or use centers with *",
            v_model=("cp_plot_molecules",),
            v_if="['RDF','Coordination','MSD','VACF','Green–Kubo'].includes(cp_plot_mode)",
            density="compact",
        )
        v.VCheckbox(
            label="Subtract mean motion of selection",
            v_model=("cp_plot_drift",),
            v_if="['MSD','VACF','Green–Kubo'].includes(cp_plot_mode)",
            density="compact",
        )
        v.VTextField(
            label="Optional MSD fit interval in fs · start end",
            v_model=("cp_plot_fit",),
            v_if="cp_plot_mode === 'MSD'",
            density="compact",
        )
        v.VSelect(
            label="Plane",
            items=("cp_plot_planes", ["XY", "XZ", "YZ"]),
            v_model=("cp_plot_plane",),
            v_if="['Force projection','Bead projection','Spin projection'].includes(cp_plot_mode)",
            density="compact",
        )
        v.VTextField(
            label="Bead index (1-based)",
            v_model=("cp_plot_bead",),
            v_if="cp_plot_mode === 'Bead projection'",
            type="number",
        )
        v.VBtn("Plot", size="small", click=ctrl.cp_plot_run)
        html.Img(
            src=("cp_plot_image",),
            v_if="cp_plot_image",
            alt="Trajectory analysis",
            style="width:100%;margin-top:8px",
        )
        html.Div("{{ cp_plot_message }}", classes="text-caption", style="white-space:pre-wrap")


def picture(title, body):
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 430 226"><rect width="430" height="226" rx="8" fill="#102636"/><g font-family="sans-serif" fill="#e1f4fa" font-size="12"><text x="12" y="21" font-weight="bold">{escape(title)}</text>{body}</g></svg>'
    return "data:image/svg+xml;base64," + b64encode(svg.encode()).decode()


def curve(x, y, title, cursor=None):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if not np.isfinite(y).any():
        raise ValueError("No matching values")
    lo, hi = np.nanmin(y), np.nanmax(y)
    px = 86 + 322 * (x - x.min()) / (np.ptp(x) or 1)
    py = 188 - 145 * (y - lo) / (hi - lo or 1)
    out = ""
    for v in (0, 0.5, 1):
        h = 188 - v * 145
        out += f'<path d="M86 {h}h322" stroke="#345366"/><text x="80" y="{h + 4}" text-anchor="end">{lo + (hi - lo) * v:.5g}</text>'
        out += f'<text x="{86 + 322 * v}" y="210" text-anchor="middle">{x.min() + v * np.ptp(x):.5g}</text>'
    path = ""
    for i, (a, b) in enumerate(zip(px, py)):
        if not np.isfinite(b):
            continue
        move = i == 0 or not np.isfinite(py[i - 1])
        path += f"{'M' if move else 'L'}{a:.2f} {b:.2f}"
        if move:
            out += f'<circle cx="{a}" cy="{b}" r="2" fill="#42ddc7"/>'
    if cursor is not None and 0 <= cursor < len(px):
        out += f'<path d="M{px[cursor]} 36v158" stroke="#ffb24c" stroke-dasharray="4 2"/>'
    return picture(title, out + f'<path d="{path}" stroke="#42ddc7" stroke-width="2" fill="none"/>')


def arrows(data, plane, frame, quantity="forces"):
    cols = ["XYZ".index(s) for s in plane]
    x = np.array(data["position_A"][0])[:, cols] * [1, -1]
    f = np.array(data["forces_Ha_bohr"][0])[:, cols] * [1, -1]
    scale = np.linalg.norm(f, axis=1).max()
    xy = (x - (x.max(axis=0) + x.min(axis=0)) / 2) * np.min(
        [310, 100] / np.maximum(np.ptp(x, axis=0), 1e-8)
    ) + [215, 124]
    out = '<defs><marker id="tip" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0 0L6 3L0 6Z" fill="#ffb24c"/></marker></defs>'
    for index, (a, b), (u, v) in zip(data["indices_1based"], xy, f * 37 / (scale or 1)):
        out += f'<circle r="4" cx="{a}" cy="{b}" fill="#42ddc7"/>'
        if len(x) < 50:
            out += f'<text x="{a + 5}" y="{b - 5}">{index}</text>'
        if abs(u) + abs(v) > 0.001:
            out += f'<path d="M{a} {b} l{u} {v}" stroke="#ffb24c" stroke-width="1.6" marker-end="url(#tip)"/>'
    return picture(
        f"Frame {frame + 1} · {plane} · {quantity}", out
    ), f"Longest projected force {scale:.5g} Ha/bohr · scaled per frame"


def spin_projection(reader, plane):
    from .observables import read

    moments = read(reader).get("site_moments_muB")
    if not moments:
        raise ValueError("Select a SIRIUS result with converged site moments")
    xyz = [a.position for a in reader.read_structure().atoms]
    m = np.asarray(moments, float)
    if m.shape != (len(xyz), 3) or not np.isfinite(m).all():
        raise ValueError("Moment count does not match the structure")
    image, _ = arrows(
        {"position_A": [xyz], "forces_Ha_bohr": [m], "indices_1based": range(1, len(xyz) + 1)},
        plane,
        0,
        quantity="site moments (μB)",
    )
    size = np.linalg.norm(m[:, ["XYZ".index(s) for s in plane]], axis=1).max()
    return image, f"Longest projected site moment {size:.5g} μB · scaled to this projection"


def bind(viewer):
    from . import host

    state = viewer.server.state
    for k, value in DEFAULTS.items():
        setattr(state, "cp_plot_" + k, value)
    session = {}

    @host.watch(viewer, "section_list", "selected_section")
    def reset(**kwargs):
        reader = getattr(viewer, "reader", None)
        if reader is session.get("reader") and reader is not None:
            return
        previous = session.get("reader")
        session.clear()
        state.cp_plot_frame_info = ""
        if hasattr(previous, "md_path"):
            state.cp_plot_stream = False
        state.cp_plot_image = state.cp_plot_message = ""
        state.cp_plot_choices = []
        state.cp_plot_datasets = []
        if reader and hasattr(reader, "manifest_json") and not hasattr(reader, "md_path"):
            from .results import quantities

            session["reader"] = reader
            try:
                session["datasets"] = quantities(reader)
                state.cp_plot_datasets = list(session["datasets"])
                if state.cp_plot_dataset not in state.cp_plot_datasets:
                    state.cp_plot_dataset = next(iter(session["datasets"]), "")
                if state.cp_plot_dataset and not reader.has_section("trajectory"):
                    state.cp_plot_mode = "Workflow results"
            except (TypeError, KeyError, AttributeError, ValueError, OSError) as exc:
                state.cp_plot_message = str(exc)
        if reader and getattr(reader, "has_section", lambda _: False)("trajectory"):
            try:
                if hasattr(reader, "md_path"):
                    session["reader"] = reader
                    state.cp_plot_stream = True
                    state.cp_plot_file = str(reader.md_path)
                    state.cp_plot_block = reader.md_block
                    for k in ("cell", "velocities", "forces"):
                        setattr(state, "cp_plot_" + k, reader.md_files.get(k) or "")
                    state.cp_plot_isolated = bool(reader.md_files.get("nonperiodic"))
                    state.cp_plot_frame_info = reader.frame_label(0)
                    return
                data = curves(reader)
                session.update(reader=reader, series=data)
                state.cp_plot_choices = list(data)
                if state.cp_plot_series not in data:
                    state.cp_plot_series = next(iter(data), "")
            except (TypeError, KeyError, AttributeError, ValueError, OSError) as exc:
                state.cp_plot_message = str(exc)

    def selection():
        path = Path(state.cp_plot_file or "")
        if (
            not path.is_absolute()
            or not path.is_file()
            or path.suffix.lower() not in (".qvf", ".xyz")
        ):
            raise ValueError("Select an existing QVF or CP2K XYZ file by absolute path")
        settings = {}
        if path.suffix.lower() == ".xyz":
            settings.update(
                nonperiodic=bool(state.cp_plot_isolated),
                cell=None if state.cp_plot_isolated else state.cp_plot_cell or None,
                velocities=state.cp_plot_velocities or None,
                forces=state.cp_plot_forces or None,
            )
        return path, settings

    stop = threading.Event()
    tasks = set()

    async def open_async():
        from vibeviewer.qvf import QVFError

        from .checkpoint import Cancelled
        from .playback import PlaybackReader

        loop = asyncio.get_running_loop()
        latest = ["Starting", ""]

        def progress(stage, done, total):
            if stage.startswith("Geometry and time series"):
                latest[1] = stage
                return not stop.is_set()
            latest[0] = f"{stage} · {done:,}" + (
                f" / {total:,} ({100 * done / total:.0f}%)" if total else ""
            )
            return not stop.is_set()

        def display():
            if state.cp_plot_busy:
                state.cp_plot_progress = latest[0]
                state.cp_plot_space = latest[1]
                state.flush()
                timer[0] = loop.call_later(0.15, display)

        timer = [None]
        try:
            path, settings = selection()
            display()
            reader = await asyncio.to_thread(
                PlaybackReader,
                path,
                block=int(state.cp_plot_block),
                persist=bool(state.cp_plot_persist),
                progress=progress,
                **settings,
            )
            try:
                if stop.is_set():
                    raise Cancelled("Paused. Select Open for playback to resume.")
                host.adopt(viewer, reader)
            except Exception:
                reader.close()
                raise
            reset()
            state.cp_plot_progress = latest[0] if reader.persistent else "Temporary playback"
        except (ValueError, OSError, TypeError, QVFError, RuntimeError) as exc:
            state.cp_plot_progress = str(exc)
        finally:
            if timer[0]:
                timer[0].cancel()
            state.cp_plot_busy = False
            state.cp_plot_space = latest[1]
            state.flush()

    def open_playback(**kwargs):
        if state.cp_plot_busy:
            return
        stop.clear()
        state.cp_plot_busy = True
        state.cp_plot_message = ""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(open_async())
        else:
            task = loop.create_task(open_async())
            tasks.add(task)
            task.add_done_callback(tasks.discard)

    def plot(**kwargs):
        state.cp_plot_image = ""
        try:
            reset()
            reader = session.get("reader")
            mode = state.cp_plot_mode
            if mode == "Workflow results":
                from .workflow_results import draw

                name = state.cp_plot_dataset
                if name not in session.get("datasets", {}):
                    raise ValueError("Open a QVF and choose a numerical quantity")
                state.cp_plot_image, state.cp_plot_message = draw(session["datasets"][name], name)
                return
            if mode in (
                "Optical spectrum",
                *response.MODES,
                *many_body.MODES,
                "NEGF transmission",
                "Active pair entropy",
                "Active covariance",
                "Active spin covariance",
            ):
                from .excitations import optical
                from .observables import read as records

                data = records(getattr(viewer, "reader", None))
                if mode in many_body.MODES:
                    x, y, label = many_body.plot(
                        data,
                        mode,
                        max(0, int(state.cp_plot_slot or 1) - 1),
                        int(state.trajectory_frame or 0),
                    )
                    state.cp_plot_image = curve(x, y, label)
                    state.cp_plot_message = label
                elif mode in response.MODES:
                    x, y, label = response.plot(
                        data, mode, max(0, int(state.cp_plot_slot or 1) - 1)
                    )
                    state.cp_plot_image = curve(x, y, label)
                    state.cp_plot_message = label + (
                        " · not converged" if data.get("mtlr_converged") is False else ""
                    )
                elif mode == "NEGF transmission":
                    if data.get("method") != "NEGF":
                        raise ValueError("Select a converged two-contact NEGF result")
                    channel = state.cp_plot_transport
                    trans, current = data["transmission_G0"], data["current_A"]
                    if channel != "Total":
                        if "spin_current_A" not in data:
                            raise ValueError("Select Total for spin-restricted data")
                        index = ["Alpha", "Beta"].index(channel)
                        trans = data["spin_transmission_G0"][index]
                        current = data["spin_current_A"][index]
                    state.cp_plot_image = curve(
                        data["grid_eV"], trans, "Transmission (G₀) · energy (eV)"
                    )
                    state.cp_plot_message = f"{channel} current {current:.6g} A"
                    if "contact_mu_Ha" in data:
                        state.cp_plot_message += " · μ (Ha) " + " / ".join(
                            f"{v:.7g}" for v in data["contact_mu_Ha"]
                        )
                elif mode == "Optical spectrum":
                    result = optical(
                        data,
                        float(state.cp_plot_fwhm),
                        state.cp_plot_shape,
                        state.cp_plot_polarization,
                    )
                    state.cp_plot_image = curve(
                        result["energy_eV"],
                        result["strength_per_eV"],
                        "Oscillator strength / eV · energy (eV)",
                    )
                    state.cp_plot_message = f"Sum of printed strengths · {result['sum_f']:.5g}"
                elif mode in ("Active covariance", "Active spin covariance"):
                    spin_cov = mode == "Active spin covariance"
                    matrix = data.get(
                        "slot_spin_covariance" if spin_cov else "occupation_covariance"
                    )
                    if not matrix:
                        raise ValueError(
                            "Select an unrestricted active-space result"
                            if spin_cov
                            else "Open an active-space result with occupation covariance"
                        )
                    if "step" in data:
                        matrix = matrix[int(state.trajectory_frame or 0)]
                    slot = int(state.cp_plot_slot)
                    if not matrix or not 1 <= slot <= len(matrix):
                        raise ValueError("Select a valid active slot for this frame")
                    state.cp_plot_image = curve(
                        np.arange(1, len(matrix) + 1),
                        matrix[slot - 1],
                        f"Cov(Sz{slot}, Szj) · matched slot j"
                        if spin_cov
                        else f"Cov(n{slot}, nj) · active orbital j",
                    )
                    state.cp_plot_message = (
                        "Spin covariance in matched alpha/beta slots"
                        if spin_cov
                        else "Occupation covariance in the active input basis"
                    )
                else:
                    y = data.get("pair_entropy_nats")
                    if not y:
                        raise ValueError("Open an embedded calculation with pair entropies")
                    if "step" in data:
                        y = y[int(state.trajectory_frame or 0)]
                    state.cp_plot_image = curve(
                        np.arange(1, len(y) + 1), y, "Entropy (nats) · active orbital pair"
                    )
                    state.cp_plot_message = "Input active slots · " + data.get(
                        "pair_basis", "see individual frames"
                    )
                return
            if mode == "Spin projection":
                state.cp_plot_image, state.cp_plot_message = spin_projection(
                    getattr(viewer, "reader", None), state.cp_plot_plane
                )
                return
            first = int(state.cp_plot_first) - 1
            streaming = state.cp_plot_stream
            if not streaming and hasattr(reader, "md_path"):
                raise ValueError("Enable streaming to analyse the original trajectory")
            if streaming:
                from .streaming import stream_md

                session.pop("follow", None)
                path, settings = selection()

                last = int(state.cp_plot_last) if state.cp_plot_last else None
                frame = (
                    int(state.trajectory_frame or 0)
                    if getattr(reader, "md_path", None) == path
                    else first
                )
                run = partial(
                    stream_md,
                    path,
                    block=int(state.cp_plot_block),
                    max_lag=int(state.cp_plot_lag or 64),
                    **settings,
                )
            else:
                if not reader:
                    raise ValueError("Open a QVF trajectory")
                n = (
                    reader.read_json_member("trajectory", "metadata").get("n_frames")
                    or reader.get_section("trajectory").members["coords"].shape[0]
                )
                last = int(state.cp_plot_last or n)
                if not 0 <= first < last <= n:
                    raise ValueError("Check first and last frame")
                frame = int(state.trajectory_frame or 0)
                session["follow"] = mode
                run = partial(analyze, reader)
            msg = ""
            if mode == "Distance free energy":
                lower, upper, bins = state.cp_plot_range.split()
                result = run(
                    kind="distance",
                    start=first,
                    stop=last,
                    atoms=list(map(int, state.cp_plot_pair_ids.split())),
                    interval=(float(lower), float(upper)),
                    bins=int(bins),
                    kelvin=float(state.cp_plot_kelvin),
                )
                state.cp_plot_image = curve(
                    result["distance_A"], result["free_energy_kJ_mol"], "ΔF (kJ/mol) · distance (Å)"
                )
                state.cp_plot_message = f"{sum(result['counts'])}/{result['frames']} samples · −RT ln P(r) · unbiased equilibrium only"
                return
            if mode == "History" and streaming:
                key = state.cp_plot_observable
                result = run("series", observable=key, start=first, stop=last)
                y = result["series"][key]
                image = curve(result["frames_1based"], y, key + " · frame")
                stats = result["statistics"][key]
                msg = f"Mean {stats['mean']:.6g} over {stats['count']} samples · {stats['missing']} missing · {len(y)} plot points"
            elif mode == "History":
                key = state.cp_plot_series
                y = session["series"][key][first:last]
                image = curve(np.arange(first + 1, last + 1), y, key + " · frame", frame - first)
                if (
                    "times" in reader.get_section("trajectory").members
                    and len(y) > 1
                    and None not in y
                ):
                    stats = statistics(y, auto=True)
                    msg = f"Mean {stats['mean']:.6g} ± {stats['standard_error']:.3g} (SE) · suggested start {first + 1 + stats['discard']} · effective n {stats['effective_samples']:.1f}"
                    if stats["limited_sampling"]:
                        msg += " · short series"
            elif mode == "Bead projection":
                from .observables import read

                if streaming:
                    if getattr(reader, "md_path", None) != path:
                        raise ValueError("Open the ring trajectory for playback first")
                    report = reader.pint
                    session["follow"] = mode
                else:
                    report = read(reader)
                idx = int(state.cp_plot_bead) - 1
                n = report.get("beads", 0)
                if report.get("representation") != "rings" or not 0 <= idx < n:
                    raise ValueError("Open the ring trajectory and select a valid bead")
                xyz = reader.read_trajectory("trajectory").coords[frame].reshape(n, -1, 3)
                disp = xyz[idx] - xyz.mean(axis=0)
                data = {
                    "position_A": [xyz[idx]],
                    "forces_Ha_bohr": [disp],
                    "indices_1based": list(range(1, len(disp) + 1)),
                }
                image, _ = arrows(
                    data, state.cp_plot_plane, frame, quantity="bead displacement (Å)"
                )
                msg = f"Bead {idx + 1}/{n} · displacement from centroid · max {np.linalg.norm(disp, axis=1).max():.5g} Å"
            elif mode == "Force projection":
                data = run("forces", state.cp_plot_element, start=frame, stop=frame + 1)
                image, msg = arrows(data, state.cp_plot_plane, frame)
            elif mode in ("RDF", "Coordination"):
                result = run(
                    "rdf",
                    state.cp_plot_element,
                    state.cp_plot_other,
                    first,
                    last,
                    molecules=state.cp_plot_molecules or "",
                )
                a, b = ("r_A", "g_r") if mode == "RDF" else ("outer_radius_A", "coordination")
                image = curve(result[a], result[b], mode + " · r (Å)")
            else:
                fit = (
                    list(map(float, state.cp_plot_fit.split()))
                    if mode == "MSD" and state.cp_plot_fit
                    else None
                )
                result = run(
                    "transport",
                    state.cp_plot_element,
                    start=first,
                    stop=last,
                    fit=fit,
                    molecules=state.cp_plot_molecules or "",
                    drift=bool(state.cp_plot_drift),
                )
                a, b = ("lag_fs", "msd_A2") if mode == "MSD" else ("vacf_lag_fs", "vacf_A2_fs2")
                if mode == "Green–Kubo":
                    if "D_vacf_m2_s" not in result:
                        raise ValueError("Use saved velocities with a fixed cell and 3D motion")
                    b = "D_vacf_m2_s"
                    msg = "Running 3D VACF integral · check stationarity and plateau before reporting D"
                image = curve(result[a], result[b], b + " · lag (fs)")
                if mode == "VACF":
                    msg = "Velocities · " + result["velocity_source"]
                if fit:
                    se = result["D_block_se_m2_s"]
                    uncertainty = (
                        "series too short for block SE"
                        if se is None
                        else f"block SE {se:.3g} m²/s ({len(result['D_block_values_m2_s'])} blocks)"
                    )
                    msg = f"3D slope estimate D = {result['D_3d_m2_s']:.5g} m²/s · {uncertainty} · R² {result['r_squared']:.4f}. Check diffusion and block independence."
            state.cp_plot_image = image
            state.cp_plot_message = msg
        except (TypeError, KeyError, ValueError, AttributeError, IndexError, OSError) as exc:
            state.cp_plot_message = str(exc)

    @host.watch(viewer, "trajectory_frame")
    def moved(**kwargs):
        if state.cp_plot_mode in (
            "Active pair entropy",
            "Active covariance",
            "Active spin covariance",
            *many_body.MODES[5:],
        ):
            plot()
            return
        reader = getattr(viewer, "reader", None)
        if hasattr(reader, "md_path"):
            index = int(state.trajectory_frame or 0)
            if 0 <= index < len(reader.arrays["coords"]):
                state.cp_plot_frame_info = reader.frame_label(index)
                if session.get("follow") == state.cp_plot_mode == "Bead projection":
                    plot()
            return
        if (
            not state.cp_plot_stream
            and session.get("follow") == state.cp_plot_mode
            and state.cp_plot_mode
            in (
                "Force projection",
                "Bead projection",
                "History",
                "Workflow results",
            )
        ):
            plot()

    viewer.ctrl.set("cp_plot_open")(open_playback)
    viewer.ctrl.set("cp_plot_pause")(stop.set)
    viewer.ctrl.set("cp_plot_run")(plot)
    reset()
