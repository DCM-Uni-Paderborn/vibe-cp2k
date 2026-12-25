"""Viewer controls for an existing local vq queue and CP2K wavefunctions."""

import asyncio
import base64

from . import live
from .embedding import orbital_table, result, suggest
from .runtime import Plan


def controls(v, html, ctrl):
    with html.Details(classes="mb-3"):
        html.Summary("CP2K results · current frame", style="cursor:pointer;font-weight:600")
        v.VBtn("Read results", size="small", click=ctrl.cp_inspect_results)
        html.Pre(
            "{{ cp_observables || 'Open a CP2K archive with analysis data.' }}",
            style="white-space:pre-wrap;overflow-wrap:anywhere;max-height:320px;overflow:auto;",
        )

    with html.Details(classes="mb-3"):
        html.Summary("Orbitals and active space", style="cursor:pointer;font-weight:600")
        html.Div(
            "Choose a restricted molecular QVF. Orbital indices refer to its SCF calculation. Recheck the basis and charge before submitting.",
            classes="text-caption",
        )
        v.VBtn("Read orbitals", click=ctrl.cp_read_mos, size="small")
        v.VSelect(
            label="MO · occupation · energy",
            v_model=("cp_mos", []),
            items=("cp_orbitals", []),
            multiple=True,
            chips=True,
            density="compact",
        )
        with html.Div(classes="d-flex flex-wrap ga-1"):
            v.VBtn("Use manual space", click=ctrl.cp_use_mos, size="small")
            v.VBtn("Suggest AVAS", click=ctrl.cp_suggest, size="small")
        html.Div("{{cp_space_message}}", classes="text-caption")
    with html.Details(classes="mb-3"):
        html.Summary("Live CP2K jobs and restarts", style="cursor:pointer;font-weight:600")
        v.VBtn("List local jobs", click=ctrl.cp_jobs_refresh, size="small")
        v.VSelect(
            v_model=("cp_job", ""), items=("cp_jobs", []), label="Local vq job", density="compact"
        )
        with html.Div(classes="d-flex flex-wrap ga-1"):
            v.VBtn("Refresh", click=ctrl.cp_refresh, size="small")
            v.VBtn("Watch", click=ctrl.cp_watch, size="small", disabled=("cp_watching",))
            v.VBtn("Stop watching", click=ctrl.cp_unwatch, size="small", disabled=("!cp_watching",))
        html.Pre("{{cp_log}}", style="font-size:11px;white-space:pre-wrap;overflow-wrap:anywhere")
        v.VSelect(
            v_model=("cp_file", ""),
            items=("cp_files", []),
            label="QVF, cube or XYZ",
            density="compact",
        )
        v.VBtn("Open result", click=ctrl.cp_open_result, size="small")
        v.VBtn("Latest geometry", click=ctrl.cp_geometry, size="small")
        html.Div(
            "A restart creates a separate job using the resources below. The original files stay in place.",
            classes="text-caption",
        )
        v.VTextField(
            label="Additional MD steps",
            type="number",
            min=1,
            v_model=("cp_more_steps", 10),
            density="compact",
        )
        v.VBtn("Submit MD restart", click=ctrl.cp_restart, size="small", disabled=("cp_resuming",))
        html.Div("{{cp_job_message}}", classes="text-caption")
        v.VSelect(
            label="Compare converged active-space jobs",
            v_model=("cp_comparison", []),
            items=("cp_jobs", []),
            multiple=True,
            density="compact",
        )
        v.VBtn("Compare solvers", click=ctrl.cp_compare, size="small")
        html.Pre(
            "{{cp_comparison_text}}",
            style="font-size:11px;white-space:pre-wrap;overflow-wrap:anywhere",
        )


def bind(viewer):
    from vibeviewer.vq_client import backend

    from .observables import bind as bind_results

    bind_results(viewer)

    state = viewer.server.state
    for key, value in {
        "cp_job": "",
        "cp_jobs": [],
        "cp_log": "",
        "cp_file": "",
        "cp_files": [],
        "cp_mos": [],
        "cp_orbitals": [],
        "cp_space_message": "",
        "cp_watching": False,
        "cp_resuming": False,
        "cp_more_steps": 10,
        "cp_job_message": "",
        "cp_comparison": [],
        "cp_comparison_text": "",
    }.items():
        setattr(state, key, value)
    session = {}
    tasks = set()

    def orbitals(action):
        try:
            r = viewer.reader
            if r.has_edit_overlay:
                raise ValueError("Choose unedited orbitals")
            ids = [s.id for s in r.sections if s.kind == "wavefunction.gto"]
            if not ids:
                raise ValueError("Open a restricted molecular GTO calculation")
            sid = state.selected_section if state.selected_section in ids else ids[0]
            rows, pop = orbital_table(r, sid)
            if action == "read":
                session["source"] = (r, sid)
                state.cp_orbitals = rows
                state.cp_mos = [i + 1 for i, f in enumerate(pop) if 1.0e-4 < f < 1.9999]
                state.cp_space_message = (
                    f"{len(rows)} orbitals. Fractionally occupied orbitals are preselected."
                )
                return
            if session.get("source") != (r, sid):
                raise ValueError("Read orbitals from the current structure first")
            chosen = sorted(set(map(int, state.cp_mos)))
            if not chosen or chosen[0] < 1 or chosen[-1] > len(rows):
                raise ValueError("Select orbitals first")
            if action == "avas":
                atoms, shells = suggest(r, sid, chosen)
                state.cpgen_as_selection = "AVAS"
                state.cpgen_as_atoms = atoms
                state.cpgen_as_shells = shells
                state.cp_space_message = f"Löwdin suggestion · atoms {atoms} · shells {shells}. Verify valence shells. CP2K performs the projection."
            else:
                wf = r.read_wavefunction_gto(sid)
                if wf.orbital_kind != "canonical" or any(
                    abs(x - round(x / 2) * 2) > 1e-5 for x in pop
                ):
                    raise ValueError("Use AVAS for natural or fractionally occupied orbitals")
                nel = round(sum(pop[i - 1] for i in chosen))
                if not 0 < nel < 2 * len(chosen):
                    raise ValueError("Select both occupied and empty orbitals")
                state.cpgen_as_selection = "Manual"
                state.cpgen_as_electrons = nel
                state.cpgen_as_indices = " ".join(map(str, chosen))
                state.cp_space_message = (
                    f"CAS({nel},{len(chosen)}) · review the regenerated HF reference"
                )
            if state.cpgen_active in (None, "Off"):
                state.cpgen_active = "vibe-qc FCI"
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, RuntimeError) as e:
            state.cp_space_message = str(e)

    def sync(queue, job):
        path, status = live.workspace(queue, job)
        return path, status, live.snapshot(path)

    async def perform(action):
        if action == "restart":
            if state.cp_resuming:
                return
            state.cp_resuming = True
        try:
            queue = backend()
            job = state.cp_job
            state.cp_job_message = ""
            if action == "list":
                rows = await asyncio.to_thread(queue.list_jobs)
                state.cp_jobs = [
                    {"title": f"{x.id} · {x.job_name} · {x.state}", "value": x.id}
                    for x in rows
                    if x.program == "cp2k"
                ]
                return
            if action == "compare":
                reports = []
                for jid in list(state.cp_comparison):
                    path, _ = await asyncio.to_thread(live.workspace, queue, jid)
                    reports.append(await asyncio.to_thread(result, path))
                state.cp_comparison_text = compare(reports)
                return
            if not job:
                raise ValueError("Select a CP2K job first")
            if action == "restart":
                plan = Plan(int(state.cp2k_mpi), int(state.cp2k_omp), int(state.cp2k_mem))
                new = await asyncio.to_thread(
                    live.restart, queue, job, plan, int(state.cp_more_steps)
                )
                state.cp_job_message = f"Restart submitted as {new}"
                state.cp_job = new
                return
            while state.cp_job == job:
                path, status, s = await asyncio.to_thread(sync, queue, job)
                if state.cp_job != job:
                    return
                state.cp_log = f"{job} · {status}\n" + live.display(s)
                state.cp_files = s["files"]
                if action == "open":
                    if state.cp_file not in s["files"]:
                        raise ValueError("Select a current result file")
                    state.open_path = str(path / state.cp_file)
                    viewer.files.open_path()
                elif action == "geometry":
                    xyz = live.newest(path, "*-pos-*.xyz")
                    if xyz is None:
                        raise ValueError("No XYZ trajectory yet")
                    frame = await asyncio.to_thread(live.last_xyz, xyz)
                    viewer.files.load_file_from_bytes(
                        base64.b64encode(frame).decode(), "snapshot.xyz"
                    )
                state.flush()
                if (
                    action != "watch"
                    or not state.cp_watching
                    or str(status).lower()
                    not in ("queued", "pending", "running", "starting", "submitted")
                ):
                    break
                await asyncio.sleep(3)
                if not state.cp_watching:
                    break
        except (ValueError, TypeError, RuntimeError, AttributeError, KeyError, OSError) as exc:
            state.cp_job_message = str(exc)
        finally:
            if action == "restart":
                state.cp_resuming = False
            if action == "watch":
                state.cp_watching = False
            state.flush()

    def run(action):
        if action == "watch":
            if state.cp_watching:
                return
            state.cp_watching = True
        if action == "stop":
            state.cp_watching = False
            task = session.get("watch")
            if task:
                task.cancel()
            return
        loop = asyncio.get_running_loop()
        task = loop.create_task(perform(action))
        tasks.add(task)
        if action == "watch":
            session["watch"] = task
        task.add_done_callback(tasks.discard)

    for name, key in {"read_mos": "read", "use_mos": "manual", "suggest": "avas"}.items():
        viewer.ctrl.set("cp_" + name)(lambda key=key: orbitals(key))
    for name, action in {
        "jobs_refresh": "list",
        "refresh": "refresh",
        "watch": "watch",
        "unwatch": "stop",
        "open_result": "open",
        "geometry": "geometry",
        "compare": "compare",
        "restart": "restart",
    }.items():
        viewer.ctrl.set("cp_" + name)(lambda key=action: run(key))


def compare(reports):
    if not reports or len({r["reference"] for r in reports}) != 1:
        raise ValueError("Choose solver jobs with matching input and orbital selection")
    ref = min(x["energy"] for x in reports)
    return "\n\n".join(
        f"{r['solver']} · {r['energy']:.12f} Ha\nΔ {1000 * (r['energy'] - ref):.6g} mHa · ⟨S²⟩ {r['spin2']:.3g}\nNO occupations "
        + " ".join(f"{v:.6f}" for v in r["occupations"])
        for r in reports
    )
