"""Use the active frame or edit overlay, sharing one set of fields across both dialogs."""

from contextlib import nullcontext
from itertools import groupby

from .fields import FIELDS, RUNS, installed_fields
from .generator import generate, integer


def current(viewer):
    from vibeviewer.engine_plugins import current as displayed_structure

    return displayed_structure(viewer)


def prepare_current(viewer):
    state = viewer.server.state
    values = {}
    for f in FIELDS:
        value = getattr(state, "cpgen_" + f["key"], None)
        if value is not None:
            values[f["key"]] = value
    return generate(
        current(viewer),
        values,
        charge=integer(state.calc_charge),
        mult=integer(state.calc_multiplicity),
        frozen=tuple(state.frozen_atoms or ()),
        ranks=state.cp2k_mpi,
        target=getattr(state, "cp2k_target", None) or "Local",
    )


def controls(v, html, ctrl):
    from . import job_panel

    job_panel.controls(v, html, ctrl)
    with html.Div(v_if=("cp2k_source === 'Current structure'",)):
        html.Div(
            "Uses the displayed structure or paused frame. Set a cell for periodic XYZ data without lattice vectors.",
            classes="text-caption mb-2",
        )
        with html.Div(classes="d-flex flex-wrap ga-1 mb-2"):
            for mode in ("Basic", "Advanced", "Expert", "Subsystems"):
                v.VBtn(
                    mode + " editor",
                    classes="cp-studio-launch",
                    size="small",
                    style="text-transform:none",
                )
            v.VBtn("Workflows", size="small", click=ctrl.cp_workflows)
        for title, items in groupby(installed_fields(), key=lambda f: f["group"]):
            fields = list(items)
            visible = " || ".join(
                dict.fromkeys("(" + show_when(f) + ")" for f in fields if f["when"])
            )
            with html.Details(classes="mb-3", v_if=(visible,)) if title else nullcontext():
                if title:
                    html.Summary(title, classes="mb-2", style="cursor:pointer;font-weight:600;")
                for field in fields:
                    form_field(v, html, ctrl, field)
        with html.Div(classes="d-flex flex-wrap ga-1"):
            v.VBtn("Check CP2K input", size="small", click=ctrl.cp_check_input)
            v.VBtn(
                "Edit as template",
                size="small",
                click=ctrl.cp_make_template,
                v_if=("cpgen_method !== 'Template'",),
            )
        html.Div(
            "{{ cp_check_result }}", classes="text-caption my-1", style="overflow-wrap:anywhere;"
        )


def show_when(field):
    return " && ".join(f"{items!r}.includes(cpgen_{k})" for k, items in field["when"].items())


def form_field(v, html, ctrl, field):
    name = "cpgen_" + field["key"]
    key = field["key"]
    if key == "boundary":
        html.Div(
            "Advanced selection from the local CP2K XML. Supply any required extra sections and check the preview.",
            v_if=(
                f"cpgen_method !== 'Template' && (!['Quickstep','FIST','QMMM','NNP','EIP'].includes(cpgen_method) || !{list(RUNS)!r}.includes(cpgen_run))",
            ),
            classes="text-caption mb-2",
        )
    if key == "xml_settings":
        xml_controls(v, html, ctrl)
    if key == "qm_atoms":
        with html.Div(v_if=(show_when(field),)):
            v.VBtn("List atoms from current frame", click=ctrl.cp_qm_list, size="small")
            v.VSelect(
                label="QM region",
                multiple=True,
                chips=True,
                items=("cp_qm_choices", []),
                v_model=("cp_qm_selection", []),
                density="compact",
            )
            v.VBtn("Apply selection", click=ctrl.cp_qm_apply, size="small")
    if key == "lj":
        with html.Div(v_if=(show_when(field),)):
            with html.Div(classes="d-flex ga-1"):
                for k, label, initial in (
                    ("el", "Element", "Ar"),
                    ("eps", "ε (K)", 119.8),
                    ("sig", "σ (Å)", 3.405),
                    ("q", "q (e)", 0),
                ):
                    v.VTextField(
                        label=label,
                        v_model=("cp_lj_" + k, initial),
                        density="compact",
                        type="text" if k == "el" else "number",
                        step="any",
                    )
            v.VBtn("Add or update atom type", click=ctrl.cp_lj_set, size="small")
            html.Div("{{ cp_lj_notice }}", classes="text-caption")
    if key == "electronic":
        for attr, label in [
            ("calc_charge", "Total charge"),
            ("calc_multiplicity", "Multiplicity"),
        ]:
            v.VTextField(v_model=(attr,), label=label, type="number", step=1, density="compact")
    condition = show_when(field)
    props = {
        "v_model": (name, field["default"]),
        "label": field["label"],
        "density": "compact",
        "hide_details": "auto",
        "classes": "mb-2",
    }
    if condition:
        props["v_if"] = (condition,)
    if field["options"]:
        choices = name + "_items"
        if key == "run":
            choices = "cpgen_method === 'EIP' ? cpgen_run_items.filter(x => !['ENERGY','ENERGY_FORCE'].includes(x)) : cpgen_run_items"
        if key == "scf":
            choices = "cpgen_scf_items.filter(x => (x !== 'LS_SCF' || cpgen_electronic === 'GPW') && (!cpgen_kmesh || !['OT','LS_SCF'].includes(x)))"
        v.VSelect(
            items=(choices, field["options"]) if choices == name + "_items" else (choices,), **props
        )
        if field.get("notes"):
            html.Div(
                "{{ " + name + "_notes[" + name + "] || '' }}",
                v_if=(condition or "true",),
                classes="text-caption mb-2",
            )
    elif field.get("suggestions"):
        v.VCombobox(items=(name + "_choices", field["suggestions"]), **props)
    elif field["kind"] == "area":
        v.VTextarea(rows=6 if key == "template" else 3, **props)
    elif field["kind"] == "number":
        v.VTextField(type="number", step="any", **props)
    else:
        v.VTextField(**props)


def xml_controls(v, html, ctrl):
    from .schema import catalog, topics

    with (
        v.VExpansionPanels(classes="my-2"),
        v.VExpansionPanel(title="CP2K keyword search · " + catalog()["revision"]),
        v.VExpansionPanelText(),
    ):
        v.VSelect(
            v_model=("cp_xml_topic", "GLOBAL"),
            items=("cp_xml_topics", topics()),
            label="Browse a section",
            density="compact",
            update_modelValue=(ctrl.cp_xml_browse, "[$event]"),
        )
        v.VTextField(
            v_model=("cp_xml_query", "REL_CUTOFF"),
            label="Keyword or section path",
            density="compact",
        )
        v.VBtn("Search XML", click=ctrl.cp_xml_search, size="small")
        html.Div("{{ cp_xml_count }}", classes="text-caption")
        with html.Div(v_if=("cp_xml_items.length > 0",)):
            v.VSelect(
                v_model=("cp_xml_choice", ""),
                items=("cp_xml_items", []),
                label="Matching path",
                density="compact",
                update_modelValue=(ctrl.cp_xml_pick, "[$event]"),
            )
            v.VBtn(
                "Open subsection",
                size="small",
                v_if=("cp_xml_choice.includes('&')",),
                click=(ctrl.cp_xml_browse, "[cp_xml_choice]"),
            )
            with html.Div(classes="d-flex"):
                v.VBtn(
                    "Previous",
                    click=ctrl.cp_xml_prev,
                    disabled=("cp_xml_offset < 1",),
                    size="small",
                )
                v.VBtn(
                    "Next",
                    click=ctrl.cp_xml_next,
                    disabled=("cp_xml_offset + cp_xml_items.length >= cp_xml_total",),
                    size="small",
                )
            html.Div(
                "{{ cp_xml_info }}",
                classes="text-caption mb-2",
                style="white-space:pre-wrap;overflow-wrap:anywhere;max-height:180px;overflow:auto;",
            )
            v.VTextField(
                v_model=("cp_xml_path", ""),
                label="Path · use KIND[O] or FORCE_EVAL@1",
                density="compact",
            )
            v.VCombobox(
                v_model=("cp_xml_value", ""),
                items=("cp_xml_options", []),
                label="Value or section argument",
                density="compact",
                clearable=True,
            )
            v.VBtn("Apply setting", click=ctrl.cp_xml_apply, size="small")
        html.Div("{{ cp_xml_feedback }}", classes="text-caption")


def bind(viewer):
    from . import job_panel

    job_panel.bind(viewer)

    def list_qm():
        state.cp_qm_selection = []
        state.cp_qm_choices = [
            f"{i} {atom.symbol}" for i, atom in enumerate(current(viewer).atoms, 1)
        ]

    def apply_qm():
        items = [f"{i} {atom.symbol}" for i, atom in enumerate(current(viewer).atoms, 1)]
        if state.cp_qm_choices != items:
            list_qm()
            state.cpgen_qm_atoms = ""
            return
        state.cpgen_qm_atoms = " ".join(row.split()[0] for row in state.cp_qm_selection)

    viewer.ctrl.set("cp_qm_list")(list_qm)
    viewer.ctrl.set("cp_qm_apply")(apply_qm)

    def update_lj():
        from .forcefield import lj_row

        try:
            row = lj_row(state.cp_lj_el, state.cp_lj_eps, state.cp_lj_sig, state.cp_lj_q)
            rows = [
                s
                for s in (state.cpgen_lj or "").splitlines()
                if s.strip() and s.split()[0] != state.cp_lj_el
            ]
            state.cpgen_lj = "\n".join(rows + [row])
            state.cp_lj_notice = "Pairs use Lorentz–Berthelot mixing."
        except (ValueError, TypeError) as exc:
            state.cp_lj_notice = str(exc)

    viewer.ctrl.set("cp_lj_set")(update_lj)
    viewer.server.state.cp_lj_notice = ""
    from . import schema
    from .edit import make_template
    from .runtime import check_text

    state = viewer.server.state
    for key, value in {
        "cp_xml_offset": 0,
        "cp_xml_total": 0,
        "cp_xml_items": [],
        "cp_xml_count": "",
        "cp_xml_info": "",
        "cp_xml_feedback": "",
        "cp_check_result": "",
    }.items():
        setattr(state, key, value)

    from .editor import request

    for field in installed_fields():
        if field["key"] in ("run", "scf"):
            setattr(state, "cpgen_" + field["key"] + "_items", field["options"])
        if field.get("notes"):
            setattr(state, "cpgen_" + field["key"] + "_notes", field["notes"])

    @state.change("cpgen_method", "cpgen_electronic", "cpgen_kmesh")
    def compatible(**_):
        if state.cpgen_method == "EIP" and state.cpgen_run in ("ENERGY", "ENERGY_FORCE"):
            state.cpgen_run = "MD"
        if (state.cpgen_scf == "LS_SCF" and state.cpgen_electronic != "GPW") or (
            state.cpgen_kmesh and state.cpgen_scf in ("LS_SCF", "OT")
        ):
            state.cpgen_scf = "Auto"

    @viewer.ctrl.set("cp_workflows")
    def workflows():
        from .workflows import desktop, snapshot

        try:
            values = {f["key"]: getattr(state, "cpgen_" + f["key"], f["default"]) for f in FIELDS}
            ctx = snapshot(
                current(viewer),
                values,
                integer(state.calc_charge),
                integer(state.calc_multiplicity),
                state.cp2k_mpi,
                state.cp2k_omp,
                tuple(state.frozen_atoms or ()),
            )
            path = getattr(viewer.reader, "path", None)
            if path and str(path).lower().endswith(".qvf") and not viewer.reader.has_edit_overlay:
                ctx["qvf"] = str(path)
            state.cp_check_result = desktop(ctx)["message"]
        except (ValueError, TypeError, RuntimeError, OSError) as exc:
            state.cp_check_result = str(exc)

    @viewer.ctrl.trigger("cp_studio")
    def studio(data):
        if data.get("action") in ("regions", "apply_regions"):
            from .regions import edit

            try:
                values = {
                    f["key"]: getattr(state, "cpgen_" + f["key"], f["default"]) for f in FIELDS
                }
                reply = edit(
                    data,
                    current(viewer),
                    values,
                    integer(state.calc_charge),
                    integer(state.calc_multiplicity),
                    integer(state.cp2k_mpi),
                    tuple(state.frozen_atoms or ()),
                )
                if data["action"] == "apply_regions":
                    for key, value in reply["values"].items():
                        setattr(state, "cpgen_" + key, value)
                    state.calc_writer_preview = ""
                    state.cp_check_result = reply["message"]
                return reply
            except (TypeError, ValueError, RuntimeError, OSError, KeyError) as exc:
                return {"error": str(exc)}
        if data.get("action") not in ("current", "save"):
            return request(data)
        try:
            bundle = prepare_current(viewer)
            text = bundle.files[bundle.primary]
            if data["action"] == "current":
                return {
                    "text": text,
                    "resources": {
                        "ranks": int(state.cp2k_mpi),
                        "threads": int(state.cp2k_omp),
                        "memory": int(state.cp2k_mem),
                        "minutes": int(state.calc_orca_wall_minutes or 60),
                        "perCpu": False,
                    },
                    "values": {
                        f["key"]: getattr(state, "cpgen_" + f["key"], f["default"]) for f in FIELDS
                    },
                }
            if data["original"] != text:
                raise ValueError("The current input changed. Reopen the editor before applying.")
            if state.frozen_atoms and data["values"].get("method") == "Template":
                raise ValueError("Use the existing constraints in the form or export the input.")
            if res := data.get("resources"):
                from .runtime import Plan

                plan = Plan(*(int(res[k]) for k in ("ranks", "threads", "memory", "minutes")))
                target = getattr(state, "cp2k_target", None) or "Local"
                from .targets import validate

                validate(target, plan, integer(getattr(state, "cpgen_nodes", None) or 1))
                state.cp2k_mpi = plan.ranks
                state.cp2k_omp = plan.threads
                state.cp2k_mem = plan.mem_mb
                state.calc_orca_wall_minutes = plan.minutes
            for key, value in data["values"].items():
                if key in {f["key"] for f in FIELDS}:
                    setattr(state, "cpgen_" + key, value)
            state.calc_writer_preview = ""
            state.cp_check_result = data["message"]
            return {"saved": True}
        except (ValueError, TypeError, OSError) as exc:
            return {"error": str(exc)}

    def select(path):
        record = schema.details(path)
        state.cp_xml_path = path
        state.cp_xml_choice = path
        state.cp_xml_options = list(record["options"])
        existing = next(
            (
                v.strip()
                for k, _, v in (
                    line.partition("=") for line in (state.cpgen_xml_settings or "").splitlines()
                )
                if k.strip().upper() == path
            ),
            "",
        )
        state.cp_xml_value = existing
        state.cp_xml_info = schema.summary(record)
        state.cp_xml_feedback = ""

    def find(offset=0):
        response = schema.search(state.cp_xml_query or "", offset)
        paths = [x["path"] for x in response["items"]]
        state.cp_xml_items = paths
        state.cp_xml_total = response["total"]
        state.cp_xml_offset = offset
        state.cp_xml_count = (
            f"{offset + 1}–{offset + len(paths)} of {response['total']}" if paths else "No matches"
        )
        if paths:
            select(paths[0])

    def browse(path):
        state.cp_xml_query = path.replace("&", "") + "/*"
        find()

    def insert():
        try:
            state.cpgen_xml_settings = schema.upsert(
                state.cpgen_xml_settings or "", state.cp_xml_path or "", state.cp_xml_value or ""
            )
            state.cp_xml_feedback = "Applied. Refresh the preview to verify the result."
            state.calc_writer_preview = ""
            state.cp_check_result = ""
        except ValueError as exc:
            state.cp_xml_feedback = str(exc)

    def inspect(as_template=False):
        try:
            bundle = prepare_current(viewer)
            text = bundle.files[bundle.primary]
            if as_template:
                if state.frozen_atoms:
                    raise ValueError("Unfreeze the selection before editing a template")
                state.cpgen_template = make_template(text)
                state.cpgen_method = "Template"
                state.cpgen_xml_settings = ""
                state.cp_check_result = (
                    "Editable template created. Cell and coordinates follow the current structure."
                )
            else:
                state.calc_writer_preview = text
                state.cp_check_result = check_text(text)
        except (ValueError, TypeError, OSError) as exc:
            state.cp_check_result = str(exc)

    for name, handler in {
        "cp_xml_search": find,
        "cp_xml_browse": browse,
        "cp_xml_prev": lambda: find(max(0, state.cp_xml_offset - 35)),
        "cp_xml_next": lambda: find(state.cp_xml_offset + 35),
        "cp_xml_pick": select,
        "cp_xml_apply": insert,
        "cp_check_input": inspect,
        "cp_make_template": lambda: inspect(True),
    }.items():
        viewer.ctrl.set(name)(handler)
