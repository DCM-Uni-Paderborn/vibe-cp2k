// SPDX-License-Identifier: MPL-2.0
// CP2K input panel for Sketcher. Adapted from vibesketcher web/src/inputs.ts (MPL-2.0).
let active;
function session(id) {
    if (active?.id === id) return active;
    active = {
        id, skipped: [], target: "species",
        ranks: 1, threads: 4, minutes: 60, memory: 1000, solid: "",
        execution: "Local", folder: "", maxCpus: 8, maxMemory: 20480,
        values: {},
    };
    return active;
}
function jobSpec(cp2k) {
    const values = cp2k.values;
    const tasks = { ENERGY: "sp", ENERGY_FORCE: "energy_force",
        GEO_OPT: "opt", CELL_OPT: "cell_opt", MD: "md", PINT: "pint", VIBRATIONAL_ANALYSIS: "freq" };
    const gpw = values.method === "Quickstep" && values.electronic === "GPW" && values.xc !== "Custom XC";
    const method = values.method === "Quickstep" ? String(values.electronic ?? "GPW").split(" ")[0] : values.method;
    return {
        task: values.method === "Template" ? "external" : tasks[String(values.run)] ?? "external",
        method: String(gpw ? values.xc : method ?? "Quickstep"),
        ...(gpw ? { basis: String(values.basis) } : {}),
        engine_settings: { cp2k: { ...values, mpi: cp2k.ranks,
            ...(cp2k.execution === "Local" ? {} : {execution:cp2k.execution}) } },
        resources: { nprocs: cp2k.ranks * cp2k.threads, maxcore_mb: cp2k.memory },
    };
}
export function mount(context) {
    const { state, settled, commit, names, queue, labelled, select, numberInput, notify, download, json, writeInputs, submitJobs, embedDocument, Refused } = context;
    const current = state();
    const cp2k = session(current.id);
    const selection = context.selection;
    const settings = { program: "cp2k", skipped: [...(selection?.skipped ?? cp2k.skipped)] };
    const specification = () => jobSpec(cp2k);
    let profiles = {};
    function remoteResources(cores) {
        const profile = profiles[cp2k.execution];
        const nodes = Number(cp2k.values.nodes || 1);
        const memory = cores * cp2k.memory;
        return profile && Number.isInteger(nodes) && nodes > 0 && cp2k.ranks % nodes === 0 &&
            cores / nodes <= (profile.cpus_per_node ?? Infinity) &&
            memory <= (profile.max_memory_mb ?? Infinity) && memory >= (profile.min_memory_mb ?? 1) &&
            cp2k.minutes <= (profile.max_minutes ?? Infinity);
    }
    function shareSelection() {
        cp2k.skipped = [...settings.skipped];
        selection?.update([...settings.skipped], cp2k.target);
    }
    const periodicCP2K = (id, request) => json("api/documents/" + encodeURIComponent(id) + "/cp2k-periodic", { method: "POST", body: JSON.stringify(request) });
    const cp2kInputs = () => json("api/cp2k-inputs");
    const submitNative = (request) => json("api/cp2k-inputs", { method: "POST", body: JSON.stringify(request) });
    const cpKeywords = (query, offset) => json("api/cp2k-keywords?query=" + encodeURIComponent(query) + "&offset=" + offset);
    const cpTools = (action, text, path = "", value = "") => json("api/cp2k-tools", { method: "POST", body: JSON.stringify({ action, text, path, value }) });
    const cpEditorRequest = (data) => json("api/cp2k-editor", { method: "POST", body: JSON.stringify(data) });
    function xmlSearch(revision, topics, refresh) {
        const panel = document.createElement("details");
        const title = document.createElement("summary");
        title.textContent = "CP2K keyword search · " + revision;
        title.style.cssText = "font-weight:600;cursor:pointer;margin:8px 0";
        const query = document.createElement("input");
        query.value = "REL_CUTOFF";
        const status = document.createElement("p");
        status.className = "muted";
        const results = document.createElement("select");
        results.setAttribute("aria-label", "Matching path");
        const help = document.createElement("p");
        help.style.cssText = "max-height:160px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere";
        const path = document.createElement("input");
        const value = document.createElement("input");
        const options = document.createElement("datalist");
        options.id = "cp2k-allowed-values";
        value.setAttribute("list", options.id);
        for (const input of [query, results, path, value])
            input.style.cssText = "width:100%;min-width:0;box-sizing:border-box";
        let items = [];
        let page = 0;
        let requestID = 0;
        function show() {
            const item = items[results.selectedIndex];
            path.value = item?.path ?? "";
            help.textContent = item?.help ?? "";
            value.disabled = item?.kind === "section";
            value.value = String(cp2k.values.xml_settings ?? "").split("\n")
                .find((line) => line.startsWith(path.value + " = "))?.slice(path.value.length + 3) ?? "";
            value.placeholder = item?.default ?? "";
            options.replaceChildren(...Object.keys(item?.options ?? {}).map((name) => new Option(name, name)));
            apply.disabled = !item;
            enter.hidden = !path.value.includes("&");
        }
        function button(label, click) {
            const element = document.createElement("button");
            element.type = "button";
            element.className = "inline-action";
            element.textContent = label;
            element.onclick = () => void click().catch((error) => {
                status.textContent = error instanceof Refused ? error.reasons.join("; ") : String(error);
            });
            return element;
        }
        async function search(offset) {
            const id = ++requestID;
            const result = await cpKeywords(query.value, offset);
            if (id !== requestID)
                return;
            page = offset;
            items = result.items;
            results.replaceChildren(...items.map((item) => new Option(item.path, item.path)));
            prev.disabled = page === 0;
            next.disabled = page + items.length >= result.total;
            status.textContent = items.length ? (page + 1) + "–" + (page + items.length) + " of " + result.total : "No matches";
            show();
        }
        const go = button("Search XML", () => search(0));
        const browse = (section) => {
            query.value = section.replace("&", "") + "/*";
            go.click();
        };
        const topic = select([["", "Select section…"], ...topics.map((item) => [item, item])], "", (name) => {
            if (name)
                browse(name);
        });
        topic.style.cssText = "width:100%;min-width:0";
        const enter = button("Open subsection", async () => browse(path.value));
        enter.hidden = true;
        const prev = button("Previous", () => search(Math.max(0, page - 35)));
        const next = button("Next", () => search(page + 35));
        const apply = button("Apply setting", async () => {
            const update = await cpTools("apply", String(cp2k.values.xml_settings ?? ""), path.value, value.value);
            cp2k.values.xml_settings = update.text;
            const target = document.querySelector("#cp2k-xml_settings");
            if (target)
                target.value = update.text;
            status.textContent = "Setting applied. Refresh the preview to verify the result.";
            refresh();
        });
        prev.disabled = next.disabled = apply.disabled = true;
        results.onchange = show;
        query.onkeydown = (event) => {
            if (event.key === "Enter") {
                event.preventDefault();
                go.click();
            }
        };
        panel.append(title, labelled("Browse a section", topic), labelled("Search", query), go, prev, next, status, results, enter, help, labelled("Path", path), labelled("Value", value), options, apply);
        panel.ontoggle = () => { if (panel.open && !items.length)
            go.click(); };
        return panel;
    }
    function showInput(text, singleInput) {
        const box = document.createElement("dialog");
        box.style.cssText = "width:min(760px,85vw);max-height:80vh;border-radius:8px;padding:18px";
        const close = document.createElement("button");
        close.type = "button";
        close.textContent = "Close preview";
        close.onclick = () => box.close();
        box.onclose = () => box.remove();
        const pre = document.createElement("pre");
        pre.style.cssText = "overflow:auto;max-height:67vh;font-size:13px";
        pre.textContent = text;
        box.append(close);
        if (singleInput) {
            const message = document.createElement("p");
            message.style.whiteSpace = "pre-wrap";
            for (const action of ["check", "template"]) {
                if (action === "template" && cp2k.values.method === "Template")
                    continue;
                const button = document.createElement("button");
                button.type = "button";
                button.textContent = action === "check" ? "Check CP2K input" : "Edit as template";
                button.onclick = async () => {
                    button.disabled = true;
                    try {
                        const result = await cpTools(action, singleInput);
                        if (action === "check")
                            message.textContent = result.text;
                        else {
                            for (const [key, val] of [["template", result.text], ["xml_settings", ""], ["method", "Template"]]) {
                                cp2k.values[key] = val;
                                const editor = document.querySelector("#cp2k-" + key);
                                if (editor)
                                    editor.value = val;
                            }
                            document.querySelector("#cp2k-method")?.dispatchEvent(new Event("change"));
                            box.close();
                        }
                    }
                    catch (error) {
                        message.textContent = error instanceof Refused ? error.reasons.join("; ") : String(error);
                    }
                    finally {
                        button.disabled = false;
                    }
                };
                box.append(button);
            }
            box.append(message);
        }
        box.append(pre);
        document.body.append(box);
        box.showModal();
    }
    async function openStudio(text, mode, region) {
        const local = window;
        if (!local.cp2kStudio) {
            await new Promise((resolve, reject) => {
                const library = document.createElement("script");
                library.src = "api/cp2k-editor.js";
                library.onload = () => resolve();
                library.onerror = () => reject(new Error("Cannot load the local CP2K editor"));
                document.head.append(library);
            });
        }
        if (!local.cp2kStudio)
            throw new Error("Cannot initialize the CP2K editor");
        const { ranks, threads, memory, minutes } = cp2k;
        if (region) {
            return local.cp2kRegions(async (data) => {
                const result = await cpEditorRequest({ ...region, ...data, values: { ...cp2k.values }, ranks: cp2k.ranks });
                if (data.action === "apply_regions" && !result.error) {
                    for (const [key,val] of Object.entries(result.values)) {
                        cp2k.values[key] = val;
                        const field = document.querySelector("#cp2k-" + key);
                        if (field) field.value = String(val);
                    }
                    document.querySelector("#cp2k-method")?.dispatchEvent(new Event("change"));
                    notify(result.message);
                }
                return result;
            });
        }
        await local.cp2kStudio.open({ text, mode, resources: { ranks, threads, memory, minutes, perCpu: true }, request: cpEditorRequest, values: { ...cp2k.values }, save: (result) => {
                for (const key of ["ranks", "threads", "memory", "minutes"]) {
                    cp2k[key] = result.resources[key];
                    const input = document.querySelector(`[data-cp2k-resource="${key}"]`);
                    if (input)
                        input.value = String(cp2k[key]);
                }
                for (const [key, val] of Object.entries(result.values)) {
                    cp2k.values[key] = val;
                    const field = document.querySelector("#cp2k-" + key);
                    if (field)
                        field.value = String(val);
                }
                document.querySelector("#cp2k-method")?.dispatchEvent(new Event("change"));
                notify(result.message);
            } });
    }
    async function write(settled, change, previewOnly = false, mode) {
        const spec = specification();
        try {
            let current = await settled();
            if (mode === "Subsystems" || mode === "Workflows") {
                const selected = current.document.species.filter(s => !settings.skipped.includes(s.id));
                if (!cp2k.solid && selected.length !== 1) throw Error("Select exactly one molecule or crystal");
                if (!cp2k.solid && !selected[0].conformers?.length) {
                    const prior = current;
                    current = await change(() => embedDocument(prior.id, prior.revision, {species: [selected[0].id]}));
                }
                const source = {identifier:current.id, document_revision:current.revision, solid:cp2k.solid, species:selected[0]?.id};
                if (mode === "Workflows") {
                    const reply = await cpEditorRequest({action:"workflows", ...source, values: {...cp2k.values}, ranks:cp2k.ranks, threads:cp2k.threads});
                    if (reply.error) throw Error(reply.error);
                    note.textContent = reply.message;
                    return;
                }
                return await openStudio("", mode, source);
            }
            if (settings.program === "cp2k" && cp2k.solid) {
                const result = await periodicCP2K(current.id, { revision: current.revision, structure: cp2k.solid,
                    spec, minutes: cp2k.minutes, submit: false });
                if (!result.text)
                    throw new Error("Missing periodic input");
                if (mode)
                    await openStudio(result.text, mode);
                else if (previewOnly)
                    showInput(result.text, result.text);
                else
                    download(new Blob([result.text], { type: "text/plain" }), "calculation.inp");
                return;
            }
            const species = current.document.species.map((s) => s.id).filter((id) => !settings.skipped.includes(id));
            if (!species.length) {
                notify("Choose at least one species.", "error");
                return;
            }
            const missing = species.filter((id) => !current.document.species.find((s) => s.id === id)?.conformers?.length);
            if (missing.length) {
                const now = current;
                current = await change(() => embedDocument(now.id, now.revision, { species: missing }));
            }
            const written = await writeInputs(current.id, { program: settings.program, spec, species, format: "json" });
            const refused = Object.entries(written.refused).map(([id, reasons]) => `${id}: ${reasons.join("; ")}`);
            if (mode) {
                if (refused.length || written.files.length !== 1 || !written.files[0]) {
                    throw new Error(refused.join(" · ") || "Select exactly one species to edit its input");
                }
                await openStudio(written.files[0].content, mode);
                return;
            }
            if (previewOnly) {
                showInput([...refused, ...written.files.map((file) => "# " + file.name + "\n" + file.content)].join("\n\n"), written.files.length === 1 && !refused.length ? written.files[0]?.content : undefined);
                return;
            }
            if (written.files.length === 1) {
                const [file] = written.files;
                if (file)
                    download(new Blob([file.content], { type: file.media_type }), file.name);
            }
            else {
                const archive = await writeInputs(current.id, { program: settings.program, spec, species, format: "zip" });
                download(archive.blob, `${current.id}-${settings.program}-inputs.zip`);
            }
            if (refused.length)
                notify(`Written for ${written.files.length}; refused: ${refused.join(" | ")}`, "error");
            else
                notify(`Wrote ${written.files.length} input${written.files.length === 1 ? "" : "s"} for ${"CP2K"}.`);
        }
        catch (error) {
            notify(`Inputs: ${error instanceof Refused ? error.reasons.join("; ") : String(error)}`, "error");
        }
    }
    async function submit(settled, change, target) {
        try {
            // Pending drawing edits go first, so the submission carries their revision (#269).
            const spec = specification();
            const {ranks, minutes} = cp2k;
            const current = await settled();
            const species = current.document.species.map((s) => s.id).filter((id) => !settings.skipped.includes(id));
            if (target === "species" && !species.length) {
                notify("Choose at least one species.", "error");
                return;
            }
            const answer = await change(() => submitJobs(current.id, current.revision, {
                program: settings.program,
                spec, mpi_ranks: ranks, wall_minutes: minutes,
                ...(target === "species" ? { species } : { reactions: target === "scheme" ? [] : [target.slice(9)] }),
            }));
            const refused = Object.entries(answer.refused).map(([id, reasons]) => `${id}: ${reasons.join("; ")}`);
            const sent = `Submitted ${answer.submitted.length} to vibe-scheduler${answer.group ? ` as group ${answer.group}` : ""}`;
            if (refused.length)
                notify(`${sent}; refused: ${refused.join(" | ")}`, "error");
            else
                notify(`${sent}.`);
        }
        catch (error) {
            notify(`vibe-scheduler: ${error instanceof Refused ? error.reasons.join("; ") : String(error)}`, "error");
        }
    }
    let previewTimer;
    let previewKey = "";
    let previewText = "";
    let previewRun = 0;
    /**
     * Ask the writer about the form's specification for the checked species that
     * already have a 3D structure, and show its refusals under the form. Nothing is
     * downloaded; a species without a structure is embedded only by Write inputs.
     */
    function schedulePreview(state, output) {
        window.clearTimeout(previewTimer);
        previewTimer = window.setTimeout(() => void preview(state, output), 250);
    }
    async function preview(state, output) {
        const current = state();
        const species = current.document.species
            .filter((s) => !settings.skipped.includes(s.id) && s.conformers?.length)
            .map((s) => s.id);
        const spec = specification();
        const key = JSON.stringify([current.id, current.revision, settings.program, spec, species]);
        if (key === previewKey) {
            output.textContent = previewText;
            return;
        }
        const run = (previewRun += 1);
        let text = "";
        if (species.length) {
            try {
                const written = await writeInputs(current.id, { program: settings.program, spec, species, format: "json" });
                const reasons = Object.entries(written.refused).flatMap(([id, why]) => why.map((reason) => `${id}: ${reason}`));
                text = reasons.length ? `Refused: ${reasons.join("; ")}` : "";
            }
            catch (error) {
                text = error instanceof Refused ? `Refused: ${error.reasons.join("; ")}` : "";
            }
        }
        if (run !== previewRun)
            return; // a newer request is on its way
        previewKey = key;
        previewText = text;
        output.textContent = text;
    }
    const solids = current.document.periodic_structures ?? [];
    if (!solids.some((s) => s.id === cp2k.solid))
        cp2k.solid = current.document.species.length ? "" : solids[0]?.id ?? "";
    const targets = [["species", "Compute selected species"]];
    if (current.document.reactions.length) {
        targets.push(["scheme", "Compute the scheme"]);
        for (const reaction of current.document.reactions) {
            targets.push([`reaction:${reaction.id}`, `Compute this reaction: ${reaction.id}`]);
        }
    }
    const target = selection?.target ?? cp2k.target;
    cp2k.target = targets.some(([value]) => value === target) ? target : "species";
    const form = document.createElement("article");
    form.className = "species inputs-form";
    const refreshSubmit = () => {
        const run = form.querySelector("#submit-jobs");
        if (!run || !queue)
            return;
        const cores = cp2k.ranks * cp2k.threads;
        const valid = settings.program !== "cp2k" || ((Boolean(cp2k.folder) || Boolean(cp2k.values.method)) &&
            [cp2k.ranks, cp2k.threads, cp2k.memory, cp2k.minutes].every((n) => Number.isInteger(n) && n > 0) &&
            (cp2k.execution === "Local" ? cores <= cp2k.maxCpus && cores * cp2k.memory <= cp2k.maxMemory
            : remoteResources(cores)));
        const ready = valid && queue.daemon && queue.programs.includes(settings.program);
        run.disabled = !ready;
        run.title = !valid ? "Check CPU, memory and replica settings" : ready
            ? (settings.program === "cp2k" && cp2k.folder
                ? "Run this input folder once. View results in the vq Job Manager."
                : "Write the inputs and run them through vibe-scheduler; the runs are kept in the document")
            : (queue.message ?? `vibe-scheduler cannot run ${settings.program} here: register it in vibe-scheduler's config.toml`);
    };
    const refusals = document.createElement("p");
    refusals.className = "inputs-refusals";
    refusals.id = "inputs-refusals";
    refusals.setAttribute("role", "status");
    const parallel = document.createElement("p");
    parallel.className = "muted";
    const cpRows = [];
    const perStructure = [];
    const nativeNote = document.createElement("p");
    nativeNote.className = "muted";
    const cpInput = select([["", "Current structure"]], "", (value) => {
        cp2k.folder = value;
        update();
    });
    const generated = document.createElement("div");
    const controls = [];
    const sections = new Map();
    const inspect = document.createElement("button");
    inspect.type = "button";
    inspect.className = "inline-action write-inputs";
    inspect.textContent = "Preview CP2K input";
    inspect.onclick = () => void write(settled, commit, true);
    const update = () => {
        const isCP2K = settings.program === "cp2k";
        for (const row of cpRows)
            row.style.display = isCP2K ? "" : "none";
        sourceRow.style.display = isCP2K && cpInput.options.length > 1 ? "" : "none";
        const native = isCP2K && Boolean(cp2k.folder);
        const periodic = isCP2K && Boolean(cp2k.solid);
        for (const row of perStructure)
            row.style.display = native || periodic ? "none" : "";
        generated.style.display = inspect.style.display = isCP2K && !native ? "" : "none";
        button.style.display = native ? "none" : "";
        button.disabled = inspect.disabled = isCP2K && !controls.length;
        for (const [field, row] of controls) {
            if (field.key === "run" || field.key === "scf") {
                const dropdown = row.querySelector("select");
                if (dropdown) {
                    for (const option of Array.from(dropdown.options)) {
                        const invalid = field.key === "run" ? cp2k.values.method === "EIP" && ["ENERGY", "ENERGY_FORCE"].includes(option.value)
                            : (option.value === "LS_SCF" && cp2k.values.electronic !== "GPW") || (Boolean(cp2k.values.kmesh) && ["OT", "LS_SCF"].includes(option.value));
                        option.hidden = option.disabled = invalid;
                    }
                    if (dropdown.selectedOptions[0]?.disabled)
                        dropdown.value = String(cp2k.values[field.key] = field.key === "run" ? "MD" : "Auto");
                }
            }
            const show = Object.entries(field.when).every(([key, options]) => options.includes(String(cp2k.values[key])));
            row.style.display = show ? "" : "none";
            const tip = row.querySelector(".cp-help");
            if (tip)
                tip.textContent = field.notes?.[String(cp2k.values[field.key])] ?? "";
        }
        for (const [title, section] of sections) {
            section.hidden = !controls.some(([field, row]) => field.group === title && row.style.display !== "none");
        }
        const advanced = cp2k.values.method !== "Template" && specification().task === "external";
        note.textContent = (cp2k.solid ? "Uses the selected cell and fractional sites. Open results in vq Job Manager."
            : "Uses the first 3D conformer of each selected species. Missing 3D coordinates will be generated.") +
            (advanced || !["Quickstep", "FIST", "QMMM", "NNP", "EIP", "Template"].includes(String(cp2k.values.method))
                ? " Supply required native settings for additional XML choices." : "");
        const count = cp2k.ranks * cp2k.threads;
        if (![cp2k.ranks, cp2k.threads, cp2k.memory, cp2k.minutes].every((n) => Number.isInteger(n) && n > 0)) {
            parallel.textContent = "Enter positive integers for ranks, threads, memory and wall time.";
        }
        else {
            parallel.textContent = count + (count === 1 ? " CPU · " : " CPUs · ") + count * cp2k.memory +
                " MB per job";
            if (cp2k.execution !== "Local")
                parallel.textContent += " · " + cp2k.execution + " · automatic Viewer import";
            else if (count > cp2k.maxCpus || count * cp2k.memory > cp2k.maxMemory)
                parallel.textContent += " · exceeds local vq limit";
        }
        nativeNote.style.display = native ? "" : "none";
        nativeNote.textContent = "Runs examples/vibyverse/cp2k-inputs/" + cp2k.folder +
            "/calculation.inp with its own geometry and files.";
        refreshSubmit();
        if (!native && !periodic)
            schedulePreview(state, refusals);
    };
    const number = (key) => {
        const field = numberInput(cp2k[key], 1, () => {
            cp2k[key] = field.valueAsNumber;
            update();
        });
        field.dataset.cp2kResource = key;
        field.addEventListener("input", () => { cp2k[key] = field.valueAsNumber; update(); });
        return field;
    };
    const ranks = number("ranks");
    const threads = number("threads");
    if (solids.length) {
        generated.append(labelled("Crystal", select([...(current.document.species.length ? [["", "Selected molecules"]] : []), ...solids.map((s) => [s.id, s.id + " · " + s.sites.length + " sites"])], cp2k.solid, (value) => { cp2k.solid = value; update(); })));
    }
    const note = document.createElement("p");
    note.className = "muted";
    note.textContent = solids.length ? "Uses the selected cell and fractional sites. Open results in vq Job Manager."
        : "Uses the first 3D conformer of each selected species. Missing 3D coordinates will be generated.";
    generated.append(note);
    const studio = document.createElement("div");
    studio.style.cssText = "display:flex;flex-wrap:wrap;gap:4px;margin:6px 0";
    for (const mode of ["Basic", "Advanced", "Expert", "Subsystems", "Workflows"]) {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "inline-action";
        button.textContent = mode === "Workflows" ? mode : mode + " editor";
        button.onclick = () => void write(settled, commit, true, mode);
        studio.append(button);
    }
    generated.append(studio);
    const sourceRow = labelled("CP2K input", cpInput);
    const destination = select([["Local", "Local"]], "Local", (value) => { cp2k.execution = value; update(); });
    cpRows.push(sourceRow, generated, labelled("Run on", destination), labelled("MPI ranks", ranks), labelled("OpenMP threads per rank", threads), labelled("MB per CPU", number("memory")), labelled("wall time (min)", number("minutes")), parallel);
    form.append(...cpRows, nativeNote);
    void cp2kInputs().then((catalog) => {
        profiles = catalog.targets ?? {};
        for (const name of Object.keys(profiles)) destination.add(new Option(name,name));
        if (cp2k.execution !== "Local" && !Object.hasOwn(profiles,cp2k.execution)) {
            destination.add(new Option(cp2k.execution + " (unavailable)",cp2k.execution));
        }
        destination.value=cp2k.execution;
        for (const field of catalog.fields) {
            const key = field.key;
            if (key === "xml_settings")
                generated.append(xmlSearch(catalog.revision, catalog.topics, update));
            const value = String(cp2k.values[key] ??= field.default);
            const changeValue = (next) => { cp2k.values[key] = next; update(); };
            let input;
            if (field.options.length) {
                input = select(field.options.map((option) => [option, option]), value, changeValue);
            }
            else {
                const control = field.kind === "area" ? document.createElement("textarea") : document.createElement("input");
                if (control instanceof HTMLTextAreaElement) {
                    control.rows = key === "template" ? 9 : 4;
                    control.style.cssText = "width:100%;resize:vertical;font:12px monospace";
                }
                else if (field.kind === "number") {
                    control.type = "number";
                    control.step = "any";
                }
                control.value = value;
                control.addEventListener("input", () => changeValue(control.value));
                input = control;
            }
            if (key === "lj") {
                const form = document.createElement("div");
                form.style.cssText = "display:grid;grid-template-columns:repeat(4,1fr);gap:4px;grid-column:1/-1";
                const controls = ["Ar", "119.8", "3.405", "0"].map((item,i) => {
                    const el = document.createElement("input");
                    if (i) { el.type="number"; el.step="any"; }
                    el.value=item;
                    el.style.width="100%";
                    form.append(labelled(["Element","ε (K)","σ (Å)","q (e)"][i],el));
                    return el;
                });
                const add=document.createElement("button");
                add.type="button";
                add.textContent="Add or update atom type";
                add.style.gridColumn="1/-1";
                add.onclick=() => {
                    const fields=controls.map(el=>el.value.trim());
                    if(!/^[A-Z][a-z]?$/.test(fields[0]) || !fields.every(Boolean) || +fields[1]<0 || +fields[2]<=0) {
                        controls.find(el=>!el.value)?.focus();
                        return;
                    }
                    const rows=input.value.split("\n").filter(row=>row.trim() && row.trim().split(/\s+/)[0]!==fields[0]);
                    input.value=[...rows,fields.join(" ")].join("\n");
                    changeValue(input.value);
                };
                form.append(add);
                generated.append(form);
            }
            if (field.suggestions) {
                const list = document.createElement("datalist");
                list.id = "cp2k-choices-" + key;
                for (const name of field.suggestions)
                    list.append(new Option(name, name));
                input.setAttribute("list", list.id);
                generated.append(list);
            }
            const row = labelled(field.label, input);
            input.id = "cp2k-" + key;
            if (field.kind === "area" || field.label.length > 20) {
                row.style.flexDirection = "column";
                row.style.gridTemplateColumns = "1fr";
                row.style.alignItems = "stretch";
            }
            input.setAttribute("aria-label", field.label);
            if (field.notes) {
                const tip = document.createElement("small");
                tip.className = "muted cp-help";
                tip.style.gridColumn = "1 / -1";
                row.append(tip);
            }
            controls.push([field, row]);
            if (field.group && !sections.has(field.group)) {
                const section = document.createElement("details");
                const title = document.createElement("summary");
                title.textContent = field.group;
                title.style.cssText = "font-weight:600;cursor:pointer;margin:8px 0";
                section.append(title);
                sections.set(field.group, section);
                generated.append(section);
            }
            (sections.get(field.group) ?? generated).append(row);
        }
        cp2k.maxCpus = catalog.cpus;
        cp2k.maxMemory = catalog.memory;
        if (!catalog.names.includes(cp2k.folder))
            cp2k.folder = "";
        for (const name of catalog.names)
            cpInput.append(new Option("Folder · " + name, name));
        cpInput.value = cp2k.folder;
        update();
    }).catch(() => { cp2k.folder = ""; note.textContent = "Cannot load CP2K settings. Reopen this panel."; update(); });
    const picks = document.createElement("div");
    picks.className = "species-picks";
    for (const species of state().document.species) {
        const box = document.createElement("input");
        box.type = "checkbox";
        box.id = `inputs-species-${species.id}`;
        box.checked = !settings.skipped.includes(species.id);
        box.addEventListener("change", () => {
            settings.skipped = box.checked
                ? settings.skipped.filter((id) => id !== species.id)
                : [...settings.skipped, species.id];
            shareSelection();
            schedulePreview(state, refusals);
        });
        const pick = document.createElement("label");
        pick.className = "pick";
        pick.append(box, ` ${names.get(species.id) ?? species.id}`);
        picks.append(pick);
    }
    const button = document.createElement("button");
    button.type = "button";
    button.className = "inline-action write-inputs";
    button.id = "write-inputs";
    button.textContent = "Write inputs";
    button.title = "Embed what has no 3D structure yet, then write one input per species";
    button.addEventListener("click", () => void write(settled, commit));
    const actions = document.createElement("div");
    actions.className = "form-actions";
    actions.append(inspect, button);
    perStructure.push(picks, refusals, button);
    if (queue?.installed) {
        const run = document.createElement("button");
        run.type = "button";
        run.className = "inline-action write-inputs";
        run.id = "submit-jobs";
        run.textContent = "Submit to vibe-scheduler";
        const scope = select(targets, cp2k.target, (target) => {
            cp2k.target = target;
            shareSelection();
        });
        const hint = document.createElement("p");
        hint.className = "muted";
        hint.textContent = "Reaction and scheme submissions include each distinct participant once. Species checkboxes apply to selected-species submissions and Write inputs.";
        const scopeRow = labelled("submit scope", scope);
        form.append(scopeRow, hint);
        perStructure.push(scopeRow, hint);
        run.addEventListener("click", async () => {
            if (run.getAttribute("aria-disabled") === "true")
                return;
            run.setAttribute("aria-disabled", "true");
            try {
                if (settings.program === "cp2k" && cp2k.folder) {
                    const { ranks, threads, minutes, memory, folder } = cp2k;
                    const { job } = await submitNative({ name: folder, execution: cp2k.execution, ranks, threads, minutes,
                        memory: memory * ranks * threads });
                    notify("CP2K job " + job + " submitted. Open vq Job Manager in the viewer.");
                }
                else {
                    if (settings.program === "cp2k" && cp2k.solid) {
                        const doc = await settled();
                        const { job } = await periodicCP2K(doc.id, { revision: doc.revision, structure: cp2k.solid,
                            spec: specification(), execution: cp2k.execution, minutes: cp2k.minutes, submit: true });
                        notify("CP2K job " + job + " submitted. Open vq Job Manager in the viewer.");
                    }
                    else {
                        await submit(settled, commit, scope.value);
                    }
                }
            }
            catch (error) {
                notify(error instanceof Refused ? error.reasons.join("; ") : String(error), "error");
            }
            finally {
                run.removeAttribute("aria-disabled");
                refreshSubmit();
            }
        });
        actions.append(run);
    }
    form.append(picks, refusals, actions);
    if (queue && !queue.installed && queue.message) {
        // Say why there is no Submit button, where it would be (#132).
        const missing = document.createElement("p");
        missing.className = "muted";
        missing.id = "submit-unavailable";
        missing.textContent = queue.message;
        form.append(missing);
    }
    refreshSubmit();
    update();
    return form;
}
