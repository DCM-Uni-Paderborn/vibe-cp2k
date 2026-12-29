/* CP2K workbench for unmodified hosts. No UI selectors or host method replacement. */
(() => {
  "use strict";
  if (document.getElementById("cp-workbench-open")) return;
  const sketch = location.pathname === "/cp-workbench";
  const token = sketch ? location.hash.slice(1) : null;
  function add(tag, parent, text, cls) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    if (cls) node.className = cls;
    parent.append(node);
    return node;
  }
  const call = async (payload) => {
    const reply = sketch
      ? await fetch("/cp-workbench/api", {
          method: "POST",
          headers: {
            "X-CP-Session": token,
            "Content-Type": "application/json",
          },
          body: JSON.stringify(payload),
        }).then((r) => {
          if (!r.ok)
            throw Error("Open this session using its private launch URL.");
          return r.json();
        })
      : await window.trame.trigger("cp_workbench", [payload]);
    if (!reply || reply.error)
      throw Error(reply?.error || "No response from this session");
    return reply;
  };
  const style = add("style", document.head);
  style.textContent = `
#cp-workbench-open{position:fixed;right:26px;bottom:40px;z-index:1010;box-shadow:0 3px 14px #0627394a;border:1px solid #87d5cc;background:#0b484c;color:white;font:600 15px system-ui;padding:11px 20px;cursor:pointer;border-radius:22px}
#cp-workbench{width:min(1240px,96vw);height:min(930px,94vh);max-height:96vh;max-width:96vw;margin:auto;border:0;border-radius:13px;font:14px/1.45 system-ui;color:#162f43;background:#f3f6f9;padding:0}
#cp-workbench[open]{display:flex;flex-direction:column}
#cp-workbench::backdrop{background:#0b263790}
#cp-workbench *{box-sizing:border-box}
#cp-workbench .wbbar{display:flex;flex-wrap:wrap;align-items:center;gap:8px;padding:12px 18px;background:white;border-bottom:1px solid #d6e0e6}
#cp-workbench .wbmain{display:grid;grid-template-columns:48% 52%;min-height:0;flex:1}
#cp-workbench .wbform{overflow:auto;padding:16px}
#cp-workbench .wbset{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px 12px}
#cp-workbench .wbset[hidden],#cp-workbench [hidden]{display:none}
#cp-workbench label{display:block;font:500 13px/1.45 system-ui}
#cp-workbench details{border-top:1px solid #ccd7e0;margin:13px 0}
#cp-workbench summary{cursor:pointer;padding:9px 0;font-weight:600}
#cp-workbench strong{font:600 17px system-ui;margin-right:auto}
#cp-workbench input,#cp-workbench select,#cp-workbench textarea,#cp-workbench button{font:14px system-ui;border:1px solid #adc1ce;border-radius:6px;color:#18324a;padding:7px 10px;background:white;width:100%;margin-top:4px;appearance:auto}
#cp-workbench select{max-width:100%}
#cp-workbench textarea{min-height:85px;font:13px monospace}
#cp-workbench button{cursor:pointer;width:auto;font-weight:500;margin:0}
#cp-workbench button.primary{background:#0a605c;color:white;border-color:#0a605c}
#cp-workbench button:disabled{opacity:.5;cursor:default}
#cp-workbench button:hover{border-color:#0a605c}
#cp-workbench .wbpreview{min-width:0;background:#112737;color:#f4f7f8;display:flex;flex-direction:column}
#cp-workbench pre{flex:1;min-height:0;margin:0;overflow:auto;padding:16px 21px;font:13px/1.6 ui-monospace,monospace;white-space:pre}
#cp-workbench .wbmessage{flex:1;min-width:200px;overflow-wrap:anywhere;white-space:pre-wrap;max-height:100px;overflow:auto}
#cp-workbench .wbnote{font-size:12px;color:#4e6878;overflow-wrap:anywhere}
#cp-workbench .wblong{grid-column:1/-1}
@media(max-width:720px){#cp-workbench .wbmain{display:flex;flex-direction:column}#cp-workbench .wbform,#cp-workbench .wbpreview{flex:1;min-height:0}}
`;
  const box = add("dialog", document.body);
  box.id = "cp-workbench";
  box.setAttribute("aria-label", "CP2K workbench");
  box.addEventListener("keydown", (e) => e.stopPropagation());
  const head = add("div", box, null, "wbbar");
  add("strong", head, sketch ? "Sketcher · CP2K" : "Viewer · CP2K");
  const main = add("div", box, null, "wbmain"),
    left = add("div", main, null, "wbform"),
    pane = add("div", main, null, "wbpreview"),
    toolbar = add("div", pane, null, "wbbar"),
    preview = add(
      "pre",
      pane,
      "Choose a structure and preview the CP2K input.",
    );
  const bottom = add("footer", box, null, "wbbar"),
    msg = add("div", bottom, "", "wbmessage");
  msg.setAttribute("role", "status");
  const safe =
    (fn) =>
    async (...args) => {
      try {
        await fn(...args);
      } catch (e) {
        msg.textContent = e.message || String(e);
      }
    };
  function button(where, title, fn, primary = false) {
    const b = add("button", where, title, primary ? "primary" : "");
    b.type = "button";
    b.onclick = safe(fn);
    return b;
  }
  const group = (where) => add("div", where, null, "wbset");
  function field(where, title, value, opts, kind = "text") {
    const label = add("label", where, title, kind === "area" ? "wblong" : "");
    const el = add(
      opts ? "select" : kind === "area" ? "textarea" : "input",
      label,
    );
    el.setAttribute("aria-label", title);
    if (opts) for (const option of opts) el.add(new Option(option, option));
    else if (kind === "number") {
      el.type = "number";
      el.step = "any";
    }
    el.value = value ?? "";
    return el;
  }
  const root = group(left),
    target = field(root, "Structure", "", []);
  target.parentNode.className = "wblong";
  const charge = field(root, "Charge", 0, null, "number"),
    mult = field(root, "Multiplicity", 1, null, "number"),
    mpi = field(root, "MPI ranks", 1, null, "number"),
    omp = field(root, "OpenMP threads per rank", 1, null, "number");
  const execution = field(root, "Run on", "Local", ["Local"]),
    memory = field(root, "Memory per node (MB)", 4000, null, "number"),
    minutes = field(root, "Wall time (min)", 60, null, "number");
  function route() {
    memory.parentNode.hidden = minutes.parentNode.hidden =
      execution.value === "Local";
    invalidate();
  }
  execution.onchange = route;
  const desc = add("p", left, "", "wbnote"),
    form = add("div", left);
  const values = {};
  let fields = [],
    sources = [],
    timer,
    ready = false,
    serial = 0;
  function invalidate() {
    serial++;
    ready = false;
    run.disabled = true;
    save.disabled = true;
    preview.textContent = "Preview the current settings to update the input.";
  }
  function refreshFields() {
    form.replaceChildren();
    const buckets = new Map([["", group(form)]]);
    for (const f of fields) {
      if (
        !Object.entries(f.when).every(([key, allowed]) =>
          allowed.includes(values[key]),
        )
      )
        continue;
      if (!buckets.has(f.group)) {
        const section = add("details", form);
        add("summary", section, f.group);
        buckets.set(f.group, group(section));
      }
      const opts = f.options.length ? f.options : null;
      const control = field(
        buckets.get(f.group),
        f.label,
        values[f.key],
        opts,
        f.kind,
      );
      control.dataset.key = f.key;
      if (f.notes?.[values[f.key]])
        add("div", control.parentNode, f.notes[values[f.key]], "wbnote");
      control.oninput = () => {
        values[f.key] = control.value;
        invalidate();
      };
      if (opts)
        control.onchange = () => {
          const open = Array.from(
            form.querySelectorAll("details[open] summary"),
            (el) => el.textContent,
          );
          refreshFields();
          for (const section of form.querySelectorAll("details"))
            section.open = open.includes(section.firstChild.textContent);
        };
    }
  }
  for (const input of [charge, mult, mpi, omp, minutes, memory])
    input.oninput = invalidate;
  function payload() {
    const source = sources[target.selectedIndex];
    if (!source)
      throw Error(
        "Choose a structure. Add a 3D conformer or an ordered periodic structure in Sketcher.",
      );
    return {
      source,
      values,
      charge: charge.value,
      mult: mult.value,
      ranks: mpi.value,
      threads: omp.value,
      execution: execution.value,
      minutes: minutes.value,
      memory: memory.value,
    };
  }
  async function describe() {
    invalidate();
    desc.textContent = "";
    if (!sources.length) {
      msg.textContent =
        "No 3D geometry. Add a conformer or a periodic structure and refresh.";
      return;
    }
    const result = await call({ ...payload(), action: "describe" });
    charge.value = result.charge;
    mult.value = result.mult;
    desc.textContent =
      result.atoms +
      " atoms · atom indices start at 1. Refresh after changing the structure.";
  }
  target.onchange = safe(describe);
  async function list() {
    const data = await call({ action: "list" });
    fields = data.fields;
    const previous = execution.value;
    const choices = data.targets ?? ["Local"];
    execution.replaceChildren(...choices.map((name) => new Option(name, name)));
    if (choices.includes(previous)) execution.value = previous;
    execution.parentNode.hidden = choices.length === 1;
    route();
    sources = data.sources;
    for (const f of fields) if (!(f.key in values)) values[f.key] = f.default;
    const old = target.value;
    target.replaceChildren();
    for (const s of sources) target.add(new Option(s.label, s.label));
    if (sources.some((s) => s.label === old)) target.value = old;
    electronic.hidden = !data.electronic;
    results.hidden = !data.electronic;
    refreshFields();
    msg.textContent = "Local output directory · " + data.jobs;
    await describe();
    await poll();
  }
  async function update() {
    const change = serial;
    const result = await call({ ...payload(), action: "preview" });
    if (serial !== change) throw Error("Settings changed. Preview again.");
    preview.textContent = result.text;
    ready = true;
    run.disabled = false;
    save.disabled = false;
    msg.textContent = result.message;
    return result;
  }
  button(head, "Refresh structure", list);
  for (const mode of ["Basic", "Advanced", "Expert"])
    button(head, mode + " editor", async () => {
      const input = await update();
      await window.cp2kStudio.open({
        text: input.text,
        mode,
        values,
        request: (data) => call({ action: "editor", data }),
        save: async (result) => {
          Object.assign(values, result.values);
          invalidate();
          refreshFields();
          await update();
        },
      });
    });
  button(head, "Subsystems", () =>
    window.cp2kRegions(async (request) => {
      const result = await call({ ...payload(), ...request });
      if (request.action === "apply_regions") {
        Object.assign(values, result.values);
        invalidate();
        refreshFields();
        await update();
      }
      return result;
    }),
  );
  button(head, "Workflows", async () => {
    msg.textContent = (
      await call({ ...payload(), action: "workflows" })
    ).message;
  });
  button(head, "Close", () => box.close());
  button(toolbar, "Preview", update, true);
  button(toolbar, "Check input", async () => {
    const result = await update();
    msg.textContent = (
      await call({
        action: "editor",
        data: { action: "check", text: result.text },
      })
    ).message;
  });
  const save = button(toolbar, "Save input", () => {
    if (!ready) return;
    const url = URL.createObjectURL(
      new Blob([preview.textContent], { type: "text/plain" }),
    );
    const a = document.createElement("a");
    a.href = url;
    a.download = "calculation.inp";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  });
  const results = add("details", left);
  add("summary", results, "Calculation results");
  const quantities = field(results, "Quantity", "", []);
  const chart = add("img", results);
  chart.style.width = "100%";
  chart.hidden = true;
  const caption = add("p", results, "", "wbnote");
  const plot = safe(async () => {
    chart.hidden = true;
    if (!quantities.value) {
      caption.textContent =
        "Open a QVF with numerical results. Use the trajectory tools for streamed files.";
      return;
    }
    const selected = quantities.value;
    const data = await call({ action: "quantities", name: selected });
    if (selected !== quantities.value) return;
    chart.alt = caption.textContent = data.label;
    chart.src = data.image;
    chart.hidden = false;
  });
  quantities.onchange = plot;
  results.ontoggle = safe(async () => {
    if (!results.open) return;
    const data = await call({ action: "quantities" });
    quantities.replaceChildren(
      ...data.quantities.map((name) => new Option(name, name)),
    );
    await plot();
  });
  const electronic = add("details", left);
  add("summary", electronic, "Fields from the selected wavefunction");
  const ef = group(electronic);
  const type = field(ef, "Field", "density", [
      "density",
      "spin",
      "elf",
      "laplacian",
      "nci",
      "mo",
      "spinor",
      "mx",
      "my",
      "mz",
    ]),
    grid = field(ef, "Grid size", 32, null, "number"),
    spin = field(ef, "Spin", "alpha", ["alpha", "beta"]),
    orb = field(ef, "Orbital", 1, null, "number"),
    k = field(ef, "k-point", 1, null, "number");
  button(electronic, "Calculate and open Cube", async () => {
    const options = {
      field: type.value,
      grid: Number(grid.value),
      spin: spin.value,
      orbital: Number(orb.value),
      kpoint: Number(k.value),
      component: type.value === "spinor" ? "density" : "magnitude",
    };
    msg.textContent = "Evaluating the selected wavefunction…";
    msg.textContent = (
      await call({ ...payload(), action: "field", options })
    ).message;
  });
  const outputs = field(bottom, "Results", "", []);
  outputs.parentNode.hidden = true;
  const show = button(bottom, "Open result", async () => {
    msg.textContent = (
      await call({ action: "open", name: outputs.value })
    ).message;
  });
  const cancel = button(bottom, "Stop job", async () => {
    await call({ action: "cancel" });
    await poll();
  });
  const run = button(
    bottom,
    "Run CP2K",
    async () => {
      if (
        !ready ||
        !window.confirm(
          "Start this input on " +
            execution.value +
            " with " +
            mpi.value +
            " MPI ranks and " +
            omp.value +
            " OpenMP threads per rank?",
        )
      )
        return;
      run.disabled = true;
      try {
        await call({ ...payload(), action: "run", text: preview.textContent });
        await poll();
      } catch (e) {
        invalidate();
        throw e;
      }
    },
    true,
  );
  async function poll() {
    clearTimeout(timer);
    const result = await call({ action: "status" });
    if (result.running || result.outputs) msg.textContent = result.message;
    show.hidden = outputs.parentNode.hidden = !result.outputs?.length;
    cancel.hidden = !result.running || result.can_cancel === false;
    run.disabled = !ready || result.running;
    outputs.replaceChildren();
    for (const name of result.outputs || [])
      outputs.add(new Option(name, name));
    if (result.running && box.open) timer = setTimeout(safe(poll), 1000);
  }
  box.onclose = () => clearTimeout(timer);
  const launch = button(document.body, "CP2K", async () => {
    box.showModal();
    invalidate();
    await list();
  });
  launch.id = "cp-workbench-open";
  launch.title = "Open CP2K workbench";
})();
