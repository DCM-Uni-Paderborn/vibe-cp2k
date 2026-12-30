"use strict";
(async () => {
  const $ = (s) => document.querySelector(s),
    token = location.hash.slice(1) || sessionStorage.session;
  if (!token) throw Error("Open this page from a CP2K desktop session");
  sessionStorage.session = token;
  history.replaceState(null, "", "/");
  const api = async (action, options = {}) => {
    const r = await fetch("/api", {
      method: "POST",
      headers: { "X-Session": token, "Content-Type": "application/json" },
      body: JSON.stringify({ action, ...options }),
    });
    if (!r.ok && r.status !== 422) throw Error("Start a new local session");
    const result = await r.json();
    if (result.error) throw Error(result.error);
    return result;
  };
  const form = $("#form"),
    stat = $("#status"),
    plots = $("#plots"),
    result = $("#result"),
    files = $("#files");
  const { cards, context: ctx, root } = await api("catalog");
  const add = (parent, tag, text = "", cls = "") => {
    const el = document.createElement(tag);
    if (cls) el.className = cls;
    el.textContent = text;
    parent.append(el);
    return el;
  };
  function error(e) {
    stat.setAttribute("role", "alert");
    stat.textContent = e.message || String(e);
  }
  function button(parent, title, fn, cls) {
    const b = add(parent, "button", title, cls);
    b.type = "button";
    b.onclick = async () => {
      try {
        await fn();
      } catch (e) {
        error(e);
      }
    };
    return b;
  }
  const row = (p) => add(p, "div", "", "row");
  const heading = (p, title) => add(p, "h3", title);
  const memo = {};
  let busy = false,
    choice,
    read,
    active;
  function input(parent, title, val = "", kind = "text", options = null) {
    const label = add(parent, "label", title),
      line = row(label);
    const multiline = kind === "area" || kind === "files";
    const item = add(
      line,
      options ? "select" : multiline ? "textarea" : "input",
    );
    item.setAttribute("aria-label", title);
    if (options)
      for (const o of options) item.add(new Option(o || "Automatic", o));
    else if (!multiline) {
      item.type =
        kind === "number"
          ? "number"
          : kind === "checkbox"
            ? "checkbox"
            : "text";
      item.step = "any";
    }
    if (kind === "checkbox") item.checked = !!val;
    else item.value = val ?? "";
    if (kind === "file" || kind === "files") {
      button(line, "Browse", () => browse(item, kind === "files"));
    }
    return item;
  }
  async function browse(item, multi = false) {
    const dialog = add(document.body, "dialog");
    dialog.addEventListener("close", () => dialog.remove());
    const dir = input(
      dialog,
      "Location",
      item.value.startsWith("@job/")
        ? root
        : item.value.split("\n").pop() || memo.last || root,
    );
    const bar = row(dialog),
      entries = add(dialog, "div", "", "entries"),
      message = add(dialog, "small");
    let here;
    function use(v) {
      item.value = multi && item.value ? item.value.trimEnd() + "\n" + v : v;
      item.dispatchEvent(new Event("input"));
      dialog.close();
    }
    async function load(p) {
      try {
        const data = await api("browse", { path: p });
        here = data;
        dir.value = memo.last = data.path;
        entries.replaceChildren();
        message.textContent = "";
        for (const f of data.items)
          button(
            entries,
            (f.dir ? "▸  " : "    ") + f.name,
            () => {
              const v = data.path.replace(/\/$/, "") + "/" + f.name;
              return f.dir ? load(v) : use(v);
            },
            "entry",
          );
        entries.scrollTop = 0;
      } catch (e) {
        message.textContent = e.message;
      }
    }
    button(bar, "Up", () => load(here?.parent || root));
    button(bar, "Go", () => load(dir.value));
    button(bar, "Select folder", () => use(here.path));
    button(bar, "Cancel", () => dialog.close());
    dir.onkeydown = (e) => {
      if (e.key === "Enter") load(dir.value);
    };
    dialog.showModal();
    await load(dir.value);
  }
  function numbers(s) {
    const values = s
      .trim()
      .split(/[\s,]+/)
      .map(Number);
    if (!s.trim() || !values.every(Number.isFinite))
      throw Error("Enter numbers separated by spaces");
    return values;
  }
  function sampling(parent) {
    const select = input(parent, "Source", "MBAR", "", [
      "MBAR",
      "WHAM",
      "CP2K hills",
      "Settings file",
    ]);
    const temp = input(parent, "Temperature (K)", 300, "number");
    const table = add(parent, "div"),
      cv = add(table, "div"),
      windows = add(table, "div");
    const rows = [],
      grid = [];
    const fieldset = (where, title) => {
      const box = add(where, "fieldset");
      add(box, "legend", title);
      return box;
    };
    const remove = (p, arr, rec) =>
      button(p, "Remove", () => {
        arr.splice(arr.indexOf(rec), 1);
        p.remove();
      });
    function axis() {
      const box = fieldset(cv, "Collective variable"),
        line = row(box);
      const rec = ["Lower", "Upper", "Bins", "Period · 0 if open"].map((n, i) =>
        input(line, n, ["", "", 40, 0][i], "number"),
      );
      grid.push(rec);
      remove(box, grid, rec);
    }
    function windowRow() {
      const box = fieldset(windows, "Umbrella window"),
        path = input(box, "Sample table", "", "file"),
        line = row(box);
      const rec = {
        path,
        c: input(line, "Center"),
        k: input(line, "K"),
        columns: input(box, "Columns · zero based, blank for all"),
        skip: input(box, "Skip header rows", 0, "number"),
      };
      rows.push(rec);
      remove(box, rows, rec);
    }
    add(
      cv,
      "small",
      "Distances in bohr, angles in radians. Use one column per variable. K multiplies the squared displacement without a factor of ½.",
    );
    button(cv, "Add variable", axis);
    button(windows, "Add window", windowRow);
    const group = fieldset(windows, "Block bootstrap and minimum barrier");
    const replicas = input(group, "Bootstrap samples · 0 to skip", 0, "number"),
      block = input(group, "Block length", 1, "number"),
      start = input(group, "Start · one coordinate per CV"),
      end = input(group, "End · one coordinate per CV");
    axis();
    windowRow();
    const file = input(parent, "Restart or JSON file", "", "file");
    function refresh() {
      const raw = select.value === "Settings file",
        hills = select.value === "CP2K hills";
      table.hidden = raw;
      windows.hidden = raw || hills;
      temp.closest("label").hidden = windows.hidden;
      file.closest("label").hidden = !raw && !hills;
    }
    select.onchange = refresh;
    refresh();
    return (data) => {
      if (select.value === "Settings file") {
        data.fields.free_energy = file.value;
        return;
      }
      if (!grid.length || grid.some((arr) => arr.some((f) => !f.value)))
        throw Error("Complete the grid for each variable");
      const cfg = (data.config = {
        grid: grid.map((arr) => arr.slice(0, 3).map((f) => +f.value)),
        periods: grid.map((arr) => +arr[3].value),
      });
      if (select.value === "CP2K hills") {
        cfg.restart = file.value;
        return;
      }
      if (+replicas.value)
        cfg.bootstrap = { samples: +replicas.value, block: +block.value };
      if (start.value || end.value)
        cfg.path = [numbers(start.value), numbers(end.value)];
      cfg.method = select.value;
      cfg.temperature = +temp.value;
      cfg.windows = rows.map(({ path, c, k, columns, skip }) => ({
        file: path.value,
        center: numbers(c.value),
        K: numbers(k.value),
        skip: +skip.value,
        ...(columns.value ? { columns: numbers(columns.value) } : {}),
      }));
    };
  }
  function specialized(card) {
    const key = card.key;
    if (key === "free_energy") return sampling(form);
    if (key === "experiment") {
      const names = Object.keys(card.forms);
      const mode = input(form, "Protocol", names[0], "", [
        ...names,
        "Saved JSON",
      ]);
      const body = add(form, "div");
      let fields;
      mode.onchange = () => {
        body.replaceChildren();
        const schema = card.forms[mode.value] || [
          ["spec", "Experiment JSON", "file", ""],
        ];
        if (schema.some(([key]) => key === "vectors" || key === "gradient")) {
          const features = mode.value === "Excitons" ? ["bse"] : ["ao", "dfet"];
          const info = add(body, "p", "Checking local CP2K…");
          api("response").then(({ response }) => {
            info.textContent = "Local CP2K — " + features
              .map(key => key.toUpperCase() + " · " + (response[key] || "unavailable")).join(" / ");
          }).catch(() => { info.textContent = "Local CP2K status unavailable"; });
        }
        fields = schema.map(([k, label, kind, init]) => {
          const shared = [
            "box",
            "transport_layers",
            "qm_atoms",
            "qm_groups",
            "qm_enter",
            "qm_leave",
            "embed_indices",
            "embed_multiplicities",
            "qm_box",
          ];
          let value = shared.includes(k) ? (ctx.settings?.[k] ?? init) : init;
          if (k === "xyz") value = ctx.xyz ? init : "";
          if (k === "qvf" && ctx.qvf) value = ctx.qvf;
          if (Array.isArray(kind) && !kind.includes(value)) value = init;
          const control = input(
            body,
            label,
            value,
            kind,
            Array.isArray(kind) ? kind : null,
          );
          if (k === "script" && mode.value.startsWith("PLUMED")) {
            const pane = add(body, "div", "", "block");
            const cv = input(pane, "Collective variable", "DISTANCE", "", [
              "DISTANCE",
              "ANGLE",
              "TORSION",
              "GYRATION",
              "COM",
              "COORDINATION",
              "CUSTOM",
            ]);
            const name = input(pane, "Label", "cv1", "text");
            const args = input(pane, "Parameters", "ATOMS=1,2", "text");
            const presets = {
              DISTANCE: "ATOMS=1,2",
              ANGLE: "ATOMS=2,1,3",
              TORSION: "ATOMS=1,2,3,4",
              GYRATION: "ATOMS=1-3",
              COM: "ATOMS=1-3",
              COORDINATION: "GROUPA=1 GROUPB=2,3 R_0=0.15",
              CUSTOM: "ARG=d FUNC=x*x PERIODIC=NO",
            };
            cv.onchange = () => {
              args.value = presets[cv.value];
            };
            button(pane, "Append action", () => {
              control.value +=
                "\n" + name.value + ": " + cv.value + " " + args.value;
              name.value = "cv" + (1 + control.value.split("\n").length);
            });
          }
          return [k, control, kind];
        });
      };
      mode.onchange();
      return (data) => {
        if (mode.value === "Saved JSON") {
          data.fields.experiment = fields[0][1].value;
          return;
        }
        data.experiment = {
          protocol: mode.value,
          values: Object.fromEntries(
            fields.map(([k, f, t]) => [
              k,
              t === "number" ? Number(f.value) : f.value,
            ]),
          ),
        };
      };
    }
    if (key === "series") {
      const mode = input(
        form,
        "Source",
        "Structure",
        "",
        "Structure|Input directories|Batch JSON".split("|"),
      );
      const block = add(form, "div");
      const xyz = input(
        block,
        "Structure · XYZ",
        ctx.xyz ? "@job/structure.xyz" : "",
        "file",
      );
      const pair = row(block);
      const charge = input(pair, "Charge", ctx.charge ?? 0, "number"),
        mult = input(pair, "Multiplicity", ctx.multiplicity ?? 1, "number"),
        nodes = input(pair, "Nodes", ctx.settings?.nodes ?? 1, "number");
      const knobs = add(block, "div");
      const grid = [];
      function extra() {
        const line = row(knobs),
          k = input(line, "Parameter name"),
          v = input(line, "Values · one per line", "", "area");
        const rec = [k, v];
        grid.push(rec);
        button(line, "Remove", () => {
          grid.splice(grid.indexOf(rec), 1);
          line.remove();
        });
      }
      button(knobs, "Add scan parameter", extra);
      add(
        block,
        "small",
        "All combinations will be run. Example: cutoff with 200 and 300 on separate lines. Each folder receives an independent input.",
      );
      const dirs = input(form, "Input directories · one per line", "", "files");
      const json = input(form, "Batch JSON", "", "file");
      mode.onchange = () => {
        block.hidden = mode.value !== "Structure";
        dirs.closest("label").hidden = mode.value !== "Input directories";
        json.closest("label").hidden = mode.value !== "Batch JSON";
      };
      mode.onchange();
      return (data) => {
        if (mode.value === "Batch JSON") {
          data.fields.series = json.value;
          return;
        }
        if (mode.value === "Input directories") {
          data.series = {
            decks: dirs.value.trim().split(/\n/).filter(Boolean),
          };
          return;
        }
        data.series = {
          xyz: xyz.value,
          settings: { ...ctx.settings, nodes: +nodes.value },
          charge: +charge.value,
          multiplicity: +mult.value,
          grid: {},
        };
        for (const [k, v] of grid) {
          if (!k.value || !v.value || k.value in data.series.grid)
            throw Error("Check scan parameters");
          data.series.grid[k.value.trim()] = v.value
            .trim()
            .split(/\n/)
            .map((x) => {
              try {
                return JSON.parse(x);
              } catch {
                return x;
              }
            });
        }
      };
    }
    if (
      key === "adaptive_series" ||
      key === "embed_optimize" ||
      key === "embed_series"
    ) {
      const adaptive = key === "adaptive_series";
      const box = add(form, "details");
      box.open = true;
      add(
        box,
        "summary",
        adaptive ? "QM region and hysteresis" : "Fragment settings",
      );
      const from = ctx.settings || {};
      const labels = adaptive
        ? {
            qm_atoms: "Permanent QM atoms",
            qm_groups: "Whole groups · charge then atom range per line",
            qm_enter: "Entry radius (Å)",
            qm_leave: "Exit radius (Å)",
            qm_charge: "Permanent QM charge",
            qm_mult: "QM multiplicity",
          }
        : {
            embed_indices: "Fragment atom lists · e.g. [[1,2],[3,4]]",
            embed_charges: "Fragment charges · e.g. [0,0]",
            embed_cluster: "High-level fragments",
          };
      const items = Object.entries(labels).map(([k, t]) => [
        k,
        input(box, t, from[k] ?? "", k === "qm_groups" ? "area" : "text"),
      ]);
      let opt = [];
      if (key === "embed_optimize") {
        add(
          box,
          "small",
          "Each central gradient needs six energies per mobile atom. The cell stays fixed.",
        );
        opt = [
          ["steps", "Maximum steps", 5],
          ["max_step_A", "Maximum step (Å)", 0.04],
          ["tolerance_Ha_A", "Force tolerance (Ha/Å)", 0.001],
        ].map(([k, t, n]) => [k, input(box, t, n, "number")]);
      }
      add(
        box,
        "small",
        "These controls apply to the current editor settings. To use a prepared JSON file, choose it under Settings file.",
      );
      return (data) => {
        if (
          data.fields.settings &&
          data.fields.settings !== "@job/settings.json"
        )
          return;
        data.fields.settings = "@job/settings.json";
        const settings = (data.overrides = {
          method: adaptive ? "QMMM" : "EMBED",
          run: adaptive ? "ENERGY_FORCE" : "ENERGY",
        });
        for (const [k, f] of items) if (f.value) settings[k] = f.value;
        if (opt.length)
          settings.optimization = Object.fromEntries(
            opt.map(([k, f]) => [k, +f.value]),
          );
      };
    }
    return () => {};
  }
  const explanation = {
    fit_hubbard:
      "Select the converged MTLR output and its original input. The new ENERGY deck is written to fitted.inp. Both source files are preserved.",
    adaptive_series:
      "Re-evaluate saved structures with whole QM groups, including the preceding frames for hysteresis. This is a sequence of single points.",
    embed_series:
      "Recompute selected frames at fixed geometry. Optionally estimate forces by central differences.",
    embed_optimize:
      "Optimize the specified atoms using EMBED energies and a line search.",
    free_energy:
      "Compare umbrella windows or sum deposited metadynamics hills. Check sampling and overlap before interpreting a free-energy surface.",
    list_models:
      "View registered weights and verified identities. Use @name in a model field.",
    register_model:
      "Read metadata and pin a trusted model by SHA-256. Registration does not execute the model.",
    stage_model: "Copy verified model weights into an existing input folder.",
    run: "Use a fresh input directory. Running a native input may create or replace files beside the input.",
    mimic_server:
      "Only run a trusted local executable. Specify the absolute path followed by one argument per line.",
  };
  const titles = {
    fit_hubbard: "MTLR output",
    register_model: ["Model name", "Weights file"],
    stage_model: ["Registered name", "Destination folder"],
    space_plan: ["Electrons", "Orbitals"],
    ipi: ["i-PI server XML or checkpoint", "CP2K driver input"],
    i: "Input file",
    adaptive_series: "Trajectory · QVF or XYZ",
    pw_series: "Trajectory · periodic QVF or XYZ with cell settings",
    embed_optimize: "Structure · XYZ",
    embed_series: "Trajectory · QVF or XYZ",
  };
  function choose(card, defaults = {}) {
    if (busy) return;
    choice = card;
    form.replaceChildren();
    for (const b of document.querySelectorAll("nav button"))
      b.setAttribute("aria-current", String(b.dataset.key === card.key));
    $("h1").textContent = card.label;
    $("#desc").textContent =
      explanation[card.key] || card.fields[0]?.help || "";
    const special = specialized(card),
      getters = {};
    for (const d of card.fields) {
      const key = d.key,
        primary = key === card.key;
      if (
        primary &&
        (d.arity === 0 ||
          key === "free_energy" ||
          key === "series" ||
          key === "experiment")
      )
        continue;
      const count = typeof d.arity === "number" ? d.arity : 1;
      const primaryLabels = titles[key] || d.metavar;
      const fields = [];
      for (let i = 0; i < Math.max(1, count); i++) {
        const path = primary
          ? !card.plain.includes(i)
          : ["o", "i", "settings", "moments", "basis_file", "ligand"].includes(
              key,
            );
        const label =
          primary && Array.isArray(primaryLabels)
            ? primaryLabels[i]
            : primary &&
                typeof primaryLabels === "string" &&
                primaryLabels !== "FILE" &&
                primaryLabels !== "QVF"
              ? primaryLabels
              : d.label;
        let val = defaults[key] ?? d.default ?? "";
        if (Array.isArray(val)) val = val[i];
        if (["mpi", "omp", "charge", "multiplicity"].includes(key))
          val = ctx[key] ?? val;
        if (key === "o") val = card.output ? "@job/" + card.output : "";
        if (key === "i")
          val =
            ctx.input &&
            ["check", "run", "mimic_replay", "mimic_server"].includes(card.key)
              ? "@job/calculation.inp"
              : "";
        if (ctx.xyz && ["generate", "embed_optimize"].includes(key))
          val = "@job/structure.xyz";
        if (
          key === "settings" &&
          ctx.settings &&
          [
            "generate",
            "pw_series",
            "embed_series",
            "embed_optimize",
            "adaptive_series",
            "solve_active_path",
          ].includes(card.key)
        )
          val = "@job/settings.json";
        if (
          ctx.qvf &&
          primary &&
          ["QVF", "TRAJECTORY"].includes(d.metavar) &&
          i === 0
        )
          val = ctx.qvf;
        const multi = d.arity === "+" || d.arity === "...";
        const kind =
          d.arity === 0
            ? "checkbox"
            : multi
              ? path && d.arity === "+"
                ? "files"
                : "area"
              : path
                ? "file"
                : d.number
                  ? "number"
                  : "text";
        const f = input(
          form,
          label,
          val,
          kind,
          d.choices ? ["", ...d.choices] : null,
        );
        fields.push(f);
        if (multi)
          add(
            form,
            "small",
            d.number ? "Space separated" : "One entry per line",
          );
      }
      if (d.help && !primary) add(form, "small", d.help);
      getters[key] = () =>
        d.arity === 0
          ? fields[0].checked
          : count > 1
            ? fields.map((x) => x.value.trim())
            : d.arity === "+" || d.arity === "..."
              ? fields[0].value
                  .trim()
                  .split(d.number ? /\s+/ : /\n/)
                  .filter(Boolean)
              : fields[0].value.trim();
    }
    const footer = add(form, "footer");
    const launch = add(footer, "button", "Run workflow", "primary");
    launch.type = "submit";
    button(footer, "Stop", async () => show(await api("stop"))).disabled = true;
    add(
      form,
      "small",
      "@job/ is a new private run directory. Review input paths and use only trusted local files.",
    );
    read = () => {
      const data = {
        key: card.key,
        fields: Object.fromEntries(
          Object.entries(getters).map(([k, g]) => [k, g()]),
        ),
      };
      special(data);
      return data;
    };
  }

  function graph(parent, name, series, axes = []) {
    const box = add(parent, "div", "", "block");
    add(box, "b", name);
    let points = series;
    const selectors = [];
    for (let i = 2; i < axes.length; i++)
      selectors.push(input(box, "CV " + (i + 1), axes[i][0], "", axes[i]));
    const can = add(box, "canvas");
    can.width = 760;
    can.height = 480;
    can.setAttribute("aria-label", name);
    const g = can.getContext("2d"),
      tooltip = add(box, "small");
    function draw() {
      const coords = [];
      const xx = axes[0] || points.map((_, i) => i);
      const yy = axes[1];
      for (const [i, x] of xx.entries()) {
        if (yy) {
          for (const [j, y] of yy.entries()) {
            let z = series[i][j];
            for (const s of selectors) z = z[s.selectedIndex];
            if (Number.isFinite(z)) coords.push([x, y, z]);
          }
        } else if (Number.isFinite(points[i]))
          coords.push([x, points[i], points[i]]);
      }
      if (!coords.length) {
        g.clearRect(0, 0, 760, 480);
        tooltip.textContent = "No sampled values";
        return;
      }
      const extent = (i) =>
        coords.reduce(
          ([a, b], p) => [Math.min(a, p[i]), Math.max(b, p[i])],
          [Infinity, -Infinity],
        );
      const [a, b] = extent(0),
        [c, d] = extent(1),
        [lo, hi] = extent(2);
      const fit = (x, a, b) => (a === b ? 0.5 : (x - a) / (b - a));
      const project = ([x, y]) => [
        114 + 610 * fit(x, a, b),
        407 - 354 * fit(y, c, d),
      ];
      g.clearRect(0, 0, 760, 480);
      g.font = "21px system-ui";
      g.fillStyle = "#40596c";
      for (const [v, x, y] of [
        [a, 90, 456],
        [b, 640, 456],
        [c, 0, 416],
        [d, 0, 55],
      ])
        g.fillText(v.toPrecision(4), x, y, 104);
      g.strokeStyle = "#acc3cb";
      g.lineWidth = 2;
      g.strokeRect(114, 53, 610, 354);
      g.strokeStyle = "#007a6c";
      g.lineWidth = 3;
      g.beginPath();
      let prior = -1;
      for (const p of coords) {
        const [x, y] = project(p);
        g.fillStyle = yy
          ? "hsl(" + (175 - 154 * fit(p[2], lo, hi)) + ",65%,42%)"
          : "#007a6c";
        if (yy) {
          const dx = 610 / Math.max(1, xx.length - 1),
            dy = 354 / Math.max(1, yy.length - 1);
          g.fillRect(
            Math.max(114, x - dx / 2),
            Math.max(53, y - dy / 2),
            Math.min(724, x + dx / 2) - Math.max(114, x - dx / 2) + 0.5,
            Math.min(407, y + dy / 2) - Math.max(53, y - dy / 2) + 0.5,
          );
        } else {
          const i = xx.length < 2000 ? xx.indexOf(p[0]) : prior + 1;
          if (i !== prior + 1 || prior < 0) g.moveTo(x, y);
          else g.lineTo(x, y);
          prior = i;
          g.fillRect(x - 3, y - 3, 6, 6);
        }
      }
      if (!yy) g.stroke();
      tooltip.textContent =
        (yy ? "Low (teal) → high (orange) · " : "Range · ") +
        lo.toPrecision(5) +
        " – " +
        hi.toPrecision(5);
      can.onpointermove = (e) => {
        const r = can.getBoundingClientRect();
        const distance = (p) => {
          const [u, v] = project(p);
          return Math.hypot(
            ((e.clientX - r.left) * 760) / r.width - u,
            ((e.clientY - r.top) * 480) / r.height - v,
          );
        };
        const p = coords.reduce((a, b) => (distance(a) < distance(b) ? a : b));
        tooltip.textContent = p
          .slice(0, yy ? 3 : 2)
          .map((v, i) => ["x", "y", "value"][i] + " " + v.toPrecision(6))
          .join(" · ");
      };
    }
    for (const s of selectors) s.onchange = draw;
    draw();
  }
  function display(data) {
    if (data?.dos_cm1 && data.frequency_cm1) {
      graph(plots, "Phonon DOS · cm⁻¹", data.dos, [data.dos_cm1]);
      const branch = input(
        plots,
        "Branch",
        1,
        "",
        data.frequency_cm1[0].map((_, i) => i + 1),
      );
      const trace = add(plots, "div");
      branch.onchange = () => {
        trace.replaceChildren();
        graph(
          trace,
          "Signed frequency · cm⁻¹",
          data.frequency_cm1.map((row) => row[branch.selectedIndex]),
        );
      };
      branch.onchange();
    } else if (data?.berry_A2) {
      graph(plots, "Berry curvature · Å²", data.berry_A2, [
        data.berry_A2.map((_, i) => i),
        data.berry_A2[0].map((_, i) => i),
      ]);
    } else if (data?.energy_eV && data.COHP) {
      for (const k of ["COHP", "COOP_per_eV"])
        graph(plots, k + " vs eV", data[k], [data.energy_eV]);
    } else if (data?.surface_kJ_mol) {
      graph(
        plots,
        "Relative free energy · kJ/mol",
        data.surface_kJ_mol,
        data.axes,
      );
      const slice = input(
        plots,
        "Slice at first CV",
        data.axes[0][0],
        "",
        data.axes[0],
      );
      const row = add(plots, "div");
      slice.onchange = () => {
        row.replaceChildren();
        graph(
          row,
          "Second CV · kJ/mol",
          data.surface_kJ_mol[slice.selectedIndex],
          [data.axes[1]],
        );
      };
      slice.onchange();
    } else if (
      data?.axes_au &&
      (data.free_energy_Ha || data.free_energy_estimate_Ha)
    ) {
      graph(
        plots,
        "Relative free energy · Ha, CVs in atomic units",
        data.free_energy_Ha || data.free_energy_estimate_Ha,
        data.axes_au,
      );
      if (data.uncertainty_Ha)
        graph(
          plots,
          "Bootstrap standard deviation · Ha",
          data.uncertainty_Ha,
          data.axes_au,
        );
      if (data.path_Ha)
        graph(
          plots,
          "Minimum barrier · " + data.barrier_Ha.toPrecision(5) + " Ha",
          data.path_Ha,
        );
      if (data.overlap)
        graph(
          plots,
          "Window overlap",
          data.overlap,
          [1, 2].map(() => data.overlap.map((_, i) => i + 1)),
        );
    } else if (data?.rixs_relative) {
      graph(
        plots,
        "RIXS · incident energy and loss in eV",
        data.rixs_relative,
        [data.incident_eV, data.loss_eV],
      );
    } else if (data?.bias_V) {
      graph(plots, "Current · A vs V", data.current_A, [data.bias_V]);
      graph(plots, "Differential conductance · S", data.differential_S, [
        data.bias_V,
      ]);
    } else if (data?.excitation_eV && data.oscillator_strength) {
      graph(plots, "Oscillator strength · eV", data.oscillator_strength, [
        data.excitation_eV,
      ]);
    } else if (active === "list_models" || active === "register_model") {
      for (const m of Array.isArray(data) ? data : [data]) {
        const block = add(plots, "div", "", "block");
        add(block, "b", m.method + " · @" + m.name);
        add(block, "small", m.sha256);
        button(block, "Stage model", () =>
          choose(
            cards.find((c) => c.key === "stage_model"),
            { stage_model: [m.name, ""] },
          ),
        );
      }
    } else {
      for (const [name, v] of Object.entries(data || {}))
        if (
          Array.isArray(v) &&
          v.length > 1 &&
          v.every((x) => typeof x === "number" && Number.isFinite(x))
        )
          graph(plots, name, v);
    }
  }
  let timer;
  function show(info) {
    clearTimeout(timer);
    busy = !!info.running;
    for (const b of document.querySelectorAll("nav button")) b.disabled = busy;
    if (form.querySelector("footer")) {
      form.querySelector("footer button").disabled = busy;
      form.querySelector("footer button:last-child").disabled = !busy;
    }
    stat.setAttribute("role", info.code && !busy ? "alert" : "status");
    stat.textContent =
      (busy ? "Running" : info.code ? "Stopped · " + info.code : "Completed") +
      " · " +
      info.folder;
    result.textContent = [info.errors, info.text].filter(Boolean).join("\n");
    files.replaceChildren();
    plots.replaceChildren();
    if (busy) {
      timer = setTimeout(() => api("status").then(show).catch(error), 900);
      return;
    }
    active = info.key;
    add(files, "small", info.result);
    if (info.truncated)
      add(
        files,
        "small",
        "Showing the end of the report. The output file contains the full results.",
      );
    if (info.code === 0) {
      for (const file of info.files || [])
        if (file.endsWith(".qvf"))
          button(files, "Open " + file, () => api("open", { file }));
      if (["fit_hubbard", "generate"].includes(active))
        button(files, "Check this input", () => {
          choose(cards.find((c) => c.key === "check"));
          form.querySelector('[aria-label="Input file"]').value = info.result;
        });
    }
    if (info.text && !info.truncated)
      button(files, "Copy result", () =>
        navigator.clipboard.writeText(info.text),
      );
    if (info.code === 0) {
      let doc;
      try {
        doc = JSON.parse(info.text);
      } catch {
        return;
      }
      display(doc);
    }
  }
  form.onsubmit = async (e) => {
    e.preventDefault();
    if (busy) return;
    try {
      const data = read();
      active = choice.key;
      busy = true;
      stat.textContent = "Starting…";
      show(await api("start", data));
    } catch (e) {
      busy = false;
      error(e);
    }
  };
  function menu() {
    const list = $("#list"),
      q = $("nav input").value.toLowerCase();
    list.replaceChildren();
    let group;
    for (const card of cards) {
      if (
        ![card.key, card.group, card.label, card.fields[0]?.help]
          .join(" ")
          .toLowerCase()
          .includes(q)
      )
        continue;
      if (group !== card.group) {
        heading(list, card.group);
        group = card.group;
      }
      const b = button(list, card.label, () => choose(card));
      b.dataset.key = card.key;
      b.disabled = busy;
      b.setAttribute("aria-current", String(choice === card));
    }
  }
  $("#source").textContent = ctx.xyz
    ? ctx.xyz.split("\n")[0] +
      " atoms · " +
      (ctx.settings.method || "Quickstep") +
      " · " +
      root
    : root;
  $("nav input").oninput = menu;
  menu();
  choose(cards.find((c) => c.key === (ctx.xyz ? "generate" : "doctor")));
  if (ctx.notice) error(Error(ctx.notice));
  const status = await api("status");
  if (status.folder) show(status);
})().catch((e) => {
  document.querySelector("#status").textContent = e.message;
});
