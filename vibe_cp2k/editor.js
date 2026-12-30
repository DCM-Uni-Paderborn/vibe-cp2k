/* CP2K editor shared by the standalone Sketcher and Trame Viewer. */
(() => {
  "use strict";
  if (window.cp2kStudio) return;
  const node = (tag, text, cls) => {
    const e = document.createElement(tag);
    if (text !== undefined) e.textContent = text;
    if (cls) e.className = cls;
    return e;
  };
  const pathOf = (p, key) => (p ? p + "/" : "") + key;
  // Only identify spans. Input data, comments and preprocessor lines remain literal.
  function read(text) {
    const lines = text.split("\n");
    const root = {
      name: "CP2K_INPUT",
      path: "",
      start: -1,
      end: lines.length,
      entries: [],
      kids: [],
    };
    const nodes = [root],
      stack = [root];
    let problem = "";
    for (let i = 0; i < lines.length; i++) {
      const match = /^(\s*)([^\s!#]+)\s*(.*)$/.exec(lines[i]);
      if (!match || match[2].startsWith("@")) continue;
      const parent = stack.at(-1),
        key = match[2].toUpperCase();
      const raw = match[3];
      let quote = "",
        end = raw.length;
      for (let j = 0; j < raw.length; j++) {
        const c = raw[j];
        if (quote) {
          if (c === quote) quote = "";
        } else if (c === "'" || c === '"') quote = c;
        else if (c === "!" || c === "#") {
          end = j;
          break;
        }
      }
      const arg = raw.slice(0, end).trim(),
        suffix = raw.slice(end);
      const entry = { key, indent: match[1], arg, suffix, start: i, parent };
      if (key === "&END") {
        if (stack.length === 1 || (arg && arg.toUpperCase() !== parent.name))
          problem ||= "Check &END on line " + (i + 1);
        if (stack.length > 1) stack.pop().end = i;
      } else if (key.startsWith("&")) {
        const name = key.slice(1);
        const item = {
          ...entry,
          name,
          path: pathOf(parent.path, name),
          end: lines.length,
          kids: [],
          entries: [],
        };
        parent.kids.push(item);
        stack.push(item);
        nodes.push(item);
      } else parent.entries.push(entry);
    }
    if (stack.length > 1) problem ||= "Missing &END " + stack.at(-1).name;
    return { nodes, lines, problem, root };
  }
  const styles = [
    ".cpstudio{box-sizing:border-box;position:fixed;inset:0;margin:auto;width:min(1250px,96vw);height:min(900px,94vh);max-width:96vw;max-height:94vh;background:#f7f9fc;color:#142938;border:1px solid #8da7bd;padding:0;border-radius:12px;box-shadow:0 12px 64px #0f274960;font:14px/1.45 system-ui;text-align:left;color-scheme:light}",
    ".cpstudio[open]{display:flex;flex-direction:column}.cpstudio::backdrop{background:#1023368a}.cpstudio *{box-sizing:border-box}.cpstudio .bar{display:flex;gap:7px;align-items:center;flex-wrap:wrap;background:white;padding:11px 16px;border-bottom:1px solid #dae2eb}.cpstudio strong{font-size:16px;margin-right:auto}",
    ".cpstudio button,.cpstudio select,.cpstudio input{font:inherit;line-height:1.35;color:#142938;background:white;border:1px solid #bacbd8;border-radius:5px;padding:6px 9px;width:auto;min-width:0;max-width:100%}.cpstudio select{appearance:auto}.cpstudio button{cursor:pointer;white-space:normal;overflow-wrap:anywhere}.cpstudio button:hover{background:#dfedf6}.cpstudio button.active,.cpstudio button.primary{background:#15598c;color:#fff;border-color:#15598c}.cpstudio button:disabled{opacity:.5;cursor:default}.cpstudio :focus-visible{outline:2px solid #2689c8;outline-offset:1px}",
    ".cpstudio .body{display:flex;min-height:0;flex:1}.cpstudio .sidebar{width:26%;min-width:160px;padding:12px;overflow:auto;background:#edf3f8;border-right:1px solid #c9d7e3}.cpstudio .sidebar input{width:100%}.cpstudio .tree button{display:block;text-align:left;width:100%;margin-top:3px;border:0;background:transparent;font:13px/1.4 ui-monospace,monospace}.cpstudio .tree button.active{background:#15598c}.cpstudio .tree button:hover:not(.active){background:#fff}",
    ".cpstudio .fields{flex:1;min-width:0;padding:16px;overflow:auto}.cpstudio .heading{font-weight:650;font-size:15px;overflow-wrap:anywhere;margin:6px 0}.cpstudio .help{font-size:12px;white-space:pre-wrap;overflow-wrap:anywhere;color:#426078;margin:4px 0 7px}.cpstudio .item{border-bottom:1px solid #d5dfe6;margin-bottom:9px;padding-bottom:7px}.cpstudio .row{display:flex;align-items:center;gap:6px;flex-wrap:wrap}.cpstudio .row input,.cpstudio .row select{flex:1;min-width:95px}.cpstudio .more{padding:8px 0}.cpstudio .more button{margin:2px;font-size:13px}",
    ".cpstudio .source{position:relative;background:#102234;min-width:0;flex:1;overflow:hidden}.cpstudio .source pre,.cpstudio .source textarea{position:absolute;inset:0;display:block;margin:0;padding:14px;width:100%;height:100%;white-space:pre;tab-size:2;overflow:auto;resize:none;letter-spacing:normal;word-spacing:0;border:none;border-radius:0;text-align:left;font:13px/21px ui-monospace,Menlo,monospace;box-sizing:border-box}.cpstudio .source pre{pointer-events:none;background:#102234;color:#f4f6fd}.cpstudio .source textarea{background:transparent;color:transparent;caret-color:white;-webkit-text-fill-color:transparent;outline:0}.cpstudio .source textarea::selection{background:#68bafa5e}.cpstudio .source .sec{color:#69d7de}.cpstudio .source .key{color:#8fbdff}.cpstudio .source .comment{color:#9eafbf}.cpstudio .source .directive{color:#f6cb80}",
    ".cpstudio .tips{max-height:105px;overflow:auto;padding:5px 12px;background:#e6f0f8}.cpstudio .tips button{font:12px ui-monospace,monospace;margin:2px}.cpstudio .foot{max-height:110px;overflow:auto;padding:10px 16px;background:white;white-space:pre-wrap;overflow-wrap:anywhere;border-top:1px solid #bacbd8}.cpstudio .bad{color:#9e270a}.cpstudio [hidden]{display:none!important}.cpstudio .filter{width:100%;margin:8px 0}.cpstudio .sub{padding:5px 0}.cpstudio .path{color:#37546c;font:12px ui-monospace,monospace;overflow-wrap:anywhere}.cpstudio .editor{display:flex;flex-direction:column;flex:1;min-width:0}.cpstudio .editor .path{padding:8px 12px}",
  ].join("\n");

  async function open({
    text,
    mode = "Advanced",
    request,
    save,
    values = {},
    resources,
  }) {
    const call = async (data) => {
      const r = await request(data);
      if (!r || r.error)
        throw Error(r?.error || "No response from the local CP2K service");
      return r;
    };
    const info = await call({ action: "start" });
    const original = text,
      box = node("dialog", undefined, "cpstudio");
    box.setAttribute("aria-label", "CP2K input editor");
    const bar = node("div", undefined, "bar"),
      body = node("div", undefined, "body"),
      side = node("div", undefined, "sidebar"),
      tree = node("div", undefined, "tree"),
      fields = node("div", undefined, "fields"),
      foot = node("div", undefined, "foot");
    const error = (message, bad = true) => {
      foot.className = "foot" + (bad ? " bad" : "");
      foot.textContent = String(message);
    };
    const safe =
      (fn) =>
      async (...args) => {
        try {
          await fn(...args);
        } catch (e) {
          error(e.message || e);
        }
      };
    const button = (name, fn, cls) => {
      const b = node("button", name, cls);
      b.type = "button";
      b.onclick = safe(fn);
      return b;
    };
    const input = (name, value = "") => {
      const el = node("input");
      el.value = value;
      el.setAttribute("aria-label", name);
      el.placeholder = name;
      return el;
    };
    const allocation = resources ? { ...resources } : null;
    const changedResources = () =>
      resources &&
      Object.keys(resources).some((k) => resources[k] !== allocation[k]);
    function resourceFields() {
      if (!allocation) return;
      fields.append(node("div", "Local vq allocation", "path"));
      const row = node("div", undefined, "row");
      const summary = node("div", undefined, "help");
      const describe = () => {
        const cpus = allocation.ranks * allocation.threads;
        const memory = allocation.memory * (allocation.perCpu ? cpus : 1);
        summary.textContent =
          cpus +
          " CPUs · " +
          memory +
          " MB requested. Local limit " +
          info.limits[0] +
          " CPUs and " +
          info.limits[1] +
          " MB.";
      };
      for (const [key, name] of Object.entries({
        ranks: "MPI ranks",
        threads: "Threads per rank",
        memory: allocation.perCpu ? "MB per CPU" : "Total MB",
        minutes: "Minutes",
      })) {
        const label = node("label", name, "item"),
          control = input(name, allocation[key]);
        control.type = "number";
        control.step = 1;
        control.min = 1;
        control.style.width = "100%";
        control.oninput = () => {
          allocation[key] = control.valueAsNumber;
          describe();
        };
        label.append(control);
        row.append(label);
      }
      fields.append(row, summary);
      describe();
    }
    const query = input("Find in local CP2K XML");
    const editor = node("div", undefined, "editor"),
      source = node("div", undefined, "source"),
      position = node("div", undefined, "path"),
      tips = node("div", undefined, "tips");
    const overlay = node("pre"),
      code = node("textarea");
    code.spellcheck = false;
    code.wrap = "off";
    code.autocorrect = "off";
    code.autocapitalize = "off";
    code.setAttribute("aria-label", "CP2K source");
    overlay.setAttribute("aria-hidden", "true");
    source.append(overlay, code);
    editor.append(position, source, tips);
    const cache = new Map([["", Promise.resolve(info.root)]]);
    function children(path) {
      if (!cache.has(path))
        cache.set(
          path,
          call({ action: "children", path }).then((x) => x.items),
        );
      return cache.get(path);
    }
    let doc = read(text),
      selected = doc.nodes.find((n) => n.name === "GLOBAL") || doc.root,
      revision = 0,
      seq = 0,
      searchTimer,
      hintTimer;
    const history = [],
      redo = [];
    const sync = () => {
      overlay.scrollTop = code.scrollTop;
      overlay.scrollLeft = code.scrollLeft;
    };
    function paint() {
      const fragment = document.createDocumentFragment();
      for (const line of doc.lines) {
        const m = /^(\s*)([^ \t!#]*)(.*)$/.exec(line);
        fragment.append(
          m[1],
          node(
            "span",
            m[2],
            m[2][0] === "&" ? "sec" : m[2][0] === "@" ? "directive" : "key",
          ),
        );
        const idx = m[3].search(/[!#]/);
        if (idx < 0) fragment.append(m[3]);
        else
          fragment.append(
            m[3].slice(0, idx),
            node("span", m[3].slice(idx), "comment"),
          );
        fragment.append("\n");
      }
      overlay.replaceChildren(fragment);
      sync();
    }
    function edit(next, line = selected.start, record = true) {
      if (record) {
        history.push(text);
        redo.length = 0;
      }
      text = next;
      doc = read(text);
      revision++;
      selected = doc.nodes.find((n) => n.start === line) || doc.root;
      if (code.value !== text) code.value = text;
      if (mode === "Expert") paint();
      if (doc.problem) error(doc.problem);
      else error("Edited locally · Check the input before running", false);
    }
    function go(line) {
      const offset = doc.lines
        .slice(0, line)
        .reduce((s, l) => s + l.length + 1, 0);
      code.focus();
      code.setSelectionRange(offset, offset);
      code.scrollTop = Math.max(0, line * 21 - 52);
      sync();
      complete();
    }
    function replace(start, count, lines, focus = selected.start) {
      const arr = doc.lines.slice();
      arr.splice(start, count, ...lines);
      edit(arr.join("\n"), focus);
      render();
    }
    function add(parent, name, value = "", nested = false) {
      const pad = (parent.indent || "") + (parent === doc.root ? "" : "  ");
      const at =
        parent === doc.root && !doc.lines.at(-1) ? parent.end - 1 : parent.end;
      const lines = [pad + name + (value ? " " + value : "")];
      if (nested) lines.push(pad + "&END " + name.slice(1));
      replace(at, 0, lines, nested ? at : parent.start);
    }
    function link(n, label) {
      const b = button(
        label,
        () => {
          selected = n;
          query.value = "";
          if (mode === "Basic") mode = "Advanced";
          render();
          if (mode === "Expert") go(Math.max(n.start, 0));
        },
        n === selected ? "active" : "",
      );
      b.style.paddingLeft =
        6 + Math.min(5, n.path.split("/").length) * 9 + "px";
      b.title = n.path;
      tree.append(b);
    }
    function treeView() {
      tree.replaceChildren();
      for (const n of doc.nodes) link(n, n.name + (n.arg ? " " + n.arg : ""));
    }
    function describe(spec) {
      if (!spec) return "";
      return [
        spec.kind,
        spec.unit && "unit " + spec.unit,
        spec.default && "default " + spec.default,
        spec.repeats && "repeatable",
        spec.description,
        spec.usage,
      ]
        .filter(Boolean)
        .join(" · ");
    }
    let listId = 0;
    function control(spec, value, options = [], label = spec.name) {
      const keys = Object.keys(spec.options || {});
      if (
        keys.length &&
        !spec.repeats &&
        !String(spec.count).includes("-") &&
        keys.length < 160
      ) {
        const el = node("select");
        el.setAttribute("aria-label", label);
        for (const v of new Set([value, ...keys])) {
          const opt = new Option(v || "Select…", v);
          opt.title = spec.options[v] || "";
          el.append(opt);
        }
        el.value = value;
        return el;
      }
      const el = input(label, value);
      el.placeholder = spec.default || spec.usage || label;
      const suggestions = [...keys, ...options];
      if (suggestions.length) {
        const list = node("datalist");
        list.id = "cpchoices" + ++listId;
        for (const v of suggestions) list.append(new Option(v, v));
        el.setAttribute("list", list.id);
        fields.append(list);
      }
      return el;
    }
    const atomLibrary = async (n) => {
      if (n.name !== "KIND") return {};
      const param = (name) => n.entries.find((e) => e.key === name)?.arg;
      const dft = doc.nodes.find(
        (e) => e.parent === n.parent?.parent && e.name === "DFT",
      );
      const names = (k) =>
        (dft?.entries || [])
          .filter((e) => e.key === k)
          .map((e) => e.arg.replace(/^['"]|['"]$/g, ""));
      return call({
        action: "choices",
        element: param("ELEMENT") || n.arg,
        files: names("BASIS_SET_FILE_NAME"),
        pot: names("POTENTIAL_FILE_NAME")[0] || "",
        basis: (param("BASIS_SET") || "").split(/\s+/).at(-1),
      });
    };
    const options = (key, lib) =>
      ({
        BASIS_SET_FILE_NAME: info.basisFiles,
        POTENTIAL_FILE_NAME: info.potentialFiles,
        BASIS_SET: lib.basis,
        POTENTIAL: lib.potentials,
      })[key] || [];
    function field(n, entry, spec, lib = {}) {
      const label = spec?.name || entry.key;
      const item = node("div", undefined, "item"),
        row = node("div", undefined, "row");
      const el = control(
        spec || { name: label },
        entry.arg,
        options(label, lib),
        label,
      );
      const note = node("div", describe(spec), "help");
      const change = () => {
        if (/[\r\n]/.test(el.value))
          return error("Use the source tab for multiline values.");
        const val = el.value.trim();
        const lines = doc.lines.slice();
        lines[entry.start] =
          entry.indent +
          entry.key +
          (val ? " " + val : "") +
          (entry.suffix ? " " + entry.suffix : "");
        edit(lines.join("\n"));
        render();
      };
      el.onchange = change;
      row.append(el);
      if (!entry.key.startsWith("&"))
        row.append(button("Remove", () => replace(entry.start, 1, [])));
      if (label === "POTENTIAL" && lib.valence?.length)
        note.textContent =
          "Matching valence q" +
          lib.valence.join(", q") +
          " · " +
          note.textContent;
      item.append(node("div", label, "heading"), row, note);
      fields.append(item);
    }
    async function form(n, basic, id) {
      const specs = await children(n.path);
      const lib = await atomLibrary(n);
      const own = n.parent
        ? (await children(n.parent.path)).find((s) => s.name === n.key)
        : null;
      if (id !== seq) return;
      const rows = n.entries.map((e) => [
        e,
        specs.find((s) => s.name === e.key || s.aliases?.includes(e.key)),
      ]);
      const shown = basic
        ? rows.filter(([e, s]) =>
            info.basic.includes(s?.path || pathOf(n.path, e.key)),
          )
        : rows;
      const param =
        own &&
        own.kind !== "section" &&
        (!basic || info.basic.includes(own.path));
      if (basic && !shown.length && !param) return;
      fields.append(
        node(
          "div",
          (n.path || "CP2K_INPUT") + (n.arg ? " · " + n.arg : ""),
          "path",
        ),
      );
      if (own && !basic) fields.append(node("p", own.description, "help"));
      if (param) field(n, n, own);
      if (!basic && n.parent && !["CELL", "COORD"].includes(n.name)) {
        if (own?.repeats)
          fields.append(
            button("Duplicate section", () =>
              replace(
                n.end + 1,
                0,
                doc.lines.slice(n.start, n.end + 1),
                n.end + 1,
              ),
            ),
          );
        fields.append(
          button("Remove section", () =>
            replace(n.start, n.end - n.start + 1, [], n.parent.start),
          ),
        );
      }
      if (n.name === "COORD" || n.name === "CELL") {
        fields.append(
          node(
            "div",
            "Linked to the active geometry. Change it in the main structure controls.",
            "help",
          ),
        );
        return;
      }
      if (shown.length)
        fields.append(node("p", basic ? "" : "Existing entries", "heading"));
      for (const [entry, spec] of shown) field(n, entry, spec, lib);
      if (basic) return;
      const filter = input("Filter keywords and subsections");
      filter.className = "filter";
      const available = node("div", undefined, "more"),
        detail = node("div", undefined, "sub");
      fields.append(filter, detail, available);
      const permitted = specs.filter(
        (s) =>
          s.repeats ||
          (!n.kids.some((k) => k.key === s.name) &&
            !rows.some(([e, r]) => (r?.name || e.key) === s.name)),
      );
      function pick(s) {
        detail.replaceChildren(
          node("div", s.name, "heading"),
          node("div", describe(s), "help"),
        );
        const sub = s.name.startsWith("&"),
          row = node("div", undefined, "row");
        const el =
          s.kind === "section" ? null : control(s, "", options(s.name, lib));
        if (el) row.append(el);
        row.append(
          button(
            sub ? "Add section" : "Add keyword",
            () => {
              let v = el?.value.trim() || "";
              if (!v && !sub && s.kind !== "logical")
                return error("Enter a value for " + s.name);
              if (!sub && !v) v = "T";
              if (s.name === "DEFAULT_KEYWORD") add(n, v);
              else add(n, s.name, v, sub);
            },
            "primary",
          ),
        );
        detail.append(row);
        if (el) el.focus();
      }
      const show = () => {
        available.replaceChildren();
        const q = filter.value.toUpperCase();
        for (const s of permitted)
          if (
            !q ||
            s.name.includes(q) ||
            s.aliases.some((a) => a.includes(q))
          ) {
            const b = button(s.name, () => pick(s));
            b.title = describe(s);
            available.append(b);
          }
      };
      filter.oninput = show;
      show();
    }
    const render = safe(async () => {
      const id = ++seq,
        expert = mode === "Expert";
      for (const b of tabs)
        b.className = b.textContent === mode ? "active" : "";
      fields.hidden = expert;
      editor.hidden = !expert;
      if (!query.value) treeView();
      if (expert) {
        code.value = text;
        paint();
        complete();
        return;
      }
      const top = fields.scrollTop;
      fields.replaceChildren();
      if (doc.problem) {
        fields.append(node("p", doc.problem + " · Repair in Expert mode."));
        return;
      }
      if (mode === "Basic") {
        resourceFields();
        for (const n of doc.nodes) {
          await form(n, true, id);
          if (id !== seq) return;
        }
      } else await form(selected, false, id);
      fields.scrollTop = top;
    });
    let searching = 0;
    async function search(offset = 0) {
      const id = ++searching,
        q = query.value.trim();
      if (!q) {
        treeView();
        return;
      }
      const result = await call({ action: "search", query: q, offset });
      if (id !== searching) return;
      tree.replaceChildren(node("p", result.total + " matches", "help"));
      for (const s of result.items) {
        const b = button(s.path, async () => {
          const parts = s.path.split("/"),
            key = parts.pop();
          let parent = doc.root;
          for (const name of parts) {
            const matches = parent.kids.filter((n) => n.name === name);
            if (matches.length > 1) {
              const near = matches.find(
                (n) => selected.start >= n.start && selected.start <= n.end,
              );
              if (!near)
                return error(
                  "Select the correct " +
                    name +
                    " instance in the section tree first.",
                );
              parent = near;
            } else if (!matches.length) {
              selected = parent;
              mode = "Advanced";
              query.value = "";
              await render();
              error(
                "First add &" +
                  name +
                  " under " +
                  (parent.path || "CP2K_INPUT") +
                  ". " +
                  describe(s),
                false,
              );
              return;
            } else parent = matches[0];
          }
          selected = parent.kids.find((n) => n.key === key) || parent;
          mode = "Advanced";
          query.value = "";
          await render();
          const f = fields.querySelector(".filter");
          if (f && selected === parent) {
            f.value = key;
            f.dispatchEvent(new Event("input"));
            fields.querySelector(".more button")?.click();
          }
          fields.querySelector("[aria-label='" + key + "']")?.focus();
          error(describe(s), false);
        });
        b.title = describe(s);
        tree.append(b);
      }
      if (offset > 0)
        tree.append(button("Previous", () => search(offset - 35)));
      if (result.total > offset + result.items.length)
        tree.append(button("Next", () => search(offset + 35)));
    }
    query.oninput = () => {
      clearTimeout(searchTimer);
      searching++;
      searchTimer = setTimeout(
        safe(() => search()),
        150,
      );
    };
    let completion = 0;
    const complete = safe(async () => {
      const token = ++completion;
      const cursor = code.selectionStart,
        left = text.slice(0, cursor),
        line = left.split("\n").length - 1;
      const branch =
        doc.nodes.filter((n) => n.start < line && n.end >= line).at(-1) ||
        doc.root;
      position.textContent =
        (branch.path || "CP2K_INPUT") +
        " · line " +
        (line + 1) +
        " · Ctrl+Space for suggestions";
      const lineText = left.slice(left.lastIndexOf("\n") + 1).trimStart();
      const specs = await children(branch.path);
      if (token !== completion) return;
      const key = lineText.split(/\s+/)[0].toUpperCase(),
        spec = specs.find((s) => s.name === key || s.aliases.includes(key));
      const value = /\s/.test(lineText);
      const prefix = value ? lineText.split(/\s/).at(-1) : lineText;
      const opts = value
        ? Object.keys(spec?.options || {})
        : specs.map((s) => s.name);
      if (value) opts.push(...options(key, await atomLibrary(branch)));
      if (token !== completion) return;
      tips.replaceChildren();
      if (!value && branch.parent) opts.unshift("&END " + branch.name);
      if (spec) tips.append(node("div", describe(spec), "help"));
      for (const option of opts
        .filter((x) => x.startsWith(prefix.toUpperCase()))
        .slice(0, 40)) {
        const b = button(option, () => {
          const block =
            option.startsWith("&") && !option.startsWith("&END") && !value;
          const pad = /^\s*/.exec(doc.lines[line])[0];
          const insert =
            option +
            (block
              ? "\n" + pad + "  \n" + pad + "&END " + option.slice(1)
              : " ");
          const start = cursor - prefix.length;
          edit(
            text.slice(0, start) + insert + text.slice(code.selectionEnd),
            branch.start,
          );
          const at =
            start + (block ? option.length + pad.length + 3 : insert.length);
          code.focus();
          code.setSelectionRange(at, at);
          sync();
          complete();
          treeView();
        });
        b.title =
          spec?.options?.[option] ||
          describe(specs.find((s) => s.name === option));
        tips.append(b);
      }
    });
    code.oninput = () => {
      edit(code.value);
      treeView();
      clearTimeout(hintTimer);
      hintTimer = setTimeout(complete, 90);
    };
    code.onscroll = sync;
    code.onclick = complete;
    code.onkeyup = (e) => {
      if (e.key.startsWith("Arrow")) complete();
    };
    code.onkeydown = (e) => {
      if (e.key === " " && e.ctrlKey) {
        e.preventDefault();
        complete();
      }
      if (e.key === "Tab" && !e.shiftKey) {
        e.preventDefault();
        code.setRangeText("  ", code.selectionStart, code.selectionEnd, "end");
        code.oninput();
      }
    };
    const tabs = ["Basic", "Advanced", "Expert"].map((m) =>
      button(m, () => {
        mode = m;
        render();
      }),
    );
    const close = () => box.close();
    const undo = (from, to) => {
      if (!from.length) return;
      to.push(text);
      edit(from.pop(), selected.start, false);
      render();
    };
    const apply = button(
      "Apply to calculation",
      async () => {
        if (doc.problem) throw Error(doc.problem);
        const old = revision;
        const result = await call({ action: "commit", text, original, values });
        if (old !== revision) return;
        if (
          result.values.method === "Template" &&
          values.method !== "Template" &&
          apply.dataset.ack !== String(old)
        ) {
          apply.dataset.ack = String(old);
          apply.textContent = "Apply linked template";
          error(
            "These edits require a linked template. Applying keeps your native sections, cell and coordinate links. The original guided settings remain available under METHOD.",
            false,
          );
          return;
        }
        if (allocation) {
          const { ranks, threads, memory, minutes, perCpu } = allocation;
          if (
            ![ranks, threads, memory, minutes].every(
              (n) => Number.isSafeInteger(n) && n > 0,
            )
          )
            throw Error("Resources must be positive integers");
          if (
            ranks * threads > info.limits[0] ||
            memory * (perCpu ? ranks * threads : 1) > info.limits[1]
          )
            throw Error("Allocation exceeds the local vq limit");
          result.resources = allocation;
          if (changedResources())
            result.message =
              "Updated local resources. " +
              (result.message === "No changes." ? "" : result.message);
        }
        await save(result);
        close();
      },
      "primary",
    );
    const discard = button("Close", () => {
      if (
        (original !== text || changedResources()) &&
        discard.dataset.ack !== String(revision)
      ) {
        discard.dataset.ack = String(revision);
        discard.textContent = "Discard edits";
        error("There are unapplied edits.");
        return;
      }
      close();
    });
    bar.append(
      node("strong", "CP2K · " + info.revision),
      ...tabs,
      button("Undo", () => undo(history, redo)),
      button("Redo", () => undo(redo, history)),
      button("Check input", async () => {
        const v = revision;
        error("Checking with local CP2K…", false);
        const r = await call({ action: "check", text });
        if (v === revision) error(r.message, false);
      }),
      button("Export .inp", () => {
        const a = node("a");
        a.href = URL.createObjectURL(new Blob([text], { type: "text/plain" }));
        a.download = "calculation.inp";
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 1000);
      }),
      apply,
      discard,
    );
    const protocols = Object.entries(info.response || {})
      .map(([key, mode]) => key.toUpperCase() + " · " + mode);
    side.append(query);
    if (protocols.length) side.append(node("div", "Local CP2K — " + protocols.join(" / "), "help"));
    side.append(tree);
    body.append(side, fields, editor);
    box.append(node("style", styles), bar, body, foot);
    box.oncancel = (e) => {
      e.preventDefault();
      discard.click();
    };
    box.onclose = () => box.remove();
    box.addEventListener("keydown", (event) => event.stopPropagation());
    const container =
      document.querySelector(
        ".v-dialog.v-overlay--active .v-overlay__content",
      ) || document.body;
    container.append(box);
    box.showModal();
    error(
      "Linked to the current geometry. Changes stay local until applied.",
      false,
    );
    await render();
  }
  window.cp2kStudio = { open, read };
  document.addEventListener("click", (event) => {
    const button = event.target.closest(".cp-studio-launch");
    if (button && window.trame)
      window.cp2kViewerOpen(button.textContent.trim().split(" ")[0]);
  });
  window.cp2kViewerOpen = async (mode) => {
    const t = window.trame,
      request = (data) => t.trigger("cp_studio", [data]);
    try {
      if (mode === "Subsystems") return await window.cp2kRegions(request);
      const session = await request({ action: "current" });
      if (!session || session.error)
        throw Error(session?.error || "Cannot load the current input");
      await open({
        ...session,
        mode,
        request,
        save: async (result) => {
          const reply = await request({
            action: "save",
            original: session.text,
            values: result.values,
            resources: result.resources,
            message: result.message,
          });
          if (reply?.error) throw Error(reply.error);
        },
      });
    } catch (e) {
      t.state.set("cp_check_result", String(e.message || e));
      t.state.flush();
    }
  };
})();
