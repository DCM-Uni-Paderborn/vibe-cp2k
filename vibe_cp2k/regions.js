/* A structure is a snapshot. The host checks it again before applying the selection. */
(() => {
  "use strict";
  if (window.cp2kRegions) return;
  window.cp2kRegions = async (request) => {
    const call = async (payload) => {
      const result = await request(payload);
      if (!result || result.error)
        throw Error(result?.error || "No response from the host");
      return result;
    };
    const scene = await call({ action: "regions" });
    const { xyz, symbols, values, revision, bonds } = scene;
    const all = xyz.map((_, i) => i + 1);
    function ids(text) {
      const out = new Set();
      for (const token of text
        .trim()
        .split(/[\s,]+/)
        .filter(Boolean)) {
        if (!/^\d+(-\d+)?$/.test(token))
          throw Error("Use atom numbers or ranges such as 1-3, 5");
        const [i, j = i] = token.split("-").map(Number);
        if (i < 1 || j < i || j > all.length)
          throw Error("Index outside this structure");
        for (let k = i; k <= j; k++) out.add(k);
      }
      return [...out];
    }
    const el = (tag, parent, label, cls) => {
      const e = document.createElement(tag);
      if (parent) parent.append(e);
      if (label !== undefined) e.textContent = label;
      if (cls) e.className = cls;
      return e;
    };
    const box = el("dialog", null, undefined, "cpRegions");
    box.setAttribute("aria-label", "CP2K subsystems");
    const style = el("style", box);
    style.textContent = `
    .cpRegions{box-sizing:border-box;width:min(1080px,96vw);height:min(740px,94vh);margin:auto;border:none;border-radius:12px;padding:0;background:#f4f7fa;color:#173044;font:14px/1.45 system-ui;overflow:auto}
    .cpRegions[open]{display:flex;flex-direction:column}.cpRegions::backdrop{background:#0b1c3390}
    .cpRegions *{box-sizing:border-box}.cpRegions .grid{flex:1;min-height:0;display:grid;grid-template-columns:55% 45%}
    .cpRegions .row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;padding:6px 0}
    .cpRegions header,.cpRegions footer{background:white;padding:10px 18px}.cpRegions strong{font-size:16px;margin-right:auto}
    .cpRegions .pane{overflow:auto;padding:16px}.cpRegions canvas{display:block;width:100%;height:auto;touch-action:none;background:#112535;border-radius:8px;cursor:crosshair}
    .cpRegions input,.cpRegions button,.cpRegions select,.cpRegions textarea{border:1px solid #9db1c1;background:white;color:#142938;border-radius:5px;font:inherit;line-height:1.35;padding:6px;max-width:100%;width:100%;appearance:auto}
    .cpRegions textarea{font:12px/1.4 monospace;min-height:76px}.cpRegions button{width:auto;cursor:pointer}.cpRegions button.cta{background:#116090;color:white;border-color:#116090}
    .cpRegions label{display:block;flex:1;min-width:72px;margin:6px 0}.cpRegions .note{font-size:13px;color:#425f75;white-space:pre-wrap;overflow-wrap:anywhere}
    .cpRegions .issue{color:#a5361e;flex:1;overflow-wrap:anywhere;white-space:pre-wrap;max-height:92px;overflow:auto}
    .cpRegions .cut{padding:10px;background:white;margin:6px 0;border-radius:6px}
    .cpRegions button:focus-visible,.cpRegions input:focus-visible,.cpRegions canvas:focus-visible{outline:2px solid #298bbd}
    @media(max-width:720px){.cpRegions .grid{display:block;overflow:auto}.cpRegions .pane{overflow:visible}.cpRegions footer{padding:4px 10px}}
    `;
    const head = el("header", box),
      bar = el("div", head, undefined, "row");
    el("strong", bar, "CP2K · Subsystems");
    const body = el("div", box, undefined, "grid"),
      left = el("div", body, undefined, "pane"),
      right = el("div", body, undefined, "pane");
    const bottom = el("footer", box),
      actions = el("div", bottom, undefined, "row"),
      message = el("div", actions, "", "issue");
    message.setAttribute("role", "status");
    const safe =
      (fn) =>
      async (...args) => {
        message.textContent = "";
        try {
          await fn(...args);
        } catch (e) {
          message.textContent = e.message || String(e);
        }
      };
    function button(parent, name, fn, primary = false) {
      const b = el("button", parent, name, primary ? "cta" : "");
      b.type = "button";
      b.onclick = safe(fn);
      return b;
    }
    function field(parent, name, value, fn, choices) {
      const label = el("label", parent, name);
      const e = el(
        choices === "area" ? "textarea" : choices ? "select" : "input",
        label,
      );
      e.setAttribute("aria-label", name);
      if (Array.isArray(choices))
        for (const item of choices) el("option", e, item).value = item;
      e.value = value ?? "";
      e.onchange = safe(() => {
        e.setCustomValidity("");
        try {
          fn(e.value);
        } catch (error) {
          e.setCustomValidity(error.message);
          throw error;
        }
      });
      return e;
    }
    const row = (p) => el("div", p, undefined, "row");
    const note = (p, t) => el("div", p, t, "note");
    const num = (s) => {
      if (!s.trim() || !Number.isFinite(Number(s)))
        throw Error("Supply a finite number");
      return Number(s);
    };
    const integer = (s) => {
      const x = num(s);
      if (!Number.isInteger(x))
        throw Error("Supply an integer charge or multiplicity");
      return x;
    };
    let method = ["QMMM", "MIXED", "EMBED"].includes(values.method)
      ? values.method
      : "QMMM";
    const json = (s, d) => (s ? JSON.parse(s) : d);
    let qm = ids(values.qm_atoms || ""),
      active = 0,
      mode = "Atoms",
      start = null;
    const q = {
      qm_charge: values.qm_charge ?? 0,
      qm_boundary: values.qm_boundary || "Manual",
      qm_caps: values.qm_caps || "C–C only",
      qm_mult: values.qm_mult ?? 1,
      coupling: values.coupling || "NONE",
      potential: values.potential || "Water · flexible",
      lj: values.lj || "",
    };
    const cuts = (values.qm_links || "")
      .split("\n")
      .filter((s) => s.trim())
      .map((s) => {
        const [a, b, alpha, cap = "H", fist = "1", couple = "1"] = s
          .trim()
          .split(/\s+/);
        return { i: Number(a), j: Number(b), alpha, cap, fist, couple };
      });
    let groups = json(values.embed_indices, [[], []]),
      charges = json(values.embed_charges, []),
      spins = json(values.embed_multiplicities, []),
      cluster = values.embed_cluster || "",
      source = values.embed_source || "";
    let parts = [values.mix_first, values.mix_second].map((s) =>
      json(s, { method: "Quickstep" }),
    );
    parts.push(...json(values.mix_more, []));
    let weight = values.mix_fraction || "0.5",
      weights = values.mix_weights || "";
    function selected() {
      if (method === "QMMM") return qm;
      if (method === "MIXED") return parts[active].atoms ?? all;
      return groups[active];
    }
    function assign(indices) {
      if (method === "QMMM") qm = indices;
      else if (method === "MIXED") parts[active].atoms = indices;
      else groups[active] = indices;
      start = null;
      render();
    }
    function change(next) {
      method = next;
      active = 0;
      mode = "Atoms";
      start = null;
      render();
    }
    for (const key of ["QMMM", "MIXED", "EMBED"])
      button(bar, key, () => change(key));
    const canvas = el("canvas", left);
    canvas.width = 1080;
    canvas.height = 732;
    canvas.setAttribute(
      "aria-label",
      "Rotate structure by dragging. Click an atom to change its selection.",
    );
    const ctx = canvas.getContext("2d");
    let yaw = -0.35,
      pitch = 0.17,
      zoom = 1,
      points = [],
      drag;
    const center = [0, 1, 2].map((k) =>
      xyz.reduce((a, v) => a + v[k] / xyz.length, 0),
    );
    const radius = xyz.reduce(
      (r, p) => Math.max(r, Math.hypot(...p.map((x, k) => x - center[k]))),
      1,
    );
    const tools = row(left);
    button(tools, "Reset view", () => {
      yaw = -0.35;
      pitch = 0.17;
      zoom = 1;
      draw();
    });
    for (const name of ["XY", "XZ", "YZ"])
      button(tools, name, () => {
        yaw = name === "YZ" ? Math.PI / 2 : 0;
        pitch = name === "XZ" ? Math.PI / 2 : 0;
        draw();
      });
    button(tools, "−", () => {
      zoom = Math.max(0.15, zoom / 1.3);
      draw();
    });
    button(tools, "+", () => {
      zoom = Math.min(30, zoom * 1.3);
      draw();
    });
    const hint = note(left, "");
    note(
      left,
      scene.charges
        ? "Bonds and charges from the topology. Orange lines mark explicit links. Review generated cuts and charges in the input preview."
        : "Drag to rotate. Blue marks the selected atoms. Orange lines mark links. Thin bonds are distance estimates. Confirm cuts against your topology.",
    );
    const status = note(left, "");
    const selection = field(left, "Ordered atom numbers", "", (s) =>
      assign(ids(s)),
    );
    const picks = row(left);
    button(picks, "Select all", () => assign([...all]));
    button(picks, "Clear", () => assign([]));
    button(picks, "Invert", () => {
      const set = new Set(selected());
      assign(all.filter((i) => !set.has(i)));
    });
    function draw() {
      const sel = new Set(selected()),
        scale = (315 * zoom) / radius;
      points = xyz.map((p, k) => {
        const [x, y, z] = p.map((x, j) => x - center[j]);
        const t = z * Math.cos(yaw) - x * Math.sin(yaw);
        return {
          id: k + 1,
          x: 540 + scale * (x * Math.cos(yaw) + z * Math.sin(yaw)),
          y: 366 - scale * (y * Math.cos(pitch) - t * Math.sin(pitch)),
          z: t * Math.cos(pitch) + y * Math.sin(pitch),
        };
      });
      ctx.clearRect(0, 0, 1080, 732);
      function line(i, j, col, width) {
        const a = points[i - 1],
          b = points[j - 1];
        if (!a || !b) return;
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.strokeStyle = col;
        ctx.lineWidth = width;
        ctx.stroke();
      }
      for (const [i, j, r] of bonds)
        if (
          Math.hypot(...xyz[i - 1].map((x, k) => x - xyz[j - 1][k])) <
          r + 0.01
        )
          line(i, j, "#678399", 4);
      if (method === "QMMM") for (const c of cuts) line(c.i, c.j, "#ffab47", 9);
      const size = xyz.length < 75 ? 30 : xyz.length < 400 ? 15 : 7;
      for (const p of [...points].sort((a, b) => a.z - b.z)) {
        ctx.fillStyle = sel.has(p.id) ? "#2787d3" : "#d4e0ea";
        ctx.strokeStyle = start === p.id ? "#ffab47" : "#19354a";
        ctx.lineWidth = start === p.id ? 7 : 2;
        ctx.beginPath();
        ctx.arc(p.x, p.y, size, 0, 2 * Math.PI);
        ctx.fill();
        ctx.stroke();
        if (size >= 15) {
          ctx.fillStyle = sel.has(p.id) ? "white" : "#0e293a";
          ctx.textAlign = "center";
          ctx.font = size > 15 ? "bold 21px system-ui" : "14px system-ui";
          ctx.fillText(symbols[p.id - 1] + p.id, p.x, p.y + 6);
        }
      }
      hint.textContent =
        mode === "Links"
          ? start
            ? "Pick the other end of the cut"
            : "Pick one QM and one MM atom"
          : "Click atoms to add or remove them";
      status.textContent =
        sel.size +
        " / " +
        symbols.length +
        " atoms · " +
        scene.axes +
        " · total charge " +
        scene.charge;
    }
    function closest(e) {
      const r = canvas.getBoundingClientRect();
      let best = 38,
        id = null;
      for (const p of points) {
        const d = Math.hypot(
          ((e.clientX - r.left) * 1080) / r.width - p.x,
          ((e.clientY - r.top) * 732) / r.height - p.y,
        );
        if (d <= best) {
          id = p.id;
          best = d;
        }
      }
      return id;
    }
    canvas.onpointerdown = (e) => {
      drag = [e.clientX, e.clientY, yaw, pitch];
      canvas.setPointerCapture(e.pointerId);
    };
    canvas.onpointermove = (e) => {
      if (!drag) {
        const k = closest(e);
        canvas.title = k
          ? symbols[k - 1] +
            k +
            " · " +
            xyz[k - 1].map((x) => x.toFixed(3)).join(", ") +
            " Å"
          : "";
        return;
      }
      yaw = drag[2] + (e.clientX - drag[0]) * 0.012;
      pitch = drag[3] + (e.clientY - drag[1]) * 0.012;
      draw();
    };
    function link(i, j) {
      if (!qm.includes(i)) [i, j] = [j, i];
      if (!qm.includes(i) || qm.includes(j) || cuts.some((c) => c.j === j))
        throw Error("Choose one QM and one unused MM site");
      cuts.push({ i, j, alpha: "1.4", cap: "H", fist: "1", couple: "1" });
      render();
    }
    canvas.onpointercancel = () => {
      drag = null;
    };
    canvas.onpointerup = safe((e) => {
      const old = drag;
      drag = null;
      if (!old || Math.hypot(e.clientX - old[0], e.clientY - old[1]) > 4)
        return;
      const i = closest(e);
      if (!i) return;
      if (mode === "Links") {
        if (start) {
          const j = start;
          start = null;
          link(j, i);
        } else {
          start = i;
          draw();
        }
      } else
        assign(
          selected().includes(i)
            ? selected().filter((k) => k !== i)
            : [...selected(), i],
        );
    });
    function render() {
      selection.setCustomValidity("");
      selection.value = selected().join(" ");
      for (const b of bar.querySelectorAll("button"))
        b.classList.toggle("cta", b.textContent === method);
      draw();
      right.replaceChildren();
      if (method === "QMMM") {
        el("strong", right, "Quantum region");
        if (scene.charges)
          note(right, "Topology charge on selected atoms: " +
            qm.reduce((s, i) => s + scene.charges[i - 1], 0).toFixed(5) + " e");
        const line = row(right);
        field(line, "Charge", q.qm_charge, (s) => (q.qm_charge = s));
        field(line, "Multiplicity", q.qm_mult, (s) => (q.qm_mult = s));
        field(line, "Coupling", q.coupling, (s) => (q.coupling = s), [
          "NONE",
          "GAUSS",
          "COULOMB",
        ]);
        field(
          right,
          "MM potential",
          q.potential,
          (s) => {
            q.potential = s;
            render();
          },
          [
            ...new Set([
              "Water · flexible",
              "Lennard-Jones",
              "Custom MM",
              q.potential,
            ]),
          ],
        );
        if (q.potential === "Lennard-Jones")
          field(
            right,
            "Element · ε (K) · σ (Å) · charge (e)",
            q.lj,
            (s) => (q.lj = s),
            "area",
          );
        el("strong", right, "IMOMM boundary");
        if (scene.charges)
          field(right, "Automatic cuts · review single bonds and scales", q.qm_boundary,
            (s) => (q.qm_boundary = s),
            ["Manual", "Auto links", "Auto links and integer charge", "Auto links and balance charges"]);
        if (scene.charges)
          field(right, "H caps · single bonds only", q.qm_caps, (s) => (q.qm_caps = s),
            ["C–C only", "From geometry · C N O S Si P"]);
        const toggle = row(right);
        for (const m of ["Atoms", "Links"])
          button(
            toggle,
            "Pick " + m.toLowerCase(),
            () => {
              mode = m;
              start = null;
              render();
            },
            mode === m,
          );
        note(
          right,
          "Link distance = bond length / α. Review α, capping element and both MM charge factors. Default factors leave the MM charge unchanged.",
        );
        const set = new Set(qm);
        const suggestions = bonds.filter(
          ([i, j]) =>
            set.has(i) !== set.has(j) &&
            !cuts.some((c) => [i, j].includes(c.j)),
        );
        const suggested = row(right);
        for (const [i, j, r] of suggestions.slice(0, 30))
          button(
            suggested,
            "Cut " + i + "–" + j + " · " + r.toFixed(2) + " Å",
            () => link(i, j),
          );
        if (suggestions.length > 30)
          note(
            right,
            "Showing 30 possible cuts. Pick a pair directly to add others.",
          );
        for (const c of cuts) {
          const item = el("div", right, undefined, "cut");
          const title = row(item);
          el("strong", title, "QM " + c.i + " → MM " + c.j);
          button(title, "Remove", () => {
            cuts.splice(cuts.indexOf(c), 1);
            render();
          });
          const options = row(item);
          for (const [k, name] of [
            ["cap", "Cap"],
            ["alpha", "α"],
            ["fist", "FIST"],
            ["couple", "QM/MM"],
          ])
            field(options, name, c[k], (s) => (c[k] = s));
        }
      } else {
        const mixed = method === "MIXED",
          tabs = row(right),
          count = mixed ? parts.length : groups.length;
        for (let i = 0; i < count; i++)
          button(
            tabs,
            (mixed ? "Component " : "Subsystem ") + (i + 1),
            () => {
              active = i;
              render();
            },
            i === active,
          );
        if (mixed) {
          const part = parts[active];
          button(tabs, "Add component", () => {
            parts.push({ method: "Quickstep" });
            active = parts.length - 1;
            weights = "";
            render();
          });
          if (parts.length > 2)
            button(tabs, "Remove component", () => {
              parts.splice(active, 1);
              active = 0;
              weights = "";
              render();
            });
          if (parts.length > 2 || weights)
            field(right, "Weights in component order · sum to one", weights, (s) => (weights = s));
          else field(
            right,
            "First component weight (0–1)",
            weight,
            (s) => (weight = s),
          );
          field(
            right,
            "Method",
            part.method || "Quickstep",
            (s) => {
              part.method = s;
              render();
            },
            ["Quickstep", "FIST", "NNP", "QMMM"],
          );
          const line = row(right);
          field(
            line,
            "Component charge",
            part.charge ?? scene.charge,
            (s) => (part.charge = s),
          );
          field(
            line,
            "Multiplicity",
            part.multiplicity ?? scene.multiplicity,
            (s) => (part.multiplicity = s),
          );
          if (part.method === "FIST") {
            field(
              right,
              "Potential",
              part.potential || "Water · flexible",
              (s) => {
                part.potential = s;
                render();
              },
              [
                ...new Set(
                  [
                    "Water · flexible",
                    "Lennard-Jones",
                    "MACE",
                    "DeepMD",
                    part.potential,
                  ].filter(Boolean),
                ),
              ],
            );
            if (part.potential === "Lennard-Jones")
              field(
                right,
                "Element · ε (K) · σ (Å) · charge (e)",
                part.lj,
                (s) => (part.lj = s),
                "area",
              );
          }
          note(
            right,
            "The groups may overlap. Together they must cover the whole structure. Nested QM/MM settings use local component numbering.",
          );
          const extra = { ...part };
          for (const k of [
            "method",
            "charge",
            "multiplicity",
            "atoms",
            "lj",
            "potential",
          ])
            delete extra[k];
          field(
            right,
            "Additional component settings (JSON)",
            JSON.stringify(extra, null, 2),
            (s) => {
              const parsed = JSON.parse(s);
              if (
                !parsed ||
                Array.isArray(parsed) ||
                typeof parsed !== "object"
              )
                throw Error("Expected settings object");
              for (const k of Object.keys(extra)) delete part[k];
              Object.assign(part, parsed);
              render();
            },
            "area",
          );
        } else {
          button(tabs, "Add", () => {
            groups.push([]);
            active = groups.length - 1;
            render();
          });
          if (groups.length > 1)
            button(tabs, "Remove", () => {
              groups.splice(active, 1);
              charges.splice(active, 1);
              spins.splice(active, 1);
              cluster = "";
              active = 0;
              render();
            });
          note(
            right,
            "Without a template, cover every atom exactly once. Fragment spins are aligned. Select high-level fragments by subsystem number. With a native template, use FORCE_EVAL order and allow repeated atoms across groups.",
          );
          if (!source) {
            field(right, "High-level fragments · default last", cluster,
              (s) => (cluster = s));
            field(right, "Multiplicity of this fragment", spins[active] ?? 1,
              (s) => (spins[active] = s));
          }
          field(
            right,
            "DFT charge · blank keeps native",
            charges[active],
            (s) => (charges[active] = s.trim() ? s : null),
          );
          field(
            right,
            "Native EMBED input (optional)",
            source,
            (s) => (source = s),
            "area",
          ).rows = 11;
        }
      }
    }
    function changes() {
      if (method === "QMMM")
        return {
          ...q,
          method,
          qm_charge: integer(String(q.qm_charge)),
          qm_mult: integer(String(q.qm_mult)),
          qm_atoms: qm.join(" "),
          qm_links: cuts
            .map((c) =>
              [
                c.i,
                c.j,
                num(c.alpha),
                c.cap.trim(),
                num(c.fist),
                num(c.couple),
              ].join(" "),
            )
            .join("\n"),
        };
      if (method === "MIXED")
        return {
          method,
          mix_first: JSON.stringify(parts[0]),
          mix_second: JSON.stringify(parts[1]),
          mix_more: JSON.stringify(parts.slice(2)),
          mix_weights: weights,
          mix_fraction: String(num(String(weight))),
        };
      return {
        method,
        embed_source: source,
        embed_map: "Rebuild",
        embed_cluster: source ? "" : cluster,
        embed_multiplicities: source ? "" : JSON.stringify(
          groups.map((g, i) => integer(String(spins[i] ?? 1))),
        ),
        embed_indices: JSON.stringify(groups),
        embed_charges: JSON.stringify(
          groups.map((g, i) =>
            charges[i] == null ? null : integer(String(charges[i])),
          ),
        ),
      };
    }
    const save = button(
      actions,
      "Apply subsystems",
      async () => {
        if (box.querySelector(":invalid"))
          throw Error("Correct invalid entries before applying.");
        save.disabled = true;
        try {
          await call({ action: "apply_regions", revision, changes: changes() });
          box.close();
        } finally {
          save.disabled = false;
        }
      },
      true,
    );
    button(actions, "Cancel", () => box.close());
    box.onclose = () => box.remove();
    box.addEventListener("keydown", (e) => e.stopPropagation());
    render();
    (
      document.querySelector(
        ".v-dialog.v-overlay--active .v-overlay__content",
      ) || document.body
    ).append(box);
    box.showModal();
  };
})();
