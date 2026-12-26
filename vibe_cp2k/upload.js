/* Register before the Viewer drop handler. A Viewer owns one active transfer. */
(() => {
  if (window.cp2kFileInput) return;
  window.cp2kFileInput = true;
  const supported = file => /\.(qvf|xyz)$/i.test(file.name);
  let queue = Promise.resolve();
  function enqueue(file) {
    queue = queue.then(() => send(file));
  }
  function read(blob) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onerror = () => reject(reader.error);
      reader.onabort = () => reject(Error("File read cancelled"));
      reader.onload = () => resolve(reader.result.split(",")[1]);
      reader.readAsDataURL(blob);
    });
  }
  const hex = bytes => Array.from(bytes, x => x.toString(16).padStart(2, "0")).join("");
  async function checksum(bytes) {
    return new Uint8Array(await window.crypto.subtle.digest("SHA-256", bytes));
  }
  async function receipt(file) {
    if (file.size < 1024 * 1024 || !window.crypto?.subtle) return null;
    try {
      const key = "cp2k-upload-" + hex(await checksum(new TextEncoder().encode(
        JSON.stringify([file.name, file.size, file.lastModified])
      )));
      const old = localStorage.getItem(key);
      return {
        ticket: old || null,
        save(value) { localStorage.setItem(key, value); },
        forget() { localStorage.removeItem(key); },
      };
    } catch { return null; }
  }
  async function prefix(file, start, progress, stopped) {
    let hash = new Uint8Array(32);
    for (let at = 0; at < start.offset; at += start.block) {
      if (stopped()) throw Error("Upload cancelled");
      const part = file.slice(at, Math.min(at + start.block, start.offset));
      const block = new Uint8Array(hash.length + part.size);
      block.set(hash);
      block.set(new Uint8Array(await part.arrayBuffer()), hash.length);
      hash = await checksum(block);
      progress.value = at + part.size;
    }
    return hex(hash);
  }
  async function send(file) {
    const t = window.trame;
    const call = async (data) => {
      const result = await t.trigger("cp_md_transfer", [data]);
      if (!result || result.error) throw Error(result?.error || "No upload acknowledgement");
      return result;
    };
    let id, panel, saved, paused = false, cancelled = false;
    try {
      // Other formats in a mixed drop still use the host's normal converter.
      if (!supported(file)) {
        await t.trigger("load_file_from_bytes", [await read(file), file.name]);
        return;
      }
      saved = await receipt(file);
      const start = await call({ action: "start", name: file.name, size: file.size,
        persistent: !!saved, ticket: saved?.ticket });
      id = start.id;
      if (saved && start.ticket) {
        try { saved.save(start.ticket); } catch { saved = null; }
      } else saved = null;
      const progress = document.createElement("progress");
      if (file.size > start.block * 2) {
        panel = document.createElement("div");
        panel.style.cssText = "position:fixed;bottom:20px;right:24px;z-index:50000;display:flex;align-items:center;gap:14px;padding:14px;background:white;color:#163453;box-shadow:0 2px 12px #0003;border-radius:8px";
        progress.max = file.size;
        progress.value = 0;
        progress.setAttribute("aria-label", "Upload progress");
        const toggle = document.createElement("button"), cancel = document.createElement("button");
        toggle.textContent = "Pause";
        cancel.textContent = "Cancel";
        toggle.onclick = () => {
          paused = !paused;
          toggle.textContent = paused ? "Resume" : "Pause";
        };
        cancel.onclick = () => { cancelled = true; };
        panel.append(file.name.slice(-48), progress, toggle, cancel);
        document.body.append(panel);
      }
      let offset = start.offset || 0;
      if (offset > 0) {
        progress.setAttribute("aria-label", "Checking previous upload");
        if (offset > file.size || await prefix(file, start, progress, () => cancelled) !== start.prefix) {
          cancelled = true;
          throw Error("File changed since the pause. Select it again to start a new upload.");
        }
        progress.setAttribute("aria-label", "Upload progress");
      }
      while (offset < file.size) {
        let last = 0;
        while (paused && !cancelled) {
          if (Date.now() - last > 60000) {
            const reply = await call({ action: "pause", id });
            if (reply.offset !== offset) throw Error("Upload offset changed");
            last = Date.now();
          }
          await new Promise(resolve => setTimeout(resolve, 150));
        }
        if (cancelled) throw Error("Upload cancelled");
        const part = file.slice(offset, offset + start.block);
        const data = await read(part);
        const reply = await call({ action: "append", id, offset, data });
        if (reply.offset !== offset + part.size) throw Error("Unexpected file offset");
        offset = reply.offset;
        progress.value = offset;
      }
      if (cancelled) throw Error("Upload cancelled");
      if (panel) panel.textContent = "Opening " + file.name.slice(-48);
      await call({ action: "finish", id });
      saved?.forget();
    } catch (error) {
      if (cancelled || !saved) {
        if (id) await call({ action: "cancel", id }).catch(() => {});
        saved?.forget();
      } else if (/Damaged upload checkpoint|Incomplete upload checkpoint|Invalid upload ticket/.test(error.message)) {
        saved.forget();
      }
      t.state.set("status_message", String(error.message || error));
      t.state.flush();
    } finally {
      panel?.remove();
    }
  }
  window.addEventListener("change", (event) => {
    const input = event.target;
    if (input?.id !== "qvf-file-input" || !window.trame) return;
    const file = input.files?.[0];
    if (!file || !supported(file)) return;
    event.stopImmediatePropagation();
    input.value = "";
    enqueue(file);
  }, true);
  if (/Electron/.test(navigator.userAgent)) return;
  window.addEventListener("drop", (event) => {
    const dt = event.dataTransfer;
    if (!window.trame || event.defaultPrevented || !dt ||
        Array.from(dt.types).includes("application/x-vibe-structure")) return;
    const files = Array.from(dt.files);
    if (!files.some(supported)) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    for (const file of files) enqueue(file);
  }, true);
})();
