/* Capture the regular Viewer chooser before its whole-file FileReader. */
(() => {
  if (window.cp2kFileInput) return;
  window.cp2kFileInput = true;
  async function send(file) {
    const t = window.trame;
    const call = async (data) => {
      const result = await t.trigger("cp_md_transfer", [data]);
      if (!result || result.error) throw Error(result?.error || "No upload acknowledgement");
      return result;
    };
    let id;
    try {
      const start = await call({ action: "start", name: file.name, size: file.size });
      id = start.id;
      let offset = 0;
      while (offset < file.size) {
        const part = file.slice(offset, offset + start.block);
        const data = await new Promise((resolve, reject) => {
          const reader = new FileReader();
          reader.onerror = () => reject(reader.error);
          reader.onabort = () => reject(Error("File read cancelled"));
          reader.onload = () => resolve(reader.result.split(",")[1]);
          reader.readAsDataURL(part);
        });
        const reply = await call({ action: "append", id, offset, data });
        if (reply.offset !== offset + part.size) throw Error("Unexpected file offset");
        offset = reply.offset;
      }
      await call({ action: "finish", id });
    } catch (error) {
      if (id) await call({ action: "cancel", id }).catch(() => {});
      t.state.set("status_message", String(error.message || error));
      t.state.flush();
    }
  }
  window.addEventListener("change", (event) => {
    const input = event.target;
    if (input?.id !== "qvf-file-input" || !window.trame) return;
    const file = input.files?.[0];
    if (!file || !/\.(qvf|xyz)$/i.test(file.name)) return;
    event.stopImmediatePropagation();
    input.value = "";
    send(file);
  }, true);
})();
