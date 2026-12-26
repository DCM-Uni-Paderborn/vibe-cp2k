"""Verify an interrupted browser upload across Chrome processes, using local data."""

import argparse
import gc
import tracemalloc
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from playwright.sync_api import sync_playwright

from vibe_cp2k import mdopen, schema


def session(pw, source, previous=None, interrupt=False):
    task = mdopen.Transfer()
    received = []
    summary = {}

    def transfer(message):
        action = message["action"]
        if action == "start":
            response = task.start(
                message["name"],
                message["size"],
                persistent=message["persistent"],
                ticket=message.get("ticket"),
            )
            summary["start"] = response["offset"]
            return response
        assert message["id"] == task.key
        if action == "append":
            if interrupt and len(received) == 2:
                return {"error": "descriptor closed"}
            received.append(message["offset"])
            return task.append(message["offset"], message["data"])
        if action == "finish":
            with task.finish() as reader:
                summary["frames"] = len(reader.arrays["coords"])
            return {"ok": True}
        assert action == "cancel"
        task.cancel()
        return {"ok": True}

    with pw.chromium.launch(
        channel="chrome", headless=True, args=["--enable-precise-memory-info"]
    ) as browser:
        context = browser.new_context(storage_state=previous)
        page = context.new_page()
        page.route(
            "http://localhost/**",
            lambda route: route.fulfill(
                content_type="text/html", body='<input type="file" id="qvf-file-input">'
            ),
        )
        page.goto("http://localhost/")
        page.expose_function("receive", transfer)
        page.evaluate("""() => {
          window.peak = 0;
          window.trame = {
            trigger: async (method, [message]) => {
              const answer = await receive(message);
              peak = Math.max(peak, performance.memory.usedJSHeapSize);
              if (message.action === "finish") window.done = "ok";
              return answer;
            },
            state: {set: (_, message) => { window.done = message; }, flush: () => {}}
          };
        }""")
        page.add_script_tag(content=mdopen._browser_script())
        page.set_input_files("#qvf-file-input", source)
        page.wait_for_function("() => !!window.done", timeout=180000)
        summary["message"] = page.evaluate("window.done")
        summary["peak_js"] = page.evaluate("window.peak")
        state = context.storage_state()
    task.detach()
    summary["blocks"] = len(received)
    if received:
        assert received[0] == summary["start"]
    return state, summary


def check(source, changed):
    if source.stat().st_size < 3 * mdopen.CHUNK:
        raise ValueError("Choose a trajectory with at least three upload blocks")
    with (
        TemporaryDirectory() as work,
        patch.object(schema, "CACHE", Path(work)),
        sync_playwright() as pw,
    ):
        previous, first = session(pw, source, interrupt=True)
        assert first["message"] == "descriptor closed" and first["blocks"] == 2, first
        gc.collect()
        tracemalloc.start()
        try:
            data, second = session(pw, changed or source, previous)
            second["peak_python"] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert second["start"] == 2 * mdopen.CHUNK, second
        if changed:
            assert second["message"].startswith("File changed") and second["blocks"] == 0, second
        else:
            assert second["message"] == "ok" and second["frames"] > 1, second
            assert first["blocks"] + second["blocks"] == -(-source.stat().st_size // mdopen.CHUNK)
        assert not any(origin["localStorage"] for origin in data["origins"])
        assert not list((schema.CACHE / "uploads").iterdir())
        print(source.stat().st_size, first, second)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--changed", type=Path, help="Same name, size and mtime, different prefix")
    args = parser.parse_args()
    check(args.source, args.changed)
