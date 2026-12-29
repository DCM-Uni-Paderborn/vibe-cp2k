"""Opt-in real Chrome check with a fresh wheel, or after uninstalling it."""

import argparse
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit


def exercise(browser, folder, bin_path, sketch, plugin):
    from playwright.sync_api import Error as BrowserError

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    site = f"http://127.0.0.1:{port}"
    if sketch:
        args = (
            ["vibe-cp2k-sketcher", "studio", "water.vsk", "--no-browser"]
            if plugin
            else ["vibe-sketcher", "serve", "water.vsk", "--preferences", "browser"]
        )
    else:
        args = ["vibe-cp2k-viewer", "water.qvf"] if plugin else ["vibe-viewer", "open", "water.xyz"]
        args.append("--no-browser")
    args[0] = str(bin_path / args[0])
    args += ["--port", str(port)]
    # The host prints its private launch link. Never echo the server log or URL.
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    env.pop("VIBEVIEWER_ACCESS_TOKEN", None)
    log = folder / "server.log"
    with (
        log.open("wb") as stream,
        subprocess.Popen(
            args,
            env=env,
            cwd=folder,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        ) as proc,
    ):
        page = browser.new_page(viewport={"width": 1440, "height": 920})
        try:
            url = site if sketch and not plugin else None
            for _ in range(300):
                if proc.poll() is not None:
                    raise RuntimeError(f"Failed to start {args[0]} (exit {proc.returncode})")
                if not url:
                    for part in log.read_text(errors="replace").split():
                        if part.startswith(site + "/") and ("?" in part or "#" in part):
                            url = part
                            break
                if url:
                    try:
                        with socket.create_connection(("127.0.0.1", port), 0.5):
                            break
                    except OSError:
                        pass
                time.sleep(0.2)
            else:
                raise TimeoutError("Desktop application did not start")
            if urlsplit(url).netloc != f"127.0.0.1:{port}":
                raise ValueError("Unexpected local server")
            try:
                page.goto(url, wait_until="domcontentloaded")
            except BrowserError:
                raise RuntimeError("Could not open application") from None
            page.set_default_timeout(45000)
            if sketch:
                target = page.frame_locator('iframe[title="Sketcher"]') if plugin else page
                target.locator("button").first.wait_for(state="attached")
            else:
                page.locator('[title="Open a file from disk"]').first.wait_for()
            launch = page.locator("#cp-workbench-open")
            if plugin:
                launch.click()
                panel = page.locator("#cp-workbench")
                if not sketch:
                    summary = panel.get_by_text("Calculation results", exact=True)
                    summary.click()
                    quantity = panel.get_by_label("Quantity", exact=True)
                    quantity.select_option(label="forces / force (Ha/bohr) · map")
                    plot = panel.locator('img[alt*="rows down"]')
                    plot.wait_for()
                    page.wait_for_function(
                        "(img) => img.complete && img.naturalWidth > 0", arg=plot.element_handle()
                    )
                    summary.click()
                panel.locator('[data-key="wf_writer"]').select_option("Portable")
                panel.locator('[data-key="wf_density"]').select_option("On")
                panel.get_by_role("button", name="Preview", exact=True).click()
                panel.locator("pre").filter(has_text="VIBE_CP2K DENSITY_MATRIX").first.wait_for()
                panel.locator('[data-key="method"]').select_option("FIST")
                panel.get_by_role("button", name="Check input", exact=True).click()
                panel.get_by_text("CP2K syntax check passed", exact=False).first.wait_for()
                panel.get_by_role("button", name="Subsystems", exact=True).click()
                page.locator("dialog.cpRegions[open]").wait_for()
                page.keyboard.press("Escape")
                panel.get_by_role("button", name="Expert editor", exact=True).click()
                page.locator("dialog.cpstudio[open]").wait_for()
            elif launch.count():
                raise AssertionError("Unexpected plugin after uninstall")
            print(
                "Sketcher" if sketch else "Viewer",
                "with plugin" if plugin else "without plugin",
                "OK",
                flush=True,
            )
        finally:
            page.close()
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGINT)
                try:
                    proc.wait(10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(10)


def workflow_series(browser, folder, bin_path):
    """Preserve newlines and spaces when selecting multiple input folders."""
    inputs = []
    for i in range(2):
        deck = folder / f"case {i}"
        deck.mkdir()
        (deck / "calculation.inp").write_text(f"&GLOBAL\n  PROJECT case{i}\n&END GLOBAL\n")
        inputs.append(str(deck))
    jobs = folder / "workflows"
    page = browser.new_page()
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    with subprocess.Popen(
        [bin_path / "vibe-cp2k-workflows", "--no-browser", "--jobs", jobs],
        env=env,
        cwd=folder,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        try:
            # Keep the private loopback session URL out of the test output.
            url = proc.stdout.readline().strip()
            assert urlsplit(url).hostname == "127.0.0.1"
            page.goto(url)
            page.locator('nav [data-key="series"]').click()
            page.get_by_label("Source", exact=True).select_option(label="Input directories")
            paths = page.get_by_label("Input directories · one per line", exact=True)
            paths.fill("\n".join(inputs))
            assert paths.input_value().splitlines() == inputs
            page.get_by_label("Prepare only", exact=True).check()
            page.get_by_role("button", name="Run workflow", exact=True).click()
            page.wait_for_function(
                "() => document.querySelector('#status').textContent.startsWith('Completed')"
            )
            output = next(jobs.glob("series-*/cases"))
            for i, original in enumerate(inputs, 1):
                copy = output / f"case-{i:04d}" / "calculation.inp"
                assert copy.read_bytes() == (Path(original) / "calculation.inp").read_bytes()
            print("Workflows input directories OK", flush=True)
        finally:
            page.close()
            if proc.poll() is None:
                proc.terminate()
                proc.wait(10)


def main():
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser()
    parser.add_argument("--without-plugin", action="store_true")
    parser.add_argument(
        "--chrome-executable",
        type=Path,
        help="Local Google Chrome or Chrome for Testing executable",
    )
    parser.add_argument("--bin", type=Path, default=Path(sys.executable).parent)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work, sync_playwright() as pw:
        folder = Path(work)
        (folder / "water.xyz").write_text("3\nwater\nO 0 0 0\nH .757 0 .586\nH -.757 0 .586\n")
        subprocess.run(
            [
                args.bin / "python",
                "-I",
                "-c",
                """
from pathlib import Path
from importlib.util import find_spec
from importlib.metadata import entry_points
from vibesketcher.document import new_document, Species, Conformer
import sys
installed=sys.argv[1]=="True"
# On macOS pip can leave an empty namespace directory after removal.
spec=find_spec("vibe_cp2k")
assert bool(spec and spec.loader is not None)==installed
if not installed and spec is not None:
    for location in spec.submodule_search_locations or ():
        assert not any(p.is_file() for p in Path(location).rglob("*"))
for group in ("vibeview.input_generators","vibesketcher.extensions"):
    assert bool(entry_points(group=group,name="vibe-cp2k"))==installed
for group in ("vibeview.engines","vibeview.launchers","vibeview.fields","vibeview.trajectories"):
    assert bool(entry_points(group=group,name="CP2K"))==installed
if installed:
    from vibe_cp2k.qvf_output import write
    atoms=[{"symbol":s, "atomic_number":8 if s=="O" else 1, "position":r}
        for s,r in zip("OHH",[[0.,0.,0.],[.757,0,.586],[-.757,0,.586]],strict=True)]
    write("water.qvf",{"method":"Quickstep","total_Ha":-17.0,
        "forces_Ha_bohr":[[0,0,.02],[.01,0,-.01],[-.01,0,-.01]]},
        {"atoms":atoms, "pbc":[False]*3, "dimensionality":0})
doc=new_document()
doc.species.append(Species(id="water",conformers=[Conformer(method="input",symbols=list("OHH"),xyz_angstrom=[[0.,0.,0.],[.757,0,.586],[-.757,0,.586]])]))
Path("water.vsk").write_text(doc.model_dump_json(by_alias=True))
""",
                str(not args.without_plugin),
            ],
            cwd=folder,
            check=True,
        )
        options = (
            {"executable_path": str(args.chrome_executable)}
            if args.chrome_executable
            else {"channel": "chrome"}
        )
        browser = pw.chromium.launch(headless=True, **options)
        try:
            if not args.without_plugin:
                workflow_series(browser, folder, args.bin)
            for sketch in (True, False):
                exercise(browser, folder, args.bin, sketch, not args.without_plugin)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
