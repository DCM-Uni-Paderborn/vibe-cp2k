"""Authenticated local launchers using the public host application factories."""

import argparse
import json
import secrets
import socket
import subprocess
import sys
import tempfile
from importlib.resources import files
from pathlib import Path

from . import editor
from .studio import SketchSource, Studio, ViewerSource

HOST = "127.0.0.1"


def options(sketch=False, argv=None):
    parser = argparse.ArgumentParser(
        description="Open an unmodified VibyVerse application with the CP2K workbench."
    )
    if sketch:
        parser.add_argument("file", type=Path, nargs="?")
    else:
        parser.add_argument("file", type=Path)
    parser.add_argument(
        "--jobs",
        type=Path,
        default=Path.cwd(),
        help="Existing directory for separate run and field folders.",
    )
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Print a private, local URL instead of opening Chrome.",
    )
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("Choose a local port or zero for automatic selection.")
    return args


def open_url(url):
    if sys.platform == "darwin":
        subprocess.run(["open", "-a", "Google Chrome", url], check=True)
    else:
        import webbrowser

        if not webbrowser.get("google-chrome").open_new_tab(url):
            raise RuntimeError("Enable Chrome or start with --no-browser")


def script():
    return editor.script() + "\n" + files("vibe_cp2k").joinpath("studio.js").read_text()


def viewer_main(argv=None):
    from vibeviewer.access_token import viewer_url
    from vibeviewer.app import create_app, serve
    from vibeviewer.converters import convert_to_qvf
    from vibeviewer.qvf import QVFReader

    from .mdopen import load
    from .schema import CACHE

    args = options(argv=argv)
    source = args.file.resolve(strict=True)
    reader = load(source)
    if reader is None:
        reader = QVFReader(source if source.suffix.lower() == ".qvf" else convert_to_qvf(source))
    CACHE.mkdir(parents=True, exist_ok=True)
    with reader, tempfile.TemporaryDirectory(dir=CACHE, prefix="studio-") as work:
        app = create_app([reader])
        studio = Studio(ViewerSource(reader, app.state, source.name), args.jobs)
        app.controller.trigger("cp_workbench")(studio.dispatch)
        (Path(work) / "panel.js").write_text(script())
        app.enable_module(
            {"serve": {"cp-workbench": str(work)}, "scripts": ["cp-workbench/panel.js"]}
        )
        with socket.socket() as sock:
            sock.bind((HOST, args.port))
            port = sock.getsockname()[1]
        url = viewer_url(HOST, port)
        if args.no_browser:
            print("Local CP2K workbench at", url, flush=True)
        else:
            app.controller.on_server_ready.add(lambda **_: open_url(url))
        serve(app, host=HOST, port=port)


def sketch_app(store, jobs, port, token):
    from fastapi.responses import HTMLResponse, JSONResponse, Response
    from starlette.concurrency import run_in_threadpool
    from vibesketcher.server import create_app, web_bundle

    if not web_bundle():
        raise ValueError("Install Sketcher with its built web bundle")
    app = create_app(store, hosts={HOST}, preferences="browser")
    studio = Studio(SketchSource(store), jobs)
    authority = f"{HOST}:{port}"

    @app.middleware("http")
    async def workbench(request, next_handler):
        path = request.url.path
        if not path.startswith("/cp-workbench"):
            return await next_handler(request)
        if request.headers.get("host") != authority:
            return Response(status_code=403)
        if request.method == "GET" and path == "/cp-workbench":
            return HTMLResponse(
                """<!doctype html><meta charset="utf-8"><title>Sketcher · CP2K</title>
            <iframe src="/" title="Sketcher" style="position:fixed;inset:0;width:100%;height:100%;border:0"></iframe>
            <script src="/cp-workbench/panel.js"></script>""",
                headers={
                    "Referrer-Policy": "no-referrer",
                    "X-Frame-Options": "DENY",
                    "Cache-Control": "no-store",
                },
            )
        if request.method == "GET" and path == "/cp-workbench/panel.js":
            return Response(script(), media_type="application/javascript")
        if (
            path != "/cp-workbench/api"
            or request.method != "POST"
            or request.headers.get("origin") != "http://" + authority
            or not secrets.compare_digest(
                request.headers.get("x-cp-session", "").encode(), token.encode()
            )
        ):
            return Response(status_code=403)
        if (
            not request.headers.get("content-length", "").isdigit()
            or int(request.headers["content-length"]) > 8 * 2**20
        ):
            return Response(status_code=413)
        try:
            data = json.loads(await request.body())
        except (ValueError, RecursionError):
            return Response(status_code=400)
        return JSONResponse(
            await run_in_threadpool(studio.dispatch, data), headers={"Cache-Control": "no-store"}
        )

    return app


def sketch_main(argv):
    import uvicorn
    from vibesketcher.server.store import Store

    args = options(True, argv)
    store = Store()
    if args.file is not None:
        store.default_id = store.open(args.file.resolve(strict=True)).id
    with socket.socket() as sock:
        sock.bind((HOST, args.port))
        sock.listen()
        port = sock.getsockname()[1]
        key = secrets.token_urlsafe(32)
        app = sketch_app(store, args.jobs, port, key)
        url = f"http://{HOST}:{port}/cp-workbench#{key}"
        if args.no_browser:
            print("Local CP2K workbench at", url, flush=True)
        else:
            open_url(url)
        uvicorn.Server(uvicorn.Config(app, access_log=False, log_level="warning")).run(
            sockets=[sock]
        )


if __name__ == "__main__":
    viewer_main()
