"""Install per-Viewer path and file-picker handlers for CP2K trajectories."""

import asyncio
import base64
import os
import re
import sqlite3
import tempfile
from pathlib import Path
from uuid import uuid4
from weakref import finalize
from zipfile import BadZipFile

import ijson

from . import host
from .zipindex import IndexedZip

CHUNK = 384 * 1024


def script():
    from importlib.resources import files

    from .editor import script as editor

    if os.environ.get("VIBE_CP2K_NATIVE_OPEN") == "1":
        return editor()
    return editor() + "\n" + files("vibe_cp2k").joinpath("upload.js").read_text()


def detect(path):
    """Return playback settings only for CP2K MD. Leave other formats with the host."""
    if path.suffix.lower() == ".xyz":
        from .xmol import _xyz_frames

        with path.open("rb") as f:
            if not f.readline(128).strip().isdigit() or not re.match(
                rb"\s*i\s*=\s*\d+\s*,\s*time\s*=", f.readline(4096)
            ):
                return None
        rows = _xyz_frames(path)
        try:
            if next(rows, None) is None or next(rows, None) is None:
                return None
        finally:
            rows.close()
        cell = re.sub(r"-pos-(\d+)\.xyz$", r"-\1.cell", path.name, flags=re.IGNORECASE)
        if cell != path.name and path.with_name(cell).is_file():
            return {"cell": str(path.with_name(cell))}
        return {}
    if path.suffix.lower() != ".qvf":
        return None
    with IndexedZip(path) as archive, archive.open("manifest.json") as f:
        cp2k = converted = False
        meta = None
        for key, event, val in ijson.parse(f):
            if key == "source.calculation" and isinstance(val, str) and "CP2K XYZ" in val:
                converted = True
            if (
                key == "sections.item.members.metadata.path"
                and isinstance(val, str)
                and val.startswith("sections/trajectory/")
            ):
                meta = val
            if key == "sections.item.x_cp2k_run_type" and val == "MD":
                cp2k = True
            if key == "sections.item.kind" and val in ("edits", "structure.edits"):
                return None
        if cp2k:
            return {}
        if converted and meta:
            with archive.open(meta) as stream:
                if any(k == "kind" and v == "md" for k, _, v in ijson.parse(stream)):
                    return {}
    return None


def load(path, work=None):
    """Take ownership of an optional uploaded file until the reader closes."""
    from .playback import PlaybackReader

    settings = detect(path)
    if settings is not None:
        reader = PlaybackReader(path, **settings)
        reader.source_path = path.resolve()
        if work:
            reader.upload = work
        return reader
    if work is None:
        return None

    from vibeviewer.converters import convert_to_qvf
    from vibeviewer.qvf import QVFReader

    if path.suffix.lower() == ".qvf":
        reader = QVFReader(path)
        finalize(reader, work.cleanup)
    else:
        reader = QVFReader(convert_to_qvf(path))
        work.cleanup()
    return reader


class Transfer:
    """One bounded, ordered upload per Viewer. Never take a destination from the client."""

    def __init__(self):
        self.work = None
        self.timeout = None
        self.key = None

    def cancel(self):
        if self.timeout:
            self.timeout.cancel()
            self.timeout = None
        if self.work:
            self.work.cleanup()
            self.work = None
        self.key = None

    def wait(self):
        if self.timeout:
            self.timeout.cancel()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self.timeout = loop.call_later(300, self.cancel)

    def start(self, name, size):
        from .schema import CACHE

        if (
            not isinstance(name, str)
            or name != Path(name).name
            or "\\" in name
            or "\0" in name
            or Path(name).suffix.lower() not in (".xyz", ".qvf")
        ):
            raise ValueError("Invalid QVF or XYZ name")
        if type(size) is not int or size <= 0:
            raise ValueError("Choose a nonempty file")
        self.cancel()
        CACHE.mkdir(parents=True, exist_ok=True)
        self.work = tempfile.TemporaryDirectory(dir=CACHE, prefix="import-")
        self.path = Path(self.work.name) / name
        self.path.touch(exist_ok=False)
        self.size = size
        self.offset = 0
        self.key = uuid4().hex
        self.wait()
        return {"id": self.key, "block": CHUNK}

    def append(self, offset, data):
        if (
            type(offset) is not int
            or offset != self.offset
            or not isinstance(data, str)
            or len(data) > 4 * CHUNK // 3
        ):
            raise ValueError("Invalid transfer offset or block")
        raw = base64.b64decode(data, validate=True)
        if not raw or len(raw) > min(CHUNK, self.size - self.offset):
            raise ValueError("Unexpected upload length")
        with self.path.open("ab") as out:
            out.write(raw)
        self.offset += len(raw)
        self.wait()
        return {"offset": self.offset}

    def finish(self):
        if self.offset != self.size or self.path.stat().st_size != self.size:
            raise ValueError("Incomplete trajectory upload")
        reader = load(self.path, self.work)
        self.work = None
        self.cancel()
        return reader


def bind(viewer):
    from vibeviewer.qvf import QVFError

    if os.environ.get("VIBE_CP2K_NATIVE_OPEN") == "1":
        return
    state = viewer.server.state
    transfer = Transfer()
    errors = (
        sqlite3.Error,
        ValueError,
        TypeError,
        KeyError,
        OSError,
        RuntimeError,
        BadZipFile,
        ijson.JSONError,
        QVFError,
    )

    def adopt(reader, name):
        try:
            host.adopt(viewer, reader)
        except Exception:
            reader.close()
            raise
        state.load_file_dialog = False
        state.open_path = ""
        state.status_message = f"Loaded {name}"

    def open_path():
        path = Path((state.open_path or "").strip()).expanduser()
        try:
            if path.is_file() and (reader := load(path.absolute())) is not None:
                adopt(reader, path.name)
                return
        except errors as exc:
            state.status_message = f"Cannot open {path.name}: {exc}"
            return
        viewer.files.open_path()

    @viewer.ctrl.trigger("cp_md_transfer")
    def upload(data):
        if not isinstance(data, dict):
            return {"error": "Expected a transfer request"}
        action = data.get("action")
        if action != "start" and (transfer.key is None or data.get("id") != transfer.key):
            return {"error": "Expired transfer"}
        try:
            if action == "start":
                return transfer.start(data["name"], data["size"])
            if action == "append":
                return transfer.append(data["offset"], data["data"])
            if action == "finish":
                adopt(transfer.finish(), transfer.path.name)
            else:
                transfer.cancel()
            return {"ok": True}
        except errors as exc:
            transfer.cancel()
            state.status_message = f"Cannot open file: {exc}"
            return {"error": state.status_message}

    viewer.ctrl.set("open_path")(open_path)
