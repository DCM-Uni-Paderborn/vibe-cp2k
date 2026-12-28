"""CP2K trajectory discovery, startup, path and browser transfers."""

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


def _browser_script():
    from importlib.resources import files

    return files("vibe_cp2k").joinpath("upload.js").read_text()


def script():
    from .editor import script as editor

    if os.environ.get("VIBE_CP2K_NATIVE_OPEN") == "1":
        return editor()
    return editor() + "\n" + _browser_script()


def provider():
    """Optional Viewer extension available before the first file is opened."""
    if os.environ.get("VIBE_CP2K_NATIVE_OPEN") == "1":
        return None
    from vibeviewer.engine_plugins import TrajectoryProvider

    return TrajectoryProvider(
        program="CP2K",
        open_path=load,
        summary=summary,
        candidate=candidate,
        auxiliary=auxiliary,
        browser_script=_browser_script,
    )


def candidate(path):
    """Recognize additional directory entries without scanning an entire XYZ."""
    return path.suffix.lower() == ".xyz" and path.is_file() and detect(path) is not None


def _timed(path):
    with path.open("rb") as f:
        return f.readline(128).strip().isdigit() and bool(
            re.match(rb"\s*i\s*=\s*\d+\s*,\s*time\s*=", f.readline(4096))
        )


def _vector_name(path):
    return re.search(r"-(?:vel|frc|forces?)-\d+\.xyz$", path.name, re.IGNORECASE)


def auxiliary(path):
    """Keep vector series out of directory scans for molecular geometries."""
    return bool(_vector_name(path) and path.is_file() and _timed(path))


def _isolated(path):
    """Check a matching CP2K deck without following includes or expanding directives."""
    from .provenance import cell_axes

    project = re.sub(r"-pos-\d+\.xyz$", "", path.name, flags=re.IGNORECASE)
    deck = path.with_name(project + ".inp")
    limit = 4 * 1024**2
    try:
        if deck.is_symlink() or not deck.is_file():
            return False
        with deck.open("rb") as stream:
            raw = stream.read(limit + 1)
        if len(raw) > limit:
            return False
        body = raw.decode("utf-8")
    except (OSError, UnicodeError):
        return False
    if re.search(r"(?m)^\s*@", body):
        return False
    names = re.findall(r'(?im)^\s*PROJECT(?:_NAME)?\s+"?([^"\s#!]+)', body)
    return names == [project] and cell_axes(body) == "NONE"


def detect(path):
    """Return playback settings only for CP2K MD. Leave other formats with the host."""
    if path.suffix.lower() == ".xyz":
        from .xmol import _xyz_frames

        if _vector_name(path) or not _timed(path):
            return None
        rows = _xyz_frames(path)
        try:
            if next(rows, None) is None or next(rows, None) is None:
                return None
        finally:
            rows.close()
        cell = re.sub(r"-pos-(\d+)\.xyz$", r"-\1.cell", path.name, flags=re.IGNORECASE)
        if cell != path.name and path.with_name(cell).is_file():
            if _isolated(path):
                return {"nonperiodic": True}
            return {"cell": str(path.with_name(cell))}
        return {}
    return {} if path.suffix.lower() == ".qvf" and summary(path) is not None else None


def summary(path):
    """Count all sections but keep only a fixed-size directory preview."""
    if candidate(path):
        return {
            "program": "CP2K",
            "version": "",
            "calculation": "CP2K MD (XYZ)",
            "provenance": {},
            "sections": [("trajectory", "trajectory")],
            "count": 1,
        }
    if path.suffix.lower() != ".qvf":
        return None
    info = {"program": "CP2K", "version": "", "calculation": "MD"}
    preview = []
    count = 0
    provenance = {}
    with IndexedZip(path) as archive, archive.open("manifest.json") as f:
        cp2k = converted = False
        meta = None
        for key, event, val in ijson.parse(f):
            if (
                key in ("source.program", "source.version", "source.calculation")
                and event == "string"
            ):
                info[key.split(".")[1]] = val
            elif key == "provenance.scf_converged" and event == "boolean":
                provenance["scf_converged"] = val
            elif key == "provenance.scf_energy.value" and event == "number":
                provenance["scf_energy"] = {"value": float(val)}
            elif key == "sections.item" and event == "start_map":
                sid = kind = ""
                count += 1
            elif key == "sections.item.id" and event == "string":
                sid = val
            elif key == "sections.item.kind" and event == "string":
                kind = val
            elif key == "sections.item" and event == "end_map" and count <= 8:
                preview.append((sid, kind))
            if key == "source.calculation" and isinstance(val, str) and "CP2K XYZ" in val:
                converted = True
            if (
                key == "sections.item.members.metadata.path"
                and isinstance(val, str)
                and val.startswith(("sections/trajectory/", "trajectory/"))
            ):
                meta = val
            if key == "sections.item.x_cp2k_run_type" and val in ("MD", "PINT", "i-PI"):
                cp2k = True
            if key == "sections.item.x_cp2k_run_type" and val in ("GEO_OPT", "CELL_OPT", "BAND"):
                return None
            if key == "sections.item.label" and val in (
                "PINT centroid",
                "Ring polymers · replica links",
                "i-PI rings",
            ):
                cp2k = True
            if key == "sections.item.kind" and val in ("edits", "structure.edits"):
                return None
        if not cp2k and converted and meta:
            with archive.open(meta) as stream:
                # The original XYZ converter omitted kind on coordinate-only trajectories.
                kind = next((v for k, _, v in ijson.parse(stream) if k == "kind"), None)
                cp2k = kind == "md" or (kind is None and meta.startswith("trajectory/"))
        if cp2k:
            return dict(info, provenance=provenance, sections=preview, count=count)
    return None


def load(path, work=None):
    """Take ownership of an optional uploaded file until the reader closes."""
    settings = detect(path)
    if settings is not None:
        from .playback import PlaybackReader

        reader = PlaybackReader(path, persist=False if work else None, **settings)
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
        self.partial = None

    def cancel(self):
        if self.partial:
            self.partial.cancel()
        self.detach()

    def detach(self):
        """Release this page's handle, keeping a durable checkpoint for the next page."""
        self.partial = None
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
        self.timeout = loop.call_later(300, self.detach)

    def start(self, name, size, *, persistent=False, ticket=None):
        from .schema import CACHE
        from .uploads import PartialUpload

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
        self.detach()
        CACHE.mkdir(parents=True, exist_ok=True)
        import shutil

        if persistent is True:
            self.partial = PartialUpload(CACHE, name, size, CHUNK, ticket)
        self.offset = self.partial.offset if self.partial else 0
        free = shutil.disk_usage(CACHE).free
        remaining = size - self.offset
        if remaining > free:
            if self.partial and not self.offset:
                self.cancel()
            raise ValueError(
                f"Upload requires {remaining / 2**20:.1f} MiB, only {free / 2**20:.1f} MiB free"
            )
        self.name = name
        if self.partial:
            self.path = self.partial.path
        else:
            self.work = tempfile.TemporaryDirectory(dir=CACHE, prefix="import-")
            self.path = Path(self.work.name) / name
            self.path.touch(exist_ok=False)
        self.size = size
        self.key = uuid4().hex
        self.wait()
        reply = {"id": self.key, "block": CHUNK, "offset": self.offset}
        if self.partial:
            reply.update(ticket=self.partial.ticket, prefix=self.partial.prefix.hex())
        return reply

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
        if self.partial:
            self.partial.append(raw)
        else:
            with self.path.open("ab") as out:
                out.write(raw)
        self.offset += len(raw)
        self.wait()
        return {"offset": self.offset}

    def finish(self):
        if self.offset != self.size or self.path.stat().st_size != self.size:
            raise ValueError("Incomplete trajectory upload")
        if self.partial:
            from .schema import CACHE

            self.work = tempfile.TemporaryDirectory(dir=CACHE, prefix="import-")
            self.path = Path(self.work.name) / self.name
            self.partial.publish(self.path)
            self.partial = None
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
                return transfer.start(
                    data["name"],
                    data["size"],
                    persistent=data.get("persistent", False),
                    ticket=data.get("ticket"),
                )
            if action == "append":
                return transfer.append(data["offset"], data["data"])
            if action == "pause":
                if transfer.partial:
                    transfer.partial.pause()
                transfer.wait()
                return {"offset": transfer.offset}
            if action == "finish":
                adopt(transfer.finish(), transfer.path.name)
            elif action == "cancel":
                transfer.cancel()
            else:
                raise ValueError("Unknown upload action")
            return {"ok": True}
        except errors as exc:
            transfer.detach()
            state.status_message = f"Cannot open file: {exc}"
            return {"error": state.status_message}

    viewer.ctrl.set("open_path")(open_path)
