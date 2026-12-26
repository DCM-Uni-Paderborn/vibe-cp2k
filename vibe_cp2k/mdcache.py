"""Resumable frame spools and verified, reusable playback indexes."""

import json
import shutil
import sqlite3
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from .checkpoint import checkpoint, notify, playback_digest, resume, save, workspace
from .dynamics import cell_metrics
from .mdsource import source
from .orbital_index import Links, index
from .zipindex import IndexedZip


class Spool:
    """Expose the completed geometry spool to the same writer as temporary playback."""

    def __init__(self, src, folder, block, progress):
        self.src = src
        self.folder = folder
        self.progress = progress
        self.shapes = {"coords": (len(src.symbols), 3)}
        if "lattice" in src.members or any(src.pbc):
            self.shapes["lattice"] = (3, 3)
        start, hashes = resume(folder, self.shapes)
        count = start
        if start > src.n:
            raise ValueError("Invalid frame checkpoint")
        size = sum(int(np.prod(s)) for s in self.shapes.values()) * 8
        free = shutil.disk_usage(folder).free
        needed = (2 * src.n - start) * size + 16 * src.n
        size_label = f"{needed / 1024:.1f} KiB" if needed < 2**20 else f"{needed / 2**20:.1f} MiB"
        notice = f"Geometry and time series · ~{size_label} required, {free / 2**20:.1f} MiB free"
        notify(progress, notice, 0)
        if free < needed:
            raise ValueError(
                f"Insufficient space for resumable playback. {notice}. Change VIBE_CP2K_CACHE."
            )
        with ExitStack() as stack:
            files = {
                k: stack.enter_context((folder / k).open("ab" if start else "wb"))
                for k in self.shapes
            }
            notify(progress, "Resume frames" if start else "Index frames", start, src.n)
            if start == src.n:
                return
            for batch in src.batches(list(self.shapes), start, src.n, block):
                if "lattice" in batch:
                    cell_metrics(batch["lattice"])
                for key, output in files.items():
                    raw = memoryview(np.ascontiguousarray(batch[key], dtype="<f8")).cast("B")
                    output.write(raw)
                    hashes[key].update(raw)
                count += len(batch["coords"])
                # The last yield precedes the source's final checksum check.
                # A completed checkpoint is safe only once the iterator finishes.
                if count == src.n:
                    continue
                if count - start >= max(block, 512):
                    checkpoint(folder, count, files, hashes)
                    start = count
                try:
                    notify(progress, "Index frames", count, src.n)
                except BaseException:
                    checkpoint(folder, count, files, hashes)
                    raise
            if count != src.n:
                raise ValueError("Incomplete trajectory")
            checkpoint(folder, count, files, hashes)
            notify(progress, "Index frames", count, src.n)

    def __getattr__(self, name):
        return getattr(self.src, name)

    def batches(self, keys, start, stop, block):
        (key,) = keys
        shape = self.shapes[key]
        stride = int(np.prod(shape)) * 8
        with (self.folder / key).open("rb") as f:
            f.seek(start * stride)
            for i in range(start, stop, block):
                n = min(stop - i, block)
                yield {key: np.frombuffer(f.read(n * stride), "<f8").reshape(n, *shape)}
                notify(self.progress, "Pack " + key, i + n, stop)


def _cached(path, folder, progress):
    marker = folder / "ready.json"
    if marker.is_file():
        try:
            meta = json.loads(marker.read_text())
            for key, expected in meta["checks"].items():
                if (
                    key not in ("geometry.qvf", "time_fs", "energy", "links.db")
                    or playback_digest(folder / key, progress) != expected
                ):
                    return None
            if "geometry.qvf" in meta["checks"] and meta["n"] > 0:
                return meta
        except (KeyError, ValueError, OSError, TypeError):
            return None
    return None


def prepare(reader, progress):
    from .playback import _geometry, _index

    path = reader.md_path
    settings = reader.md_files
    paths = [path] + [Path(p) for p in settings.values() if isinstance(p, (str, Path))]
    with workspace("frames", paths, settings, progress) as (folder, unchanged):
        geometry = folder / "geometry.qvf"
        meta = _cached(path, folder, progress)
        reader.reused = meta is not None
        if meta is None:
            (folder / "ready.json").unlink(missing_ok=True)
            for name in ("geometry.qvf", "time_fs", "energy", "links.db"):
                (folder / name).unlink(missing_ok=True)
            with source(path, scratch=folder, **settings) as src:
                spool = Spool(src, folder, reader.md_block, progress)
                offsets = _geometry(spool, geometry, reader.md_block)
                _index(src, folder, path.suffix.lower() == ".xyz", progress)
                meta = {"offsets": offsets, "pint": getattr(src, "pint", {}), "n": src.n}
                if "orbitals" in getattr(src, "flags", ()):
                    notify(progress, "Index orbitals", 0, src.n)
                    root, _, count = index(src.archive, contiguous=False)
                    if count != src.n:
                        raise ValueError("Inconsistent orbital and trajectory lengths")
                    src.archive.db.commit()
                    dest = sqlite3.connect(folder / "links.db")
                    try:
                        src.archive.db.backup(
                            dest,
                            pages=256,
                            progress=lambda _, left, n: notify(
                                progress, "Save orbitals", n - left, n
                            ),
                        )
                    finally:
                        dest.close()
                    meta["header"] = {
                        k: root[k]
                        for k in ("qvf_version", "byte_order", "source", "extensions", "schema_uri")
                        if k in root
                    }
                meta["checks"] = {
                    name: playback_digest(folder / name, progress)
                    for name in ("geometry.qvf", "time_fs", "energy", "links.db")
                    if (folder / name).is_file()
                }
                unchanged()
                save(folder / "ready.json", meta)
                (folder / "checkpoint.json").unlink()
                for key in spool.shapes:
                    (folder / key).unlink()
        unchanged()
        reader.pint = meta["pint"]
        if "header" in meta:
            archive = reader._resources.enter_context(
                IndexedZip(path, scratch=folder, cached=folder / "links.db")
            )
            reader.links = Links(archive, meta["header"], meta["n"])
        notify(progress, "Reused index" if reader.reused else "Indexed", meta["n"], meta["n"])
        return geometry, meta["n"], meta["offsets"]
