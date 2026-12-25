"""Disk-backed CP2K geometry playback using the Viewer's regular frame controls."""

import hashlib
import json
import operator
import shutil
import struct
import tempfile
from contextlib import ExitStack, contextmanager
from importlib.metadata import version
from pathlib import Path
from threading import Lock, local
from zipfile import ZipFile

import numpy as np
from vibeviewer.qvf import QVFError, QVFReader, TrajectoryData
from vibeviewer.qvf_writer import structure_payload

from .core import SYMBOL_TO_Z
from .dynamics import cell_metrics
from .mdsource import source


class Frames:
    """Fixed-stride array on disk. A request returns just the indexed frame."""

    def __init__(self, file, offset, shape):
        self.file = file
        self.offset = offset
        self.shape = shape
        self.stride = 8 * int(np.prod(shape[1:]))
        self.lock = Lock()

    def __len__(self):
        return self.shape[0]

    def __array__(self, dtype=None, copy=None):
        raise QVFError("Use streaming analysis or open the original for bulk operations")

    def __getitem__(self, index):
        if isinstance(index, tuple):
            return self[index[0]][index[1:]]
        if isinstance(index, slice):
            raise QVFError("Select an individual frame for disk-backed playback")
        i = operator.index(index)
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(index)
        with self.lock:
            self.file.seek(self.offset + self.stride * i)
            data = self.file.read(self.stride)
        if len(data) != self.stride:
            raise QVFError("Truncated playback cache")
        return np.frombuffer(data, dtype="<f8").reshape(self.shape[1:])


def _geometry(src, path, block):
    """Build a compact manifest and contiguous ZIP_STORED geometry members.

    Offsets are measured in the output file, after the local ZIP64 headers.
    The host's plotter builds a list and caches PNGs for every energy. Keep
    numbers in a separate index and let the CP2K panel plot bounded samples.
    """
    cells = "lattice" in src.members or any(src.pbc)
    roles = ["coords"] + (["lattice"] if cells else [])
    meta = {"symbols": src.symbols.tolist(), "n_frames": src.n, "kind": "md", "pbc": list(src.pbc)}
    members = {}
    offsets = {}
    root = {
        "qvf_version": 1,
        "byte_order": "little",
        "source": {
            "program": "vibe-cp2k",
            "version": version("vibe-cp2k"),
            "calculation": "MD playback geometry",
        },
        "sections": [
            {"id": "structure", "kind": "structure", "members": {}},
            {
                "id": "trajectory",
                "kind": "trajectory",
                "structure_ref": "structure",
                "label": f"MD playback · {src.n} frames",
                "members": members,
            },
        ],
        "viewer_defaults": {"auto_open": ["trajectory"]},
    }
    if getattr(src, "pint", {}).get("representation") == "rings":
        root["sections"][1]["label"] = "Ring polymers · replica links"
    size = src.n * 8 * (3 * len(src.symbols) + 9 * int(cells) + 2)
    if shutil.disk_usage(path.parent).free < size:
        raise ValueError(f"Playback needs about {size / 2**30:.2f} GiB of free scratch space")
    with path.open("xb") as file, ZipFile(file, "w") as archive:
        for role in roles:
            name = f"sections/trajectory/{role}.bin"
            shape = (src.n, len(src.symbols), 3) if role == "coords" else (src.n, 3, 3)
            digest = hashlib.sha256()
            count = 0
            with archive.open(name, "w", force_zip64=True) as out:
                offsets[role] = (file.tell(), shape)
                for batch in src.batches([role], 0, src.n, block):
                    data = np.ascontiguousarray(batch[role], dtype="<f8")
                    if role == "lattice":
                        cell_metrics(data)
                    if count == 0:
                        if role == "coords":
                            first = data[0].copy()
                        else:
                            box = data[0].copy()
                    count += len(data)
                    raw = memoryview(data).cast("B")
                    digest.update(raw)
                    out.write(raw)
            if count != src.n:
                raise ValueError("Incomplete trajectory")
            members[role] = {
                "path": name,
                "format": "binary",
                "shape": shape,
                "dtype": "float64",
                "sha256": digest.hexdigest(),
            }
        atoms = [
            {"symbol": symbol, "atomic_number": SYMBOL_TO_Z[symbol], "position": row.tolist()}
            for symbol, row in zip(src.symbols, first, strict=True)
        ]
        structure = structure_payload(atoms, src.pbc, box if cells else None)
        for sec, role, obj in zip(
            root["sections"], ("structure", "metadata"), (structure, meta), strict=True
        ):
            name = f"sections/{sec['id']}/{role}.json"
            raw = json.dumps(obj, allow_nan=False).encode()
            archive.writestr(name, raw)
            sec["members"][role] = {
                "path": name,
                "format": "json",
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        if (
            getattr(src, "pint", {}).get("representation") == "rings"
            and "bonds" in src.sections["structure"]
        ):
            m = src.sections["structure"]["bonds"]
            with src.open(m) as f:
                raw = f.read(1024 + 256 * len(src.symbols))
                if f.read(1):
                    raise ValueError("Unexpected PINT bond table size")
                json.loads(raw)
                archive.writestr("sections/structure/bonds.json", raw)
                root["sections"][0]["members"]["bonds"] = {
                    "path": "sections/structure/bonds.json",
                    "format": "json",
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
        archive.writestr("manifest.json", json.dumps(root, allow_nan=False))
    return offsets


def _index(src, folder, xyz, progress=None):
    """Optional frame times and potential energies, one float64 per value."""
    for name in ("time_fs", "energy"):
        if name == "time_fs" and "times" not in src.members:
            continue
        key = "potential_Ha" if name == "energy" and xyz else name
        count = 0
        with (folder / name).open("xb") as f:
            for value in src.scalars(key):
                if value is not None and not np.isfinite(value):
                    raise ValueError(f"Invalid {key} value")
                f.write(struct.pack("<d", np.nan if value is None else value))
                count += 1
                if count % 512 == 0 and progress:
                    from .checkpoint import notify

                    notify(progress, "Index " + name, count, src.n)
        if not count:
            (folder / name).unlink()
        elif count != src.n:
            raise ValueError(f"Different number of {key} values and geometries")


class PlaybackReader(QVFReader):
    """Indexed geometry and on-demand electronic frames from the original archive."""

    def __init__(self, path, *, block=64, persist=None, progress=None, **files):
        from .schema import CACHE

        if type(block) != int or block < 1:
            raise ValueError("Frames per block must be positive")
        self.md_path = Path(path).absolute()
        self.md_files = files
        self.md_block = block
        self._handles = []
        self._opened = False
        self.links = None
        self._current = local()
        self._resources = ExitStack()
        self._leases = 0
        self._closing = False
        CACHE.mkdir(parents=True, exist_ok=True)
        self._work = tempfile.TemporaryDirectory(dir=CACHE, prefix="playback-")
        folder = Path(self._work.name)
        geometry = folder / (self.md_path.stem + "-playback.qvf")
        try:
            if persist is not None and type(persist) != bool:
                raise ValueError("Use true or false for persist")
            self.persistent = (
                self.md_path.stat().st_size >= 8 * 1024**2 if persist is None else persist
            )
            self.reused = False
            if self.persistent:
                from .mdcache import prepare

                geometry, n, offsets = prepare(self, progress)
                folder = geometry.parent
            else:
                src = self._resources.enter_context(source(self.md_path, scratch=folder, **files))
                offsets = _geometry(src, geometry, block)
                _index(src, folder, self.md_path.suffix.lower() == ".xyz")
                n = src.n
                self.pint = getattr(src, "pint", {})
                if "orbitals" in getattr(src, "flags", ()):
                    from .orbital_index import Links, index

                    root, _, count = index(src.archive, contiguous=False)
                    if count != n:
                        raise ValueError("Inconsistent orbital and trajectory lengths")
                    self.links = Links(src.archive, root, n)
                else:
                    self._resources.close()
            self._opened = True
            super().__init__(geometry)
            if self.links:
                # A non-serialized attribute keeps the JSON model compact.
                object.__setattr__(self.get_section("trajectory"), "_cp2k_links", self.links)
            self.arrays = {}
            for key, (offset, shape) in offsets.items():
                handle = geometry.open("rb")
                self._handles.append(handle)
                self.arrays[key] = Frames(handle, offset, tuple(shape))
            for name in ("time_fs", "energy"):
                if (folder / name).is_file():
                    handle = (folder / name).open("rb")
                    self._handles.append(handle)
                    self.arrays[name] = Frames(handle, 0, (n,))
        except BaseException:
            self.close()
            raise

    def _frame_reader(self, sid):
        if not self.links or sid in (None, "structure", "trajectory"):
            return None
        i = self.links.frame(sid)
        if i is None:
            return None
        if getattr(self._current, "index", None) != i:
            reader = self.links.reader(i)
            old = getattr(self._current, "reader", None)
            self._current.reader = reader
            self._current.index = i
            if old:
                old.close()
        return self._current.reader

    def get_section(self, section_id):
        return (self._frame_reader(section_id) or super()).get_section(section_id)

    def has_section(self, section_id):
        return super().has_section(section_id) or bool(
            self.links and self.links.frame(section_id) is not None
        )

    def read_structure(self, section_id=None, *, apply_edits=True):
        return (self._frame_reader(section_id) or super()).read_structure(
            section_id, apply_edits=apply_edits
        )

    def named_structure_ref(self, section_id):
        return (self._frame_reader(section_id) or super()).named_structure_ref(section_id)

    def read_json_member(self, section_id, member_name):
        return (self._frame_reader(section_id) or super()).read_json_member(section_id, member_name)

    def read_wavefunction_gto(self, section_id):
        return (self._frame_reader(section_id) or super()).read_wavefunction_gto(section_id)

    def read_wavefunction_bloch(self, section_id):
        return (self._frame_reader(section_id) or super()).read_wavefunction_bloch(section_id)

    def drop_cached(self, section_id):
        return (self._frame_reader(section_id) or super()).drop_cached(section_id)

    def read_trajectory(self, section_id):
        if section_id != "trajectory":
            raise QVFError("Unknown trajectory")
        return TrajectoryData(
            atoms=self.read_structure().atoms, coords=self.arrays["coords"], energies=None
        )

    def read_binary_member(self, section_id, member_name):
        if (
            section_id == "trajectory"
            and member_name in ("coords", "lattice")
            and member_name in self.arrays
        ):
            return self.arrays[member_name]
        return (self._frame_reader(section_id) or super()).read_binary_member(
            section_id, member_name
        )

    def frame_label(self, i):
        if i < 0:
            i += len(self.arrays["coords"])
        parts = [f"{self.md_path.name} · frame {i + 1}/{len(self.arrays['coords'])}"]
        for key, unit in (("time_fs", "fs"), ("energy", "Ha")):
            if key in self.arrays:
                value = float(self.arrays[key][i])
                if np.isfinite(value):
                    parts.append(f"{value:.10g} {unit}")
        if "lattice" in self.arrays:
            volume = np.linalg.det(self.arrays["lattice"][i])
            parts.append(f"{volume:.8g} Å³")
        return " · ".join(parts)

    @contextmanager
    def field_source(self):
        # A field worker can finish after the user switches documents.
        self._leases += 1
        try:
            yield self
        finally:
            self._leases -= 1
            if self._closing:
                self.close()

    def close(self):
        if self._leases:
            self._closing = True
            return
        if getattr(self._current, "reader", None):
            self._current.reader.close()
        self._current = local()
        self._resources.close()
        for handle in self._handles:
            handle.close()
        if self._opened:
            self._opened = False
            super().close()
        self._work.cleanup()
        if getattr(self, "upload", None):
            self.upload.cleanup()


def view(path, settings, port):
    from vibeviewer.access_token import viewer_url
    from vibeviewer.app import create_app, serve

    if not 1 <= port <= 65535:
        raise ValueError("Invalid local port")
    with PlaybackReader(path, **settings) as reader:
        app = create_app([reader])
        print("CP2K trajectory viewer at", viewer_url("127.0.0.1", port), flush=True)
        serve(app, host="127.0.0.1", port=port)
