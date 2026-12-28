"""Sequential access to QVF trajectories, including compressed ZIP members."""

import hashlib
import math
import sqlite3
from contextlib import ExitStack, contextmanager
from zipfile import BadZipFile

import ijson
import numpy as np

from .dynamics import array
from .zipindex import IndexedZip

VECTORS = {"velocities": "x_velocities_A_fs", "forces": "x_forces_Ha_bohr"}


class Checked:
    """Hash bytes during decompression. No full-size buffer or backward seeks."""

    def __init__(self, stream, member):
        self.stream = stream
        self.member = member
        self.digest = hashlib.sha256()

    def read(self, size):
        block = self.stream.read(size)
        self.digest.update(block)
        return block

    def finish(self):
        while self.read(65536):
            pass
        expected = self.member.get("sha256")
        if expected is not None and self.digest.hexdigest() != expected:
            raise ValueError(f"Incorrect SHA-256 for {self.member['path']}")


def manifest(stream, flags=None):
    # An MD manifest may itself have one x_cp2k_steps entry per frame.
    sections = {}
    version = None
    # QVF v1 §2.2 makes byte_order optional. Binary members are little-endian.
    order = "little"
    for path, event, val in ijson.parse(stream):
        if (
            flags is not None
            and path == "sections.item.x_wavefunction_frames"
            and event == "start_array"
        ):
            flags.add("orbitals")
        if (
            flags is not None
            and path == "sections.item.label"
            and val in ("PINT centroid", "Ring polymers · replica links", "i-PI rings")
        ):
            flags.add("pint")
        if path == "qvf_version":
            version = val
        elif path == "byte_order":
            order = val
        elif path == "sections.item":
            if event == "start_map":
                sid, kind, ref, members = None, None, None, {}
            elif event == "end_map" and sid in ("trajectory", "cp2k_results", "structure"):
                if sid in sections or (sid == "trajectory" and kind != "trajectory"):
                    raise ValueError("Invalid or duplicate QVF trajectory section")
                if ref not in (None, "structure"):
                    raise ValueError("Expected the trajectory and results to reference structure")
                sections[sid] = members
        elif path == "sections.item.id":
            sid = val
        elif path == "sections.item.kind":
            kind = val
        elif path == "sections.item.structure_ref":
            ref = val
        elif path.startswith("sections.item.members."):
            name, _, key = path[len("sections.item.members.") :].partition(".")
            if name not in (
                "structure",
                "metadata",
                "coords",
                "lattice",
                "times",
                *VECTORS.values(),
                "x_pint_values",
                "x_pint_gyration",
                "x_pint_energy",
                "bonds",
            ):
                continue
            member = members.setdefault(name, {})
            if key == "shape.item":
                member.setdefault("shape", []).append(val)
            elif key in ("path", "dtype", "format", "sha256"):
                member[key] = val
    if version != 1 or order != "little" or "trajectory" not in sections:
        raise ValueError("Expected a little-endian QVF v1 trajectory")
    return sections


class QVFSource:
    def __init__(self, archive):
        self.archive = archive
        if not isinstance(archive, IndexedZip):
            names = archive.namelist()
            if len(set(names)) != len(names):
                raise ValueError("Duplicate QVF member path")
        with archive.open("manifest.json") as f:
            self.flags = set()
            self.sections = manifest(f, self.flags)
        traj = self.sections["trajectory"]
        atoms, periodic, lattice = [], [], []
        with self.open(self.sections["structure"]["structure"]) as f:
            for path, event, v in ijson.parse(f):
                if path == "atoms.item.symbol":
                    atoms.append(v)
                elif path == "pbc.item":
                    periodic.append(v)
                elif path == "lattice_vectors.item.item":
                    lattice.append(v)
        self.symbols = np.array(atoms)
        self.pbc = tuple(periodic or [False] * 3)
        if not len(self.symbols) or len(self.pbc) != 3 or any(type(b) != bool for b in self.pbc):
            raise ValueError("Invalid QVF atoms or periodicity")
        self.n = traj["coords"]["shape"][0]
        if type(self.n) != int or self.n < 1:
            raise ValueError("Invalid QVF frame count")
        self.static = None
        if "lattice" not in traj and any(self.pbc):
            if len(lattice) != 9:
                raise ValueError("Expected three lattice vectors")
            self.static = array(lattice).reshape(3, 3)
        symbols, pbc = [], []
        with self.open(traj["metadata"]) as f:
            for path, event, v in ijson.parse(f):
                if path == "symbols.item":
                    symbols.append(v)
                elif path == "pbc.item":
                    pbc.append(v)
                elif path == "n_frames" and v != self.n:
                    raise ValueError("Inconsistent QVF frame counts")
        if symbols != self.symbols.tolist() or (pbc and tuple(pbc) != self.pbc):
            raise ValueError("QVF atom order or periodicity mismatch")
        self.members = {name: traj[name] for name in ("coords", "times", "lattice") if name in traj}
        report = self.sections.get("cp2k_results", {})
        self.members.update({key: report[name] for key, name in VECTORS.items() if name in report})
        self.pint = {}
        if "metadata" in report and ("x_pint_values" in report or "pint" in self.flags):
            with self.open(report["metadata"]) as f:
                columns = []
                for key, event, val in ijson.parse(f):
                    if key in ("method", "beads", "representation") and event in (
                        "string",
                        "number",
                    ):
                        self.pint[key] = val
                    if key == "columns.item":
                        columns.append(val)
                self.pint["columns"] = columns
            beads = self.pint.get("beads")
            if (
                self.pint.get("method") not in ("PINT", "i-PI")
                or type(beads) != int
                or beads < 1
                or (self.pint.get("representation") == "rings" and len(self.symbols) % beads)
            ):
                raise ValueError("Invalid PINT metadata")
            if "x_pint_values" in report:
                if not columns or len(set(columns)) != len(columns):
                    raise ValueError("Invalid PINT observable columns")
                atoms = len(self.symbols) // (
                    beads if self.pint["representation"] == "rings" else 1
                )
                for role, tail in (
                    ("x_pint_values", [len(columns)]),
                    ("x_pint_energy", []),
                    ("x_pint_gyration", [atoms]),
                ):
                    m = report[role]
                    if (
                        m["dtype"] != "float64"
                        or m["format"] != "binary"
                        or m["shape"] != [self.n, *tail]
                        or self.archive.getinfo(m["path"]).file_size != 8 * self.n * math.prod(tail)
                    ):
                        raise ValueError("Invalid PINT column layout")

    @contextmanager
    def open(self, member):
        with self.archive.open(member["path"]) as stream:
            f = Checked(stream, member)
            yield f
            f.finish()

    def layout(self, name):
        m = self.members[name]
        shape = {"times": (), "lattice": (3, 3)}.get(name, (len(self.symbols), 3))
        if (
            m["format"] != "binary"
            or m["dtype"] not in ("float32", "float64")
            or m["shape"] != [self.n, *shape]
        ):
            raise ValueError(f"Invalid trajectory member {name}")
        dtype = np.dtype(m["dtype"]).newbyteorder("<")
        stride = dtype.itemsize * math.prod(shape)
        if self.archive.getinfo(m["path"]).file_size != self.n * stride:
            raise ValueError(f"Wrong length for {name}")
        return dtype, shape, stride

    def batches(self, keys, start, stop, block):
        with ExitStack() as stack:
            sources = {}
            for key in keys:
                if key == "lattice" and self.static is not None:
                    continue
                if key not in self.members:
                    raise ValueError(f"No {key} saved in trajectory")
                dtype, shape, stride = self.layout(key)
                f = stack.enter_context(self.open(self.members[key]))
                skip = start * stride
                while skip:
                    chunk = f.read(min(65536, skip))
                    if not chunk:
                        raise ValueError(f"Truncated {key}")
                    skip -= len(chunk)
                sources[key] = f, dtype, shape, stride
            for i in range(start, stop, block):
                count = min(block, stop - i)
                out = {}
                for key, (f, dtype, shape, stride) in sources.items():
                    a = np.frombuffer(f.read(count * stride), dtype=dtype)
                    out[key] = array(a.reshape(count, *shape))
                if "lattice" in keys and self.static is not None:
                    out["lattice"] = np.broadcast_to(self.static, (count, 3, 3))
                yield out

    def scalars(self, key):
        if key == "time_fs" and "times" in self.members:
            for batch in self.batches(["times"], 0, self.n, 4096):
                yield from batch["times"]
            return
        report = self.sections.get("cp2k_results", {})
        if "x_pint_values" in report:
            role = "x_pint_values"
            if key == "energy" or (key == "potential_Ha" and key not in self.pint["columns"]):
                role, j = "x_pint_energy", 0
            elif key.startswith("gyration_A:"):
                role, j = "x_pint_gyration", int(key.partition(":")[2]) - 1
            elif key in self.pint["columns"]:
                j = self.pint["columns"].index(key)
            else:
                raise ValueError(
                    "Unknown PINT series. Choose energy, gyration_A:1 or "
                    + ", ".join(self.pint["columns"])
                )
            m = report[role]
            width = math.prod(m["shape"][1:])
            if not 0 <= j < width:
                raise ValueError("Invalid PINT atom index")
            with self.open(m) as f:
                block = max(1, 65536 // (8 * width))
                for i in range(0, self.n, block):
                    data = np.frombuffer(
                        f.read(8 * width * min(block, self.n - i)), dtype="<f8"
                    ).reshape(-1, width)
                    yield from map(float, data[:, j])
            return
        if self.pint and (key == "mean_gyration_A" or key.startswith("gyration_A:")):
            # Legacy CP2K and i-PI archives store an array per frame in JSON.
            # Decode only the current frame and apply the same one-based indexing.
            atoms = len(self.symbols)
            if self.pint.get("representation") == "rings":
                atoms //= self.pint["beads"]
            index = None if key == "mean_gyration_A" else int(key.partition(":")[2]) - 1
            if index is not None and not 0 <= index < atoms:
                raise ValueError("Invalid PINT atom index")
            with self.open(report["metadata"]) as f:
                for values in ijson.items(f, "gyration_A.item", use_float=True):
                    radii = array(values)
                    if radii.shape != (atoms,) or np.any(radii < 0):
                        raise ValueError("Invalid per-atom gyration radii")
                    yield float(radii.mean() if index is None else radii[index])
            return
        if "metadata" in report and key != "energy":
            member = report["metadata"]
        elif key in ("energy", "potential_Ha"):
            member = self.sections["trajectory"]["metadata"]
            key = "energies"
        else:
            raise ValueError("No matching time series")
        with self.open(member) as f:
            for path, event, val in ijson.parse(f):
                if path == key + ".item":
                    if event not in ("number", "null"):
                        raise ValueError("Select a scalar numeric series")
                    yield float(val) if val is not None else None


@contextmanager
def source(path, *, scratch=None, **options):
    try:
        if path.suffix.lower() == ".xyz":
            from .xmol import XMOLSource

            yield XMOLSource(path, **options)
        else:
            if options:
                raise ValueError("Cell and companion file settings apply only to CP2K XYZ")
            with IndexedZip(path, scratch=scratch) as archive:
                yield QVFSource(archive)
    except (BadZipFile, sqlite3.Error, ijson.JSONError, KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"Invalid trajectory data or settings: {exc}") from exc
