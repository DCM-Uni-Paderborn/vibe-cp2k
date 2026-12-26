"""Sequential CP2K position histories with explicitly associated files."""

import math
import re
from itertools import zip_longest
from pathlib import Path

import numpy as np

from .dynamics import array, cell_metrics
from .history import AU_VELOCITY


def _numbers(row, length):
    values = [float(x.replace("D", "E").replace("d", "e")) for x in row.split()]
    if len(values) != length or not all(map(math.isfinite, values)):
        raise ValueError("Invalid CP2K XYZ data")
    return values


def text_stream(path):
    """Keep offsets seekable for text checkpoints, also on compressed bead files."""
    import bz2
    import gzip

    opener = {".gz": gzip.open, ".bz2": bz2.open}.get(path.suffix, open)
    return opener(path, "rt", encoding="utf-8")


def _xyz_frames(path):
    """Read one CP2K XMOL geometry at a time. Never load the XYZ history."""

    with text_stream(path) as stream:
        for line in stream:
            if not line.strip():
                continue
            if not line.strip().isdigit() or int(line) < 1:
                raise ValueError("Invalid CP2K XYZ atom count")
            count = int(line)
            comment = stream.readline()
            match = re.fullmatch(
                r"\s*i\s*=\s*(\d+)\s*,(?:\s*time\s*=\s*([^,]+),)?\s*E\s*=\s*(\S+)\s*", comment
            )
            if not match:
                raise ValueError("Expected CP2K MD step number, optional time and energy")
            step = int(match[1])
            time = _numbers(match[2], 1)[0] if match[2] else None
            energy = _numbers(match[3], 1)[0]
            raw = [line, comment]
            symbols = []
            coords = []
            for _ in range(count):
                row = stream.readline()
                tokens = row.split()
                if len(tokens) != 4:
                    raise ValueError(f"Truncated or inconsistent XYZ at step {step}")
                symbols.append(tokens[0])
                coords.append(_numbers(" ".join(tokens[1:]), 3))
                raw.append(row)
            yield (
                step,
                time,
                energy,
                symbols,
                np.asarray(coords, dtype="<f8"),
                "".join(raw).rstrip() + "\n",
            )


def cells(path):
    with path.open() as stream:
        for line in stream:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            step, time, *values = _numbers(line, 12)
            box = np.asarray(values[:9]).reshape(3, 3)
            if (
                not math.isclose(np.linalg.det(box), values[9], rel_tol=1.0e-6, abs_tol=1.0e-5)
                or values[9] <= 0
            ):
                raise ValueError("Invalid CP2K cell volume")
            yield step, time, box


class XMOLSource:
    """Position XYZ in Å. Optional synchronized cell, velocity and force files."""

    def __init__(self, path, cell=None, velocities=None, forces=None, nonperiodic=False):
        self.path = path
        self.members = {"coords", "times"}
        self.static = None
        self.files = {}
        if cell is not None and nonperiodic:
            raise ValueError("Choose either a cell or nonperiodic input")
        if isinstance(cell, str):
            self.files["lattice"] = Path(cell)
        elif cell is not None:
            self.static = array(cell)
            if self.static.shape != (3, 3):
                raise ValueError("Specify a 3 × 3 row cell in angstrom")
            cell_metrics(self.static[None])
        if cell is not None:
            self.members.add("lattice")
        self.pbc = (cell is not None,) * 3
        self.periodicity_known = cell is not None or nonperiodic is True
        for key, file in (("velocities", velocities), ("forces", forces)):
            if file:
                self.members.add(key)
                self.files[key] = Path(file)
        self.n = 0
        prev = -1
        for step, t, _, names, _, _ in _xyz_frames(path):
            if not self.n:
                self.symbols = np.asarray(names)
                order = names
            if names != order or t is None or step <= prev:
                raise ValueError("Expected ordered CP2K MD frames with times and stable atom order")
            prev = step
            self.n += 1
        if not self.n:
            raise ValueError("Empty position file")

    def scalars(self, key):
        if key not in ("step", "time_fs", "potential_Ha"):
            raise ValueError("Choose step, time_fs or potential_Ha for CP2K XYZ")
        idx = ("step", "time_fs", "potential_Ha").index(key)
        for row in _xyz_frames(self.path):
            yield row[idx]

    def batches(self, keys, start, stop, block):
        files = {
            key: (cells(file) if key == "lattice" else _xyz_frames(file))
            for key, file in self.files.items()
            if key in keys
        }
        batch = {key: [] for key in keys}
        count = 0
        for i, parts in enumerate(zip_longest(_xyz_frames(self.path), *files.values())):
            if any(row is None for row in parts):
                raise ValueError("CP2K histories have different lengths")
            step, t, _, names, x, _ = parts[0]
            values = {"times": t, "coords": x, "lattice": self.static}
            for key, row in zip(files, parts[1:], strict=True):
                if row[0] != step or row[1] is None or abs(row[1] - t) > 5.01e-4:
                    raise ValueError(f"{key} step or time differs at step {step}")
                if key == "lattice":
                    values[key] = row[2]
                elif row[3] != names:
                    raise ValueError(f"{key} atom order mismatch")
                else:
                    values[key] = row[4] * AU_VELOCITY if key == "velocities" else row[4]
            count += 1
            if start <= i < stop:
                for key in keys:
                    if key not in values:
                        raise ValueError(f"No {key} saved in trajectory")
                    batch[key].append(values[key])
                if i + 1 == stop or (i + 1 - start) % block == 0:
                    yield {key: array(rows) for key, rows in batch.items()}
                    batch = {key: [] for key in keys}
        if count != self.n:
            raise ValueError("Position file changed during analysis")
