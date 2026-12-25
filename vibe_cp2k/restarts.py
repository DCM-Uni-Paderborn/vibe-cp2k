"""Join consecutive CP2K MD trajectories, retaining the original boundary frame."""

import hashlib
from pathlib import Path

import numpy as np


def checkpoint_key(step, time, energy, coords, cell):
    digest = hashlib.sha256()
    for a in ((step, time, energy), coords, [] if cell is None else cell):
        data = np.asarray(a, dtype="<f8")
        if not np.isfinite(data).all():
            raise ValueError("Invalid checkpoint data")
        digest.update((data + 0.0).tobytes())
    return digest.hexdigest()


def previous_key(folder, first, periodic):
    from .trajectory import _xyz_frames

    xyz = folder / "checkpoint.xyz"
    if not xyz.is_file() or xyz.is_symlink():
        return None
    samples = list(_xyz_frames(xyz))
    if len(samples) != 1 or samples[0][0] + 1 != first:
        raise ValueError("Checkpoint does not precede the new trajectory")
    step, time, energy, _, coords, _ = samples[0]
    cell = None
    if periodic:
        path = folder / "checkpoint.cell"
        if not path.is_file() or path.is_symlink():
            return None
        values = np.loadtxt(path)
        if values.shape != (12,) or values[0] != step or abs(values[1] - time) > 5.01e-4:
            raise ValueError("Inconsistent checkpoint cell")
        cell = values[2:11]
    return checkpoint_key(step, time, energy, coords, cell)


def join(sources, output):
    output = Path(output)
    if len(sources) < 2 or output.suffix.lower() != ".qvf":
        raise ValueError("Supply at least two MD archives and a new .qvf destination")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    from .mdjoin import join_md

    return join_md(sources, output)
