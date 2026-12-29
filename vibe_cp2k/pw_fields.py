"""Opt-in SIRIUS 7.12 grid and band export for a single PW_DFT calculation."""

import math
import os
import sys
from pathlib import Path

import numpy as np

DIRECTIVE = "# VIBE_CP2K SIRIUS_FIELDS"
FILE = "sirius.fields"


def adapter():
    from .runtime import SUITE, sirius_engine

    value = os.environ.get("CP2K_SIRIUS_FIELDS")
    if value:
        path = Path(value).expanduser()
    elif sirius_engine() == SUITE / "libexec/cp2k-magnetic/cp2k.psmp":
        path = SUITE / "libexec/cp2k-magnetic/spectra.dylib"
    else:
        return None
    if path.is_absolute() and path.is_file() and not (path.stat().st_mode & 0o022):
        return path
    return None


def command(cmd, *, waves=False, md=False):
    """Enable only for the selected SIRIUS executable, individually on each MPI rank."""
    from .runtime import sirius_engine

    path = adapter()
    if (
        not path
        or Path(cmd[0]) != sirius_engine()
        or any(ch.isspace() or ch == ":" for ch in str(path))
    ):
        raise ValueError(
            "Configure CP2K_SIRIUS_FIELDS for this SIRIUS build before selecting full grids"
        )
    if os.path.lexists(FILE):
        raise ValueError("Use a fresh directory for SIRIUS field output")
    key = "DYLD_INSERT_LIBRARIES" if sys.platform == "darwin" else "LD_PRELOAD"
    if os.environ.get(key):
        raise ValueError(f"Existing {key} conflicts with the SIRIUS adapter")
    if waves and os.path.lexists("sirius.pw"):
        raise ValueError("Choose a fresh directory for SIRIUS coefficients")
    if md and any(Path.cwd().glob("sirius-*.fields")):
        raise ValueError("Choose a fresh SIRIUS MD folder")
    return [
        "/usr/bin/env",
        f"{key}={path}",
        *(["VIBE_SIRIUS_MD=1"] if md else []),
        *(["VIBE_SIRIUS_PW=1"] if waves else []),
        *cmd,
    ]


def read(folder):
    source = folder / FILE
    if source.is_symlink() or not source.is_file():
        raise ValueError("No complete SIRIUS field export. Check CP2K_SIRIUS_FIELDS.")
    with source.open("rb") as stream:
        header = np.fromfile(stream, "<i4", 10).tolist()
        if len(header) != 10 or header[0] != 712:
            raise ValueError("Unknown SIRIUS field layout")
        _, nb, nk, md, *dims = header
        mesh, shape = dims[:3], dims[3:]
        size = math.prod(shape)
        count = nk * (4 + 2 * nb)
        if (
            min(nb, nk, *dims) < 1
            or md not in (0, 3)
            or size > 64_000_000
            or nb * nk > 64_000_000
            or nk > math.prod(mesh)
            or source.stat().st_size != 40 + 8 * (count + (md + 1) * size)
        ):
            raise ValueError("Truncated or inconsistent SIRIUS field export")
        data = np.fromfile(stream, "<f8", count).reshape(nk, -1)
        grids = (
            np.fromfile(stream, "<f8", (md + 1) * size)
            .reshape(md + 1, *reversed(shape))
            .transpose(0, 3, 2, 1)
        )
    if (
        not np.isfinite(data).all()
        or not np.isfinite(grids).all()
        or (data[:, 3] <= 0).any()
        or abs(data[:, 3].sum() - 1) > 1.0e-7
    ):
        raise ValueError("Nonfinite SIRIUS data or invalid k weights")
    occ = data[:, 4 + nb :]
    if occ.min() < -1.0e-6 or occ.max() > (1 if md else 2) + 1.0e-6:
        raise ValueError("SIRIUS occupations outside spin range")
    return mesh, data[:, :4], data[:, 4 : 4 + nb], occ, grids


def volumes(builder, grids, nel):
    from vibeviewer.units import BOHR_TO_ANGSTROM

    from .volumes import built_structure

    lattice = (
        np.asarray(built_structure(builder, "structure")["lattice_vectors"]) / BOHR_TO_ANGSTROM
    )
    integrals = grids.mean(axis=(1, 2, 3)) * abs(np.linalg.det(lattice))
    if not np.isclose(integrals[0], nel, rtol=2.0e-5, atol=5.0e-4):
        raise ValueError("SIRIUS FFT density does not integrate to the electron count")
    shape = grids.shape[1:]
    grid = {
        "shape": list(shape),
        "origin": [0.0, 0.0, 0.0],
        "voxel_vectors": (lattice / np.array(shape)[:, None]).tolist(),
        "periodic": [True] * 3,
        "includes_endpoint": False,
        "structure_ref": "structure",
    }
    for i, field in enumerate(grids):
        kind = "volume.spin" if i else "volume.density"
        sid = ("rho", "mx", "my", "mz")[i]
        label = "SIRIUS · " + ("spin density " + sid[-1] if i else "valence density")
        builder.add_json(sid, kind, "grid", grid, section_extra={"label": label})
        builder.add_binary(sid, kind, "data", field, "float64")
    return integrals.tolist()
