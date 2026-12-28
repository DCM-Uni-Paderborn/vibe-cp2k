"""CP2K reciprocal-space paths and mesh spectra."""

import math
import re

import numpy as np

from .boundaries import check_kpoints
from .quickstep import section


def path_sets(text, periodic, steps):
    for group in re.split(r"\n[ \t]*\n", text.strip()):
        points = []
        for row in group.splitlines():
            if not row.strip():
                continue
            label, *coord = row.split()
            if not re.fullmatch(r"[a-zA-Z0-9_Γ-]+", label) or len(coord) != 3:
                raise ValueError("Enter each point as label kx ky kz, e.g. Gamma 0 0 0")
            check_kpoints(periodic, points=[coord])
            points.append("SPECIAL_POINT " + " ".join([label.replace("Γ", "Gamma"), *coord]))
        if len(points) < 2:
            raise ValueError("Enter at least two special points per continuous path")
        yield section("KPOINT_SET", "UNITS B_VECTOR", f"NPOINTS {steps}", *points)


def _grid(file):
    if file.is_symlink() or not file.is_file():
        raise ValueError(f"Missing regular file {file.name}")
    with file.open() as stream:
        first, levels, _, reference, spread, columns = (stream.readline().strip() for _ in range(6))
        values = np.loadtxt(stream, ndmin=2)
    if (
        reference != "# Energy zero: ABSOLUTE"
        or not columns.startswith("#")
        or columns.split()[1:2] != ["Energy[eV]"]
        or not levels.startswith("# E(Fermi)")
        or not spread.startswith("# Gaussian broadening, FWHM")
        or not all(row.endswith(" eV") for row in (spread, levels))
    ):
        raise ValueError(f"Expected CP2K Gaussian curves on the absolute eV scale in {file.name}")
    ef = tuple(map(float, levels.rpartition("=")[2].split()[:-1]))
    width = float(spread.rpartition("=")[2].split()[0])
    names = columns.split()[2:]
    if (
        not np.isfinite((*ef, width)).all()
        or width <= 0
        or len(values) < 2
        or values.shape[1] != 1 + len(names)
        or not np.isfinite(values).all()
        or np.any(np.diff(values[:, 0]) <= 0)
    ):
        raise ValueError(f"Inconsistent energy grid or broadening in {file.name}")
    return first, ef, width, names, values.T


def mesh_dos(builder, folder, project, props):
    """Keep the original broadening. Reject mismatched or incomplete spin/kind tables."""
    header, levels, fwhm, labels, values = _grid(folder / f"{project}-curve-1.dos")
    spins = len(levels)
    if not (
        (spins == 1 and labels == ["Density", "Occupation"])
        or (spins == 2 and labels == ["Alpha_Density", "Occupation", "Beta_Density", "Occupation"])
    ):
        raise ValueError("Unrecognised spin channels in mesh DOS")
    matrix = values[1::2]
    tables = {}
    for file in folder.glob("*_curve-1.pdos"):
        match = re.fullmatch(
            re.escape(project) + r"-(ALPHA_|BETA_)?k(\d+)_curve-1\.pdos", file.name
        )
        if not match:
            continue
        spin, idx = match.groups()
        if bool(spin) != (spins == 2):
            raise ValueError("Mixed restricted and unrestricted PDOS")
        tables[int(spin == "BETA_"), int(idx)] = file
    count = len(tables) // spins
    if not count or set(tables) != {(i, j) for i in range(spins) for j in range(1, count + 1)}:
        raise ValueError("Missing PDOS channel")
    channels = []
    rows = []
    for i in range(spins):
        block = []
        names = []
        for j in range(1, count + 1):
            file = tables[i, j]
            line, level, width, cols, table = _grid(file)
            kind = re.search(r"\batomic kind\s+(\S+)", line)
            if (
                not kind
                or level != (levels[i],)
                or width != fwhm
                or not np.array_equal(values[0], table[0])
                or cols[:1] != ["total"]
                or len(cols) < 2
                or not header.endswith(line.partition(" at iteration ")[2])
                or not np.allclose(table[1], table[2:].sum(axis=0), atol=len(cols) * 1e-6)
            ):
                raise ValueError(f"Projection or reference mismatch in {file.name}")
            for orbital, data in zip(cols[1:], table[2:], strict=True):
                if len(orbital) != 1 or orbital not in "spdfghik":
                    raise ValueError("Expected angular momentum projections")
                names.append(
                    {
                        "label": f"{kind[1]} {orbital}",
                        "x_cp2k_kind": kind[1],
                        "l": "spdfghik".index(orbital),
                    }
                )
                block.append(data)
        if i and channels != names:
            raise ValueError("Different projection channels for alpha and beta")
        channels = names
        rows.append(block)
    if not np.allclose(np.sum(rows, axis=1), matrix, atol=len(channels) * 1e-6):
        raise ValueError("Incomplete mesh DOS projections")
    fermi = max(levels)
    info = dict(
        props,
        n_spin=spins,
        smearing_type="gaussian",
        smearing=fwhm / math.sqrt(8 * math.log(2)),
        fermi_energy_ev=fermi,
        x_cp2k_spin_fermi_ev=list(levels),
    )
    for sid, kind, key, array, extra in (
        ("dos_total", "dos.total", "dos", matrix, {}),
        ("dos_projected", "dos.projected", "projections", rows, {"channels": channels}),
    ):
        builder.add_binary(sid, kind, "energies", values[0] - fermi, section_extra=info | extra)
        builder.add_binary(sid, kind, key, np.asarray(array))
    return fermi, spins
