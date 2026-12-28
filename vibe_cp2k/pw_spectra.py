"""SIRIUS mesh bands, normalized CP2K histogram and Cartesian spin moments."""

import itertools
import math
import re

import numpy as np

from .observables import keyword

EV = 27.211386245981
PREFIX = "# VIBE_CP2K KPATH "


def path_indices(text, grid):
    """Connect user vertices by exact mesh samples. Do not interpolate energies."""
    vertices = []
    for row in text.splitlines():
        if not row.strip():
            continue
        label, *xyz = row.split()
        if not re.fullmatch(r"[\w.+-]{1,24}", label) or len(xyz) != 3:
            raise ValueError(
                "SIRIUS path needs a label and three fractional k coordinates per line"
            )
        p = np.array(xyz, float)
        v = p * grid
        if not np.all(abs(p) <= 1) or not np.allclose(v, np.rint(v), atol=1e-7, rtol=0):
            raise ValueError("Choose path vertices on NGRIDK within one reciprocal cell")
        vertices.append((label, np.rint(v).astype(int)))
    if len(vertices) < 2:
        raise ValueError("Choose at least two mesh vertices")
    samples = [vertices[0][1]]
    segments = []
    for (a, start), (b, stop) in itertools.pairwise(vertices):
        d = stop - start
        n = math.gcd(*d)
        if not n or n + len(samples) > 100000:
            raise ValueError("Empty or excessively long k path")
        pos = len(samples) - 1
        samples.extend(start + i * (d // n) for i in range(1, n + 1))
        segments.append(
            {"start": pos, "end": pos + n, "n_points": n + 1, "label_start": a, "label_end": b}
        )
    return np.array(samples), segments


def diagnostics(path, full=None):
    """Stream past SCF iterations, keeping only the final diagonalization."""
    kpts = {}
    values = {}
    spins = {}
    nb = fermi = None
    with path.open(errors="replace") as stream:
        for line in stream:
            if line.startswith("[print_info]"):
                row = line.split()[1:]
                if len(row) == 6 and row[0].isdigit():
                    kpts[int(row[0])] = list(map(float, row[1:5]))
            elif line.startswith("[diagonalize] Lowest band energies"):
                values = {}
            elif line.startswith("[diagonalize] ik:"):
                row = line.split()
                values[int(row[2])] = list(map(float, row[3:]))
            elif line.startswith("[info] number of bands"):
                nb = int(line.split()[-1])
            elif line.startswith("[find] Efermi"):
                fermi = float(line.split()[-1]) * EV
            elif line.startswith("[find] atom ") and "moment" in line:
                spins = {}
            elif line.startswith("[find]") and (
                match := re.match(r"\[find\]\s+(\d+)\s+\[([^\]]+)\]", line)
            ):
                spins[int(match[1])] = list(map(float, match[2].split(",")))
    if full is not None:
        _, coords, exact, _, _ = full
        if (
            not values
            or exact.shape[1] != nb
            or any(
                i >= len(coords) or not np.allclose(row, exact[i, : len(row)], atol=5.1e-7, rtol=0)
                for i, row in values.items()
            )
        ):
            raise ValueError("SIRIUS bands differ from the final SCF table")
        kpts = dict(enumerate(coords))
        values = dict(enumerate(exact))
    if (
        not kpts
        or set(kpts) != set(values)
        or set(kpts) != set(range(len(values)))
        or not nb
        or fermi is None
    ):
        raise ValueError("Incomplete SIRIUS k-point or band table")
    k = np.array([kpts[i] for i in range(len(kpts))])
    e = np.array([values[i] for i in range(len(kpts))]) * EV
    if (
        not 0 < e.shape[1] <= nb
        or not np.isfinite(e).all()
        or not np.isfinite(k).all()
        or not math.isfinite(fermi)
        or abs(k[:, 3].sum() - 1) > len(k) * 5.1e-7
    ):
        raise ValueError("Invalid SIRIUS band data or k weights")
    return k[:, :3], e, nb, fermi, spins


def histogram(source, nb, spinor):
    # CP2K normalizes hist by nbands and prints a placeholder zero for E_Fermi.
    data = np.loadtxt(source, skiprows=2, ndmin=2)
    if len(data) < 2 or data.shape[1] not in (3, 5) or not np.isfinite(data).all():
        raise ValueError("Invalid SIRIUS DOS")
    energy = data[:, 0] * EV
    de = (energy[-1] - energy[0]) / (len(energy) - 1)
    if de <= 0 or not np.allclose(np.diff(energy), de, rtol=0, atol=3e-7):
        raise ValueError("Nonuniform or repeated SIRIUS DOS")
    if data.shape[1] == 5 and (not spinor or not np.array_equal(data[:, 1:3], data[:, 3:5])):
        raise ValueError("Expected identical copies of the noncollinear spinor DOS")
    if np.min(data[:, 1:]) < 0 or abs(data[:, 1].sum() - 1) > len(data) * 5.01e-5:
        raise ValueError("Unexpected SIRIUS histogram normalization")
    return energy, data[:, 1] * nb * (1 if spinor else 2) / de, float(data[:, 2].sum())


def attach(builder, body, folder, project, text, natoms):
    report = {"method": "SIRIUS"}
    source = folder / "sirius.txt"
    moments = re.findall(r"PW_DFT\| Total magnetic moment \[mu_B\]\s+(\S+)\s+(\S+)\s+(\S+)", text)
    if moments:
        report["total_moment_muB"] = list(map(float, moments[-1]))
    if keyword(body, "OUTPUT") != "file:sirius.txt":
        return report
    if source.is_symlink() or not source.is_file() or "ground state is converged" not in text:
        raise ValueError("Missing converged SIRIUS diagnostics")
    from . import pw_fields

    full = pw_fields.read(folder) if pw_fields.DIRECTIVE in body else None
    k, e, nb, fermi, spins = diagnostics(source, full)
    occ = None
    spinor = keyword(body, "NUM_MAG_DIMS") == "3"
    grid = np.array(keyword(body, "NGRIDK").split(), int)
    if grid.shape != (3,) or np.min(grid) < 1 or np.any(grid > 4096):
        raise ValueError("Invalid SIRIUS mesh")
    if spinor:
        if set(spins) != set(range(natoms)):
            raise ValueError("Expected one SIRIUS moment per atom")
        vectors = np.array([spins[i] for i in range(natoms)])
        if vectors.shape != (natoms, 3) or not np.isfinite(vectors).all():
            raise ValueError("Invalid spin moments")
        report["site_moments_muB"] = vectors.tolist()
    report.update(fermi_eV=fermi, mesh_points=len(k), printed_bands=e.shape[1], computed_bands=nb)
    if full is not None:
        mesh, coords, _, occ, grids = full
        if not np.array_equal(grid, mesh) or len(grids) != (4 if spinor else 1):
            raise ValueError("Inconsistent SIRIUS mesh or magnetization")
    segments = []
    path = "\n".join(
        line.strip()[len(PREFIX) :] for line in body.splitlines() if line.strip().startswith(PREFIX)
    )
    if path:
        samples, segments = path_indices(path, grid)
        lookup = {tuple(np.rint(q * grid).astype(int) % grid): i for i, q in enumerate(k)}
        if len(lookup) != math.prod(grid) or len(k) != len(lookup):
            raise ValueError("Requested band path needs a full unshifted mesh")
        order = [lookup[tuple(p % grid)] for p in samples]
        e = e[order]
        if occ is not None:
            occ = occ[order]
        k = samples / grid
    source = folder / (project + "-1.dos")
    if source.is_symlink() or not source.is_file():
        raise ValueError("Missing SIRIUS histogram")
    energy, dos, nel = histogram(source, nb, spinor)
    report["integrated_occupation_e"] = nel
    if full is not None:
        if abs(coords[:, 3] @ full[3].sum(axis=1) - nel) > 0.01:
            raise ValueError("Inconsistent SIRIUS occupations and histogram")
        report["fft_integrals"] = pw_fields.volumes(builder, grids, nel)
        if pw_fields.DIRECTIVE + " PW" in body:
            from .plane_waves import attach as waves

            report.update(waves(builder, folder, full))
    props = {"structure_ref": "structure"}
    band = {
        "kpoints": k.tolist(),
        "n_spin": 1,
        "n_kpoints": len(k),
        "n_bands": e.shape[1],
        "spinor": spinor,
        "fermi": fermi,
    }
    if segments:
        band["segments"] = segments
    kind = "path" if segments else "SCF mesh order"
    builder.add_json(
        "bands",
        "bands",
        "kpath",
        band,
        section_extra=props | {"label": f"SIRIUS · lowest {e.shape[1]} of {nb} bands · {kind}"},
    )
    builder.add_binary("bands", "bands", "eigenvalues", e[None], "float64")
    if occ is not None:
        builder.add_binary("bands", "bands", "occupations", occ[None], "float64")
    builder.add_binary(
        "dos_total",
        "dos.total",
        "energies",
        energy,
        "float64",
        section_extra=props
        | {"label": "SIRIUS · total DOS (states/eV)", "n_spin": 1, "fermi_energy_ev": fermi},
    )
    builder.add_binary("dos_total", "dos.total", "dos", dos[None], "float64")
    return report
