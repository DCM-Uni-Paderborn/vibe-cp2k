"""Read CP2K's printed tables in their native units, with explicit QVF conversions."""

import re
from pathlib import Path

import numpy as np


def stress_tensor(log):
    header = re.compile(
        r"(?im)^\s*STRESS\|\s+(?:analytical|numerical) stress tensor \[(bar|GPa|kbar)\]\s*$"
    )
    matches = list(header.finditer(log))
    if not matches:
        return None
    match = matches[-1]
    rows = log[match.end() :].strip().splitlines()[1:4]
    if len(rows) != 3 or any(
        line.split()[:2] != ["STRESS|", axis] for line, axis in zip(rows, "xyz")
    ):
        raise ValueError("Incomplete CP2K stress tensor")
    matrix = np.asarray([row.split()[2:] for row in rows], dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("Invalid stress values")
    # CP2K reports positive compression. QVF defines p = -trace(sigma)/3.
    pascal = {"bar": 1e5, "kbar": 1e8, "gpa": 1e9}[match[1].lower()]
    return -matrix * pascal * (5.29177210903e-11**3 / 4.3597447222071e-18)


def modes(log, symbols):
    marker = "NORMAL MODES - CARTESIAN DISPLACEMENTS"
    if marker not in log:
        return None
    rows = log.rsplit(marker, 1)[-1].splitlines()
    meta = {"symbols": symbols, "frequencies": []}
    vectors = []
    for i, line in enumerate(rows):
        if not re.match(r"\s*VIB\|\s*Frequency \(cm\^-1\)", line):
            continue

        def numbers(row):
            a = np.asarray(row.split(")", 1)[1].split(), dtype=float)
            if not np.isfinite(a).all():
                raise ValueError("Invalid vibrational data")
            return a.tolist()

        frequencies = numbers(line)
        meta["frequencies"].extend(frequencies)
        for j in range(i + 1, min(i + 10, len(rows))):
            if "IR int" in rows[j] and "KM/MOLE" in rows[j].upper():
                meta.setdefault("ir_intensities", []).extend(numbers(rows[j]))
            if rows[j].split()[:2] == ["ATOM", "EL"]:
                break
        else:
            raise ValueError("Missing normal mode displacements")
        atoms = [row.split() for row in rows[j + 1 : j + 1 + len(symbols)]]
        if len(atoms) != len(symbols) or any(
            row[:2] != [str(k), symbol] for k, (row, symbol) in enumerate(zip(atoms, symbols), 1)
        ):
            raise ValueError("Vibration atom order differs from structure")
        values = np.asarray([row[2:] for row in atoms], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Invalid displacement")
        vectors.extend(values.reshape(len(symbols), len(frequencies), 3).transpose(1, 0, 2))
    if not vectors or len(meta.get("ir_intensities", vectors)) != len(vectors):
        raise ValueError("Incomplete mode list")
    return meta, np.asarray(vectors)


def bands(text):
    sets = re.split(r"(?m)^#\s*Set\s+\d+:", text)[1:]
    if not sets:
        raise ValueError("Missing CP2K band header")
    segments = []
    points = []
    states = []
    for data in sets:
        match = re.match(r"\s*(\d+) special points, (\d+) k-points, (\d+) bands", data)
        if not match:
            raise ValueError("Unknown band header")
        ns, nk, nb = map(int, match.groups())
        labels = [x.split()[-1] for x in data.splitlines() if re.match(r"#\s+Special point ", x)]
        if len(labels) != ns or ns < 2 or nk < ns or (nk - 1) % (ns - 1):
            raise ValueError("Band labels do not match samples")
        step = (nk - 1) // (ns - 1)
        for i in range(ns - 1):
            start = len(points) + i * step
            segments.append(
                {
                    "start": start,
                    "end": start + step,
                    "n_points": step + 1,
                    "label_start": labels[i],
                    "label_end": labels[i + 1],
                }
            )
        blocks = re.split(r"(?m)^#\s+Point\s+", data)[1:]
        if len(blocks) not in (nk, 2 * nk):
            raise ValueError("Incomplete band data")
        state = np.full((len(blocks) // nk, nk, nb, 2), np.nan)
        coords = {}
        for block in blocks:
            head, unit, *rows = block.strip().splitlines()
            no, _, spin, x, y, z, *_ = head.split()
            k = int(no) - 1
            ch = int(spin.rstrip(":")) - 1
            if not 0 <= k < nk or not 0 <= ch < len(state) or "[eV]" not in unit or len(rows) != nb:
                raise ValueError("Unknown band units, point number or shape")
            coords[k] = [float(x), float(y), float(z)]
            state[ch, k] = np.asarray([row.split()[1:3] for row in rows], dtype=float)
        if not np.isfinite(state).all():
            raise ValueError("Missing eigenvalue or occupation")
        points.extend(coords[k] for k in range(nk))
        states.append(state)
    data = np.concatenate(states, axis=1)
    return {
        "n_spin": len(data),
        "n_kpoints": len(points),
        "n_bands": data.shape[2],
        "segments": segments,
        "kpoints": points,
    }, data


def attach(builder, base, log, folder=None, project="calculation"):
    import sys

    added = []
    props = {"structure_ref": next(s.id for s in base.sections if s.kind == "structure")}

    def attempt(task):
        try:
            task()
        except (ValueError, IndexError, OSError) as exc:
            print(f"{task.__name__} kept in native output: {exc}", file=sys.stderr)

    @attempt
    def stress():
        tensor = stress_tensor(log)
        sid = next((s.id for s in base.sections if s.kind == "forces"), None)
        if tensor is not None and sid:
            builder.add_binary(sid, "forces", "stress", tensor)
            added.append("stress")

    @attempt
    def vibrations():
        found = modes(log, [a.symbol for a in base.read_structure().atoms])
        if found is None:
            return
        meta, vectors = found
        builder.add_json(
            "modes",
            "vibrations",
            "metadata",
            meta,
            section_extra=props | {"label": "CP2K normal modes"},
        )
        builder.add_binary("modes", "vibrations", "displacements", vectors)
        added.append("modes")
        if "ir_intensities" in meta:
            spectrum = {
                "frequencies": meta["frequencies"],
                "intensities": meta["ir_intensities"],
                "x_units": "cm-1",
                "y_units": "km_per_mol",
                "sampling": "lines",
            }
            builder.add_json(
                "ir",
                "spectra.ir",
                "spectrum",
                spectrum,
                section_extra=props | {"label": "CP2K infrared"},
            )
            added.append("ir")

    @attempt
    def ultraviolet():
        from .excitations import bse_lines

        bse = bse_lines(log)
        if bse:
            rows = bse["bse_states"]
            if "oscillator_strength" in rows[0]:
                builder.add_json(
                    "uvvis",
                    "spectra.uvvis",
                    "spectrum",
                    {
                        "frequencies": [s["energy_eV"] for s in rows],
                        "intensities": [s["oscillator_strength"] for s in rows],
                        "x_units": "ev",
                        "y_units": "dimensionless",
                        "sampling": "lines",
                    },
                    section_extra=props
                    | {"label": "BSE · " + bse["bse_diagonalization"] + " · " + bse["bse_spin"]},
                )
                added.append("uvvis")
            return
        if "TDDFPT run converged" not in log:
            return
        tail = log.rsplit("Transition dipole (a.u.)", 1)[-1]
        if "energy (eV)" not in tail:
            return
        peaks = []
        for row in tail.splitlines():
            if not re.match(r"^\s*TDDFPT\|\s+\d+\s+", row):
                if peaks:
                    break
                continue
            fields = row.split()
            if len(fields) != 7 or int(fields[1]) != len(peaks) + 1:
                raise ValueError("Unexpected transition table")
            peaks.append((float(fields[2]), float(fields[-1])))
        if peaks:
            builder.add_json(
                "uvvis",
                "spectra.uvvis",
                "spectrum",
                {
                    "frequencies": [x for x, y in peaks],
                    "intensities": [y for x, y in peaks],
                    "x_units": "ev",
                    "y_units": "dimensionless",
                    "sampling": "lines",
                },
                section_extra=props | {"label": "TDDFPT · oscillator strengths"},
            )
            added.append("uvvis")

    mesh = None

    @attempt
    def curves():
        nonlocal mesh
        from .spectra import mesh_dos

        if (
            folder
            and (folder / f"{project}-curve-1.dos").is_file()
            and any(folder.glob(f"{project}-*_curve-1.pdos"))
        ):
            mesh = mesh_dos(builder, folder, project, props)
            added.extend(("dos_total", "dos_projected"))

    @attempt
    def dispersion():
        paths = [
            p for p in (folder or Path.cwd()).glob("*.bs") if p.is_file() and not p.is_symlink()
        ]
        if len(paths) != 1:
            return
        path, values = bands(paths[0].read_text())
        if mesh:
            if mesh[1] != path["n_spin"]:
                raise ValueError("Band and mesh spin counts disagree")
            path["fermi"] = mesh[0]
        builder.add_json(
            "bands", "bands", "kpath", path, section_extra=props | {"label": "CP2K band path (eV)"}
        )
        for i, key in enumerate(("eigenvalues", "occupations")):
            builder.add_binary("bands", "bands", key, values[..., i])
        added.append("bands")

    return added


def final_path():
    """Import a converged CP2K NEB path with cell vectors and correctly scaled energies."""
    import tempfile

    from qvf.convert import import_xyz
    from qvf.units import HARTREE_IN_EV

    src = Path("calculation-FINAL-1.xyz")
    dest = Path("calculation-band.qvf")
    if not src.is_file() or src.is_symlink() or dest.exists() or dest.is_symlink():
        return
    rows = src.read_text().splitlines()
    i = 0
    count = 0
    while i < len(rows):
        if not rows[i].strip():
            i += 1
            continue
        n = int(rows[i])
        if n < 1 or i + n + 2 > len(rows):
            raise ValueError("Incomplete NEB path")
        match = re.search(r"\bReplica=\s*(\d+)\s+Energy=\s*(\S+)", rows[i + 1])
        if not match or int(match[1]) != count + 1:
            raise ValueError("Unexpected NEB image sequence")
        rows[i + 1] = (
            rows[i + 1][: match.start()] + f"energy={float(match[2]) * HARTREE_IN_EV:.16g}"
        )
        i += 2 + n
        count += 1
    with tempfile.TemporaryDirectory(dir=".", prefix=".path-") as work:
        xyz = Path(work) / "band.xyz"
        xyz.write_text("\n".join(rows) + "\n")
        from vibeviewer.qvf import QVFReader

        from .analysis import frame_data
        from .archive import validate_archive
        from .observables import attach
        from .special import path_profile
        from .volumes import builder_for

        source = Path(work) / "replicas.qvf"
        import_xyz(xyz, source)
        with QVFReader(source) as reader:
            coords, _, pbc, cells, _, meta = frame_data(reader)
            b = builder_for(reader)
            attach(b, path_profile(coords, meta["energies"], cells, pbc))
            result = Path(work) / "profile.qvf"
            b.write(result)
            validate_archive(result)
            dest.hardlink_to(result)
