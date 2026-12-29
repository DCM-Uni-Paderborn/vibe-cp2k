"""Convert counterpoise, transport and Monte Carlo results without inventing MD times."""

import os
import re
import tempfile
from pathlib import Path

import numpy as np
from vibeviewer.qvf_writer import QVFArchiveBuilder, structure_payload

from .archive import validate_archive
from .core import SYMBOL_TO_Z
from .edit import parse
from .observables import attach, keyword
from .subsystems import _blocks


def counterpoise(text):
    def reported(key):
        hit = re.findall(re.escape(key) + r":\s+(\S+)", text)
        if len(hit) != 1 or not np.isfinite(float(hit[0])):
            raise ValueError("Missing or repeated BSSE results")
        return float(hit[0])

    result = {
        "method": "BSSE",
        "corrected_total_Ha": reported("CP-corrected Total energy"),
        "interaction_Ha": reported("BSSE-free interaction energy"),
    }
    blocks = re.split(r"FRAGMENT CONF:\s+([01]+)\s+FRAGMENT SUBCONF:\s+([01]+)", text)
    terms = {}
    for mask, sub, body in zip(blocks[1::3], blocks[2::3], blocks[3::3], strict=True):
        energies = re.findall(r"(?m)^\s*Total energy:\s+(\S+)\s*$", body)
        if len(energies) == 1:
            terms[mask, sub] = float(energies[0])
    if set(terms) == {("10", "10"), ("01", "01"), ("11", "10"), ("11", "01"), ("11", "11")}:
        full = terms["11", "11"]
        bare = full - terms["10", "10"] - terms["01", "01"]
        interaction = full - terms["11", "10"] - terms["11", "01"]
        corrected = full + interaction - bare
        if not np.allclose(
            [corrected, interaction],
            [result["corrected_total_Ha"], result["interaction_Ha"]],
            rtol=0,
            atol=5.1e-7,
        ):
            raise ValueError("Printed and reconstructed counterpoise values disagree")
        result.update(
            interaction_Ha=interaction,
            uncorrected_interaction_Ha=bare,
            bsse_correction_Ha=interaction - bare,
            corrected_total_Ha=corrected,
        )
    return result


def transport(folder, project, log):
    hits = re.findall(r"NEGF\|\s+Electric current \(A\)\s+(\S+)", log)
    spins = re.findall(r"NEGF\|\s+(Alpha|Beta)-spin electric current \(A\)\s+(\S+)", log)
    if spins:
        if hits or [s for s, _ in spins] != ["Alpha", "Beta"]:
            raise ValueError("Incomplete NEGF spin current")
        currents = [float(v) for _, v in spins]
        hits = [sum(currents)]
    if len(hits) != 1 or not np.isfinite(float(hits[0])) or "NEGF run converged" not in log:
        raise ValueError("Missing converged two-contact NEGF result")
    data = {"method": "NEGF", "current_A": float(hits[0])}
    if spins:
        data["spin_current_A"] = currents
    contacts = re.findall(
        r"NEGF\|\s+Fermi level at (\S+) Kelvin \(a\.u\.\):\s+(\S+)\s+(?:NEGF\|[^\n]*\n[ \t]*){0,3}NEGF\|\s+Electro-chemical potential .*?:\s+(\S+)",
        log,
    )
    if len(contacts) >= 2:
        t, ef, mu = np.array(contacts[-2:], float).T
        if not np.isfinite([t, ef, mu]).all():
            raise ValueError("Invalid contact levels")
        data.update(
            contact_temperatures_K=t.tolist(),
            contact_fermi_Ha=ef.tolist(),
            contact_mu_Ha=mu.tolist(),
        )
    for ext, key in (("trans", "transmission_G0"), ("dos", "scattering_DOS")):
        files = list(
            folder.glob(project + ("-transm-*." if ext == "trans" else "-device-*.") + ext)
        )
        if len(files) != 1 or files[0].is_symlink():
            raise ValueError("Expected one regular transport file per observable")
        x = np.loadtxt(files[0], ndmin=2)
        if (
            len(x) < 2
            or x.shape[1] != (4 if spins else 2)
            or not np.isfinite(x).all()
            or np.any(np.diff(x[:, 0]) <= 0)
        ):
            raise ValueError("Invalid NEGF table")
        if "grid_eV" in data and not np.array_equal(data["grid_eV"], x[:, 0]):
            raise ValueError("NEGF energy grids differ")
        if spins:
            if not np.allclose(x[:, 1], x[:, 2:].sum(axis=1), rtol=1.0e-7, atol=1.0e-11):
                raise ValueError("NEGF total and spin components disagree")
            data["spin_" + key] = x[:, 2:].T.tolist()
        data.update(grid_eV=x[:, 0].tolist())
        data[key] = x[:, 1].tolist()
    return data


def geometry(body):
    (force,) = _blocks(parse(body), "FORCE_EVAL")
    (sub,) = _blocks(force, "SUBSYS")
    (coord,) = _blocks(sub, "COORD")
    rows = [line.split() for line in coord.children if isinstance(line, str) and line.strip()]
    if not rows or any(
        (
            len(row) != 4
            and not (len(row) == 6 and re.fullmatch(r"frag[0-9]+", row[4]) and row[5].isdigit())
        )
        or row[0] not in SYMBOL_TO_Z
        for row in rows
    ):
        raise ValueError("Expected simple Cartesian element coordinates")
    (block,) = _blocks(sub, "CELL")
    cell = "\n".join(block.lines())
    box = (
        np.diag(list(map(float, keyword(cell, "ABC").split())))
        if keyword(cell, "ABC")
        else np.array([list(map(float, keyword(cell, k).split())) for k in "ABC"])
    )
    if box.shape != (3, 3) or keyword(cell, "SCALED") or keyword(cell, "UNIT"):
        raise ValueError("Use inline Cartesian cell vectors")
    pbc = [k in keyword(cell, "PERIODIC") for k in "XYZ"]
    return (
        [r[0] for r in rows],
        np.array([r[1:4] for r in rows], float),
        box if any(pbc) else None,
        pbc,
    )


def coordinates(path, symbols, tempered):
    """Match fixed-composition MC samples to their own energy records."""
    energy = path.with_suffix(".ener") if tempered else path.with_name("mc_energies")
    if energy.is_symlink() or path.is_symlink():
        raise ValueError("Expected regular MC files")
    n = len(symbols)
    with path.open() as stream, energy.open() as en:
        if tempered:
            en.readline()
        previous = -1
        e = np.nan
        for line in stream:
            if int(line) != n:
                raise ValueError("MC atom count differs from the structure")
            header = stream.readline().strip()
            rows = [stream.readline().split() for _ in symbols]
            # PSF-based molecular moves can print element labels in upper case.
            if any(
                len(r) != 4 or r[0].casefold() != s.casefold()
                for r, s in zip(rows, symbols, strict=True)
            ):
                raise ValueError("MC atom order differs from the structure")
            frame = np.array([r[1:4] for r in rows], float)
            row = en.readline().split()
            if tempered:
                m = re.match(r"i\s*=\s*(\d+)\s*,E\s*=\s*(\S+)", header)
                if (
                    not m
                    or len(row) < 2
                    or int(m[1]) != int(row[0])
                    or not np.isclose(float(m[2]), float(row[1]), atol=1e-8, rtol=0)
                ):
                    raise ValueError("TMC energy and configuration disagree")
                step, e = int(row[0]), float(row[1])
            elif header == "FINAL BOX 1" and row[:2] == ["Final", "Energies:"]:
                if (
                    len(row) != 3
                    or previous < 0
                    or not np.isclose(float(row[2]), e, atol=1e-8, rtol=0)
                    or not np.isfinite(frame).all()
                    or any(s.strip() for s in stream)
                ):
                    raise ValueError("Invalid final MC sample")
                break
            elif (
                header == "INITIAL BOX 1" and len(row) == 3 and row[:2] == ["Initial", "Energies:"]
            ):
                step, e = 0, float(row[2])
            else:
                m = re.fullmatch(r"BOX 1,\s+STEP\s+(\d+)", header)
                if not m or len(row) != 2 or int(m[1]) != int(row[0]):
                    raise ValueError("Unmatched single-box MC energy")
                step, e = int(row[0]), float(row[1])
            if step <= previous or not np.isfinite(e) or not np.isfinite(frame).all():
                raise ValueError("Nonmonotone or invalid MC samples")
            previous = step
            yield step, e, frame
        if any(s.strip() for s in en):
            raise ValueError("Unmatched MC energies")


def save(b, report, symbols, xyz, box, pbc, target, *, attached=False):
    if os.path.lexists(target):
        return
    atoms = [
        {"symbol": s, "atomic_number": SYMBOL_TO_Z[s], "position": r.tolist()}
        for s, r in zip(symbols, xyz, strict=True)
    ]
    b.add_json("structure", "structure", "structure", structure_payload(atoms, pbc, box))
    if not attached:
        attach(b, report)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        path = Path(tmp) / "run.qvf"
        b.write(path)
        validate_archive(path)
        target.hardlink_to(path)


def convert(run, body, log, project):
    folder = log.parent
    symbols, xyz, box, pbc = geometry(body)

    def builder():
        return QVFArchiveBuilder(program="CP2K", calculation=run)

    if run in ("BSSE", "NEGF"):
        text = log.read_text(errors="replace")
        b = builder()
        if run == "BSSE":
            report = counterpoise(text)
            b.set_root(
                "energies", {"total": {"value": report["corrected_total_Ha"], "units": "hartree"}}
            )
        else:
            report = transport(folder, project, text)
            b.add_binary(
                "dos_total",
                "dos.total",
                "energies",
                np.array(report["grid_eV"]),
                "float64",
                section_extra={
                    "label": "NEGF · scattering region",
                    "structure_ref": "structure",
                    "n_spin": 2 if "spin_current_A" in report else 1,
                },
            )
            b.add_binary(
                "dos_total",
                "dos.total",
                "dos",
                np.array(report.get("spin_scattering_DOS", [report["scattering_DOS"]])),
                "float64",
            )
        save(b, report, symbols, xyz, box, pbc, log.with_suffix(".qvf"))
        return
    if run == "TAMC":
        from .trajectory import _xyz_frames

        traces = [p for p in folder.glob(project + "-COLVAR-*.metadynLog") if not p.is_symlink()]
        trace = np.loadtxt(traces[0], ndmin=2) if len(traces) == 1 else None
        for path in folder.glob(project + "-pos-*_*.xyz"):
            if path.is_symlink():
                continue
            frames = list(_xyz_frames(path))
            if not frames or any(list(f[3]) != symbols for f in frames):
                raise ValueError("Mismatched TAMC trial coordinates")
            steps, times, energies, _, positions, _ = zip(*frames, strict=True)
            data = {
                "method": "TAMC · HMC trial",
                "step": list(steps),
                "time_fs": list(times),
                "potential_Ha": list(energies),
            }
            index = int(path.stem.split("_")[-1])
            data["cycle"] = index
            if trace is not None and index < len(trace) and trace.shape[1] >= 4:
                data.update(
                    slow_time_fs=float(trace[index, 0]),
                    extended_coordinate_au=float(trace[index, 1]),
                    collective_variable_au=float(trace[index, 2]),
                )
            b = builder()
            series(b, symbols, np.asarray(positions), data)
            save(b, data, symbols, positions[0], box, pbc, path.with_suffix(".qvf"))
        return
    tempered = run == "TMC"
    files = (
        sorted(folder.glob("tmc_trajectory_T*.xyz")) if tempered else [folder / "mc_coordinates"]
    )
    if not files:
        raise ValueError("No sampled TMC temperatures. Check MPI ranks and WALLTIME")
    for path in files:
        b = builder()
        data = {"method": run, "step": [], "potential_Ha": []}
        if tempered:
            data["temperature_K"] = float(path.stem.split("_T")[-1])
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            raw = Path(temp) / "coordinates"
            with raw.open("wb") as stream:
                for step, e, frame in coordinates(path, symbols, tempered):
                    data["step"].append(step)
                    data["potential_Ha"].append(e)
                    frame.tofile(stream)
            if not data["step"]:
                raise ValueError("Empty MC trajectory")
            positions = np.memmap(
                raw, dtype=float, mode="r", shape=(len(data["step"]), len(symbols), 3)
            )
            series(b, symbols, positions, data)
            save(
                b,
                data,
                symbols,
                positions[0],
                box,
                pbc,
                path.with_suffix(".qvf") if tempered else log.with_suffix(".qvf"),
            )


def series(b, symbols, positions, data, *, pbc=None):
    b.add_json(
        "trajectory",
        "trajectory",
        "metadata",
        {
            "symbols": symbols,
            "n_frames": len(positions),
            "energies": data["potential_Ha"],
            **({"pbc": list(pbc)} if pbc is not None else {}),
        },
        section_extra={"structure_ref": "structure", "label": data["method"]},
    )
    b.add_binary("trajectory", "trajectory", "coords", positions, "float64")
    if "time_fs" in data:
        b.add_binary("trajectory", "trajectory", "times", np.array(data["time_fs"]), "float64")
