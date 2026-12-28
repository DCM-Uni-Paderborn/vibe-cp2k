"""Attach CP2K dynamics records only to matching structures and step numbers."""

import hashlib
import re

import numpy as np

from .dynamics import array, cell_metrics

AU_VELOCITY = 0.529177210903 / 0.024188843265857
BONDED = ("BOND", "ANGLE", "UBRAD", "TORSION", "IMPTORS", "OPBEND")
EWALD = (
    "INITIAL GSPACE ENERGY",
    "INITIAL NONBONDED ENERGY",
    "SELF ENERGY CORRECTION",
    "NEUT. BACKGROUND",
    "BONDED CORRECTION",
)


def contributions(lines):
    """One explicit native evaluation per entry. Preserve printed precision and units."""
    current = {}
    for line in lines:
        if "FIST energy contributions in kcal/mol" in line:
            for label, value in re.findall(
                r"([A-Z]+)\s*=\s*(\S+)", next(lines, "") + next(lines, "")
            ):
                if label in BONDED:
                    current[label.lower() + "_kcal_mol"] = float(value)
        if "[hartree]" in line and "=" in line:
            term, _, value = line.partition("[hartree]")
            if term.strip() in EWALD:
                current[term.strip().lower().replace(" ", "_").replace(".", "") + "_Ha"] = float(
                    value.strip().lstrip("=")
                )
        if "ENERGY|" in line and re.search(r"\(\s*FIST\s*\)", line):
            if current:
                current["total_Ha"] = float(line.split()[-1])
                yield current
            current = {}


def convergence(log, report, steps):
    data = {}
    current = None
    labels = {
        "Maximum gradient": "max_gradient",
        "RMS gradient": "rms_gradient",
        "Maximum step size": "max_step",
        "RMS step size": "rms_step",
        "Internal pressure [bar]": "internal_pressure_bar",
    }
    report["optimization_completed"] = False
    with log.open(errors="replace") as stream:
        for line in stream:
            if "GEOMETRY OPTIMIZATION COMPLETED" in line:
                report["optimization_completed"] = True
            if not line.lstrip().startswith("OPT|"):
                continue
            label, _, value = line.split("|", 1)[1].strip().rpartition(" ")
            label = label.strip()
            if label == "Step number":
                current = data.setdefault(int(value), {})
            if current is None:
                continue
            if label in labels:
                current[labels[label]] = float(value)
            if label.endswith(" is converged") and label[:-13] in labels:
                current[labels[label[:-13]] + "_ok"] = value == "YES"
    for key in sorted({k for item in data.values() for k in item}):
        report[key] = [data.get(s, {}).get(key) for s in steps]
    if steps[-1] not in data and report["optimization_completed"]:
        report["final_repeat_step"] = steps[-1]


def stress(path, report, times):
    with path.open() as stream:
        header = stream.readline()
        names = re.findall(r"\b([xyz]{2})\s*\[bar\]", header)
        if names != [a + b for a in "xyz" for b in "xyz"]:
            raise ValueError("Expected CP2K stress in bar, ordered xx through zz")
        rows = array(np.loadtxt(stream, ndmin=2))
    if rows.shape[1] != 11 or (np.diff(rows[:, 0]) <= 0).any() or np.any(rows[:, 0] % 1):
        raise ValueError("Invalid CP2K stress steps")
    table = {int(row[0]): row for row in rows}
    stresses = []
    pressure = []
    for step, t in zip(report["step"], times, strict=True):
        if step not in table:
            stresses.append(None)
            pressure.append(None)
            continue
        row = table[step]
        if t is not None and abs(row[1] - t) > 5.01e-4:
            raise ValueError("Stress time mismatch")
        tensor = -row[2:].reshape(3, 3) * 1e-4
        stresses.append(tensor.tolist())
        pressure.append(float(-tensor.trace() / 3))
    report.update(stress_GPa=stresses, pressure_GPa=pressure)


def mixed_history(path, body, report):
    """Align the GENMIX energy records, including strided and restarted runs."""
    from .observables import keyword

    formula = keyword(body, "MIXING_FUNCTION")
    if not formula or not path.is_file() or path.is_symlink():
        return
    weights = [float(w) for w in keyword(body, "VALUES").split()]
    if formula == "w*X+(1-w)*Y" and len(weights) == 1:
        weights.append(1 - weights[0])
    elif formula != "+".join(f"w{i}*x{i}" for i in range(1, len(weights) + 1)):
        return
    count = len(weights)
    if count < 2 or not np.isfinite(weights).all():
        raise ValueError("Invalid MIXED weights")
    rows = {}
    wanted = set(report["step"])
    last = -1
    with path.open() as stream:
        for line in stream:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            fields = line.split()
            step = int(fields[0])
            if step <= last or len(fields) != count + 4:
                raise ValueError("Unexpected MIXED step or component count")
            last = step
            if step in wanted:
                # The last column is CP2K's reference energy.
                time, energy, *parts = map(float, fields[1:-1])
                if (
                    not np.isfinite([time, energy, *parts]).all()
                    or abs(np.dot(parts, weights) - energy) > 2e-9
                ):
                    raise ValueError("MIXED energy and component sum disagree")
                rows[step] = (time, energy, parts)
    for step, t, e in zip(report["step"], report["time_fs"], report["potential_Ha"], strict=True):
        if t is None:
            continue
        if step not in rows or abs(t - rows[step][0]) > 5.01e-4 or abs(e - rows[step][1]) > 1e-8:
            raise ValueError("MIXED energies cannot be aligned to position samples")
    for j, w in enumerate(weights):
        report[f"component_{j + 1}_weight"] = w
        report[f"component_{j + 1}_Ha"] = [
            rows[s][2][j] if s in rows else None for s in report["step"]
        ]


def history(builder, body, xyz, steps, log, cells, optimization, work):
    from .observables import attach, force_metrics, model
    from .trajectory import _xyz_frames

    report, groups = model(builder, body, xyz.parent)
    if re.search(r"(?im)^\s*RUN_TYPE\s+EHRENFEST_DYN\b", body):
        report["method"] = "EHRENFEST_DYN"
        with log.open(errors="replace") as stream:
            moments = []
            for line in stream:
                if "Dipole moment [Debye]" in line:
                    hit = re.match(r"\s*X=\s*(\S+)\s+Y=\s*(\S+)\s+Z=\s*(\S+)", next(stream, ""))
                    if hit:
                        moments.append([float(v) for v in hit.groups()])
        if steps == list(range(len(moments))) and np.isfinite(moments).all():
            for i, axis in enumerate("xyz"):
                report["dipole_" + axis + "_Debye"] = [row[i] for row in moments]
    if re.search(r"(?im)^\s*METHOD\s+MIXED\b", body):
        report["method"] = "MIXED"

    def path(suffix):
        return xyz.with_name(re.sub(r"-pos-(\d+)\.xyz$", suffix, xyz.name))

    vectors = [("FORCES", "frc", "forces_Ha_bohr"), ("VELOCITIES", "vel", "velocities_A_fs")]
    if (
        not report
        and not optimization
        and not any(
            re.search(r"(?im)^\s*&" + k + r"\b", body) for k in ("VELOCITIES", "STRESS", "FORCES")
        )
    ):
        return
    report.update(
        step=steps,
        run_type="EHRENFEST_DYN"
        if report.get("method") == "EHRENFEST_DYN"
        else optimization or "MD",
    )
    report.setdefault("method", "CP2K")
    if not groups:
        groups = {"all": None}
    times = []
    energies = []
    for _, time, e, symbols, _, _ in _xyz_frames(xyz):
        times.append(time)
        energies.append(e)
    if len(steps) != len(times):
        if len(steps) != len(times) + 1:
            raise ValueError("Unmatched position samples")
        times.insert(0, None)
        energies.insert(0, None)
    report["potential_Ha"] = energies
    if cells is not None:
        report.update(cell_metrics(cells))
    if optimization:
        convergence(log, report, steps)
    else:
        report["time_fs"] = times
        if report["method"] == "MIXED":
            mixed_history(path(r"-mix-\1.ener"), body, report)
        table = path(r"-\1.ener")
        if table.is_file() and not table.is_symlink():
            data = array(np.loadtxt(table, ndmin=2))
            if data.shape[1] == 7 and np.all(np.diff(data[:, 0]) > 0):
                rows = {row[0]: row for row in data}
                for s, t, e in zip(steps, times, energies, strict=True):
                    if s in rows and t is not None and abs(rows[s][1] - t) > 5.01e-4:
                        raise ValueError("MD energy time mismatch")
                    if s in rows and e is not None and abs(rows[s][4] - e) > 1.0e-7:
                        raise ValueError("MD potential energy differs from position history")
                for i, key in ((2, "kinetic_Ha"), (3, "temperature_K"), (5, "conserved_Ha")):
                    report[key] = [float(rows[s][i]) if s in rows else None for s in steps]
        if report["method"] == "FIST" and "&DERIVATIVES" in body.upper():
            with log.open(errors="replace") as stream:
                terms = list(contributions(stream))
            # CP2K recomputes the boundary energy on a restart, but writes
            # the position, force and velocity histories from the next step.
            if len(terms) == len(steps) + 1 and steps[0] > 0:
                prior = xyz.with_name("checkpoint.xyz")
                start = re.search(r"(?im)^\s*STEP_START_VAL\s+(\d+)\s*$", body)
                if (
                    start
                    and int(start[1]) + 1 == steps[0]
                    and prior.is_file()
                    and not prior.is_symlink()
                ):
                    frame = next(_xyz_frames(prior), None)
                    if (
                        frame
                        and frame[0] + 1 == steps[0]
                        and frame[3] == symbols
                        and abs(frame[2] - terms[0]["total_Ha"]) <= 1e-8
                    ):
                        terms = terms[1:]
            if len(terms) != len(steps) or not np.allclose(
                [v["total_Ha"] for v in terms], energies, rtol=0, atol=1e-8
            ):
                raise ValueError("FIST contributions cannot be matched to the saved energies")
            for key in sorted(set.intersection(*(set(v) for v in terms)) - {"total_Ha"}):
                report[key] = [row[key] for row in terms]
    tensor = path(r"-\1.stress")
    if tensor.is_file() and not tensor.is_symlink():
        stress(tensor, report, times)
    binaries = {}
    for keyword, tag, key in vectors:
        file = path("-" + tag + r"-\1.xyz")
        if not file.is_file() or file.is_symlink():
            continue
        match = re.search(r"(?ims)^\s*&" + keyword + r"\b(.*?)&END\b", body)
        if not match:
            continue
        unit = re.search(r"(?im)^\s*UNIT\s+(\S+)", match[1])
        if unit and unit[1].strip('"').lower() != (
            "bohr*au_t^-1" if tag == "vel" else "hartree*bohr^-1"
        ):
            continue
        if groups["all"] is None:
            groups = {"all": list(range(len(symbols)))}
        index = {n: i for i, n in enumerate(steps)}
        target = work / (key + ".bin")
        with target.open("xb") as spool:
            seen = set()
            for step, t, e, names, a, _ in _xyz_frames(file):
                if step not in index:
                    continue
                i = index[step]
                if (
                    names != symbols
                    or step in seen
                    or (times[i] is not None and (t is None or abs(times[i] - t) > 5.01e-4))
                    or (energies[i] is not None and abs(energies[i] - e) > 1e-7)
                ):
                    raise ValueError(f"{keyword} atom, step, energy or time mismatch")
                seen.add(step)
                if tag == "frc":
                    for metric, value in force_metrics(a, groups).items():
                        if metric not in report:
                            report[metric] = [None] * len(steps)
                        report[metric][i] = value
                values = a if tag == "frc" else a * AU_VELOCITY
                spool.seek(i * len(symbols) * 3 * 8)
                values.astype("<f8", copy=False).tofile(spool)
        if len(seen) == len(steps):
            binaries[key] = target
        elif seen:
            report[key + "_coverage"] = f"{len(seen)}/{len(steps)} · no complete vector history"
    attach(builder, report)
    files = {}
    for key, target in binaries.items():
        # Obtain the canonical member path and dtype from the public writer,
        # then stream the remaining frames alongside the coordinate spool.
        with target.open("rb") as stream:
            sample = np.fromfile(stream, dtype="<f8", count=len(symbols) * 3).reshape(1, -1, 3)
            stream.seek(0)
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        builder.add_binary("cp2k_results", "x_cp2k.analysis", "x_" + key, sample, "float64")
        spec = next(s for s in builder.manifest["sections"] if s["id"] == "cp2k_results")[
            "members"
        ]["x_" + key]
        spec["shape"][0] = len(steps)
        spec["sha256"] = digest
        files[spec["path"]] = target
    return files
