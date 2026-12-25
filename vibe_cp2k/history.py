"""Attach CP2K dynamics records only to matching structures and step numbers."""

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


def history(builder, body, xyz, steps, log, cells, optimization):
    from .observables import attach, force_metrics, model
    from .trajectory import _xyz_frames

    report, groups = model(builder, body, xyz.parent)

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
    report.update(step=steps, run_type=optimization or "MD")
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
        table = path(r"-\1.ener")
        if table.is_file() and not table.is_symlink():
            data = array(np.loadtxt(table, ndmin=2))
            if data.shape[1] == 7 and np.all(np.diff(data[:, 0]) > 0):
                rows = {row[0]: row for row in data}
                for s, t in zip(steps, times, strict=True):
                    if s in rows and t is not None and abs(rows[s][1] - t) > 5.01e-4:
                        raise ValueError("MD energy time mismatch")
                for i, key in ((2, "kinetic_Ha"), (3, "temperature_K"), (5, "conserved_Ha")):
                    report[key] = [float(rows[s][i]) if s in rows else None for s in steps]
        if report["method"] == "FIST" and "&DERIVATIVES" in body.upper():
            with log.open(errors="replace") as stream:
                terms = list(contributions(stream))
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
        if unit and unit[1].lower() != ("bohr*au_t^-1" if tag == "vel" else "hartree*bohr^-1"):
            continue
        if groups["all"] is None:
            groups = {"all": list(range(len(symbols)))}
        index = {n: i for i, n in enumerate(steps)}
        data = np.empty((len(steps), len(symbols), 3))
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
                    report.setdefault(metric, [None] * len(steps))[i] = value
            data[i] = a if tag == "frc" else a * AU_VELOCITY
        if len(seen) == len(steps):
            binaries[key] = data
        elif seen:
            report[key + "_coverage"] = f"{len(seen)}/{len(steps)} · no complete vector history"
    attach(builder, report)
    for key, data in binaries.items():
        builder.add_binary("cp2k_results", "x_cp2k.analysis", "x_" + key, data, "float64")
