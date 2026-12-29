"""Convergence, dimer refinement and block uncertainties for scientific workflows."""

import re
from contextlib import chdir
from pathlib import Path

import numpy as np

from .dynamics import statistics
from .edit import parse, select
from .electronic import calculate
from .generator import build
from .quickstep import section


def resample(values, block, rng):
    """Circular moving blocks preserve within-block serial dependence."""
    n = len(values)
    if not 1 <= block <= n // 2:
        raise ValueError("Provide at least two blocks per window")
    starts = rng.integers(n, size=(n + block - 1) // block)
    return values[(starts[:, None] + np.arange(block)).ravel()[:n] % n]


def uncertainty(cfg):
    col = int(cfg["column"])
    skip = int(cfg["skip"])
    if col < 1 or skip < 0 or int(cfg["samples"]) < 2:
        raise ValueError("Check column, skip and samples")
    values = np.loadtxt(cfg["file"], usecols=col - 1, skiprows=skip, ndmin=1)
    report = statistics(values)
    block = int(cfg["block"]) or max(
        1, min(len(values) // 2, int(np.ceil(len(values) / report["effective_samples"])))
    )
    rng = np.random.default_rng(int(cfg["seed"]))
    means = np.array([resample(values, block, rng).mean() for _ in range(int(cfg["samples"]))])
    report.update(
        block=block,
        bootstrap_sigma=float(means.std(ddof=1)),
        ci95=np.percentile(means, [2.5, 97.5]).tolist(),
    )
    return report


def next_point(axis, points):
    if axis == "kmesh":
        previous, current = [np.array(p.split(), int) for p in points[-2:]]
        if previous.shape != (3,) or current.shape != (3,) or np.any(previous > current):
            raise ValueError("Increase a regular mesh for automatic refinement")
        return " ".join(map(str, 2 * current - previous))
    a, b = map(float, points[-2:])
    if axis == "eps":
        if not 0 < b < a:
            raise ValueError("Decrease EPS_SCF geometrically")
        return f"{b * b / a:.12g}"
    if b <= a:
        raise ValueError("Increase the cutoff or quadrature order")
    return f"{2 * b - a:.12g}"


def measurement(log, observable, n):
    if observable == "Gap":
        matches = re.findall(r"MO\| Band gap:\s+\S+ a.u.\s+(\S+) eV", log)
        if not matches:
            raise ValueError("Expected one printed gap. Use a gapped restricted reference")
        return np.array(float(matches[-1]))
    if observable == "Stress":
        a = log.split("stress tensor [bar]")
        rows = re.findall(
            r"STRESS\|[ \t]+([xyz])[ \t]+([-\d+.Ee]+)[ \t]+(\S+)[ \t]+(\S+)",
            a[1] if len(a) > 1 else "",
        )
        if [r[0] for r in rows[:3]] != list("xyz"):
            raise ValueError("Missing full stress tensor in bar")
        return np.array([r[1:] for r in rows[:3]], float)
    rows = re.findall(r"FORCES\|\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+\S+", log)
    if [int(r[0]) for r in rows] != list(range(1, n + 1)):
        raise ValueError("Missing atomic forces")
    return np.array([r[1:] for r in rows], float)


def convergence(xyz, cfg, opts, plan, charge, mult):
    axis = cfg["axis"]
    points = [s.strip() for s in cfg["values"].splitlines() if s.strip()]
    stable = int(cfg["stable"])
    tol = float(cfg["tolerance"])
    if not 0 < stable < len(points) or not 0 < tol < np.inf or len(set(points)) != len(points):
        raise ValueError(
            "Use distinct successive settings, a positive tolerance and a valid stability count"
        )
    if axis not in ("cutoff", "rel_cutoff", "eps", "kmesh", "quadrature"):
        raise ValueError("Unknown scan")
    if axis == "quadrature" and opts.get("correlation") not in ("RI-RPA", "G0W0"):
        raise ValueError("Select RI-RPA or GW for quadrature studies")
    result = {"parameter": axis, "values": [], "energy_Ha": [], "change_Ha": [], "converged": False}
    observable = cfg.get("observable", "Energy")
    extra = int(cfg.get("extend", 0))
    if (
        observable not in ["Energy", "Forces", "Stress", "Gap"]
        or not 0 <= extra <= 100
        or (axis == "quadrature" and observable != "Energy")
    ):
        raise ValueError("Check observable and scan extension")
    previous = None
    if observable != "Energy":
        result.pop("change_Ha")
        result.update(
            observable=observable,
            unit={"Forces": "Ha/bohr", "Stress": "bar", "Gap": "eV"}[observable],
            max_change=[],
            measurements=[],
        )
    seen = set()
    for i, setting in enumerate(points):
        current = opts | {"run": "ENERGY", axis: setting, "wavefunction": "Off"}
        if observable in ("Forces", "Stress"):
            current.update(run="ENERGY_FORCE")
            if observable == "Stress":
                current.update(stress="ANALYTICAL")
        elif observable == "Gap":
            if mult != 1 or opts.get("spin") == "UKS":
                raise ValueError("Choose a restricted reference for the gap")
            current.update(scf="Diagonalization")
        text = build(xyz, current, charge, mult, ranks=plan.ranks)
        if observable == "Gap":
            tree = parse(text)
            dft = select(select(tree, "FORCE_EVAL"), "DFT")
            if "ADDED_MOS" not in text:
                select(dft, "SCF").children.append("ADDED_MOS 2")
            select(dft, "PRINT").children.extend(
                parse(
                    section("MO ON", "EIGENVALUES T", "OCCUPATION_NUMBERS T", "COEFFICIENTS F")
                ).children
            )
            text = "\n".join(tree.lines()) + "\n"
        if text in seen:
            raise ValueError("The chosen settings generate identical input")
        seen.add(text)
        job = Path(f"point-{i + 1}")
        job.mkdir()
        with chdir(job):
            log = calculate(text, plan)
        energies = re.findall(r"(?m)^\s*ENERGY\|.*?\[hartree\]\s+(\S+)", log)
        if not energies:
            raise ValueError("Missing energy for convergence study")
        value = float(energies[-1])
        if axis == "quadrature":
            from .excitations import excited

            data = excited(log)
            value = (
                data["gw_gap_eV"] / 27.211386245988
                if current["correlation"] == "G0W0"
                else data["rpa_correlation_Ha"]
            )
            result["observable"] = (
                "GW gap" if current["correlation"] == "G0W0" else "RPA correlation"
            )
        if not np.isfinite(value):
            raise ValueError("Nonfinite convergence observable")
        result["values"].append(setting)
        if observable == "Energy":
            current_value = np.asarray(value)
            changes = result["change_Ha"]
        else:
            current_value = measurement(log, observable, len(xyz.atoms))
            if not np.isfinite(current_value).all():
                raise ValueError("Nonfinite convergence observable")
            result["measurements"].append(current_value.tolist())
            changes = result["max_change"]
        if previous is not None:
            changes.append(float(np.max(np.abs(current_value - previous))))
        previous = current_value
        result["energy_Ha"].append(value)
        if i >= stable and max(changes[-stable:]) <= tol:
            result.update(converged=True, recommended=setting)
            break
        if extra and i + 1 == len(points):
            points.append(next_point(axis, points))
            extra -= 1
    return result


def dimer(xyz, cfg, opts, plan, charge, mult):
    from .core import Structure

    if cfg.get("path"):
        from .core import Atom
        from .xmol import _xyz_frames

        images = list(_xyz_frames(cfg["path"]))
        symbols = [a.symbol for a in xyz.atoms]
        if len(images) < 3 or any(
            s != symbols or e is None or not np.isfinite(e) for _, _, e, s, _, _ in images
        ):
            raise ValueError("Supply at least three consistently ordered images with energies")
        peak = max(range(1, len(images) - 1), key=lambda j: images[j][2])
        direction = images[peak + 1][4] - images[peak - 1][4]
        cfg = cfg | {"direction": " ".join(map(str, direction.ravel()))}
        xyz = Structure(
            [Atom(s, r) for s, r in zip(symbols, images[peak][4], strict=True)],
            xyz.pbc,
            xyz.lattice_vectors,
        )
    settings = opts | {
        "run": "GEO_OPT",
        "optimizer": "CG",
        "iterations": int(cfg["steps"]),
        "wavefunction": "Off",
    }
    tree = parse(build(xyz, settings, charge, mult, ranks=plan.ranks))
    geo = select(select(tree, "MOTION"), "GEO_OPT")
    vector = ""
    if cfg["direction"].strip():
        v = np.asarray(cfg["direction"].split(), float).reshape(len(xyz.atoms), 3)
        if not np.isfinite(v).all() or not np.linalg.norm(v):
            raise ValueError("Check the dimer mode vector")
        vector = section("DIMER_VECTOR", *(" ".join(map(str, row)) for row in v))
    if int(cfg["rotation"]) < 1 or cfg["dr"] <= 0:
        raise ValueError("Check dimer rotation and separation")
    cg = section("CG", "MAX_STEEP_STEPS 0", section("LINE_SEARCH", "TYPE 2PNT"))
    rotation = section("ROT_OPT", "OPTIMIZER CG", f"MAX_ITER {int(cfg['rotation'])}", cg)
    dimer = section("DIMER", f"DR {float(cfg['dr'])}", "INTERPOLATE_GRADIENT", vector, rotation)
    geo.children.append("TYPE TRANSITION_STATE")
    geo.children.extend(
        parse(cg + "\n" + section("TRANSITION_STATE", "METHOD DIMER", dimer)).children
    )
    log = calculate("\n".join(tree.lines()) + "\n", plan)
    snapshots = Path("calculation-pos-1.xyz").read_text().splitlines()
    n = len(xyz.atoms)
    if len(snapshots) % (n + 2):
        raise ValueError("Incomplete dimer coordinates")
    final = Path("candidate.xyz")
    final.write_text("\n".join(snapshots[-n - 2 :]) + "\n")
    result = {
        "method": "Dimer",
        "converged": "GEOMETRY OPTIMIZATION COMPLETED" in log,
        "candidate": final.name,
        "energy_Ha": [float(x) for x in re.findall(r"(?m)^\s*ENERGY\|.*?\[hartree\]\s+(\S+)", log)],
    }
    if cfg.get("path"):
        result.update(seed_image=peak + 1, seed_energy_Ha=images[peak][2])
    if cfg["check"] == "Vibrational analysis":
        geometry = Structure(Structure.from_xyz(final).atoms, xyz.pbc, xyz.lattice_vectors)
        Path("curvature").mkdir()
        with chdir("curvature"):
            vib = calculate(
                build(
                    geometry,
                    opts | {"run": "VIBRATIONAL_ANALYSIS", "wavefunction": "Off"},
                    charge,
                    mult,
                    ranks=plan.ranks,
                ),
                plan,
            )
        freq = [
            float(f)
            for line in vib.splitlines()
            if "VIB|Frequency (cm^-1)" in line
            for f in line.split("cm^-1)")[-1].split()
        ]
        if not freq:
            raise ValueError("Check calculated frequencies")
        result.update(frequency_cm1=freq, imaginary_modes=sum(f < -20 for f in freq))
        result["first_order_saddle"] = result["converged"] and result["imaginary_modes"] == 1
    return result


def run(mode, xyz, cfg, opts, dest, plan, charge, mult):
    with chdir(dest):
        if mode == "Statistical uncertainty":
            return uncertainty(cfg)
        if mode == "Adaptive umbrella":
            return adaptive_windows(xyz, cfg, opts, plan, charge, mult)
        fn = dimer if mode == "Transition state" else convergence
        return fn(xyz, cfg, opts, plan, charge, mult)


def adaptive_windows(xyz, cfg, opts, plan, charge, mult):
    from .coupling import BOHR
    from .dynamics import image
    from .generator import geometry, options
    from .sampling import umbrella
    from .xmol import _xyz_frames

    a, b = map(int, cfg["pair"].split())
    centers = list(map(float, cfg["centers"].split()))
    steps, discard, extra, bins = (int(cfg[k]) for k in ("steps", "discard", "extra", "bins"))
    k, temp, threshold = (float(cfg[key]) for key in ("spring", "temperature", "overlap"))
    if (
        len(centers) < 2
        or min(centers) <= 0
        or not np.isfinite(centers).all()
        or min(np.diff(centers)) <= 0
        or not 0 <= discard < steps
        or not 0 <= extra <= 100
        or not 1 <= bins <= 10000
        or not 0 < threshold < 1
        or a == b
        or min(a, b) < 1
        or max(a, b) > len(xyz.atoms)
        or not 0 < k < np.inf
        or not 0 < temp < np.inf
    ):
        raise ValueError("Check distance atoms, increasing positive targets and sampling controls")
    values = opts | {
        "run": "MD",
        "ensemble": "NVT",
        "temp": temp,
        "steps": steps,
        "metadyn": "Umbrella",
    }
    _, _, box, axes, _ = geometry(xyz, options(values))
    pbc = [j in axes for j in "XYZ"]
    samples = {}
    while True:
        for center in centers:
            if center in samples:
                continue
            folder = Path(f"window-{len(samples) + 1}")
            folder.mkdir()
            deck = build(
                xyz,
                values | {"cv_rows": f"DISTANCE {a} {b} {center:.14g} {k:.14g}"},
                charge,
                mult,
                ranks=plan.ranks,
            )
            with chdir(folder):
                calculate(deck, plan)
                x = [
                    float(np.linalg.norm(image(r[a - 1] - r[b - 1], box, pbc)) / BOHR)
                    for step, _, _, _, r, _ in _xyz_frames(Path("calculation-pos-1.xyz"))
                    if step > discard
                ]
            if not x:
                raise ValueError("Increase trajectory output frequency")
            samples[center] = x
        windows = [{"center": [c], "K": [k], "samples": samples[c]} for c in centers]
        lo = min(min(x) for x in samples.values())
        hi = max(max(x) for x in samples.values())
        try:
            result = umbrella(windows, [[lo - 1e-8, hi + 1e-8, bins]], temp)
            m = np.array(result["overlap"])
            adjacent = np.minimum(np.diag(m, 1), np.diag(m, -1))
            idx = int(np.argmin(adjacent))
            if adjacent[idx] >= threshold or not extra:
                result.update(
                    centers_bohr=centers,
                    adjacent_overlap=adjacent.tolist(),
                    overlap_met=bool(adjacent[idx] >= threshold),
                    window_order_bohr=list(samples),
                )
                return result
        except ValueError as exc:
            if not extra or not ("overlap" in str(exc) or "Disconnected" in str(exc)):
                raise
            idx = int(np.argmax(np.diff(centers)))
        centers.insert(idx + 1, (centers[idx] + centers[idx + 1]) / 2)
        extra -= 1
