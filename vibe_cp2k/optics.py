"""CP2K core spectroscopy, vibrational response, susceptibilities and electronic transport."""

import re
from contextlib import chdir
from pathlib import Path

import numpy as np

from .edit import parse, select
from .electronic import calculate, keyword
from .generator import build
from .quickstep import section


def core(cfg, symbols, mode, mult):
    i = int(cfg["site"])
    n = int(cfg["states"])
    if not 1 <= i <= len(symbols) or n < 1:
        raise ValueError("Check excited atom and state count")
    xas = section(
        "XAS_TDP",
        f"GRID {symbols[i - 1]} 60 120",
        "TDA T",
        f"N_EXCITED {n}",
        "EXCITATIONS OS_SPIN_CONS" if mult != 1 else "",
        section(
            "DONOR_STATES",
            "DEFINE_EXCITED BY_INDEX",
            f"ATOM_LIST {i}",
            "N_SEARCH 1",
            "STATE_TYPES " + keyword(cfg["shell"]),
        ),
        section("KERNEL", section("XC_FUNCTIONAL PBE")),
    )
    if mode == "XAS":
        return xas
    val = int(cfg["valence"])
    return section(
        "RIXS",
        f"CORE_STATES {n}",
        f"VALENCE_STATES {val}",
        section("TDDFPT", "KERNEL FULL", f"NSTATES {val}", "MAX_ITER 100", "CONVERGENCE 1e-7"),
        xas,
    )


def optics(cfg):
    n = int(cfg["order"])
    items = cfg["elements"].upper().split()
    if not 2 <= n <= 5 or any(not re.fullmatch("[XYZ]+", s) or len(s) != n + 1 for s in items):
        raise ValueError("Specify rank order+1 Cartesian components for orders 2–5")
    f = list(map(float, cfg["omega"].split()))
    if (
        len(f) not in (1, 3)
        or not np.isfinite(f).all()
        or len(f) == 3
        and (f[1] < f[0] or f[2] <= 0)
    ):
        raise ValueError("Check photon energy range")
    spec = ("VALUE " if len(f) == 1 else "RANGE ") + " ".join(map(str, f))
    return section(
        "NONLINEAR_OPTICS",
        f"ORDER {n}",
        "K_MESH " + cfg["mesh"],
        "ELEMENTS " + " ".join(items) if items else "",
        "FREQ_1 " + spec,
        *(f"FREQ_{i} SAME_AS FREQ_1" for i in range(2, n + 1)),
    )


def contacts(xyz, size=0):
    """Propose seven ordered z regions only for matching translated contacts."""
    import json

    atoms = xyz.atoms
    n = len(atoms)
    width = int(size) or n // 7
    if width < 1 or 6 * width >= n or (not size and n % 7):
        raise ValueError("Set the number of atoms per contact layer or specify seven regions")
    order = sorted(range(n), key=lambda j: tuple(atoms[j].position[::-1]))
    groups = [
        list(map(int, part))
        for part in np.split(
            order, [width, 2 * width, 3 * width, n - 3 * width, n - 2 * width, n - width]
        )
    ]
    for a, b in [(0, 1), (5, 6)]:
        displacements = []
        for i, j in zip(groups[a], groups[b], strict=True):
            if atoms[i].symbol != atoms[j].symbol:
                raise ValueError("Automatic contact elements differ")
            displacements.append(atoms[j].position - atoms[i].position)
        if displacements[0][2] <= 0 or not np.allclose(
            displacements, displacements[0], rtol=0, atol=1.0e-5
        ):
            raise ValueError("Check translated contact layers along z")
    return json.dumps([[i + 1 for i in group] for group in groups])


def sweep(cfg, xyz, opts, plan, charge, mult):
    from .run_results import transport

    layers = cfg["transport_layers"] or contacts(xyz, cfg.get("layer_size", 0))
    biases = list(map(float, cfg["biases"].split()))
    if len(biases) < 2 or not np.isfinite(biases).all() or np.any(np.diff(biases) <= 0):
        raise ValueError("Enter strictly increasing biases")
    curves = []
    for i, bias in enumerate(biases):
        values = opts | {
            "run": "NEGF",
            "transport_bias": str(bias),
            "transport_layers": layers,
        }
        folder = Path(f"bias-{i}")
        folder.mkdir()
        with chdir(folder):
            log = calculate(build(xyz, values, charge, mult, ranks=plan.ranks), plan)
            curves.append(transport(Path("."), "calculation", log))
    current = [item["current_A"] for item in curves]
    return {
        "method": "NEGF",
        "bias_V": biases,
        "current_A": current,
        "differential_S": np.gradient(current, biases).tolist(),
        "contacts": curves,
        "transport_layers": layers,
    }


def run(mode, xyz, cfg, opts, dest, plan, charge, mult):
    if mode in ("XAS", "RIXS") and cfg.get("sites"):
        sites = list(map(int, cfg["sites"].split()))
        if (
            not sites
            or len(sites) != len(set(sites))
            or min(sites) < 1
            or max(sites) > len(xyz.atoms)
        ):
            raise ValueError("Check core atom indices")
        spectra = []
        for site in sites:
            sub = dest / f"site-{site}"
            sub.mkdir()
            spectra.append(
                run(mode, xyz, cfg | {"site": site, "sites": ""}, opts, sub, plan, charge, mult)
            )
        return {"method": mode, "sites": sites, "spectra": spectra}
    opts = opts | {"method": "Quickstep", "run": "ENERGY", "wavefunction": "Off"}
    if mode in ("XAS", "RIXS"):
        opts.update(
            electronic="GAPW",
            ae_file="EMSL_BASIS_SETS",
            ae_basis=keyword(cfg["basis_ae"]),
            xc="PBE",
        )
    if mode == "Raman":
        opts.update(run="VIBRATIONAL_ANALYSIS", infrared="On")
    if mode == "Nonlinear optics":
        mesh = list(map(int, cfg["mesh"].split()))
        if len(mesh) != 3 or min(mesh) < 1:
            raise ValueError("Use a three-dimensional mesh")
        cfg["mesh"] = " ".join(map(str, mesh))
        opts.update(
            kmesh=cfg["mesh"], scf="Diagonalization", k_reduction="Full grid", boundary="XYZ"
        )
    if mode == "NEGF bias sweep":
        with chdir(dest):
            return sweep(cfg, xyz, opts, plan, charge, mult)
    tree = parse(build(xyz, opts, charge, mult, ranks=plan.ranks))
    fe = select(tree, "FORCE_EVAL")
    dft = select(fe, "DFT")
    if mode in ("XAS", "RIXS"):
        dft.children.append("AUTO_BASIS RI_XAS SMALL")
        raw = core(cfg, [a.symbol for a in xyz.atoms], mode, mult)
    elif mode == "Raman":
        vib = select(tree, "VIBRATIONAL_ANALYSIS")
        vib.children = [
            a for a in vib.children if not isinstance(a, str) or not a.startswith("DX ")
        ]
        vib.children.append(f"DX {float(cfg['dx'])}")
        raw = section(
            "LINRES",
            f"EPS {float(cfg['eps_lr'])}",
            "MAX_ITER 100",
            "PRECONDITIONER FULL_SINGLE_INVERSE",
            section(
                "POLAR ON",
                "DO_RAMAN",
                "PERIODIC_DIPOLE_OPERATOR F",
                section("PRINT", section("POLAR_MATRIX ON")),
            ),
        )
    elif mode == "Kubo":
        a, b = map(float, cfg["window"].split())
        if a >= b or cfg["points"] < 1 or cfg["temperature"] <= 0 or cfg["dissipation"] <= 0:
            raise ValueError("Check chemical potentials, temperature and dissipation")
        raw = section(
            "KUBO_TRANSPORT ON",
            f"ENERGY_RANGE [hartree] {a} {b}",
            f"NEUTRAL_MU [hartree] {(a + b) / 2}",
            "NEUTRAL_GRID 20",
            f"N_MU {int(cfg['points'])}",
            f"TEMPERATURE [K] {float(cfg['temperature'])}",
            f"DISSIPATION [K] {float(cfg['dissipation'])}",
        )
    else:
        raw = optics(cfg)
    parent = dft if mode == "XAS" else select(fe, "PROPERTIES")
    parent.children.extend(parse(raw).children)
    with chdir(dest):
        log = calculate("\n".join(tree.lines()) + "\n", plan)
        return collect(mode, log, cfg)


def numeric(lines, count):
    rows = []
    for line in lines:
        if len(line.split()) == count:
            try:
                rows.append(list(map(float, line.split())))
            except ValueError:
                continue
    if not rows or not np.isfinite(rows).all():
        raise ValueError("Missing or nonfinite CP2K spectrum")
    return np.array(rows)


def projection(text):
    if not text.strip():
        return np.eye(3) / np.sqrt(3)
    v = np.array(text.split(), float)
    if v.shape != (3,) or not np.isfinite(v).all() or np.linalg.norm(v) == 0:
        raise ValueError("Use a nonzero linear polarization vector")
    return v[None, :] / np.linalg.norm(v)


def collect(mode, log, cfg=None):
    cfg = cfg or {}
    result = {"method": mode}
    if mode in ("XAS", "RIXS"):
        table = numeric(Path("calculation.spectrum").read_text().splitlines(), 3)
        result.update(excitation_eV=table[:, 1].tolist(), oscillator_strength=table[:, 2].tolist())
        if mode == "RIXS":
            lines = Path("calculation.rixs").read_text().splitlines()
            inc = numeric(lines, 5)
            emission = numeric(lines, 6)
            if len(emission) % len(inc):
                raise ValueError("Incomplete RIXS table")
            matrix = emission.reshape(len(inc), -1, 6)
            if not np.allclose(inc[:, 0, None], matrix[:, :, 0]) or not np.allclose(
                matrix[0, :, 1], matrix[:, :, 1]
            ):
                raise ValueError("RIXS states are inconsistent")
            # Sum amplitudes over all core states before squaring. Cartesian polarization average.
            width = float(cfg.get("halfwidth", 0.15))
            if not 0 < width < np.inf:
                raise ValueError("Choose positive core half-width")
            e = inc[:, 0]
            frequency = np.linspace(e.min() - 1, e.max() + 1, 401)
            amplitude = np.einsum(
                "ic,ifd,wi->wfcd",
                inc[:, 1:4],
                matrix[:, :, 2:5],
                1 / (frequency[:, None] - e + 1j * width),
                optimize=True,
            )
            amplitude = np.einsum(
                "wfcd,pc,qd->wfpq",
                amplitude,
                projection(cfg.get("incoming", "")),
                projection(cfg.get("outgoing", "")),
                optimize=True,
            )
            result.update(
                incoming=cfg.get("incoming", ""),
                outgoing=cfg.get("outgoing", ""),
                incident_eV=frequency.tolist(),
                loss_eV=matrix[0, :, 1].tolist(),
                rixs_relative=((abs(amplitude) ** 2).sum(axis=(2, 3))).tolist(),
                core_halfwidth_eV=width,
                absorption_dipoles_au=inc[:, 1:4].tolist(),
                emission_dipoles_au=matrix[:, :, 2:5].tolist(),
            )
    elif mode == "Raman":
        for tag, key in [
            ("Frequency (cm^-1)", "frequency_cm1"),
            ("Raman (A^4/amu)", "activity_A4_amu"),
            ("Depol Ratio (P)", "depolarization"),
        ]:
            result[key] = [
                float(x)
                for line in log.splitlines()
                if "VIB|" + tag in line
                for x in line.split(tag)[-1].split()
            ]
        if not result["frequency_cm1"] or len(result["frequency_cm1"]) != len(
            result["activity_A4_amu"]
        ):
            raise ValueError("Missing Raman intensities or mode frequencies")
        width = float(cfg.get("width", 10)) / 2
        if not 0 < width < np.inf:
            raise ValueError("Choose a positive line width")
        grid = np.linspace(0, max(100, max(result["frequency_cm1"]) + 10 * width), 2001)
        spectrum = np.zeros_like(grid)
        for freq, activity in zip(result["frequency_cm1"], result["activity_A4_amu"], strict=True):
            if freq > 0:
                spectrum += activity * width / (np.pi * ((grid - freq) ** 2 + width**2))
        result.update(
            raman_shift_cm1=grid.tolist(),
            raman_activity_density=spectrum.tolist(),
            fwhm_cm1=2 * width,
        )
    elif mode == "Kubo":
        header = next((x for x in log.splitlines() if "mu[Ha]" in x and "sigma_iso[" in x), None)
        if not header:
            raise ValueError("No Kubo transport table")
        keys = header.split()
        columns = numeric(log.split(header, 1)[1].splitlines(), len(keys)).T
        result.update({k: v.tolist() for k, v in zip(keys, columns, strict=True)})
    elif mode == "Nonlinear optics":
        energy = []
        tensors = {}
        for line in log.splitlines():
            if "NONLINEAR_OPTICS|" not in line:
                continue
            body = line.split("|", 1)[1].split()
            if body and body[0] == "ω_out":
                energy.append(float(body[2]))
            if (
                len(body) == 4
                and re.fullmatch(r"[123]D", body[0])
                and re.fullmatch("[XYZ]+", body[1])
            ):
                for k, v in zip(("real", "imag"), body[2:], strict=True):
                    tensors.setdefault(body[1] + "_" + k, []).append(float(v))
        if not tensors or not energy or any(len(v) != len(energy) for v in tensors.values()):
            raise ValueError("Incomplete nonlinear susceptibility tensor")
        result.update(output_eV=energy, **tensors)
    return result
