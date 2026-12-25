"""NEB, vibrational, metadynamics and fixed-nuclei time-domain analyses."""

import re

import numpy as np
from scipy import constants as sc

from .dynamics import array, unwrap


def path_profile(coords, energy, cells, pbc):
    from qvf.units import HARTREE_IN_EV

    x = unwrap(coords, cells, pbc)
    e = array(energy)
    if e.shape != (len(x),) or len(e) < 3:
        raise ValueError("Provide at least three ordered images with one energy each")
    if any(pbc) and not np.allclose(cells, cells[0], rtol=0, atol=1.0e-7):
        raise ValueError("Use a common cell for the NEB distance")
    relative = (e - e[0]) * HARTREE_IN_EV
    s = np.linalg.norm(np.diff(x, axis=0), axis=(1, 2))
    peak = int(relative.argmax())
    result = {
        "method": "NEB",
        "image_1based": list(range(1, len(x) + 1)),
        "relative_energy_eV": relative.tolist(),
        "path_A": np.r_[0.0, s.cumsum()].tolist(),
        "reaction_eV": float(relative[-1]),
    }
    if relative[peak] > max(relative[0], relative[-1]) and (relative == relative[peak]).sum() == 1:
        result.update(
            peak_image_1based=peak + 1,
            forward_eV=float(relative[peak]),
            reverse_eV=float(relative[peak] - relative[-1]),
        )
    return result


def harmonic(freq, temperature, exclude=False):
    """Harmonic vibrational contributions only, in molar SI units."""
    v = array(freq)
    if v.ndim != 1 or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Expected frequencies in cm^-1 and positive temperature in Kelvin")
    if (v <= 0).any() and not exclude:
        raise ValueError(
            "Nonpositive frequencies. Review the modes or explicitly --exclude-nonpositive"
        )
    quanta = v[v > 0] * 100 * sc.h * sc.c * sc.Avogadro
    if not quanta.size:
        raise ValueError("No positive frequencies")
    x = quanta / (sc.R * temperature)
    zpe = quanta.sum() / 2
    f = zpe + sc.R * temperature * np.log(-np.expm1(-x)).sum()
    u = zpe + (quanta * np.exp(-x) / (-np.expm1(-x))).sum()
    return {
        "T_K": temperature,
        "excluded_cm_1": v[v <= 0].tolist(),
        "positive_modes": len(quanta),
        "ZPE_kJ_mol": zpe / 1000,
        "U_vib_kJ_mol": u / 1000,
        "F_vib_kJ_mol": f / 1000,
        "S_vib_J_mol_K": (u - f) / temperature,
    }


def gaussians(points, centers, widths, heights):
    x = array(points)
    pos, scale, w = map(array, (centers, widths, heights))
    if pos.ndim != 1 or pos.shape != scale.shape or w.shape != scale.shape or np.any(scale <= 0):
        raise ValueError("Inconsistent hill vectors or invalid width")
    v = np.zeros_like(x)
    for p, s, a in zip(pos, scale, w, strict=True):
        v += a * np.exp(-0.5 * ((x - p) / s) ** 2)
    return v


def hills(text):
    """Read the actual deposited Gaussian parameters from a single walker restart."""
    body = "\n".join(re.split(r"[#!]", s)[0] for s in text.upper().splitlines())
    if any(
        len(re.findall(r"(?m)^\s*&" + key + r"\b", body)) != 1
        for key in ("METADYN", "METAVAR", "DISTANCE", "COLVAR")
    ) or re.search(
        r"(?m)^\s*&?(?:WELL_TEMPERED|MULTIPLE_WALKERS|SLOW_GROWTH|WALL|LAGRANGE|INTERVAL|HILLS_SHAPE)\b",
        body,
    ):
        raise ValueError(
            "Expected one standard distance CV, one walker and ordinary Gaussian hills"
        )
    n = re.findall(r"(?m)^\s*NHILLS_START_VAL\s+(\d+)\s*$", body)
    if len(n) != 1 or int(n[0]) < 1:
        raise ValueError("Missing number of deposited hills")

    def table(key):
        tag = "SPAWNED_HILLS_" + key
        rows = re.findall(r"&" + tag + r"\s+(.*?)\s*&END\s+" + tag + r"\b", body, re.DOTALL)
        if len(rows) != 1:
            raise ValueError("Missing or repeated hill parameters")
        data = array([float(x.replace("D", "E")) for x in rows[0].split()])
        if len(data) != int(n[0]):
            raise ValueError("Incomplete hill history")
        return data

    centers, scale, height = map(table, ("POS", "SCALE", "HEIGHT"))
    grid = np.linspace(max(0.0, min(centers - 4 * scale)), max(centers + 4 * scale), 501)
    bias = gaussians(grid, centers, scale, height)
    return {
        "hills": len(height),
        "distance_A": (grid * sc.physical_constants["Bohr radius"][0] * 1.0e10).tolist(),
        "deposited_bias_Ha": bias.tolist(),
        "negative_bias_shifted_Ha": (bias.max() - bias).tolist(),
    }


def spectrum(dipole, dt):
    signal = array(dipole)
    if signal.shape != (len(signal), 3) or len(signal) < 5 or not np.isfinite(dt) or dt <= 0:
        raise ValueError("Need a positive time step and at least five XYZ dipole samples")
    window = np.hanning(len(signal))
    data = (signal - np.average(signal, axis=0, weights=window)) * window[:, None]
    power = abs(np.fft.rfft(data, axis=0) / window.sum()) ** 2
    ev = sc.h / sc.e * np.fft.rfftfreq(len(signal), dt * 1.0e-15)
    return {
        "time_fs": (np.arange(len(signal)) * dt).tolist(),
        "dipole_D": signal.tolist(),
        "photon_energy_eV": ev.tolist(),
        "dipole_power_D2": power.tolist(),
        "resolution_eV": float(ev[1]),
    }


def realtime(body, text):
    def setting(key):
        v = re.findall(r"(?m)^\s*" + key + r"\s+(\S+)\s*$", body)
        if len(v) != 1:
            raise ValueError("Missing or ambiguous real-time settings")
        return v[0]

    dt = (
        float(setting(r"TIMESTEP\s+\[au_t\]"))
        * sc.physical_constants["atomic unit of time"][0]
        * 1e15
    )
    parts = re.split(r"(?m)^\s*Real time propagation step:\s*(\d+)\s*$", text)
    if list(map(int, parts[1::2])) != list(range(1, 1 + int(setting("STEPS")))):
        raise ValueError("Missing or repeated propagation steps")
    dipole = []
    for block in parts[::2]:
        found = re.findall(r"Dipole moment \[Debye\]\s+X=\s*(\S+)\s+Y=\s*(\S+)\s+Z=\s*(\S+)", block)
        if len(found) != 1:
            raise ValueError("Expected exactly one molecular dipole per step")
        dipole.append([float(x) for x in found[0]])
    return {"method": "RT_PROPAGATION", **spectrum(dipole, dt)}
