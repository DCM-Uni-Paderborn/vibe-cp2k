"""CP2K linear response and minimum-tracking Hubbard parameters."""

import re
from pathlib import Path

import numpy as np

from .quickstep import section

NUM = r"[-+0-9.Ee]+"
MODES = ("NMR shielding", "NMR anisotropy", "EPR principal g", "MTLR U", "MTLR J", "MTLR U − J")


def configure(o, symbols, mult):
    if o.run not in ("MTLR", "LR"):
        return ""
    if (o.run == "MTLR" and not o.mtlr_sites and "&MTLR" in o.extra_dft.upper()) or (
        o.run == "LR" and (o.lr_property == "Native" or "&LINRES" in o.extra_force.upper())
    ):
        return ""
    if (
        o.method != "Quickstep"
        or o.electronic not in ("GPW", "GAPW", "GAPW · GTH")
        or o.tddft != "Off"
    ):
        raise ValueError("Choose Quickstep GPW or GAPW without TDDFPT for response")
    if o.run == "LR":
        if o.lr_property == "EPR" and int(mult) < 2:
            raise ValueError("Use an open-shell reference for EPR")
        return section(
            "PROPERTIES",
            section(
                "LINRES",
                f"MAX_ITER {o.lr_iterations}",
                "PRECONDITIONER FULL_ALL",
                section("CURRENT", "GAUGE R_AND_STEP_FUNCTION"),
                section("LOCALIZE", f"MAX_ITER {o.lr_iterations}"),
                section("NMR")
                if o.lr_property == "NMR"
                else section("EPR", section("PRINT", section("G_TENSOR"))),
            ),
        )
    if o.spin == "RKS" or o.scf not in ("Auto", "Diagonalization"):
        raise ValueError("MTLR needs unrestricted diagonalization")
    o.spin, o.scf, o.u_method = "UKS", "Diagonalization", o.mtlr_projectors
    seeds = {row.split()[0]: row for row in o.hubbard.splitlines() if row.strip()}
    if len(seeds) != len(o.hubbard.splitlines()):
        raise ValueError("Provide unique DFT+U starting parameters")
    sites = {}
    for row in o.mtlr_sites.splitlines():
        i, l = map(int, row.split())
        if not 1 <= i <= len(symbols) or l not in range(4) or symbols[i - 1] in sites:
            raise ValueError("Select one valid atom per kind and L = 0..3")
        el = symbols[i - 1]
        sites[el] = i
        if int(seeds.setdefault(el, f"{el} {l} 0.08 0.001").split()[1]) != l:
            raise ValueError("The initial DFT+U shell must match the MTLR site")
    if not sites:
        raise ValueError("Enter atom index and L for each MTLR target kind")
    o.hubbard = "\n".join(seeds.values())
    o.extra_dft += "\n" + section(
        "MTLR",
        f"MAX_ITER {o.mtlr_iter}",
        f"EPS_U_J [eV] {o.mtlr_eps:.12g}",
        section("TARGET", "ATOM " + " ".join(map(str, sites.values()))),
    )
    return ""


def minimum_tracking(log):
    history = {}
    for it, k, u, j in re.findall(
        r"MTLR\| U/J iteration (\d+) results for KIND (\d+)\.\s+MTLR\| Parameter[^\n]*\s+MTLR\| Hubbard U\s+\S+\s+(\S+)[^\n]*\s+MTLR\| Hund J\s+\S+\s+(\S+)",
        log,
    ):
        history.setdefault(int(k), []).append([int(it), float(u), float(j)])
    targets = {
        int(k): int(i)
        for k, i in re.findall(
            r"MTLR\| Target KIND index:\s+(\d+)\s+MTLR\| Target atom index:\s+(\d+)", log
        )
    }
    fits = []
    for k, u, j, eff, hund in re.findall(
        r"MTLR\| Final parameters for KIND (\d+):\s+MTLR\| Calculated Hubbard U:\s+(\S+) eV\s+MTLR\| Calculated Hund J:\s+(\S+) eV\s+MTLR\| Recommended CP2K input parameters:\s+MTLR\|\s+U_MINUS_J \[eV\]\s+(\S+)\s+MTLR\|\s+J\s+\[eV\]\s+(\S+)",
        log,
    ):
        u, j, eff, hund = map(float, (u, j, eff, hund))
        if not np.allclose([u - j, j], [eff, hund], rtol=0, atol=2e-7):
            raise ValueError("Inconsistent CP2K Hubbard parameters")
        fits.append(
            {
                "kind": int(k),
                "atom": targets.get(int(k)),
                "U_eV": u,
                "J_eV": j,
                "U_minus_J_eV": eff,
                "iterations": history.get(int(k), []),
            }
        )
    if not fits or len({f["kind"] for f in fits}) != len(fits):
        raise ValueError("Expected one complete CP2K MTLR calculation")
    return {
        "mtlr": fits,
        "mtlr_converged": "MTLR| U and J converged after" in log
        and "did not converge" not in log
        and "SCF run NOT converged" not in log,
    }


def fitted_input(body, log):
    """Keep full native structure and settings. Replace parameters only after convergence."""
    from .observables import keyword

    data = minimum_tracking(log)
    if not data["mtlr_converged"] or "PROGRAM ENDED" not in log:
        raise ValueError("Refusing to apply incomplete or unconverged MTLR results")
    if keyword(body, "RUN_TYPE").upper() != "MTLR" or body.upper().count("&FORCE_EVAL") != 1:
        raise ValueError("Provide the original single MTLR input")
    coords = re.search(r"(?ims)^\s*&COORD\s*\n(.*?)^\s*&END\b", body)
    if not coords:
        raise ValueError("Use explicit CP2K coordinates")
    labels = [
        s.split()[0]
        for s in coords[1].splitlines()
        if re.match(r"^\s*[A-Za-z]", s)
        and not re.match(r"(?i)^\s*(UNIT|SCALED|DEFAULT_KEYWORD)\b", s)
    ]
    for site in data["mtlr"]:
        atom = site["atom"]
        if not atom or atom > len(labels):
            raise ValueError("Cannot map response to a coordinate")
        label = labels[atom - 1]
        pattern = rf"(?ims)(^[ \t]*&KIND[ \t]+{re.escape(label)}[ \t]*\n(?:(?!^[ \t]*&END KIND).)*?^[ \t]*&DFT_PLUS_U[^\n]*\n)(.*?)(?=^[ \t]*&END\b)"

        def replace(m, fit=site):
            lines = re.sub(r"(?im)^[ \t]*(?:U_MINUS_J|J)\s+[^\n]*\n", "", m[2])
            return (
                m[1]
                + lines
                + f"        U_MINUS_J [eV] {fit['U_minus_J_eV']:.10g}\n        J [eV] {fit['J_eV']:.10g}\n"
            )

        body, count = re.subn(pattern, replace, body)
        if count != 1:
            raise ValueError(f"Missing unique DFT+U shell for {label}")
    body, n = re.subn(r"(?ims)^[ \t]*&MTLR\b.*?^[ \t]*&END\s+MTLR[ \t]*\n", "", body)
    if n != 1:
        raise ValueError("Use one named MTLR section")
    return re.sub(r"(?im)^(\s*RUN_TYPE\s+)MTLR\b", r"\1ENERGY", body)


def tensors(path):
    lines = path.read_text().splitlines()
    result = []
    for i, line in enumerate(lines):
        if line.strip() not in ("SIGMA TOTAL", "gtensor_total"):
            continue
        vals = re.findall(rf"[XYZ][XYZ]\s*=\s*({NUM})", "\n".join(lines[i + 1 : i + 4]))
        a = np.array(vals, float).reshape(3, 3)
        row = {"tensor": a.tolist(), "principal": np.linalg.eigvalsh((a + a.T) / 2).tolist()}
        if line.strip() == "SIGMA TOTAL":
            iso, aniso = re.findall(rf"=\s*({NUM})", lines[i + 4])
            atom = re.match(r"\s*(\d+)", lines[i - 1])
            if not atom or abs(float(iso) - np.trace(a) / 3) > 0.001:
                raise ValueError("Check NMR atom labels and tensor trace")
            row.update(atom=int(atom[1]), isotropy=float(iso), anisotropy=float(aniso))
        result.append(row)
    return result


def collect(log, folder, project):
    data = {}
    if "MTLR| Final parameters" in log:
        data.update(minimum_tracking(log))
    for name, key in [("SHIFT", "nmr_ppm"), ("GTENSOR", "epr_g")]:
        p = Path(folder) / f"{project}-{name}-1.data"
        if p.is_file() and not p.is_symlink() and (values := tensors(p)):
            data[key] = values
    return data


def plot(data, mode, index=0):
    if mode.startswith("NMR"):
        rows = data.get("nmr_ppm", [])
        key = "isotropy" if mode == MODES[0] else "anisotropy"
        if rows:
            return [r["atom"] for r in rows], [r[key] for r in rows], mode + " (ppm) · atom"
    if mode == MODES[2] and data.get("epr_g"):
        return [1, 2, 3], data["epr_g"][-1]["principal"], mode
    if mode in MODES[3:] and 0 <= index < len(data.get("mtlr", [])):
        row = data["mtlr"][index]
        if row["iterations"]:
            it, u, j = np.asarray(row["iterations"]).T
            return (
                it,
                (u, j, u - j)[MODES.index(mode) - 3],
                f"{mode} (eV) · kind {row['kind']} · iteration",
            )
    raise ValueError("Select a matching CP2K response calculation and site")
