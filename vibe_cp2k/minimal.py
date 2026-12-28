"""Molecular xTB, NDDO and DFTB fields in the ordinary QVF Gaussian model."""

import io
import re
from types import SimpleNamespace

import numpy as np

from .fields import NDDO, XTB
from .runtime import DATA

_PREFIX = "# VIBE_CP2K DFTB_FIT "


def _read(source, symbols, key):
    from .wavefunction import _library

    required = {(s.upper(), key) for s in symbols}
    try:
        table = _library(source, required)
    except (StopIteration, IndexError, OverflowError) as exc:
        raise ValueError(f"Incomplete {key} molecular basis") from exc
    if missing := required - table.keys():
        raise ValueError(f"Missing {key} basis for " + ", ".join(sorted(s for s, _ in missing)))
    return {s: table[(s.upper(), key)] for s in set(symbols)}


def dftb_input(o, symbols):
    if o.dftb_radials == "Fitted GTOs":
        lines = [line.split("#", 1)[0].strip() for line in o.dftb_basis.splitlines()]
        if (
            not o.dftb_basis
            or len(o.dftb_basis) > 2_000_000
            or any(len(line) > 180 or re.search(r"[^a-zA-Z0-9_+.\s-]", line) for line in lines)
        ):
            raise ValueError("Provide numeric CP2K DFTB_FIT records, up to 180 columns per line")
        _read(io.StringIO("\n".join(lines)), symbols, "DFTB_FIT")
        return "\n".join(_PREFIX + line for line in lines if line)
    _read(DATA / "BASIS_MINBAS", symbols, "MIN-PBE")
    return "# VIBE_CP2K DFTB_PROJECT MIN-PBE\n# Approximate MIN-PBE visualization only. No radial orbitals in Slater-Koster tables."


def _power(matrix, power):
    ev, u = np.linalg.eigh(matrix)
    if not np.all(np.isfinite(ev)) or ev[0] <= max(1.0e-10, ev[-1] * 1.0e-10):
        raise ValueError("Linear dependence in the minimal orbital representation")
    return (u * ev**power) @ u.T


def _transform(c, metric, mode):
    """Match orthonormal AO coordinates without mixing the canonical MO labels."""
    eye = np.eye(len(c))
    if mode in XTB:
        if not np.allclose(c.T @ metric @ c, eye, atol=3.0e-4, rtol=0):
            raise ValueError("CP2K xTB basis and orbitals do not reproduce the overlap")
        return c, "xTB Gaussian basis"
    if mode in NDDO:
        if not np.allclose(c.T @ c, eye, atol=2.0e-5, rtol=0):
            raise ValueError("Expected orthogonal NDDO coefficients")
        return _power(metric, -0.5) @ c, "NDDO · Löwdin reconstruction"
    # For complete square C, S_model = (C C^T)^-1. Compare both sets of
    # Löwdin-orthogonalized AOs, then expand in the chosen visualization basis.
    return _power(metric, -0.5) @ _power(c @ c.T, -0.5) @ c, "DFTB · projected"


def attach_fields(builder, base, folder, body, text, report, mode):
    from .overlap import Basis, cross_overlap
    from .wavefunction import _shell

    st = base.read_structure()
    symbols = [a.symbol for a in st.atoms]
    channels = report.get("spin_orbitals") or {"restricted": report}
    n = len(report.get("ao_labels", []))
    nel = re.findall(r"(?m)^\s*Number of electrons:\s+(\d+)\s*$", text)
    if (
        mode not in (*NDDO, *XTB, "DFTB")
        or any(st.pbc)
        or not n
        or len(nel) != len(channels)
        or text.count("PROGRAM ENDED AT") != 1
        or "SCF run NOT converged" in text
        or "[ABORT]" in text
        or base.has_section("wf")
    ):
        raise ValueError("Spatial fields need one complete isolated MO table for each spin")
    for block, total in zip(channels.values(), nel, strict=True):
        c = np.asarray(block["mo_coefficients"])
        occ = np.asarray(block["occupations"])
        if (
            c.shape != (n, n)
            or occ.shape != (n,)
            or not np.isfinite(c).all()
            or not np.isfinite(block["orbital_energies_Ha"]).all()
            or not np.all((occ >= 0) & (occ <= 2 / len(channels)))
            or abs(occ.sum() - int(total)) > 1.0e-5
        ):
            raise ValueError("MO table or spin electron count mismatch")
    if mode == "DFTB":
        fitted = [
            s.strip()[len(_PREFIX) :] for s in body.splitlines() if s.strip().startswith(_PREFIX)
        ]
        project = "# VIBE_CP2K DFTB_PROJECT MIN-PBE" in body
        if bool(fitted) == project:
            raise ValueError("Select exactly one DFTB radial representation")
        key = "MIN-PBE" if project else "DFTB_FIT"
        data = _read(
            DATA / "BASIS_MINBAS" if project else io.StringIO("\n".join(fitted)), symbols, key
        )
    else:
        source = folder / "minimal.basis"
        if source.is_symlink() or not source.is_file() or source.stat().st_size > 32 << 20:
            raise ValueError("Missing or invalid CP2K minimal.basis beside the MO table")
        data = _read(source, symbols, "LOCAL_ORBITAL")
    shells, centers, labels = [], [], []
    for i, element in enumerate(symbols):
        for group in data[element]:
            for ell, exps, coefs in group:
                if mode != "DFTB":
                    # BASIS_SET_FILE stores the unnormalized primitive weights.
                    # QVF uses normalized primitives and normalized contractions.
                    if min(exps) <= 0:
                        raise ValueError("Nonpositive Gaussian exponent")
                    coefs = (np.asarray(coefs) / np.asarray(exps) ** (0.75 + ell * 0.5)).tolist()
                shells.append(_shell(i, ell, exps, coefs))
                centers.extend([i + 1] * (2 * ell + 1))
                labels.extend([(element, "spdfg"[ell])] * (2 * ell + 1))
    if centers != report["ao_atoms_1based"]:
        raise ValueError("Molecular basis does not match the AO count and atom order")
    for (symbol, ell), name in zip(labels, report["ao_labels"], strict=True):
        if not re.match(re.escape(symbol) + r"\s+\d*" + ell, name, re.IGNORECASE):
            raise ValueError(f"Molecular basis and AO labels differ for {name}")
    basis = Basis.from_structure(
        [SimpleNamespace(**(s | {"exponents": np.asarray(s["exponents"])})) for s in shells],
        st,
        np.zeros(3),
    )
    metric = cross_overlap(basis, basis).real
    matrices = {}
    meta = {
        "n_ao": n,
        "spin": "unrestricted" if len(channels) == 2 else "restricted",
        "orbital_kind": "custom",
        "occupation_semantics": "electron_occupation",
        "x_source_format": "CP2K " + mode,
    }
    for spin, block in channels.items():
        coeff, label = _transform(np.asarray(block["mo_coefficients"]), metric, mode)
        if not np.allclose(coeff.T @ metric @ coeff, np.eye(n), rtol=0, atol=3.0e-4):
            raise ValueError("Reconstructed orbitals are not normalized")
        data = {
            "n_mo": n,
            "occupations": block["occupations"],
            "energies": block["orbital_energies_Ha"],
        }
        if len(channels) == 2:
            meta[spin] = data
            matrices["mo_coefficients_" + spin] = coeff.T.copy()
        else:
            meta.update(data)
            matrices["mo_coefficients"] = coeff.T.copy()
    if mode == "DFTB":
        label += " " + key + " (approximate)"
    elif mode in NDDO:
        label = mode + " · " + label
    ref = base.shown_structure_id
    report["spatial_representation"] = label
    builder.add_json(
        "wf",
        "wavefunction.gto",
        "basis",
        {"n_ao": n, "structure_ref": ref, "pure": True, "shells": shells},
        section_extra={"structure_ref": ref, "label": "CP2K · " + label},
    )
    if "# VIBE_CP2K FRONTIER" in body:
        from .real_space import frontier

        frontier(builder, st, ref, shells, meta, matrices)
    meta["x_spatial_representation"] = label
    builder.add_json("wf", "wavefunction.gto", "mo_metadata", meta)
    for name, matrix in matrices.items():
        builder.add_binary("wf", "wavefunction.gto", name, matrix, "float64")
