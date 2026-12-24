"""Natural orbitals of an embedded, restricted CP2K wavefunction."""

import hashlib
import json
import re
import tempfile
from pathlib import Path

import numpy as np


def natural(d):
    """The socket returns a spin-summed 1-RDM in an orthonormal active MO basis."""
    d = np.asarray(d)
    if (
        d.ndim != 2
        or not d.size
        or d.shape[0] != d.shape[1]
        or not np.isfinite(d).all()
        or not np.allclose(d, d.T.conj(), atol=1e-8, rtol=0)
    ):
        raise ValueError("Invalid active-space 1-RDM")
    occ, u = np.linalg.eigh(d)
    if occ.min() < -1e-6 or occ.max() > 2 + 1e-6 or abs(occ.sum() - round(occ.sum())) > 1e-5:
        raise ValueError("Unphysical restricted occupations")
    return occ[::-1].clip(0, 2), u[:, ::-1]


def result(folder):
    folder = Path(folder)
    info = json.loads((folder / "solver.json").read_text())
    if not info.get("converged"):
        raise ValueError("Unconverged embedding")
    data = (folder / "calculation.inp").read_text()
    # Do not interpret energy differences for different geometries or active spaces.
    ref = "\n".join(
        line.strip() for line in data.splitlines() if not line.lstrip().startswith("# vibe-cp2k ")
    )
    with np.load(folder / "casci.npz", allow_pickle=False) as a:
        occ, _ = natural(a["rdm1"])
        return {
            "solver": info["solver"],
            "reference": hashlib.sha256(ref.encode()).hexdigest(),
            "energy": float(a["energy"].item() + a["inactive"].item()),
            "occupations": occ.tolist(),
            "spin2": float(a["spin_square"].item()),
            "residual": float(a["projected_residual"].item()),
        }


def embedded(folder):
    """Use CP2K's actual projected orbitals, including AVAS rotations, never SCF guesses."""
    from qvf.convert import import_cp2k_out
    from vibeviewer.qvf import QVFReader
    from vibeviewer.qvf_writer import QVFArchiveBuilder

    from vibe_cp2k.archive import validate_archive

    from .wavefunction import _molden, orbital_info

    folder = Path(folder)
    summary = result(folder)
    dest = folder / "embedded.qvf"
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=folder, prefix=".embed-") as work:
        source = Path(work) / "structure.qvf"
        log = folder / "calculation.out"
        text = log.read_text(errors="replace")
        import_cp2k_out(log, source)
        with QVFReader(source) as reader:
            st = reader.read_structure()
            info = orbital_info(text, st)
            structure = reader.read_json_member("structure", "structure")
        with (folder / "active.molden").open() as stream:
            shells, [mo] = _molden(stream, st.atoms, None, info.effective, info.nao, 1)
        with np.load(folder / "casci.npz", allow_pickle=False) as a:
            occ, u = natural(a["rdm1"])
            one_body = np.diag(u.T.conj() @ a["h1"] @ u).real
        inactive = int(re.findall(r"Number of inactive orbitals\s+(\d+)", text)[-1])
        if (
            inactive + len(occ) != len(mo.coefficients)
            or abs(2 * inactive + occ.sum() - sum(info.electrons)) > 1.0e-5
        ):
            raise ValueError(
                "Mismatch between CP2K's active orbitals, electron count and solver state"
            )
        coeff = mo.coefficients.copy()
        coeff[inactive:] = u.T.conj() @ coeff[inactive:]
        occ = np.r_[np.full(inactive, 2.0), occ]
        builder = QVFArchiveBuilder(program="CP2K", calculation=summary["solver"])
        builder.add_json("structure", "structure", "structure", structure)
        kind = "wavefunction.gto"
        builder.add_json(
            "wf",
            kind,
            "basis",
            {"n_ao": info.nao, "structure_ref": "structure", "pure": True, "shells": shells},
            section_extra={
                "structure_ref": "structure",
                "label": "Embedded density · " + summary["solver"],
            },
        )
        builder.add_json(
            "wf",
            kind,
            "mo_metadata",
            {
                "n_ao": info.nao,
                "spin": "restricted",
                "orbital_kind": "natural",
                "occupations": occ.tolist(),
                "energies": np.r_[mo.energies[:inactive], one_body].tolist(),
                "x_energy_definition": "Inactive SCF eigenvalues and active dressed one-body expectations (not eigenvalues)",
                "n_mo": len(occ),
                "occupation_semantics": "electron_occupation",
                "x_effective_charges": info.effective,
                "x_embedding": summary,
                "x_inactive_orbitals": inactive,
            },
        )
        builder.add_binary("wf", kind, "mo_coefficients", coeff, "float64")
        out = Path(work) / dest.name
        out.write_bytes(builder.to_bytesio().getvalue())
        validate_archive(out)
        with QVFReader(out) as reader:
            reader.read_wavefunction_gto("wf")
        dest.hardlink_to(out)
    return dest


def orbital_table(reader, sid):
    wf = reader.read_wavefunction_gto(sid)
    if wf.spin != "restricted" or wf.occupations is None:
        raise ValueError("Select restricted molecular orbitals")
    rows = []
    for i, f in enumerate(wf.occupations):
        energy = (
            ""
            if wf.energies is None or wf.orbital_kind == "natural"
            else f" · {wf.energies[i]:.5f} Ha"
        )
        rows.append({"title": f"MO {i + 1} · n={f:.5f}" + energy, "value": i + 1})
    return rows, np.asarray(wf.occupations)


def suggest(reader, sid, chosen):
    """Rank atom/angular-momentum channels by symmetric Löwdin populations."""
    from .overlap import Basis, cross_overlap

    wf = reader.read_wavefunction_gto(sid)
    st = reader.read_structure(wf.structure_ref)
    if any(st.pbc) or wf.spin != "restricted" or not chosen:
        raise ValueError("Select molecular restricted orbitals for an AVAS suggestion")
    basis = Basis.from_structure(wf.shells, st, np.zeros(3))
    lam, v = np.linalg.eigh(cross_overlap(basis, basis))
    if lam.min() < -1e-8:
        raise ValueError("Indefinite AO metric")
    c = wf.mo_coefficients[np.asarray(chosen, int) - 1]
    weight = np.sum(np.abs((c @ v * np.sqrt(lam.clip(0))) @ v.T.conj()) ** 2, axis=0)
    scores = {}
    i = 0
    for shell in wf.shells:
        j = i + 2 * shell.l + 1
        key = (shell.center, shell.l)
        scores[key] = scores.get(key, 0.0) + float(weight[i:j].sum())
        i = j
    if i != len(weight) or not np.isclose(sum(scores.values()), len(chosen), rtol=2e-3):
        raise ValueError("Check normalization and the basis before selecting AVAS channels")
    shells = {}
    for (a, l), w in sorted(scores.items()):
        if w < 0.1 * max(scores.values()):
            continue
        z = st.atoms[a].atomic_number
        period = 1 + sum(z > x for x in (2, 10, 18, 36, 54, 86))
        n = max(l + 1, period - max(0, l - 1))
        shells[a + 1] = shells.get(a + 1, "") + str(n) + "spdfg"[l]
    return " ".join(map(str, shells)), " ".join(shells.values())
