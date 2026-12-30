"""Natural orbitals of an spin-resolved, embedded CP2K wavefunction."""

import hashlib
import json
import re
import tempfile
from pathlib import Path

import numpy as np


def natural(d, maximum=2):
    """Diagonalize one spin block or a restricted spin sum in the active MO basis."""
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
    if occ.min() < -1e-6 or occ.max() > maximum + 1e-6 or abs(occ.sum() - round(occ.sum())) > 1e-5:
        raise ValueError("Unphysical natural occupations")
    return occ[::-1].clip(0, maximum), u[:, ::-1]


def pair_statistics(spins, g):
    """Occupation probabilities in the input active basis, not the natural orbitals."""
    up, down = np.diagonal(spins, axis1=-2, axis2=-1)
    both = np.einsum("iiii->i", g[1] if g.ndim == 5 else g / 2)
    p = np.stack([1 - up - down + both, up - both, down - both, both], axis=1)
    if not np.isfinite(p).all() or np.min(p) < -1e-7 or np.max(p) > 1 + 1e-7:
        raise ValueError("Unphysical active pair probabilities")
    p = p.clip(0, 1)
    p /= p.sum(axis=1, keepdims=True)
    entropy = -(p * np.log(np.where(p > 0, p, 1))).sum(axis=1)
    # <n_i n_j> = Gamma_iijj + delta_ij <n_i>. The two off-diagonal
    # spin blocks are transposes in the matched alpha/beta ordering.
    density = up + down
    if g.ndim == 5:
        aa, ab, bb = np.einsum("siijj->sij", g)
        pair = aa + ab + ab.T + bb
    else:
        pair = np.einsum("iijj->ij", g)
    cov = pair + np.diag(density) - np.outer(density, density)
    if not np.allclose(cov, cov.T, atol=1e-7):
        raise ValueError("Inconsistent particle-number covariance")
    return {
        "occupation_covariance": cov.tolist(),
        "slot_spin_z": ((up - down) / 2).tolist(),
        **(
            {
                "slot_spin_covariance": (
                    (aa + bb - ab - ab.T + np.diag(density) - np.outer(up - down, up - down)) / 4
                ).tolist()
            }
            if g.ndim == 5
            else {}
        ),
        "pair_basis": "matched alpha/beta slots" if g.ndim == 5 else "active spatial orbitals",
        "probability_order": "empty, alpha, beta, double",
        "pair_probabilities": p.tolist(),
        "pair_entropy_nats": entropy.tolist(),
        "max_pair_entropy_nats": float(entropy.max()),
        "most_entangled_pair_1based": int(entropy.argmax()) + 1,
    }


def spectrum(a):
    if "root_energies" not in a:
        return {}
    e = a["root_energies"]
    s = a["root_spin_square"]
    r = a["root_residuals"]
    w = int(a["averaged_roots"])
    weights = (
        np.asarray(a["root_weights"])
        if "root_weights" in a
        else np.r_[np.ones(w) / max(w, 1), np.zeros(max(len(e) - w, 0))]
    )
    if (
        e.ndim != 1
        or not 1 <= w <= len(e)
        or weights.shape != e.shape
        or np.count_nonzero(weights) != w
        or min(weights) < 0
        or not np.isclose(weights.sum(), 1.0, rtol=0, atol=1.0e-12)
        or s.shape != e.shape
        or r.shape != e.shape
        or not np.isfinite([e, s, r]).all()
        or np.any(r < 0)
        or not np.isclose(weights @ e, a["energy"], atol=1e-8, rtol=0)
        or not np.isclose(weights @ s, a["spin_square"], atol=1e-8, rtol=0)
    ):
        raise ValueError("Inconsistent FCI root energies, spins or weights")
    return {
        "root_energies_Ha": e.tolist(),
        "root_gaps_eV": ((e - e[0]) * 27.211386245981).tolist(),
        "root_spin2": s.tolist(),
        "root_residuals_Ha": r.tolist(),
        "averaged_roots": w,
        "root_weights": weights.tolist(),
    }


def add_roots(folder, builder, meta, summary, mos, inactive, shells):
    """The CI basis is the CP2K active MO basis. Export a natural basis for each root."""
    if not (folder / "roots.npz").exists():
        return
    with (
        np.load(folder / "roots.npz", allow_pickle=False) as f,
        np.load(folder / "casci.npz", allow_pickle=False) as a,
    ):
        d, t, e = f["density"], f["transition"], f["energies"]
        source = str(f["source"]) if "source" in f else "PySCF FCI replay"
        n = summary["active_orbitals"]
        ns = len(mos)
        ref = a["rdm1"].reshape(ns, n, n)
        if (
            d.shape != (len(e), ns, n, n)
            or t.shape != (len(e) * (len(e) - 1) // 2, ns, n, n)
            or not np.allclose(e, a["root_energies"], atol=1.0e-8, rtol=0)
            or not np.allclose(
                np.tensordot(summary["root_weights"], d, axes=1), ref, atol=1e-7, rtol=0
            )
            or not np.allclose(
                d.trace(axis1=-2, axis2=-1), ref.trace(axis1=-2, axis2=-1), atol=1.0e-7, rtol=0
            )
            or not np.isfinite(t).all()
            or not np.allclose(t.trace(axis1=-2, axis2=-1), 0, atol=1.0e-8)
        ):
            raise ValueError("Incompatible FCI state archive")
        h = a["h1"].reshape(ns, n, n)
    summary.update(
        transition_singular_values=np.linalg.svd(t, compute_uv=False).tolist(),
        transition_reference=f"{source}, root pairs i < j in lexicographic order, real MO basis. Degenerate states can rotate.",
    )
    # Retain the transition matrices in the original active basis and its AO coefficients.
    kind = "x_cp2k.states"
    builder.add_json(
        "ci_states",
        kind,
        "metadata",
        {
            "unit": "electron",
            "order": "root,spin,p,q",
            "pairs": "bra < ket, lexicographic",
            "convention": "D[p,q] = <bra|a†_q a_p|ket>",
            "energies_Ha": e.tolist(),
            "weights": summary["root_weights"],
            "source": source,
        },
        section_extra={"structure_ref": "structure", "critical": False},
    )
    builder.add_binary(
        "ci_states",
        kind,
        "active_coefficients",
        np.stack([mo.coefficients[inactive:] for mo in mos]),
        "float64",
    )
    builder.add_binary("ci_states", kind, "rdm1", d, "float64")
    builder.add_binary("ci_states", kind, "transition_rdm1", t, "float64")
    for j, root in enumerate(d):
        sid = f"root_{j}"
        m = {
            k: v
            for k, v in meta.items()
            if k not in ("alpha", "beta", "occupations", "energies", "n_mo", "x_embedding")
        }
        m.update(x_root=j, x_active_energy_Ha=float(e[j]))
        builder.add_json(
            sid,
            "wavefunction.gto",
            "basis",
            {"n_ao": meta["n_ao"], "structure_ref": "structure", "pure": True, "shells": shells},
            section_extra={
                "structure_ref": "structure",
                "label": f"{source} root {j} · {summary['root_gaps_eV'][j]:.5f} eV",
            },
        )
        for i, mo in enumerate(mos):
            occ, u = natural(root[i], 2 // ns)
            c = mo.coefficients.copy()
            c[inactive:] = u.T @ c[inactive:]
            values = {
                "occupations": np.r_[np.full(inactive, 2 // ns), occ].tolist(),
                "energies": np.r_[mo.energies[:inactive], np.diag(u.T @ h[i] @ u)].tolist(),
                "n_mo": len(c),
            }
            channel = ("alpha", "beta")[i]
            if ns == 1:
                m.update(values)
            else:
                m[channel] = values
            builder.add_binary(
                sid,
                "wavefunction.gto",
                "mo_coefficients" + ("" if ns == 1 else "_" + channel),
                c,
                "float64",
            )
        builder.add_json(sid, "wavefunction.gto", "mo_metadata", m)


def validate_state(a, inp, log):
    """Cross-check a saved solution against the CP2K final energy and density sum rules."""
    d, g, h, v, spins = (a[k] for k in ("rdm1", "rdm2", "h1", "eri", "rdm1s"))
    unrestricted = d.ndim == 3
    if d.ndim not in (2, 3) or d.size == 0:
        raise ValueError("Invalid active-space 1-RDM")
    n = d.shape[-1]
    expected = (2, n, n) if unrestricted else (n, n)
    if (
        d.shape != expected
        or h.shape != expected
        or v.shape != ((3,) if unrestricted else ()) + (n,) * 4
        or g.shape != v.shape
        or spins.shape != (2, n, n)
        or not all(np.isfinite(x).all() for x in (h, v, g, spins))
    ):
        raise ValueError("Invalid active-space integrals or density matrix dimensions")
    extra = {}
    if unrestricted:
        occs = np.array([natural(x, 1)[0] for x in d])
        occ = occs.ravel()
        na, nb = np.rint(occs.sum(axis=1)).astype(int)
        mult = re.search(r"(?im)^\s*MULTIPLICITY\s+(\d+)\b", inp)
        if na - nb + 1 != (int(mult[1]) if mult else 1):
            raise ValueError("Spin populations disagree with multiplicity")
        aa, ab, bb = g
        if "overlap_ab" in a:
            sab = a["overlap_ab"]
            if sab.shape != (n, n) or not np.isfinite(sab).all():
                raise ValueError("Invalid alpha-beta overlap")
            spin2 = (
                ((na - nb) / 2) ** 2
                + (na + nb) / 2
                - np.einsum("pqrs,ps,qr", ab, sab, sab, optimize=True)
            )
            if not np.isclose(spin2, a["spin_square"].item(), rtol=0, atol=1.0e-8):
                raise ValueError("Spin diagnostic disagrees with the alpha-beta 2-RDM")
        contraction = max(
            float(np.max(abs(x)))
            for x in (
                np.einsum("pqrr->pq", aa) - (na - 1) * d[0],
                np.einsum("pqrr->pq", ab) - nb * d[0],
                np.einsum("pprs->rs", ab) - na * d[1],
                np.einsum("pqrr->pq", bb) - (nb - 1) * d[1],
            )
        )
        spin_error = float(np.max(abs(spins - d)))
        active = float(np.sum(h * d) + np.einsum("i,ipqrs,ipqrs", [0.5, 1.0, 0.5], v, g))
        extra = {
            "spin_electrons": [int(na), int(nb)],
            "alpha_occupations": occs[0].tolist(),
            "beta_occupations": occs[1].tolist(),
            "spin_projection": float(na - nb) / 2,
        }
    else:
        occ, _ = natural(d)
        spin_error = float(np.max(abs(spins.sum(axis=0) - d)))
        contraction = float(np.max(abs(np.einsum("pqrr->pq", g) - (round(sum(occ)) - 1) * d)))
        active = float(np.einsum("pq,pq", h, d) + 0.5 * np.einsum("pqrs,pqrs", v, g))
        extra["sum_n_times_2_minus_n"] = float(occ @ (2 - occ))
    nel = round(sum(occ))
    for label, actual in (("ACTIVE_ELECTRONS", nel), ("ACTIVE_ORBITALS", n)):
        declared = re.search(r"(?im)^\s*" + label + r"\s+(\d+)\b", inp)
        if declared and int(declared[1]) != actual:
            raise ValueError(f"{label} differs from solver state")
    if max(spin_error, contraction) > 1e-8:
        raise ValueError("Inconsistent spin channels or 2-RDM contraction")
    total = float(a["energy"].item() + a["inactive"].item())
    energy_error = abs(active - a["energy"].item())
    results = re.findall(r"ENERGY\| Total FORCE_EVAL .*?\[hartree\]\s+([-\d.eE+]+)", log)
    if not results or "PROGRAM ENDED AT" not in log or "[ABORT]" in log:
        raise ValueError("Missing complete CP2K energy for solver state")
    difference = abs(float(results[-1]) - total)
    residual = float(a["projected_residual"].item())
    spin2 = float(a["spin_square"].item())
    if (
        not np.isfinite([energy_error, difference, residual, spin2, total]).all()
        or energy_error > 1e-8
        or difference > 1e-7
    ):
        raise ValueError("Inconsistent solver, RDM or CP2K energy")
    extra.update(spectrum(a))
    if "method" in a:
        extra["solver_method"] = str(a["method"].item())
    if "warmup" in a:
        extra.update(warmup=a["warmup"].tolist(), warmup_energies_Ha=a["warmup_energies"].tolist())
    if "sweep_energies" in a:
        extra.update(
            dmrg_symmetry=str(a["symmetry"].item()),
            bond_dimension=int(a["bond_dimension"].item()),
            discarded_weight=float(a["discarded_weight"].item()),
            sweep_energy_change_Ha=residual,
            sweep_energies_Ha=a["sweep_energies"].tolist(),
            restarted=bool(a["restarted"].item()),
        )
    from .many_body import diagnostics

    return {
        **diagnostics(occ, unrestricted),
        "energy": total,
        "occupations": occ.tolist(),
        "spin2": spin2,
        "residual": residual,
        "active_electrons": nel,
        "active_orbitals": n,
        "determinants": int(a["determinants"].item()),
        "rdm_contraction_error": contraction,
        "spin_sum_error": spin_error,
        "rdm_energy_error_Ha": energy_error,
        "cp2k_energy_error_Ha": difference,
        **extra,
        **pair_statistics(spins, g),
    }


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
        return {
            **validate_state(a, data, (folder / "calculation.out").read_text(errors="replace")),
            "solver": info["solver"],
            **(
                {"gradient_Ha_bohr": np.load(folder / "gradient.npy", allow_pickle=False).tolist()}
                if info.get("analytical_gradient")
                else {}
            ),
            "reference": hashlib.sha256(ref.encode()).hexdigest(),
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
        ns = len(info.electrons)
        with (folder / "active.molden").open() as stream:
            shells, mos = _molden(stream, st.atoms, None, info.effective, info.nao, ns)
        inactive = int(re.findall(r"Number of inactive orbitals\s+(\d+)", text)[-1])
        meta = {
            "n_ao": info.nao,
            "spin": "unrestricted" if ns == 2 else "restricted",
            "orbital_kind": "natural",
            "x_energy_definition": "Inactive SCF eigenvalues and active dressed one-body expectations (not eigenvalues)",
            "occupation_semantics": "electron_occupation",
            "x_effective_charges": info.effective,
            "x_embedding": summary,
            "x_inactive_orbitals": inactive,
        }
        channels = {}
        with np.load(folder / "casci.npz", allow_pickle=False) as a:
            if ns != 1 + int(a["rdm1"].ndim == 3):
                raise ValueError("Inconsistent number of spin channels")
            for i, mo in enumerate(mos):
                d, h = ((a[key][i] if ns == 2 else a[key]) for key in ("rdm1", "h1"))
                occ, u = natural(d, 2 // ns)
                one_body = np.diag(u.T.conj() @ h @ u).real
                if (
                    inactive + len(occ) != len(mo.coefficients)
                    or abs(2 // ns * inactive + occ.sum() - info.electrons[i]) > 1.0e-5
                ):
                    raise ValueError(
                        "Mismatch between CP2K's active orbitals, electron count and solver state"
                    )
                coeff = mo.coefficients.copy()
                coeff[inactive:] = u.T.conj() @ coeff[inactive:]
                occ = np.r_[np.full(inactive, 2 // ns), occ]
                values = {
                    "occupations": occ.tolist(),
                    "energies": np.r_[mo.energies[:inactive], one_body].tolist(),
                    "n_mo": len(occ),
                }
                if ns == 1:
                    meta.update(values)
                    channels["mo_coefficients"] = coeff
                else:
                    spin = ("alpha", "beta")[i]
                    meta[spin] = values
                    channels["mo_coefficients_" + spin] = coeff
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
        add_roots(folder, builder, meta, summary, mos, inactive, shells)
        builder.add_json("wf", kind, "mo_metadata", meta)
        for key, coeff in channels.items():
            builder.add_binary("wf", kind, key, coeff, "float64")
        from .observables import attach

        if "gradient_Ha_bohr" in summary:
            builder.add_binary(
                "forces",
                "forces",
                "gradient",
                np.array(summary["gradient_Ha_bohr"]),
                "float64",
                section_extra={"structure_ref": "structure"},
            )
        attach(builder, {"method": "Active space", **summary})
        out = Path(work) / dest.name
        out.write_bytes(builder.to_bytesio().getvalue())
        validate_archive(out)
        with QVFReader(out) as reader:
            reader.read_wavefunction_gto("wf")
            if reader.has_section("ci_states"):
                for j in range(len(summary["root_energies_Ha"])):
                    reader.read_wavefunction_gto(f"root_{j}")
        dest.hardlink_to(out)
    return dest


def orbital_table(reader, sid):
    wf = reader.read_wavefunction_gto(sid)
    if any(reader.read_structure(wf.structure_ref).pbc):
        raise ValueError("Select molecular orbitals")
    from .active_path import channels

    rows = []
    occs = []
    for i, (_, pop, eps) in enumerate(channels(wf)):
        if pop is None:
            raise ValueError("Missing occupations")
        prefix = "" if wf.spin == "restricted" else ("α ", "β ")[i]
        for j, f in enumerate(pop):
            energy = "" if eps is None or wf.orbital_kind == "natural" else f" · {eps[j]:.5f} Ha"
            rows.append(
                {"title": f"{prefix}MO {j + 1} · n={f:.5f}" + energy, "value": len(rows) + 1}
            )
            occs.append(f)
    return rows, np.asarray(occs)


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
