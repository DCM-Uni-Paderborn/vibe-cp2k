"""Coherent evolution, electron–hole analysis and fixed-transmission transport."""

import numpy as np

HBAR = 0.6582119569  # eV fs
G0 = 7.74809172986e-5  # two-spin conductance quantum, A/V


def propagate(h, initial, dt):
    h = np.asarray(h, complex)
    c = np.asarray(initial, complex)
    if (
        c.ndim != 1
        or not c.size
        or not np.isclose(np.vdot(c, c), 1, rtol=0, atol=1.0e-9)
        or h.ndim != 3
        or not len(h)
        or h.shape[1:] != (len(c), len(c))
        or not 0 < dt < np.inf
        or not np.isfinite(h).all()
        or not np.allclose(h, h.conj().swapaxes(-2, -1), rtol=0, atol=1.0e-10)
    ):
        raise ValueError(
            "Provide a normalized state, positive dt and Hermitian interval Hamiltonians in eV"
        )
    rows = [c]
    for matrix in h:
        e, u = np.linalg.eigh(matrix)
        c = u @ (np.exp(-1j * e * dt / HBAR) * (u.conj().T @ c))
        rows.append(c)
    rows = np.stack(rows)
    if not np.allclose(np.sum(abs(rows) ** 2, axis=1), 1, rtol=0, atol=1.0e-9):
        raise ValueError("Wavepacket lost normalization")
    return rows


def active_density(c, diagonal, transitions):
    n = c.shape[1]
    if (
        diagonal.ndim != 4
        or diagonal.shape[0] != n
        or diagonal.shape[-2] != diagonal.shape[-1]
        or transitions.shape != (n * (n - 1) // 2, *diagonal.shape[1:])
        or not np.isfinite(transitions).all()
        or not np.allclose(diagonal, diagonal.conj().swapaxes(-2, -1))
        or not np.allclose(transitions.trace(axis1=-2, axis2=-1), 0, atol=1.0e-8)
    ):
        raise ValueError("Incompatible state and transition densities")
    i, j = np.triu_indices(n, 1)
    off = np.einsum("tk,ksab->tsab", c[:, i].conj() * c[:, j], transitions)
    result = np.einsum("tk,ksab->tsab", abs(c) ** 2, diagonal) + off + off.conj().swapaxes(-2, -1)
    if not np.allclose(
        result.trace(axis1=-2, axis2=-1), diagonal[0].trace(axis1=-2, axis2=-1), rtol=0, atol=1.0e-7
    ):
        raise ValueError("Active charge is not conserved")
    return result


def excitons(c, bse):
    if bse.ndim != 3 or bse.shape[0] != c.shape[1] or not min(bse.shape):
        raise ValueError("Supply signed resonant amplitudes [state,occupied,empty]")
    flat = bse.reshape(len(bse), -1)
    if not np.allclose(flat @ flat.conj().T, np.eye(len(bse)), atol=1.0e-8, rtol=0):
        raise ValueError("Exciton basis is not orthonormal")
    pair = np.einsum("tk,kia->tia", c, bse)
    hole, s, electron = np.linalg.svd(pair, full_matrices=False)
    return {
        "hole_vectors": hole.swapaxes(-2, -1),
        "electron_vectors": electron,
        "weights": s**2,
        "hole_population": np.sum(abs(pair) ** 2, axis=2),
        "electron_population": np.sum(abs(pair) ** 2, axis=1),
    }


def transport(table, biases, mu, temperature):
    from scipy.special import expit

    table = np.asarray(table, float)
    if (
        table.ndim != 2
        or len(table) < 2
        or table.shape[1] not in (2, 4)
        or not np.isfinite(table).all()
        or np.any(table[:, 1:] < 0)
        or np.any(np.diff(table[:, 0]) <= 0)
        or not len(biases)
        or not np.isfinite([*biases, mu, temperature]).all()
        or temperature <= 0
    ):
        raise ValueError("Check NEGF transmission grid, biases and temperature")
    if table.shape[1] == 4 and not np.allclose(
        table[:, 1], table[:, 2:].sum(axis=1), rtol=1.0e-7, atol=1.0e-11
    ):
        raise ValueError("Spin channels do not sum to the total transmission")
    k = 8.617333262145e-5 * temperature
    x, w = np.polynomial.legendre.leggauss(12)
    energy = table[:, 0]
    currents, slopes = [], []
    for bias in biases:
        l, r = mu + bias / 2, mu - bias / 2
        # Integrate each linear interval, resolving both Fermi edges even on sparse grids.
        knots = np.unique(
            np.r_[energy, l + k * np.arange(-30, 31, 2), r + k * np.arange(-30, 31, 2)]
        )
        if knots[0] < energy[0] or knots[-1] > energy[-1]:
            raise ValueError("Extend transmission grid to 30 kBT past both chemical potentials")
        half = np.diff(knots)[:, None] / 2
        q = (knots[:-1, None] + half * (1 + x)).ravel()
        weight = (half * w).ravel()
        left, right = expit((l - q) / k), expit((r - q) / k)
        transmission = np.array([np.interp(q, energy, y) for y in table.T[1:]])
        currents.append(G0 * (transmission @ (weight * (left - right))))
        slopes.append(
            G0 * (transmission @ (weight * (left * (1 - left) + right * (1 - right)) / (2 * k)))
        )
    result = {
        "bias_V": list(biases),
        "current_A": np.asarray(currents)[:, 0].tolist(),
        "conductance_S": np.asarray(slopes)[:, 0].tolist(),
    }
    if table.shape[1] == 4:
        result.update(
            spin_current_A=np.asarray(currents)[:, 1:].tolist(),
            spin_conductance_S=np.asarray(slopes)[:, 1:].tolist(),
        )
    return result


def transmission(path):
    with path.open() as stream:
        units = "eV"
        for line in stream:
            if not line.lstrip().startswith("#"):
                break
            if "Energy (" in line:
                units = line.split("Energy (", 1)[1].split(")", 1)[0].replace(".", "").lower()
    table = np.loadtxt(path, ndmin=2)
    if units in ("au", "ha", "hartree"):
        table[:, 0] *= 27.211386245981
    elif units.lower() != "ev":
        raise ValueError("Check CP2K transmission energy units")
    return table


def run(mode, xyz, cfg, opts, folder, plan, charge, mult):
    if mode == "Landauer transport":
        data = transport(
            transmission(cfg["path"]),
            list(map(float, cfg["bias"].split())),
            cfg["mu"],
            cfg["temperature"],
        )
        return dict(method=mode, mu_eV=cfg["mu"], temperature_K=cfg["temperature"], **data)
    dt = float(cfg["dt"])
    from contextlib import nullcontext
    from pathlib import Path

    from .bse_dynamics import moving, packets, vectors

    path = Path(cfg["path"])
    source = (
        nullcontext(vectors(path.read_text(errors="replace")))
        if mode == "Exciton dynamics" and path.suffix.lower() in (".log", ".out")
        else np.load(path, allow_pickle=False)
    )
    with source as a:
        if "energies" in a and "H_eV" in a:
            raise ValueError("Choose either root energies or interval Hamiltonians")
        if "energies" in a:
            energy = a["energies"]
            if energy.ndim != 1 or not energy.size:
                raise ValueError("Expected root energies in Hartree")
            steps = int(cfg["steps"])
            if steps != cfg["steps"] or steps < 1:
                raise ValueError("Choose positive whole steps")
            h = np.broadcast_to(
                np.diag((energy - energy[0]) * 27.211386245981), (steps, len(energy), len(energy))
            )
        else:
            h = a["H_eV"]
        initial = [complex(v) for v in cfg["initial"].split()]
        extra = {}
        if "overlap" in a:
            if "nac_fs" in a or "energies" in a:
                raise ValueError("Supply frame Hamiltonians with overlap only")
            c, link, s = moving(h, initial, dt, a["overlap"])
            extra.update(transport=link, overlap_singular_values=s)
        else:
            if "nac_fs" in a:
                nac = a["nac_fs"]
                if nac.shape != h.shape or not np.allclose(
                    nac, -nac.conj().swapaxes(-2, -1), atol=1.0e-10, rtol=0
                ):
                    raise ValueError("Use anti-Hermitian derivative couplings per fs")
                h = h - 1j * HBAR * nac
                extra.update(nac_fs=nac)
            c = propagate(h, initial, dt)
        time = np.arange(len(c)) * dt
        out = {"method": mode, "time_fs": time.tolist(), "populations": (abs(c) ** 2).tolist()}
        archive = {"time_fs": time, "amplitudes": c, **extra}
        if mode == "Exciton dynamics":
            pairs = packets(c, a["bse"], a.get("backward", np.zeros_like(a["bse"])))
            for key in ("occupied", "empty", "bse_mode"):
                if key in a:
                    archive[key] = a[key]
            archive.update(pairs)
            out.update(
                participation=(1 / (pairs["weights"] ** 2).sum(axis=1)).tolist(),
                **{k: v.tolist() for k, v in pairs.items() if not k.endswith("vectors")},
            )
        elif "density" in a or "transition" in a:
            d = active_density(c, a["density"], a["transition"])
            occ = np.linalg.eigvalsh(d)[..., ::-1]
            archive.update(rdm1=d, occupation=occ)
            out.update(natural_occupations=occ.tolist())
    np.savez_compressed(folder / "dynamics.npz", **archive)
    return out
