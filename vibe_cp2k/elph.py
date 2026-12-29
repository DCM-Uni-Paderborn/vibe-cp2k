"""Commensurate k → k+q matrices from supercell Γ displacements."""

import numpy as np


def unfold(c, energy, sites, cells, rep):
    """Project the reference window on translation eigenspaces, diagonalise H in each."""
    total = len(cells)
    if len(c) % total or c.shape[1] != sites.size or len(c) != len(energy):
        raise ValueError("Use a complete, equally sized band window for all folded k points")
    n = len(c) // total
    if len(set(map(len, sites))) > 1:
        raise ValueError("Inconsistent supercell orbitals")
    coeff = c[:, sites].transpose(1, 2, 0)
    vectors = []
    eigenvalues = []
    for k in cells / rep:
        block = np.einsum("r,ram->am", np.exp(-2j * np.pi * (cells @ k)), coeff) / np.sqrt(total)
        _, sing, vh = np.linalg.svd(block, full_matrices=False)
        if len(sing) < n or sing[n - 1] < 1.0e-7 or (len(sing) > n and sing[n] > 1.0e-4 * sing[0]):
            raise ValueError("Incomplete translation multiplets. Enlarge the supercell band window")
        u = vh[:n].conj().T
        w, v = np.linalg.eigh((u.conj().T * energy) @ u)
        vectors.append(u @ v)
        eigenvalues.append(w)
    vectors = np.asarray(vectors)
    unitary = np.hstack(vectors)
    if not np.allclose(unitary.conj().T @ unitary, np.eye(len(c)), atol=2.0e-4):
        raise ValueError("Subspace is not closed under primitive translations")
    off = np.max(
        np.abs(unitary.conj().T @ (energy[:, None] * unitary) - np.diag(np.ravel(eigenvalues)))
    )
    if off > 1.0e-4:
        raise ValueError("Electronic reference breaks primitive translation symmetry")
    return vectors, np.array(eigenvalues), float(off)


def finite(reference, cells, rep, derivatives, spectrum, folder):
    from .populations import EV

    centers = np.concatenate([np.repeat(sh.center, 2 * sh.l + 1) for sh in reference.wf.shells])
    nat = len(reference.xyz) // len(cells)
    sites = np.array([np.flatnonzero(centers // nat == i) for i in range(len(cells))])
    c, _, e = reference.blocks[0][3:]
    u, energies, err = unfold(c, np.asarray(e), sites, cells, rep)
    q = cells / rep
    lookup = np.arange(len(cells)).reshape(tuple(rep))
    qs = []
    ks = []
    kqs = []
    modes = []
    omega = []
    matrices = []
    strength = []
    for iq, node in enumerate(q):
        freq, vec = spectrum(node)
        keep = freq > 1.0
        # A reference-cell derivative between normalised Bloch sums is 1/N of dV_q.
        d = len(q) * np.tensordot(vec[:, keep].T, derivatives, axes=1)
        zpm = (
            np.sqrt(1.054571817e-34 / (4 * np.pi * 2.99792458e10 * freq[keep] * 1.6605390666e-27))
            * 1e10
        )
        for ik in range(len(q)):
            ikq = lookup[tuple((cells[ik] + cells[iq]) % rep)]
            g = (u[ikq].conj().T @ d @ u[ik]) * zpm[:, None, None]
            for m, block in zip(np.flatnonzero(keep), g, strict=True):
                qs.append(iq)
                ks.append(ik)
                kqs.append(ikq)
                modes.append(m)
                omega.append(freq[m])
                matrices.append(block)
                strength.append(float(np.linalg.norm(block)))
    if not matrices:
        raise ValueError("No stable modes above 1 cm⁻¹")
    np.savez(
        folder / "elph.npz",
        mesh=q,
        k=ks,
        q=qs,
        kq=kqs,
        mode=modes,
        frequency_cm1=omega,
        g_eV=matrices,
        energies_eV=energies * EV,
        supercell_to_k=u,
    )
    return {
        "mesh": q.tolist(),
        "k": ks,
        "q_index": qs,
        "kq": np.asarray(kqs).tolist(),
        "mode": np.asarray(modes).tolist(),
        "coupling_cm1": np.asarray(omega).tolist(),
        "frobenius_g_eV": strength,
        "unfolding_error_eV": err * EV,
    }
