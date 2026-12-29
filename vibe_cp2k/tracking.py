"""One-to-one orbital transport through MD or a supplied sequence of k points."""

import csv
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .crystal import same_k
from .overlap import Basis, cross_overlap


@dataclass
class Assignment:
    # Rows are persistent labels, columns are current canonical bands.
    transform: np.ndarray
    score: np.ndarray
    uncertain: np.ndarray


def assign(overlap, energies, occupations, tolerance):
    """Match globally, then parallel transport each equally occupied degenerate space."""
    n = len(energies)
    if overlap.shape != (n, n) or not np.isfinite(overlap).all():
        raise ValueError("Tracking requires a constant number of finite orbitals")
    groups = []
    for j in np.argsort(energies, kind="stable"):
        if (
            not groups
            or energies[j] - energies[groups[-1][0]] > tolerance
            or abs(occupations[j] - occupations[groups[-1][0]]) > 1e-8
        ):
            groups.append([])
        groups[-1].append(j)
    # The projector score is invariant to gauge changes inside degenerate spaces.
    merit = np.abs(overlap) ** 2
    for g in groups:
        if len(g) > 1:
            merit[:, g] = merit[:, g].sum(axis=1, keepdims=True)
    _, cols = linear_sum_assignment(merit, maximize=True)
    t = np.zeros((n, n), complex)
    weak = np.zeros(n, dtype=bool)
    for g in groups:
        rows = np.flatnonzero(np.isin(cols, g))
        block = np.ix_(rows, g)
        # O = U S V†. For row-oriented coefficients the rotation is (V U†)^T.
        u, s, vh = np.linalg.svd(overlap[block])
        t[block] = (u @ vh).conj()
        other = merit[rows].copy()
        other[:, g] = 0
        weak[rows] = (s.min() < 0.7) | (merit[rows, g[0]] - other.max(axis=1) < 0.05)
    score = np.sum(overlap * t, axis=1).real
    if not np.all(np.isfinite(score)) or np.any(score > 1.001):
        raise ValueError(
            "Non-normalized overlap. Check geometry, AO basis and orbital normalization"
        )
    return Assignment(t, np.clip(score, 0, 1), weak)


@dataclass
class Tracked:
    coefficients: np.ndarray
    kpoint: int
    note: str


@dataclass
class PlaneBasis:
    k: np.ndarray
    g: np.ndarray
    components: int

    def overlap(self, other, previous, current):
        # Compare periodic factors at equal fractional coordinates, also for strained cells.
        if self.components != other.components:
            raise ValueError("Spin dimension changed along the path")
        lookup = {tuple(row): j for j, row in enumerate(self.g)}
        pairs = [(lookup[tuple(row)], i) for i, row in enumerate(other.g) if tuple(row) in lookup]
        if not pairs:
            raise ValueError("No common plane waves for tracking")
        left, right = np.asarray(pairs).T

        def common(block, idx):
            return block.reshape(len(block), self.components, -1)[:, :, idx].reshape(len(block), -1)

        return common(previous, left).conj() @ common(current, right).T


class Tracker:
    """Retain the previous transported frame. Never alter the input eigenvectors."""

    def __init__(self, req):
        self.req = req
        self.previous = None
        self.basis = None
        self.assignment = None
        self.uncertain = None

    def advance(self, reader, section, index):
        req = self.req
        spinor = req.field == "spinor"
        beta = req.spin == "beta" and not spinor
        st = reader.read_structure(reader.named_structure_ref(section.id), apply_edits=False)
        from . import plane_waves as pw

        plane = pw.available(reader, section)
        if plane:
            sid = pw.identifiers(section)[0]
            meta = reader.read_json_member(sid, "metadata")
            if beta or meta["components"] != 1 + int(spinor):
                raise ValueError("Select the correct plane-wave channel")
            points = np.asarray(meta["kpoints"])
            k = (req.path[index] if req.path else req.kpoint) - 1
            if self.basis is not None and not req.path:
                matches = [i for i, p in enumerate(points) if same_k(p, self.basis.k, 1e-8)]
                if len(matches) != 1:
                    raise ValueError("Missing or repeated reference k point")
                k = matches[0]
            g, coeff = pw.block(reader, sid, meta, k)
            point = points[k]
            if self.basis is not None and not req.path:
                g = g + np.rint(point - self.basis.k).astype(int)
                point = self.basis.k
            basis = PlaneBasis(point, g, meta["components"])
            c = coeff.reshape(len(coeff), -1)
            e = reader.read_binary_member(sid, "eigenvalues_Ha")[k]
            f = reader.read_binary_member(sid, "occupations")[k]
        elif section.kind == "wavefunction.bloch":
            data = reader.read_wavefunction_bloch(section.id)
            k = (req.path[index] if req.path else req.kpoint) - 1
            if self.basis is not None and not req.path:
                matches = [i for i, p in enumerate(data.kpoints) if same_k(p, self.basis.k, 1e-8)]
                if len(matches) != 1:
                    raise ValueError("Missing or repeated reference k point in this MD step")
                k = matches[0]
            if not 0 <= k < len(data.kpoints) or int(beta) >= data.n_spin:
                raise ValueError("Unavailable spin or k point")
            point = data.kpoints[k] if self.basis is None or req.path else self.basis.k
            idx = (k, int(beta), slice(0, data.n_mo_per_k[k]))
            c, e, f = data.coefficients[idx], data.energies[idx], data.occupations[idx]
            if spinor:
                from .spinor import states

                c, e, f = (a[k] for a in states(reader, section, data))
                c = c.reshape(len(e), -1)
        elif section.kind == "wavefunction.gto" and not req.path and not spinor:
            if req.kpoint != 1:
                raise ValueError("No such k point at Γ")
            k = 0
            point = np.zeros(3)
            data = reader.read_wavefunction_gto(section.id)
            if data.spin == "unrestricted":
                if beta:
                    c, e, f = data.mo_coefficients_beta, data.beta_energies, data.beta_occupations
                else:
                    c, e, f = (
                        data.mo_coefficients_alpha,
                        data.alpha_energies,
                        data.alpha_occupations,
                    )
            elif beta:
                raise ValueError("No beta channel on a restricted wavefunction")
            else:
                c, e, f = data.mo_coefficients, data.energies, data.occupations
        else:
            raise ValueError(
                "Use Gaussian or Bloch wavefunctions, and a single Bloch set for a k path"
            )
        if any(a is None or not np.isfinite(a).all() for a in (c, e, f)):
            raise ValueError(
                "Tracking needs a complete set of coefficients, energies and occupations"
            )
        if not plane:
            basis = Basis.from_structure(data.shells, st, point)
        if self.basis is not None and isinstance(self.basis, PlaneBasis) != bool(plane):
            raise ValueError("Orbital basis changed along path")
        n = len(c)
        j = req.orbital - 1
        if not 0 <= j < n:
            raise ValueError(f"Only {n} orbitals available at this step")
        if self.previous is None:
            current = Assignment(np.eye(n, dtype=complex), np.ones(n), np.zeros(n, bool))
            self.uncertain = np.zeros(n, bool)
        elif plane:
            overlap = self.basis.overlap(basis, self.previous, c)
            current = assign(overlap, e, f, req.degeneracy)
        else:
            metric = cross_overlap(self.basis, basis)
            if spinor:
                overlap = sum(
                    a.conj() @ metric @ b.T
                    for a, b in zip(
                        np.split(self.previous, 2, axis=1), np.split(c, 2, axis=1), strict=True
                    )
                )
            else:
                overlap = self.previous.conj() @ metric @ c.T
            current = assign(overlap, e, f, req.degeneracy)
        self.basis = basis
        self.previous = current.transform @ c
        self.minimum_score = (
            current.score.copy()
            if self.assignment is None
            else np.minimum(self.minimum_score, current.score)
        )
        self.assignment = current
        self.uncertain |= current.uncertain
        self.energies = np.abs(current.transform) ** 2 @ e
        self.occupations = np.abs(current.transform) ** 2 @ f
        self.kpoint = k + 1
        self.index = index
        bands = np.flatnonzero(np.abs(current.transform[j]) > 1e-8) + 1
        label = " + ".join(str(i) for i in bands)
        ktext = f" · k {k + 1}" if section.kind == "wavefunction.bloch" else ""
        note = f"MO {j + 1} → {label}{ktext} · |S| {current.score[j]:.4f}"
        note += f" · minimum |S| {self.minimum_score[j]:.4f}"
        if self.uncertain[j]:
            note += " · uncertain match"
        return Tracked(
            self.previous[j].reshape(2, -1) if spinor else self.previous[j],
            k + 1,
            note.replace("MO ", "Spinor ") if spinor else note,
        )

    def save(self, path, step):
        """One record per nonzero canonical contribution. All indices are one-based."""
        first = self.index == 0
        with path.open("x" if first else "a", newline="") as stream:
            writer = csv.writer(stream)
            if first:
                writer.writerow(
                    (
                        "step",
                        "k_index",
                        "kx",
                        "ky",
                        "kz",
                        "spin",
                        "track",
                        "band",
                        "real",
                        "imag",
                        "overlap",
                        "ambiguous_step",
                        "ambiguous_history",
                        "energy_Eh",
                        "occupation",
                        "minimum_overlap",
                        "canonical_participation",
                    )
                )
            a = self.assignment
            for i, j in zip(*np.where(np.abs(a.transform) > 1e-12), strict=True):
                value = a.transform[i, j]
                writer.writerow(
                    (
                        step,
                        self.kpoint,
                        *self.basis.k,
                        "spinor" if self.req.field == "spinor" else self.req.spin,
                        i + 1,
                        j + 1,
                        value.real,
                        value.imag,
                        a.score[i],
                        int(a.uncertain[i]),
                        int(self.uncertain[i]),
                        self.energies[i],
                        self.occupations[i],
                        self.minimum_score[i],
                        1.0 / np.sum(np.abs(a.transform[i]) ** 4),
                    )
                )
