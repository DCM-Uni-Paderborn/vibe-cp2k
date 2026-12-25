"""Analytic cross-geometry overlaps of contracted Gaussian Bloch sums."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from .gaussians import angular_terms, primitive_norm


@dataclass
class Basis:
    shells: list
    centers: np.ndarray
    lattice: np.ndarray | None
    k: np.ndarray
    periodic: tuple = (True, True, True)

    @classmethod
    def from_structure(cls, shells, structure, k):
        from vibeviewer.units import BOHR_TO_ANGSTROM

        lattice = None
        if any(structure.pbc):
            if structure.lattice_vectors is None:
                raise ValueError("Periodic tracking requires cell vectors")
            lattice = np.asarray(structure.lattice_vectors) / BOHR_TO_ANGSTROM
        coords = np.asarray([a.position for a in structure.atoms]) / BOHR_TO_ANGSTROM
        return cls(shells, coords, lattice, np.asarray(k, float), tuple(structure.pbc))


def _images(delta, lattice, radius, periodic=(True, True, True)):
    if lattice is None:
        return np.zeros((1, 3)), delta[None, :]
    inv = np.linalg.inv(lattice)
    center = -delta @ inv
    extent = radius * np.linalg.norm(inv, axis=0)
    ranges = [
        range(int(np.ceil(lo)), int(np.floor(hi)) + 1) if flag else (0,)
        for lo, hi, flag in zip(center - extent, center + extent, periodic, strict=True)
    ]
    ns = np.array(list(product(*ranges)), float).reshape(-1, 3)
    diff = delta + ns @ lattice
    keep = np.sum(diff * diff, axis=1) <= radius**2
    return ns[keep], diff[keep]


def _shell_pair(a, b, ra, rb, m, lattice, k, q, periodic):
    # Integrate in the coordinates of the first frame. In the second,
    # v = u M - d. The square-root Jacobian identifies L² spaces for NPT.
    e, f = np.meshgrid(a.exponents, b.exponents, indexing="ij")
    e, f = e.ravel(), f.ravel()
    ca, cb = (
        [
            c * primitive_norm(int(s.l), float(x))
            for x, c in zip(s.exponents, s.coefficients, strict=True)
        ]
        for s in (a, b)
    )
    c = np.outer(ca, cb).ravel()
    p = e[:, None, None] * np.eye(3) + f[:, None, None] * (m @ m.T)
    inv = np.linalg.inv(p)
    jacobian = np.sqrt(abs(np.linalg.det(m)))
    c *= jacobian * np.pi**1.5 / np.sqrt(np.linalg.det(p))
    cutoff = 48 + 3 * (a.l + b.l)
    radius = np.sqrt(cutoff * (np.linalg.norm(m, ord=2) ** 2 / min(e) + 1 / min(f)))
    ns, d = _images(rb - ra @ m, lattice, radius, periodic)
    terms_a, terms_b = angular_terms(a), angular_terms(b)
    result = np.zeros((len(terms_a), len(terms_b)), complex)
    if not len(ns):
        return result
    u = ((d @ m.T) @ inv) * f[:, None, None]
    v = u @ m - d
    cost = e[:, None] * np.sum(u * u, axis=2) + f[:, None] * np.sum(v * v, axis=2)
    i, j = np.where(cost < cutoff)
    if not len(i):
        return result
    cov = inv / 2
    shift = cov @ q
    # For paths in k space compare the periodic factors u_k. For MD
    # q=0, leaving the ordinary cross-geometry Bloch overlap.
    w = c[i] * np.exp(
        -cost[i, j] - 0.5 * (shift @ q)[i] + 1j * ((u[i, j] + ra) @ q + 2 * np.pi * (ns[j] @ k))
    )
    mu = u[i, j] + 1j * shift[i]
    mean = np.concatenate((mu, mu @ m - d[j]), axis=1).T
    transform = np.column_stack((np.eye(3), m))
    covariance = transform.T @ cov @ transform
    moments = {(0,) * 6: w}

    def moment(powers):
        if powers not in moments:
            axis = next(ax for ax, x in enumerate(powers) if x)
            powers1 = list(powers)
            powers1[axis] -= 1
            value = mean[axis] * moment(tuple(powers1))
            for ax, n in enumerate(powers1):
                if n and np.any(covariance[:, axis, ax]):
                    powers1[ax] -= 1
                    value += n * covariance[i, axis, ax] * moment(tuple(powers1))
                    powers1[ax] += 1
            moments[powers] = value
        return moments[powers]

    for left, la in enumerate(terms_a):
        for right, lb in enumerate(terms_b):
            result[left, right] = sum(
                x * y * moment((*pa, *pb)).sum() for x, *pa in la for y, *pb in lb
            )
    return result


def cross_overlap(a, b):
    """S_ij = <u_i(a)|u_j(b)> per cell. Lattice rows and centres in bohr."""
    if (a.lattice is None) != (b.lattice is None) or a.periodic != b.periodic:
        raise ValueError("Periodicity changed within orbital trajectory")
    m = np.eye(3)
    q = np.zeros(3)
    if a.lattice is not None:
        if not np.array_equal(a.lattice, b.lattice):
            m = np.linalg.solve(a.lattice, b.lattice)
        q = 2 * np.pi * np.linalg.solve(a.lattice, a.k - b.k)

    def boundaries(shells):
        if not all(
            s.pure and 0 <= s.l <= 4 and len(s.exponents) and np.all(s.exponents > 0)
            for s in shells
        ):
            raise ValueError("Tracking needs spherical Gaussian shells through g")
        return np.cumsum([0] + [2 * s.l + 1 for s in shells])

    x, y = boundaries(a.shells), boundaries(b.shells)
    result = np.empty((x[-1], y[-1]), complex)
    for i, sa in enumerate(a.shells):
        for j, sb in enumerate(b.shells):
            result[x[i] : x[i + 1], y[j] : y[j + 1]] = _shell_pair(
                sa, sb, a.centers[sa.center], b.centers[sb.center], m, b.lattice, b.k, q, b.periodic
            )
    return result
