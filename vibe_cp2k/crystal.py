"""Reconstruct scalar Bloch states from CP2K's crystallographic k-point stars."""

import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .gaussians import polynomials


@dataclass
class Reduction:
    count: int
    spatial: bool
    rows: list
    permutations: dict
    tolerance: float


def reductions(log, count, frames):
    """Use the last NEW symmetry table before each dump, not the initial MD geometry."""
    from vibeviewer.units import BOHR_TO_ANGSTROM

    spatial = bool(
        re.search(r"BRILLOUIN\| K-Point point group symmetrization\s+ON", log, re.IGNORECASE)
    )
    needs_table = (
        spatial
        and "BRILLOUIN| Use full k-point grid" not in log
        and bool(re.search(r"BRILLOUIN\| K-point scheme\s+General", log, re.IGNORECASE))
    )
    if (
        "BRILLOUIN| Restrict symmetry to inversion" in log
        or "BRILLOUIN| Use full k-point grid" in log
    ):
        spatial = False
    accuracy = re.search(r"BRILLOUIN\| K-point symmetry accuracy\s+(\S+)", log)
    tol = max(3e-6, float(accuracy[1]) * BOHR_TO_ANGSTROM if accuracy else 0)
    dumps = list(re.finditer(r"KPOINT_MO_DUMP\|\s+nao=.*?nkp=\s*(\d+)", log))
    if not dumps:
        if needs_table:
            raise ValueError("Reduced GENERAL data need a KPOINTS VERBOSE T symmetry table")
        return [Reduction(count, spatial, [], {}, tol)] * (frames or 1)
    if len(dumps) != (frames or 1):
        raise ValueError("MO_KP dump count differs from the requested steps")
    result = []
    prev = 0
    for dump in dumps:
        nk = int(dump[1])
        if not frames and nk != count:
            raise ValueError("MO_KP count differs from the CP2K integration set")
        segment = log[prev : dump.start()]
        prev = dump.end()
        rows = []
        permutations = {}
        tables = re.split(r"Wavevector Basis\s+Special Points\s+Rotation[ \t]*\n", segment)
        if len(tables) > 1:
            block = tables[-1]
            for line in block.splitlines():
                if not line.strip():
                    break
                idx, x, y, z, rep, owner, op = line.split()
                if int(idx) != len(rows) + 1 or not 1 <= int(owner) <= nk or not int(op):
                    raise ValueError("Invalid CP2K symmetry table")
                rows.append(([float(x), float(y), float(z)], int(rep) - 1, int(owner) - 1, int(op)))
            for key, nums in re.findall(
                r"(?m)^\s*Rot=\s*(\d+)[ \t]+([\d \t]+(?:\n[ \t]+\d+[\d \t]*)*)",
                block.split("*****")[0],
            ):
                permutations[int(key)] = np.array(nums.split(), int) - 1
        if needs_table and not rows:
            raise ValueError("Reduced GENERAL data need a KPOINTS VERBOSE T symmetry table")
        result.append(Reduction(nk, spatial, rows, permutations, tol))
    return result


def same_k(a, b, tol=6e-6):
    d = np.asarray(a) - b
    return np.all(np.abs(d - np.rint(d)) < tol)


@dataclass
class Operation:
    rotation: np.ndarray
    translation: np.ndarray
    atoms: np.ndarray
    shifts: np.ndarray
    cart: np.ndarray
    inverse: np.ndarray

    def k(self, point, reverse):
        return (-point if reverse else point) @ self.inverse


def operations(cell, frac, kinds, reduction):
    """Fractional column action x'=Rx+t. Store the integer image of every atom."""

    identity = np.eye(3, dtype=int)
    yield Operation(
        identity,
        np.zeros(3),
        np.arange(len(frac)),
        np.zeros_like(frac, dtype=int),
        identity,
        identity,
    )
    if not reduction.spatial:
        return
    import spglib

    kinds = np.asarray(kinds)
    sym = spglib.get_symmetry((cell, frac, kinds), symprec=reduction.tolerance)
    if not sym:
        raise ValueError("Cannot determine crystal operations from the MO_KP geometry")
    yield from mapped_operations(
        cell,
        frac,
        kinds,
        sym["rotations"],
        sym["translations"],
        reduction.tolerance,
        skip_identity=True,
    )


def mapped_operations(
    cell, frac, kinds, rotations, translations, tolerance, *, skip_identity=False
):
    """Match each crystallographic operation to atoms, image shifts and a Cartesian action."""
    from scipy.spatial import cKDTree

    identity = np.eye(3, dtype=int)
    tree = cKDTree(np.mod(frac, 1) % 1, boxsize=1.0)
    for rot, trans in zip(rotations, translations, strict=True):
        if skip_identity and np.array_equal(rot, identity) and same_k(trans, 0):
            continue
        moved = frac @ rot.T + trans
        _, atoms = tree.query(moved)
        delta = moved - frac[atoms]
        shifts = np.rint(delta).astype(int)
        if (
            len(np.unique(atoms)) != len(atoms)
            or not np.array_equal(kinds[atoms], kinds)
            or np.max(np.linalg.norm((delta - shifts) @ cell, axis=1)) > tolerance
        ):
            continue
        cart = cell.T @ rot @ np.linalg.inv(cell.T)
        # Remove roundoff in the printed lattice before rotating harmonics.
        u, s, v = np.linalg.svd(cart)
        if np.max(abs(s - 1)) * min(np.linalg.norm(cell, axis=1)) > 2 * tolerance:
            continue
        yield Operation(rot, trans, atoms, shifts, u @ v, np.rint(np.linalg.inv(rot)).astype(int))


@lru_cache(maxsize=512)
def angular_matrix(angular, rotation):
    """Real spherical harmonic representation, including improper rotations."""

    if not angular:
        return np.ones((1, 1))
    terms = polynomials(angular)
    # A polynomial of degree l on the sphere is fixed by its values on
    # a Gauss-Legendre x equiangular grid exact through degree 2*l.
    z, _ = np.polynomial.legendre.leggauss(angular + 1)
    phi = np.arange(2 * angular + 1) * 2 * np.pi / (2 * angular + 1)
    r = np.sqrt(1 - z * z)[:, None]
    xyz = np.column_stack(
        ((r * np.cos(phi)).ravel(), (r * np.sin(phi)).ravel(), np.repeat(z, len(phi)))
    )

    def harmonics(q):
        x, y, z = q.T
        return np.stack([sum(c * x**i * y**j * z**k for c, i, j, k in t) for t in terms], axis=1)

    y = harmonics(xyz)
    transformed = harmonics(xyz @ np.reshape(rotation, (3, 3)))
    matrix = np.linalg.lstsq(y, transformed, rcond=None)[0]
    if not np.allclose(matrix.T @ matrix, np.eye(len(terms)), atol=2e-12, rtol=0):
        raise ValueError("Non-orthogonal spherical harmonic transformation")
    return matrix


def rotate(coeff, op, k, reverse, shells):
    """Apply gψ(r)=ψ(g⁻¹r), then optional conjugation. k is the target point."""
    if reverse:
        coeff = coeff.conj()
    phase = np.exp(-2j * np.pi * (op.shifts @ k))
    by_atom = [[] for _ in op.atoms]
    offset = 0
    for shell in shells:
        end = offset + 2 * shell["l"] + 1
        by_atom[shell["center"]].append((slice(offset, end), shell))
        offset = end
    if offset != coeff.shape[-1]:
        raise ValueError("Invalid AO dimension in crystal basis")
    out = np.empty_like(coeff)
    for i, j in enumerate(op.atoms):
        for (src, a), (dst, b) in zip(by_atom[i], by_atom[j], strict=True):
            if any(a[f] != b[f] for f in ("l", "pure", "exponents", "coefficients")):
                raise ValueError("Crystal operation changes the orbital basis")
            d = angular_matrix(a["l"], tuple(op.cart.flat))
            out[..., dst] = (coeff[..., src] @ d.T) * phase[i]
    return out


def _links(table, ops, points):
    """Find one compatible space-group operation per signed CP2K rotation group."""
    groups = {}
    for i, (target, rep, owner, code) in enumerate(table.rows):
        if (
            not 0 <= rep < len(table.rows)
            or table.rows[rep][2] != owner
            or not same_k(table.rows[rep][0], points[owner])
        ):
            raise ValueError("Crystal representative differs from MO_KP")
        # CP2K marks time reversal by +2 on regular inversion-only grids,
        # and by -1 on explicit sets (cryssym.F).
        if code == 2 and not table.permutations and same_k(target, -points[owner]):
            code = -1
        groups.setdefault(abs(code), []).append((i, target, owner, code < 0))
    links = [None] * len(table.rows)
    for number, group in groups.items():
        perm = table.permutations.get(number)
        candidates = ops[:1] if number == 1 else ops
        compatible = [
            op
            for op in candidates
            if all(same_k(op.k(points[o], rev), k) for _, k, o, rev in group)
        ]
        if perm is not None:
            if not np.array_equal(np.sort(perm), np.arange(len(ops[0].atoms))):
                raise ValueError("Invalid atom permutation in CP2K symmetry table")
            direct = [op for op in compatible if np.array_equal(op.atoms, perm)]
            compatible = direct or [
                op for op in compatible if np.array_equal(op.atoms, np.argsort(perm))
            ]
        if not compatible:
            raise ValueError(f"No valid space-group operation for CP2K rotation {number}")
        op = compatible[0]
        for i, k, o, rev in group:
            exact = op.k(points[o], rev)
            links[i] = (o, op, rev, exact + np.rint(np.asarray(k) - exact))
    return links


def _infer(ops, points, weights, grid):
    """For non-verbose logs infer only unambiguous stars, anchored by the supplied representatives."""
    total = int(np.prod(grid))

    def node(k):
        q = (k - points[0]) * grid
        if not np.allclose(q, np.rint(q), atol=1e-5, rtol=0):
            return None
        return tuple(np.rint(q).astype(int) % grid)

    found = {}
    for i, k in enumerate(points):
        key = node(k)
        if key is None or key in found:
            raise ValueError("Invalid symmetry representatives")
        found[key] = (i, ops[0], False, k)
    for i, k in enumerate(points):
        key = node(-k)
        if key is not None and key not in found and round(weights[i] * total) > 1:
            found[key] = (i, ops[0], True, -k)
    choices = {}
    for i, k in enumerate(points):
        for op in ops[1:]:
            for rev in (False, True):
                target = op.k(k, rev)
                key = node(target)
                if key is None or key in found:
                    continue
                choices.setdefault(key, {}).setdefault(
                    i, (i, op, rev, target - np.floor(target + 0.5))
                )
    remaining = np.rint(weights * total).astype(int) - np.bincount(
        [v[0] for v in found.values()], minlength=len(points)
    )
    while choices:
        before = len(choices)
        for key, candidates in list(choices.items()):
            opts = [v for i, v in candidates.items() if remaining[i] > 0]
            if len(opts) == 1:
                found[key] = opts[0]
                remaining[opts[0][0]] -= 1
                del choices[key]
        if len(choices) == before:
            raise ValueError("Ambiguous k-point stars. Re-run CP2K with KPOINTS VERBOSE T")
    if len(found) != total or np.any(remaining):
        raise ValueError("Missing or inconsistent k-point stars. Use KPOINTS VERBOSE T")
    return list(found.values())


def preserves_boundary(op, periodic):
    """Translations of a slab or wire must not wrap individual atoms through vacuum."""
    free = ~np.asarray(periodic, bool)
    return not np.any(op.rotation[free][:, ~free]) and not np.any(
        np.ptp(op.shifts[:, free], axis=0)
    )


def expand(
    reduction,
    mesh,
    cell,
    centres,
    kinds,
    shells,
    points,
    weights,
    amplitudes,
    eps,
    occ,
    periodic=(True, True, True),
):
    """Return full per-k data. Refuse ambiguous, duplicated or incomplete reductions."""
    n = len(points)
    total = int(np.prod(mesh)) if mesh else len(reduction.rows)
    if not total or (n == total and not reduction.rows):
        return points, weights, amplitudes, eps, occ, None
    if reduction.rows and total != len(reduction.rows):
        raise ValueError("Symmetry table and k-grid have different sizes")
    frac = np.linalg.solve(cell.T, np.asarray(centres).T).T
    ops = [
        op for op in operations(cell, frac, kinds, reduction) if preserves_boundary(op, periodic)
    ]
    links = (
        _links(reduction, ops, points)
        if reduction.rows
        else _infer(ops, points, weights, np.asarray(mesh))
    )
    owners = np.array([v[0] for v in links])
    new = np.array([v[-1] for v in links])
    counts = np.bincount(owners, minlength=n)
    if (
        not np.all(counts)
        or (mesh or reduction.spatial)
        and not np.allclose(weights * total, counts, rtol=1e-7, atol=1e-7)
    ):
        raise ValueError("Orbit sizes differ from the MO_KP weights")
    if not mesh:
        from scipy.spatial import cKDTree

        if cKDTree((new % 1) % 1, boxsize=1.0).query_pairs(1e-8):
            raise ValueError("Repeated k point in crystal star")
    out = np.empty((total, *amplitudes.shape[1:]), complex)
    used = {}
    mapping = []
    for j, (i, op, reverse, target) in enumerate(links):
        key = id(op)
        if key not in used:
            used[key] = (
                len(used),
                {"rotation": op.rotation.tolist(), "translation": op.translation.tolist()},
            )
        mapping.append([int(i), used[key][0], bool(reverse)])
        out[j] = rotate(amplitudes[i], op, target, reverse, shells)
    provenance = {
        "irreducible": n,
        "operations": [v[1] for v in used.values()],
        "mapping": mapping,
        "source": "CP2K" if reduction.rows else "inferred",
    }
    return new, weights[owners] / counts[owners], out, eps[owners], occ[owners], provenance


def image_shifts(centres, cell, points, spans, shells, coeff, periodic=(True, True, True)):
    """Recover CP2K's ANINT convention despite the six-decimal MO_KP geometry."""
    from vibeviewer.qvf import BasisShell
    from vibeviewer.units import BOHR_TO_ANGSTROM

    from .overlap import Basis, cross_overlap

    frac = np.linalg.solve(cell.T, np.asarray(centres).T).T
    raw = np.sign(frac) * np.floor(np.abs(frac) + 0.5)
    eps = (
        1e-6
        * (1 + np.abs(frac).sum(axis=1, keepdims=True))
        * np.linalg.norm(np.linalg.inv(cell), axis=0)
    )
    raw *= periodic
    on_face = (np.abs(np.abs(frac - raw) - 0.5) <= eps) & periodic
    if not on_face.any():
        return raw
    # Try exact ties first (round away from zero), then the printed
    # side and the opposite tie convention. Check independent k phases.
    away = np.sign(frac) * np.ceil(np.abs(frac))
    candidates = [np.where(on_face, away, raw), raw, np.where(on_face, away - np.sign(frac), raw)]
    candidates = list(np.unique(candidates, axis=0))
    basis = [
        BasisShell(s["center"], s["l"], np.asarray(s["exponents"]), np.asarray(s["coefficients"]))
        for s in shells
    ]
    for k, c in zip(points, coeff, strict=True):
        if len(candidates) == 1:
            break
        phases = [np.exp(2j * np.pi * (s @ k)) for s in candidates]
        if all(np.allclose(p / p[0], phases[0] / phases[0][0], atol=1e-8, rtol=0) for p in phases):
            continue
        b = Basis(
            basis, np.asarray(centres) / BOHR_TO_ANGSTROM, cell / BOHR_TO_ANGSTROM, k, periodic
        )
        metric = cross_overlap(b, b)
        valid = []
        for candidate, phase in zip(candidates, phases, strict=True):
            rows = c * np.repeat(phase, spans)
            gram = rows.conj() @ metric @ rows.swapaxes(-1, -2)
            if np.max(abs(gram - np.eye(rows.shape[1]))) < 5e-5:
                valid.append(candidate)
        if not valid:
            raise ValueError("Cannot verify CP2K orbital phases near a half-cell boundary")
        candidates = valid
    return candidates[0]
