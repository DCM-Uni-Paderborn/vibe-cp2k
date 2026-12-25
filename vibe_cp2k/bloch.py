"""CP2K MO_KP 2.x GTO dump to the standard QVF wavefunction.bloch payload."""

import math
from pathlib import Path

import numpy as np
from vibeviewer.units import BOHR_TO_ANGSTROM

from .crystal import expand, image_shifts
from .wavefunction import _numbers, _shell

MOKP = "calculation.mokp"


class Rows:
    def __init__(self, stream):
        self.rows = (s.strip() for s in stream if s.strip())
        self.line = next(self.rows, "")

    def pop(self, prefix=""):
        s = self.line
        if not s or not s.startswith(prefix):
            raise ValueError(f"Truncated or inconsistent MO_KP file, expected {prefix or 'data'}")
        self.line = next(self.rows, "")
        return s

    def integers(self, key):
        return [int(i) for i in self.pop("# " + key).split("=")[-1].split()]

    def vector(self, key, n):
        self.pop("# " + key)
        values = []
        while len(values) < n:
            values.extend(_numbers(self.pop(), min(5, n - len(values))))
        return values

    def sparse(self, key, block):
        self.pop("# MO_COEFF_" + key)
        last = (0, 0)
        while self.line and not self.line.startswith("#"):
            m, a, x = self.pop().split()
            pair = int(m), int(a)
            if not (
                pair > last and 1 <= pair[0] <= block.shape[0] and 1 <= pair[1] <= block.shape[1]
            ):
                raise ValueError("Invalid or repeated MO_KP coefficient")
            block[pair[0] - 1, pair[1] - 1] = float(x)
            last = pair


def _basis(rows, spans):
    rows.pop("# GTO_BASIS (spherical")
    shells = []
    for i, count in enumerate(spans):
        if rows.pop().split() != [str(i + 1), "0"]:
            raise ValueError("Wrong atom order in MO_KP basis")
        width = 0
        while width < count:
            code, n, scale = rows.pop().split()
            if code.lower() not in ("s", "p", "d", "f", "g") or float(scale) != 1 or int(n) < 1:
                raise ValueError("Unsupported MO_KP contraction")
            angular = "spdfg".index(code.lower())
            exp, coef = zip(*(_numbers(rows.pop(), 2) for _ in range(int(n))), strict=True)
            shells.append(_shell(i, angular, list(exp), list(coef)))
            width += 2 * angular + 1
        if width != count:
            raise ValueError("AO dimensions differ from MO_KP basis")
    return shells


def attach_bloch(builder, sid, props, structure, source, info, *, refine_cell, density=False):
    if not any(structure.pbc) or structure.lattice_vectors is None:
        raise ValueError("MO_KP needs at least one periodic axis and a cell")
    with Path(source).open() as stream:
        r = Rows(stream)
        version = r.pop("# CP2K_KPOINT_MO_DUMP, Version 2.").split()[-1]
        if version not in ("2.0", "2.1", "2.2"):
            raise ValueError("Unsupported MO_KP format version")
        units = r.pop("# All energies in Hartree")
        factor = BOHR_TO_ANGSTROM if "lengths in Bohr" in units else 1.0
        nat, ns, nao, nk = r.integers("DIMENSIONS:")
        [nm] = r.integers("NMO")
        if (nat, ns, nao, nk) != (
            len(structure.atoms),
            len(info.electrons),
            info.nao,
            info.reductions[info.frame].count,
        ) or not 1 <= nm <= nao:
            raise ValueError("MO_KP dimensions disagree with CP2K output")
        real = r.pop("# USE_REAL_WFN = ").split()[-1]
        if real not in ("T", "F"):
            raise ValueError("Missing MO_KP wavefunction type")
        r.pop("# AO_EXPORT_TYPE = GTO_BASIS")
        r.pop("# SPARSE_THRESHOLD")
        r.pop("# CELL_VECTORS [Bohr]" if factor != 1 else "# CELL_VECTORS [Angstrom]")
        cell = np.array([_numbers(r.pop(), 3) for _ in range(3)]) * factor
        if not np.allclose(cell, structure.lattice_vectors, atol=6e-4, rtol=0):
            raise ValueError("MO_KP cell differs from the companion structure")
        r.pop("# ATOM_LIST:")
        first = 1
        spans = []
        centres = []
        for i, atom in enumerate(structure.atoms):
            idx, symbol, z, eff, x, y, zz, start, end = r.pop().split()
            if (
                (int(idx), symbol, int(z), float(eff), int(start))
                != (i + 1, atom.symbol, atom.atomic_number, info.effective[i], first)
                or int(end) < first
                or not np.allclose(
                    np.array([x, y, zz], float) * factor, atom.position, atol=1.6e-6, rtol=0
                )
            ):
                raise ValueError(f"MO_KP atom {i + 1} differs from companion structure")
            centres.append(np.array([x, y, zz], float) * factor)
            spans.append(int(end) - first + 1)
            first = int(end) + 1
        if sum(spans) != nao:
            raise ValueError("MO_KP AO ranges disagree")
        r.pop("# KPOINT_LIST:")
        points = []
        for i in range(nk):
            idx, *values = _numbers(r.pop(), 5)
            if idx != i + 1 or values[-1] <= 0:
                raise ValueError("Bad k-point index or weight")
            points.append(values)
        points = np.array(points)
        weights = points[:, 3]
        if abs(weights.sum() - 1) > 1e-6:
            raise ValueError("Incomplete k-point weights")
        weights /= weights.sum()
        shells = _basis(r, spans)
        embedded = None
        if version == "2.2":
            from .spinor import read_mokp_spinors

            if ns != 1 or not info.soc:
                raise ValueError("MO_KP spinors require the matching restricted SOC calculation")
            embedded = (
                np.empty((nk, 2 * nm, 2, nm), complex),
                np.empty((nk, 2 * nm)),
                np.empty((nk, 2 * nm)),
            )
        shape = (nk, ns, nm)
        eps = np.empty(shape)
        occ = np.empty(shape)
        coeff = np.zeros((*shape, nao, 2))
        for k in range(nk):
            for s in range(ns):
                if r.integers("BEGIN_KPOINT_SPIN") != [k + 1, s + 1]:
                    raise ValueError("Missing k-point or spin")
                eps[k, s] = r.vector("EIGENVALUES", nm)
                occ[k, s] = r.vector("OCCUPATIONS", nm)
                r.sparse("RE", coeff[k, s, :, :, 0])
                if real == "F":
                    r.sparse("IM", coeff[k, s, :, :, 1])
                if r.integers("END_KPOINT_SPIN") != [k + 1, s + 1]:
                    raise ValueError("Unclosed k-point block")
            if embedded is not None:
                embedded[0][k], embedded[1][k], embedded[2][k] = read_mokp_spinors(r, k, nm)
        r.pop("# END_OF_FILE")
        if r.line:
            raise ValueError("Unexpected data after MO_KP")
    if not np.all(np.isfinite(coeff)) or np.any((occ > 0) & ~np.any(coeff, axis=(-1, -2))):
        raise ValueError("Missing occupied MO coefficients")
    if (
        np.any(occ < 0)
        or np.any(occ > 2 / ns + 1e-8)
        or abs(weights @ occ.sum(axis=(1, 2)) - sum(info.electrons)) > 1e-6
    ):
        raise ValueError("Weighted occupations disagree with electron count")
    # CP2K forms its AO sums on images around the origin. QVF centres them
    # at the reported positions. Shift each atom's entire AO block back
    # to this gauge, including unwrapped atoms during a trajectory.
    amplitudes = coeff.view(np.complex128)[..., 0]
    from .boundaries import check_kpoints

    check_kpoints(structure.pbc, mesh=info.mesh, points=points[:, :3])
    shifts = image_shifts(
        centres, cell, points[:, :3], spans, shells, amplitudes, tuple(structure.pbc)
    )
    phases = np.exp(2j * np.pi * (points[:, :3] @ shifts.T))
    amplitudes *= np.repeat(phases, spans, axis=1)[:, None, None, :]
    kind = "wavefunction.bloch"
    scalar_energies = eps
    k, weights, amplitudes, eps, occ, provenance = expand(
        info.reductions[info.frame],
        info.mesh,
        cell,
        centres,
        info.kinds,
        shells,
        points[:, :3],
        weights,
        amplitudes,
        eps,
        occ,
        tuple(structure.pbc),
    )
    check_kpoints(structure.pbc, points=k)
    coeff = amplitudes.view(np.float64).reshape(*amplitudes.shape, 2)
    kp = {"kpoints": k.tolist(), "weights": weights.tolist()}
    if provenance:
        kp["x_reconstruction"] = provenance
    if info.mesh:
        kp["mesh"] = info.mesh
        grid = np.asarray(info.mesh)
        nodes = (k - k[0]) * grid
        if (
            len(k) != math.prod(info.mesh)
            or not np.allclose(nodes, np.rint(nodes), atol=1.0e-5, rtol=0)
            or len(np.unique(np.rint(nodes).astype(int) % grid, axis=0)) != len(k)
            or not np.allclose(weights, 1 / len(k), rtol=1.0e-7, atol=1.0e-12)
        ):
            raise ValueError("Incomplete k-point grid or invalid weights")
    meta = {
        "spin": "unrestricted" if ns == 2 else "restricted",
        "n_spin": ns,
        "n_ao": nao,
        "n_mo": nm,
        "orbital_kind": "canonical",
        "complex": True,
        "k_point_convention": "fractional",
        "x_source_format": "CP2K MO_KP",
        "x_effective_charges": info.effective,
        "x_complete_mesh": True,
    }
    spinors = info.soc and (embedded is not None or Path(source).with_suffix(".sokp").is_file())
    if spinors:
        props["label"] += " · SOC spinors + scalar reference"
    elif info.soc:
        props["label"] += " · scalar reference only (SOC)"
        meta["x_scalar_reference_only"] = True
    # The static log only gives three decimals in Angstrom. Preserve exact
    # input values when consistent to dump precision, and keep the independent
    # high-precision .cell history for MD (also used to animate the atoms).
    if refine_cell and not np.allclose(cell, structure.lattice_vectors, atol=6e-7, rtol=0):
        from .volumes import built_structure

        ref = props["structure_ref"]
        payload = built_structure(builder, ref)
        payload["lattice_vectors"] = cell.tolist()
        builder.add_json(ref, "structure", "structure", payload)
    builder.add_json(
        sid,
        kind,
        "basis",
        {
            "structure_ref": props["structure_ref"],
            "shells": shells,
            "n_ao": nao,
            "pure": True,
            "n_electrons": sum(info.electrons),
        },
        section_extra=props,
    )
    builder.add_json(sid, kind, "kpoints", kp)
    if spinors:
        from .spinor import attach

        attach(
            builder,
            sid,
            meta,
            source,
            points,
            scalar_energies,
            sum(info.electrons),
            amplitudes,
            cell,
            provenance,
            kp["kpoints"],
            props["structure_ref"],
            embedded,
        )
    if density:
        from .density import add_density

        add_density(
            builder,
            sid,
            meta,
            [
                list(zip(point, pops, strict=True))
                for point, pops in zip(amplitudes, occ, strict=True)
            ],
        )
    builder.add_json(sid, kind, "mo_metadata", meta)
    for name, array in (("mo_coefficients", coeff), ("energies", eps), ("occupations", occ)):
        builder.add_binary(sid, kind, name, array, "float64")
    return sid
