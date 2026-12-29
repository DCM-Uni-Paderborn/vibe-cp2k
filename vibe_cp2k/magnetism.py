"""Magnetic space groups and double-valued actions on Pauli spinors."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .crystal import Operation, mapped_operations, rotate

# i sigma_y K, with K applied separately. Overall phase is conventional.
T = np.array([[0, 1], [-1, 0]], complex)


def su2(q):
    """Lift a unit quaternion (x,y,z,w) to the spin-1/2 representation."""
    x, y, z, w = q
    return np.array([[w - 1j * z, -y - 1j * x], [y - 1j * x, w + 1j * z]])


def rotation(axis, angle):
    v = np.asarray(axis, float)
    if (
        v.shape != (3,)
        or not np.isfinite(v).all()
        or not np.isfinite(angle)
        or np.linalg.norm(v) < 1e-14
    ):
        raise ValueError("Provide a nonzero Cartesian spin axis and a finite angle in degrees")
    # Keep the double cover, including the minus sign after one full turn.
    return su2(Rotation.from_rotvec(v / np.linalg.norm(v) * np.deg2rad(angle)).as_quat())


def lift(cart, reverse):
    """Spin is axial. Inversion acts only on the orbital factor."""
    axial = np.linalg.det(cart) * cart
    u = su2(Rotation.from_matrix(axial).as_quat(canonical=True))
    return u @ T if reverse else u


def action(c, op, reverse, point, shells):
    target = op.k(np.asarray(point), reverse)
    spatial = rotate(c, op, target, reverse, shells)
    return target, lift(op.cart, reverse) @ spatial


@dataclass
class MagneticGroup:
    uni: int
    bns: str
    kind: int
    operations: list[tuple[Operation, bool]]
    partial: bool = False

    @property
    def label(self):
        if self.partial:
            return f"{len(self.operations)} boundary-preserving operations · parent BNS {self.bns}"
        return f"BNS {self.bns} · UNI {self.uni} · type {('I', 'II', 'III', 'IV')[self.kind - 1]} · {len(self.operations)} operations"

    def labels(self):
        for i, (op, rev) in enumerate(self.operations, 1):
            t = ", ".join(f"{x:.4g}" for x in op.translation)
            r = " / ".join(" ".join(map(str, row)) for row in op.rotation)
            yield f"{i} · {'T · ' if rev else ''}[{r}] + ({t})"


def magnetic_group(cell, frac, kinds, moments, tol=3e-6):
    """Use Cartesian axial site moments, with the same length units as the cell."""
    import spglib

    cell, frac, kinds, m = map(np.asarray, (cell, frac, kinds, moments))
    if m.shape != (len(frac), 3) or not np.isfinite(m).all():
        raise ValueError("Enter one Cartesian magnetic moment (mx my mz) per atom")
    ds = spglib.get_magnetic_symmetry_dataset(
        (cell, frac, kinds, m.astype(float)), is_axial=True, symprec=tol, mag_symprec=1e-5
    )
    if ds is None:
        raise ValueError("Could not identify a magnetic space group")
    group = spglib.get_magnetic_spacegroup_type(ds.uni_number)
    ops = list(mapped_operations(cell, frac, kinds, ds.rotations, ds.translations, tol))
    if len(ops) != len(ds.time_reversals):
        raise ValueError("Cannot map every magnetic operation to the atomic basis")
    pairs = []
    for op, reverse in zip(ops, ds.time_reversals, strict=True):
        expected = (1 - 2 * int(reverse)) * np.linalg.det(op.cart) * m @ op.cart.T
        if not np.allclose(m[op.atoms], expected, atol=1.1e-5, rtol=0):
            raise ValueError("Operation violates the specified magnetic order")
        pairs.append((op, bool(reverse)))
    return MagneticGroup(int(ds.uni_number), group.bns_number, int(group.type), pairs)


def parse_moments(text):
    return tuple(
        tuple(float(x) for x in line.split()) for line in text.splitlines() if line.strip()
    )


def analyse(reader, section, moments):
    from .plane_waves import available, identifiers

    pw = available(reader, section)
    st = reader.read_structure(reader.named_structure_ref(section.id), apply_edits=False)
    cell = np.asarray(st.lattice_vectors)
    frac = np.array([a.position for a in st.atoms]) @ np.linalg.inv(cell)
    kinds = [a.atomic_number for a in st.atoms]
    if pw:
        spins = reader.read_json_member(identifiers(section)[0], "metadata")["components"]
    else:
        kinds = reader.read_json_member(section.id, "mo_metadata").get("x_site_species", kinds)
        spins = reader.read_wavefunction_bloch(section.id).n_spin
    if not len(moments):
        if spins == 2:
            raise ValueError("Supply the magnetic moments of this unrestricted calculation")
        moments = np.zeros_like(frac)
    group = magnetic_group(cell, frac, kinds, moments)
    if not all(st.pbc):
        from .crystal import preserves_boundary

        group.operations = [
            (op, rev) for op, rev in group.operations if preserves_boundary(op, st.pbc)
        ]
        group.partial = True
    return group


def components(up, down):
    z = up.conj() * down
    u, d = np.abs(up) ** 2, np.abs(down) ** 2
    return {
        "density": u + d,
        "magnitude": np.sqrt(u + d),
        "mx": 2 * z.real,
        "my": 2 * z.imag,
        "mz": u - d,
        "up-real": up.real,
        "up-imag": up.imag,
        "down-real": down.real,
        "down-imag": down.imag,
    }


def choices(group, point):
    for i, (label, (op, rev)) in enumerate(zip(group.labels(), group.operations, strict=True), 1):
        target = op.k(np.array(point), rev)
        k = " ".join(f"{x:g}" for x in target)
        yield {"title": f"{label} → k ({k})", "value": i}


def mesh(reader, wf):
    from .plane_waves import available, identifiers

    if available(reader, wf):
        return np.asarray(reader.read_json_member(identifiers(wf)[0], "metadata")["kpoints"])
    return reader.read_wavefunction_bloch(wf.id).kpoints


def report(path, moments, kpoint):
    from vibeviewer.qvf import QVFReader

    from .evaluate import frames, resolve
    from .plane_waves import available

    with QVFReader(path) as r:
        sections = [s for s in r.sections if frames(s)] or [
            s for s in r.sections if s.kind == "wavefunction.bloch" or available(r, s)
        ]
        if len(sections) != 1 or kpoint < 1:
            raise ValueError("Select one Bloch calculation and a positive k index")
        for i in range(len(frames(sections[0])) or 1):
            wf = resolve(r, sections[0], i)
            group = analyse(r, wf, moments)
            points = mesh(r, wf)
            if kpoint > len(points):
                raise ValueError("Missing k point")
            print(wf.id, group.label)
            for item in choices(group, points[kpoint - 1]):
                print(item["title"])
            r.drop_cached(wf.id)
