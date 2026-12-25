"""Optional local AMBER typing and topology validation for the FIST editor."""

import hashlib
import math
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .core import SYMBOL_TO_Z
from .forcefield import check_bonds
from .quickstep import quoted, section


def tools():
    try:
        import parmed
    except ImportError as exc:
        raise ValueError(
            "Install vibe-cp2k[amber] in the application environment for AMBER input"
        ) from exc
    return parmed


def parameterize(source, dest):
    """Match complete PDB residues to the bundled Amber14 and TIP3P templates."""
    p = tools()
    try:
        from openmm import app
    except ImportError as exc:
        raise ValueError("Install vibe-cp2k[amber] to type a PDB file") from exc
    if dest.exists() or dest.is_symlink() or dest.suffix.lower() not in (".top", ".prmtop"):
        raise ValueError("Specify a new .prmtop output file")
    pdb = app.PDBFile(str(source))
    if pdb.getNumFrames() != 1 or any(a.element is None for a in pdb.topology.atoms()):
        raise ValueError("Use one complete PDB model with explicit elements and hydrogens")
    ff = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
    system = ff.createSystem(
        pdb.topology,
        nonbondedMethod=app.NoCutoff,
        rigidWater=False,
        constraints=None,
        removeCMMotion=False,
    )
    if system.getNumParticles() != pdb.topology.getNumAtoms() or any(
        system.isVirtualSite(i) for i in range(system.getNumParticles())
    ):
        raise ValueError("Virtual sites are not supported by this topology writer")
    structure = p.openmm.load_topology(pdb.topology, system, xyz=pdb.positions)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        target = Path(tmp) / "system.prmtop"
        structure.save(str(target))
        check = p.amber.AmberParm(str(target))
        if len(check.atoms) != len(structure.atoms) or len(check.bonds) != len(structure.bonds):
            raise ValueError("Incomplete Amber topology conversion")
        dest.hardlink_to(target)


def cached(source):
    from .schema import CACHE

    tools()
    try:
        key = version("openmm") + " " + version("parmed") + " amber14-tip3p-v1"
    except ImportError as exc:
        raise ValueError("Install vibe-cp2k[amber] to type a PDB file") from exc
    folder = CACHE / "amber"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    data = source.read_bytes()
    target = folder / (hashlib.sha256(key.encode() + data).hexdigest() + ".prmtop")
    if target.is_symlink():
        raise ValueError("Unexpected symbolic link for cached topology")
    if not target.is_file():
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            snapshot = Path(tmp) / "source.pdb"
            snapshot.write_bytes(data)
            try:
                parameterize(snapshot, target)
            except FileExistsError:
                if not target.is_file() or target.is_symlink():
                    raise
    return target


def amber(o, symbols, xyz, cell, axes, charge):
    if axes not in {"NONE", "XYZ"}:
        raise ValueError("Use Custom MM for partial periodicity")
    path = Path(o.amber_path)
    if not path.is_absolute() or not path.is_file() or any(c in str(path) for c in '"#!\n\r@$'):
        raise ValueError("Select an absolute path to the ordered PDB or AMBER topology")
    if o.potential == "Amber14 from PDB":
        path = cached(path)
    p = tools()
    try:
        top = p.amber.AmberParm(str(path))
    except (ValueError, TypeError, IndexError, KeyError, RuntimeError) as exc:
        raise ValueError("Invalid AMBER topology") from exc
    if len(top.atoms) != len(symbols) or any(
        a.atomic_number != SYMBOL_TO_Z[s] for a, s in zip(top.atoms, symbols, strict=True)
    ):
        raise ValueError("Topology element or atom order differs from the current structure")
    if not math.isclose(sum(a.charge for a in top.atoms), charge, abs_tol=1.0e-5):
        raise ValueError("AMBER and structure charges differ")
    if (
        top.chamber
        or top.ptr("ifpert")
        or top.parm_data.get("LENNARD_JONES_CCOEF")
        or any(a.mass <= 0 for a in top.atoms)
    ):
        raise ValueError(
            "Choose a standard additive AMBER topology without perturbations or extra sites"
        )
    check_bonds([(b.atom1.idx, b.atom2.idx) for b in top.bonds], xyz, cell, axes)
    scales = []
    for field, standard in (("scee", 1.2), ("scnb", 2.0)):
        values = [
            getattr(term.type, field)
            for term in top.dihedrals
            if not term.ignore_end and not term.improper
        ] or [standard]
        if (
            not np.isfinite(values).all()
            or min(values) <= 0
            or not np.allclose(values, values[0], rtol=0, atol=1.0e-8)
        ):
            raise ValueError("FIST needs uniform positive AMBER 1–4 scale factors")
        scales.append(1 / values[0])
    cutoff = float(o.amber_cutoff)
    if axes == "XYZ" and cutoff > 0.5 / np.linalg.norm(np.linalg.inv(cell), axis=0).max():
        raise ValueError("Reduce the nonbonded cutoff below half the smallest cell height")
    name = quoted(str(path))
    params = section(
        "FORCEFIELD",
        "PARMTYPE AMBER",
        "PARM_FILE_NAME " + name,
        f"EI_SCALE14 {scales[0]:.16g}",
        f"VDW_SCALE14 {scales[1]:.16g}",
        "SHIFT_CUTOFF F",
        section("SPLINE", f"RCUT_NB [angstrom] {cutoff:.12g}"),
    )
    electro = (
        section("EWALD", "EWALD_TYPE SPME", "ALPHA 0.44", "GMAX 32", "O_SPLINE 6")
        if axes == "XYZ"
        else section("EWALD", "EWALD_TYPE NONE")
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    info = f"# vibe-cp2k AMBER {digest} {len(top.bonds)}"
    return (
        section("MM", info, params, section("POISSON", electro)),
        "CONNECTIVITY AMBER\nCONN_FILE_NAME " + name,
        symbols,
    )
