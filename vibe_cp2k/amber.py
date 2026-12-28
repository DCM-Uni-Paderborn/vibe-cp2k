"""Optional local AMBER typing and topology validation for the FIST editor."""

import hashlib
import math
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .core import SYMBOL_TO_Z
from .forcefield import check_bonds
from .ligand import FORMATS, MODEL, PACKAGES, write_ligands
from .quickstep import quoted, section


def tools():
    try:
        import parmed
    except ImportError as exc:
        raise ValueError(
            "Install vibe-cp2k[amber] in the application environment for AMBER input"
        ) from exc
    return parmed


def _host(source, dest):
    """Match complete PDB residues to the bundled Amber14 and TIP3P templates."""
    p = tools()
    try:
        from openmm import app
    except ImportError as exc:
        raise ValueError("Install vibe-cp2k[amber] to type a PDB file") from exc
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
    structure.save(str(dest))
    check = p.amber.AmberParm(str(dest))
    if len(check.atoms) != len(structure.atoms) or len(check.bonds) != len(structure.bonds):
        raise ValueError("Incomplete Amber topology conversion")
    return check


def _rename_types(top):
    """Keep distinct AMBER types, replacing collision suffixes like C1D for CP2K."""
    names = {}
    for atom in top.atoms:
        symbol = atom.element_name
        types = names.setdefault(symbol, {})
        key = (atom.type, atom.nb_idx)
        name = types.setdefault(key, symbol + str(len(types) + 1))
        if not symbol or len(name) > 4:
            raise ValueError("Too many distinct element types for four-character AMBER labels")
        atom.type = name


def parameterize(source, dest, ligand=None):
    """Publish a complete topology only after all components have been validated."""
    if dest.exists() or dest.is_symlink() or dest.suffix.lower() not in (".top", ".prmtop"):
        raise ValueError("Specify a new .prmtop output file")
    standalone = source.suffix.lower() in FORMATS
    if ligand is not None and (standalone or ligand.suffix.lower() not in FORMATS):
        raise ValueError("Use a host PDB followed by a ligand SDF or MOL file")
    p = tools()
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        target = Path(tmp) / "system.prmtop"
        if standalone:
            write_ligands(source, target, p)
        elif ligand is None:
            _host(source, target)
        else:
            host = _host(source, Path(tmp) / "host.prmtop")
            guest = write_ligands(ligand, Path(tmp) / "guest.prmtop", p)
            joined = host + guest
            _rename_types(joined)
            joined.save(str(target))
            check = p.amber.AmberParm(str(target))
            atoms = list(host.atoms) + list(guest.atoms)
            for original, new in zip(atoms, check.atoms, strict=True):
                if original.atomic_number != new.atomic_number or not np.allclose(
                    [original.charge, original.epsilon, original.rmin],
                    [new.charge, new.epsilon, new.rmin],
                    rtol=1.0e-6,
                    atol=1.0e-8,
                ):
                    raise ValueError("Host and ligand parameters changed when combining topologies")
            for terms in ("bonds", "angles", "dihedrals"):
                if len(getattr(check, terms)) != len(getattr(host, terms)) + len(
                    getattr(guest, terms)
                ):
                    raise ValueError("Incomplete host–ligand topology")
        dest.hardlink_to(target)


def cached(source, ligand=None):
    from .schema import CACHE

    tools()
    sources = [source] if ligand is None else [source, ligand]
    use_openff = ligand is not None or source.suffix.lower() in FORMATS
    packages = ("openmm", "parmed") + (PACKAGES if use_openff else ())
    try:
        key = (
            " ".join(version(pkg) for pkg in packages)
            + " amber14-tip3p-v3 "
            + (MODEL if use_openff else "")
        )
    except ImportError as exc:
        extra = "ligand" if use_openff else "amber"
        raise ValueError(f"Install vibe-cp2k[{extra}] to generate this topology") from exc
    folder = CACHE / "amber"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    data = [p.read_bytes() for p in sources]
    digest = hashlib.sha256(key.encode())
    for path, blob in zip(sources, data, strict=True):
        digest.update(path.suffix.lower().encode() + hashlib.sha256(blob).digest())
    target = folder / (digest.hexdigest() + ".prmtop")
    if target.is_symlink():
        raise ValueError("Unexpected symbolic link for cached topology")
    if not target.is_file():
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            snapshot = []
            for i, blob in enumerate(data):
                f = Path(tmp) / ("source" + str(i) + sources[i].suffix.lower())
                f.write_bytes(blob)
                snapshot.append(f)
            try:
                parameterize(snapshot[0], target, *snapshot[1:])
            except FileExistsError:
                if not target.is_file() or target.is_symlink():
                    raise
    return target


def amber(o, symbols, xyz, cell, axes, charge, qm=(), *, topology_only=False):
    if axes not in {"NONE", "XYZ"}:
        raise ValueError("Use Custom MM for partial periodicity")
    path = Path(o.amber_path)
    if not path.is_absolute() or not path.is_file() or any(c in str(path) for c in '"#!\n\r@$'):
        raise ValueError(
            "Select an absolute path to the ordered PDB, ligand file or AMBER topology"
        )
    use_openff = o.potential in ("OpenFF ligand", "Amber14 + OpenFF")
    if o.potential != "AMBER topology":
        if (path.suffix.lower() in FORMATS) != (o.potential == "OpenFF ligand"):
            raise ValueError("Use SDF/MOL for OpenFF ligand and PDB for the host")
        ligand = None
        if o.potential == "Amber14 + OpenFF":
            ligand = Path(o.ligand_path)
            if (
                not ligand.is_absolute()
                or not ligand.is_file()
                or ligand.suffix.lower() not in FORMATS
            ):
                raise ValueError("Select the absolute SDF/MOL path for the appended ligand")
        path = cached(path, ligand)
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
    bonds = [(b.atom1.idx, b.atom2.idx) for b in top.bonds]
    check_bonds(bonds, xyz, cell, axes)
    charges = [a.charge for a in top.atoms]
    if topology_only:
        return charges, bonds
    if qm:
        from .forcefield import resolve_boundary

        resolve_boundary(o, symbols, qm, bonds, charges, charge, xyz, cell, axes)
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
    if use_openff:
        info += f"\n# {o.potential} {MODEL} NAGL"
    return (
        section("MM", info, params, section("POISSON", electro)),
        "CONNECTIVITY AMBER\nCONN_FILE_NAME " + name,
        symbols,
    )
