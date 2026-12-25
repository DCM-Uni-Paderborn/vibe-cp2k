"""Noncovalent ligands from explicit connection tables, in input atom order."""

from pathlib import Path

import numpy as np

MODEL = "openff_unconstrained-2.3.0.offxml"
FORMATS = (".sdf", ".mol")
PACKAGES = (
    "rdkit",
    "openff-toolkit",
    "openff-forcefields",
    "openff-interchange",
    "openff-nagl",
    "openff-nagl-models",
)


def molecules(path):
    from openff.toolkit import Molecule
    from rdkit import Chem

    records = Chem.SDMolSupplier(str(path), removeHs=False, strictParsing=True)
    for i, record in enumerate(records, 1):
        if record is None or not record.GetNumBonds() or len(Chem.GetMolFrags(record)) != 1:
            raise ValueError(f"Record {i} must contain one connected ligand with explicit bonds")
        if any(a.GetTotalNumHs() for a in record.GetAtoms()):
            raise ValueError(f"Record {i} needs all hydrogen atoms explicitly in structure order")
        if any(a.GetNumRadicalElectrons() or a.GetIsotope() for a in record.GetAtoms()):
            raise ValueError("Radicals and isotope-specific masses require a separate topology")
        mol = Molecule.from_rdkit(record, hydrogens_are_explicit=True, allow_undefined_stereo=False)
        if [a.atomic_number for a in mol.atoms] != [a.GetAtomicNum() for a in record.GetAtoms()]:
            raise ValueError("Ligand atom order changed during conversion")
        mol.name = "LIG"
        yield mol


def write_ligands(source: Path, target: Path, parmed):
    """Use the charge model and the chemical-domain checks in the specified OFFXML."""
    try:
        from openff.toolkit import ForceField, Topology
        from openff.units import unit

        mols = list(molecules(source))
        if not mols:
            raise ValueError("Empty ligand file")
        topology = Topology.from_molecules(mols)
        model = ForceField(MODEL).create_interchange(topology)
        if model["Constraints"].key_map or "VirtualSites" in model.collections:
            raise ValueError("This FIST workflow requires flexible molecules without virtual sites")
        model.to_prmtop(str(target))
        top = parmed.amber.AmberParm(str(target))
        expected = {
            tuple(sorted((topology.atom_index(b.atom1), topology.atom_index(b.atom2))))
            for b in topology.bonds
        }
        actual = {tuple(sorted((b.atom1.idx, b.atom2.idx))) for b in top.bonds}
        if expected != actual or [a.atomic_number for a in top.atoms] != [
            a.atomic_number for a in topology.atoms
        ]:
            raise ValueError("Export changed ligand connectivity or order")
        offset = 0
        for mol in mols:
            q = [a.charge for a in top.atoms[offset : offset + mol.n_atoms]]
            if (
                not np.isfinite(q).all()
                or abs(sum(q) - mol.total_charge.m_as(unit.elementary_charge)) > 1e-5
            ):
                raise ValueError("Ligand partial charges disagree with the formal charge")
            offset += mol.n_atoms
        return top
    except ImportError as exc:
        raise ValueError("Install vibe-cp2k[ligand] for OpenFF typing") from exc
    except Exception as exc:
        # OpenFF, RDKit and ParmEd use separate error hierarchies. Never
        # substitute guessed parameters or a different charge model on failure.
        raise ValueError(f"OpenFF could not parameterize {source.name}: {exc}") from exc
