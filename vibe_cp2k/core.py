"""Small public data model for structure-based input generation."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SYMBOL_TO_Z = {
    s: i
    for i, s in enumerate(
        [
            "H",
            "He",
            "Li",
            "Be",
            "B",
            "C",
            "N",
            "O",
            "F",
            "Ne",
            "Na",
            "Mg",
            "Al",
            "Si",
            "P",
            "S",
            "Cl",
            "Ar",
            "K",
            "Ca",
            "Sc",
            "Ti",
            "V",
            "Cr",
            "Mn",
            "Fe",
            "Co",
            "Ni",
            "Cu",
            "Zn",
            "Ga",
            "Ge",
            "As",
            "Se",
            "Br",
            "Kr",
            "Rb",
            "Sr",
            "Y",
            "Zr",
            "Nb",
            "Mo",
            "Tc",
            "Ru",
            "Rh",
            "Pd",
            "Ag",
            "Cd",
            "In",
            "Sn",
            "Sb",
            "Te",
            "I",
            "Xe",
            "Cs",
            "Ba",
            "La",
            "Ce",
            "Pr",
            "Nd",
            "Pm",
            "Sm",
            "Eu",
            "Gd",
            "Tb",
            "Dy",
            "Ho",
            "Er",
            "Tm",
            "Yb",
            "Lu",
            "Hf",
            "Ta",
            "W",
            "Re",
            "Os",
            "Ir",
            "Pt",
            "Au",
            "Hg",
            "Tl",
            "Pb",
            "Bi",
            "Po",
            "At",
            "Rn",
            "Fr",
            "Ra",
            "Ac",
            "Th",
            "Pa",
            "U",
            "Np",
            "Pu",
            "Am",
            "Cm",
            "Bk",
            "Cf",
            "Es",
            "Fm",
            "Md",
            "No",
            "Lr",
            "Rf",
            "Db",
            "Sg",
            "Bh",
            "Hs",
            "Mt",
            "Ds",
            "Rg",
            "Cn",
            "Nh",
            "Fl",
            "Mc",
            "Lv",
            "Ts",
            "Og",
        ],
        1,
    )
}


@dataclass(frozen=True)
class Atom:
    symbol: str
    position: np.ndarray


@dataclass(frozen=True)
class Structure:
    atoms: list[Atom]
    pbc: tuple[bool, bool, bool] = (False, False, False)
    lattice_vectors: np.ndarray | None = None

    @classmethod
    def from_xyz(cls, path):
        """One plain XYZ frame with coordinates in angstrom."""
        rows = Path(path).read_text().splitlines()
        if len(rows) < 3 or not rows[0].strip().isdigit() or len(rows) != int(rows[0]) + 2:
            raise ValueError("Provide one XYZ frame with count and comment lines")
        if "Lattice=" in rows[1] or "pbc=" in rows[1]:
            raise ValueError(
                "Supply the cell and PBC via Structure or the box and boundary settings for plain XYZ"
            )
        atoms = []
        for row in rows[2:]:
            element, x, y, z = row.split()
            atoms.append(Atom(element, np.array([x, y, z], float)))
        return cls(atoms)


@dataclass(frozen=True)
class Basis:
    method: str
    basis: str
    potentials: dict[str, str] = field(default_factory=dict)
