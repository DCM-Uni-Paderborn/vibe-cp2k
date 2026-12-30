"""Additional experiment forms. Keep host and engine imports lazy."""

from importlib import import_module

from .fields import SOLVERS

XYZ = ("xyz", "Structure · XYZ", "file", "@job/structure.xyz")
BOX = ("box", "Cell · 3 lengths or 9 entries in Å", "text", "")
QVF = ("qvf", "Wavefunction · QVF", "file", "")
AO = ("ao", "CP2K ao.dat or AO matrix NPZ · optional", "file", "")
GRID = ("grid", "Grid points per axis", "number", 48)

ACTIVE = [
    ("solver", "Socket client", list(SOLVERS), "PySCF FCI"),
    ("indices", "Candidate orbitals", "text", "1 2"),
    ("electrons", "Active electrons", "number", 2),
]
TRAIN = [
    (
        "family",
        "Potential family",
        ["MACE", "Radial ridge", "NequIP", "Allegro", "DeepMD"],
        "MACE",
    ),
    ("epochs", "Epochs", "number", 10),
    ("channels", "Hidden or radial channels", "number", 32),
    ("device", "Device", ["cpu", "cuda"], "cpu"),
    ("foundation", "Trusted foundation model · optional", "file", ""),
]
PACKET = [
    ("path", "FCI roots or Hamiltonians · NPZ", "file", ""),
    ("initial", "Initial amplitudes · space-separated, e.g. 1 0", "text", "1 0"),
    ("dt", "Time step · fs", "number", 0.05),
    ("steps", "Steps for a static spectrum", "number", 100),
]
PROTOCOLS = {
    "wavepacket": {
        "Electronic dynamics": PACKET,
        "Exciton dynamics": [
            ("path", "Signed CP2K output or exciton NPZ", "file", ""),
            *PACKET[1:],
        ],
        "Landauer transport": [
            ("path", "CP2K transmission · .trans", "file", ""),
            ("bias", "Symmetric biases · V", "text", "-0.1 0 0.1"),
            ("mu", "Fermi energy on file grid · eV", "number", 0.0),
            ("temperature", "Temperature · K", "number", 300.0),
        ],
    },
    "convergence": {
        "Joint convergence": [
            XYZ,
            BOX,
            (
                "targets",
                "Maximum changes · Energy in Ha, Forces in Ha/bohr, Stress in bar, Gap in eV",
                "area",
                '{"Energy":1e-5,"Forces":1e-4}',
            ),
            ("stable", "Successive passing intervals", "number", 2),
            ("budget", "Maximum levels", "number", 4),
            (
                "levels",
                "Numerical settings per level · JSON array or blank for automatic",
                "area",
                "",
            ),
        ],
    },
    "advice": {
        "Automatic calculation": [
            XYZ,
            BOX,
            (
                "periodic",
                "Boundary conditions",
                ["NONE", "XYZ", "XY", "X", "YZ", "XZ", "Y", "Z"],
                "NONE",
            ),
            ("intent", "Physics", ["Valence", "All electron"], "Valence"),
            ("quality", "Initial resolution", ["Fast", "Balanced", "Tight"], "Balanced"),
            ("system", "Electronic character", ["Insulator", "Metal"], "Insulator"),
            ("spacing", "Initial reciprocal spacing · Å⁻¹", "number", 0.30),
            ("observable", "Converge", ["Energy", "Forces"], "Energy"),
            ("budget", "Maximum evaluations per scan", "number", 4),
            ("tolerance", "Max change · Ha or Ha/bohr", "number", 1.0e-5),
        ],
        "Input advisor": [
            XYZ,
            BOX,
            (
                "periodic",
                "Boundary conditions",
                ["NONE", "XYZ", "XY", "X", "YZ", "XZ", "Y", "Z"],
                "NONE",
            ),
            (
                "intent",
                "Physics",
                [
                    "Valence",
                    "All electron",
                    "Screening",
                    "Classical",
                    "Local reaction",
                    "Trained potential",
                    "Plane waves",
                    "Silicon dynamics",
                ],
                "Valence",
            ),
            (
                "model_choice",
                "Model override",
                [
                    "Automatic",
                    "GPW",
                    "GAPW",
                    "DFTB",
                    "PM6",
                    "GFN1-xTB · native",
                    "GFN2-xTB",
                    "FIST",
                    "QMMM",
                    "SIRIUS",
                    "EIP",
                    "MACE",
                    "DeepMD",
                    "NequIP",
                    "Allegro",
                ],
                "Automatic",
            ),
            (
                "task",
                "Task",
                ["ENERGY_FORCE", "ENERGY", "GEO_OPT", "CELL_OPT", "MD"],
                "ENERGY_FORCE",
            ),
            ("qm_atoms", "Reviewed one-based QM atoms", "text", ""),
            ("psf_path", "CHARMM topology", "file", ""),
            ("prm_path", "CHARMM parameters", "file", ""),
            ("amber_path", "AMBER topology", "file", ""),
            ("trained_model", "Trusted model", "file", ""),
            ("quality", "Starting point", ["Fast", "Balanced", "Tight"], "Balanced"),
            ("system", "Electronic character", ["Insulator", "Metal"], "Insulator"),
            ("spacing", "Maximum reciprocal spacing · Å⁻¹", "number", 0.30),
            ("cores", "Available CPU cores", "number", 4),
        ],
    },
    "comparison": {
        "Compare engines": [
            XYZ,
            (
                "engines",
                "Single points",
                ["CP2K and vibe-qc", "CP2K and ORCA", "All three", "Prepare inputs"],
                "CP2K and vibe-qc",
            ),
            ("functional", "Common molecular model", ["PBE", "BLYP", "PBE0", "B3LYP", "HF"], "PBE"),
            ("basis", "vibe-qc and ORCA basis", "text", "def2-SVP"),
            ("cp_basis", "CP2K basis · Match or explicit basis", "text", "Match"),
            ("orca", "Existing ORCA output with JSON and engrad · optional", "file", ""),
            GRID,
        ],
        "Compare orbitals": [QVF, ("other", "Reference wavefunction · QVF", "file", ""), GRID],
    },
    "wannier": {
        "Wannier interpolation": [
            QVF,
            ("spin", "Spin channel · one-based", "number", 1),
            ("bands", "Lowest bands in outer space", "number", 3),
            ("wann", "Wannier functions", "number", 1),
            ("frozen", "Inner window in eV · optional min max", "text", ""),
            ("trial", "Trial AO indices · blank for pivoted QR", "text", ""),
            ("iterations", "Iterations", "number", 150),
            ("path_k", "Fractional k path", "area", "0 0 0\n0.5 0 0"),
            ("points", "Intervals per segment", "number", 20),
        ]
    },
    "solid": {
        "Phonons": [
            XYZ,
            BOX,
            ("repeat", "Supercell repeats", "text", "1 1 1"),
            ("displacement", "Displacement · Å", "number", 0.01),
            ("path_q", "Fractional q vertices", "area", "0 0 0\n0.5 0 0\n0.5 0.5 0\n0 0 0"),
            ("points", "Points per segment", "number", 10),
            ("dos", "DOS mesh per axis", "number", 6),
            (
                "coupling",
                "Electron–phonon coupling",
                ["Off", "Band derivatives", "Projected matrices", "Commensurate k + q"],
                "Off",
            ),
        ],
        "Fermi surface": [
            QVF,
            ("mu", "Fermi energy · eV", "number", 0),
            ("spin", "Spin channel · one-based", "number", 1),
        ],
        "Berry flux": [
            QVF,
            ("bands", "Isolated lowest bands", "number", 1),
            ("spin", "Spin channel · one-based", "number", 1),
            ("axes", "Reciprocal plane", ["xy", "yz", "zx"], "xy"),
            ("plane", "Plane index · one-based", "number", 1),
            ("time_reversal", "Wilson loops", ["Spectrum", "Z2"], "Spectrum"),
        ],
        "Defects and slabs": [
            XYZ,
            BOX,
            (
                "operation",
                "Build",
                ["Vacancy", "Substitution", "Interstitial", "Surface"],
                "Vacancy",
            ),
            ("repeat", "Repeats", "text", "1 1 1"),
            ("site", "Atom · one-based", "number", 1),
            ("element", "Added species", "text", "H"),
            ("position", "Fractional site", "text", "0.5 0.5 0.5"),
            ("hkl", "Miller indices", "text", "1 0 0"),
            ("layers", "Layers", "number", 4),
            ("vacuum", "Vacuum per side · Å", "number", 10),
        ],
    },
    "learning_md": {
        "Learning dynamics": [
            XYZ,
            BOX,
            ("model_a", "Trusted first model · optional", "file", ""),
            ("model_b", "Trusted second model · optional", "file", ""),
            ("base", "Initial training data · extxyz", "file", ""),
            ("validation", "Independent validation · extxyz", "file", ""),
            ("steps", "MD steps", "number", 10),
            ("dt", "Time step · fs", "number", 0.1),
            ("temperature", "Initial temperature · K", "number", 300),
            ("seed", "Seed", "number", 17),
            ("batch", "DFT labels per update", "number", 5),
            ("threshold", "Maximum force disagreement · eV/Å", "number", 0.15),
            ("max_e", "Validation energy RMSE · eV/atom", "number", 0.01),
            ("max_f", "Validation force RMSE · eV/Å", "number", 0.10),
            *TRAIN[:-1],
        ]
    },
    "learning": {
        "CP2K training data": [
            ("path", "XYZ training frames", "file", ""),
            BOX,
            ("stride", "Frame stride", "number", 1),
        ],
        "MACE training": [("path", "Training data · extxyz", "file", ""), *TRAIN[1:]],
        "Potential training": [("path", "Training data · extxyz", "file", ""), *TRAIN],
        "Active learning": [
            ("path", "Candidate XYZ frames", "file", ""),
            BOX,
            ("model_a", "Trusted model 1", "file", ""),
            ("model_b", "Trusted model 2", "file", ""),
            ("threshold", "Maximum force disagreement · eV/Å", "number", 0.15),
            ("retrain", "Refit after DFT labelling", ["No", "Yes"], "No"),
            ("base", "Existing labels for refit · extxyz", "file", ""),
            *TRAIN,
        ],
    },
    "collective": {
        "PLUMED replay": [
            BOX,
            ("path", "XYZ trajectory in Å", "file", ""),
            (
                "script",
                "PLUMED actions",
                "area",
                "d: DISTANCE ATOMS=1,2 NOPBC\nPRINT ARG=d STRIDE=1 FILE=COLVAR",
            ),
            ("dt", "Time step · fs", "number", 0.5),
        ],
        "PLUMED": [
            XYZ,
            BOX,
            ("steps", "MD steps", "number", 10),
            (
                "script",
                "PLUMED actions",
                "area",
                "d: DISTANCE ATOMS=1,2\nPRINT ARG=d STRIDE=1 FILE=COLVAR",
            ),
            ("action", "Launch", ["Prepare", "Run"], "Prepare"),
        ],
        "Reaction network": [
            ("path", "XYZ frames", "file", ""),
            BOX,
            ("form", "Formation · covalent radii factor", "number", 1.15),
            ("break", "Cleavage · covalent radii factor", "number", 1.35),
            ("persistence", "Persistence · frames", "number", 2),
        ],
        "Free energy surface": [
            ("path", "COLVAR or numerical table", "file", ""),
            ("columns", "Two CV columns · one-based", "text", "2 3"),
            ("weight", "Log weight column · zero for unbiased", "number", 0),
            ("bins", "Bins per CV", "number", 40),
            ("temperature", "Temperature · K", "number", 300),
        ],
    },
    "bloch_cas": {
        "Bloch CASCI": [
            QVF,
            ("pairs", "k:band pairs · one-based", "text", "1:4 1:5 2:4 2:5"),
            ("grid", "Odd FFT grid per axis", "number", 31),
            ("bloch_solver", "Complex solver", ["CASCI", "block2 DMRG"], "CASCI"),
            ("periodic_bond", "Bond dimension", "number", 128),
            ("sweeps", "Sweeps", "number", 10),
        ],
    },
    "correlated": {
        "Dynamic active space": [
            ("path", "XYZ frames", "file", ""),
            BOX,
            *ACTIVE,
            ("threshold", "Natural occupation threshold", "number", 0.01),
            ("retain", "Retention threshold", "number", 0.005),
        ],
        "Periodic CASCI": [
            XYZ,
            BOX,
            ("basis", "PySCF crystal basis", "text", "gth-szv"),
            ("potential", "Pseudopotential", "text", "gth-pade"),
            ("orbitals", "Orbitals", "number", 2),
            ("electrons", "Electrons", "number", 2),
            ("mesh", "FFT points per direction", "number", 31),
            ("cas_kmesh", "Uniform k mesh · active counts for folded supercell", "text", "1 1 1"),
            (
                "periodic_solver",
                "Folded active-space solver",
                ["PySCF FCI", "vibe-qc FCI", "block2 DMRG"],
                "PySCF FCI",
            ),
            ("periodic_bond", "DMRG bond dimension", "number", 128),
        ],
    },
    "populations": {
        "Löwdin": [QVF],
        "Bond populations": [
            QVF,
            AO,
            ("pair", "Atom indices · one-based", "text", "1 2"),
            ("sigma", "Gaussian standard deviation · eV", "number", 0.15),
        ],
        "Bader": [
            QVF,
            GRID,
            ("radius", "Maximum nuclear assignment distance · Å", "number", 0.6),
            ("refine", "Grid doublings", "number", 0),
            ("tol", "Target change · electrons", "number", 0.005),
        ],
        "Electronic currents": [
            QVF,
            GRID,
            AO,
            ("vector", "Uniform A/c in atomic units · optional", "text", ""),
        ],
        "Density difference": [QVF, ("other", "Reference wavefunction · QVF", "file", ""), GRID],
    },
}
FORMS = {k: v for group in PROTOCOLS.values() for k, v in group.items()}


def run(mode, *args):
    name = next(name for name, group in PROTOCOLS.items() if mode in group)
    return import_module("." + name, __package__).run(mode, *args)
