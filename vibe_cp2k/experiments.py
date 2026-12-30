"""Structured scientific workflows. Both desktop and CLI use the same parameters."""

import json
from pathlib import Path

from . import research

XYZ = ("xyz", "Structure · XYZ", "file", "@job/structure.xyz")
BOX = ("box", "Cell · 3 lengths or 9 entries in Å", "text", "")
VARIATIONAL = [
    ("cas_charges", "Point charges · x y z (Å) and q (e) per row", "area", ""),
    ("cas_solver", "Variational solver", ["FCI", "block2 DMRG"], "FCI"),
    ("cas_basis", "PySCF molecular basis", "text", "cc-pVDZ"),
    ("bond_dimension", "DMRG bond dimension", "number", 128),
    ("sweeps", "DMRG sweeps", "number", 16),
]
FORMS = {
    "Molecular CASSCF": [XYZ, *research.ACTIVE[1:], *VARIATIONAL],
    "Automatic convergence": [
        XYZ,
        BOX,
        ("axis", "Scan", ["cutoff", "rel_cutoff", "kmesh", "eps", "quadrature"], "cutoff"),
        ("values", "Ordered settings · one per line", "area", "200\n300\n400\n500"),
        ("observable", "Converge", ["Energy", "Forces", "Stress", "Gap"], "Energy"),
        ("tolerance", "Max. change · Ha, Ha/bohr, bar or eV", "number", 1e-5),
        ("extend", "Additional settings if unconverged", "number", 0),
        ("stable", "Consecutive changes below tolerance", "number", 2),
    ],
    "Adaptive umbrella": [
        XYZ,
        BOX,
        ("pair", "Distance atoms · one-based", "text", "1 2"),
        ("centers", "Ordered targets · bohr", "text", "1.3 1.5"),
        ("spring", "Restraint K · Ha/bohr²", "number", 0.01),
        ("steps", "Steps per window", "number", 100),
        ("discard", "Initial steps to discard", "number", 10),
        ("temperature", "Temperature · K", "number", 300),
        ("overlap", "Minimum adjacent overlap", "number", 0.1),
        ("extra", "Maximum inserted windows", "number", 2),
        ("bins", "Histogram bins", "number", 30),
    ],
    "Transition state": [
        ("path", "Optional CP2K image path XYZ with energies · highest interior image", "file", ""),
        XYZ,
        BOX,
        ("steps", "Dimer iterations", "number", 5),
        ("rotation", "Rotation iterations", "number", 3),
        ("dr", "Dimer separation · bohr", "number", 0.001),
        ("direction", "Orientation · three components per atom, optional", "area", ""),
        ("check", "Verify curvature", ["Skip", "Vibrational analysis"], "Skip"),
    ],
    "Statistical uncertainty": [
        ("file", "Scalar time series", "file", ""),
        ("column", "Column · one-based", "number", 1),
        ("skip", "Skip rows", "number", 0),
        ("block", "Block length · 0 for automatic", "number", 0),
        ("samples", "Bootstrap samples", "number", 500),
        ("seed", "Seed", "number", 32),
    ],
    "Periodic correlation": [
        XYZ,
        BOX,
        ("theory", "Post-HF model", ["G0W0", "RI-RPA", "RI-MP2"], "G0W0"),
        ("mesh", "RPA or screening mesh · Γ reference for GW", "text", "3 3 3"),
        ("sigma_mesh", "Self-energy mesh", "text", "2 2 2"),
        ("poles", "Quadrature points", "number", 8),
        ("aux_basis", "RI auxiliary basis (GW and MP2)", "text", "RI_DZVP-GTH"),
        ("occ", "Occupied levels", "number", 1),
        ("virt", "Empty levels", "number", 1),
        ("cut", "Exchange truncation · Å (MP2)", "number", 2),
    ],
    "Excitons": [
        XYZ,
        BOX,
        ("model", "BSE", ["Full", "TDA"], "Full"),
        ("states", "States", "number", 5),
        ("vectors", "Signed BSE archive · response build", ["Off", "On"], "Off"),
        ("poles", "Quadrature points", "number", 32),
        ("nto", "Natural transition orbitals", ["Weights", "Cubes", "Off"], "Weights"),
    ],
    "XAS": [
        XYZ,
        BOX,
        ("site", "Core atom · index", "number", 1),
        ("sites", "Multiple core atoms · space-separated, overrides single site", "text", ""),
        ("shell", "Shell", ["1s", "2s", "2p"], "1s"),
        ("states", "Core states", "number", 6),
        ("basis_ae", "All-electron basis", "text", "3-21G*"),
    ],
    "RIXS": [
        XYZ,
        BOX,
        ("site", "Core atom · index", "number", 1),
        ("sites", "Multiple core atoms · space-separated, overrides single site", "text", ""),
        ("shell", "Shell", ["1s", "2s", "2p"], "1s"),
        ("states", "Core states", "number", 6),
        ("valence", "Valence states", "number", 2),
        ("halfwidth", "Core half-width · eV", "number", 0.15),
        ("incoming", "Incident linear polarization · x y z, blank for average", "text", ""),
        ("outgoing", "Detected linear polarization · x y z, blank for average", "text", ""),
        ("basis_ae", "All-electron basis", "text", "3-21G*"),
    ],
    "Raman": [
        XYZ,
        BOX,
        ("width", "Raman Lorentzian FWHM · cm⁻¹", "number", 10),
        ("dx", "Displacement · bohr", "number", 0.001),
        ("eps_lr", "Response threshold", "number", 1.0e-6),
    ],
    "Nonlinear optics": [
        XYZ,
        BOX,
        ("order", "Susceptibility order", "number", 2),
        ("elements", "Tensor components · blank for all", "text", ""),
        ("mesh", "Mesh", "text", "1 1 1"),
        ("omega", "Photon energy in eV · value or start stop step", "text", "1.0"),
    ],
    "Kubo": [
        XYZ,
        BOX,
        ("temperature", "Temperature · K", "number", 300),
        ("dissipation", "Broadening · K", "number", 300),
        ("window", "Chemical potential range · Ha", "text", "-0.35 -0.25"),
        ("points", "Chemical potentials", "number", 5),
    ],
    "NEGF bias sweep": [
        XYZ,
        BOX,
        (
            "transport_layers",
            "Seven ordered atom groups · JSON or blank for automatic Z contacts",
            "area",
            "",
        ),
        ("layer_size", "Automatic atoms per repeated layer · 0 for equal sevenths", "number", 0),
        ("biases", "Bias voltages · V", "text", "-0.1 0 0.1"),
    ],
    "CDFT": [
        XYZ,
        BOX,
        ("atoms", "Constrained atoms", "text", "1"),
        ("coeff", "Weights per atom", "text", ""),
        ("constraint", "Observable", ["CHARGE", "MAGNETIZATION"], "CHARGE"),
        ("target", "Target", "number", 0),
        ("strength", "Initial multiplier · Ha", "number", 0.0),
        ("cycles", "Constraint iterations", "number", 12),
    ],
    "ALMO": [
        XYZ,
        BOX,
        ("fragments", "Fragment sizes in coordinate order · e.g. 3 3", "text", ""),
        ("delocalize", "Delocalization", ["XALMO_X", "XALMO_SCF", "XALMO_1DIAG"], "XALMO_X"),
        ("radius", "Cutoff factor", "number", 1.4),
    ],
    "Wannier": [
        XYZ,
        BOX,
        ("algorithm", "Localization", ["CRAZY", "JACOBI"], "CRAZY"),
        ("output", "Localized orbitals", ["Centers", "Spreads and cubes"], "Centers"),
    ],
    "Hirshfeld": [XYZ, BOX],
    "SCCS": [
        XYZ,
        BOX,
        ("epsilon", "Relative permittivity", "number", 78.36),
        ("mixing", "Solvent mixing", "number", 0.6),
    ],
    "RESP": [
        XYZ,
        BOX,
        ("equal", "Atoms of equal charge per row", "area", ""),
        ("stride", "Grid stride", "number", 2),
        ("rmin", "Inner radius scale", "number", 1),
        ("rmax", "Outer radius scale", "number", 2),
    ],
    "Frozen density embedding": [
        XYZ,
        BOX,
        ("fragment", "Active subsystem · XYZ in cell coordinates", "file", ""),
        ("solver", "PySCF solver", ["HF", "PBE"], "HF"),
        ("basis_a", "Subsystem basis", "text", "sto-3g"),
        ("charge_a", "Subsystem charge", "number", 0),
        ("spin_a", "Subsystem 2S", "number", 0),
        ("cycles", "Maximum density updates", "number", 6),
        ("mixing", "Subsystem mixing", "number", 1),
    ],
    "Ligand force field": [
        XYZ,
        ("sites", "Type charge ε Rmin/2 per atom · kcal/mol and Å", "area", ""),
        ("connect", "Bonds · i j, including metal and host links", "area", ""),
        ("stretch", "Two types K r₀ · CHARMM", "area", ""),
        ("bend", "Three types K θ₀ · CHARMM", "area", ""),
        ("torsion", "Four types K n δ · CHARMM", "area", ""),
        ("out_of_plane", "Improper indices · central site first", "area", ""),
        ("improper", "Four types K 0 ψ₀ · CHARMM", "area", ""),
        ("check", "Compare reference forces", ["FIST only", "Quickstep"], "FIST only"),
    ],
    "Coupled dynamics": [
        XYZ,
        BOX,
        (
            "driver",
            "Interaction",
            [
                "Adaptive QM/MM",
                "Active space",
                "Molecular CASSCF",
                "EMBED",
                "Subtractive embedding",
                "MiMiC",
                "Dynamic MIXED",
                "CP2K energy and forces",
            ],
            "Adaptive QM/MM",
        ),
        ("steps", "Integration steps", "number", 1),
        ("dt", "Time step · fs", "number", 0.1),
        ("constraints", "Fixed distances · i j length in Å per row", "area", ""),
        (
            "mix_models",
            "MIXED models · JSON array in priority order",
            "area",
            '[{"settings":{"xc":"PBE"},"switch":[1,2,1.0,2.0]},{"settings":{"xc":"BLYP"}}]',
        ),
        ("smooth_distance", "Group soft minimum · Å (0 for nearest pair)", "number", 0.0),
        ("qm_spins", "Adaptive QM atom lists to multiplicities · JSON map", "area", "{}"),
        (
            "cell_driver",
            "Cell relaxation · weak coupling",
            ["Fixed or prescribed", "Isotropic", "Anisotropic"],
            "Fixed or prescribed",
        ),
        ("target_GPa", "External pressure · GPa", "number", 0.0001),
        ("compressibility", "Compressibility · 1/GPa", "number", 0.01),
        ("cell_tau", "Relaxation time · fs", "number", 500),
        ("strain", "Strain for stress derivative", "number", 0.0005),
        ("cells", "Prescribed cells · 3 lengths or 9 entries per step in Å", "area", ""),
        ("velocities", "Initial velocities · Å/fs per atom, blank for zero", "area", ""),
        ("qm_atoms", "Permanent QM atoms / MiMiC QM selection", "text", ""),
        (
            "water",
            "Exchange groups",
            ["Manual groups", "Automatic water groups", "Automatic molecules"],
            "Manual groups",
        ),
        ("fixed_mm", "Permanent MM atoms · freeze containing molecules", "text", ""),
        ("psf_path", "CHARMM PSF", "file", ""),
        ("prm_path", "CHARMM parameters", "file", ""),
        ("amber_path", "AMBER topology, PDB or SDF", "file", ""),
        ("ligand_path", "Additional ligand · SDF", "file", ""),
        ("alignment", "QM/MM reference energy", ["Manual", "Initial geometry"], "Manual"),
        ("qm_groups", "Adaptive groups · charge and atoms per row", "area", ""),
        ("offsets", "QM minus MM reference · Ha per adaptive group", "text", ""),
        ("partition_cutoff", "Adaptive weight cutoff · 0 keeps all", "number", 0.0),
        ("cluster_xc", "Subtractive cluster functional", ["PBE", "BLYP", "PBE0", "B3LYP"], "BLYP"),
        ("qm_enter", "Inner radius · Å", "number", 3),
        ("qm_leave", "Outer radius · Å", "number", 4),
        ("embed_indices", "EMBED fragment index lists", "text", ""),
        ("embed_multiplicities", "EMBED fragment multiplicities", "text", ""),
        ("mimic", "MiMiC partner directory", "file", ""),
        ("qm_box", "MiMiC QM box · Å", "text", ""),
        *research.ACTIVE,
        *VARIATIONAL,
        (
            "gradient",
            "Forces · analytical EMBED uses projected GPW DFET",
            ["Central differences", "Analytical"],
            "Central differences",
        ),
        (
            "embedding_modes",
            "DFET Fourier modes · h k l phase in radians",
            "area",
            "1 0 0 0\n1 0 0 1.5707963267948966\n0 1 0 0\n0 1 0 1.5707963267948966\n0 0 1 0\n0 0 1 1.5707963267948966",
        ),
        ("embedding_penalty", "DFET quadratic penalty · 1/Ha", "number", 0.1),
        ("delta", "EMBED or active-space central displacement · Å", "number", 0.005),
    ],
}


FORMS.update(research.FORMS)


def run(spec, dest, plan, charge, mult, *, prepared=False):
    from .core import Structure

    source = Path(spec).absolute()
    config = json.loads(source.read_text())
    mode = config["protocol"]
    if mode not in FORMS:
        raise ValueError("Select an available experiment")
    values = {k: v for k, _, _, v in FORMS[mode]}
    for k, v in config.get("values", {}).items():
        if k not in values:
            raise ValueError(f"Unknown option {k}")
        values[k] = v
    optional_files = {
        "Input advisor": {"psf_path", "prm_path", "amber_path", "trained_model"},
        "Learning dynamics": {"model_a", "model_b"},
        "Bond populations": {"ao"},
        "Electronic currents": {"ao"},
    }
    for k, _, kind, _ in FORMS[mode]:
        if mode in research.FORMS and isinstance(kind, list) and values[k] not in kind:
            raise ValueError(f"Unknown option for {k}")
        if (
            mode in research.FORMS
            and kind == "file"
            and not values[k]
            and k not in optional_files.get(mode, ())
            and k not in ("foundation", "base", "orca")
        ):
            raise ValueError(f"Choose an input file for {k}")
        if kind == "file" and values[k]:
            values[k] = (source.parent / values[k]).expanduser().resolve(strict=True)
    opts = dict(config.get("settings", {}))
    if values.get("box"):
        opts["box"] = values["box"]
    xyz = Structure.from_xyz(values["xyz"]) if "xyz" in values else None
    target = Path(dest).absolute()
    target.mkdir(exist_ok=prepared)
    if mode in research.FORMS:
        result = research.run(mode, xyz, values, opts, target, plan, charge, mult)
    elif mode == "Molecular CASSCF":
        from .orbital_relaxation import run as calculate

        opts = opts | {"boundary": "NONE"}
        result = calculate(
            [a.symbol for a in xyz.atoms],
            [a.position for a in xyz.atoms],
            values,
            target,
            charge,
            mult,
        )
    elif mode == "Ligand force field":
        from .complexes import run as calculate

        opts = opts | {"boundary": "NONE"}
        result = calculate(xyz, values, opts, target, plan, charge, mult)
    elif mode == "Coupled dynamics":
        from .coupled import simulate

        result = simulate(xyz, values, opts, target, plan, charge, mult)
    elif mode in [
        "Hirshfeld",
        "CDFT",
        "ALMO",
        "Wannier",
        "SCCS",
        "RESP",
        "Frozen density embedding",
    ]:
        from .electronic import run as execute

        result = execute(mode, xyz, values, opts, target, plan, charge, mult)
    elif mode in ["XAS", "RIXS", "Raman", "Nonlinear optics", "Kubo", "NEGF bias sweep"]:
        from .optics import run as execute

        result = execute(mode, xyz, values, opts, target, plan, charge, mult)
    elif mode in ["Periodic correlation", "Excitons"]:
        from .post import run as execute

        result = execute(mode, xyz, values, opts, target, plan, charge, mult)
    elif mode in [
        "Automatic convergence",
        "Transition state",
        "Statistical uncertainty",
        "Adaptive umbrella",
    ]:
        from .automation import run as execute

        result = execute(mode, xyz, values, opts, target, plan, charge, mult)
    else:
        raise ValueError("Missing implementation")
    (target / "results.json").write_text(json.dumps(result, allow_nan=False, indent=2))
    if mode not in ("Coupled dynamics", "Learning dynamics"):
        from .workflow_results import publish

        if mode == "Compare engines":
            opts = {"boundary": "NONE"}
        if values.get("qvf"):
            from .core import Atom
            from .populations import States

            origin = States(values["qvf"]).st
            xyz = Structure(
                [Atom(a.symbol, a.position) for a in origin.atoms],
                tuple(origin.pbc),
                origin.lattice_vectors,
            )
            opts = {"boundary": "Structure"}
        publish(target, mode, result, source.read_bytes(), xyz, opts, charge, mult)
    return result
