"""One form description consumed by the Trame viewer and TypeScript sketcher."""

from .gpu import LAYOUTS


def field(key, label, default="", options=(), kind="text", **when):
    return {
        "key": key,
        "label": label,
        "default": default,
        "options": list(options),
        "kind": "select" if options else kind,
        "when": {k: v.split("|") for k, v in when.items()},
    }


QM = "Quickstep|QMMM"
MM = "FIST|QMMM"
RUNS = ("ENERGY", "ENERGY_FORCE", "GEO_OPT", "CELL_OPT", "MD", "PINT", "VIBRATIONAL_ANALYSIS")
RUN_ALIASES = {
    "MOLECULAR_DYNAMICS": "MD",
    "GEOMETRY_OPTIMIZATION": "GEO_OPT",
    "NORMAL_MODES": "VIBRATIONAL_ANALYSIS",
    "WAVEFUNCTION_OPTIMIZATION": "ENERGY",
    "WFN_OPT": "ENERGY",
    "RTP": "RT_PROPAGATION",
    "LINEAR_RESPONSE": "LR",
    "MONTECARLO": "MC",
}
WAVEFUNCTIONS = ("Off", "Occupied", "Occupied + 3 virtual", "All available")
OUTPUTS = (
    "None",
    "PDOS",
    "Density",
    "PDOS + density",
    "ELF",
    "Hartree",
    "Density + ELF + Hartree",
    "PDOS + density + ELF + Hartree",
)
GTH = ("GPW", "GAPW · GTH", "GAPW_XC", "LRIGPW", "RIGPW", "OFGPW")
GRID = (*GTH, "GAPW")
NDDO = ("MNDO", "MNDOD", "AM1", "PM3", "PM6", "PM6-FM", "PDG", "RM1", "PNNL")
XTB = ("GFN1-xTB", "GFN2-xTB", "IPEA1-xTB", "GFN0-xTB · native", "GFN1-xTB · native")
MODELS = ("GPW", "GAPW", *GTH[1:], *NDDO, "DFTB", *XTB)
DIRECT = QM + "|FIST|EIP|NNP"
GRIDS = "|".join(GRID)
OT = ("AUTO", "FULL_ALL", "FULL_SINGLE_INVERSE", "FULL_KINETIC", "FULL_S_INVERSE", "NONE")
GAMMA = {
    "method": "Quickstep",
    "electronic": "GPW",
    "run": "ENERGY",
    "kmesh": "",
    "scf": "Auto|Diagonalization",
}
ADMM = {"method": "Quickstep", "electronic": "GPW|GAPW · GTH", "xc": "PBE0|B3LYP", "kmesh": ""}
POST = dict(**GAMMA, correlation="RI-MP2|RI-RPA|G0W0")
MD = {"method": "Quickstep|FIST|QMMM|NNP", "run": "MD"}
RTP = {"method": "Quickstep", "electronic": "GPW", "run": "RT_PROPAGATION"}
BAND = {"method": "Quickstep|FIST|QMMM|NNP", "run": "BAND"}
SOLVERS = ("vibe-qc CASCI", "vibe-qc FCI", "vibe-qc SCI", "vibe-qc CISD", "Qiskit VQE", "PySCF FCI")
AUTO_CI = "Automatic exact CI"
ACTIVE_CHOICES = (*SOLVERS, AUTO_CI)
CASCI = {
    "method": "Quickstep",
    "run": "ENERGY",
    "electronic": "GAPW|GPW",
    "scf": "Auto|Diagonalization",
    "kmesh": "",
    "correlation": "None",
    "tddft": "Off",
}
FIELDS = [
    field("method", "FORCE_EVAL / METHOD", "Quickstep", ("Quickstep", "FIST", "QMMM", "Template")),
    field("run", "GLOBAL / RUN_TYPE", "ENERGY", RUNS, method=DIRECT),
    field(
        "gpu_layout",
        "CUDA devices per node",
        "Automatic",
        ("Automatic", *LAYOUTS),
    ),
    field(
        "atom_types",
        "Linked atom labels · element=kind in structure order",
        kind="area",
        method="Template",
    ),
    field(
        "template",
        "Full CP2K input · insert {{COORD}} and {{CELL}} sections",
        kind="area",
        method="Template",
    ),
    field(
        "boundary",
        "Periodicity",
        "Structure",
        ("Structure", "NONE", "XYZ", "XY", "XZ", "YZ", "X", "Y", "Z"),
    ),
    field("box", "Cell override in Å · a b c or 9 row entries"),
    field(
        "eip",
        "EIP / EIP_MODEL · silicon",
        "STILLINGER_WEBER",
        ("STILLINGER_WEBER", "BAZANT", "EDIP", "LENOSKY", "TERSOFF"),
        method="EIP",
    ),
    field(
        "nnp",
        "NNP parameter set",
        "Bulk water · 8 models",
        (
            "Bulk water · 8 models",
            "Aqueous NaCl",
            "Protonated water cluster",
            "H₃O⁺–He interaction",
            "Custom NNP",
        ),
        method="NNP",
    ),
    field(
        "nnp_block",
        "Contents of &NNP including model weights",
        kind="area",
        method="NNP",
        nnp="Custom NNP",
    ),
    field(
        "driver", "Contents of &MOTION / &DRIVER · requires i-PI peer", kind="area", method="IPI"
    ),
    field(
        "multi",
        "Coupling section contents · add component FORCE_EVALs below",
        kind="area",
        method="MIXED|EMBED",
    ),
    field(
        "electronic",
        "DFT / QS / METHOD · electronic model",
        "GPW",
        (*MODELS, "Custom DFT"),
        method=QM,
    ),
    field(
        "auto_setup",
        "Automatic setup · use installed bases, matching valences and structure boundaries",
        "Manual",
        ("Manual", "Match model", "Choose GPW or all-electron GAPW"),
        method=QM,
        electronic="|".join(x for x in GRID if x != "OFGPW"),
    ),
    field(
        "xc",
        "XC functional",
        "PBE",
        (
            "PBE",
            "BLYP",
            "PADE",
            "LDA",
            "BP",
            "OLYP",
            "HCTH120",
            "PBE0",
            "B3LYP",
            "TPSS",
            "BEEFVDW",
            "Custom XC",
        ),
        method=QM,
        electronic=GRIDS,
    ),
    field(
        "of_functional",
        "Orbital-free XC · requires local pseudopotentials",
        "Custom",
        ("Custom", "TF + Dirac exchange"),
        method="Quickstep",
        electronic="OFGPW",
        xc="Custom XC",
    ),
    field(
        "xc_block",
        "Contents of &XC · include &XC_FUNCTIONAL",
        kind="area",
        method=QM,
        electronic=GRIDS,
        xc="Custom XC",
    ),
    field(
        "dispersion",
        "Dispersion",
        "None",
        ("None", "DFTD3", "DFTD3(BJ)"),
        method=QM,
        electronic=GRIDS,
        xc="PBE|BLYP",
    ),
    field("basis_file", "Orbital basis file", "BASIS_MOLOPT", method=QM, electronic="|".join(GTH)),
    field(
        "basis",
        "Orbital basis",
        "DZVP-MOLOPT-SR-GTH",
        method=QM,
        electronic="|".join(x for x in GTH if x != "LRIGPW"),
    ),
    field("lri_orb", "Orbital basis · LRIGPW", "DZVP-MOLOPT-GTH", method=QM, electronic="LRIGPW"),
    field(
        "pseudo_file", "Pseudopotential file", "GTH_POTENTIALS", method=QM, electronic="|".join(GTH)
    ),
    field(
        "pseudo_xc",
        "GTH reference XC",
        "Auto",
        ("Auto", "PBE", "BLYP", "PADE", "BP", "OLYP", "HCTH120", "Explicit"),
        method=QM,
        electronic="|".join(GTH),
    ),
    field("gth", "Potentials · JSON by element", "{}", method=QM, electronic="|".join(GTH)),
    field(
        "ae_file",
        "All-electron basis file · POTENTIAL ALL",
        "BASIS_SET",
        method=QM,
        electronic="GAPW",
    ),
    field("ae_basis", "All-electron orbital basis", "DZVP-ALL", method=QM, electronic="GAPW"),
    field(
        "basis_by_element",
        "Basis overrides · JSON by element",
        "{}",
        method=QM,
        electronic=GRIDS,
    ),
    field(
        "lri_basis_file",
        "LRI auxiliary file",
        "BASIS_LRIGPW_AUXMOLOPT",
        method=QM,
        electronic="LRIGPW",
    ),
    field("lri_basis", "LRI_AUX", "LRI-DZVP-MOLOPT-GTH-MEDIUM", method=QM, electronic="LRIGPW"),
    field("ri_basis_file", "RI auxiliary file", "BASIS_MOLOPT_UZH", method=QM, electronic="RIGPW"),
    field("ri_basis", "RI_AUX", "TZV2P-MOLOPT-GGA-GTH", method=QM, electronic="RIGPW"),
    field(
        "aux_by_element",
        "Auxiliary basis overrides · JSON by element",
        "{}",
        method=QM,
        electronic="RIGPW|LRIGPW",
    ),
    field("cutoff", "Cutoff (Ry)", 400, kind="number", method=QM, electronic="|".join(GRID)),
    field(
        "rel_cutoff",
        "Relative cutoff (Ry)",
        40,
        kind="number",
        method=QM,
        electronic=GRIDS,
    ),
    field(
        "gapw_options",
        "Additional GPW or GAPW keywords inside &QS",
        kind="area",
        method=QM,
        electronic="GPW|GAPW|GAPW · GTH|GAPW_XC",
    ),
    field(
        "se_gradients",
        "SE analytical gradients",
        "T",
        ("T", "F"),
        method=QM,
        electronic="|".join(NDDO),
    ),
    field("se_extra", "Additional &SE contents", kind="area", method=QM, electronic="|".join(NDDO)),
    field(
        "scc",
        "DFTB parameter set",
        "SCC",
        ("SCC", "Non-SCC", "Custom SCC", "Custom non-SCC"),
        method=QM,
        electronic="DFTB",
    ),
    field(
        "sk_dir",
        "Slater–Koster directory · absolute path",
        method=QM,
        electronic="DFTB",
        scc="Custom SCC|Custom non-SCC",
    ),
    field(
        "sk_list",
        "Pair list filename",
        "scc_parameter",
        method=QM,
        electronic="DFTB",
        scc="Custom SCC|Custom non-SCC",
    ),
    field(
        "se_gmax",
        "Ewald GMAX · odd, XYZ only",
        25,
        kind="number",
        method=QM,
        electronic="|".join(NDDO),
    ),
    field(
        "spin",
        "Spin treatment",
        "Auto",
        ("Auto", "UKS", "RKS"),
        method=QM,
        electronic="|".join(MODELS),
    ),
    field(
        "poisson",
        "Poisson solver",
        "Auto",
        ("Auto", "PERIODIC", "ANALYTIC", "MT", "MULTIPOLE", "WAVELET", "IMPLICIT"),
        method=QM,
        electronic=GRIDS,
    ),
    field(
        "scf",
        "DFT / SCF solver",
        "Auto",
        ("Auto", "OT", "Diagonalization", "Smearing", "LS_SCF"),
        method=QM,
        electronic=GRIDS,
    ),
    field(
        "guess",
        "SCF guess",
        "Auto",
        (
            "Auto",
            "ATOMIC",
            "CORE",
            "RESTART",
            "RANDOM",
            "HISTORY_RESTART",
            "MOPAC",
            "EHT",
            "SPARSE",
        ),
        method=QM,
        electronic="|".join(MODELS),
        scf="Auto|OT|Diagonalization|Smearing",
    ),
    field(
        "wfn",
        "WFN restart file · absolute path",
        method=QM,
        electronic="|".join(MODELS),
        guess="RESTART|HISTORY_RESTART",
        scf="Auto|OT|Diagonalization|Smearing",
    ),
    field(
        "minimizer",
        "OT minimizer",
        "DIIS",
        ("DIIS", "CG", "SD", "BROYDEN", "LBFGS"),
        method=QM,
        electronic=GRIDS,
        scf="OT",
    ),
    field("preconditioner", "OT preconditioner", "AUTO", OT, method=QM, electronic=GRIDS, scf="OT"),
    field(
        "mixing",
        "Density mixing",
        "BROYDEN_MIXING",
        (
            "BROYDEN_MIXING",
            "PULAY_MIXING",
            "DIRECT_P_MIXING",
            "KERKER_MIXING",
            "MULTISECANT_MIXING",
            "MODIFIED_BROYDEN_MIXING",
            "NEW_PULAY_MIXING",
            "NONE",
        ),
        method=QM,
        electronic=GRIDS,
        scf="Diagonalization|Smearing",
    ),
    field(
        "smear",
        "Occupation scheme",
        "FERMI_DIRAC",
        ("FERMI_DIRAC", "GAUSSIAN", "METHFESSEL_PAXTON", "MARZARI_VANDERBILT"),
        method=QM,
        electronic=GRIDS,
        scf="Smearing",
    ),
    field(
        "etemp",
        "Electronic temperature (K)",
        300.0,
        kind="number",
        method=QM,
        electronic=GRIDS,
        scf="Smearing",
    ),
    field(
        "mos", "Additional orbitals", 4, kind="number", method=QM, electronic=GRIDS, scf="Smearing"
    ),
    field(
        "purify",
        "LS_SCF purification",
        "SIGN",
        ("SIGN", "TRS4", "TC2"),
        method=QM,
        electronic=GRIDS,
        scf="LS_SCF",
    ),
    field(
        "outer",
        "Outer SCF",
        "Off",
        ("Off", "On"),
        method=QM,
        electronic=GRIDS,
        scf="Auto|OT|Diagonalization|Smearing",
    ),
    field("eps", "SCF convergence", 1e-6, kind="number", method=QM, electronic="|".join(MODELS)),
    field(
        "max_scf", "Max. SCF iterations", 80, kind="number", method=QM, electronic="|".join(MODELS)
    ),
    field(
        "active",
        "Active-space solver · replaces XC with HF",
        "Off",
        ("Off", *ACTIVE_CHOICES),
        **CASCI,
    ),
    field(
        "as_electrons",
        "Active electrons (α + β)",
        2,
        kind="number",
        as_selection="Manual",
        active="|".join(ACTIVE_CHOICES),
        **CASCI,
    ),
    field(
        "as_selection",
        "Orbital selection",
        "Manual",
        ("Manual", "AVAS"),
        active="|".join(ACTIVE_CHOICES),
        **CASCI,
    ),
    field(
        "as_atoms",
        "AVAS atoms · 1-based",
        "1 2",
        as_selection="AVAS",
        active="|".join(ACTIVE_CHOICES),
        **CASCI,
    ),
    field(
        "as_shells",
        "AVAS STO-6G shells · shared or one per atom",
        "1s",
        as_selection="AVAS",
        active="|".join(ACTIVE_CHOICES),
        **CASCI,
    ),
    field(
        "as_threshold",
        "AVAS projection threshold",
        0.2,
        kind="number",
        as_selection="AVAS",
        active="|".join(ACTIVE_CHOICES),
        **CASCI,
    ),
    field("as_target", "SCI determinant target", 100, kind="number", active="vibe-qc SCI", **CASCI),
    field(
        "as_indices",
        "Active MO indices · 1-based · α | β for UKS, or one shared list",
        "1 2",
        as_selection="Manual",
        active="|".join(ACTIVE_CHOICES),
        **CASCI,
    ),
    field(
        "as_steps",
        "Max. embedding iterations",
        30,
        kind="number",
        active="|".join(ACTIVE_CHOICES),
        **CASCI,
    ),
    field("admm", "ADMM", "Off", ("Off", "On"), **ADMM),
    field("admm_file", "AUX_FIT file", "BASIS_ADMM", admm="On", **ADMM),
    field("admm_basis", "AUX_FIT basis", "cFIT3", admm="On", **ADMM),
    field("admm_types", "AUX_FIT overrides · JSON by element", admm="On", **ADMM),
    field(
        "hubbard",
        "DFT+U · element L U−J (eV) per line",
        kind="area",
        method="Quickstep",
        electronic="GPW|GAPW · GTH|GAPW",
    ),
    field(
        "u_method",
        "DFT+U populations",
        "MULLIKEN",
        ("MULLIKEN", "LOWDIN"),
        method="Quickstep",
        electronic="GPW|GAPW · GTH|GAPW",
    ),
    field(
        "correlation",
        "Molecular correlation · RI-MP2 uses HF in place of XC",
        "None",
        ("None", "RI-MP2", "RI-RPA", "G0W0"),
        **GAMMA,
    ),
    field(
        "mp2_scale", "Opposite and same spin factors · blank for 1 1", correlation="RI-MP2", **GAMMA
    ),
    field(
        "bse",
        "Bethe–Salpeter optical response",
        "Off",
        ("Off", "Singlet", "Triplet"),
        correlation="G0W0",
        **GAMMA,
    ),
    field(
        "bse_solver",
        "BSE diagonalization",
        "Full",
        ("Full", "TDA"),
        bse="Singlet|Triplet",
        correlation="G0W0",
        **GAMMA,
    ),
    field(
        "bse_count",
        "BSE states to print",
        20,
        kind="number",
        bse="Singlet|Triplet",
        correlation="G0W0",
        **GAMMA,
    ),
    field(
        "bse_window",
        "BSE occupied and empty windows (eV) · blank for all",
        bse="Singlet|Triplet",
        correlation="G0W0",
        **GAMMA,
    ),
    field("wfc_file", "RI_AUX file", "HFX_BASIS", **POST),
    field("wfc_aux", "RI_AUX basis", "RI_DZVP-GTH", **POST),
    field("wfc_types", "RI_AUX overrides · JSON by element", **POST),
    field("wfc_memory", "Correlation memory per rank (MiB)", 512, kind="number", **POST),
    field(
        "quadrature", "RPA quadrature points", 32, kind="number", correlation="RI-RPA|G0W0", **GAMMA
    ),
    field(
        "gw_iterations",
        "GW iterations · 1 for G₀W₀, >1 for evGW",
        1,
        kind="number",
        correlation="G0W0",
        **GAMMA,
    ),
    field("gw_occ", "Occupied states for G₀W₀", 2, kind="number", correlation="G0W0", **GAMMA),
    field("gw_virtual", "Virtual states for G₀W₀", 2, kind="number", correlation="G0W0", **GAMMA),
    field(
        "mom",
        "ΔSCF · maximum overlap · UKS",
        "Off",
        ("Off", "Reference", "Alpha", "Beta"),
        active="Off",
        tddft="Off",
        correlation="None",
        **GAMMA,
    ),
    field(
        "mom_from", "MOM · occupied orbital (1-based)", 1, kind="number", mom="Alpha|Beta", **GAMMA
    ),
    field("mom_to", "MOM · virtual orbital (1-based)", 2, kind="number", mom="Alpha|Beta", **GAMMA),
    field("tddft", "TDDFPT excitation spectrum", "Off", ("Off", "On"), correlation="None", **GAMMA),
    field(
        "nto_states",
        "NTO pairs and unrelaxed densities · state numbers or ranges (blank to skip)",
        "",
        tddft="On",
        correlation="None",
        **GAMMA,
    ),
    field("nstates", "Excited states", 3, kind="number", tddft="On", correlation="None", **GAMMA),
    field(
        "solvent",
        "Explicit solvent · periodic packing",
        "None",
        ("None", "Water"),
        method="Quickstep|QMMM|Template",
    ),
    field(
        "nwater",
        "Additional water molecules",
        1,
        kind="number",
        method="Quickstep|QMMM|Template",
        solvent="Water",
    ),
    field(
        "packing_seed",
        "Packing seed",
        1729,
        kind="number",
        method="Quickstep|QMMM|Template",
        solvent="Water",
    ),
    field(
        "min_contact",
        "Minimum contact (Å)",
        1.7,
        kind="number",
        method="Quickstep|QMMM|Template",
        solvent="Water",
    ),
    field(
        "bsse_groups",
        "Counterpoise fragments · atom lists as JSON",
        kind="area",
        method="Quickstep",
        run="BSSE",
    ),
    field(
        "bsse_states",
        "Fragment [charge, multiplicity] pairs · JSON, default neutral singlets",
        method="Quickstep",
        run="BSSE",
    ),
    field("sample_steps", "MC steps per run or TAMC cycle", 10, kind="number", run="MC|TAMC|TMC"),
    field("sample_temp", "Sampling temperature (K)", 300.0, kind="number", run="MC|TAMC|TMC"),
    field("sample_move", "Maximum translation (Å)", 0.1, kind="number", run="MC|TMC"),
    field(
        "sample_ensemble",
        "Traditional MC moves",
        "Hybrid MC",
        ("Hybrid MC", "Translation", "Translation and rotation"),
        run="MC",
    ),
    field(
        "sample_psf",
        "Single molecule PSF · absolute path",
        run="MC",
        sample_ensemble="Translation|Translation and rotation",
    ),
    field(
        "hmc_steps",
        "Hybrid MC steps per trial",
        2,
        kind="number",
        run="MC",
        sample_ensemble="Hybrid MC",
    ),
    field(
        "hmc_dt", "Hybrid MC step (fs)", 0.5, kind="number", run="MC", sample_ensemble="Hybrid MC"
    ),
    field("tamc_pair", "Accelerated distance · atom pair", "1 2", run="TAMC"),
    field("tamc_cycles", "Slow coordinate steps", 1, kind="number", run="TAMC"),
    field("tamc_temp", "Extended temperature (K)", 3000.0, kind="number", run="TAMC"),
    field("tamc_steps", "Hybrid MC trajectory length", 2, kind="number", run="TAMC"),
    field("tamc_dt", "Time step (fs)", 0.5, kind="number", run="TAMC"),
    field("tamc_params", "Mass, coupling and friction · CP2K units", "100 10 0.001", run="TAMC"),
    field("tmc_levels", "Tempering levels", 2, kind="number", run="TMC"),
    field("tmc_high", "Maximum temperature (K)", 600.0, kind="number", run="TMC"),
    field(
        "ehrenfest_steps", "Electronic and nuclear steps", 10, kind="number", run="EHRENFEST_DYN"
    ),
    field("ehrenfest_dt", "Time step (a.u.)", 0.25, kind="number", run="EHRENFEST_DYN"),
    field("ehrenfest_temp", "Nuclear temperature (K)", 300.0, kind="number", run="EHRENFEST_DYN"),
    field("ehrenfest_pulse", "Initial pulse", "Off", ("Off", "X", "Y", "Z"), run="EHRENFEST_DYN"),
    field(
        "ehrenfest_scale",
        "Pulse strength (a.u.)",
        0.001,
        kind="number",
        ehrenfest_pulse="X|Y|Z",
        run="EHRENFEST_DYN",
    ),
    field(
        "transport_layers",
        "Left cell ×2, screening, device, screening, right cell ×2 · 7 atom lists as JSON",
        kind="area",
        run="NEGF",
    ),
    field("transport_shift", "Initial Hartree potential shift (Ha)", "0", run="NEGF"),
    field("transport_bias", "Bias (V)", "0", run="NEGF"),
    field("transport_fermi", "Optional contact Fermi estimates (Ha) · L R", run="NEGF"),
    field("transport_window", "Energy range (eV) and number of points", "-5 5 101", run="NEGF"),
    field("transport_temp", "Lead temperature (K)", 300.0, kind="number", run="NEGF"),
    field("transport_ranks", "MPI ranks per energy point", 1, kind="number", run="NEGF"),
    field(
        "mimic_mode",
        "MiMiC coupling · start together with MCL server",
        "Isolated QM client",
        ("Isolated QM client", "CP2K + GROMACS"),
        run="MIMIC",
    ),
    field(
        "mimic_steps",
        "NVE steps · stage mimic.tpr and mimic.toml · ≥3 total ranks",
        1,
        kind="number",
        run="MIMIC",
        mimic_mode="CP2K + GROMACS",
    ),
    field(
        "mimic_dt",
        "MiMiC time step (fs) · fixed cell, no constraints",
        0.1,
        kind="number",
        run="MIMIC",
        mimic_mode="CP2K + GROMACS",
    ),
    field("kick", "Molecular delta pulse", "Off", ("Off", "X", "Y", "Z"), **RTP),
    field("kick_scale", "Pulse scale (a.u.)", 0.001, kind="number", kick="X|Y|Z", **RTP),
    field("rt_steps", "Propagation steps", 128, kind="number", kick="X|Y|Z", **RTP),
    field("rt_time", "Time step (a.u.)", 0.25, kind="number", kick="X|Y|Z", **RTP),
    field("neb", "NEB method", "CI-NEB", ("CI-NEB", "IT-NEB", "B-NEB"), **BAND),
    field("endpoint", "End structure · element x y z per line (Å)", kind="area", **BAND),
    field("images", "Images including endpoints", 5, kind="number", **BAND),
    field("spring", "Spring constant (a.u.)", 0.05, kind="number", **BAND),
    field("band_iterations", "NEB optimizer steps", 100, kind="number", **BAND),
    field("metadyn", "Metadynamics", "Off", ("Off", "Distance"), **MD),
    field("distance_atoms", "Distance CV · atom numbers", "1 2", metadyn="Distance", **MD),
    field("hill_height", "Hill height (hartree)", 0.0001, kind="number", metadyn="Distance", **MD),
    field("hill_steps", "Hill deposition interval", 20, kind="number", metadyn="Distance", **MD),
    field("hill_width", "Distance SCALE (bohr)", 0.2, kind="number", metadyn="Distance", **MD),
    field("pw_device", "SIRIUS processing unit", "CPU", ("CPU", "GPU"), method="SIRIUS"),
    field("pw", "SIRIUS PW_CUTOFF (bohr⁻¹)", 20.0, kind="number", method="SIRIUS"),
    field("gk", "GK_CUTOFF (bohr⁻¹)", 6.0, kind="number", method="SIRIUS"),
    field("sirius_grid", "SIRIUS k-point grid", "1 1 1", method="SIRIUS"),
    field(
        "sirius_results",
        "SIRIUS analysis",
        "Energy",
        ("Energy", "Bands, DOS and moments", "All bands and FFT grids"),
        method="SIRIUS",
        run="ENERGY|ENERGY_FORCE",
    ),
    field(
        "sirius_path",
        "Optional mesh path · label kx ky kz per line, fractional",
        kind="area",
        method="SIRIUS",
        sirius_results="Bands, DOS and moments|All bands and FFT grids",
        run="ENERGY|ENERGY_FORCE",
    ),
    field(
        "sirius_bin",
        "DOS bin width (eV)",
        0.05,
        kind="number",
        method="SIRIUS",
        sirius_results="Bands, DOS and moments|All bands and FFT grids",
        run="ENERGY|ENERGY_FORCE",
    ),
    field(
        "sirius_spin",
        "SIRIUS · spin treatment",
        "Paired",
        ("Paired", "Noncollinear", "Noncollinear + SOC"),
        method="SIRIUS",
    ),
    field(
        "site_moments",
        "Initial moments in μB · mx my mz per atom in coordinate order",
        kind="area",
        method="SIRIUS",
        sirius_spin="Noncollinear|Noncollinear + SOC",
    ),
    field(
        "pw_symmetry",
        "SIRIUS k-point reduction",
        "Full grid",
        ("Full grid", "Magnetic symmetry"),
        method="SIRIUS",
        sirius_spin="Noncollinear|Noncollinear + SOC",
    ),
    field("sirius_potentials", "GTH-PBE overrides · JSON by element", method="SIRIUS"),
    field(
        "properties",
        "Extra QVF results",
        "None",
        OUTPUTS,
        method="Quickstep",
        electronic=GRIDS,
        run="ENERGY|ENERGY_FORCE",
    ),
    field(
        "gapw_grid",
        "GAPW density cube · core resolution depends on cutoff",
        "CP2K default",
        ("CP2K default", "TOTAL_DENSITY"),
        method="Quickstep",
        electronic="GAPW|GAPW · GTH",
        run="ENERGY|ENERGY_FORCE",
        properties="|".join(s for s in OUTPUTS if "density" in s.lower()),
    ),
    field(
        "wf_writer",
        "Wavefunction output",
        "Portable",
        ("Portable", "Portable + density matrix"),
        method="Quickstep",
        run="ENERGY|ENERGY_FORCE|MD|GEO_OPT|CELL_OPT",
        electronic="GPW|GAPW|GAPW · GTH|GAPW_XC|LRIGPW|RIGPW",
    ),
    field(
        "wavefunction",
        "QVF wavefunction · Γ or k points",
        "Occupied",
        WAVEFUNCTIONS,
        method="Quickstep",
        electronic="GPW|GAPW|GAPW · GTH|GAPW_XC|LRIGPW|RIGPW",
        run="ENERGY|ENERGY_FORCE",
        scf="Auto|OT|Diagonalization|Smearing",
        printing="MEDIUM|HIGH|DEBUG",
    ),
    field(
        "md_wavefunction",
        "QVF orbitals at every saved step · may use significant disk space",
        "Off",
        WAVEFUNCTIONS,
        method="Quickstep",
        electronic="GPW|GAPW|GAPW · GTH|GAPW_XC|LRIGPW|RIGPW",
        run="MD|GEO_OPT|CELL_OPT",
        scf="Auto|OT|Diagonalization|Smearing",
        printing="MEDIUM|HIGH|DEBUG",
    ),
    field(
        "orbital_cubes",
        "Orbital grids · Γ only",
        "None",
        ("None", "HOMO + LUMO", "3 occupied + 3 virtual"),
        method="Quickstep",
        electronic="GPW|GAPW|GAPW · GTH|GAPW_XC|LRIGPW|RIGPW",
        run="ENERGY|ENERGY_FORCE",
        kmesh="",
        band_path="",
        soc="Off",
    ),
    field(
        "spinor_cubes",
        "Native spinor densities and magnetization",
        "None",
        ("None", "HOMO + LUMO", "3 occupied + 3 virtual"),
        method="Quickstep",
        run="ENERGY|ENERGY_FORCE",
        electronic="GPW|GAPW · GTH|GAPW_XC",
        soc="Post-SCF|Self-consistent",
    ),
    field(
        "band_path",
        "Band path · label kx ky kz in reciprocal units · blank line breaks the path",
        kind="area",
        method="Quickstep",
        electronic="GPW|GAPW|GAPW · GTH",
        run="ENERGY|ENERGY_FORCE",
        scf="Auto|Diagonalization|Smearing",
    ),
    field(
        "band_steps",
        "Intervals per band segment",
        12,
        kind="number",
        method="Quickstep",
        electronic="GPW|GAPW|GAPW · GTH",
        run="ENERGY|ENERGY_FORCE",
        scf="Auto|Diagonalization|Smearing",
    ),
    field(
        "band_virtual",
        "Extra bands",
        4,
        kind="number",
        method="Quickstep",
        electronic="GPW|GAPW|GAPW · GTH",
        run="ENERGY|ENERGY_FORCE",
        scf="Auto|Diagonalization|Smearing",
    ),
    field(
        "infrared",
        "Molecular IR intensities",
        "Off",
        ("Off", "On"),
        run="VIBRATIONAL_ANALYSIS",
        method="Quickstep",
        electronic="|".join(MODELS),
    ),
    field(
        "soc",
        "Spin–orbit coupling · GTH_SOC_POTENTIALS, all bands",
        "Off",
        ("Off", "Post-SCF", "Self-consistent"),
        method="Quickstep",
        electronic="GPW|GAPW · GTH|GAPW_XC",
        run="ENERGY|ENERGY_FORCE|MD",
    ),
    field(
        "k_reduction",
        "k-point reduction · requires a k-point set",
        "Full grid",
        ("Full grid", "Time reversal", "Crystal symmetry", "Crystal symmetry · rotate cell"),
        method="Quickstep",
        electronic="|".join(GRID),
    ),
    field(
        "kmesh",
        "k points · nx ny nz, or kx ky kz weight per line · open axes require n=1 or k=0 · 1 1 1 forces Γ",
        kind="area",
        method="Quickstep",
        electronic="|".join(GRID),
    ),
    field(
        "extra_dft", "Additional &DFT contents", kind="area", method=QM, electronic="|".join(MODELS)
    ),
    field(
        "dft",
        "Contents of &DFT including charge and spin",
        kind="area",
        method=QM,
        electronic="Custom DFT",
    ),
    field("kinds", "Custom &KIND sections", kind="area", method=QM, electronic="Custom DFT"),
    field(
        "potential",
        "MM potential",
        "Water · flexible",
        (
            "Water · flexible",
            "NaCl · flexible TIP3P",
            "Water · CHARMM TIP3P",
            "NaCl · CHARMM TIP3P",
            "Lennard-Jones",
            "CHARMM PSF",
            "AMBER topology",
            "Amber14 from PDB",
            "OpenFF ligand",
            "Amber14 + OpenFF",
            "MACE",
            "DeepMD",
            "MACE · Cu test",
            "DeepMD · H₂O test",
            "Custom MM",
        ),
        method=MM,
    ),
    field(
        "lj",
        "Per element · symbol, ε (K), σ (Å), charge (e)",
        kind="area",
        method=MM,
        potential="Lennard-Jones",
    ),
    field(
        "rcut",
        "Pair cutoff (Å)",
        6,
        kind="number",
        method=MM,
        potential="Lennard-Jones|Water · flexible|NaCl · flexible TIP3P|Water · CHARMM TIP3P|NaCl · CHARMM TIP3P",
    ),
    field(
        "model", "Model file · absolute path or CP2K data file", method=MM, potential="MACE|DeepMD"
    ),
    field(
        "order",
        "Model elements · blank for recognized model metadata",
        method=MM,
        potential="MACE|DeepMD",
    ),
    field(
        "mm", "Contents of &MM including &FORCEFIELD", kind="area", method=MM, potential="Custom MM"
    ),
    field("types", "Optional MM atom types · one per atom", method=MM, potential="Custom MM"),
    field("topology", "Contents of &TOPOLOGY", kind="area", method=MM, potential="Custom MM"),
    field(
        "psf_path", "PSF path · named types in structure order", method=MM, potential="CHARMM PSF"
    ),
    field(
        "amber_path",
        "PRMTOP, host PDB or ligand SDF/MOL · absolute path in structure order",
        method=MM,
        potential="AMBER topology|Amber14 from PDB|OpenFF ligand|Amber14 + OpenFF",
    ),
    field(
        "ligand_path",
        "Ligand SDF/MOL after host · explicit hydrogens and bond orders",
        method=MM,
        potential="Amber14 + OpenFF",
    ),
    field(
        "amber_cutoff",
        "AMBER nonbonded cutoff (Å)",
        10.0,
        kind="number",
        method=MM,
        potential="AMBER topology|Amber14 from PDB|OpenFF ligand|Amber14 + OpenFF",
    ),
    field("prm_path", "CHARMM parameter path", method=MM, potential="CHARMM PSF"),
    field(
        "components",
        "Record FIST energy terms (verbose)",
        "Off",
        ("Off", "On"),
        method="FIST",
        run="MD|ENERGY|ENERGY_FORCE",
    ),
    field(
        "md_stride",
        "Trajectory output interval (steps)",
        1,
        kind="number",
        method=MM + "|MIXED",
        run="MD",
    ),
    field(
        "vel_history", "Save MD velocities for VACF", "Off", ("Off", "On"), method=DIRECT, run="MD"
    ),
    field(
        "qm_boundary",
        "QM/MM boundary · use topology for IMOMM cuts",
        "Manual",
        ("Manual", "Auto links", "Auto links and integer charge", "Auto links and balance charges"),
        method="QMMM",
        potential="CHARMM PSF|AMBER topology|Amber14 from PDB|OpenFF ligand|Amber14 + OpenFF",
    ),
    field(
        "qm_caps",
        "Automatic H caps for reviewed single bonds",
        "C–C only",
        ("C–C only", "From geometry · C N O S Si P"),
        method="QMMM",
        qm_boundary="Auto links|Auto links and integer charge|Auto links and balance charges",
    ),
    field(
        "qm_links",
        "IMOMM cuts · QM MM alpha [cap [FIST scale and QM/MM scale]] per line",
        kind="area",
        method="QMMM",
    ),
    field("mix_first", "First component settings · JSON", kind="area", method="MIXED"),
    field("mix_second", "Second component settings · JSON", kind="area", method="MIXED"),
    field("mix_fraction", "First component weight", "0.5", method="MIXED"),
    field("mix_more", "Additional component settings · JSON list", kind="area", method="MIXED"),
    field("mix_weights", "All component weights · sum to one", method="MIXED"),
    field(
        "embed_settings",
        "EMBED without a template · common Quickstep settings (JSON)",
        kind="area",
        method="EMBED",
    ),
    field(
        "embed_high", "EMBED cluster · higher level settings (JSON)", kind="area", method="EMBED"
    ),
    field("embed_map", "EMBED mapping", "Native", ("Native", "Rebuild"), method="EMBED"),
    field(
        "embed_charges", "DFT charges in component order · JSON, null keeps native", method="EMBED"
    ),
    field("embed_cluster", "High-level fragments · 1-based, default last", method="EMBED"),
    field(
        "embed_multiplicities", "Fragment multiplicities · JSON, high-spin coupling", method="EMBED"
    ),
    field("embed_source", "Native EMBED input", kind="area", method="EMBED"),
    field("embed_indices", "Ordered subsystem atom lists · JSON", kind="area", method="EMBED"),
    field(
        "minimal_orbitals",
        "Molecular orbitals · On for tables, Spatial fields for QVF (NDDO orthogonalized)",
        "Off",
        ("Off", "On", "Spatial fields"),
        method="Quickstep",
        run="ENERGY|ENERGY_FORCE",
        electronic="|".join((*NDDO, "DFTB", *XTB)),
    ),
    field(
        "dftb_radials",
        "DFTB real-space representation",
        "Approximate · MIN-PBE",
        ("Approximate · MIN-PBE", "Fitted GTOs"),
        method="Quickstep",
        run="ENERGY|ENERGY_FORCE",
        electronic="DFTB",
        minimal_orbitals="Spatial fields",
    ),
    field(
        "dftb_basis",
        "DFTB radial functions · paste CP2K basis records named DFTB_FIT",
        kind="area",
        method="Quickstep",
        run="ENERGY|ENERGY_FORCE",
        electronic="DFTB",
        minimal_orbitals="Spatial fields",
        dftb_radials="Fitted GTOs",
    ),
    field("qm_atoms", "QM atoms · 1-based indices or ranges", method="QMMM"),
    field("qm_charge", "QM charge", 0, kind="number", method="QMMM"),
    field("qm_mult", "QM multiplicity", 1, kind="number", method="QMMM"),
    field("coupling", "QM/MM coupling", "NONE", ("NONE", "GAUSS", "COULOMB"), method="QMMM"),
    field(
        "qm_gmax",
        "GPW/MM periodic GEEP · GMAX (0 leaves CP2K defaults)",
        0.0,
        kind="number",
        method="QMMM",
        electronic="GPW",
        coupling="GAUSS",
    ),
    field(
        "qm_center_grid",
        "Center QM region in grid increments",
        "Off",
        ("Off", "On"),
        method="QMMM",
        electronic="GPW",
        coupling="GAUSS",
    ),
    field("qm_box", "QM cell a b c (Å) · blank uses main cell", method="QMMM"),
    field("qm_extra", "Additional &QMMM contents · links, MM_KIND, …", kind="area", method="QMMM"),
    field(
        "pressure_gpa",
        "External cell pressure (GPa) · blank uses CP2K default",
        method=DIRECT,
        run="CELL_OPT",
    ),
    field(
        "optimizer",
        "Optimizer",
        "BFGS",
        ("BFGS", "LBFGS", "CG"),
        method=DIRECT,
        run="GEO_OPT|CELL_OPT",
    ),
    field(
        "iterations",
        "Max. optimization steps",
        100,
        kind="number",
        method=DIRECT,
        run="GEO_OPT|CELL_OPT",
    ),
    field(
        "ensemble",
        "Ensemble",
        "NVT",
        ("NVE", "NVT", "NPT_I", "NPT_F"),
        method=DIRECT,
        run="MD",
    ),
    field(
        "pressure",
        "Pressure (bar)",
        1,
        kind="number",
        method=DIRECT,
        run="MD",
        ensemble="NPT_I|NPT_F",
    ),
    field(
        "thermostat",
        "MD thermostat",
        "CSVR",
        ("CSVR", "NOSE"),
        method=DIRECT,
        run="MD",
        ensemble="NVT|NPT_I|NPT_F",
    ),
    field(
        "tau",
        "Thermostat time (fs)",
        100,
        kind="number",
        method=DIRECT,
        run="MD",
        ensemble="NVT|NPT_I|NPT_F",
    ),
    field(
        "force_history",
        "Save force vectors",
        "Off",
        ("Off", "On"),
        method=DIRECT,
        run="MD|GEO_OPT|CELL_OPT",
    ),
    field("steps", "Steps", 10, kind="number", method=DIRECT, run="MD|PINT"),
    field("temp", "Temperature (K)", 300, kind="number", method=DIRECT, run="MD|PINT"),
    field("dt", "Time step (fs)", 0.5, kind="number", method=DIRECT, run="MD|PINT"),
    field("beads", "P · beads", 4, kind="number", method=DIRECT, run="PINT"),
    field(
        "replica",
        "MPI ranks per replica · 0 = automatic",
        0,
        kind="number",
        method=DIRECT,
        run="PINT",
    ),
    field(
        "transform",
        "Transformation",
        "NORMAL",
        ("NORMAL", "STAGE"),
        method=DIRECT,
        run="PINT",
    ),
    field(
        "pint_thermostat",
        "PINT thermostat",
        "NOSE",
        ("NOSE", "NVE", "PILE"),
        method=DIRECT,
        run="PINT",
    ),
    field("respa", "NRESPA", 2, kind="number", method=DIRECT, run="PINT"),
    field("frozen", "Freeze atoms · 1-based indices", method=DIRECT, run="GEO_OPT|CELL_OPT|MD"),
    field(
        "stress",
        "FORCE_EVAL / STRESS_TENSOR",
        "Auto",
        ("Auto", "NONE", "ANALYTICAL", "NUMERICAL", "DIAGONAL_ANALYTICAL", "DIAGONAL_NUMERICAL"),
        method=DIRECT,
    ),
    field(
        "printing",
        "GLOBAL / PRINT_LEVEL · MEDIUM for QVF",
        "MEDIUM",
        ("MEDIUM", "LOW", "HIGH", "DEBUG", "SILENT"),
        method=DIRECT,
    ),
    field("walltime", "GLOBAL / WALLTIME · seconds or HH:MM:SS", method=DIRECT),
    field("seed", "GLOBAL / SEED · optional", method=DIRECT),
    field("echo", "GLOBAL / ECHO_INPUT", "Off", ("Off", "On"), method=DIRECT),
    field("extra_global", "Additional GLOBAL contents", kind="area", method=DIRECT),
    field("extra_force", "Additional FORCE_EVAL contents", kind="area", method=DIRECT),
    field("extra_motion", "Additional MOTION contents", kind="area", method=DIRECT),
    field("extra", "Additional top-level input", kind="area", method=DIRECT),
    field("xml_settings", "XML settings · one path = value per line", kind="area"),
]
DEFAULTS = {f["key"]: f["default"] for f in FIELDS}


def installed_fields():
    from .editor import libraries
    from .schema import catalog, details

    paths = catalog()["paths"]

    methods = [
        m
        for m in details("FORCE_EVAL/METHOD")["options"]
        if m not in ("QUICKSTEP", "QS", "FIST", "QMMM")
    ]
    runs = [
        r for r in details("GLOBAL/RUN_TYPE")["options"] if r not in RUNS and r not in RUN_ALIASES
    ]
    groups = {
        "basis_file": "Basis sets, potentials and grids",
        "se_gradients": "",
        "spin": "Spin, electrostatics and SCF",
        "active": "Advanced electronic methods",
        "solvent": "Solvent, paths and bias",
        "pw": "",
        "properties": "",
        "stress": "Stress and global settings",
        "extra_global": "Additional native sections",
        "xml_settings": "",
    }
    descriptions = {
        "method": details("FORCE_EVAL/METHOD")["options"],
        "electronic": details("FORCE_EVAL/DFT/QS/METHOD")["options"],
        "run": details("GLOBAL/RUN_TYPE")["options"],
    }
    result = []
    group = ""
    for original in FIELDS:
        item = original.copy()
        key = item["key"]
        if key in ("soc", "spinor_cubes") and "FORCE_EVAL/DFT/&SOC" not in paths:
            continue
        if (
            key in ("site_moments", "sirius_spin", "pw_symmetry")
            and "FORCE_EVAL/PW_DFT/SITE_MOMENT" not in paths
        ):
            continue
        group = groups.get(key, group)
        item["group"] = group
        if key in descriptions:
            item["notes"] = {
                name.title() if name == "QUICKSTEP" else name: value
                for name, value in descriptions[key].items()
            }
            if key == "electronic":
                item["notes"].update(
                    {
                        "GAPW": "All-electron preset with POTENTIAL ALL. Check the basis for every element.",
                        "GAPW · GTH": "GAPW with GTH pseudopotentials.",
                        "OFGPW": "Experimental orbital-free method. Requires a system-specific kinetic functional and local potentials. Under Custom XC, TF + Dirac exchange is available for testing only.",
                    }
                )
            if key == "method":
                item["notes"].update(
                    {
                        "EIP": "Silicon. Select MD for this build. ENERGY and ENERGY_FORCE are unavailable.",
                        "SIRIUS": "Periodic PW_DFT with GTH pseudopotentials. Requires CP2K with SIRIUS.",
                        "IPI": "External force provider. Configure a matching i-PI peer.",
                        "MIXED": "Use weighted mapped components for energies, forces, geometry optimization and fixed-cell MD.",
                        "EMBED": "Partition all atoms into fragments. Select the high-level group and specify spin and charge, or supply a native mapping.",
                    }
                )
        if key == "sirius_results":
            from .pw_fields import adapter

            if adapter() is None:
                item["notes"] = {
                    "All bands and FFT grids": "Configure CP2K_SIRIUS_FIELDS for the selected SIRIUS build before running."
                }
        if key == "mimic_mode":
            from .coupling import ready

            if not ready():
                item["notes"] = {
                    "CP2K + GROMACS": "Install the MiMiC driver and MCL-enabled GROMACS. Check MIMIC_DRIVER and MIMIC_GROMACS."
                }
        if key == "pseudo_xc":
            item["notes"] = {
                "Auto": "PBE for PBE0, TPSS and BEEFVDW. BLYP for B3LYP. Check these references for your system."
            }
        if key in (
            "basis_file",
            "ae_file",
            "ri_basis_file",
            "lri_basis_file",
            "pseudo_file",
            "admm_file",
            "wfc_file",
        ):
            item["suggestions"] = libraries(key == "pseudo_file")
        if item["key"] == "method":
            item["options"] = ["Quickstep", "FIST", "QMMM", *methods, "Template"]
        if item["key"] == "run":
            item["options"] = [*RUNS, *runs]
        if item["when"].get("method") == DIRECT.split("|"):
            item["when"] = {**item["when"], "method": ["Quickstep", "FIST", "QMMM", *methods]}
        result.append(item)
    return result
