# Scientific workflows in 1.6

In the desktop workbench choose **Scientific workflows**, then a protocol.
Structure forms start from the current structure. Wavefunction forms use a
QVF file. With the CLI, paths inside a JSON file are relative to that file.
Use a fresh output directory for each run. For example, from a source archive
with the wheel installed, run

```sh
vibe-cp2k --experiment examples/advisor.json -o water-check
vibe-cp2k --experiment examples/compare.json -o prepare-h2
vibe-cp2k --experiment examples/dynamic.json -o active-h2
```

The first command requires CP2K with data files. The second prepares
three decks using the Viewer input writer. The third needs CP2K's
active-space tools and a PySCF worker. Install desktop dependencies for
QVF wavefunctions, conversion, trajectory processing and viewer plots.
Scientific workflows are experimental. A short test checks the interface
and numerical consistency. Converge the settings for the intended system.

Each protocol writes results.json. Open results.qvf for tables and plots,
fields.qvf for grids or trajectory.qvf for coupled dynamics. The latter
stores restartable integration steps in steps.sqlite. For example,

```json
{
  "protocol": "Bond populations",
  "values": {"qvf": "calculation.qvf", "pair": "1 2", "sigma": 0.15}
}
```

## Electronic structure

* **Löwdin** integrates the symmetric square-root overlap partition of
  spherical Gaussian orbitals. **Bond populations** uses both directions
  of the selected atom pair for COOP and COHP. Energy is in eV. COHP is
  signed, with a negative Hamiltonian contribution plotted below zero.
  For direct matrix elements request overlap and KS matrices in the input
  panel and select the CP2K ao.dat file with the matching QVF. The reader
  checks the metric and H C = S C ε. Without AO data the Hamiltonian is
  reconstructed from canonical states. With fewer
  states than AOs this is a projection onto the exported window. Integral
  values use the actual occupations and k weights. Use complete exports
  when comparing bond strengths.
* **Hirshfeld** reads the final CP2K charge table at its printed precision.
  **Wannier** uses the CP2K localization routine. Select *Spreads and cubes*
  for the two spread measures from the native table and orbital cubes.
  Check convergence and the chosen local minimum.
* **Wannier interpolation** runs Wannier90 via WANNIER90_EXECUTABLE or
  wannier90.x. Choose a full uniform mesh, an outer band count and the
  target dimension. Use trial AO indices or automatic pivoted QR. Set the
  frozen window in eV for disentanglement. Check localization convergence,
  the spreads and the interpolated energies against the input bands.
* **Bader** distributes grid charge among higher neighbours in proportion
  to positive density slopes. A hard basin map uses steepest ascent for display.
  Optional grid doubling checks population changes and the electron integral
  against the requested tolerance. Unconverged refinements suppress charges.
  This discrete approximation can split flat maxima and depends on resolution.
  Inspect unassigned and non-nuclear basins. GTH valence densities can lack
  nuclear maxima. Charges require effective charges and resolved attractors.
  Refine the grid and check the electron integral before interpretation.
* **Electronic currents** computes Im(ψ*∇ψ) and the nine components of the
  spin flux with Pauli matrices divided by two. Fields use atomic units.
  The default is paramagnetic. Enter a uniform A/c in atomic units to
  add the diamagnetic term. Supply the CP2K commutator to replace the
  gradient by the projected velocity including available nonlocal terms.
  The finite AO projection and a uniform field do not describe arbitrary
  spatially varying gauge fields. For k-resolved operators use an NPZ with
  S (blocks,n,n), H (blocks,d,d), fractional k (blocks,3) and optionally
  velocity (blocks,3,d,d) in atomic units, ordered like the QVF. Here n
  counts spatial AOs and d is n for scalar states or 2n for linked spinors
  with all spin-up components followed by all spin-down components.
* **Density difference** samples the first QVF minus the second on the same
  grid. Elements, atom order, cell and orientations must match. A global
  translation is allowed. Check core conventions, total electrons and grid
  convergence. Choose 8 to 160 nodes per axis.

## Optional CP2K response build

Run `vibe-cp2k --capabilities` before choosing a workflow. Each available entry in
`response` identifies its executable and protocol. The shared Sketcher and Viewer
editor shows the local choices. Workflows reports them in the Excitons and coupled
dynamics forms. A missing entry means this combination cannot run locally.

| Entry | CP2K interface | What the plugin does |
|---|---|---|
| `bse` | [PRINT_SIGNED_VECTORS](https://github.com/cp2k/cp2k/pull/7561) in `BSE` | Checks all spin channels, X and Y counts and normalization. Writes `exciton.npz` from complete records. |
| `ao` | [DFT / AO_RESPONSE](https://github.com/cp2k/cp2k/pull/7562) | Requests EXPORT, FOCK and FORCE. Contracts the FULL_GPW grid and solves the HF orbital response for the active-space solver. |
| `dfet` | [AO_RESPONSE / FIELD_FILE_NAME](https://github.com/cp2k/cp2k/pull/7563) | Uses the AO interface and linearized XC response for the optimized fixed Fourier field. |

These interfaces are **draft CP2K contributions**. Installing the plugin does not add
keywords to CP2K. Build CP2K with the required changes and set, for example,

```sh
export CP2K_RESPONSE_EXECUTABLE=/path/to/response-build/bin/cp2k.psmp
vibe-cp2k --capabilities
vibe-cp2k --experiment examples/signed-excitons.json -o h2-excitons
```

Without an override the plugin checks the main executable and the optional response
companion. The explicit variable selects one executable for all response requests.
The XML catalogue is refreshed when the selected program or a nearby CP2K library
changes. The editor adds only the new response entries to the primary catalogue.
For BSE choose G0W0, a spin channel and **Signed BSE vectors**. Full diagonalization
is required. The signed output includes terms below `EPS_X` and can be large.
The analytical socket entry needs manual active orbitals, one rank and a compatible
variational solver. The original job input is retained beside `response-export.inp`.
The grid is converted in blocks for memory-mapped contraction. Allow disk space
for the formatted and binary grids. All probes use separate temporary directories.

### Compatibility with 1.5

The separate [GPL-2.0-or-later source patch](https://github.com/DCM-Uni-Paderborn/vibe-cp2k/releases/tag/v1.5.0)
targets CP2K `c9a0c4545c851bbd615c90b0c797340a67e0b904`. It uses unformatted
binary records and environment switches. Keep those files local to that build.
The plugin detects the old switches in the executable or associated library when
the new XML entries are absent. If a wrapper hides the patched binary, set
`CP2K_RESPONSE_PROTOCOL=legacy` with `CP2K_RESPONSE_EXECUTABLE` pointing to that
wrapper. Use `native` to require the XML interface or `auto` for detection.
Use either the native changes or the old patch in a given CP2K build.
Ordinary energies, central differences and existing archives remain usable on
standard CP2K. The wheel contains no CP2K source or binaries.

## Active spaces

For the socket workflows use the [CP2K clients at a0f3fc939e](https://github.com/cp2k/cp2k/tree/a0f3fc939e1805aa28f93fc52651bc962dcf38f9/tools/active_space)
or compatible versions. Set CP2K_ACTIVE_SPACE_TOOLS and CP2K_SOLVER_PYTHON.
A local suite can keep the clients in libexec/cp2k-active-space. Explicit
paths take precedence. No CP2K sources or external solvers ship in this wheel.

* Both **vibe-qc FCI** and **PySCF FCI** support separate spin orbitals.
  Use as_roots and as_average=On for equal weights. For restricted vibe-qc
  FCI, as_search sets the singlet search size. Track spin and residuals.
  With as_transitions=On and at least two states, PySCF FCI, vibe-qc FCI
  and block2 DMRG return transition matrices directly from their own states.
  Use as_weights, for example `3 1`, for normalized relative weights.
  DMRG requires positive weights on every optimized root. With averaging
  disabled the client returns the ground-state density and keeps all roots
  in an equally weighted MPS basis. Rotations within degenerate spaces
  and phases affect individual matrix elements. Inspect root_0, root_1, …
  in embedded.qvf. The extension x_cp2k.states holds active MO coefficients,
  root 1-RDMs and transition matrices in lexicographic bra < ket order.

In the Viewer select an embedded wavefunction under **Current calculation**,
then **Transition density**, **NTO · hole** or **NTO · particle**. Choose
two different zero-based CI roots. For NTOs choose a one-based singular
pair and, for unrestricted orbitals, a spin. The display reports σ².
The density sums spin channels. Exchanging the roots transposes the real
transition matrix and swaps hole and particle. Relative state phases set
the sign of the field. Degenerate NTOs are defined only up to rotations
of the degenerate subspace. To export a Cube, use e.g.

```sh
vibe-cp2k --evaluate-frames embedded.qvf --field transition --root-pair 0 1 --grid-size 64 -o transition
vibe-cp2k --evaluate-frames embedded.qvf --field nto_hole --root-pair 0 1 --orbital 1 -o hole
```

* **Qiskit SQD** takes shots and seed or an absolute path to a measured
  counts JSON file. Specify sqd_complete for a spin-complete budget and
  sqd_adaptive for expansion iterations. Follow the upstream bit ordering.
  Install the CP2K client requirements, including qiskit-sqd and ffsim.
* **PyBEST** requires PyBEST in the solver environment. Choose pccd or
  oo-pccd. Both pair solvers and SQD use restricted singlet inputs here.
* For **block2 DMRG** use dmrg_schedule with one bond dimension and sweep
  count per line, for example 16 4 then 32 4, before the final 64 8 stage.
  Stages reuse the MPS. Only the final stage is subject to final accuracy
  thresholds. Allocate at least dmrg_threads CPUs per rank. One shared-memory
  client serves the CP2K socket even for a multi-rank CP2K server.


**Molecular CASSCF** uses PySCF in CP2K_SOLVER_PYTHON for the reference,
integrals, two-step orbital updates and analytic nuclear gradients. Select
one-based orbitals, electron count and multiplicity. Choose FCI or the
spin-adapted block2 solver (at least three orbitals). Sweep drift,
particle count, spin, energy and reduced density matrix contractions are
checked. Increase bond dimension and sweeps to assess truncation.
The archive casscf.npz contains the optimised MO coefficients and active
integrals and densities. Use natural.molden to inspect natural orbitals.
The same solver under **Coupled dynamics** projects the previous orbitals
onto the new geometry. Monitor changes of state near crossings. This
molecular calculation is independent of the CP2K socket. See below for the two
socket force modes.

```sh
vibe-cp2k --experiment examples/casscf.json -o relaxed
```

**Dynamic active space** performs a restricted pilot calculation for each
plain XYZ frame. Supply an ordered candidate window and the number of active
electrons. Eigenvectors of the correlated 1-RDM are assigned to canonical
MOs by maximum squared overlap within occupied and virtual sectors. Two
thresholds introduce hysteresis. The frontier pair is retained. A reduced
selection triggers a second socket calculation. Inspect assignment weights
and changes before interpreting energy differences. This follows canonical
indices. For fixed-size overlap tracking across crossings use
`--solve-active-path`.

**Coupled dynamics → Active space** and **EMBED** offer analytical
forces with a response-enabled CP2K. Use zero integration steps for a
single gradient. Central differences on standard CP2K remain available
(6N+1 single points for N atoms). Check state continuity and convergence.
For a socket single point select **Analytical nuclear gradient**. Use
one MPI rank and set CP2K_RESPONSE_EXECUTABLE to the response binary.
The HF reference must have integer occupations and a differentiable
canonical window. Select manual orbitals and converge both densities.
The driver contracts the spin-resolved CI cumulant with differentiated
FULL_GPW products, solves the orbital adjoint including occupied–occupied
and virtual–virtual rotations, and contracts the relaxed density and
energy-weighted overlap with CP2K forces at fixed geometry. It saves
gradient.npy in Ha/bohr and a QVF forces section. The transient orbital
grid file can require significant local scratch.

For analytical EMBED the driver reads the four roles and atom maps of
the generated input and optimizes a local GPW potential in a fixed
Fourier basis. Each row specifies integer reciprocal indices and a phase
in radians. The stationarity condition is the projected sum of the two
low-level fragment densities minus the reference density and the
quadratic penalty times the field coefficients. The energy is the full
reference energy plus the difference between high and low cluster
energies in the same optimal potential. The adjoint uses CP2K's analytical
XC kernel and the response of both fragments and the reference. Choose
paired-spin GPW systems at fixed cell, a common grid, and check convergence
in modes and penalty. This projected DFET functional differs from the native
moving RI_AUX fit with kinetic regularization. For that fit use central
differences with the original EMBED input. See dfet.json for coefficients,
stationarity residuals, subsystem energies, atom maps and gradients.

**Bloch CASCI** starts directly from a full, uniform, three-dimensional
CP2K Bloch QVF. Use restricted spatial orbitals with integer occupations.
Select occupied and empty states by one-based k-point and band indices, e.g.
`1:4 1:5 2:4 2:5`. The plugin evaluates complex AO sums on a primitive
cell grid and Fourier transforms pair densities separately for each momentum
transfer. The Coulomb kernel uses 4π/|G+q|², omits the zero mode and divides
by the number of cells. Check convergence with odd grid sizes and k meshes.

This is an effective frozen-band Hamiltonian. Its one-body term is the CP2K
band energy matrix minus the active Hartree–Fock contraction of the bare
interaction. The reported correction subtracts the reference determinant
and divides by the mesh size. For Kohn–Sham input this prescription does
not define a unique exchange-correlation double-counting correction.
Do not interpret the correction as a first-principles total energy.
CASCI selects the reference crystal-momentum sector at zero spin projection.
Complex block2 uses cyclic quantum numbers for the nontrivial mesh axes.
Compare the same sector and orbital window. Inspect `bloch-integrals.npz`
and `bloch-density.npz` for the projected integrals and ⟨a†ᵢaⱼ⟩.
Dense integral storage scales as the fourth power of the window size.

**Periodic CASCI** uses PySCF PBC with exxdiv=None for a neutral crystal.
Set cas_kmesh to three positive counts for a uniform Γ-centred mesh.
The Bloch reference folds to a real orthonormal supercell basis. Choose
active counts for the full supercell, including all partially occupied
orbitals. Multiplicity refers to the primitive cell with aligned spins.
Choose PySCF FCI, vibe-qc FCI or block2 DMRG. The latter two call CP2K
client routines on the folded integrals. This is a separate calculation
outside the molecular socket. Storage grows as the fourth power of the
active size for the full integrals. FCI also scales combinatorially.

For point-charge embedding set cas_charges in **Molecular CASSCF** to one
row per fixed site (x y z in Å and charge in e). The output contains
analytic gradients on nuclei and charge sites in Ha/bohr. For **Subtractive
embedding** select a complete neutral, closed-shell fragment of an isolated
singlet. The outer integrator combines CP2K forces for the whole system at
the base functional and the fragment at both functionals, adding high
minus low at the selected atoms. There are no link atoms in this mode.
Analytical projected DFET retains an optimized density-dependent potential.

**Dynamic MIXED** runs complete CP2K energy and force models at the
same geometry. The JSON array in `mix_models` specifies ordered settings
overrides. Each switch gives two one-based atom selections and inner and
outer distances in Å. Its quintic weight is applied to the remaining
fraction. Leave the last model without a switch. Set `offset_Ha` per model
to align energy zeros. The force includes derivatives of all weights.
Inspect the individual terms and check that switching does not introduce
large artificial forces. See [the two-model example](examples/mixed-h2.json).

For MIXED and adaptive QM/MM, a positive `smooth_distance` (Å) replaces
the closest pair distance by the unnormalized soft minimum
−s log Σ exp(−rᵢⱼ/s). It smooths pair changes and shifts the switching
surface. Set zero for the original distance. In adaptive QM/MM use
`qm_spins`, e.g. `{"1 2 3":2}`, for explicit multiplicities of whole
QM selections. Other selections inherit the base QM multiplicity.

For unconstrained periodic MIXED, adaptive QM/MM and CP2K force runs choose
isotropic or anisotropic weak cell coupling. Pressure combines the kinetic
tensor and a central homogeneous strain derivative at fixed reduced
coordinates. This adds two or twelve evaluations per integration step.
The previous pressure tensor (GPa) and components accompany the new frame
in the QVF coupling metadata. Check the strain increment, compressibility
and relaxation time. The algorithm relaxes pressure and does not sample a
rigorous NPT ensemble. Prescribed cells remain a separate mode.

Adaptive QM/MM accepts a partition_cutoff below 0.5. Zero keeps all partitions.
Positive values drop weights below the cutoff, smoothly restore them between
one and two cutoffs and differentiate the renormalized weights. Check the
error against zero cutoff, especially when many groups exchange at once.

For **block2 DMRG** embedding, point `CP2K_ACTIVE_SPACE_TOOLS` at CP2K's
`tools/active_space` with `client-dmrg.py` and install block2 in
`CP2K_SOLVER_PYTHON`. The plugin launches the CP2K client for one root and
uses its socket protocol and checks with a multistate driver for more roots.
This calculation needs neither PySCF nor vibe-qc. The separate molecular
CASSCF workflow above still uses PySCF for orbital optimization.

Select at least three active orbitals. Auto uses SU(2) for restricted singlets
and fixed spin projection (SZ) for UKS and canonical high-spin ROKS. In the
latter cases inspect ⟨S²⟩. Explicit SU(2) requires the same orbitals and
spin-independent integrals and potentials. The form controls the bond
dimension, sweep count, energy tolerance and optional maximum discarded
weight. The summary records the final sweep energy change in Ha as the DMRG
residual. Check convergence with respect to the bond dimension separately.

By default the client reuses the last validated MPS in `dmrg.mps` during
embedding. To start a new job from it, supply the absolute path to the
trusted checkpoint and keep the orbital order, block2 version, symmetry and
electron counts unchanged. CP2K wavefunction restarts are independent.

**External RDM**
calls the trusted absolute CP2K_RDM_EXECUTABLE with integrals.npz and
solution.npz as arguments. Input arrays are h1, eri (chemist order in Ha)
and nelec (α, β). Return energy in Ha, rdm1, rdm2 and a nonnegative
residual. Use spin-summed singlet matrices with
E = sum(h1 × rdm1) + ½ sum(eri × rdm2). CP2K's socket library validates
contractions, spin and energy.

## Dynamics and free energy

* **PLUMED** prepares a complete plumed.dat and CP2K MD input. Add CVs
  with the form or edit the actions directly. Run requires a PLUMED-enabled
  CP2K. **PLUMED replay** runs the standalone driver on XYZ in Å with
  constant box and a time step supplied in fs. A blank box means no PBC.
  PLUMED uses its own unit conventions, normally nm, ps and kJ/mol.
  Use PRINT with FILE=COLVAR for automatic import. External action files must
  be accessible to the job. Review all actions before setting
  CP2K_TRUST_PLUMED=1 in a trusted process. PLUMED may run external code.
* **Free energy surface** accepts two one-based table columns and an optional
  log statistical weight column. An unbiased table needs no weights.
  Reweight biased trajectories appropriately. Empty bins remain blank.
  Hover on the map or select a slice through the first CV.
* **Reaction network** uses covalent radii, separate bond formation and
  cleavage thresholds and a persistence count. Identity follows atom
  indices. Events identify candidate connectivity changes. Validate chemical
  assignments separately. Provide a cell and boundary for periodic paths.
* **Coupled dynamics → Adaptive QM/MM** can discover consecutive O H H
  triplets and switch whole water molecules using the existing differentiable
  partition weights. Leave at least one permanent MM atom. Supply a reference
  QM minus MM offset in Ha per water or one shared value for identical waters.
  *Automatic molecules* uses the connected components of a PSF or AMBER
  topology and integer molecular charges. Molecules touching a permanent
  atom stay fixed. *Initial geometry* computes the energy differences from
  paired partitions at the initial geometry and records them in exchange.json.
  This is an empirical reference dependent on that geometry. Compare with
  isolated references. The cost grows as 2^m for m groups in the shell.
* **Ligand force field** assembles an additive CHARMM PSF and parameter
  file for an ordered host and ligand, including explicit coordination
  and covalent bonds. Supply type, charge, positive well depth and Rmin/2
  for each site, connectivity, bonded parameters and any impropers in
  CHARMM units. The compiler constructs angles and proper dihedrals and
  rejects missing terms. It runs FIST and optionally compares forces with
  Quickstep. Use validated parameters for metals, radicals and link sites.
  Connectivity does not determine oxidation state or force constants.
  The [water example](examples/bonded.json) checks the file interface.

## Machine learning

**CP2K training data** labels plain XYZ frames with Quickstep single points.
For periodic frames supply the box and set boundary to XYZ. training.extxyz
uses REF_energy in eV and REF_forces in eV/Å. **MACE training** takes this
file and optionally a local foundation model for fine-tuning. Use a separate
compatible MACE Python via CP2K_MACE_PYTHON. The local smoke test used
mace-torch 0.3.17 with PyTorch 2.13. Training uses a 20% validation split
and fitted atomic reference energies. Choose a representative data set.

**Active learning** compares two distinct trusted models on candidate frames.
A maximum per-atom force difference above the chosen threshold triggers
a CP2K evaluation. Only reference labels enter the training file. To refit
after the batch, optionally include earlier labels. Repeat with new structures
for further rounds. Disagreement alone is not a calibrated error bar.
Loading serialized models can execute code. Enable CP2K_TRUST_MACE=1 only
for trusted models. No model is downloaded by the workflow.

**Learning dynamics** starts with a labelled training file and a disjoint
validation file in the same format, optionally with two trusted compatible
models. Without models it trains a pair with different seeds. Both models
must pass the held-out energy RMSE per atom in eV and force-component
RMSE in eV/Å. High disagreement or failed validation selects Quickstep.
New labels trigger a refit at the batch boundary and at the final step.
Only a passing pair replaces the previous models. Inspect the sources,
updates and final_valid before reusing a committee. Keep an independent
test set for scientific assessment. Changes of potential can change the
energy zero during the trajectory.

## Solids

**Phonons** displaces the reference cell in a repeated crystal and Fourier
transforms central force differences. Supply q vertices in fractional
reciprocal coordinates. Negative frequencies in cm⁻¹ denote imaginary modes.
The histogram integrates to the mode count. A single cell has no spatial
dispersion. Check supercell size, acoustic residuals, electronic convergence
and long-range polar corrections separately.

Select *Band derivatives* for ordered Γ energy shifts, or *Projected matrices*
to align displaced eigenspaces by polar decomposition of their overlaps.
The latter writes gamma-coupling.npz with g in eV for positive modes above
1 cm⁻¹. Use the same complete band window on both sides. Check sensitivity
to the chosen subspace and near-zero modes. For *Commensurate k + q*, use a neutral
restricted supercell with a complete Γ export. The Fourier transform of
primitive-cell AO blocks separates folded k states. The code diagonalises
the translation sectors and projects the displaced Hamiltonian between
k and k+q. In elph.npz, mesh holds fractional coordinates. k, q, kq and
mode are zero-based. Each g_eV matrix has final bands as rows and initial
bands as columns. Only commensurate momenta are sampled. Scattering rates
and transport lifetimes require occupations and further integration.

```sh
vibe-cp2k --experiment examples/elph.json -o folded
```

**Fermi surface** writes OBJ meshes in reciprocal Å⁻¹ for bands crossing
the supplied chemical potential. **Berry flux** uses determinant links
between periodic factors on a closed xy, yz or zx slice of a uniform full Bloch mesh.
Unitary Wilson products yield hybrid centres modulo one. For a Z2 index,
select an isolated even number of spinor bands on a time-reversal plane
of an even Γ-centred mesh. The calculation checks sewing, endpoint
pairing and total flux, then counts largest-gap crossings on a half torus.
Repeat on denser grids to rule out missed crossings.
The Chern number is per chosen spin channel or spinor subspace. Check the
gap on a finer mesh and avoid plaquette phases near π. No quantization is
assumed for a metallic manifold. **Defects and slabs** uses ASE for vacancies,
substitutions, interstitials and Miller surfaces. Inspect the resulting
crystal.xyz and crystal.inp for termination, charge and geometry. Use
the crystal extra for ASE and PyVista.

## Comparison and input advice

**Compare engines** prepares or runs PBE, BLYP, PBE0, B3LYP or HF on a shared
molecular geometry, including open shells. Orbital overlaps and assignments
are resolved by spin. Check functional variants and integration grids. CP2K uses GAPW with an all-electron basis. Specify a basis for
each implementation and compare like with like. VIBE_QC_PYTHON must support
vibe-qc, QVF output and the ASE calculator. For ORCA use an absolute
ORCA_EXECUTABLE with orca_2json or supply a completed matching ORCA output
with adjacent .engrad and .json files. Retain the accompanying .gbw.
**Compare orbitals** matches molecular Gaussian states by maximizing total
squared overlaps. Orbital assignments within degenerate spaces are not unique.

**Input advisor** selects a starting model for the physical goal or takes
an explicit override. Valence selects GPW/PBE. All-electron work selects
GAPW. Screening proposes a semiempirical or tight-binding model. For
classical or local chemistry, supply the MM topology and the QM selection
for QM/MM. A trained potential needs its model file and a compatible
backend. Plane waves use SIRIUS and silicon dynamics can use EIP.
Choose the boundary, task, quality and core budget. The advisor checks
contacts, applicable charge and spin restrictions and invokes the native
CP2K parser. Inspect calculation.inp and settings.json. Test backend
availability, physical accuracy and convergence independently.

## Workflow transfer

Completed steps carry a digest for the numerical report, QVF archive and
declared side products. The same check applies after transfer and before
reuse with --resume. Keep matching ORCA .engrad and .json files next to
the log and retain the .gbw when available. Sites can provide a separate
CP2K_PLUMED_LAUNCHER for an enabled build. Only enable CP2K_TRUST_PLUMED=1
after reviewing the supplied PLUMED actions.

## Additional training backends

**Potential training**, **Active learning** and **Learning dynamics** share
the same family selection. Set CP2K_MACE_PYTHON to the isolated Python with
ASE. **Radial ridge** fits element offsets and Gaussian pair functions with
a 5 Å cosine cutoff to energies and force components. It runs on CPU,
uses the channel count for radial resolution and a seeded grid for each
member. It refits from scratch and saves JSON. It cannot represent angular
or long-range physics. Validate against independent reference data.

DeepMD, NequIP and Allegro have built-in training and ASE prediction adapters.
In an isolated Python environment install the wheel with the `[training]`
extra. Point CP2K_ML_PYTHON at that interpreter. Select the PyTorch build
required by DeePMD-kit and the device. Only set CP2K_TRUST_ML=1 for trusted
models. The NequIP and Allegro adapters train the respective networks with
an energy-per-atom and force loss. They store a model specification and
PyTorch weights for reloading in this adapter. DeePMD-kit trains on grouped
NumPy systems, then freezes a PyTorch model. All three use eV and Å,
support warm starts from their matching potential.model and test a prediction
after saving. Native engine deployment can require a separate conversion.
Validate held-out forces before using any fit for dynamics.

For a custom backend, set CP2K_ML_PROVIDER to its import name. The
module must implement train(family, path, output, cfg) for labelled
extxyz, writing one model to output, and calculator(family, path, device)
returning an ASE calculator in eV and Å. Paths are pathlib objects.
The configuration supplies family, device, channels, epochs, foundation
and seed. Keep both committee members
in the same family. Only MACE uses CP2K_TRUST_MACE.

## Electronic dynamics, excitons and transport

With the response build, run these two commands from the source root.

```sh
vibe-cp2k --experiment examples/signed-excitons.json -o h2-bse
vibe-cp2k --experiment examples/exciton-dynamics.json -o h2-dynamics
```

* **Electronic dynamics** reads roots.npz from a multistate client. Give
  normalized complex initial amplitudes separated by spaces, e.g. 0.6 0.8j.
  The static spectrum in Ha generates relative phases. With all transition
  densities present the workflow reconstructs the complex active 1-RDM
  and natural occupations at each time. Alternatively supply H_eV in an
  NPZ file, a Hermitian matrix per interval in a fixed orthonormal basis.
  The interval count determines the trajectory length. Each step uses the
  exact exponential for a constant Hamiltonian over dt in fs. This is
  closed subspace evolution without nuclear or self-consistent field updates.
  With `nac_fs`, supply an anti-Hermitian derivative coupling per interval
  in inverse fs. The effective Hamiltonian is H − iℏD. Alternatively
  provide one H_eV per frame and `overlap[t] = ⟨states(t)|states(t+dt)⟩`.
  Unitary polar transport between electronic half steps handles changing
  phases and rotated subspaces. Singular overlaps fail. Both options
  require consistent input couplings or overlaps from the trajectory.
* **Exciton dynamics** reads signed CP2K .out/.log files or the exciton.npz
  created by **Excitons → Signed BSE archive**. The full BSE checks the
  indefinite X,Y metric, reports backward norm and uses normalized X
  for positive conditional populations. State energies use the precision
  of the printed eV table. For a custom NPZ use bse[state,occupied,empty]
  and optional backward amplitudes. Both can carry a leading frame index.
  Supply orthonormal signed or complex resonant electron–hole amplitudes.
  Squared weights printed by a solver cannot recover the relative phases.
  The singular values squared, participation ratio and marginal populations
  accompany the complex electron and hole vectors in dynamics.npz.
* **Landauer transport** reads a CP2K .trans table with total and optional
  spin channels in units of 2e²/h. The default energy unit is eV. A CP2K
  a.u. header triggers conversion. Supply the Fermi level in eV and
  symmetric biases in volts. Include at least 30 kBT beyond both chemical
  potentials. Current and differential conductance assume fixed transmission.
  Use NEGF bias sweep for self-consistent calculations at each voltage.

## Joint convergence

Choose a model in the editor or supply the complete baseline in the
experiment's `settings`. Set individual absolute tolerances in the JSON
`targets` object. Energy, Active energy, RPA and MP2 use Ha, Forces use
Ha/bohr, Stress uses bar and Gap, GW gap and BSE use eV. Compare like
states across successive levels. The largest component change of every
requested observable must pass in the same interval. Two consecutive
passing intervals are required by default.

Automatic levels tighten the numerical controls for the chosen model,
including the Quickstep SCF, grids, optional k mesh, DMRG bond dimension,
RI quadrature, QM/MM grid, SIRIUS plane-wave cutoffs or supported FIST
pair cutoffs. Supply an explicit JSON array of overrides in `levels` to
choose other numerical increments. Keep the same keys at every level.
Each point gets a physical review and a native CP2K syntax check.
A repeated input, missing observable or changing result dimension fails
the scan. Inspect diagnosis.json for the complete history. Only a
converged scan produces recommended.inp. One joint scan cannot rule out
error cancellation or validate the physical model.

```sh
vibe-cp2k --experiment examples/joint-argon.json -o argon-check
```

## Automatic calculation

This opt-in workflow chooses GPW for valence or GAPW for all-electron
calculations. It scans EPS_SCF, REL_CUTOFF, CUTOFF and, for periodic GPW,
the reciprocal mesh in sequence. It keeps each accepted setting and requires
two consecutive changes within tolerance for the chosen energy or maximum
force component. Inspect diagnosis.json for a failed calculation or exhausted
budget. Only a successful sequence produces recommended.inp. Verify basis
convergence, finite-size effects and coupling between numerical parameters
independently. The procedure does not choose a functional or infer a spin
state from the geometry.
