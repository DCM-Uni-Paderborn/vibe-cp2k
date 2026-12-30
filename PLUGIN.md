# vibe-cp2k · desktop integration

[Open Workflows and use the scientific protocols](#desktop-workflows)

Install the wheel into the Python 3.12 environment shared by the two applications. Quit and restart
both applications after installing or removing it.

```sh
python -m pip install ./vibe_cp2k-1.5.0-py3-none-any.whl
python -m pip check
vibe-cp2k --doctor
```

The plugin checks installed entry points and host APIs. Restart both applications after
upgrading. Use the JSON report from `--doctor` to check each feature individually.
`cp2k.routes` lists the selected binaries. `cp2k.optional_setup` suggests
environment variables for missing optional capabilities. Set
`CP2K_TBLITE_EXECUTABLE` or `CP2K_MIMIC_EXECUTABLE` for separate builds.
The plugin also recognizes `$CP2K_ROOT/cpu-tblite/cp2k.psmp` and
`$CP2K_ROOT/cpu-mimic/cp2k.psmp`. Confirm shared libraries are available.

In the fields panel select **QVF file** to open fields from any supported engine.
The file supplies its own structure and cell. Review the engine and field
selection before preparing a new calculation.

| Feature | Required support |
| --- | --- |
| `sketcher_writer` and `viewer_input` | Input generation with Sketcher and Viewer. Use `vibe-cp2k-sketcher` on releases without automatic writer discovery. |
| `sketcher_panel` | Sketcher job settings and the engine input panel |
| `viewer_panel` and `viewer_launcher` | Viewer engine panel and local launcher registries |
| `viewer_fields` | Viewer field providers for electronic structures and MD frames |
| `viewer_trajectory_import` (top level) | Optional early file handling, directory metadata and browser drops |
| `qvf_cp2k` and `qvf_spinors` | QVF CP2K converters and support for both `x_cp2k.spinors` and `x_vibyverse.spinors` |

The `viewer_public_hooks` report lists each public Viewer operation separately.
The integrated desktop requires all four. An older host can still open ordinary
archives and run standalone commands. The plugin never calls private controllers.

| Hook in `vibeviewer.engine_plugins` | How the plugin uses it |
| --- | --- |
| `watch_state` | Observe field selections and MD frames for the lifetime of the app |
| `adopt_reader` | Open converted results alongside other documents |
| `refresh_view` | Render and push an updated scene once |
| `clear_field_surfaces` | Remove CP2K surfaces and outlines or explicitly replace a built-in Bloch orbital |

Each provider owns a separate group of surfaces. Exceptions from the host
are reported directly, so an operation always runs at most once.

The public host releases pinned in [the installation instructions](README.md) lack the
additional panels, launcher and field registry. Keep existing API-enabled host builds
when upgrading. Installing the plugin does not change host files. Install only trusted
wheels. Plugins run Python and UI code with the user's permissions.

CP2K, basis sets, potentials, MPI and vq are separate prerequisites for running jobs. Set
CP2K_EXECUTABLE, CP2K_DATA_DIR and CP2K_MPIEXEC if the executables and data cannot be located
automatically. Register the absolute path of the installed `vibe-cp2k-runner` as the local vq
program `cp2k` for hybrid launches, or use the suite's existing launcher and results hook. Do not
register an arbitrary CP2K binary as the hybrid launcher. The suite already has this setup. Use only
trusted templates and inputs.

Select **CP2K** in the Sketcher input panel or Viewer calculation dialog. The default source uses
the current geometry. Pause an animation before choosing a frame. The expert editor reads the
installed engine's XML catalogue. Preview and export do not submit a job. Verify the cell, charge,
spin, method, data and resources. A parser check cannot establish that a method or potential is
physically appropriate. The MPI rank count times OpenMP threads per rank determines the total CPU
request.

For analysis, open a QVF containing a GTO or Bloch wavefunction, a linked electronic trajectory, or
scalar grids. A coordinate-only XYZ trajectory contains no electronic wavefunctions. Field
availability depends on the stored data. Full spinor analysis requires complex coefficients and the
optional QVF profile. The [automatic writer](API.md#wavefunction-output) checks
the selected build. Portable output reconstructs the optional AO density in
Python and requires MO_KP SPINORS for full spinors. Check the selected build and
spinor executable with `vibe-cp2k --capabilities`. To override a specific route, set
`CP2K_SPINOR_EXECUTABLE`, `CP2K_SIRIUS_EXECUTABLE` or `CP2K_TORCH_EXECUTABLE` to the
appropriate absolute path. Existing QVF data can be evaluated without launching
CP2K.

The generator reads the XML reference of the selected SIRIUS executable before
offering per-atom starting moments. Noncollinear input with site moments needs
a CP2K build that exposes `FORCE_EVAL/PW_DFT/SITE_MOMENT`. Check `site_moments`
in `vibe-cp2k --capabilities`. If that extension is missing, a saved noncollinear
configuration is rejected to avoid running a paired calculation.

To remove the integration, run `python -m pip uninstall vibe-cp2k` after any running jobs have
finished. The host applications and existing calculation data remain installed. Reinstall the wheel
and restart to enable the extensions again.

### Checking the local scheduler

With the extended hosts and an active local scheduler, run
`python integration/local_jobs.py paired` to submit four small water calculations.
This checks two MPI and thread layouts in CP2K and both the pinned container
and script routes in vibe-qc. The test reopens the sketch, checks the job
directories and engine labels and reads the resulting wavefunctions.

`python integration/local_jobs.py orca` submits one additional water single
point only when a local ORCA installation is registered under `orca` in the
scheduler. Use a licensed installation with `orca_scf` or `orca_leanscf`
next to the executable. The latter is present in ORCA 6.0.0.
The test checks normal termination, the energy range and the geometry imported
by the Viewer. These commands leave results in the scheduler. For an offline
field check, `python integration/local_switch.py water.vsk water.out spinor.qvf`
takes a saved sketch with the four paired jobs, an existing ORCA result with
orbital data and a CP2K spinor trajectory with at least two frames.

For ORCA 6.0.0, export the water check separately. Sketcher's standard
`JSONPropFile` request is unsupported in that version. This example omits
only that request and leaves the scheduler and the normal writer unchanged.

~~~sh
python integration/local_jobs.py orca60-input > water.inp
# On the machine with ORCA, inside a CPU allocation where required:
orca water.inp > water.out
orca_2json water.gbw -json
~~~

Use the converter from the same ORCA installation. Open `water.out` with
`water.json` beside it so the Viewer can load the orbitals and compute ELF.

## Using unmodified applications

Sketcher 1.0.1 discovers the document extension after wheel installation.
Inspect it and, if you trust this installation, enable it explicitly and
restart Sketcher. Check the permission again after upgrades.

```sh
vibe-sketcher extensions info vibe-cp2k
vibe-sketcher extensions enable vibe-cp2k
vibe-sketcher extensions list
```

Choose **Preview CP2K input** or export **CP2K input**. For several
structures enter a species or periodic structure ID. The settings field
takes JSON as described in [the API guide](API.md). To withdraw permission,
run `vibe-sketcher extensions disable vibe-cp2k` and restart Sketcher.
The separate workbench below needs no extension permission.
In the Viewer workbench, expand **Calculation results** to select a series
or matrix from a QVF archive. The CLI exposes the same data with `--results`.

Run these commands from the source checkout with Python 3.12. The
pinned source archives include the Sketcher web bundle and the Viewer web extra.
Use the normal installation of CP2K with its data and MPI launcher.

~~~sh
python -m pip install -r integration/requirements-ci.txt .
python -m pip check
vibe-cp2k-viewer examples/water.xyz --jobs .
vibe-cp2k-sketcher studio --jobs .
~~~

Each command starts its own loopback session and opens Chrome. To use an
existing Sketcher file add its path after `studio`. To start manually append
`--no-browser` and open the private URL in Chrome. Keep it private. Only run
trusted CP2K inputs and models. The launcher can start processes as your user.

Choose **CP2K** in the lower right. In Sketcher select a molecule with a 3D
conformer or a fully occupied periodic structure. After changing the document
choose **Refresh structure**. In Viewer, pause a trajectory at the desired frame.
The workbench is tied to its launch file. Open subsequent files in a separate
session. For a reaction path, export the chosen geometry first. Use **Preview**
and **Check input** before **Run CP2K**. The launch regenerates the input and
rejects stale previews. The job runs directly in a fresh directory beneath
`--jobs` (default current directory). Stop the job in the panel before exiting
the server if you want to cancel it. Results open in a new Viewer. With saved
orbitals the Fields section evaluates the selected frame into a Cube there.

The unmodified releases use separate launch commands. The native engine menu,
vq, field layers in the current scene and interception of arbitrary file opens
require the host registries. `--doctor` reports these separately from
`standalone_launchers`. Installing or removing the wheel leaves the host
packages unchanged.

### Subsystem selection and physical checks

Choose **Subsystems**. Rotate the structure by dragging. Click an atom to
toggle it or enter one-based indices in the desired order. Distances use the
periodic cell. The suggested bonds are geometric estimates. Check all cuts
against the molecular topology. In QMMM, select the QM region and assign
charge, multiplicity, coupling, link pairs, cap species and scaling factors.
MIXED accepts ordered atom lists with component settings and a mixing weight.
For EMBED, use the fragment builder or a native template. Assign atoms and charges to each
component to rebuild the fragment map. Applying the selection verifies the
geometry revision and regenerates the input.

The generator, editor and preflight check for explicit conflicts in each
FORCE_EVAL. Examples include conflicting basis and potential valences, ALL
with a GTH orbital basis, and OT with k-points. The checker uses local alias
tables. It leaves external libraries to CP2K. The editor and CLI check also
report possible mismatches in XC, Poisson periodicity, k-point sampling and
RI auxiliary settings. Inputs with macros or includes require separate
review after preprocessing. Confirm the functional, valence, boundary
conditions and numerical convergence for the actual calculation.

## Guided calculations

Use the same settings in the editor and in a JSON file for the CLI.
For example, save `{"auto_setup":"Match model","run":"ENERGY"}` as
`settings.json` and run the following command.

```sh
vibe-cp2k --generate examples/water.xyz --settings settings.json > calculation.inp
```

`Match model` uses the chosen electronic method. It checks element coverage,
matching valence and auxiliary bases where required, spin, solver and
boundary conditions. `Choose GPW or all-electron GAPW` allows a switch to
all-electron GAPW when the GPW libraries lack coverage. Review the
generated comments, basis names, core grid and convergence before a
production run. `Manual` remains the default.

### Spatial fields

For isolated, restricted or unrestricted ENERGY or ENERGY_FORCE calculations set
`minimal_orbitals` to `Spatial fields`. Keep `minimal.basis` and the CP2K
output together. xTB uses the exported Gaussian basis and checks the AO
overlap metric. NDDO maps orthogonal model orbitals into the Gaussian basis
by symmetric orthogonalization. The radial functions are absent from DFTB
Slater–Koster tables. For DFTB, choose `dftb_radials` explicitly. Use
`Approximate · MIN-PBE` for an illustration or `Fitted GTOs` and supply
`DFTB_FIT` basis records in `dftb_basis`. The projection preserves
orthonormality. Its spatial detail depends on that radial model.
Inspect the QVF provenance before interpreting orbitals, density or ELF.

### Periodic structure and response

* Enter `pressure_gpa` for CELL_OPT. Blank retains the CP2K default.
  In Sketcher a primitive rocksalt MgO model defaults to a 2 × 2 × 2 mesh
  unless a mesh is supplied. Enter a blank line to break a `band_path`.
  Use PDOS for projected curves and retain the mesh data and band file
  together for QVF conversion.
* Choose `All bands and FFT grids` with the [SIRIUS adapter](PARTNERS.md)
  to include occupations and volumetric data in addition to the spectra.

* Choose `sirius_results` = `Bands, DOS and moments`. Keep `sirius.txt` and
  the DOS files with the calculation. Enter fractional mesh vertices in
  `sirius_path`, e.g. `G 0 0 0` then `X 0.5 0 0` on separate lines on an
  even grid. A path needs the full mesh and uses only the bands printed
  by SIRIUS. The spin plot projects local magnetic moments onto a plane.
* `mp2_scale` sets opposite-spin and same-spin RI-MP2 factors in that order.
  For G0W0 choose `bse` = `Singlet` or `Triplet` and `bse_solver` = `Full`
  or `TDA`. Optionally limit `bse_window` to two widths in eV (occupied,
  empty) and specify `bse_count`. A spectrum needs printed oscillator
  strengths. Directional spectra additionally need transition components.
* Active-space diagnostics use the one- and two-particle density matrices
  to obtain empty, alpha, beta and double probabilities and entropy in
  nats for each orbital pair in the solver input basis. In unrestricted
  calculations the paired spin orbitals can differ spatially.

```sh
vibe-cp2k --optical calculation.qvf --fwhm-ev 0.25 --line-shape Gaussian --polarization Average
vibe-cp2k --observables calculation.qvf
vibe-cp2k --embed-series trajectory.xyz --settings embed.json --frames 1,3-5 -o rescore
```

The optical command accepts BSE or TDDFPT records, Gaussian or Lorentzian
broadening and Average, X, Y or Z polarization. Each line is normalized
to its oscillator strength. The last example takes EMBED ENERGY settings,
a CP2K XYZ or QVF trajectory and a new directory. It computes independent
energies for selected frames, with per-frame QVF files and `energies.csv`.
Append `--embed-forces 1,3 --displacement 0.005` to request numerical
forces for atoms 1 and 3. Each selected atom adds six ENERGY evaluations per
frame. The frame directory contains `forces.csv` with the positive and negative
energies and central differences in Ha/bohr. Check grid noise, SCF convergence
and displacement dependence before using the results. These calculations
do not propagate a trajectory.

### Additional plots

**Active covariance** shows a row of the occupation covariance matrix for
one active input slot, including its variance. Select a frame to follow the
matrix on an active-space path. Slot identities depend on orbital tracking.

**Distance free energy** uses two one-based atom numbers, a distance range
in Å, a bin count and a temperature in K. The CLI accepts the same settings
through `vibe-cp2k --stream-md trajectory.qvf --settings profile.json`.

```json
{"kind":"distance","atoms":[1,2],"interval":[0,5],"bins":50,"kelvin":300}
```

Use equilibrated, equally weighted samples such as MD frames, an unbiased
PINT centroid trajectory or appropriately sampled MC states. The plot is
−RT ln P(r) shifted to a minimum of zero in kJ/mol, with minimum images on
periodic axes. Empty bins remain gaps. The histogram uses equal bin widths
without a radial Jacobian correction or bias reweighting. Inspect the bin
counts and sampling before interpreting barriers.

### Other run types

Select `run` and review the generated sections. Atom numbering starts at 1.

| Run | Settings and scope |
| --- | --- |
| BSSE | Molecular GPW or GAPW. Supply `bsse_groups` as a JSON list of atom lists, e.g. `[[1,2],[3,4]]`. For two fragments, `bsse_states` accepts charge and multiplicity pairs. The importer cross-checks the five energies when present. |
| MC | One periodic orthorhombic box. Hybrid MC or molecular moves using `sample_psf` for a repeated molecule. |
| TAMC | Quickstep with a distance `tamc_pair`, e.g. `1 2`. The importer labels hybrid trials and slow coordinates separately. A trial frame does not imply acceptance. |
| TMC | Use multiple ranks, increasing temperatures and `calculation.inp` in the working directory. Allow more than 20 seconds of wall time. One trajectory per sampled temperature. |
| EHRENFEST_DYN | Molecular GPW or GAPW, ETRS propagation, optional `ehrenfest_pulse` along X, Y or Z, time step in atomic units and dipole series. |
| NEGF | Periodic GPW at Γ with paired spins or UKS. Select Total, Alpha or Beta for the transmission and current. Set `transport_layers` to seven atom lists in order – two translated bulk cells, screening, device, screening and two translated bulk cells. Review the contact bias, Fermi estimates and `transport_window` (lower and upper energy in eV and point count). Inspect current, transmission and scattering DOS after convergence. |
| MIMIC | Isolated GPW client with an external MCL server or [coupled dynamics with GROMACS](PARTNERS.md). |

Use `CP2K_MIMIC_EXECUTABLE` to point to a separate client. Place the
partner command last, using its absolute executable path. For a trusted
MCL regression recording, match the original number of client ranks.

```sh
vibe-cp2k --mpi 4 --omp 1 --mimic-replay MCL_LOG_1
vibe-cp2k --mpi 4 --omp 1 --server-ranks 1 --mimic-server /path/to/partner
```

## Inspect CP2K results

Open the result QVF and expand **CP2K results · current frame** in the CP2K
panel. Moving the trajectory slider selects the corresponding values. The
panel requires the optional engine API. The command line exposes all rows
as JSON, including those omitted from long on-screen previews.

```sh
vibe-cp2k --observables calculation.qvf
vibe-cp2k --observables calculation-pos-1.qvf
vibe-cp2k --compare-active casci/embedded.qvf fci/embedded.qvf
```

- PINT writes a centroid trajectory, individual beads and a separate
  `PROJECT-rings-N.qvf`. The latter repeats the atom list in bead order.
  Its edges join replicas of the same nucleus. Use the centroid for new
  calculations. The importer requires synchronized bead and centroid XYZ
  files and checks CP2K gyration radii when present. Periodic coordinates
  are unwrapped relative to the centroid. Ambiguous winding or inconsistent
  frames fail the check. The ring archive and its validation require memory
  proportional to all saved bead coordinates.
- FIST and QM/MM results include force statistics for available force sets.
  RMS denotes the square root of the mean squared force magnitude per atom.
  For MD, enable **Save MD forces for analysis** to add per-frame statistics.
  Default XYZ forces use hartree/bohr. Custom force units are left to external
  analysis. Explicit QM atom indices generate standard QVF QM and MM regions.
  MACE and DeepMD record model name, element order and, for readable regular
  files under the job or data directory, SHA-256 at import time.
- Molecular RI-MP2 and RI-RPA energy terms, a single scalar G0W0 table,
  and TDDFPT dipoles and printed transition amplitudes complement the
  standard UV/vis spectrum. SCF orbitals retain their original energies.
  Request NTO grids separately to construct unrelaxed densities.
- The active-space importer checks finite integrals, particle
  number, spin channels, 2-RDM contraction and the contracted energy against
  the saved solver state and final CP2K energy. Only compare matching inputs
  and selections. The solver residual refers to the projected problem.
  Access to the CP2K socket tools and solver environment remains separate.

The optional, noncritical `x_cp2k.analysis` section holds a JSON `metadata`
member linked to the standard structure. It is an extension of this plugin.
QVF atom references in regions and bonds are zero-based. Report keys ending
in `_1based` follow CP2K atom numbering. Units appear in the numerical keys.

## All-electron density near a nucleus

For GAPW, the default CP2K density cube approximates the hard contribution.
Selecting `TOTAL_DENSITY` requests the hard and soft contributions at native
grid spacing. A finite plane-wave cutoff can still change core peaks strongly.
To sample the Gaussian orbitals directly, use a text file containing three
Cartesian coordinates in angstrom per row (without an XYZ header or elements).

```sh
vibe-cp2k --density-points points.dat -i calculation.qvf -o density.dat
vibe-cp2k --density-points points.dat -i calculation-pos-1.qvf --wf-section wf_3
```

The last column is in electrons per cubic bohr. This calculation uses the
orbital occupations and spherical Gaussian basis of a molecular, Γ-only or
complete weighted Bloch state. For a spinor state it sums both projections. Pseudopotential calculations supply valence density. The sampling
coordinates must be in the frame used by CP2K, including any translation into
the automatic box. Sampled points avoid a large uniform 3D grid.

## Excited states

For molecular GPW select **TDDFPT excitation spectrum**, choose the number of
roots and enter a list like `1, 3-4` under **NTO pairs and unrelaxed densities**.
Leaving it blank keeps the spectrum without the extra grids. The plugin requests
CP2K's native NTO analysis at cumulative threshold 0.999999 and full grid
resolution. Each retained pair writes two cubes, which can require substantial
disk space. CP2K's file names encode three digits for the root and two for
the pair. Use distinct job directories.

The QVF contains signed hole and particle orbitals, their spin labels and
printed weights λ. The unrelaxed density change on the CP2K grid is
Δρ = Σ λ (|particle|² − |hole|²). The state density is ρ₀ + Δρ. This
one-particle reconstruction uses the native TDDFPT pairs. Printed weights
have finite precision. Check individual norms and the residual integral of
Δρ via `--observables`. The importer leaves the grids unscaled. State
identity across different methods and the relative phases of different
NTO pairs cannot be inferred from these cubes.

For an orbital-relaxed determinant select molecular GPW, UKS and **ΔSCF**
set to **Reference**. Keep the restart WFN. In a separate job use the same
settings, choose **Alpha** or **Beta**, specify the occupied and virtual
indices and set the SCF guess to RESTART with the absolute reference WFN.
Compare the same geometry, basis, settings and grid with

```sh
vibe-cp2k --delta-scf ground/calculation.qvf excited/calculation.qvf -o difference.qvf
```

Check the converged occupations and spin. MOM can converge to a competing
determinant. The ΔSCF energy and density belong to that determinant and
are independent of any numbered linear-response root.

## Active spaces along a reaction

For manual open shells choose a multiplicity and specify α and β orbital
lists separately, for example `2 3 4 | 2 3 4`. One list applies to both
channels. Leave equal numbers of inactive occupied orbitals. Use a matching
CP2K two-channel socket and a client with unrestricted support. The dense
vibe-qc CASCI worker uses disjoint orbital indices for the two spin bases.
Its 63-bit masks allow up to 31 orbitals per channel and its dense limit
is 2,500 determinants. PySCF FCI and vibe-qc FCI use the CP2K client with `--uhf`.
Qiskit VQE uses the local UCCSD statevector. Multiplicity fixes the spin
projection. Check ⟨S²⟩ in the active space for spin contamination.

For existing canonical molecular wavefunctions choose **Orbitals and active
space** and select the initial orbitals. Move to a frame, then choose
**Track active space to current frame**. Confirm that the regenerated HF
basis and occupations correspond to the same orbitals. The CLI accepts one
electronic trajectory or several ordered single-point QVFs.

```sh
vibe-cp2k --track-active frames.qvf --active-indices "2 3" -o selection.json
vibe-cp2k --solve-active-path hydrogen.xyz --settings examples/active-h2.json --omp 2 -o scan
```

For the second command supply a plain multi-frame molecular XYZ in Å with
consistent atom order. An explicit box uses the input coordinates as given.
Without a box the full path is centered once. The seed comes from
`--active-indices` or `as_indices` in the settings. Omit both to select
the frontier space including singly occupied levels. Each geometry gets an
HF reference followed by the chosen embedded ENERGY calculation. At fixed
spin filling the tracker maximizes the trace overlap of the selected
subspaces using analytic cross-geometry AO integrals. It checks every
principal overlap, including in the actual embedded space. The default
minimum is 0.7 (`--min-overlap`). A nearly tied projector score at the
selection boundary, a split degeneracy or a weak overlap stops continuation.
Inspect the last verified step, include competing orbitals or refine the path.
The method follows a fixed-size subspace. Changes in spin or active dimension
require a separate selection. Per-step files remain available. On success
open `scan/active.qvf` or inspect `scan/tracking.json`.

Repeat the same command after an interruption. The path directory records
the XYZ digest, settings, seed and executable. Each completed frame has
a separate record for the HF and embedded inputs, orbital archives and
selection. Resume replays the assignments in order and checks the actual
embedded subspaces before launching another solver. A failed step is kept
in an `attempt-*` directory. Use a new directory for changed inputs.

## Force fields and trajectories

Select **FIST** on the current structure. The Lennard-Jones editor in Sketcher
and Viewer adds or replaces a row by element. Each row specifies the element,
ε in K, σ in Å and partial charge in units of e. The generator assigns the
element labels, checks total charge and uses Lorentz–Berthelot mixing.
Flexible water checks the O–H groups. For other named atom types choose
**CHARMM PSF**, supply absolute paths to a text PSF (free format or PSF EXT)
and a CHARMM parameter file, and preserve the PSF atom order in the current
structure. The plugin obtains types and connectivity from the PSF. Check
the mapping, especially for custom masses and same-element permutations.
Keep both files available to CP2K. Other force fields can use Custom MM.

With the **amber** extra, select **AMBER topology** for an existing
additive PRMTOP or **Amber14 from PDB** to type an ordered, complete PDB
using the Amber14 and TIP3P templates bundled with OpenMM. Keep the PDB in
the same atom order as the structure. Coordinates always come from the current
structure in the editor. The generated PRMTOP is cached locally with a key
derived from the source bytes and library versions. Keep it accessible to
CP2K or generate a separate, permanent topology with the command below.

~~~sh
vibe-cp2k --parameterize prepared.pdb -o prepared.prmtop
~~~

Supply protonation states and hydrogens in advance. The typing tool cannot
infer arbitrary ligand parameters from an XYZ geometry. Check all assignments,
especially permutations of the same element. The editor checks charge, atom
order by element, explicit bonds and uniform 1–4 divisors on active torsions.
It screens bond lengths outside 0.35–3.5 Å for obvious order errors. Use
Custom MM for unusual bonds, mixed 1–4 rules or nonstandard topologies.
Check the cutoff and mesh convergence for periodic systems. For isolated
calculations set the cutoff to cover all required pairs.

**Record FIST energy terms** requests verbose native force diagnostics.
For single points and MD the analysis retains printed terms in kcal/mol
and the available Ewald diagnostics in Hartree. The printed terms have
limited precision and need not sum to the total. Use **Save force vectors**
for optimization and MD, **Save MD velocities for VACF** for MD, and full
analytical or numerical stress for periodic runs. A variable-cell run with
automatic stress uses the analytical tensor. QVF carries complete arrays in
`x_cp2k.analysis`. Forces are in Hartree/bohr, velocities in Å/fs. Stress is
positive in tension, in GPa. Pressure is minus one third of the trace.
The MD stress stream can include a kinetic contribution. A repeated final
optimization geometry does not create a new convergence measurement.

Open the trajectory and expand **Trajectory, spectra, spin and convergence**. Select a
quantity and press **Plot**. Frame numbers here start at one. Use the
trajectory control to move the history cursor or update the projected
force arrows. A, B and C lengths, angles and volumes use the cell at each
frame. The MD summary suggests a discard count by maximizing effective
samples over candidate starts in the first half of the interval. Its
standard error uses a paired positive-sequence autocorrelation estimate.
Inspect stationarity and sampling length before using these estimates.

To continue a FIST MD job, use **Submit MD restart** in Viewer. The
staged job retains the checkpoint XYZ and cell. Use the original segment
followed by the newly archived frames. The join checks the preceding step,
energy, positions, cell and time, and requires compatible saved quantities.

~~~sh
vibe-cp2k --join-restarts first.qvf continued.qvf -o joined.qvf
~~~

Position, force and velocity histories are spooled to disk during import.
Allow scratch space for the raw vectors. For long runs use the
[large trajectory controls](#large-md-trajectories) below.

For RDF select elements, atom numbers such as `1-3,7` or `*` for all
atoms. Self pairs are excluded. Fill **Molecules** with `size 3` for repeated
three-atom molecules or `1-3 | 4-6` for explicit groups covering all atoms.
RDF and coordination then exclude all intramolecular pairs and normalize by
the number of remaining ordered pairs. For MSD, VACF and Green–Kubo use
`*` with these groups to track centers of mass. Groups must be compact
within half the periodic cell. Standard atomic weights are used by default.
For isotope or repartitioned masses pass one mass per atom in the JSON
`masses` array with the `molecules` selection. Drift removal subtracts the
mean motion of the selected particles. With saved velocities and fixed 3D
sampling, `D_vacf_m2_s` is the running trapezoidal integral of the velocity
autocorrelation divided by three. Check the plateau and sampling uncertainty.

The RDF uses the volume of each 3D periodic cell and a common radius within
half the smallest cell height. Coordination numbers count neighbors inside
the outer bin edge. MSD and VACF average over atoms and time origins.
Save often enough to resolve boundary crossings and velocity changes.
Unwrapping assumes the nearest image between samples. Without stored
velocities the VACF uses forward differences. Select an independently
verified diffusive lag interval in fs for the 3D Einstein estimate D.
A fit to a short or ballistic trajectory has no predictive meaning.
The fit requires fixed cells. The symmetric Einstein diffusion tensor is
reported in the Cartesian frame and its trace divided by three gives D.
A block standard error is available only for at least four disjoint blocks
each spanning at least four times the largest fitted lag. Up to 16 blocks
are used. Check stationarity and block independence before quoting errors.
An unphysical slope or tensor is retained for diagnosis.

The CLI prints JSON. The optional settings file uses a zero-based start
and an exclusive stop. The following example assumes a water trajectory.

```sh
vibe-cp2k --analyze calculation-pos-1.qvf
echo '{"kind":"rdf","species":"O","pair":"H","bins":80}' > rdf.json
vibe-cp2k --analyze calculation-pos-1.qvf --settings rdf.json
echo '{"kind":"transport","species":"O","start":10}' > transport.json
vibe-cp2k --analyze calculation-pos-1.qvf --settings transport.json
```

Other settings include `{"kind":"forces"}`, `{"kind":"series","auto":true}`,
and, for transport, `fit` as a pair of lag times and `drift` to remove the
unweighted mean motion of the selected atoms. Analysis reads trajectories
into memory. Use the Python functions in `vibe_cp2k.dynamics` directly for
arrays from other sources.

For elastic response, run matched small homogeneous strains of both signs
about the same reference structure. Keep the treatment of internal coordinates
consistent. Provide a whitespace-separated table with six dimensionless
engineering strains (doubled tensor shear) followed by six tensile stresses
in GPa, each in xx yy zz yz xz xy order. `vibe-cp2k --elastic-fit strain.dat`
fits all 36 coefficients and a residual stress intercept. It reports the
residual and asymmetry without imposing crystal symmetry. Check strain
convergence and reference equilibrium independently. NPT fluctuations do
not supply this controlled strain series.

### OpenFF ligands

Install the extra in the Python environment running Sketcher and Viewer.
It includes RDKit, OpenFF Toolkit, Interchange, NAGL, OpenMM and ParmEd.
NAGL uses PyTorch and the packaged AM1-BCC 1.0.0 charge model.

~~~sh
python -m pip install './vibe_cp2k-1.5.0-py3-none-any.whl[ligand]'
vibe-cp2k --parameterize ligand.sdf -o ligand.prmtop
vibe-cp2k --parameterize host.pdb --ligand ligand.sdf -o complex.prmtop
~~~

Under **FIST → MM potential**, choose **OpenFF ligand** for an ordered
SDF or MOL file. Choose **Amber14 + OpenFF** for a complete host PDB
followed by the ligand atoms. Use absolute paths and set the total system
charge. The current structure supplies the coordinates. Each SDF record
adds one distinct molecule in file order. Do not supply multiple conformers
as separate records unless each represents another molecule in the system.

Include bond orders, formal charges, explicit hydrogen atoms and defined
stereochemistry. Verify protonation and the order of atoms of the same
element. The generator uses openff_unconstrained-2.3.0.offxml and its
charge model. Check the chemistry against the force field's domain of
applicability. A successful assignment alone cannot establish accuracy.
Missing parameters and unsupported charge assignments stop generation.
For a metal center, radical, covalent link to the host or other unsupported
chemistry, supply a separately validated complete AMBER topology or use
Custom MM. A plain XYZ file lacks the required connection table.

### Large MD trajectories

In a Viewer with `viewer_panel` and `viewer_fields` enabled, choose **Open a
file from disk**. Enter a single local path or click **Browse chemistry
file**. Timed CP2K XYZ trajectories and CP2K MD QVF archives open with
disk-backed playback. The regular slider and play buttons work as usual.
The CP2K panel shows frame number, time, potential energy and cell volume
when available. Electronic trajectories also support field evaluation
at a selected frame. Orbitals are read from the original archive on demand.

When `vibe-cp2k --doctor` reports `viewer_trajectory_import` as true, the
Viewer also calls the plugin before its default file reader. Use
`vibe-viewer open joined.qvf`, open a folder, enter a wildcard such as
`run/*-pos-1.xyz` in the path field, or drop files into the 3D window.
The directory preview counts sections while keeping up to eight entries.
Directory searches skip timed CP2K velocity and force XYZ companions.
The host still controls scan limits, duplicate detection and other formats.

The local development Viewer implements the optional version 1
`vibeview.trajectories` registry. The CP2K factory supplies `open_path`
and `summary` (returning `None` for normal host handling), `candidate`
for additional directory entries, `auxiliary` for non-geometry files,
and `browser_script` to install drop handling before the host's default
reader. On older Viewers these routes use the default reader and can
require more memory. Use the regular chooser or the command below instead.

Local paths avoid copying a file and pick up a matching
`PROJECT-N.cell` beside `PROJECT-pos-N.xyz`. The 3D browser picker and
drop handler transfer QVF and XYZ files in acknowledged blocks of at most
384 KiB, one file at a time. They can only read the selected files.
For an explicit cell, velocity or force
file use **Trajectory, spectra, spin and convergence → Large trajectory · stream from
disk → Open for playback**. The same panel can run an analysis without
loading the file into a scene.

For a Viewer without the plugin registries, start geometry playback directly.

~~~sh
vibe-cp2k --join-restarts first.qvf continued.qvf -o joined.qvf
vibe-cp2k --view-md joined.qvf --viewer-port 8080
vibe-cp2k --validate-md joined.qvf
echo '{"block":64,"cell":"calculation-1.cell"}' > playback.json
vibe-cp2k --view-md calculation-pos-1.xyz --settings playback.json
~~~

For CP2K MD, PINT and i-PI archives, `--validate-md` checks the original
member sizes and SHA-256 digests, frame counts, step order and linked
orbital geometries. It runs the public QVF validator on successive windows.
Memory depends on one window or one electronic frame. Temporary indexes
and frame-aligned JSON columns use disk space. This mode handles the CP2K
trajectory layout. Use the QVF validator directly for other kinds of QVF.

Open the full printed loopback address in a browser. Keep it private as it
contains the Viewer session token. The playback settings accept
`block`, `persist` and the XYZ options below. Run
`vibe-cp2k --index-md joined.qvf` to prepare a persistent index.
Local inputs of at least 8 MiB use it by default. Smaller files use a
temporary copy unless requested explicitly. The first open hashes the input
and index with SHA-256. Local files owned by the user and writable only by
the owner can reuse a digest when the device, inode, size, modification and
change timestamps match. Set `VIBE_CP2K_VERIFY_CACHE=1` for a fresh byte
check each time, especially on shared filesystems. In the
large trajectory panel use **Pause indexing** and reopen the same input
with the same settings. Incomplete spools resume at a verified block.
Compressed streams may require reading the prefix again. In the Viewer,
select the same file again to resume an interrupted browser upload of at
least 1 MiB. Use the same browser profile and origin (including the port).
Resume requires local storage and Web Crypto. The browser and server
check the previous blocks before sending the remaining bytes. Cancel removes
the partial file. New resumable uploads discard inactive checkpoints older
than 24 hours. Smaller files use a temporary copy.
 Allow roughly
`8 × frames × (3 × atoms + 2)` bytes on disk plus 72 bytes per frame for cells.
Set `VIBE_CP2K_CACHE` to choose the scratch directory. Temporary files are released when the reader closes. Persistent data
remains in `frames/`. While indexing, allow for an additional copy of the
geometry spool. Remove unused indexes only after the readers close. Keep the original in place for streaming analysis.
An upload also needs space for a temporary copy of the input. Electronic
archives require an on-disk index for ZIP entries, frame links and section
descriptors. The displayed geometry is a temporary view. Keep the original
for exporting the complete calculation. Set `VIBE_CP2K_NATIVE_OPEN=1` before
starting Viewer to restore its full reader for editing and bulk operations.
Memory is bounded with respect to the number of frames for fixed atom
count, block size, data per frame and number of open files. Each open
trajectory needs its own resources. The launcher page retains its upload
limit of 512 MiB. Use a local path for larger files.

The join accepts two or more original CP2K MD QVF segments in order. At
each boundary it keeps one copy of a repeated step after comparing time,
energy, positions, cell and any saved vectors. For a first step immediately
after the preceding run it checks the saved checkpoint digest and time
interval. Gaps, mismatched models, changed atom order, incompatible saved
columns, edited archives and failed checksums stop the join. A new
destination is required.

For electronic MD, both segments must include the same boundary frame.
The join keeps the first copy and checks the second, including its hashes.
It checks each linked structure against the coordinates and periodic cell,
preserves wavefunction and extension members and adjusts the zero-based
frame indices. A missing link, mixed representations or conflicting names
stop the join. Electronic continuity of the states still requires physical
assessment. The join does not rotate orbitals.

The join uses temporary disk space beside the destination for metadata,
SQLite indices and the new ZIP64 archive. Keep the inputs accessible until
the command finishes. At fixed atom count, block size, observables and
per-frame payload, working memory for import and joining is independent
of trajectory length. Field calculations also need memory for a single
electronic frame and its grid. The general QVF validator can still require
memory proportional to archive size.

### Streaming MD analysis

Use the same **Large trajectory · stream from disk** control and enter
the absolute path. Analysis also works without opening playback. For a force projection
select the desired first frame. Ring projections still need the regular reader.

~~~sh
echo '{"kind":"series","observable":"temperature_K","points":512}' > history.json
vibe-cp2k --stream-md calculation-pos-1.qvf --settings history.json
echo '{"kind":"transport","species":"O","block":128,"max_lag":64}' > motion.json
vibe-cp2k --stream-md calculation-pos-1.qvf --settings motion.json
echo '{"kind":"rdf","species":"O","pair":"H","molecules":"size 3","cell":"calculation-1.cell"}' > water.json
vibe-cp2k --stream-md calculation-pos-1.xyz --settings water.json
~~~

Use a regular single-trajectory QVF v1 archive or CP2K XMOL positions in
angstrom with step, time in fs and energy in Ha. For XYZ supply a matching
`cell` file or three row vectors in angstrom. For isolated transport set
`nonperiodic` to true. Optional `velocities` and `forces` are paths to
synchronized CP2K XYZ histories in atomic units. Check units before using
these files. The XYZ comments do not specify units. Side files must have
the same frames, steps and times. The default observable is `potential_Ha`.
The XYZ reader also supports `step` and `time_fs`.

* The JSON frame interval uses zero-based `start` and exclusive `stop`.
  The Viewer uses one-based frame numbers. Scalar moments use every
  nonmissing sample. At most `points` samples are displayed (default 512).
  Use the regular reader for automatic equilibration and effective sample counts.
* `rdf` includes coordination, using a common shell grid across all frames.
  With variable cells and no explicit radius, the reader scans the cells
  first. `forces` returns the RMS and maximum vector magnitude with frame
  and atom indices, or the selected vectors for a single frame.
* `transport` uses every time origin up to `max_lag` saved-frame intervals
  (default 64). Set `fit` in fs within that window. Choose a lag long enough
  for the physical process. Molecular centers use the Viewer mass table or
  an explicit `masses` array. The fit, drift and sampling requirements above
  still apply. The computational cost grows with the requested delay range.
* At fixed atom count, `block` (default 64), delay range, plot points and
  RDF bins, workspace is independent of trajectory length. The reader
  checks the hashes of consumed QVF members, including data outside the
  selected interval. The ZIP index uses temporary disk space.
  Full imports with the native reader and validation of complete archives
  can require additional memory.

## PINT and i-PI

For a completed CP2K calculation run
`vibe-cp2k --import-pint calculation.out -i calculation.inp` beside the
centroid and bead histories. The importer refuses inconsistent steps,
atom order, cells and gyration data. It writes centroid, ring and
individual bead archives and preserves existing outputs. Repeat after
interruption to resume the PINT spool. i-PI reads the property table and
beads in lockstep. Select the same inputs in the same order to resume from
the last complete batch. Each checkpoint records the position of every
input stream and the checksums of the partial output arrays. An input
change starts a separate import. A completed archive is never overwritten.

PINT centroid and bead XYZ files may be plain, gzip or bzip2. Keep just
one copy of each. The same compression options apply to i-PI XYZ files
and property tables. The importer accepts triclinic `CELL(abcABC)` in
the conventional orientation with angles in degrees. Specify angstrom,
bohr or atomic_unit for both positions and cell. Headers can reorder
step, time in fs, potential and kinetic_cv in hartree and temperature in
kelvin, and include extra scalar columns. Ambiguous rings spanning half
the cell in fractional coordinates require unwrapping before import.

Use `vibe-cp2k --stream-md calculation-rings-1.qvf --settings history.json`
with `{"observable":"mean_gyration_A"}` in history.json, or choose
`gyration_A:1` or `mode_1_rms_A`. The two gyration queries also work on
earlier archives with per-frame JSON arrays. Long runs store numeric series
as typed binary members. The original manifest, lengths and digests are
verified. Full QVF validation covers every frame in windows targeting
1 MiB of binary data, with at least one frame per window. Short archives
use a single full validation pass.

PINT reports per-mode RMS displacements. Each nonzero Fourier mode
combines its complex conjugate once. Their squared amplitudes sum to the
atom-averaged squared gyration radius. Select **Bead projection** for the
displacement from the centroid at a frame. The virial total combines
the printed virial kinetic and potential energy estimators.

For trusted local inputs, install the optional ipi package and put i-pi
on PATH. Set the Unix socket address and CP2K DRIVER HOST to the literal
{{SOCKET}}, with PREFIX ipi and UNIX. Supply absolute data paths and a
new output directory. For a single-system Unix checkpoint use
`--ipi-extend` with the number of additional steps. The driver creates a new
socket and leaves the original checkpoint untouched. For headerless unit-stride
continuations keep the matching server.xml next to the property file. The
importer verifies step numbers, units and the bead count.

```sh
vibe-cp2k --ipi server.xml driver.inp --clients 2 --omp 1 -o run
vibe-cp2k --ipi run/RESTART driver.inp --ipi-extend 20 --clients 2 --omp 1 -o continued
vibe-cp2k --ipi-beads run/water.properties run/water.positions_0.xyz run/water.positions_1.xyz -o rings.qvf
```

The importer needs equally sampled step, time{femtosecond}, potential,
kinetic_cv and temperature{kelvin} columns in this order and all bead XYZ
files in index order starting at zero. Use orthogonal cells, angstrom
position and cell units, and a 3D periodic system with compact rings.

## Model checks

`vibe-cp2k --validate-models reference.json` reports component-wise RMSE,
maximum absolute deviations and pass/fail for each archive. The command
returns a nonzero status on failure. A reference file contains a
`reference` description, `stress_sign` set to `tension-positive`, tolerances
named `energy_Ha_per_atom`, `force_Ha_bohr` and `stress_Ha_bohr3` in
`tolerance` and a list of `samples`. Each sample supplies `archive` (relative
to the manifest), `method`, `model_sha256`, ordered `symbols`,
`positions_A`, `cell_A` (row vectors), `energy_Ha`, `forces_Ha_bohr` and
the full 3 × 3 Cauchy tensor `stress_Ha_bohr3`. Use matching periodic
geometries. These comparisons test the interface and unit conventions.
Assess the model's scientific accuracy on separate reference data.

Generate example references using the two checksum-pinned CP2K test models
and an appropriate `CP2K_TORCH_EXECUTABLE`. The MACE case requires ASE and a
PyTorch version with TorchScript loading (tested with 2.13). DeepMD uses
`DEEPMD_C_LIBRARY` or the library beside that executable. Both cases check
derivatives by finite differences before comparing CP2K against direct
model calls for three strained geometries.

~~~sh
python integration/model_references.py validation MACE
python integration/model_references.py validation DeepMD
vibe-cp2k --validate-models validation/MACE/reference.json
~~~


`vibe-cp2k --model-info MODEL` inspects TorchScript ZIP metadata without
loading executable objects. Recognized MACE and DeepMD exports can supply
the element order automatically. Confirm the type mapping in the generated
input. For the tested Cu model and CP2K Torch revision 42191ad0, the
generator replaces an incompatible analytical virial request with numerical
stress and records the reason in the input. Verify compute costs.

`vibe-cp2k --compare-models one.qvf two.qvf` checks matching atom order,
coordinates and cells before reporting population spreads in forces and
stress. Ensure common energy reference levels before interpreting energy
ranges. Model disagreement is a diagnostic, not a calibrated error bar.

## Coupled calculations

In QMMM mode use **List atoms from current frame**, select atoms, then
**Apply selection**. Check QM charge, multiplicity and indices. List
covalent boundary bonds as two one-based indices and an explicit IMOMM
alpha for each cut. The generator assigns the QM end and rejects
intra-region links. Inspect the MM charges at the boundary. The reported
MM remainder subtracts CP2K's printed combined QM and coupling energy
from the total and is limited by the printed precision.

With a CHARMM PSF and parameters or an AMBER topology the region editor
uses the bond table. `qm_boundary` defaults to `Manual`. `Auto links` fills
missing C–C cuts with H caps and IMOMM alpha 1.38. Review bond orders.
Alternatively, choose `qm_caps` = `From geometry · C N O S Si P` after
checking that each cut is a single bond. This estimates the IMOMM ratio from
the initial minimum-image separation and a target X–H distance. Provide
explicit scales for other cuts. `Auto links and integer charge`
infers the QM charge only if the selected partial charges sum to an integer.
`Auto links and balance charges` uses the requested QM charge and adjusts
new boundary MM charges by the smallest squared change subject to the
charge sum, without reversing or increasing their magnitudes. Review
the generated scales and the physical choice of the boundary. Each cut needs one link. For each boundary MM atom the FIST
factor scales its classical charge and the QM/MM factor scales that
result for embedding. Both MM sums plus the selected quantum charge
must match the total. For other potentials check the distance-based
suggestions against the original topology.

MIXED accepts two JSON component settings objects and a first weight w
for w X + (1 − w) Y. Choose **Add component** or supply additional
settings in the JSON array `mix_more` and all weights in `mix_weights`,
for example `0.2 0.3 0.5`. Give one nonnegative weight per component,
with sum one. Use a common structure and consistent energy references.
Choose ENERGY, ENERGY_FORCE, GEO_OPT or MD (NVE or NVT). Retain the
mixing energy log next to the trajectory. The importer matches component
energies to saved steps and checks the weighted sum.

For EMBED ENERGY, define `embed_indices` as disjoint one-based atom lists
covering the system exactly once. Supply integer `embed_charges`. Select
one or more fragment numbers with `embed_cluster`, e.g. `1 3` out of four.
The remaining fragments form the environment. The default cluster is the
last fragment. `embed_multiplicities` takes a JSON list in fragment order.
Open-shell fragments use aligned high-spin coupling. Match the total spin. The generator creates
the environment, cluster, full-system reference and higher-level cluster
evaluations. The two cluster calculations have the same default model.
Choose a different cluster treatment explicitly in `embed_high`.
The default basis is cc-TZ with RI_TZ auxiliary functions. The generator
requires matching element data. Use `embed_settings` to change the common
Quickstep model and optional `dens_conv_int` and `dens_conv_max` thresholds.
Test convergence for the actual system. EMBED also accepts an existing native
input and an ordered JSON list of one-based atom lists for each
component. The main and component Cartesian coordinates and simple
cells are replaced. Preserve every fragment mapping and subsystem order.
A single-point report lists the evaluations in each replica log in
execution order. Repeated evaluations need not be distinct subsystems.

## Reproducible jobs

~~~sh
vibe-cp2k --archive-job calculation.inp -o portable
vibe-cp2k --verify-job portable
cd portable
vibe-cp2k --mpi 2 --omp 1
~~~

The new directory contains a runnable `calculation.inp`, copies of the
input sources, the referenced basis, potential, PSF, parameter and model
files and a SHA-256 inventory in `cp2k-job.json`. CP2K expands the input
twice, before and after relocation. The two native echoes must agree after
path substitution. `effective.inp` is the diagnostic echo including defaults.
Run `calculation.inp`, since some defaults cannot be read back as input.
Check permissions before sharing original inputs or third-party models.
This operation is local. No executables or credentials are required in the bundle.

The exporter handles plain `@SET`, variable substitution, nested
`@INCLUDE` relative to the run directory and separate `@IF` / `@ENDIF`
blocks. The latter accept CP2K's lexical `==` and `/=` comparisons and
zero or empty conditions. Only active branches contribute dependencies
and select the CP2K build. Flatten nested conditions before export.

Quickstep archives include the default `BASIS_SET` and `POTENTIAL`
libraries for kinds that use them. For DFTB, the exporter copies the
Slater–Koster list, its named pair files and explicit `SK_FILE` pairs.
Keep the list and pair files directly in the parameter directory.
The exported `PARAM_FILE_PATH` points to the local copies. Missing
tables, conflicting basenames or unsupported directives stop export.
Check other modules for implicit dependencies and stage directory-based
external models separately. Model binaries are compared by digest.

The program record covers the executable, the suite launcher when used
and the loaded `libcp2k` when reported by dyld or glibc. A static build
has no separate CP2K library. A managed MD run also records checkpoint
hashes with `--no-qvf`. A package or build change requires a fresh
verification of the original calculation. Keep old records with their runs.

For ordinary `calculation.inp` MD runs the launcher also writes a lightweight
record referencing local files. Completed managed runs add restart and
wavefunction digests. The restart action checks available records before
staging files. Missing capabilities, solver or executable changes and altered
material files require review. Older jobs without a record retain the legacy
restart checks. An interrupted calculation may have no final checkpoint digest.

## Independent numerical checks

`integration/magnetic_reference.py` compares full and reduced collinear
meshes. `integration/electronic_restart.py` checks occupied projectors and
fields after a restart. Pass `--crossing h4-crossing.inp` to compare a split
and uninterrupted H4 trajectory. `integration/model_quickstep.py` takes
the reference JSON from `integration/model_references.py` and an empty
output folder. It calculates separate PBE single points on each saved
geometry and reports relative energies, force and stress errors. The
unstrained frame sets the energy zero for each fixed composition.
These small Γ-point cases test the workflow. Converge basis, k mesh,
electronic temperature and grid independently for quantitative validation.

## Response and advanced workflows

### Linear response and Hubbard parameters

Select Quickstep and `LR` for NMR or open-shell EPR. Keep the project
`SHIFT` or `GTENSOR` data with the output. The Viewer plots isotropic
shielding, anisotropy and principal g values. For `MTLR` enter one atom
index and angular momentum per kind in `mtlr_sites`, e.g. `1 1` for a p
shell on atom 1. Use unrestricted diagonalization and choose LOWDIN or
TENSORIAL populations. Optional initial `hubbard` rows contain element,
L, U−J and optionally J in eV. The default seed is 0.08 and 0.001 eV.
Inspect U, J and U−J versus iteration for each response site. For a
complete converged calculation, use the matching original input and log.

```sh
vibe-cp2k -i calculation.inp --fit-hubbard calculation.out > fitted.inp
```

The generated ENERGY input retains the geometry and supplies the fitted
parameters for each target KIND. The plot is a convergence check. Assess
transferability separately for each coordination environment.

### Model files

Use trusted model files only. Registration reads metadata without executing
model code. The external runtime loads the file when CP2K runs.

```sh
vibe-cp2k --register-model water water.nequip.pth --model-family NequIP
vibe-cp2k --list-models
vibe-cp2k --stage-model water ./inputs
```

Use `@water` in the model field for an installed pin. The default library
is `$XDG_DATA_HOME/vibe-cp2k/models` or `~/.local/share/vibe-cp2k/models`.
Override it with `VIBE_CP2K_MODELS`. Names are immutable. Use a new name
for updated weights. The local launcher stages and verifies the digest
before running. When copying a deck to another computer, include the
digest-named file printed by `--stage-model`. NequIP and Allegro use
`&NEQUIP` with the respective MODEL_TYPE. These presets assume eV and Å.
Check the deployed atom order, units and model compatibility. For SKALA,
choose Quickstep and XC = SKALA, then specify a registered `.fun`, a model
path, or SKALA for an installed model. This needs a compatible LibTorch
build and the matching weights. Models are not distributed in the wheel.

### Polarization and adaptive regions

In FIST MD with Lennard-Jones parameters add `polar_shells` lines such
as `O -0.5 0.1 40`. The values are shell charge, mass fraction and spring
coefficient in eV/Å². The existing charge is the sum of core and shell.
For virtual sites enter `B C D wBC wDC charge`, e.g. `2 1 3 0.2 0.2 0`.
CP2K appends a massless site at C + wBC (B − C) + wDC (D − C). Supply
unwrapped parents. Sites have no LJ well and contribute to total charge.
The preset does not infer a bonded topology or intramolecular exclusions.
Use a parametrized force field and appropriate integration time step.

For QM/MM use `qm_atoms` as the permanent core, `qm_charge` as its
charge and `qm_groups` rows such as `0 4-6` (charge and whole molecule).
Provide disjoint groups and leave an MM environment. Entry and exit
radii in Å refer to the nearest core–group atom pair with minimum images.
The initial snapshot uses the entry threshold. For a trajectory use

```sh
vibe-cp2k --adaptive-series md.qvf --settings qmmm.json --frames 1-4 -o partitions
```

The selection uses every preceding frame for hysteresis. `regions.jsonl`
and the per-frame ENERGY or ENERGY_FORCE results retain the assignments.
This is snapshot re-evaluation. There is no continuous adaptive force or
energy-conserving on-the-fly repartitioning inside CP2K.

### Enhanced sampling

For MD choose Multiple CVs or Well-tempered. In `cv_rows` put one CV
per line, e.g. `distance 1 2 0.1` and `angle 2 1 3 0.15`. Torsions take
four atoms. Widths are in bohr or radians. For Umbrella replace the width
by target and K, e.g. `distance 1 2 1.8 0.1`. Generate each window at its
own target. The CP2K restraint energy is K times the squared displacement
in atomic units, with no factor of one half.

`vibe-cp2k --free-energy analysis.json` accepts the following input.
Each file contains equilibrated sample rows with one column per CV in
bohr or radians. Alternatively use `samples` with a nested numeric list.
File names are relative to the analysis file. Use `columns` (zero based)
and `skip` to select numeric data. All windows must use the same physical
Hamiltonian and temperature. Check overlap and effective sampling before
interpreting the result.

```json
{"method":"MBAR","temperature":300,"grid":[[1,4,50],[0,3.15,30]],
 "windows":[{"center":[2,1.8],"K":[0.05,0.02],"file":"a.dat"},
            {"center":[2.1,1.9],"K":[0.05,0.02],"file":"b.dat"}]}
```

WHAM evaluates biases at bin centers. MBAR works on individual samples
and bins the resulting probabilities. Empty bins have null free energy.
For a deposited bias use `{"restart":"calculation-1.restart","grid":[[1,4,50],[0,3.15,30]]}`.
Set `periods` to one period per CV, zero for non-periodic CVs and 2π in
radians for torsions. Gaussian hills support one walker and constant
WTGAMMA. The shifted negative bias is an estimate, with the CP2K restart
height convention accounted for.

### Electronic states and embedding

Open a QVF in the Viewer. Choose GW corrections, GW convergence,
correlation energies or BSE gap offsets. For BSE transitions choose a
state to see the printed X² and −Y² contributions in table order.
CP2K thresholds the magnitudes. These values cannot recover phases or a
complete normalized exciton. For active paths inspect occupations and the
diagonal of the occupation covariance. For spatial natural occupations
the effective unpaired count is the sum of n(2−n).

Select the SIRIUS bands for the plane-wave field controls. See
[the adapter instructions](PARTNERS.md#sirius-grids-and-bands).
For isolated semiempirical models, Spatial fields + frontier maps adds
frozen HOMO and LUMO densities and their difference per available spin
channel. Degenerate levels within 10⁻⁷ Ha are averaged. DFTB projections
and orthogonalized NDDO orbitals retain the underlying basis limitations.

```sh
vibe-cp2k --embed-optimize system.xyz --settings embed.json --embed-forces 1-2 --displacement 0.005 -o relaxed
```

Use EMBED ENERGY settings with inline fragments. The selected atoms move
and all others stay fixed. Add `"optimization":{"steps":5,"max_step_A":0.04,"tolerance_Ha_A":0.001}`
to the settings. Each gradient costs six displaced single points per
mobile atom. Backtracking uses additional energies. Inspect the accepted
steps in `optimization.qvf` and check `converged` and `stop` in
`optimization.json`. Tighten SCF and test the finite-difference step for
the target accuracy. This is a fixed-cell numerical optimization.

### Minimal bases and orbital-free calculations

For isolated, restricted molecular single points enable the minimal-basis
orbital option to print all available MOs and populations. QVF records the
real coefficient matrix and its atom map, occupations and eigenvalues. Mayer
orders require a complete, well-conditioned matrix and an independent match
of its diagonal populations to the printed table. AO radial functions are
still required for real-space fields.

For OFGPW choose Custom XC and a kinetic functional. The TF + Dirac
exchange example requires a blank XC block and appropriate local potentials.
It is an experimental input, with no transferability or convergence guarantee.
Set `of_grid` to a grid dimension (e.g. `48`) for a single point with
MEDIUM printing. Keep the matching real Γ restart and basis file. The
importer evaluates the orbital-free density amplitude with the electron
count of each channel. It verifies the grid integral, then stores density,
spin density if present, and a Thomas–Fermi reference energy density.
The reference is independent of the kinetic functional used in the run. For SIRIUS it shows the gap and free energy when printed.

### Correlation and electronic paths

Under G0W0 choose more than one GW iteration for eigenvalue self-consistency.
The initial quasiparticle table and the per-cycle gaps are stored separately.
The final change is not a convergence certificate. Use
`--compare-correlation low.qvf high.qvf` for newly imported results with
exactly one increasing cutoff, quadrature or iteration setting. The input
fingerprint covers the supplied text, not the contents of external files.

`--suggest-active trajectory.qvf --window-ev 0.8` expands a common frontier
window over energy-ordered restricted canonical orbitals. Use the resulting
initial indices for a separate solve after checking the electron count and
cost. Include enough virtual orbitals. This estimates a subspace from energies
and continuity, without using correlated occupations as a substitute for MO
indices. `--track-states a.qvf b.qvf` matches TDDFPT states with printed NTO
pairs using signed cosine similarities of unrelaxed difference densities and
one-to-one assignment. Keep the coordinate frame and grid fixed. An ambiguous
match stops tracking. This does not reconstruct phase-sensitive transition
densities or nonadiabatic couplings.

### Reaction paths and spectra

* A converged CP2K BAND run produces a profile in the band QVF. History
  shows energy relative to the first image and cumulative Cartesian distance.
  `--response calculation-band.qvf` includes the forward and reverse energy
  differences if there is a unique interior maximum. It does not certify a
  stationary point.
* `--hills calculation-1.restart` sums deposited Gaussians for one ordinary
  distance coordinate. The shifted negative bias needs adequate sampling to
  approximate a free-energy surface. Other bias protocols require separate
  treatment.
* `--vibrations calculation.qvf --temperature-k 298.15` computes harmonic
  vibrational ZPE, U, F and S. Check stationary points, zero and imaginary modes
  before using `--exclude-nonpositive`. No translation or rotation is added.
* For isolated GPW molecules choose RT_PROPAGATION and a pulse direction.
  `--response calculation.qvf` returns the dipole history and the squared
  magnitude of each Hann-windowed, weighted-mean-subtracted transform. This
  is not an absorption cross section. The time step limits the bandwidth and
  the total duration limits the resolution.

## Restart audits

Choose **NaCl · flexible TIP3P** for a neutral, three-dimensional periodic
cell containing water and equal numbers of sodium and chloride ions.
The water bonds and angles are flexible. The nonbonded parameters follow the
OpenMM Amber14 TIP3P file, including its Na and Cl entries, with arithmetic
mixing of diameters and geometric mixing of well depths. Use a cutoff shorter
than half the smallest cell height. In QM/MM include complete neutral water
molecules in the QM selection and keep the ions in the classical region.
This preset is a starting point for validation at the intended state point.

For FIST and QM/MM, **Trajectory output interval** controls positions, cell, stress and
requested velocities and forces together. Choose a divisor of the segment
length. CP2K's energy table can retain its original sampling frequency.
With a matching cell history the MD exporter reads explicit periodic axes
from SUBSYS / CELL even at LOW print level. The isolated QM box does not
replace the periodic cell of the full system.

```sh
vibe-cp2k --md-audit first/calculation-1.ener second/calculation-1.ener --equilibrate-fs 5000
```

The audit reads consecutive seven-column CP2K energy files in order with
constant working memory. It checks every step and timestamp at one fixed
stride, also during equilibration. A repeated boundary sample must match
all physical columns. The reported temperature spread is the sample standard
deviation. Drift is the fitted slope of CP2K's conserved quantity. The
meaning of this quantity depends on the ensemble. Supply segments from
the same physical calculation. The energy table alone cannot verify atom
identities or detect gaps that preserve the apparent stride.

Use `--minimum-ps 100` to require at least 100 ps between the first and
last retained production samples. The audit reports `production_ps` and
the lowest and highest retained temperatures. This threshold cannot
establish statistical convergence.

For Gaussian embedding of SCC-DFTB or xTB, the generator requests a
commensurate grid and disables the old compatibility formula. CP2K does
not implement Gaussian embedding for NDDO methods such as PM6. Check a
short trajectory and finite differences for the chosen system before
committing resources to a long calculation.

## Periodic GPW/MM

When the full cell is periodic, the SPME sum for MM charges alone does
not enable periodic QM/MM coupling. For GPW with GAUSS set **GPW/MM
periodic GEEP** to a positive GMAX to add `QMMM/PERIODIC` and select
CP2K's Gaussian potential with `NOCOMPATIBILITY`. Zero leaves the
coupling settings unchanged. The QM cell itself remains isolated.
Choose **Center QM region in grid increments** to request
`CENTER_GRID T`. This changes how CP2K recenters the QM subsystem on
the integration grid. Do not combine the option with manual centering
instructions. To
configure the long-range model manually use the additional QM/MM
contents instead of the numeric option.

The [reference calculation](TESTING.md#long-qmmm-regression) uses GMAX
1.0, grid centering, two commensurate multigrids, an SCF threshold
of 10⁻⁸ and ASPC order 3. Check convergence of
the embedding, basis, grid and timestep for the system of interest.

## Water models for PM6/MM

Use **Water · CHARMM TIP3P** for pure water or **NaCl · CHARMM TIP3P**
for water with equal numbers of sodium and chloride ions in the MM region.
These models use flexible CHARMM modified TIP3P. The original water and
Amber14 presets keep their parameters. Switching presets changes the
Hamiltonian. Start a new calculation and equilibrate again.

With PM6 or PM6-FM and `ECOUPL COULOMB`, a QM hydrogen can approach
an MM oxygen too closely when the hydrogen has no Lennard-Jones term.
The generator rejects the two affected built-in water presets for this
combination. Choose the modified model explicitly or supply a validated
custom force field. Review external templates and edited inputs separately.

The source of the parameters is `tests/Fist/sample_pot/par_all27_prot_lipid.pot`
in CP2K. The table gives positive well depths and half the minimum distance.

| Site | Charge (e) | ε (kcal/mol) | Rmin/2 (Å) |
| --- | ---: | ---: | ---: |
| OT | −0.834 | 0.1521 | 1.7682 |
| HT | +0.417 | 0.0460 | 0.2245 |
| SOD | +1 | 0.0469 | 1.36375 |
| CLA | −1 | 0.1500 | 2.2700 |

The pair well depth is the geometric mean. Add the two radii and divide
by 2^(1/6) for σ. The O–H bond uses 450 kcal mol⁻¹ Å⁻² at 0.9572 Å
and the H–O–H angle uses 55 kcal mol⁻¹ rad⁻² at 104.52°.

For periodic point-charge PM6/MM dynamics, check drift of the conserved
quantity independently of SCF convergence. In the periodic NaCl test the
short-contact failure disappeared with modified TIP3P, but the conserved
quantity still drifted. Use the isolated droplet as a separate regression.
It has no periodic images or Ewald sum and cannot represent bulk solution.
For any isolated cluster check the cutoff and possible evaporation.
For direct XYZ playback keep a matching `project.inp` next to
`project-pos-1.xyz`. An explicit `PERIODIC NONE` in the full
`SUBSYS/CELL` prevents a companion cell history from imposing periodic
images. This check uses self-contained UTF-8 decks up to 4 MiB with a
matching project name. Use QVF to retain the boundary without the deck.

## CUDA devices and MPI

In the shared CP2K form, **CUDA devices per node** controls placement.
Select the MPI ranks and OpenMP threads separately. Native inputs can use
one of the following standalone comment lines.

| Form option | Input hint | Required visible devices per node |
| --- | --- | --- |
| Automatic | Leave the line out | The existing launcher decides |
| Share one GPU | `# VIBE_CP2K GPU_LAYOUT shared` | One for all ranks |
| One GPU per rank | `# VIBE_CP2K GPU_LAYOUT per-rank` | One for each local rank |

The local runner uses a single node. The explicit options need Linux, a
CUDA driver and a GPU build of CP2K. The launcher binds each process to a
device UUID before CP2K starts. It respects the order of the devices already
visible to CUDA. In the default setup each process must see the same
allocation before binding. Slurm can also bind one device per task with
`--gpus-per-task=1 --gpu-bind=single:1` in `per-rank` mode. For this
layout the wrapper requires a single-node job with a consistent Slurm
local rank, one distinct allocated GPU ID per rank and exactly one
visible device per task. Check the
reported UUIDs across ranks before benchmarking. An unexpected device
count or missing local rank fails the launch. The
rank and GPU mapping goes to standard error. These hints do not change
CP2K keywords. For example, SIRIUS still needs `PROCESSING_UNIT GPU`.

For a scheduler integration the same wrapper can run inside each task.
For example, in a single-node job with two GPUs and two MPI ranks:

```sh
export OMP_NUM_THREADS=1
srun -n 2 -c 1 --mpi=pmix --gpu-bind=none \
  python -m vibe_cp2k.gpu --layout per-rank --ranks-per-node 2 -- \
  cp2k.psmp -i calculation.inp -o calculation.out
```

Use `--layout shared` with a one-GPU allocation. Select the MPI plugin
supported by the local installation. The public package does not request
cluster resources or install site credentials. A site adapter must request
the matching GPU count. Running plain CP2K ignores the comment. Multiple
ranks can replicate model weights and work. Check the memory budget and
compare with a single-rank run before drawing scaling conclusions.

## Comparing CPU and GPU exports

In the SIRIUS editor choose **GPU** for a CUDA-capable SIRIUS build.
The default is **CPU**. Configure the corresponding executable with
`CP2K_SIRIUS_EXECUTABLE`. For MACE or DeepMD set `CP2K_TORCH_EXECUTABLE`
to a build with the required model backend. Hardware selection for those
models belongs to the backend and scheduler. Verify actual device use with
runtime diagnostics or a profiler. CP2K, CUDA and model files are separate
installations.

Run ENERGY_FORCE with analytical stress using identical inputs and data.
For periodic SIRIUS, MACE or DeepMD results, compare the two QVF exports.

```sh
vibe-cp2k --compare-backends cpu/calculation.qvf gpu/calculation.qvf
```

The command checks the method, ordered atoms, cell, periodic positions and,
for ML models, matching model hashes. It reports absolute energy differences
per atom, largest force component difference and largest stress component
difference in atomic units. It compares total electronic energy for SIRIUS.
Check the input, pseudopotentials, k-point grid and magnetic state separately.
The archive does not prove which hardware ran a calculation.

## Planning active spaces

```sh
vibe-cp2k --space-plan 10 10
vibe-cp2k --space-plan 7 7 --multiplicity 2
```

The arguments are active electrons and spatial orbitals. Counts are for
fixed spin projection. Array sizes assume real doubles and exclude solver
workspace. CAS(10,10) needs 63,504 determinants in the singlet projection.
One CI vector takes 508,032 bytes. A full dense Hamiltonian would take
32,262,064,128 bytes. Check available memory before choosing a larger space.

**Automatic exact CI** writes the concrete solver to the generated deck.
It selects vibe-qc CASCI within its 2,500-determinant limit and supported
spin indexing. Otherwise it selects PySCF FCI. AVAS selects PySCF FCI
because the projection fixes the dimension at run time. Install the chosen
client before launching. Explicit solver choices retain their existing
validation. Selected CI remains a separate, approximate option.

## Desktop workflows

Open **Workflows** in a compatible Viewer or Sketcher CP2K panel, or
start `vibe-cp2k-workflows --jobs ./work` directly. The button takes
a snapshot of the editor structure and settings. Reopen it after
changing the structure. Select **Scientific workflows** for the protocol
forms. Other commands have separate forms, including WHAM/MBAR, model
management, fitting Hubbard parameters from converged MTLR output,
adaptive snapshot analysis and EMBED optimization. Open an output QVF
in Viewer for interactive inspection.

The local process serves a private loopback session and can read files
and launch calculations with your account. Keep its browser URL private.
Use trusted inputs and models. Runs have separate job folders. Check the
log and result files there if you close the browser. Closing the page does
not cancel a calculation or remove a submitted job from a cluster queue.

### Repeat a protocol from a file

Each protocol uses `protocol`, optional CP2K `settings` and form `values`.
Paths in a protocol file are relative to that file. Use a fresh output
directory. This short example needs only the base wheel.

```sh
printf '%s\n' 1 4 2 3 6 8 7 5 10 9 2 5 > series.dat
echo '{"protocol":"Statistical uncertainty","values":{"file":"series.dat","block":2,"samples":200,"seed":32}}' > stats.json
vibe-cp2k --experiment stats.json -o stats
```

Read `stats/results.json` for the mean, effective sample count and a
95% interval based on circular block resampling. Choose blocks long enough
to preserve relevant correlations. Check sensitivity to their length.
For WHAM or MBAR, optional `"bootstrap":{"samples":200,"block":5}`
resamples each window. `"path":[[1.0],[3.0]]` finds a path of least
maximum free energy between two sampled endpoints in collective-variable
units. Give one coordinate per dimension. Inspect accepted replicates
and per-bin counts before interpreting the uncertainty.

For a CP2K calculation, supply an XYZ file and use the appropriate charge,
multiplicity, cell and electronic settings. For example, save the following
as `scan.json` next to `water.xyz`.

```json
{
  "protocol": "Automatic convergence",
  "settings": {"boundary": "NONE"},
  "values": {
    "xyz": "water.xyz", "box": "14 14 14", "axis": "cutoff",
    "values": "200\n300\n400\n500", "stable": 2, "tolerance": 0.00001
  }
}
```

Run `vibe-cp2k --experiment scan.json --mpi 2 --omp 1 -o convergence`.
The energy criterion requires consecutive differences below the specified
tolerance in hartree. Inspect the series if the criterion is never reached.
The dimer protocol accepts a starting direction and optional frequency
check. Confirmation requires convergence and one mode below −20 cm⁻¹.
Verify the mode and its connections to the intended minima.

### Independent calculations and electronic trajectories

For **Calculation series**, a minimal `grid.json` contains
`{"xyz":"water.xyz","grid":{"cutoff":[200,300],"rel_cutoff":[40,60]}}`.
Use `vibe-cp2k --series grid.json --prepare-only -o prepared` to inspect
the four decks. Omit `--prepare-only` and change the output directory
to execute. `--parallel 2` permits two simultaneous local jobs, each
with its own MPI and thread allocation. Alternatively supply
`{"decks":["first","second"]}` with clean input folders containing
`calculation.inp` and the required files. Inspect `series.json` and the
individual case folders. A site adapter can add `--target` profiles and
handle scheduling, output retrieval and cluster-specific GPU mapping.
For multiple nodes set `settings.nodes` and distribute the MPI ranks
evenly. Remote receipts indicate submission. Check final job states
before using the results.

With a compatible SIRIUS build and the plane-wave exporter, run
`vibe-cp2k --pw-series md.xyz --settings periodic.json --frames 1-3 -o replay`.
Supply a periodic cell in the settings if the trajectory lacks one.
Each selected geometry gets a fresh SCF calculation on the full grid.
Use `replay/trajectory.qvf` to inspect bands, spinors and grids. Overlap
tracking compares common reciprocal vectors and treats degenerate spaces
together. The spin-summed ELF and Laplacian use spectral derivatives of
the stored plane waves. These quantities describe the exported states.
An independent SCF replay cannot recover a lost time-dependent phase.

### Protocol choices and limits

* **Coupled dynamics** integrates constrained distances with optional
  prescribed cell matrices, one per step. A prescribed schedule imposes
  strain without barostat dynamics. Adaptive QM/MM needs consistent
  QM-minus-MM reference energies in hartree for every switching group.
  The energy gradient includes derivatives of switching weights. With m groups
  in the switch region there are 2^m partitions per force evaluation. EMBED uses central differences. MiMiC
  requires orthorhombic cells and the [partner setup](PARTNERS.md).
* **CDFT**, **ALMO**, **Wannier**, **SCCS** and **RESP** expose charge or
  magnetization constraints, ordered fragment sizes, orbital centres,
  solvent response and fitted charges. Check atom indices and equivalences.
  **Frozen density embedding** exchanges grids with a PySCF HF or PBE
  subsystem. Place both fragments in the same coordinates and check the
  grid charge and the density iteration history.
* **XAS** and **RIXS** use a selected core site and a compatible all-electron
  basis. The broadened RIXS map uses printed dipoles and relative intensity.
  **Raman** uses finite displacements and response calculations.
  **Nonlinear optics** handles orders two through five. **Kubo** returns
  transport tensors. **NEGF bias sweep** expects seven ordered contact
  and device groups. Inspect transmission and current before interpreting
  numerical derivatives.
* **Periodic correlation** uses a Γ reference for GW with separate
  screening and self-energy grids, Γ-point RI-MP2 with truncated exchange,
  or periodic RI-RPA. **Excitons** supports full and TDA BSE, natural
  transition orbitals where available, and labelled open-shell channels.
  Printed component weights cannot recover signed amplitudes or missing
  unrestricted descriptors. For active spaces, **Native SCI** and
  **PySCF SCI** use CP2K's `client-sci.py` with different backends.
  Configure `CP2K_ACTIVE_SPACE_TOOLS` and `CP2K_SOLVER_PYTHON`.

## Write QVF from CP2K

Use Python 3.12 or later. These commands do not change the supplied deck.

```sh
vibe-cp2k-qvf calculation.out -o single.qvf
vibe-cp2k-qvf sample.inp --engine /path/to/cp2k.psmp -o sample.qvf
```

On a compute node without a package installation, run
`python -IS vibe_cp2k/qvf_output.py calculation.out -o single.qvf`
from the source tree. The standalone file only imports standard library
modules. For a new calculation run in a clean input folder. Choose new
output names beside the input. CP2K writes other files for its project.

The log route reads one completed Quickstep ENERGY or ENERGY_FORCE
calculation with MEDIUM print level, printed coordinates, cell and total
energy. For ENERGY_FORCE request FORCE_EVAL / PRINT / FORCES in the log.
Printed coordinates and cell vectors have limited precision. Standard
sections hold the geometry and gradient (minus the printed force).
The archive stores the total energy in hartree and a log digest.
Input wavefunctions cannot be recovered from this table.

To request orbitals and the AO density matrix from an existing CP2K
build advertising `qvf` in its build flags, use a single inline DFT
input without preprocessor directives or an existing QVF section.

```sh
vibe-cp2k-qvf sample.inp --engine /path/to/compatible/cp2k.psmp --native -o orbitals.qvf
```

This optional mode activates DFT / PRINT / QVF in a temporary input.
It defaults to `--orbitals ALL` with density. Use `--orbitals OCCUPIED`
or `--no-density` to reduce the output. Use `--spinors` with SOC and ALL.
It requires a compatible CP2K writer. For standard CP2K builds use the
portable orbital workflow in the main plugin with the matching basis,
output and WFN or MO data. Neither CP2K nor its data files ship here.

## Ordered workflows

Open **Scientific workflows** in the desktop panel. Choose **Saved JSON**
to run an ordered plan. Files are relative to the plan. Each step has a
unique ID and can use files from previously declared dependencies.

```json
{
  "steps": [
    {"id":"saddle","protocol":"Transition state",
     "values":{"xyz":"start.xyz","check":"Vibrational analysis"}},
    {"id":"probe","needs":["saddle"],"protocol":"Automatic convergence",
     "values":{"xyz":"@saddle/candidate.xyz","observable":"Forces",
               "values":"200\n300\n400","tolerance":0.0001,"extend":2}}
  ]
}
```

```sh
vibe-cp2k --experiment plan.json -o study --mpi 1 --omp 2
vibe-cp2k --experiment plan.json -o study --mpi 1 --omp 2 --resume
vibe-cp2k --report-qvf previous.json --report-xyz start.xyz -o report.qvf
```

Run only trusted local plans. Use an installed site adapter that provides
`vibe_cp2k_site.experiment` for other targets. The site supplies its
scheduler, partner programs and file transfers. In the desktop form,
select the same saved plan and existing output directory to resume.
Completed steps are verified against their inputs and result hashes.
Failed attempts are kept separately when rerunning a step. Coupled MD
uses the last committed integration step in `steps.sqlite`. It keeps
coordinates, velocities, forces, cell, energies and adaptive partitions
on disk. For more than 256 frames the JSON return value is a summary.
The trajectory QVF contains the full columns. The directory of underlying
CP2K calls grows with the run. EMBED uses central finite differences.
Supply consistent QM minus MM reference energies for switching groups.

Open `results.qvf` or `trajectory.qvf` in the Viewer. The extension
`x_cp2k.analysis` preserves the report, including nested numerical tables.
**Workflow results** shows numeric series and matrix previews. A preview
offers the first 64 component traces per tensor. Use `--observables` for
all entries. A report without geometry has no synthetic atoms.
`--report-xyz` attaches a molecular XYZ geometry with no periodic cell.

Check the exchange radius for periodic PBE0 and B3LYP. The default is
0.49 times the smallest cell height. Use a smaller radius when the cell
can contract. Truncation and ADMM both require convergence checks. The
preset targets fully periodic gamma-point Quickstep. OFGPW trial
functionals require compatible local potentials. REFTRAJ needs an input
trajectory. Adiabatic dynamics requires the corresponding physical setup.
The XML editor exposes build-dependent keys including HYDROSTATICSHOCK,
which can fail at runtime even when accepted by the input parser.

**Adaptive umbrella** uses distance restraints in atomic units, a fixed
cell and MBAR. It inserts midpoints at low overlap up to the configured
budget. Check `overlap_met`, equilibration and sample independence. A
dimer seed needs an unwrapped CP2K XYZ path with indexed energies.
A result file alone does not establish a stationary point. Check the
convergence flag and the number of imaginary modes. A workflow dependency
checks execution and file integrity, not the physical acceptance criteria.

RIXS sums core-state amplitudes before projecting linear polarizations.
Separate core atoms give separate spectra. The Raman curve is Lorentzian
activity density. Automatic NEGF grouping assumes matching contact cells
ordered along z. Inspect layer assignments before interpreting a current.
For unrestricted BSE, sums of squared printed magnitudes indicate only the
reported contributions in each spin and X/Y channel. Missing phases and
unprinted amplitudes preclude exact NTO reconstruction. Spin covariance in
an unrestricted active space refers to paired alpha/beta slots.
