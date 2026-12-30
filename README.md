# vibe-cp2k

[![Linux and macOS tests](https://github.com/DCM-Uni-Paderborn/vibe-cp2k/actions/workflows/ci.yml/badge.svg)](https://github.com/DCM-Uni-Paderborn/vibe-cp2k/actions/workflows/ci.yml)

Generate and check CP2K inputs from XYZ coordinates, run MPI/OpenMP jobs and inspect electronic structure results in compatible vibyverse applications. Python 3.12 or later and a separate CP2K installation are required.

Use the [results guide](PLUGIN.md#inspect-cp2k-results) for PINT centroid and
ring trajectories, force statistics, QM/MM regions, molecular post-SCF tables
and active-space diagnostics. These records are also available with
`vibe-cp2k --observables result.qvf`.

See the [manual](docs/index.md), [changelog](CHANGELOG.md) and [contribution guide](CONTRIBUTING.md).

## New in 1.6

The [GitLab project](https://gitlab.peintinger.com/vibyverse/vibe-cp2k) hosts development.
[GitHub releases](https://github.com/DCM-Uni-Paderborn/vibe-cp2k/releases) include the wheel,
source, checksums and desktop requirements.

The shared Sketcher and Viewer editor reads the selected CP2K XML. A compatible build
can provide signed BSE vectors, molecular AO response or projected embedding fields
independently. Run `vibe-cp2k --capabilities` to see which executable handles each one.
The [response guide](RESEARCH.md#optional-cp2k-response-build) explains the new inputs,
the optional 1.5 patch and the one-rank limit for analytical socket gradients.

## New in 1.5

Display transition densities and natural transition orbitals in the Viewer.
Obtain weighted multistate densities from PySCF, vibe-qc or block2. Solve
a complex active space directly on a CP2K Bloch mesh, propagate excitons
and include electronic couplings. Try dynamic force mixing, pressure
relaxation and joint convergence checks. Dedicated training adapters
cover NequIP, Allegro and DeepMD.

For analytical molecular socket gradients, projected DFET gradients
and signed BSE export see the [optional CP2K build](RESEARCH.md#optional-cp2k-response-build).
The original CP2K patch remains a separate GPL-2.0-or-later asset of release 1.5.0.
The [workflow guide](RESEARCH.md) describes the numerical conventions
and applicable systems.

## New in 1.4

Use the [scientific workflow guide](RESEARCH.md#active-spaces) for multistate
FCI, spin-resolved natural orbitals and transition densities, SQD, PyBEST and
staged block2 calculations. Fold a periodic active space to a supercell,
differentiate a molecule in a point-charge field or run subtractive dynamics.
Other additions include a radial force model, coherent wavepacket dynamics,
electron–hole analysis, Landauer transport and automatic convergence scans.

## block2 integration

Choose **block2 DMRG** in the [active-space settings](#active-space) for
restricted singlets, high-spin ROKS or UKS. The plugin now launches
[CP2K’s DMRG client](https://github.com/cp2k/cp2k/pull/7547) directly.
Set the bond dimension, sweeps and convergence thresholds, resume a matrix
product state and inspect natural orbitals and convergence data in QVF.
Try the [H₄ example](TESTING.md#block2-embedding-in-13).

## Scientific workflows

Open **Scientific workflows** in the workbench, or pass an experiment
file to the CLI. [Examples and scientific limits](RESEARCH.md) cover
Gaussian populations, currents and density differences, active spaces,
PLUMED, reaction networks, machine learning, solid-state analysis,
cross-engine comparisons and the input advisor. The optional backends
remain separate installations. These workflows are experimental.

The 1.2 workbench adds self-updating MD with independent model validation,
molecular CASSCF gradients, topology-based QM/MM exchange, Wannier90
interpolation, Wilson loops and finite-q electron–phonon matrices. Try
the [molecular example](examples/casscf.json) or [a two-cell phonon
calculation](examples/elph.json). Site-specific scheduler adapters and
licensed engines are installed separately.

## Version 1

* [Install the wheel](#install-160) and use the same generator and
  [versioned Python API](API.md) on a workstation or a cluster.
* Open the current frame with the [workbench](#start-the-workbench).
  Sketcher also exposes an opt-in CP2K preview and exporter through its
  document extension API. Full embedded panels depend on the host registries.
* **Automatic** chooses the wavefunction writer for the selected target.
  Unmodified CP2K uses portable files. A compatible build with the optional
  [Fortran writer](https://github.com/cp2k/cp2k/pull/7535) can write QVF directly.
  Select occupied or virtual states, optional AO density and SOC spinors,
  and a common sampling interval for MD coordinates and wavefunctions.
* Inspect series, maps, energy, forces, pressure and available spectra in
  the Viewer or list them with `vibe-cp2k --results calculation.qvf`.
* Add named execution targets through a [site adapter](API.md#execution-targets).
  The public wheel contains no cluster configuration. A separate local CP2K
  installation supplies the XML catalogue and input checker.

## Changes in 0.33.0

* [Write QVF from CP2K](PLUGIN.md#write-qvf-from-cp2k) with the Python
  standard library. Use a completed Quickstep single point, or launch a
  calculation and archive the result. The ordinary log route needs no
  CP2K patch. A separate opt-in mode uses an existing native exporter.
* Scientific experiments write numerical QVF reports. Open **Workflow
  results** in the Viewer for tables, plots and maps. Use [ordered workflow
  files](PLUGIN.md#ordered-workflows) to verify and resume dependent steps.
* Explore additional MD ensembles, thermostats, barostat controls and
  BAND optimizers. Coupled dynamics commits a disk checkpoint per step.
* Prepare periodic truncated hybrids, ADMM, linear scaling and further
  orbital-free functional combinations. Check the physical assumptions
  and convergence for your system.
* Capture SIRIUS plane waves during MD with the [updated optional
  adapter](PARTNERS.md#sirius-grids-and-bands). Track overlap minima
  and participation of canonical states.
* Compare polarization-resolved RIXS, broadened Raman spectra, repeated
  electrode layers and spin-resolved active-space or exciton weights.
* Extend convergence scans, refine distance umbrellas and seed a dimer
  search from the highest interior image of an energy-labelled path.

## New in 0.32.0

Open **Workflows** in the CP2K panel or run `vibe-cp2k-workflows`.
[Start with a structure or saved calculation](PLUGIN.md#desktop-workflows).
The desktop and CLI use the same commands and scientific protocols.

* Prepare job series, scan settings and submit to installed queue profiles.
* Recompute SIRIUS wavefunctions along a trajectory, track bands and
  inspect the electron localization function and density Laplacian.
* Run constrained dynamics with adaptive QM/MM, EMBED or MiMiC and
  optional prescribed cell changes.
* Explore electronic constraints, embedding, core and optical spectra,
  transport, periodic correlation and excitons. Two more selected-CI
  clients are available for the active-space socket.
* Automate convergence scans, dimer searches and uncertainty estimates.
  Follow sampled paths on WHAM and MBAR free-energy surfaces.

Some protocols require a specific CP2K build, desktop libraries or an
external solver. Cluster launchers and site credentials are separate.
See [short checks and limitations](TESTING.md#short-workflow-checks-for-0320).

## Changes in 0.31.0

* Generate NMR, EPR and minimum-tracking linear response inputs. Apply
  converged Hubbard U and Hund J values to a follow-up calculation.
* Register model weights by checksum for MACE, DeepMD, NequIP, Allegro and
  the native-grid SKALA functional. Use the same weights in staged jobs.
* Define core–shell particles, virtual sites and whole-molecule QM regions.
  Recompute adaptive partitions along saved trajectories.
* Combine multiple distances, angles and torsions in metadynamics or
  umbrella sampling and reconstruct free energies with WHAM or MBAR.
* Inspect correlated excitations, GW level shifts, active-space occupations
  and charge fluctuations. Sample SIRIUS plane waves and spinors, OFGPW
  density amplitudes and semiempirical frontier densities.
* Resume Langevin dynamics with MiMiC and optimize selected coordinates
  with EMBED energy differences.

See the [workflow examples](PLUGIN.md#response-and-advanced-workflows)
and [optional native components](PARTNERS.md). Site-specific scheduler
accounts, binaries and model weights are configured separately.

## Changes in 0.30.0

* Set external pressure for cell optimization and combine k meshes, disconnected
  band paths, projected DOS and portable orbital data in periodic Quickstep jobs.
* Open QVF fields from CP2K, ORCA and vibe-qc in the same Viewer panel.
  Inspect spin-resolved molecular xTB, NDDO and DFTB fields.
* Review geometry-based QM/MM link scales and compute numerical EMBED forces.
* Run fixed-cell QM/MM with CP2K, MiMiC and GROMACS. Import the coupled
  trajectory and continue from the last state. For SIRIUS, optionally
  collect band occupations and charge and magnetization grids.
  See [native components and the four-particle test](PARTNERS.md).
* Compare spin channels in NEGF, follow active-orbital occupation
  covariance and estimate a distance free energy in streaming mode.
* Use `vibe-cp2k --doctor` to inspect the selected builds and missing
  optional software. See the [desktop guide](PLUGIN.md).

## Changes in 0.29.0

* Match basis sets, valence charges, pseudopotentials and boundary conditions
  against the installed CP2K libraries. Automatic model selection is opt-in.
* Plot spatial fields for molecular xTB, NDDO and DFTB. DFTB requires a
  separate radial model. The Viewer identifies reconstructed fields.
* Generate QM/MM links from PSF or AMBER bonds and check the classical
  and embedding charge sums independently.
* Follow MIXED dynamics and restart trajectories. Select multiple EMBED
  fragments and rescore snapshots with EMBED energies.
* Inspect sampled SIRIUS bands, DOS and projected atomic moments.
* Analyze spin-scaled RI-MP2, G0W0/BSE, polarized absorption spectra and
  active-space occupation probabilities and entropies.
* Prepare BSSE, MC, TAMC, TMC, Ehrenfest, NEGF and MiMiC calculations.
  The [workflow guide](PLUGIN.md#guided-calculations) lists supported
  systems, optional executables and output limits.

## Changes in 0.28.0

* Select flexible CHARMM TIP3P with or without NaCl. For PM6/MM point
  charges the generator flags water presets without hydrogen repulsion.
  See [water models and their limits](PLUGIN.md#water-models-for-pm6mm).
* Set the [periodic GPW/MM coupling](PLUGIN.md#periodic-gpwmm) in
  Sketcher or Viewer independently of the classical Ewald sum.
* Run [short restart checks or long regressions](TESTING.md#long-qmmm-regression)
  for GPW/PBE, PM6 and SCC-DFTB. Check QM water bonds and contacts with
  the solvent after each restart.
* Respect Slurm task-level GPU binding. Read the full system boundary
  from matching isolated CP2K inputs during direct XYZ playback.
* Compare repeated [MPI timings](TESTING.md#mpi-scaling) at fixed input
  and report speedup and efficiency against a single-rank run.

## Changes in 0.27.0

* Choose how MPI ranks share CUDA devices in Sketcher and Viewer. Use
  [one GPU per node or per rank](PLUGIN.md#cuda-devices-and-mpi) with an
  existing allocation and a CUDA-enabled CP2K binary.
* Generate SCC-DFTB/MM trajectories with Gaussian electrostatic embedding.
  Save forces, velocities and positions at the same interval.
* Check how much production time remains after equilibration. The
  [105 ps regression](TESTING.md#long-qmmm-regression) exercises two restarts
  and checks SCF convergence and synchronized trajectories.

## Changes in 0.26.0

* Prepare periodic aqueous NaCl with flexible TIP3P water for FIST or QM/MM.
  Check restart continuity and production averages with [MD audits](PLUGIN.md#restart-audits).
* Select the SIRIUS CPU or GPU processing unit in the shared editor. Compare
  energies, forces and stress from different builds before timing a model.
* Estimate determinant counts and array sizes with `vibe-cp2k --space-plan 10 10`.
  Automatic exact CI selects a concrete socket solver in the generated input.
* Install from verified desktop sources and run the [public tests](TESTING.md)
  without a checkout of the desktop development branches.

## Changes in 0.25.0

* Import native Sketcher Quickstep runs with large output logs. The queue
  hook checks the full log and writes a compact final result for Sketcher.
  The QVF archive preserves printed optimization steps and periodic cells.
* Use the same orbital print settings for native and generated inputs.
  For supported native PBE jobs the queue runner keeps the original input
  and adds molecular or k-point orbital output to a separate working copy.
* Open the embedded QVF after an active-space run. A standalone client
  started alongside an srun calculation now has its own process context.
* Check a parallel FIST trajectory, its restart and both QVF archives
  against a serial run and an independent Lennard-Jones calculation.

Native Sketcher jobs require the host's CP2K writer and result reader.
The [workbench](#start-the-workbench) also runs on the public app versions
listed below. Site-specific queue configurations and compute engines are
installed separately.

## Also in the workbench

* [Archive a calculation](PLUGIN.md#reproducible-jobs) with its inputs, basis
  sets, potentials, models and version records. Run `vibe-cp2k --verify-job`
  to check the files and the effective CP2K input after moving the directory.
* [Resume large imports](PLUGIN.md#large-md-trajectories) and check a trajectory
  through its final frame with `vibe-cp2k --validate-md joined.qvf`. Validation
  uses disk space for indexes and holds one electronic frame at a time.
* [Set up coupled calculations](PLUGIN.md#coupled-calculations) with PSF-based
  QM/MM boundary checks, selected EMBED fragments and weighted MIXED components.
* [Restart an active-space scan](PLUGIN.md#active-spaces-along-a-reaction)
  after checking the geometries, orbital selection and solver settings.

## Start the workbench

After [installation](#install-160), start the workbench with the public apps.

```sh
vibe-cp2k-viewer structure.qvf
vibe-cp2k-sketcher studio
```

* [Open the CP2K workbench](PLUGIN.md#using-unmodified-applications) in a public
  Viewer or Sketcher. Generate from a paused frame or a Sketcher conformer, edit
  the XML-backed input, select subsystems and run local MPI/OpenMP jobs.
* [Index and resume trajectories](PLUGIN.md#large-md-trajectories) or import
  [PINT and i-PI rings](PLUGIN.md#pint-and-i-pi) with bounded memory per frame.
* [Check reference models](PLUGIN.md#model-checks) against external energies,
  forces and tensile-positive stresses.

## Opening trajectories in compatible Viewers

* On a Viewer with the optional `vibeview.trajectories` registry, open CP2K
  MD archives and timed position XYZ files directly at startup, from a
  directory or wildcard search, or by dropping files into the 3D view.
  The [trajectory guide](PLUGIN.md#large-md-trajectories) describes the
  supported formats and disk requirements.
* Run `vibe-cp2k --doctor` and check `viewer_trajectory_import`. The new
  registry is available in the local development Viewer. The public Viewer
  pinned below lacks it. Installing this wheel leaves Viewer itself unchanged.
* The existing file chooser still works with the panel and field registries.
  For geometry playback without those registries use
  `vibe-cp2k --view-md joined.qvf`.

## Also available

* [OpenFF ligands](PLUGIN.md#openff-ligands) can be parameterized from
  SDF or MOL files for FIST, alone or with a noncovalent Amber14 host.
  Install the optional `ligand` extra in the application environment.
* [Streaming MD analysis](PLUGIN.md#streaming-md-analysis) reads compressed
  QVF and CP2K position histories in blocks. Use `--stream-md` or the
  external file control under **Trajectory, spectra, spin and convergence** in Viewer.

## Other workflows

* [Classical simulations](PLUGIN.md#force-fields-and-trajectories) support
  AMBER topologies and Amber14/TIP3P assignment from a complete PDB. Join
  checked FIST restart segments with forces, velocities and cell history.
  Select molecules for intermolecular RDFs, center-of-mass motion, diffusion
  tensors, block errors and the running Green–Kubo integral.
* [Ring polymers](PLUGIN.md#pint-and-i-pi) include mode analysis, bead plots,
  local i-PI clients and restart support.
* [Model checks](PLUGIN.md#model-checks) and [coupled calculations](PLUGIN.md#coupled-calculations)
  cover model metadata and ensembles, QM/MM boundaries, MIXED and EMBED.
* Inspect minimal-basis orbitals, bond orders, orbital-free energies, evGW
  cycles, excited states, active spaces, reaction paths and spectra in the
  [analysis guide](PLUGIN.md#minimal-bases-and-orbital-free-calculations).

## Install 1.6.0

Install the [wheel](https://github.com/DCM-Uni-Paderborn/vibe-cp2k/releases/tag/v1.6.0)
in the Python environment used by the applications. To upgrade an existing installation, run

```sh
python -m pip install https://github.com/DCM-Uni-Paderborn/vibe-cp2k/releases/download/v1.6.0/vibe_cp2k-1.6.0-py3-none-any.whl
vibe-cp2k --doctor
```

For a **fresh** environment with the public Sketcher, Viewer and QVF sources, use the
following command instead. The requirements file pins the three source archives by hash.

```sh
python -m pip install -r https://github.com/DCM-Uni-Paderborn/vibe-cp2k/releases/download/v1.6.0/requirements-desktop.txt \
  https://github.com/DCM-Uni-Paderborn/vibe-cp2k/releases/download/v1.6.0/vibe_cp2k-1.6.0-py3-none-any.whl
python -m pip check
vibe-cp2k --doctor
```

For optional AMBER and i-PI workflows, install the downloaded wheel with
the relevant extras in the same environment.

~~~sh
python -m pip install './vibe_cp2k-1.6.0-py3-none-any.whl[amber,ipi]'
~~~

Public Sketcher 1.0.1 and Viewer 4.1.11 support input generation. Use
`vibe-cp2k-sketcher writers` to check the Sketcher CLI registration. The built-in engine menu, queue and live field layers require the host APIs. On these public releases, use the workbench launch commands above.
The diagnostic lists detected versions, actual plugin registrations, the MPI launcher,
missing basis or potential files, CP2K builds and the method and run-type choices in the
local XML catalogue. A value of `false` for `desktop_ready` can mean a missing host API.
The `viewer_public_hooks` section shows which of the four Viewer operations use
the public API. All four are required for integrated desktop mode. On supported hosts,
replacing CP2K isosurfaces leaves other providers' plots intact.
See [desktop setup](PLUGIN.md) for individual features and job configuration.

## Try a water molecule

From a checkout, run the following in a fresh Python environment.

```sh
python -m pip install .
vibe-cp2k --capabilities
vibe-cp2k --generate examples/water.xyz --settings examples/water.json > water.inp
vibe-cp2k --check -i water.inp
vibe-cp2k --mpi 1 --omp 2 -i water.inp -o water.out
python -m unittest discover -s tests
```

Set `CP2K_EXECUTABLE`, `CP2K_DATA_DIR` and `CP2K_MPIEXEC` to override automatic discovery.
The launcher scans a configured suite, `CP2K_ROOT/bin`, absolute PATH entries and
standard installation directories. It never downloads CP2K or model weights.
Check the revision before running a calculation. The input check verifies syntax.

## Classical dynamics and optimization

The [force field and trajectory guide](PLUGIN.md#force-fields-and-trajectories)
covers CHARMM topology import, Lennard-Jones parameters, convergence plots,
projected force vectors, stress, RDF, MSD, VACF and elastic fits.

## Electronic structure

With **Portable**, or **Automatic** on a standard build, CP2K produces its usual
`MO_MOLDEN` or `MO_KP` files. After a successful job the CLI and the queue use the same
conversion code. The optional QVF conversion requires a compatible Viewer and qvf-writer
in the environment that runs the job. CP2K itself has no QVF dependency.
For CP2K 2026.1 the generator uses the older molecular Molden syntax and requests
virtual orbitals through SCF diagonalization. K-point export needs a CP2K build with
`MO_KP`. Check `mo_kp_export` and `mo_molden_nlumo` with `--doctor`.
Use `--no-qvf` to skip automatic post-processing on a direct CLI run. Use a fresh job
directory for each calculation. Existing archives and CP2K raw files are preserved.

With a Sketcher that includes the native Quickstep writer and its CP2K result
reader, the optional `vibe-cp2k-results` queue hook also recognizes `cp2k.out`.
It verifies the Sketcher project fingerprint against the original input name
and contents before writing `cp2k.qvf`. For `GEO_OPT` and `CELL_OPT` it keeps
the printed EXTXYZ steps, energies in hartree and periodic cells in angstrom.
These are optimization steps without a physical time axis. The result hook
scans the entire log, checks convergence and completion, and spools the
coordinates to disk. For logs larger than Sketcher's direct upload limit it
also writes `cp2k-result.out`. Select that verified excerpt in Sketcher to
import the final result. Keep the original log for the full calculation.
Individual CP2K records must fit in 1 MiB. The native writer input and the
compact final result still need to fit Sketcher's size limit.

Register `vibe-cp2k-runner` as the queue's CP2K executable to include occupied
orbitals with native Quickstep results. When the XML schema supports the
print keys, the runner adds `MO_MOLDEN` or `MO_KP` to a separate
`vsk-orbitals.inp` and keeps the original input unchanged. The result hook
verifies both files. The last SCF receives its own symbolic filename so that
two evaluations at the same optimized geometry remain distinguishable.
Set `VIBE_CP2K_NATIVE_ORBITALS=off` in the runner environment to skip this
extra output. Use the editor for virtual orbitals or additional print keys.

Set **Include AO density matrix** to **On** for the scalar AO density.
For portable output this setting is recorded as a CP2K comment for the postprocessor.
The matrix is reconstructed from all exported occupations and coefficients as
`D = C diag(f) C†`, with AOs in rows of C. It is stored as the noncritical
`x_vibyverse.density_matrix` extension, indexed by k point, spin, AO row, AO column
and real/imaginary part. Apply each k weight once when integrating. The storage cost
per spin and k point is 16 bytes times the square of the AO count. For SOC it
describes the scalar reference. Use the spinors to compute the magnetization.

New spinor sections use `x_cp2k.spinors` in single calculations and trajectories.
The Viewer integration recognizes both this name and the earlier
`x_vibyverse.spinors` with the updated QVF spinor profile. Native frames using the
earlier name are relinked under the new name when assembling a trajectory.
The scalar density matrix retains its own namespace.

The Viewer field menu and Python provider use the same availability checks. For MD
they resolve the wavefunction linked to the selected geometry. Coordinates alone
cannot supply electronic fields. The menu labels collinear embeddings and scalar
SOC references explicitly. A noncollinear spinor density has no collinear ELF option.

```sh
vibe-cp2k --generate examples/water.xyz --settings examples/portable-water.json > calculation.inp
vibe-cp2k --mpi 2 --omp 2
vibe-cp2k --wavefunction calculation.molden -i calculation.out -o orbitals.qvf --density-matrix
```

For manual conversions, use a matching `.mokp`, `.molden`, supported real `.wfn`
restart (with `--basis-file` when needed), or `PROJECT-pos-N.xyz`. MD, GEO_OPT and CELL_OPT jobs can request
orbitals at every saved step. A single optimization geometry is exported as a structure.
CELL_OPT requires the matching cell history. Optimizer steps carry no invented MD time. The converter reads each geometry and one electronic step at a
time, checks step order, atom identity and cell history and publishes the final archive
after validation. It uses temporary disk space for the coordinates and the new archive.
Step metadata, lattice histories, the manifest and symmetry tables scale with trajectory
length. Disabling the optional density matrix saves space for long trajectories.

Join consecutive MD segments in chronological order. Ordinary segments may
share a boundary frame or continue from a verified checkpoint. See the
[restart checks](PLUGIN.md#large-md-trajectories). For separate electronic
sections at every step, each pair must share exactly one frame with matching
coordinates, cell, energy and time. The join retains the earlier copy of
the orbitals at this step. Both the geometry and electronic histories
are assembled in bounded memory.

```sh
vibe-cp2k --join-restarts first.qvf continued.qvf -o joined.qvf
```

Gaussian orbital export includes RIGPW and LRIGPW. For wires and slabs, set
the mesh size to one along each open axis, e.g. `2 3 1` for XY. For GENERAL
quadrature, specify zero fractional k along open axes and one positive weight
per line. Only periodic images carry Bloch phases. The plugin sums weighted
density derivatives before computing ELF, the Laplacian and signed-density NCI.
Use a full grid when a bulk crystal operation would exchange an open and a
periodic direction. A magnetic parent group is filtered to compatible operations. Check grid convergence against the integrated
electron count and CP2K cubes, especially for large vacuum regions and tight shells.

On macOS, inspect the loaded OpenMP runtimes with `vibe-cp2k --doctor`.
Check the Torch and DeepMD routes as well as the default executable.
Using both GNU and LLVM OpenMP in the same process can break concurrent LAPACK
operations in LRIGPW. When OpenBLAS and DBCSR use LLVM OpenMP, configure CP2K
with the same runtime. For example, pass `-DOpenMP_Fortran_LIB_NAMES=omp`,
`-DOpenMP_C_LIB_NAMES=omp`, `-DOpenMP_CXX_LIB_NAMES=omp` and
`-DOpenMP_omp_LIBRARY="$(brew --prefix libomp)/lib/libomp.dylib"` to CMake.
Verify the linked executable and compare forces and energies across thread counts.
The Python wheel leaves the CP2K installation unchanged.

For portable SOC analysis use a CP2K executable exposing `MO_KP / SPINORS` (see
[CP2K #7404](https://github.com/cp2k/cp2k/pull/7404)). The generator checks the input
schema. A build from master including that change can export spinors directly.
Set `CP2K_SPINOR_EXECUTABLE` only when selecting a different executable.
A standard build without this keyword can still write scalar reference orbitals
and selected spinor cubes. Scalar reference data alone do not determine the spinor
coefficients. The reader also supports previous paired `.sokp` files and existing
native QVF frames. Native spinors require an SOC calculation and all orbitals.
See [writer selection and migration](API.md#wavefunction-output).

Reconstruction of reduced grids requires the symmetry information from CP2K.
Tracking by orbital overlap follows an orbital or a degenerate subspace. At an exact
degeneracy an individual eigenvector is gauge dependent.

## Active space

Point `CP2K_ACTIVE_SPACE_TOOLS` at a trusted checkout of CP2K's `tools/active_space` directory. Set `CP2K_SOLVER_PYTHON` to an interpreter containing the selected client dependencies. The vibe-qc FCI, SCI and CISD choices use the vibe-qc backend. The separate PySCF FCI choice uses CP2K's PySCF client. The VQE choice uses the local Qiskit statevector client. The standalone dense CASCI worker uses `VIBE_QC_PYTHON` and is limited to 2,500 determinants. Install the matching solver dependencies separately.

For **block2 DMRG**, use a CP2K checkout containing `client-dmrg.py`
and a compatible executable with `AS_SOLVER SOCKET`. Install block2 in
the solver environment. The CP2K client and executable are separate
from the wheel. The [solver guide](RESEARCH.md) describes spin symmetry,
truncation checks and MPS restarts.

Generate the input in a new job directory using the H₂ example. The example uses restricted molecular HF and a manual CAS(2,2). CP2K uses the Unix embedding socket. The client is selected by a plugin comment. Preserve that line when editing the input.

```sh
vibe-cp2k --generate examples/active-h2.xyz --settings examples/active-h2.json > calculation.inp
vibe-cp2k --check -i calculation.inp
vibe-cp2k --omp 2
vibe-cp2k-results
```

In Viewer, select **Orbitals and active space** to inspect occupations and choose occupied and virtual orbitals. Manual indices refer to the regenerated HF reference. Verify their order. The AVAS suggestion ranks atomic channels by Löwdin population and estimates the shell labels. Check the shells and projection threshold before running. CP2K then determines the active dimensions.

The results hook builds `embedded.qvf` from the actual inactive and active orbitals exported by CP2K and the solver's restricted or spin-resolved 1-RDM. Its natural orbitals reproduce the embedded density in this basis. Active energy entries are dressed one-body expectations, not quasiparticle energies. Use **Live CP2K jobs and restarts** to inspect jobs, compare matching solver inputs and start a fresh MD job from an available checkpoint. Restarts cover self-contained inputs with local files. Check external dependencies separately.

For UKS use `vibe-qc CASCI`, `vibe-qc FCI`, `PySCF FCI`, [block2 DMRG](RESEARCH.md) or `Qiskit VQE` with a
two-channel socket. The plugin checks the spin-resolved reduced density matrices.
The [workflow guide](PLUGIN.md#active-spaces-along-a-reaction) covers orbital
tracking across a molecular trajectory, natural transition orbitals and separate
orbital-relaxed ΔSCF calculations.

## Verification

GitHub Actions builds and installs the wheel on Ubuntu and macOS with Python 3.12.
The workflow installs public Sketcher, Viewer and QVF sources and checks both input
writers with CP2K. It compares energies across MPI and OpenMP layouts, checks AO density
matrices and compares the densities of three k-point MD frames with CP2K cubes.
Additional H₂O and OH calculations check density, HOMO up to its sign, spin density and
closed-shell ELF. The ELF comparison excludes values below 0.05. With compatible
Bloch fields, SOC potentials and spinor export, the HI case checks density and all
three magnetization components for one occupied spinor.

To repeat these checks with CP2K 2026.2 and its data files available, run

```sh
python -m pip install . -r integration/requirements-ci.txt
python -m unittest discover -s tests
(cd integration && python -m unittest test_models test_desktop test_cell_api test_plugins.PluginTests test_portable)
python integration/ci_cp2k.py
python integration/nve_reference.py
python integration/reference_fields.py
```

The FIST check compares endpoint energies and forces with direct pair sums
for shifted, truncated Lennard-Jones interactions. It compares all positions,
velocities, forces, energies and cell data before and after a restart. To run
a larger case on eight available cores, use
`python integration/nve_reference.py --side 12 --steps 16 --mpi 4 --omp 2`
for 1,728 argon atoms.

With the additional desktop interfaces, the MD test also checks the field provider
and generated coordinates on each paused frame. Set `VIBE_CP2K_REQUIRE_DESKTOP=1`
to require the desktop registries. Set `VIBE_CP2K_REQUIRE_PUBLIC_HOOKS=1`
to require all four public Viewer hooks as well. The complete development suite
(`python -m unittest discover -s integration`) also requires local reference archives
under `$VIBE_CP2K_PROJECT/examples/vibyverse`.

For an extra full/reduced 3 × 1 × 2 mesh comparison, periodic density checks
and SOC time reversal of the occupied subspace, run
`python integration/periodic_reference.py` with the spinor-capable build.
The standard-library tests include analytic spin-orbit multiplets, magnetic
operations and transport through exact and avoided band crossings.

With Playwright and Google Chrome installed, run
`python integration/desktop_smoke.py` inside the application environment.
In a disposable environment, uninstall the plugin and repeat with
`--without-plugin` to check that both applications still open.

## License

Starting with 1.6.0, the plugin, its tests and documentation are available under the
[Mozilla Public License 2.0](LICENSE). See [NOTICE](NOTICE) for the Sketcher attribution.
Earlier versions retain their original terms. CP2K is installed and licensed separately.
