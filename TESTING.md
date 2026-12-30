# Verifying a release

Use Python 3.12 in a new virtual environment. From an extracted source
distribution or a checkout, install the matching wheel and run the core tests.
The isolated interpreter tests the installed package. The core suite needs no
desktop application or CP2K binary.

```sh
python -m pip install ../vibe_cp2k-1.6.0-py3-none-any.whl
python -m pip check
python integration/verify.py core
vibe-cp2k --space-plan 10 10
```

## Public desktop and numerical checks

The three desktop projects are distributed as source archives. Use the same
verified inputs as CI. This replaces the former `apps` extra, which required
unavailable index entries. Direct source links are kept out of wheel metadata.
The hashes pin the three archives. Transitive packages and CP2K installations
can vary. Record the environment with each result.

```sh
python -m pip install -r integration/requirements-ci.txt httpx
python -m pip install '../vibe_cp2k-1.6.0-py3-none-any.whl[ligand,ipi]'
python -m pip check
python -m pip freeze > environment.txt
vibe-cp2k --doctor > installation.json
python integration/verify.py desktop
python integration/verify.py calculations
```

Install parallel CP2K with its data and the matching MPI implementation before
running the numerical suite. Set `CP2K_EXECUTABLE`, `CP2K_DATA_DIR` and
`CP2K_MPIEXEC` when discovery is ambiguous. Use one OpenMP and BLAS thread
by default. The checks exercise MPI, restarts, fields, response functions,
the workbench and trajectory conversion. Browser checks in CI use Chrome
and Playwright in a disposable environment. CI uninstalls the plugin at the end.

## Desktop development branches

A full source checkout adds tests for the development APIs, native spinors and
archived calculations. Install the matching host branches and the package's
`test` extra. Pass the parent of `examples/vibyverse` containing your reference
files. The command checks all 28 SHA-256 values before running the suite.
The external calculation files are excluded from release archives.

```sh
python integration/verify.py development --corpus /path/to/reference-root
```

## Short workflow checks for 0.32.0

The core suite checks command coverage, rejection of unauthenticated
sessions, plane-wave derivatives, force interpolation, state assignment,
spectral parsing and statistical resampling. Use `vibe-cp2k-workflows`
with the desktop dependencies to exercise the forms interactively.
For an inexpensive check of the installation, run the scalar example
in [Desktop workflows](PLUGIN.md#desktop-workflows).

Short macOS and Linux calculations covered two Si snapshots with SIRIUS,
a constrained step with each of three coupling modes, CDFT, ALMO, Wannier
centres, SCCS, RESP, a He subsystem in a He environment, XAS, RIXS,
Raman, nonlinear response, Kubo and a transport sweep. Further checks
included periodic GW, RPA and MP2, molecular BSE and selected CI.
For H2 with two electrons in two active orbitals, both selected-CI
clients gave −1.13229729 Ha. The short dimer run found two imaginary
modes. The workflow correctly withheld first-order saddle confirmation.

Site checks included two CPU nodes for MPI, two i-PI clients on separate
nodes, a queued series and model runs on an A100. These checks require a
separate scheduler adapter, CP2K binaries and model files. They are outside
public CI. Short calculations test data flow and numerical consistency.
Production use requires system-specific convergence and sampling checks.

## Short workflow checks for 0.31.0

The small numerical checks used CP2K development revision `c9a0c45` on
macOS and Linux. These cases check integration and restart behaviour.

* Run NMR and MTLR on a three-atom water cell. Read the tensors and the
  U/J history back from QVF. Apply the converged response to an ENERGY
  input and run it again.
* Register the CP2K example weights for MACE (Cu), DeepMD, NequIP and
  Allegro (water). Verify staged files and compare single-point energies.
  SKALA native-grid input passed the CP2K input check. Model execution
  requires separately supplied weights.
* Exercise core–shell and virtual-site FIST for two steps. Select complete
  water groups and rescore a QM/MM snapshot. Deposit four Gaussian hills
  in two CVs and read back both ordinary and well-tempered restarts.
  Compare WHAM and MBAR against small analytically soluble windows.
* Inspect water MP2, GW and BSE tables and a hydrogen active-space archive.
  Check spin-resolved frontier densities on OH and density reconstruction
  for a one-center helium OFGPW test.
* Compile the matching SIRIUS adapter. Sample Si and noncollinear Fe
  orbitals on the full mesh and verify normalization and density integrals.
  Use two MPI ranks on Linux to test redistribution.
* Run and resume the coupled Langevin example for two steps per segment.
  Perform one selected-atom EMBED optimization iteration and check that
  energy decreases. This short run does not establish convergence.

## Short workflow checks for 0.30.0

* On macOS and Linux, combine a silicon mesh with disjoint paths and PDOS.
  Check the band count and QVF mesh orbitals. Use an OH doublet for PM6,
  xTB and DFTB to test both spin channels, density and ELF.
* Compare SIRIUS FFT integrals with the electron count for silicon and
  noncollinear iron. Follow [the native guide](PARTNERS.md) to build the
  optional adapter and to run the independent MiMiC example. Check three
  frames, restart at step 2 and compare all positions at the join.
* Test AMBER and CHARMM boundary charges and link scales on ethane. For
  EMBED check both signs of each displaced coordinate. Compare total and
  spin-resolved NEGF columns and the active-space covariance of H₂.
* Check a two-atom distance histogram across a periodic boundary using
  different block sizes. The counts and free energies must be identical.
* Run `integration/local_fields.py` with the local reference corpus to
  exercise the shared QVF file picker and field preparation without
  submitting jobs.

These checks establish data flow and numerical identities on short examples.
They do not measure production stability or the accuracy of a parametrization.

## Short workflow checks for 0.29.0

Run `python -m unittest -v test_models test_guided_runs test_method_results`
from `integration` with CP2K and the desktop packages available. The
development suite adds the fragment, post-SCF and trajectory checks.
The [workflow guide](PLUGIN.md#guided-calculations) describes the settings.

Release smoke tests used the same CP2K source revision on Apple silicon and
Linux CPUs, with additional builds for the optional libraries. They used
small systems and short trajectories. The following observations check
that data reached the intended output and were internally consistent.

| Case | Check |
| --- | --- |
| Water and periodic hydrogen | Match installed valence data and run GPW. Check generated GAPW and auxiliary basis inputs. |
| Molecular water | Evaluate nonconstant finite MO, density and ELF grids for nine NDDO models, five xTB variants and DFTB. Exercise both DFTB radial options. |
| Ethane | Check automatic links and charge scaling in PSF and AMBER QM/MM force calculations. |
| Coupled calculations | Restart three-atom MIXED dynamics, compare component energies at saved steps and rescore selected open-shell hydrogen snapshots with EMBED. |
| Silicon and iron | Check mesh paths, integrated occupied DOS and noncollinear moment projections. |
| Molecular correlation and response | Check RI-MP2 scaling, singlet and triplet BSE, directional spectra and hydrogen FCI pair probabilities through the active-space socket. |
| Guided runs | Check dimer counterpoise energies, argon MC and TMC samples, water TAMC trials, hydrogen dipoles during Ehrenfest propagation and converged transmission through a hydrogen chain. |

For MiMiC the four-rank CP2K regression client replayed recorded MCL
messages. The final energy agreed with the upstream reference to within
`1e-9` hartree. A live external server was outside this check. These
tests do not establish basis convergence, radial-model accuracy, long-term
stability or sampling efficiency.

## Longer numerical checks

Run `python integration/solvated_reference.py runs --source /path/to/cp2k`
using a CP2K checkout containing the H2O-128 benchmark. The script creates
fresh directories with CP2K inputs. It does not start jobs. Run each input
in its own directory with `cp2k.psmp -i calculation.inp -o calculation.out`.
Run the script again with just `runs` to compare the x forces on a QM oxygen
and a classical sodium ion with central differences at ±0.001 Å. The absolute
tolerance is 1e-5 Ha/bohr.

For each classical ensemble run 20,000 steps, restart for another 20,000,
then change STEPS in the second restart to 160,000 for 100 ps total. Keep
each segment in a new directory. Coordinate outputs every 20 steps in the
first two segments and every 200 in the third limit disk use. Retain every
energy sample. The solvated QM/MM input uses a single QM water and 500 steps
per segment. Compare the first two segments after a restart. These runs
exercise integration and continuity. They do not establish equilibrium
transport properties. See [production checks](PLUGIN.md#restart-audits).

## Long QM/MM regression

Each test uses the first water in the sodium solvation shell as its QM
subsystem. The MM region contains 125 flexible waters and two ions.
The models use different boundary conditions and force fields. Compare
like runs for reproducibility. A trajectory test cannot establish
thermodynamic accuracy or convergence of transport properties.

| Flag | QM model | MM environment | Coupling |
| --- | --- | --- | --- |
| `--dftb` | SCC-DFTB | periodic Amber14 TIP3P | GAUSS |
| `--gpw` | GPW/PBE, 300 Ry, third-order ASPC | periodic Amber14 TIP3P | periodic Gaussian embedding, GMAX 1.0 |
| `--pm6` | PM6, analytical gradients | isolated CHARMM TIP3P droplet | COULOMB |

Use a CP2K build with the chosen method and set `CP2K_DATA_DIR`. The
GPW case uses two commensurate grids, grid centering, an SCF threshold of
10⁻⁸ and periodic QM/MM electrostatics.
The PM6 reference places intact waters around sodium in a nonperiodic
96 Å box with a 40 Å MM cutoff. The GPW and PM6 flags use the CP2K XML schema for the grid
count and cell output respectively. See [PM6/MM limitations](PLUGIN.md#water-models-for-pm6mm).
For GPW allow several days depending on hardware. Substitute the flag
below and start each calculation in its own new directory.

```sh
export OMP_NUM_THREADS=1
python integration/solvated_reference.py water --source /path/to/cp2k --dftb
for d in water/equilibrium water/shift-*; do
    (cd "$d" && cp2k.psmp -i calculation.inp -o calculation.out) || exit 1
done
python integration/solvated_reference.py water
python integration/long_qmmm.py water/solvated water/second water/third \
  --run "$(command -v cp2k.psmp)"
```

For a quick functional check use `--smoke` on both the preparation and
run commands, with a fresh directory. This exercises the same restart,
SCF, electrostatic and trajectory checks over three ten-step segments.
It reports `protocol: smoke`. The 15 fs trajectory cannot establish
a production temperature or long-term energy drift. The default long
audit rejects these short runs.

```sh
python integration/solvated_reference.py quick --source /path/to/cp2k --gpw --smoke
python integration/long_qmmm.py quick/solvated quick/second quick/third --smoke \
  --run "$(command -v cp2k.psmp)"
```

Omit `--run` to verify existing results, including runs staged manually
on a cluster. Use the preceding final `calculation-1.restart` verbatim
as the next `calculation.inp` and copy `calculation-RESTART.wfn` alongside
it. Each segment contains 70,000 steps at 0.5 fs with a 300 K CSVR
thermostat. The analysis retains 100 ps after excluding 5 ps. It checks
the 210,001 energy records, all 210,003 converged SCF evaluations including
restart initializations, nonzero electrostatic coupling, checkpoint steps,
and 2,101 synchronized position, velocity, force and cell frames.
The regression limits are 5 K for the mean temperature deviation and
1e-4 Ha/ps for the absolute slope of the conserved quantity.
The saved QM O–H bonds must stay between 0.55 and 1.32 Å and each QM H
must remain more than 1 Å from every MM O. These checks sample every
50 fs. They can miss brief events between saved frames.

## MPI scaling

Use one workload, device model and CP2K build per comparison. Set one
OpenMP thread per rank. Run a warm-up separately and check the physical
GPU mapping and actual device activity for every layout. Compare energies,
forces and stresses to a reference before interpreting timings. List only
the subsequent uninstrumented runs in `series.json`. Paths are relative
to the manifest. Each folder needs `calculation.inp` and `calculation.out`.

```json
[
  {"ranks": 1, "gpus": 1, "samples": ["one/1", "one/2", "one/3"]},
  {"ranks": 2, "gpus": 1, "samples": ["shared/1", "shared/2", "shared/3"]},
  {"ranks": 2, "gpus": 2, "samples": ["two/1", "two/2", "two/3"]}
]
```

Run `python integration/mpi_scaling.py series.json`. The script checks
identical input bytes, rank and thread counts, successful single points
and equal sample sizes of at least three. It trusts the supplied GPU
counts. Input hashes do not cover external parameter or model files.
The timing is CP2K's maximum total wall time, including setup inside CP2K.
The median absolute deviation (MAD) describes the spread across runs.
Speedup divides the 1/1 median by the current median. MPI efficiency
divides speedup by rank count. Report sharing and per-rank allocation
separately because the number of GPUs changes the hardware budget.

## Packaging and PyPI readiness

Build in a clean tree. Set SOURCE_DATE_EPOCH from the source commit when
comparing repeated wheels. Record Python, setuptools and wheel versions.

```sh
python -m pip install build twine
python -m build
python -m twine check --strict dist/*
```

The CI workflow only tests packages. The [disabled example](packaging/pypi.yml.example)
is a separate, manual publication step for a future release. Before enabling
it, review the project name and the release files, protect the GitHub
environment named `pypi` and configure PyPI Trusted Publishing for the exact
owner, repository, workflow filename and environment. Use the GitHub release
assets of the verified version. No account credential belongs in this project.

## Short workflow checks for 0.33.0

Run `python -m unittest discover -s tests` in a clean wheel installation.
The isolated log converter is tested with Python site packages disabled.
The fixtures check force signs, refusal of partial outputs, workflow
dependencies and tampering, journal recovery, GLE, contact assignments,
spin covariance and convergence observables. Desktop integration uses
the optional packages and CP2K builds described above.

For a short numerical check, compare an uninterrupted two-frame coupled
trajectory with one stopped immediately after the first checkpoint and
resumed with identical inputs. Compare lattice, coordinates and times.
For SIRIUS run two MD steps with full k sampling and the updated adapter.
Validate the three-frame archive and export a tracked orbital and ELF at
each step. These checks cover data exchange and execution at small scale.

## Version 1 release checks

1. Install the same wheel in fresh environments and over the previous
   release. Check `--version`, `--doctor`, the [API example](API.md), both
   workbench launchers and the bare host applications after uninstall.
2. On a standard CP2K build check that Automatic uses portable orbitals.
   On an optional native build compare the two writers for the same water
   ENERGY_FORCE input, including forces, an occupied orbital squared,
   density and ELF on identical grids. Compare energies to 1e-8 Ha,
   forces to 1e-6 Ha/bohr and grid values to 1e-5 for this small fixture.
3. For an MD run with four steps and stride two, check steps 0, 2 and 4
   and the structure reference of each electronic frame. Check the final
   geometry of a converged optimization separately.
4. For a compatible SOC build compare HI on a full 2 x 1 x 1 mesh.
   Check the spinor section, band energies and magnetization on the same
   grid. Individual eigenvectors may differ within degenerate subspaces.
5. Where a site adapter is installed, check the selected profile, submit a
   small job and validate the returned archive. For a local-only installation
   check that no remote target is offered. Test cancellation with a mock queue.

The numerical tolerances above apply to agreement between exporters using
the same input and build configuration. They are independent of the
convergence requirements for production science.

For the optional writer comparison, set `CP2K_EXECUTABLE` to a CP2K build
with native QVF and run `python integration/native_reference.py`. Add
`--soc` if MO_KP SPINORS and the corresponding potentials are available.
Both routes use the same binary and run in separate temporary directories.
The ordinary test suite uses unmodified released CP2K.

## Short checks for 1.1

From the source distribution with the matching desktop wheel installed,
run `python -I integration/scientific_smoke.py new-directory` with CP2K
and its data files available. This exercises twelve short workflows under
Quickstep, including numerical checks and QVF validation. The tests in
tests/test_research.py require only the core package. Optional external
programs and physical limitations are listed in [the workflow guide](RESEARCH.md).

## block2 embedding in 1.3

Run this example from the extracted source tree in a desktop environment.
Set `CP2K_ROOT` to a trusted CP2K checkout containing the
[block2 client](https://github.com/cp2k/cp2k/tree/84e4e93724ad2e6b4bddf9f5906c5196ec2eb6fa/tools/active_space).
Use a matching CP2K executable and data directory. The solver environment
needs NumPy, SciPy and block2. It can be separate from the desktop.

```sh
export CP2K_ACTIVE_SPACE_TOOLS="$CP2K_ROOT/tools/active_space"
python -m venv solver
solver/bin/python -m pip install numpy scipy block2
export CP2K_SOLVER_PYTHON="$PWD/solver/bin/python"
mkdir h4-dmrg && cd h4-dmrg
vibe-cp2k --generate ../examples/dmrg-h4.xyz --settings ../examples/dmrg-h4.json > calculation.inp
vibe-cp2k --check -i calculation.inp
vibe-cp2k --omp 1
```

This small CAS(4,4) example checks the socket and convergence diagnostics.
Inspect `dmrg.mps`, `casci.npz` and `embedded.qvf`. For a restart, use a
fresh directory and set `dmrg_restart` to the absolute path of the saved
MPS in the JSON settings. Keep the orbital ordering unchanged.

CI also runs the CP2K client's singlet restart, open-shell and unrestricted
tests in an isolated environment. PySCF supplies the independent unrestricted
FCI reference for the last test.

## Short checks for 1.2

The unit suite covers fractional density routing, AO operator validation,
spin flux, independent acceptance limits for both committee members,
molecular partitions and restart, reduced density matrix contractions,
translation sectors and Wilson parity. The Wilson test randomises the
occupied gauge of a time-reversed pair of two-band models and checks
both phases.

With a compatible desktop and the backends in [RESEARCH.md](RESEARCH.md)
available, run these short examples in separate output directories.

```sh
vibe-cp2k --experiment examples/bonded.json -o water-force-check
vibe-cp2k --experiment examples/casscf.json -o h2-cas
vibe-cp2k --experiment examples/elph.json -o h2-ep
```

For H₂ in 6-31G at 0.8 Å, the analytic CASSCF(2,3) gradient of the
second hydrogen along z was 0.031063 Ha/bohr. A central energy difference
at ±0.0002 Å agreed within 10⁻⁷ Ha/bohr. Compare with block2 by selecting
the DMRG solver. In the repeated H₂ cell verify that the q = (½,0,0)
block connects the two distinct translation sectors. These small cells,
coarse grids and illustrative bonded parameters test the interface.
Production parameters need separate convergence and accuracy checks.

## Short checks for 1.4

Use the above client setup and the dependencies in RESEARCH.md. From
the source archive run each experiment in a fresh directory.

~~~sh
vibe-cp2k --experiment examples/embedded-cas.json -o charged
vibe-cp2k --experiment examples/periodic-cas.json -o folded
vibe-cp2k --experiment examples/fragment-md.json -o fragment
vibe-cp2k --experiment examples/automatic-h2.json -o automatic
~~~

Compare charge gradients with central energy differences after converting
Å to bohr. Check the folded energy per cell against half the supercell
energy. Repeat with the other periodic solvers for a small active space.
The one-step fragment simulation needs six force evaluations. Inspect
the automatic scan history before reusing its recommended input. All
four examples are short interface checks with inexpensive settings.

## Response protocols in 1.6

The core suite runs tests for partial XML support, malformed or incomplete grids,
density batches, Fourier fields and fallback selection without a CP2K installation.
For the numerical checks install the wheel with the desktop packages and configure
the CP2K data directory, active-space tools and solver Python with PySCF. Run the
following commands from the unpacked source distribution with the matching builds.

```sh
CP2K_RESPONSE_EXECUTABLE=/path/to/native/cp2k.psmp python integration/response_protocol.py native
CP2K_RESPONSE_EXECUTABLE=/path/to/patched/cp2k.psmp python integration/response_protocol.py legacy
```

The script runs a GAPW H2 FCI gradient, three TDA states, and a projected DFET
calculation on two hydrogen fragments. It checks the queue postprocessor, QVF
export, the orthogonality of signed transition vectors and the H-atom gradients
against central differences in hartree/bohr. For degenerate states compare the
subspaces, since individual eigenvectors can rotate within a degenerate pair.
