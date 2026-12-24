# vibe-cp2k

[![Linux and macOS tests](https://github.com/DCM-Uni-Paderborn/vibe-cp2k/actions/workflows/ci.yml/badge.svg)](https://github.com/DCM-Uni-Paderborn/vibe-cp2k/actions/workflows/ci.yml)

Generate and check CP2K inputs from XYZ coordinates, run MPI/OpenMP jobs and inspect electronic structure results in compatible vibyverse applications. Python 3.12 or later and a separate CP2K installation are required.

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

Set `CP2K_EXECUTABLE`, `CP2K_DATA_DIR` and `CP2K_MPIEXEC` to override automatic discovery. A configured executable takes precedence. The launcher scans a configured suite, `CP2K_ROOT/bin`, absolute PATH entries and standard installation directories. It never downloads CP2K or model weights. Check the reported revision before running a calculation. Input checking validates CP2K syntax and cannot verify the physics.

## Optional applications

The desktop features require the engine interfaces in compatible versions of Sketcher, Viewer and QVF. See [desktop setup](PLUGIN.md). Installing the Python package does not modify another package. The engine is separate from the plugin.

The optional application tests in `integration` require the corresponding applications and local reference calculations. Set `VIBE_CP2K_PROJECT` to the project containing `examples/vibyverse` before running them.

## Installation

The [GitHub releases](https://github.com/DCM-Uni-Paderborn/vibe-cp2k/releases) contain wheels
for published versions. For the features in this checkout, install the source with
`python -m pip install .` or install the corresponding wheel in the host environment.
CP2K, host programs, their optional interfaces, the scheduler, solvers and model data are separate.

## Electronic structure

Select **Portable** in the Sketcher or Viewer. CP2K produces its usual
`MO_MOLDEN` or `MO_KP` files. After a successful job the CLI and the queue use the same
conversion code. The optional QVF conversion requires a compatible Viewer and qvf-writer
in the environment that runs the job. CP2K itself has no QVF dependency.
Use `--no-qvf` to skip automatic post-processing on a direct CLI run. Use a fresh job
directory for each calculation. Existing archives and CP2K raw files are preserved.

Select **Portable + density matrix** to include the scalar AO density in addition to
the orbitals. This setting is recorded as a CP2K comment for the postprocessor.
The matrix is reconstructed from all exported occupations and coefficients as
`D = C diag(f) C†`, with AOs in rows of C. It is stored as the noncritical
`x_vibyverse.density_matrix` extension, indexed by k point, spin, AO row, AO column
and real/imaginary part. Apply each k weight once when integrating. The storage cost
per spin and k point is 16 bytes times the square of the AO count. For SOC it
describes the scalar reference. Use the spinors to compute the magnetization.

```sh
vibe-cp2k --generate examples/water.xyz --settings examples/portable-water.json > calculation.inp
vibe-cp2k --mpi 2 --omp 2
vibe-cp2k --wavefunction calculation.molden -i calculation.out -o orbitals.qvf --density-matrix
```

For manual conversions, use a matching `.mokp`, `.molden`, supported real `.wfn`
restart (with `--basis-file` when needed), or `PROJECT-pos-N.xyz`. MD jobs can request
orbitals at every step. The converter reads each geometry and one electronic step at a
time, checks step order, atom identity and cell history and publishes the final archive
after validation. It uses temporary disk space for the coordinates and the new archive.
Step metadata, lattice histories, the manifest and symmetry tables scale with trajectory
length. Disabling the optional density matrix saves space for long trajectories.

Full SOC analysis requires a CP2K executable exposing `MO_KP / SPINORS` (see
[CP2K #7404](https://github.com/cp2k/cp2k/pull/7404)). The generator checks the input
schema. A standard build without this keyword can still write scalar reference orbitals
and selected spinor cubes. Scalar reference data alone do not determine the spinor
coefficients. The reader also supports previous paired `.sokp` files and existing
native QVF frames. The generator always uses portable output.

Reconstruction of reduced grids requires the symmetry information from CP2K.
Tracking by orbital overlap follows an orbital or a degenerate subspace. At an exact
degeneracy an individual eigenvector is gauge dependent.

## Active space

Point `CP2K_ACTIVE_SPACE_TOOLS` at a trusted checkout of CP2K's `tools/active_space` directory. Set `CP2K_SOLVER_PYTHON` to an interpreter containing the selected client dependencies. The FCI, SCI and CISD choices use the vibe-qc backend. The VQE choice uses the local Qiskit statevector client. The standalone dense CASCI worker uses `VIBE_QC_PYTHON` and is limited to 2,500 determinants. Install the matching solver dependencies separately.

Generate the input in a new job directory using the H₂ example. The example uses restricted molecular HF and a manual CAS(2,2). CP2K uses the Unix embedding socket. The client is selected by a plugin comment. Preserve that line when editing the input.

```sh
vibe-cp2k --generate examples/active-h2.xyz --settings examples/active-h2.json > calculation.inp
vibe-cp2k --check -i calculation.inp
vibe-cp2k --omp 2
vibe-cp2k-results
```

In Viewer, select **Orbitals and active space** to inspect occupations and choose occupied and virtual orbitals. Manual indices refer to the regenerated HF reference. Verify their order. The AVAS suggestion ranks atomic channels by Löwdin population and estimates the shell labels. Check the shells and projection threshold before running. CP2K then determines the active dimensions.

The results hook builds `embedded.qvf` from the actual inactive and active orbitals exported by CP2K and the solver's spin-summed 1-RDM. Its natural orbitals reproduce the embedded density in this basis. Active energy entries are dressed one-body expectations, not quasiparticle energies. Use **Live CP2K jobs and restarts** to inspect jobs, compare matching solver inputs and start a fresh MD job from an available checkpoint. Restarts cover self-contained inputs with local files. Check external dependencies separately.

## Verification

GitHub Actions builds and installs the wheel on Ubuntu and macOS with Python 3.12.
The numerical checks use parallel CP2K with Open MPI, public QVF sources and the
public Viewer. They compare serial and parallel energies, integrate the molecular
density and compare three MD frames with independent CP2K density cubes.
To repeat these checks in a fresh environment with CP2K 2026.2 and its data files
available, run the following from the repository root.

```sh
python -m pip install . -r integration/requirements-ci.txt
python -m unittest discover -s tests
(cd integration && python -m unittest test_models test_cell_api test_plugins.PluginTests test_portable)
python integration/ci_cp2k.py
```

The full desktop suite additionally needs the proposed application interfaces and local fixtures.
After installing the host interfaces, run `python -m unittest discover -s integration`
with the local fixtures described above. For an independent check of portable MD output,
run `python integration/local_portable.py`. This starts a two-rank, two-thread calculation,
checks per-frame AO density matrices and compares real-space densities with CP2K cubes.

## License

The original Python code is licensed under [Apache-2.0](LICENSE). The adapted Sketcher panel retains its [MPL-2.0 license](LICENSE-MPL-2.0). See [NOTICE](NOTICE). CP2K changes are maintained separately and are excluded from the wheel and source distribution.
