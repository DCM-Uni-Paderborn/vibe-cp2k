# vibe-cp2k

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

## Install the GitHub release

Download the wheel from [the release page](https://github.com/DCM-Uni-Paderborn/vibe-cp2k/releases/tag/v0.11.0) or install it directly into the Python environment that runs the target application.

```sh
python -m pip install https://github.com/DCM-Uni-Paderborn/vibe-cp2k/releases/download/v0.11.0/vibe_cp2k-0.11.0-py3-none-any.whl
vibe-cp2k --capabilities
```

The distribution includes the plugin. CP2K, host programs, their optional interfaces, the scheduler, solvers and model data are separate. See [PLUGIN.md](PLUGIN.md) for the tested host builds. This release is distributed through GitHub.

## Electronic structure

Use **Portable** with an ordinary CP2K installation. The converter reads supported MO_MOLDEN, MO_KP or restart files together with the matching output. Export density, ELF and orbital fields from a compatible QVF in the viewer. Reconstructed meshes require the symmetry information from CP2K. Overlap tracking follows an orbital or a degenerate subspace. At an exact degeneracy an individual eigenvector is gauge dependent.

**Native QVF** requires a separate experimental CP2K build with the QVF print key and the `qvf` flag. It is not part of stock CP2K at the tested revision. Use the complete k mesh for this mode. `ORBITALS ALL` means all computed bands. Request virtual states in the SCF section. The optional AO density is the scalar reference matrix per k point and spin. For spin–orbit calculations, use the spinor states to evaluate the magnetization. The collinear ELF is disabled for these states.

For the native build, try the water example with `examples/native-water.json`. MD produces per-step files. The results hook joins these to the XYZ history by step and validates the geometry. Native QVF output can require substantial source-rank memory and disk space.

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

The CLI generation and syntax checks were exercised on CP2K revisions `6e8dad4`, `42191ad` and `afba094` with the experimental exporter. After installing the optional host interfaces, run `python -m unittest discover -s integration` with the local fixtures described above. For an independent check of a native build, run `python integration/local_native.py`. This starts a two-rank, two-thread calculation, checks per-frame AO density matrices and compares real-space densities with CP2K cubes. These short runs test data exchange and do not determine suitable production simulation settings.

## License

The original Python code is licensed under [Apache-2.0](LICENSE). The adapted Sketcher panel retains its [MPL-2.0 license](LICENSE-MPL-2.0). See [NOTICE](NOTICE). CP2K changes are maintained separately and are excluded from the wheel and source distribution.
