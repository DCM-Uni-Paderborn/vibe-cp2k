# Optional native components

The wheel contains the source of a MiMiC driver and a SIRIUS output adapter.
Build only the component you need. CP2K, MPI, datasets and third-party
libraries are separate installations. Use one compatible MPI stack and
Fortran compiler throughout. The following examples run from this source
tree with a writable build directory and POSIX shell. Test the binaries on
the target machine before using them with other systems.

## CP2K and GROMACS via MiMiC

The CPU example uses an MCL-enabled CP2K, MCL 3.0.1 with the Fortran
interface (`-DBUILD_FORTRAN_API=ON`), toml-f 0.5.2,
[MiMiC revision 33ea3f9](https://gitlab.com/mimic-project/mimic/-/tree/33ea3f97e7bc62373d44575037d98f26f6a352f5)
and the [MiMiC GROMACS revision 15e7249](https://gitlab.com/mimic-project/gromacs/-/tree/15e724969be8b689c9f458744b9213bdaeb93b52).
These specific development snapshots need two compatibility fixes.
The MiMiC CPU path must skip GPU profiling and synchronization calls.
The GROMACS client must answer the MCL API version request.

Use fresh, disposable checkouts of these two revisions named `mimic` and
`gromacs` and a fresh toml-f checkout named `toml`. The following helper
checks all three affected source files by SHA-256 before editing the copies
in place. It does not change CP2K. Skip it on newer versions that already
implement these fixes. Revalidate the protocol after changing versions.

Set `MCL` to the absolute MCL installation prefix and `CP2K_MIMIC_EXECUTABLE`
to a matching CP2K binary whose `--version` output lists `mimic`. Supply
double-precision FFTW, a BLAS/LAPACK implementation and a C++ runtime.
Adjust library locations and BLAS flags for your platform.

```sh
python packaging/prepare_partners.py mimic gromacs
prefix="$PWD/engine"
for pkg in toml mimic; do
  cmake -S "$pkg" -B "$pkg-build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_INSTALL_LIBDIR=lib \
    -DCMAKE_PREFIX_PATH="$MCL;$prefix" -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF -DBUILD_TESTS=OFF
  cmake --build "$pkg-build" && cmake --install "$pkg-build" || exit 1
done
cmake -S gromacs -B gmx-build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_PREFIX_PATH="$MCL" \
  -DGMX_MPI=ON -DGMX_DOUBLE=ON -DGMX_MIMIC=ON -DGMX_GPU=OFF \
  -DGMX_OPENMP=OFF -DGMXAPI=OFF -DGMX_INSTALL_NBLIB_API=OFF \
  -DGMX_BUILD_UNITTESTS=OFF -DREGRESSIONTEST_DOWNLOAD=OFF -DBUILD_TESTING=OFF
cmake --build gmx-build && cmake --install gmx-build
mpifort -O1 -I"$prefix/include/MiMiC" vibe_cp2k/coupled_md.f90 \
  -o "$prefix/bin/coupled-md" -L"$prefix/lib/MiMiC" -lmimic \
  -L"$prefix/lib" -ltoml-f -L"$MCL/lib/MiMiC" -Wl,-rpath,"$MCL/lib/MiMiC" \
  -lmclf -lmcl -lstdc++ -lopenblas
export MIMIC_DRIVER="$prefix/bin/coupled-md"
export MIMIC_GROMACS="$prefix/bin/gmx_mpi_d"
vibe-cp2k --doctor
```

On macOS the driver was linked with `-framework Accelerate` in place of
`-lopenblas`. Check the installed MCL library paths and MPI launcher.
`coupled_md_configured` reports discovery only. Run the test below to
verify the complete exchange.

### Four-particle test

Use the desktop dependencies for automatic QVF conversion. The example
uses H₂ and two ions to exercise the protocol. Its short cutoffs, model
parameters and initial state are for testing only.

```sh
mkdir ions-run
cp examples/mimic/* ions-run/
cd ions-run
"$MIMIC_GROMACS" grompp -f coupled.mdp -p ions.top -n ions.ndx -c ions.gro -o mimic.tpr
vibe-cp2k --mpi 3 --omp 1
vibe-cp2k --observables calculation.qvf
```

The input contains `RUN_TYPE MIMIC` and `# VIBE_CP2K GROMACS 2 0.1`.
The two numbers give the step count and time step in fs. The three
programs share one local MPI allocation. One rank runs the driver, one
runs GROMACS, and the remaining ranks run CP2K. In the editor choose
**CP2K + GROMACS** and stage `mimic.toml` and `mimic.tpr` in the input
folder. Keep the atom order, overlap mapping, charges, QM region and
cell consistent across all three inputs. Use only trusted inputs.

For prescribed orthorhombic or reduced lower triangular cell changes and distance constraints,
select **Coupled dynamics** in [Workflows](PLUGIN.md#desktop-workflows).
This outer integrator prepares each MiMiC force evaluation separately.
It needs the partner inputs and GROMACS preprocessing tools. Supply rows in Å.
Keep |bx| and |cx| at most ax/2 and |cy| at most by/2. The workflow writes
GRO box components in nm and checks the returned cell at each evaluation.

The standalone driver supports fixed-cell, unconstrained velocity Verlet (NVE) and
BAOAB Langevin dynamics. For NVE, the initial velocities are zero unless
`mimic.initial` is present. For Langevin, append temperature (K), friction
(ps⁻¹) and a positive seed, e.g. `# VIBE_CP2K GROMACS 20 0.1 300 1 42`.
The initial velocities follow the Maxwell distribution. The random stream
is indexed by absolute step. Resume with the same compiler runtime, time
step and thermostat parameters. The reported temperature uses 3N degrees
of freedom. The total energy can change through heat exchange.

To resume either ensemble, supply `mimic.initial`. The first
record in that file holds atom count and step number. Each remaining
record holds atomic number, three positions and three velocities in
atomic units. After a successful import, copy `mimic.restart` as
`mimic.initial` into a fresh run directory with the same inputs to resume.
The first frame repeats the restart state. Check `mimic.frames`,
`calculation.qvf` and the conserved-energy history. This does not restore
electronic wavefunctions or a thermostat. Validate conservation, boundary
conditions and model choices before starting longer runs.

## SIRIUS grids and bands

An opt-in adapter uses the SIRIUS 7.12 C API in a dynamically linked CP2K
process. It collects the converged band energies and occupations at all
computed k points, the electron density and, for noncollinear calculations,
three magnetization grids. Use a fresh directory for each calculation. Choose **Plane waves and FFT grids** to obtain `sirius.pw` as well.
Recompile this release's adapter first. The launcher enables coefficient
export per job. The extra file holds the full sampled k mesh, including
unoccupied bands. Its main storage cost in bytes is 16 times the number of
spin components and bands, summed over all plane waves at all k points.
The optional `x_cp2k.pw` section stores the original mesh, weights,
occupations, eigenvalues (Ha), Miller indices and complex coefficients in
band, spin component, G, real/imaginary order. Mesh indices are independent
of a path selected for plotting. The code samples the pseudo wavefunctions
by inverse FFT and restores the Bloch phase. Total and magnetic densities
come from the SIRIUS FFT grids. Use a sufficiently fine sampling mesh.
Tracking, k-point symmetry operations and ELF from these plane waves are
outside this interface.
Use the MPI compiler and headers of that exact installation.

```sh
api="$SIRIUS_PREFIX/include/sirius/src/api"
mpicc -O2 -I"$api" -fPIC -shared vibe_cp2k/sirius_fields.c -ldl -o spectra.so
chmod 755 spectra.so
export CP2K_SIRIUS_FIELDS="$PWD/spectra.so"
```

For macOS replace `-fPIC -shared` with `-dynamiclib`, replace `-ldl` with
`-Wl,-undefined,dynamic_lookup` and use `spectra.dylib`. Use an absolute
trusted library path without whitespace or colons. Restrict write access
to its owner. The launcher sets the dynamic loader variable only for
the selected SIRIUS processes. Do not set global preload variables.
Select **All bands and FFT grids** with **ENERGY** or **ENERGY_FORCE**.
Keep `sirius.fields` with the job. The importer checks grid shape, weights,
occupations and integrated charge. The sampled log-based analysis remains
available without this adapter.

For direct **MD** select **Plane waves and FFT grids**, a full mesh and
position and cell output at every step. Rebuild the adapter from 0.33.0.
The launcher adds `VIBE_SIRIUS_MD=1` for this run. Keep the numbered
`sirius-*.fields` and `sirius-*.pw` files, the CP2K output, the cell
and XYZ histories and `sirius.txt` together. The converter pairs one
converged electronic state per frame, checks the step and time, and
builds the linked trajectory after CP2K exits. Missing frames fail the
import. For other builds or selected snapshots use `--pw-series`.
Check disk space for the raw files, temporary frames and final archive.
