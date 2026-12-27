# Verifying a release

Use Python 3.12 in a new virtual environment. From an extracted source
distribution or a checkout, install the matching wheel and run the core tests.
The isolated interpreter tests the installed package. The core suite needs no
desktop application or CP2K binary.

```sh
python -m pip install ../vibe_cp2k-0.27.0-py3-none-any.whl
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
python -m pip install '../vibe_cp2k-0.27.0-py3-none-any.whl[ligand,ipi]'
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

The opt-in test uses one SCC-DFTB water in a periodic cell of 126 flexible
waters and two ions. The QM subsystem is isolated and electrostatically
coupled to the MM charges using Gaussian embedding. It uses the CP2K SCC
parameter files. This is a trajectory and restart regression for this
specific model. It does not validate GPW, PM6 or a transport coefficient.

Use a CP2K build that supports SCC-DFTB and QM/MM. Set `CP2K_DATA_DIR`
to its installed data directory. Allow several hours and a few GB of disk.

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
