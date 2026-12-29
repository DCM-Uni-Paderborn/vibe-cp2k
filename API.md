# vibe-cp2k 1.x interfaces

## From a structure to a checked input

Use Python 3.12 or later and install CP2K separately. Set
`CP2K_EXECUTABLE`, `CP2K_DATA_DIR` and, for parallel runs, `CP2K_MPIEXEC`
before importing the package. Run this example from a source distribution
with a new output directory.

```python
from pathlib import Path
from vibe_cp2k import api

directory = Path("water-check")
directory.mkdir()
mol = api.Structure.from_xyz(Path("examples/water.xyz"))
options = api.settings({"run": "ENERGY_FORCE", "wf_density": "On"})
api.save_settings(directory / "job.json", options)
plan = api.Plan(ranks=2, threads=1)
plan.validate()
deck = api.build(mol, api.load_settings(directory / "job.json"), ranks=plan.ranks)
(directory / "calculation.inp").write_text(deck, encoding="utf-8")
notes = api.preflight(directory)
```

`Atom(symbol, position)` and `Structure(atoms, pbc, lattice_vectors)` use Cartesian
coordinates and lattice rows in angstrom. Use NumPy arrays for positions and
cell and three booleans for periodicity. The XYZ loader reads one geometry.
`build(structure, values, charge=0, mult=1, frozen=(), ranks=1, *, target="Local")`
returns input text. `preflight(directory, filename="calculation.inp")` checks
method constraints and runs CP2K's syntax checker. Treat warnings as advice
to inspect the setup. Neither operation tests physical convergence.

```sh
vibe-cp2k --generate examples/water.xyz --settings water-check/job.json --mpi 2 --target Local
vibe-cp2k --check -i water-check/calculation.inp
vibe-cp2k --doctor
```

`api.capabilities()` describes the selected local CP2K. `api.targets()` lists
execution sites. A target on `--generate` selects capabilities without
submitting anything. The local checker still uses its own executable.
Use the workbench, a configured queue or the series command for remote jobs.

## Settings and upgrades

`settings` accepts a plain 0.x mapping or the following versioned object.
`load_settings` reads either form. `save_settings` creates a new UTF-8 JSON
file, preserving existing files. Unknown keys and unknown schema versions
raise errors. Supply the structure, charge, multiplicity and parallel plan
separately. Use an input archive to preserve a complete calculation,
including library files, models and expanded defaults.

```json
{
  "schema": "vibe-cp2k.settings/1",
  "settings": {
    "run": "MD", "steps": 4, "md_stride": 2,
    "md_wavefunction": "Occupied", "wf_writer": "Automatic",
    "wf_density": "On"
  }
}
```

The supported Python surface is `vibe_cp2k.api.__all__`. The 1.x series
preserves the documented call forms, CLI operations and version 1 document
readers. Additional optional keys and result names may appear. Host plugin
classes, web callbacks, diagnostic prose and internal modules can change.
Keep existing inputs for exact reproduction across CP2K builds.

## Wavefunction output

* `wavefunction` selects single-point orbitals. Use `md_wavefunction` for
  MD and geometry or cell optimization. It defaults to `Off`. Use at least
  MEDIUM print level. `md_stride` sets the MD sample interval in steps.
* `wf_writer=Automatic` selects the native QVF print key for compatible
  Quickstep calculations. It checks the XML on the workstation or the
  declared remote profile. Builds without the key use MO_MOLDEN or MO_KP.
  Reduced grids, SKALA and virtual states with OT use the portable route
  when possible. A missing required print capability causes an error.
* `Native` requires a compatible CP2K build, a full k-point grid and
  diagonalization for virtual orbitals. `Portable` forces conversion.
  Legacy 0.x labels `Native QVF` and `Native QVF + density matrix` retain
  their previous portable behavior. The latter and `Portable + density matrix`
  imply `wf_density=On`.
* `wf_density=On` adds the scalar AO density. `wf_spinors=On` requires a
  compatible exporter for SOC. `Automatic` includes spinors when supported.
  Native SOC spinors require the full orbital space. Keep the original CP2K
  files until postprocessing and archive validation have succeeded.
* QVF input supports `x_cp2k.spinors` and `x_vibyverse.spinors`. Conversion
  writes `x_cp2k.spinors`. Electronic fields require orbital coefficients.
  A geometry-only archive cannot supply them.

## Numerical results

With the Viewer and QVF dependencies installed, call `api.read_results(path)`
or `vibe-cp2k --results calculation.qvf`. The response has schema
`vibe-cp2k.results/1` and a list of quantity names. Pass an exact name as
the second Python argument or with `--quantity` to get `name`, `axis`, `x` and
`values`. A null x means implicit indexing. Nonfinite samples become null.
Names reflect the sections, labels and units present in the file. Forces
are minus the stored gradient. Pressure is minus one third of the trace of
the stress in the archive convention. Use `--stream-md` for bounded-memory
analysis of large trajectories.

## Execution targets

Sites may install a trusted module named `vibe_cp2k_site` in the same
environment. The default installation offers only Local. Keep account
names, authentication and scheduler configuration outside the package.

| Function | Contract |
|---|---|
| `queue_targets()` | Sequence of unique names other than Local |
| `cp2k_profile(target)` | Optional dictionary with integer version 1 and the capabilities below |
| `check(folder, plan, target)` | Validate the staged input and resources or raise an error |
| `submit(folder, plan, target, name)` | Stage the job before returning a queue identifier |
| `submit_desktop(folder, plan, target, source, name)` | Optional variant that records the originating application |
| `desktop_status(target, job)` | Required for workbench execution. Return a state and the absolute local results directory on completion |
| `cancel_desktop(target, job)` | Optional cancellation after verifying job ownership |

Allowed states are pending, running, completed, failed and cancelled.
Use completed only after results are available locally. Staging directories
are temporary. Copy inputs before returning from submit. A plan specifies
MPI ranks, OpenMP threads per rank, memory in MB and wall time in minutes.
A site must independently validate the requested resources, paths, files
and scheduler permissions. Validate against the remote binary at submission.

Profile booleans are `native_qvf`, `mo_molden_nlumo`, `mo_kp_export` and
`mo_kp_spinors`. Positive integer limits are `cpus_per_node`, `min_memory_mb`,
`max_memory_mb` and `max_minutes`. Missing profiles disable automatic native
output. Explicitly describe older portable print keys when necessary.
