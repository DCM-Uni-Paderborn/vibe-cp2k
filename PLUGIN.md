# vibe-cp2k 0.15.0

Install the wheel into the Python 3.12 environment shared by the two applications. Quit and restart
both applications after installing or removing it.

```sh
python -m pip install ./vibe_cp2k-0.15.0-py3-none-any.whl
python -m pip check
vibe-cp2k --doctor
```

The plugin checks installed entry points and host APIs. Restart both applications after
upgrading. Use the JSON report from `--doctor` to check each feature individually.

| Feature | Required support |
| --- | --- |
| `sketcher_writer` and `viewer_input` | Input generation with Sketcher and Viewer. Use `vibe-cp2k-sketcher` on releases without automatic writer discovery. |
| `sketcher_panel` | Sketcher job settings and the engine input panel |
| `viewer_panel` and `viewer_launcher` | Viewer engine panel and local launcher registries |
| `viewer_fields` | Viewer field providers for electronic structures and MD frames |
| `qvf_cp2k` and `qvf_spinors` | QVF CP2K converters and support for both `x_cp2k.spinors` and `x_vibyverse.spinors` |

The `viewer_public_hooks` report lists each public Viewer operation separately.
These hooks are additive to the v1 interfaces. A compatible v1 Viewer can report
`desktop_ready` even if it still needs the compatibility code for an individual hook.

| Hook in `vibeviewer.engine_plugins` | How the plugin uses it |
| --- | --- |
| `watch_state` | Observe field selections and MD frames for the lifetime of the app |
| `adopt_reader` | Open converted results alongside other documents |
| `refresh_view` | Render and push an updated scene once |
| `clear_field_surfaces` | Remove CP2K surfaces and outlines or explicitly replace a built-in Bloch orbital |

Each provider owns a separate group of surfaces on new hosts. The plugin checks
each hook independently, so a Viewer with only the first two hooks can still work.
An exception from a public hook is reported directly. Retrying it through the old
interface could open the same result twice.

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
optional QVF profile. Use the portable writer for all jobs. The optional AO density is computed
in Python. Complete spinors require the MO_KP SPINORS keyword. Check the selected build and
spinor executable with `vibe-cp2k --capabilities`. To override a specific route, set
`CP2K_SPINOR_EXECUTABLE`, `CP2K_SIRIUS_EXECUTABLE` or `CP2K_TORCH_EXECUTABLE` to the
appropriate absolute path. Existing QVF data can be evaluated without launching
CP2K.

To remove the integration, run `python -m pip uninstall vibe-cp2k` after any running jobs have
finished. The host applications and existing calculation data remain installed. Reinstall the wheel
and restart to enable the extensions again.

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
  The tables contain the quantities printed by CP2K. They do not reconstruct
  excited-state densities or transition orbitals.
- The restricted active-space importer checks finite integrals, particle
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
orbital occupations and spherical Gaussian basis of a molecular or Γ-only
state. Pseudopotential calculations supply valence density. The sampling
coordinates must be in the frame used by CP2K, including any translation into
the automatic box. Sampled points avoid a large uniform 3D grid.
