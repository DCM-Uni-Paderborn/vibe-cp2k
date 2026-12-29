# Scientific workflows in 1.1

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
  The Hamiltonian is reconstructed from canonical states. With fewer
  states than AOs this is a projection onto the exported window. Integral
  values use the actual occupations and k weights. Use complete exports
  when comparing bond strengths.
* **Hirshfeld** reads the final CP2K charge table at its printed precision.
  **Wannier** uses the CP2K localization routine. Select *Spreads and cubes*
  for the two spread measures from the native table and orbital cubes.
  Check convergence and the chosen local minimum.
* **Bader** follows the steepest increasing slope among 26 grid neighbours.
  This discrete approximation can split flat maxima and depends on resolution.
  Inspect unassigned and non-nuclear basins. GTH valence densities can lack
  nuclear maxima. Charges require effective charges and resolved attractors.
  Refine the grid and check the electron integral before interpretation.
* **Electronic currents** computes Im(ψ*∇ψ) and the nine components of the
  spin flux with Pauli matrices divided by two. Fields use atomic units.
  The particle current is paramagnetic and excludes applied vector potentials
  and nonlocal velocity corrections. Complete Gaussian Bloch grids can
  include linked two-component spinors. AO partitions require scalar orbitals.
* **Density difference** samples the first QVF minus the second on the same
  grid. Elements, atom order, cell and orientations must match. A global
  translation is allowed. Check core conventions, total electrons and grid
  convergence. Choose 8 to 160 nodes per axis.

## Active spaces

**Dynamic active space** performs a restricted pilot calculation for each
plain XYZ frame. Supply an ordered candidate window and the number of active
electrons. Eigenvectors of the correlated 1-RDM are assigned to canonical
MOs by maximum squared overlap within occupied and virtual sectors. Two
thresholds introduce hysteresis. The frontier pair is retained. A reduced
selection triggers a second socket calculation. Inspect assignment weights
and changes before interpreting energy differences. This follows canonical
indices. For fixed-size overlap tracking across crossings use
`--solve-active-path`.

**Coupled dynamics → Active space** runs velocity Verlet with central
differences of converged socket energies in a fixed orbital window.
Each force evaluation costs 6N+1 single points. Check state continuity,
energy tolerances and the displacement. No analytic gradient is assumed.

**Periodic CASCI** runs a separate neutral PySCF PBC singlet calculation at Γ
with RHF, exxdiv=None, a frozen core and an active FCI window. Select the
cell, pseudopotential, basis, FFT mesh and active size. Cost grows
combinatorially. This leaves CP2K's molecular socket unchanged.

The optional **block2 DMRG** client uses SU(2) singlets with at least three
orbitals. Install block2 in the Python selected by CP2K_SOLVER_PYTHON.
CP2K_DMRG_BOND and CP2K_DMRG_SWEEPS default to 128 and 16. The reported
residual is a final sweep energy drift, the count is the full fixed-spin
dimension. Test larger bond dimensions independently. **External RDM**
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
  Use explicit groups for other topologies. At most six groups may be in the
  switching shell simultaneously.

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
to the chosen subspace and near-zero modes. Finite-q electron scattering
and transport lifetimes require additional calculations.

**Fermi surface** writes OBJ meshes in reciprocal Å⁻¹ for bands crossing
the supplied chemical potential. **Berry flux** uses determinant links
between periodic factors on a closed xy slice of a uniform full Bloch mesh.
The Chern number is per chosen spin channel or spinor subspace. Check the
gap on a finer mesh and avoid plaquette phases near π. No quantization is
assumed for a metallic manifold. **Defects and slabs** uses ASE for vacancies,
substitutions, interstitials and Miller surfaces. Inspect the resulting
crystal.xyz and crystal.inp for termination, charge and geometry. Use
the crystal extra for ASE and PyVista.

## Comparison and input advice

**Compare engines** prepares or runs singlet PBE on a shared molecular
geometry. CP2K uses GAPW with an all-electron basis. Specify a basis for
each implementation and compare like with like. VIBE_QC_PYTHON must support
vibe-qc, QVF output and the ASE calculator. For ORCA use an absolute
ORCA_EXECUTABLE with orca_2json or supply a completed matching ORCA output
with adjacent .engrad and .json files. Retain the accompanying .gbw.
**Compare orbitals** matches molecular Gaussian states by maximizing total
squared overlaps. Orbital assignments within degenerate spaces are not unique.

**Input advisor** proposes GPW/PBE settings from the installed MOLOPT
library, periodicity, reciprocal spacing, electronic character and CPU
budget. It checks contacts and spin parity and invokes the native CP2K
parser. Use the generated settings.json for a convergence study. Benchmark
the proposed rank and thread split on the intended machine.
