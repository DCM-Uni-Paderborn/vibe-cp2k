# First calculation

Use the `examples` directory in the extracted
[source archive](https://github.com/DCM-Uni-Paderborn/vibe-cp2k/releases/tag/v1.6.0).
Run these commands from its parent directory after [installation](installation.md).

## Compute the forces on water

```sh
vibe-cp2k --generate examples/water.xyz --settings examples/water.json > water.inp
vibe-cp2k --check -i water.inp
vibe-cp2k --mpi 1 --omp 2 -i water.inp -o water.out
```

The XYZ file supplies the atoms. The JSON file requests Quickstep with
GPW, PBE, a 300 Ry cutoff and `ENERGY_FORCE`. Inspect the coordinates and
cell in `water.inp` before running. The check tests input syntax. In
`water.out` look for SCF convergence, the total energy, all three atomic
forces and normal program termination. Converge the basis and grid
before using the forces in a study.

## Use the same structure in the editor

Launch `vibe-cp2k-sketcher studio` and open the XYZ file, or pause a
trajectory in Viewer at the desired frame. Select CP2K in the input panel.
Choose the method, run type, basis sets and potentials. Inspect the input
preview before sending the job to the queue. Changing the electronic
method can also change the required basis sets and potentials.

```{figure} images/xml-editor.png
:alt: CP2K XML editor with a section tree, selected keyword and input controls

The XML editor in vibe-cp2k 1.5.0 with CP2K revision c9a0c45.
Available keywords depend on the selected installation.
```

For a parallel run, allocate one CPU per OpenMP thread per MPI rank.
The example uses two CPUs. Check any method-specific limits in
[Response calculations](response.md).
