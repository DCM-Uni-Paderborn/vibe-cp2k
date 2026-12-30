# Tutorials

Begin with [water forces](quickstart.md) to check your executable and
the input generator. Use a new output directory for each experiment.
Paths inside a workflow JSON file are resolved relative to that file.

## Compare input decks for hydrogen

From the source distribution with the desktop dependencies installed, run

```sh
vibe-cp2k --experiment examples/compare.json -o prepare-h2
```

Inspect the three generated inputs. Check the charge, spin and units before
comparing energies. Generating these files needs the Viewer input writer.
The command prepares the comparison without running the three engines.

## Follow an exciton from CP2K to Viewer

Check that `bse` is present in the [response capabilities](response.md).
The supplied hydrogen molecule uses two states in the Tamm–Dancoff approximation.

```sh
vibe-cp2k --experiment examples/signed-excitons.json -o h2-excitons
vibe-cp2k --observables h2-excitons/results.qvf
vibe-cp2k-viewer h2-excitons/results.qvf
```

Compare the excitation energies in `results.json` with the CP2K output.
Keep `exciton.npz` alongside the result for further calculations with
signed amplitudes. Eigenvector signs are arbitrary. For degenerate states
compare the subspace rather than individual columns.

## Inspect a trajectory

Open an XYZ trajectory in a compatible Viewer. Choose the frame of interest
and use the CP2K editor to prepare its input. For orbital plots, select a
QVF wavefunction or matching orbital archive for that frame. Coordinates
alone carry no electronic coefficients. Verify the cell, step number and
atom order when combining separate files.

See the [plugin guide](https://github.com/DCM-Uni-Paderborn/vibe-cp2k/blob/v1.6.0/PLUGIN.md)
for trajectory indexing, ring polymers, queue setup and field sources.
