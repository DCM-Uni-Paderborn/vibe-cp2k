# Response calculations

CP2K evaluates electronic structure quantities. The plugin chooses the
appropriate executable, writes the input, checks the output and performs
the subsequent contractions. The three CP2K changes linked below are
draft contributions. The wheel contains no CP2K code or executable.

## Check the selected build

```sh
vibe-cp2k --capabilities
```

Read the `response` object. Each entry names a protocol and executable.
A build can support one feature without supporting all three. If you have
a separate executable with the response changes, configure it alongside
your ordinary installation and repeat the check.

```sh
export CP2K_RESPONSE_EXECUTABLE=/path/to/response-build/bin/cp2k.psmp
vibe-cp2k --capabilities
```

Check the same environment on the execution host when using a queue.
The editor uses the CP2K XML catalogue and includes the response controls
available through the selected builds. Keep the primary and response
builds compatible with the input and data files you plan to use.

## Choose a calculation

| Entry | CP2K control | Use |
| --- | --- | --- |
| `bse` | [PRINT_SIGNED_VECTORS](https://github.com/cp2k/cp2k/pull/7561) | Export signed exciton amplitudes from full diagonalization. |
| `ao` | [DFT / AO_RESPONSE](https://github.com/cp2k/cp2k/pull/7562) | Evaluate molecular active-space gradients with supported Hartree–Fock references. |
| `dfet` | [FIELD_FILE_NAME](https://github.com/cp2k/cp2k/pull/7563) | Compute the response of the projected embedding potential using the AO interface. |

For excitons, select G0W0, the spin channel and **Signed BSE vectors**.
The export includes coefficients below `EPS_X`. Check available disk
space for large systems. The plugin checks the X and Y counts and
normalization before writing the archive.

For analytical socket gradients, use one MPI rank, explicitly selected
active orbitals and a compatible variational solver. The native interface
requests `EXPORT`, `FOCK` and `FORCE`. The plugin converts the grid in
blocks and uses a memory-mapped array for the contraction. Preserve the
original input and `response-export.inp` for reproducibility.

Projected DFET uses a fixed cell, a common grid, paired spins and a fixed
Fourier basis. Converge the potential, modes and penalty before comparing
forces. See the [scientific guide](https://github.com/DCM-Uni-Paderborn/vibe-cp2k/blob/v1.6.0/RESEARCH.md)
for reference choices and central-difference checks.

## Reuse a 1.5 installation

Automatic detection first checks XML and can recognize the separate
[1.5 response patch](https://github.com/DCM-Uni-Paderborn/vibe-cp2k/releases/tag/v1.5.0).
If a wrapper hides the patched executable, set `CP2K_RESPONSE_EXECUTABLE`
to the wrapper and `CP2K_RESPONSE_PROTOCOL=legacy`. Set the protocol to
`native` to require the XML interface or to `auto` to restore detection.
The old binary records are specific to their build. Use a separate CP2K
build for each protocol.
