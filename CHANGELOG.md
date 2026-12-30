# Changelog

## 1.6.0

- Obtain signed BSE amplitudes, molecular AO response and projected
  embedding fields from compatible CP2K builds. The editor and workflows
  report availability separately for each feature.
- Inspect the selected protocol and executable with `vibe-cp2k --capabilities`.
  Continue using the separate 1.5 response build with automatic detection
  or a protocol override.
- Check response files before using them and convert formatted grids in
  blocks for memory-mapped contractions. Test the native and older formats
  against real CP2K runs with the supplied integration script.
- Build the manual with the shared Vibyverse theme. Development is hosted
  on [GitLab](https://gitlab.peintinger.com/vibyverse/vibe-cp2k).
- The plugin, tests and documentation are now distributed under MPL 2.0.
  Earlier releases retain their original terms. CP2K is installed separately.

## 1.5.0

Added molecular response gradients through a separate CP2K patch, complex
Bloch active spaces, transition densities and natural transition orbitals.

## 1.4.0

Added multistate solvers, folded active spaces and coupled workflows.

## 1.3.0

Integrated the CP2K block2 socket client for DMRG calculations.

## Earlier versions

See the [release archive](https://github.com/DCM-Uni-Paderborn/vibe-cp2k/releases)
for the full history, downloads and version-specific requirements.
