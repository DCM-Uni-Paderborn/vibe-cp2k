# Installation

Use Python 3.12 or later. Install CP2K separately, including the basis and
potential files that your calculation uses. The commands below assume a
POSIX shell and a Python environment that you can modify.

## Choose a Python environment

For an existing installation of the desktop apps, activate their environment
and install the [release wheel](https://github.com/DCM-Uni-Paderborn/vibe-cp2k/releases/tag/v1.6.0).

```sh
python -m pip install https://github.com/DCM-Uni-Paderborn/vibe-cp2k/releases/download/v1.6.0/vibe_cp2k-1.6.0-py3-none-any.whl
```

For a fresh desktop environment, download the wheel, `requirements-desktop.txt`
and `SHA256SUMS` from the same release. From the download directory, run

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-desktop.txt ./vibe_cp2k-1.6.0-py3-none-any.whl
python -m pip check
```

The requirements file pins public sources for Viewer, Sketcher and QVF.
For a command-line installation without the desktop apps, omit
`-r requirements-desktop.txt`. For block2, use the `dmrg` extra on a
supported system or configure a separate solver environment.

## Find the CP2K executable

```sh
vibe-cp2k --version
vibe-cp2k --doctor
vibe-cp2k --capabilities
```

Check the CP2K revision and data files. If automatic discovery selects the
wrong installation, set `CP2K_EXECUTABLE` to the executable, `CP2K_DATA_DIR`
to the data directory and `CP2K_MPIEXEC` to your MPI launcher. Run the
checks again in the environment where the calculation will run.

The diagnostic distinguishes registered input writers from the APIs for
an integrated desktop. If `desktop_ready` is false, check `viewer_public_hooks`
and the host versions. The workbench launchers provide another way to
open the editor with compatible public applications.

Continue with the [water calculation](quickstart.md). For optional response
features, check the [CP2K build requirements](response.md).
