"""Report what this interpreter and the selected local CP2K builds can actually use."""

import os
import re
import shutil
import subprocess
import sys
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path

from . import host, runtime


def version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def applications():
    """Probe real plugin registries. A version alone does not imply the optional APIs."""
    from .ligand import PACKAGES

    names = ("vibe-cp2k", "vibesketcher", "vibeviewer", "qvf-writer")
    versions = {name: version(name) for name in names}
    problems = {}
    hooks = host.public_hooks(None)
    trajectory_import = False
    support = dict.fromkeys(
        (
            "sketcher_writer",
            "sketcher_panel",
            "viewer_input",
            "viewer_panel",
            "viewer_launcher",
            "viewer_fields",
            "qvf_cp2k",
            "qvf_spinors",
        ),
        False,
    )
    if versions["vibesketcher"]:
        try:
            from vibesketcher.document import JobSpec
            from vibesketcher.inputs import writers

            from .sketch import writer

            present = next((w for w in writers() if w.name == "cp2k"), None)
            if present is not None and type(present).__module__ != writer.__module__:
                raise ValueError("cp2k is already registered by a different package")
            support["sketcher_writer"] = (present or writer()).name == "cp2k"
            support["sketcher_panel"] = (
                present is not None and "engine_settings" in JobSpec.model_fields
            )
            if not support["sketcher_panel"]:
                problems["sketcher"] = "No native engine panel. Use vibe-cp2k-sketcher studio."
        except (ImportError, RuntimeError, ValueError, TypeError, AttributeError, OSError) as exc:
            problems["sketcher"] = str(exc)
    if versions["vibeviewer"]:
        try:
            from vibeviewer.input_generators import get_input_generator

            support["viewer_input"] = get_input_generator("vibe-cp2k") is not None
        except (ImportError, RuntimeError, ValueError, TypeError, AttributeError, OSError) as exc:
            problems["viewer_input"] = str(exc)
        try:
            if find_spec("vibeviewer.engine_plugins") is None:
                raise ImportError(
                    "No native engine, launcher or field registry. Use vibe-cp2k-viewer FILE."
                )
            from vibeviewer import engine_plugins

            hooks = host.public_hooks(engine_plugins)
            lookup = getattr(engine_plugins, "trajectories", None)
            trajectory_import = bool(lookup and "CP2K" in lookup())

            for key, registry in (
                ("viewer_panel", "panels"),
                ("viewer_launcher", "launchers"),
                ("viewer_fields", "fields"),
            ):
                lookup = getattr(engine_plugins, registry, None)
                support[key] = bool(lookup and "CP2K" in lookup())
        except (ImportError, RuntimeError, ValueError, TypeError, AttributeError, OSError) as exc:
            problems["viewer"] = str(exc)
    if versions["qvf-writer"]:
        try:
            from qvf import convert

            support["qvf_cp2k"] = all(
                hasattr(convert, name)
                for name in ("import_cp2k_xyz", "import_cp2k_out", "import_cp2k_pdos")
            )
            from qvf.spinors import KINDS

            from .extensions import LEGACY_SPINOR_KIND, SPINOR_KIND

            support["qvf_spinors"] = {LEGACY_SPINOR_KIND, SPINOR_KIND}.issubset(KINDS)
        except (ImportError, RuntimeError, ValueError, TypeError, AttributeError, OSError) as exc:
            problems["qvf"] = str(exc)
    return {
        "versions": versions,
        "standalone_launchers": {
            "vibe-cp2k-viewer": bool(
                versions["vibeviewer"]
                and find_spec("trame")
                and find_spec("trame_vtk")
                and find_spec("trame_vuetify")
            ),
            "vibe-cp2k-sketcher studio": bool(versions["vibesketcher"] and find_spec("uvicorn")),
        },
        "md_packages": {name: version(name) for name in ("ijson", "openmm", "parmed", *PACKAGES)},
        "features": support,
        "viewer_public_hooks": hooks,
        "viewer_trajectory_import": trajectory_import,
        "problems": problems,
    }


def openmp_libraries(lines):
    """Recognize the OpenMP runtimes actually loaded by dyld on macOS."""
    return sorted(
        {
            m[1]
            for line in lines
            if line.startswith("dyld[")
            and (m := re.search(r"/lib(gomp|iomp5|omp)(?:\.\d+)*\.dylib\s*$", line))
        }
    )


def installation():
    report = applications()
    try:
        cp2k = runtime.capabilities()
        from .schema import details

        cp2k["xml_options"] = {
            key: details(key)["options"]
            for key in ("FORCE_EVAL/METHOD", "FORCE_EVAL/DFT/QS/METHOD", "GLOBAL/RUN_TYPE")
        }
    except (OSError, ValueError, subprocess.SubprocessError, StopIteration) as exc:
        report["problems"]["cp2k"] = str(exc)
        cp2k = {"executable": str(runtime.ENGINE), "data": str(runtime.DATA)}
    cp2k["mpi_launcher"] = shutil.which(runtime.MPI)
    cp2k["missing_data"] = [
        name for name in ("BASIS_MOLOPT", "GTH_POTENTIALS") if not (runtime.DATA / name).is_file()
    ]
    builds = {}

    def probe(path):
        path = Path(path)
        key = str(path)
        if key not in builds:
            if not path.is_file() or not os.access(path, os.X_OK):
                return None
            try:
                env = dict(os.environ, OMP_NUM_THREADS="1")
                if sys.platform == "darwin":
                    env["DYLD_PRINT_LIBRARIES"] = "1"
                # macOS strips DYLD_* when executing a system shell wrapper.
                # Probe the default native binary of the local suite directly.
                binary = runtime.SUITE.parent / "cp2k-portable/bin/cp2k.psmp"
                native = runtime.LOCAL and path == runtime.SUITE / "bin/cp2k" and binary.is_file()
                lines = subprocess.check_output(
                    [str(binary) if native else key, "--version"],
                    text=True,
                    timeout=15,
                    stderr=subprocess.STDOUT,
                    env=env,
                ).splitlines()
                flags = next(
                    line.split(":", 1)[1].split() for line in lines if "cp2kflags:" in line
                )
                version = next(
                    (line.strip() for line in lines if "CP2K version" in line), lines[0].strip()
                )
                builds[key] = {"version": version, "flags": flags}
                if sys.platform == "darwin":
                    libs = openmp_libraries(lines)
                    builds[key]["openmp_runtimes"] = libs
                    if len(libs) > 1:
                        builds[key]["warning"] = (
                            "Mixed OpenMP runtimes. Use one runtime for CP2K, BLAS, DBCSR and model libraries before running threaded calculations."
                        )
            except (OSError, subprocess.SubprocessError, StopIteration) as exc:
                report["problems"][key] = str(exc) or "No CP2K flags reported"
                return None
        return builds[key]

    default = runtime.ENGINE

    def select(path, *flags):
        info = probe(path)
        return str(path) if info and set(flags).issubset(info["flags"]) else None

    sirius = runtime.SIRIUS if os.access(runtime.SIRIUS, os.X_OK) else default
    if spinors := cp2k.get("spinor_executable"):
        probe(spinors)
    routes = {
        "default": select(default),
        "mo_kp_spinors": cp2k.get("spinor_executable"),
        "sirius": select(sirius, "sirius"),
        "libtorch": select(runtime.TORCH, "libtorch"),
        "deepmd": select(runtime.TORCH, "deepmd"),
    }
    cp2k.update(builds=builds, routes=routes)
    report["cp2k"] = cp2k
    report["desktop_ready"] = (
        all(report["features"].values())
        and all(report["viewer_public_hooks"].values())
        and bool(routes["default"])
        and not cp2k["missing_data"]
        and "cp2k" not in report["problems"]
    )
    return report
