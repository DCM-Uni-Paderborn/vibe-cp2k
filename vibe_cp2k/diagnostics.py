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

            from .sketch import installed_writer, writer

            present = installed_writer()
            support["sketcher_writer"] = (present or writer()).name == "cp2k"
            support["sketcher_panel"] = (
                getattr(present, "panel_api", None) == 1
                and callable(getattr(present, "module", None))
                and "engine_settings" in JobSpec.model_fields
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
    document_extension = False
    if versions["vibesketcher"]:
        try:
            from vibesketcher import extensions

            document_extension = "vibe-cp2k" in extensions.installed()
        except ImportError:
            pass
        except (ValueError, TypeError, AttributeError, OSError, RuntimeError) as exc:
            problems["sketcher_extension"] = str(exc)
    return {
        "sketcher_extension_installed": document_extension,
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
                lines = subprocess.check_output(
                    [str(runtime.native_executable(path)), "--version"],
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
        "tblite": select(runtime.companion("tblite"), "tblite"),
        "mimic": select(runtime.companion("mimic"), "mimic"),
    }
    from .coupling import partners
    from .pw_fields import adapter

    driver, gromacs = partners()
    configured = adapter()
    optional = {
        "tblite": "CP2K_TBLITE_EXECUTABLE",
        "mimic": "CP2K_MIMIC_EXECUTABLE",
        "sirius": "CP2K_SIRIUS_EXECUTABLE",
        "libtorch": "CP2K_TORCH_EXECUTABLE",
        "deepmd": "CP2K_TORCH_EXECUTABLE",
        "mo_kp_spinors": "CP2K_SPINOR_EXECUTABLE",
    }
    missing = {k: key for k, key in optional.items() if not routes.get(k)}
    if not configured:
        missing["sirius_fields"] = "CP2K_SIRIUS_FIELDS"
    for name, file, key in (
        ("driver", driver, "MIMIC_DRIVER"),
        ("gromacs", gromacs, "MIMIC_GROMACS"),
    ):
        if not (file.is_absolute() and file.is_file() and os.access(file, os.X_OK)):
            missing[name] = key
    cp2k.update(
        builds=builds,
        routes=routes,
        optional_setup=missing,
        sirius_adapter=str(configured) if configured else None,
        mimic_programs={"driver": str(driver), "gromacs": str(gromacs)},
        coupled_md_configured=bool(
            routes["mimic"] and cp2k.get("mimic_partners") and cp2k["mpi_launcher"]
        ),
    )
    report["cp2k"] = cp2k
    from .targets import profile, targets

    try:
        report["targets"] = {
            t: profile(t)
            if t != "Local"
            else {
                key: cp2k.get(key)
                for key in ("native_qvf", "mo_molden_nlumo", "mo_kp_export", "mo_kp_spinors")
            }
            for t in targets()
        }
    except (ValueError, TypeError, RuntimeError, ImportError, OSError) as exc:
        report["problems"]["targets"] = str(exc)
    report["desktop_ready"] = (
        all(report["features"].values())
        and all(report["viewer_public_hooks"].values())
        and bool(routes["default"])
        and not cp2k["missing_data"]
        and "cp2k" not in report["problems"]
    )
    return report
