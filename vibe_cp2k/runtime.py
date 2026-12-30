"""One local allocation for MPI ranks and their OpenMP teams."""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

from .discovery import commands, data_dir, mpi_command
from .provenance import input_text, orbital_requests

SUITE = Path(os.environ.get("VIBYVERSE_HOME", Path(sys.prefix).parent))
LOCAL = (SUITE / "vibyverse-suite.json").exists()


def tool(key, name, installed):
    value = os.environ.get(key)
    if value:
        return Path(shutil.which(value) or value).expanduser().absolute()
    if LOCAL and installed.is_file():
        return installed
    return Path(shutil.which(name) or name).absolute()


AVAILABLE = commands(SUITE, LOCAL)
ENGINE = AVAILABLE[0] if AVAILABLE else Path(sys.prefix) / "bin/cp2k"
MPI = tool(
    "CP2K_MPIEXEC",
    "mpirun" if shutil.which("mpirun") else "mpiexec",
    Path("/opt/homebrew/bin/mpirun"),
)
PROJECT = SUITE.parent.parent
SOURCE = Path(
    os.environ.get(
        "CP2K_SOURCE_DIR",
        PROJECT / "src/cp2k-master",
    )
)


def limits():
    path = Path.home() / ".config/vq/config.toml"
    if not LOCAL or not path.is_file():
        return (os.cpu_count() or 1), 2**31 - 1
    with path.open("rb") as f:
        daemon = tomllib.load(f)["daemon"]
    return daemon["max_cpus"], daemon["max_mem_mb"]


DATA = data_dir(ENGINE, SUITE, LOCAL)
SIRIUS = Path(
    os.environ.get(
        "CP2K_SIRIUS_EXECUTABLE",
        (
            SUITE / "libexec/cp2k-magnetic/cp2k.psmp"
            if LOCAL and ENGINE == SUITE / "bin/cp2k"
            else ENGINE
        )
        if not LOCAL
        or (SUITE / "libexec/cp2k-magnetic").is_dir()
        or os.environ.get("CP2K_EXECUTABLE")
        else SUITE / "libexec/cp2k-sirius/bin/cp2k.psmp",
    )
)
TORCH = Path(
    os.environ.get(
        "CP2K_TORCH_EXECUTABLE", SUITE / "libexec/cp2k-torch/cp2k.psmp" if LOCAL else ENGINE
    )
)


def spinor_engine():
    """An explicit spinor command takes precedence over the local suite."""
    if value := os.environ.get("CP2K_SPINOR_EXECUTABLE"):
        candidate = Path(shutil.which(value) or value).expanduser().absolute()
        if not candidate.is_file() or not os.access(candidate, os.X_OK):
            raise ValueError("Check CP2K_SPINOR_EXECUTABLE")
        return candidate if candidate != ENGINE else None
    if LOCAL and ENGINE == SUITE / "bin/cp2k":
        candidate = SUITE.parent / "cp2k-mo-kp/bin/cp2k.psmp"
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None


def native_executable(path):
    """Resolve the suite's default shell launcher for version and library checks."""
    binary = SUITE.parent / "cp2k-portable/bin/cp2k.psmp"
    if LOCAL and path == SUITE / "bin/cp2k" and binary.is_file():
        return binary
    return path


def sirius_engine():
    """The executable used for PW_DFT, including an explicit companion build."""
    return SIRIUS.absolute() if SIRIUS.is_file() and os.access(SIRIUS, os.X_OK) else ENGINE


def companion(feature):
    """Use a configured companion, a matching installation prefix or the primary build."""
    key = "CP2K_" + feature.upper() + "_EXECUTABLE"
    if value := os.environ.get(key):
        return Path(shutil.which(value) or value).expanduser().absolute()
    roots = []
    if root := os.environ.get("CP2K_ROOT"):
        roots.append(Path(root).expanduser().absolute())
    if LOCAL and ENGINE == SUITE / "bin/cp2k" and not os.environ.get("CP2K_EXECUTABLE"):
        roots.append(SUITE)
    for root in roots:
        for folder in (root / "libexec" / f"cp2k-{feature}", root / f"cpu-{feature}"):
            binary = folder / "cp2k.psmp"
            if binary.is_file() and os.access(binary, os.X_OK):
                return binary
    return ENGINE


def engine(inp):
    from .model_store import prepare

    text = input_text(inp)
    prepare(text, Path(inp).parent)
    from .response_io import input_engine

    if special := input_engine(text):
        return special
    if re.search(r"(?im)^\s*RUN_TYPE\s+MIMIC\b", text):
        return companion("mimic")
    if re.search(r"(?im)^\s*(?:GFN_TYPE[ \t]+TBLITE|&TBLITE)\b", text):
        candidate = companion("tblite")
        if not candidate.is_file() or not os.access(candidate, os.X_OK):
            raise ValueError("Check CP2K_TBLITE_EXECUTABLE")
        version = subprocess.check_output([str(candidate), "--version"], text=True, timeout=15)
        if not re.search(r"(?im)^\s*cp2kflags:.*\btblite\b", version):
            raise ValueError("Select a CP2K build with TBLite via CP2K_TBLITE_EXECUTABLE")
        return candidate
    if (
        re.search(r"(?im)^[ \t]*SPINORS[ \t]+(?:T|TRUE|ON|YES|1)\b", text)
        and re.search(r"(?im)^\s*&MO_KP\b", text)
        and (special := spinor_engine())
    ):
        return special
    if re.search(r"(?im)^\s*(?:METHOD\s+SIRIUS|&SOC_SPINORS)\b", text):
        candidate = sirius_engine()
        # Older decks used a separate print key. Only the local suite may
        # supply its compatibility binary, never override an explicit engine.
        if (
            LOCAL
            and ENGINE == SUITE / "bin/cp2k"
            and not os.environ.get("CP2K_SIRIUS_EXECUTABLE")
            and re.search(r"(?im)^\s*&SOC_SPINORS\b", text)
        ):
            legacy = SUITE / "libexec/cp2k-legacy-spinors/cp2k.psmp"
            if legacy.is_file() and os.access(legacy, os.X_OK):
                candidate = legacy
        flags = subprocess.check_output([str(candidate), "--version"], text=True)
        if not re.search(r"(?im)^\s*cp2kflags:.*\bsirius\b", flags):
            raise ValueError("This CP2K build has no SIRIUS. Select CP2K_SIRIUS_EXECUTABLE.")
        return candidate
    if re.search(r"(?im)^\s*&(DEEPMD|MACE|NEQUIP|ALLEGRO|SKALA|SKALA_NATIVE)\b", text):
        if not os.access(TORCH, os.X_OK):
            raise ValueError("The CP2K build with LibTorch is missing")
        flags = subprocess.check_output([str(TORCH), "--version"], text=True, timeout=30)
        for section, feature in (
            ("DEEPMD", "deepmd"),
            ("MACE", "libtorch"),
            ("NEQUIP", "libtorch"),
            ("ALLEGRO", "libtorch"),
            ("SKALA", "skala"),
            ("SKALA_NATIVE", "libtorch"),
        ):
            if re.search(r"(?im)^\s*&" + section + r"\b", text) and not re.search(
                r"(?im)^\s*cp2kflags:.*\b" + feature + r"\b", flags
            ):
                raise ValueError(
                    f"{section} requires a CP2K build with {feature}. Check CP2K_TORCH_EXECUTABLE."
                )
        for value in re.findall(
            r"""(?im)^\s*POT_FILE_NAME[ \t]+("[^"]+"|'[^']+'|[^\s#!]+)""", text
        ):
            model = value.strip("'\"")
            if "$" not in model and not any(
                (d / model).is_file() for d in (Path(inp).parent, DATA)
            ):
                raise ValueError(f"Model file not found: {model}")
        return TORCH
    # The suite's shell launcher cannot distinguish inactive @IF branches.
    # Do not let its second dispatch override our native preprocessor selection.
    if native_executable(ENGINE) != ENGINE and re.search(
        r"(?im)^\s*@IF\b", Path(inp).read_text(errors="replace")
    ):
        return native_executable(ENGINE)
    return ENGINE


def preflight(directory, filename="calculation.inp"):
    from .active import selected
    from .physics import inspect

    text = input_text(Path(directory) / filename)
    notes = inspect(text)
    selected(text)
    exe = engine(Path(directory) / filename)
    if any(tag == "QVF" for tag, _ in orbital_requests(text)):
        banner = subprocess.check_output(
            [str(exe), "--version"],
            text=True,
            timeout=20,
            env=dict(os.environ, OMP_NUM_THREADS="1"),
        )
        if not re.search(r"(?im)^\s*cp2kflags:.*\bqvf\b", banner):
            raise ValueError(
                "The chosen CP2K binary does not advertise QVF. Select Portable or Automatic."
            )
    try:
        run = subprocess.run(
            [str(exe), "-c", "-i", str(filename)],
            check=False,
            cwd=directory,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=45,
            env=dict(
                os.environ, CP2K_DATA_DIR=str(DATA), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
            ),
        )
    except subprocess.TimeoutExpired as e:
        raise ValueError("CP2K input check timed out") from e
    if run.returncode:
        lines = run.stdout.splitlines()
        abort = next((i for i, v in enumerate(lines) if "[ABORT]" in v), 0)
        detail = " ".join(v.strip(" *") for v in lines[abort : abort + 10])
        raise ValueError("CP2K input check failed: " + detail[:600])
    return notes


@dataclass(frozen=True)
class Plan:
    ranks: int = 1
    threads: int = 4
    mem_mb: int = 4000
    minutes: int = 60

    @property
    def cpus(self):
        return self.ranks * self.threads

    def validate(self):
        for label, n in (
            ("MPI ranks", self.ranks),
            ("OpenMP threads", self.threads),
            ("Memory", self.mem_mb),
            ("Wall time", self.minutes),
        ):
            if type(n) is not int or n < 1:
                raise ValueError(f"{label} must be a positive integer")
        cores, memory = limits()
        if self.cpus > cores or self.mem_mb > memory:
            raise ValueError(
                f"Requested {self.cpus} CPUs and {self.mem_mb} MB. "
                f"Local vq allows {cores} CPUs and {memory} MB in total."
            )
        if self.ranks > 1 and not os.access(MPI, os.X_OK):
            raise ValueError(f"MPI launcher unavailable at {MPI}")
        if not os.access(ENGINE, os.X_OK):
            raise ValueError(f"CP2K unavailable at {ENGINE}")

    def submit(self, queue, binary, directory, source, name):
        from vibeviewer.vq_client import Submission

        self.validate()
        registered = Path(binary)
        if registered not in (
            SUITE / "libexec/cp2k",
            Path(sys.executable).with_name("vibe-cp2k-runner"),
        ):
            raise ValueError("Register vibe-cp2k-runner or the suite's local CP2K launcher in vq")
        from . import coupling

        if coupling.settings(input_text(Path(directory) / "calculation.inp")):
            coupling.check(directory, self.ranks, self.threads)
        preflight(directory)
        return queue.submit(
            Submission(
                job_name=name,
                tags=(source, "cp2k"),
                directory=str(directory),
                command=(
                    str(binary),
                    "--vibe-parallel",
                    str(self.ranks),
                    str(self.threads),
                    "-i",
                    "calculation.inp",
                    "-o",
                    "calculation.out",
                ),
                program="cp2k",
                cpus=self.cpus,
                mem_mb=self.mem_mb,
                wall_time_seconds=60 * self.minutes,
            )
        )

    def launch(
        self,
        inp,
        out,
        *,
        convert=True,
        replace_process=True,
        density=False,
        mimic_replay=None,
        mimic_server=None,
        server_ranks=1,
    ):
        self.validate()
        env = dict(os.environ)
        if "VQ_CPUS" in env and int(env["VQ_CPUS"]) < self.cpus:
            raise ValueError("Requested threads exceed the assigned vq allocation")
        env.update(
            CP2K_DATA_DIR=str(DATA),
            DP_INTRA_OP_PARALLELISM_THREADS=str(self.threads),
            DP_INTER_OP_PARALLELISM_THREADS="1",
            CP2K_TORCH_NUM_THREADS=str(self.threads),
            OMP_NUM_THREADS=str(self.threads),
            OMP_DYNAMIC="FALSE",
            OPENBLAS_NUM_THREADS="1",
            VECLIB_MAXIMUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OMP_MAX_ACTIVE_LEVELS="1",
        )
        from .gpu import layout
        from .model_store import prepare
        from .provenance import record_md, seal_restart

        prepare(input_text(inp), Path(inp).parent)
        manifest = record_md(inp, self)

        text = input_text(inp)
        if re.search(r"(?im)^[ \t]*#[ \t]*VIBE_CP2K[ \t]+NODES[ \t]+(?!1[ \t]*$)\d+", text):
            raise ValueError("Submit a multi-node input through a cluster queue")
        cmd = [str(engine(inp)), "-i", inp, "-o", out]
        if "# VIBE_CP2K BSE_VECTORS" in text:
            from .response_io import bse_command

            cmd, env = bse_command(cmd, env, text)
        from . import pw_fields

        if pw_fields.DIRECTIVE in text:
            cmd = pw_fields.command(
                cmd,
                waves=pw_fields.DIRECTIVE + " PW" in text,
                md=bool(re.search(r"(?im)^\s*RUN_TYPE\s+MD\b", text)),
            )
        if mode := layout(text):
            cmd = [
                sys.executable,
                "-I",
                "-S",
                str(Path(__file__).with_name("gpu.py")),
                "--layout",
                mode,
                "--ranks-per-node",
                str(self.ranks),
                "--",
                *cmd,
            ]
        mimic = bool(re.search(r"(?im)^\s*RUN_TYPE\s+MIMIC\b", text))
        if (mimic_replay or mimic_server) and not mimic:
            raise ValueError("Select RUN_TYPE MIMIC for a MiMiC partner")
        from . import coupling

        params = coupling.settings(text)
        if params:
            if mimic_server or mimic_replay:
                raise ValueError("Select just one MiMiC driver")
            env.pop("MCL_COMM_MODE", None)
            env["GMX_MAXBACKUP"] = "0"
            cmd = coupling.launch(cmd, MPI, self, params)
        elif mimic:
            from .runs import mimic_command

            cmd = mimic_command(cmd, env, MPI, self.ranks, mimic_server, server_ranks, mimic_replay)
        elif self.ranks > 1:
            if ENGINE.suffix in (".sopt", ".ssmp"):
                raise ValueError("A serial CP2K executable cannot use multiple MPI ranks")
            cmd = [*mpi_command(MPI, self.ranks), *cmd]
        from . import active

        if active.selected(text):
            active.launch(cmd, env, out, text)
        elif not convert and replace_process and manifest is None:
            os.execve(cmd[0], cmd, env)
        else:
            import signal

            # Keep cancellation working while the parent waits for post-processing.
            with subprocess.Popen(cmd, env=env) as proc:
                old = signal.signal(signal.SIGTERM, lambda *_: proc.terminate())
                try:
                    status = proc.wait()
                except KeyboardInterrupt:
                    proc.terminate()
                    raise
                finally:
                    signal.signal(signal.SIGTERM, old)
            if status:
                raise SystemExit(status if status > 0 else 128 - status)
        seal_restart(manifest, self)
        if convert:
            from .queue_adapter import results

            results(Path(inp), Path(out), density=density)


def capabilities():
    """Probe the selected engine and its actual XML schema, including local extensions."""
    import shutil

    from . import coupling
    from .pw_fields import adapter
    from .schema import catalog

    version = subprocess.check_output(
        [str(ENGINE), "--version"],
        text=True,
        timeout=15,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
    )
    paths = catalog()["paths"]
    flags = next(
        line.split(":", 1)[1].split() for line in version.splitlines() if "cp2kflags:" in line
    )
    pw = sirius_engine()
    sirius = "sirius" in flags
    if pw != ENGINE:
        banner = subprocess.check_output(
            [str(pw), "--version"],
            text=True,
            timeout=15,
            env={**os.environ, "OMP_NUM_THREADS": "1"},
        )
        sirius = bool(re.search(r"(?im)^\s*cp2kflags:.*\bsirius\b", banner))
    from . import response_io
    from .schema import supports_qvf

    native = "qvf" in flags and supports_qvf(paths)
    return {
        "executable": str(ENGINE),
        "detected": [str(path) for path in AVAILABLE],
        "native_qvf": native,
        "response": response_io.capabilities(),
        **(
            {"response_error": catalog()["response_error"]} if "response_error" in catalog() else {}
        ),
        "version": version.splitlines()[0].strip(),
        "revision": next(
            (l.split()[-1] for l in version.splitlines() if "Source code revision" in l), None
        ),
        "mpi": "parallel" in flags and bool(shutil.which(MPI)),
        "openmp": "omp" in flags,
        "data": str(DATA),
        "data_available": (DATA / "BASIS_MOLOPT").is_file(),
        "quickstep_soc": "FORCE_EVAL/DFT/&SOC" in paths,
        "mo_molden_nlumo": "FORCE_EVAL/DFT/PRINT/MO_MOLDEN/NLUMO" in paths,
        "mo_kp_export": "FORCE_EVAL/DFT/PRINT/MO_KP/AO_EXPORT_TYPE" in paths,
        "mo_kp_spinors": "FORCE_EVAL/DFT/PRINT/MO_KP/SPINORS" in paths,
        "spinor_executable": str(spinor_engine() or ENGINE)
        if "FORCE_EVAL/DFT/PRINT/MO_KP/SPINORS" in paths
        else None,
        "spinor_export": "FORCE_EVAL/DFT/PRINT/MO_KP/SPINORS" in paths,
        "sirius": sirius,
        "mimic_partners": coupling.ready(),
        "sirius_fields": sirius and adapter() is not None,
        "site_moments": sirius and "FORCE_EVAL/PW_DFT/SITE_MOMENT" in paths,
        "soc_data": (DATA / "GTH_SOC_POTENTIALS").is_file(),
    }


def arguments():
    parser = argparse.ArgumentParser(
        description="Run local CP2K with MPI × OpenMP", allow_abbrev=False
    )
    try:
        release = metadata.version("vibe-cp2k")
    except metadata.PackageNotFoundError:
        release = "uninstalled"
    parser.add_argument("--version", action="version", version=f"vibe-cp2k {release}")
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--results",
        type=Path,
        metavar="QVF",
        help="List numerical results available in a QVF archive",
    )
    parser.add_argument("--quantity", help="Export a named series or matrix from --results as JSON")
    action.add_argument(
        "--compare-backends",
        type=Path,
        nargs=2,
        metavar=("REFERENCE_QVF", "CANDIDATE_QVF"),
        help="Compare energies, forces and full stresses for two periodic ML or SIRIUS results",
    )
    action.add_argument(
        "--space-plan",
        type=int,
        nargs=2,
        metavar=("ELECTRONS", "ORBITALS"),
        help="Estimate exact CI dimensions and per-array storage for the selected multiplicity",
    )
    action.add_argument(
        "--md-audit",
        type=Path,
        nargs="+",
        metavar="ENER",
        help="Stream CP2K energy histories in restart order and verify step and time continuity",
    )
    parser.add_argument(
        "--minimum-ps",
        type=float,
        help="Require this many ps of sampled production time after equilibration",
    )
    parser.add_argument(
        "--equilibrate-fs",
        type=float,
        default=0.0,
        help="Exclude the initial duration from MD statistics",
    )
    action.add_argument(
        "--archive-job",
        type=Path,
        metavar="INPUT",
        help="Save an expanded, verified input with its material files in a new directory (-o)",
    )
    action.add_argument(
        "--verify-job",
        type=Path,
        metavar="DIRECTORY",
        help="Check local CP2K, data files and the saved input before a restart",
    )
    action.add_argument(
        "--parameterize",
        type=Path,
        metavar="PDB_OR_SDF",
        help="Assign Amber14/TIP3P to PDB or OpenFF to SDF/MOL and write -o system.prmtop",
    )
    parser.add_argument(
        "--ligand",
        type=Path,
        help="Append noncovalent SDF/MOL ligand(s) to --parameterize host.pdb",
    )
    action.add_argument("--model-info", type=Path)
    action.add_argument("--list-models", action="store_true")
    action.add_argument("--register-model", nargs=2, metavar=("NAME", "FILE"))
    action.add_argument("--stage-model", nargs=2, metavar=("NAME", "FOLDER"))
    parser.add_argument("--model-family", choices=["MACE", "DeepMD", "NequIP", "Allegro", "SKALA"])
    action.add_argument(
        "--validate-models",
        type=Path,
        metavar="REFERENCE_JSON",
        help="Check energy, every force and stress component against external references",
    )
    action.add_argument("--compare-models", type=Path, nargs="+")
    action.add_argument("--ipi-beads", nargs="+", type=Path, metavar="PROPERTIES_AND_XYZ")
    action.add_argument("--ipi", nargs=2, type=Path, metavar=("SERVER_XML", "CLIENT_INP"))
    parser.add_argument("--clients", type=int, default=1)
    parser.add_argument("--ipi-timeout", type=float, default=300)
    parser.add_argument(
        "--ipi-extend",
        type=int,
        help="Use an i-PI checkpoint in place of server.xml and run this many additional steps",
    )
    action.add_argument(
        "--delta-scf",
        nargs=2,
        type=Path,
        metavar=("REFERENCE", "MOM"),
        help="Subtract a matching UKS reference from a converged MOM state",
    )
    action.add_argument(
        "--vibrations", type=Path, metavar="QVF", help="Harmonic vibrational thermodynamics"
    )
    parser.add_argument("--temperature-k", type=float, default=298.15)
    parser.add_argument(
        "--exclude-nonpositive",
        action="store_true",
        help="Explicitly exclude zero and imaginary modes",
    )
    action.add_argument(
        "--hills",
        type=Path,
        metavar="RESTART",
        help="Reconstruct an ordinary 1D distance bias from CP2K hills",
    )
    action.add_argument(
        "--response",
        type=Path,
        metavar="QVF",
        help="Extract a NEB profile or a real-time dipole and spectrum",
    )
    action.add_argument(
        "--compare-correlation",
        nargs="+",
        type=Path,
        metavar="QVF",
        help="Compare the same system while scanning one resolution parameter",
    )
    action.add_argument(
        "--track-states",
        nargs="+",
        type=Path,
        metavar="QVF",
        help="Follow TDDFPT states by signed difference-density overlaps",
    )
    action.add_argument(
        "--suggest-active",
        nargs="+",
        type=Path,
        metavar="QVF",
        help="Select a common restricted subspace over canonical molecular frames",
    )
    parser.add_argument(
        "--window-ev",
        type=float,
        default=0.5,
        help="Include orbitals within this distance of the frontier on either side",
    )
    action.add_argument(
        "--track-active",
        nargs="+",
        type=Path,
        metavar="QVF",
        help="Track an active subspace across canonical molecular frames",
    )
    action.add_argument(
        "--solve-active-path",
        type=Path,
        metavar="XYZ",
        help="Run matched HF references and active-space calculations along a molecular XYZ path",
    )
    parser.add_argument(
        "--active-indices",
        help="Initial MO numbers, optionally separate alpha | beta lists. Default is a frontier space.",
    )
    parser.add_argument(
        "--min-overlap",
        type=float,
        default=0.7,
        help="Minimum singular value for active-space continuation",
    )
    action.add_argument(
        "--density-points",
        type=Path,
        metavar="XYZ_TABLE",
        help="Sample a molecular or periodic QVF (-i) at rows of x y z in angstrom",
    )
    parser.add_argument(
        "--wf-section", default="wf", help="Gaussian section for --density-points, e.g. wf_3"
    )
    action.add_argument(
        "--compare-active",
        nargs="+",
        type=Path,
        metavar="QVF",
        help="Compare solver results for the same CP2K input and active space",
    )
    action.add_argument(
        "--validate-md",
        type=Path,
        metavar="QVF",
        help="Check all CP2K trajectory frames, hashes and orbital links in windows",
    )
    action.add_argument(
        "--index-md",
        type=Path,
        metavar="QVF_OR_XYZ",
        help="Create, resume or verify the reusable trajectory index",
    )
    action.add_argument(
        "--import-pint",
        type=Path,
        metavar="OUTPUT",
        help="Convert a finished PINT output and its bead files. Supply the matching input with -i",
    )
    action.add_argument(
        "--view-md",
        type=Path,
        metavar="QVF_OR_XYZ",
        help="Open disk-backed playback in a local Viewer",
    )
    parser.add_argument("--viewer-port", type=int, default=8080, help="Local port for --view-md")
    action.add_argument(
        "--stream-md",
        type=Path,
        metavar="QVF_OR_XYZ",
        help="Bounded-memory MD analysis using --settings JSON",
    )
    action.add_argument(
        "--analyze",
        type=Path,
        metavar="QVF",
        help="Trajectory analysis, optionally with --settings JSON",
    )
    action.add_argument(
        "--elastic-fit",
        type=Path,
        metavar="TABLE",
        help="Six engineering strains and six tensile stresses (GPa) per row",
    )
    action.add_argument(
        "--observables", type=Path, metavar="QVF", help="Print the CP2K numerical analysis as JSON"
    )
    action.add_argument(
        "--check",
        action="store_true",
        help="Validate the input in its directory without running it",
    )
    action.add_argument(
        "--generate", metavar="XYZ", help="Write CP2K input for a plain XYZ structure to stdout"
    )
    parser.add_argument("--settings", metavar="JSON", help="JSON file of input or analysis options")
    action.add_argument(
        "--join-restarts",
        nargs="+",
        type=Path,
        metavar="QVF",
        help="Join MD QVF runs with one shared checkpoint per boundary",
    )
    action.add_argument(
        "--wavefunction",
        metavar="FILE",
        help="Pair .wfn, .molden, .mokp or trajectory -pos-N.xyz with -i run.out and write -o result.qvf",
    )
    parser.add_argument(
        "--basis-file", metavar="FILE", help="Original CP2K basis library for a binary restart"
    )
    action.add_argument(
        "--evaluate-frames",
        metavar="QVF",
        help="Evaluate each frame into a new Cube directory (-o)",
    )
    parser.add_argument(
        "--field",
        default="density",
        choices=[
            "density",
            "spin",
            "elf",
            "laplacian",
            "nci",
            "mo",
            "spinor",
            "mx",
            "my",
            "mz",
            "transition",
            "nto_hole",
            "nto_particle",
        ],
    )
    parser.add_argument(
        "--root-pair",
        nargs=2,
        type=int,
        default=(0, 1),
        metavar=("INITIAL", "FINAL"),
        help="CI roots starting from zero. Use --orbital for the one-based NTO pair.",
    )
    parser.add_argument("--grid-size", type=int, default=32)
    parser.add_argument("--elf-convention", choices=["cp2k", "becke"], default="becke")
    parser.add_argument("--spin", choices=["alpha", "beta"], default="alpha")
    parser.add_argument("--orbital", type=int, default=1)
    parser.add_argument("--kpoint", type=int, default=1)
    parser.add_argument(
        "--track-orbitals",
        action="store_true",
        help="Follow orbitals from step zero by AO overlaps and save tracking.csv",
    )
    parser.add_argument(
        "--k-path",
        type=int,
        nargs="+",
        help="Track periodic factors along these Bloch indices (1-based, in order)",
    )
    parser.add_argument(
        "--degeneracy", type=float, default=1e-6, help="Degenerate block tolerance in hartree"
    )
    parser.add_argument(
        "--component",
        help="MO magnitude/real/imag or spinor density/mx/my/mz/up-real/up-imag/down-real/down-imag",
    )
    parser.add_argument("--spin-axis", type=float, nargs=3, default=[0.0, 0.0, 1.0])
    parser.add_argument("--spin-angle", type=float, default=0.0, help="Active rotation in degrees")
    parser.add_argument(
        "--moments", type=Path, help="Text file with one Cartesian magnetic moment per site"
    )
    parser.add_argument(
        "--operation", type=int, default=0, help="Apply a listed magnetic operation to a spinor"
    )
    action.add_argument(
        "--magnetic-group", metavar="QVF", help="List magnetic operations and their k images"
    )
    parser.add_argument("--charge", type=int, default=0)
    parser.add_argument("--multiplicity", type=int, default=1)
    action.add_argument(
        "--capabilities",
        action="store_true",
        help="Report the selected build and supported features as JSON",
    )
    action.add_argument(
        "--doctor",
        action="store_true",
        help="Diagnose desktop plugins, CP2K methods, data and executable selection as JSON",
    )
    action.add_argument("--find", metavar="PATH", help="Find local CP2K keywords and sections")
    action.add_argument("--describe", metavar="PATH", help="Show defaults, units and choices")
    parser.add_argument(
        "--density-matrix",
        action="store_true",
        help="Include the unweighted scalar AO density per spin and k point in portable QVF",
    )
    parser.add_argument(
        "--no-qvf", action="store_true", help="Skip automatic QVF conversion after CP2K finishes"
    )
    parser.add_argument(
        "--embed-series",
        metavar="TRAJECTORY",
        help="Recompute selected QVF or CP2K XYZ frames with EMBED ENERGY",
    )
    parser.add_argument(
        "--embed-forces",
        default="",
        metavar="ATOMS",
        help="Central differences for selected 1-based atoms (6 extra ENERGY jobs per atom and frame)",
    )
    parser.add_argument("--displacement", type=float, default=0.005, help="EMBED displacement in Å")
    parser.add_argument(
        "--frames", help="1-based frame numbers and ranges for trajectory workflows"
    )
    parser.add_argument(
        "--optical", type=Path, help="BSE/TDDFPT oscillator strength density from QVF"
    )
    parser.add_argument("--fwhm-ev", type=float, default=0.25)
    parser.add_argument("--line-shape", choices=("Gaussian", "Lorentzian"), default="Gaussian")
    parser.add_argument("--polarization", choices=("Average", "X", "Y", "Z"), default="Average")
    parser.add_argument(
        "--mimic-replay", type=Path, help="Replay trusted MCL test data with a MiMiC client"
    )
    parser.add_argument(
        "--mimic-server",
        nargs=argparse.REMAINDER,
        help="Local MCL partner executable and arguments (place last)",
    )
    parser.add_argument(
        "--server-ranks", type=int, default=1, help="Local MPI ranks for the MiMiC partner"
    )
    parser.add_argument("--mpi", type=int, default=1)
    parser.add_argument("--omp", type=int, default=4)
    parser.add_argument("-i", default="calculation.inp")
    parser.add_argument("-o", default="calculation.out")
    action.add_argument(
        "--fit-hubbard",
        metavar="OUTPUT",
        help="Apply converged MTLR output to -i and print the fitted input",
    )
    action.add_argument(
        "--report-qvf", type=Path, metavar="JSON", help="Archive a numerical report in QVF"
    )
    parser.add_argument(
        "--report-xyz", type=Path, metavar="XYZ", help="Optional geometry for --report-qvf"
    )
    action.add_argument("--free-energy", type=Path, metavar="JSON")
    action.add_argument("--embed-optimize", type=Path, metavar="XYZ")
    action.add_argument(
        "--pw-series",
        type=Path,
        metavar="TRAJECTORY",
        help="Recompute SIRIUS orbitals and FFT grids for each selected snapshot",
    )
    action.add_argument(
        "--experiment",
        type=Path,
        metavar="JSON",
        help="Run a structured scientific workflow with the current structure or saved inputs",
    )
    action.add_argument("--adaptive-series", type=Path, metavar="TRAJECTORY")
    action.add_argument(
        "--series",
        type=Path,
        metavar="JSON",
        help="Generate independent cases, scan settings and run locally or submit to an installed site queue",
    )
    parser.add_argument(
        "--resume", action="store_true", help="Verify completed workflow steps and continue"
    )
    parser.add_argument("--target", default="Local", help="Installed queue profile or Local")
    parser.add_argument("--minutes", default=60, type=int)
    parser.add_argument("--memory-mb", default=4000, type=int)
    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="Local cases running concurrently. A remote queue schedules cases independently.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Generate the case folders without launching jobs",
    )
    return parser


def main():
    parser = arguments()
    args = parser.parse_args()
    if args.minimum_ps is not None and not args.md_audit:
        parser.error("--minimum-ps requires --md-audit")
    if args.equilibrate_fs and not args.md_audit:
        parser.error("--equilibrate-fs requires --md-audit")
    if args.ligand and not args.parameterize:
        parser.error("--ligand requires --parameterize host.pdb")
    try:
        if args.results:
            import json

            from .api import read_results

            print(
                json.dumps(
                    read_results(args.results, args.quantity), allow_nan=False, ensure_ascii=False
                )
            )
            return
        if args.quantity is not None:
            parser.error("--quantity requires --results")
        if args.report_qvf:
            from .workflow_results import export_json

            if args.o == "calculation.out":
                raise ValueError("Choose a QVF output with -o")
            print(export_json(args.report_qvf, args.o, args.report_xyz))
            return
        if args.series:
            import json

            from .batch import run

            print(json.dumps(run(args), indent=2, allow_nan=False))
            return
        if args.list_models or args.register_model or args.stage_model:
            import json

            from .model_store import library, register, stage

            if args.stage_model:
                print(stage(*args.stage_model).name)
            else:
                print(
                    json.dumps(
                        register(*args.register_model, args.model_family)
                        if args.register_model
                        else library(),
                        indent=2,
                    )
                )
            return
        if args.fit_hubbard:
            from .response import fitted_input

            print(
                fitted_input(Path(args.i).read_text(), Path(args.fit_hubbard).read_text()), end=""
            )
            return
        if args.free_energy:
            import json

            from .sampling import evaluate

            result = evaluate(args.free_energy)
            if args.o and args.o != "calculation.out":
                from .qvf_output import digest, write

                write(
                    args.o,
                    dict(result, protocol="Free energy", input_sha256=digest(args.free_energy)),
                )
            print(json.dumps(result, allow_nan=False))
            return
        if args.embed_optimize:
            import json

            from .core import Structure
            from .embed_opt import optimize

            if not args.settings or not args.o:
                raise ValueError("Choose --settings, --embed-forces and -o NEW_FOLDER")
            report = optimize(
                Structure.from_xyz(args.embed_optimize),
                json.loads(Path(args.settings).read_text()),
                args.o,
                Plan(args.mpi, args.omp),
                args.embed_forces,
                args.charge,
                args.multiplicity,
                delta=args.displacement,
            )
            print(json.dumps(report, allow_nan=False))
            return
        if args.experiment:
            import json

            from .pipeline import execute as run

            if not args.o:
                raise ValueError("Choose a new experiment directory")
            print(
                json.dumps(
                    run(
                        args.experiment,
                        args.o,
                        Plan(args.mpi, args.omp, args.memory_mb, args.minutes),
                        args.charge,
                        args.multiplicity,
                        args.target,
                        args.resume,
                    ),
                    allow_nan=False,
                )
            )
            return
        if args.pw_series:
            import json

            from .pw_series import replay

            if not args.o:
                raise ValueError("Choose a new folder for the SIRIUS trajectory")
            settings = json.loads(Path(args.settings).read_text()) if args.settings else {}
            print(
                replay(
                    args.pw_series,
                    args.o,
                    Plan(args.mpi, args.omp),
                    settings,
                    args.frames,
                    args.charge,
                    args.multiplicity,
                )
            )
            return
        if args.adaptive_series:
            import json

            from .adaptive import series

            if not args.settings or not args.o:
                raise ValueError("Provide --settings and -o NEW_FOLDER")
            print(
                series(
                    args.adaptive_series,
                    json.loads(Path(args.settings).read_text()),
                    args.o,
                    Plan(args.mpi, args.omp),
                    args.frames,
                    args.charge,
                    args.multiplicity,
                )
            )
            return
        if args.embed_series:
            import json

            from .subsystems import embed_series

            if not args.settings or not args.frames or args.o == "calculation.out":
                raise ValueError("Provide --settings JSON_FILE, --frames 1,3-4 and -o NEW_FOLDER")
            print(
                embed_series(
                    args.embed_series,
                    args.frames,
                    json.loads(Path(args.settings).read_text()),
                    args.o,
                    args.charge,
                    args.multiplicity,
                    Plan(args.mpi, args.omp),
                    force_atoms=args.embed_forces,
                    delta=args.displacement,
                )
            )
            return
        if args.frames or args.embed_forces:
            raise ValueError("--frames requires --adaptive-series, --embed-series or --pw-series")
        if args.archive_job:
            from .provenance import archive_job

            if args.o == "calculation.out":
                raise ValueError("Choose a new job directory with -o")
            print(archive_job(args.archive_job, Path(args.o)))
            return
        if args.verify_job:
            from .provenance import verify

            record = verify(args.verify_job)
            print(
                "Verified",
                len(record["materials"]),
                "material files and CP2K",
                record["program"]["version"],
            )
            return
        if args.no_qvf and (args.density_matrix or args.wavefunction):
            raise ValueError("--no-qvf conflicts with explicit QVF conversion")
        if args.delta_scf:
            from .delta_scf import difference

            if args.o == "calculation.out":
                raise ValueError("Specify a new QVF output with -o")
            difference(*args.delta_scf, Path(args.o))
            return
        if (
            args.compare_correlation
            or args.track_states
            or args.suggest_active
            or args.vibrations
            or args.hills
            or args.response
            or args.optical
        ):
            import json

            from .active_path import adapt
            from .studies import convergence, states

            if args.vibrations or args.response or args.optical:
                from vibeviewer.qvf import QVFReader

                from .observables import read
                from .special import harmonic

                with QVFReader(args.vibrations or args.response or args.optical) as r:
                    if r.has_edit_overlay:
                        raise ValueError("Choose unedited CP2K data")
                    if args.optical:
                        from .excitations import optical

                        report = optical(read(r), args.fwhm_ev, args.line_shape, args.polarization)
                    elif args.vibrations:
                        if not r.has_section("modes"):
                            raise ValueError("Missing vibrational modes")
                        report = harmonic(
                            r.read_json_member("modes", "metadata")["frequencies"],
                            args.temperature_k,
                            args.exclude_nonpositive,
                        )
                    else:
                        report = read(r)
                        if report.get("method") not in ("NEB", "RT_PROPAGATION"):
                            raise ValueError("Missing CP2K response")
            elif args.hills:
                from .special import hills

                report = hills(args.hills.read_text())
            elif args.track_states:
                report = states(args.track_states, args.min_overlap)
            elif args.suggest_active:
                report = adapt(args.suggest_active, args.window_ev, args.min_overlap)
            else:
                report = convergence(args.compare_correlation)
            formatted = json.dumps(report, indent=2, allow_nan=False)
            if args.o == "calculation.out":
                print(formatted)
            else:
                with Path(args.o).open("x") as stream:
                    print(formatted, file=stream)
            return
        if args.track_active or args.solve_active_path:
            import json

            from .active_path import solve_path, track_files

            if args.track_active:
                rows = track_files(args.track_active, args.active_indices, args.min_overlap)
                data = json.dumps(rows, allow_nan=False, indent=2)
                if args.o == "calculation.out":
                    print(data)
                else:
                    with Path(args.o).open("x") as stream:
                        print(data, file=stream)
            else:
                if not args.settings or args.o == "calculation.out":
                    raise ValueError("Provide --settings and a new output directory with -o")
                settings = json.loads(Path(args.settings).read_text())
                if not isinstance(settings, dict):
                    raise ValueError("Expected a JSON object")
                print(
                    solve_path(
                        args.solve_active_path,
                        Path(args.o),
                        settings,
                        args.charge,
                        args.multiplicity,
                        Plan(args.mpi, args.omp),
                        args.active_indices,
                        args.min_overlap,
                    )
                )
            return
        if args.compare_backends:
            import json

            try:
                from vibeviewer.qvf import QVFReader
            except ImportError as exc:
                raise ValueError(
                    "Backend comparison requires the vibeviewer desktop package"
                ) from exc
            from .model_validation import compare_backends

            a, b = args.compare_backends
            try:
                with QVFReader(a) as ref, QVFReader(b) as other:
                    print(json.dumps(compare_backends(ref, other), indent=2, allow_nan=False))
            except (KeyError, TypeError, AttributeError) as error:
                raise ValueError("Invalid or incomplete backend result") from error
            return
        if args.space_plan:
            import json

            from .active import space_plan

            nel, n = args.space_plan
            print(json.dumps(space_plan(n, nel, args.multiplicity), indent=2))
            return
        if args.md_audit:
            import json

            from .mdstats import audit_energy

            print(
                json.dumps(
                    audit_energy(args.md_audit, args.equilibrate_fs, minimum_ps=args.minimum_ps),
                    indent=2,
                    allow_nan=False,
                )
            )
            return
        if args.doctor:
            import json

            from .diagnostics import installation

            print(json.dumps(installation(), indent=2))
            return
        if args.capabilities:
            import json

            print(json.dumps(capabilities(), indent=2))
            return
        if args.basis_file and not args.wavefunction:
            raise ValueError("--basis-file requires --wavefunction")
        if args.evaluate_frames or args.magnetic_group:
            from .magnetism import parse_moments, report

            moments = parse_moments(args.moments.read_text()) if args.moments else ()
            if args.magnetic_group:
                report(Path(args.magnetic_group), moments, args.kpoint)
                return
        if args.evaluate_frames:
            from .evaluate import Request, export

            if args.o == "calculation.out":
                raise ValueError("Specify a new output directory with -o")
            export(
                args.evaluate_frames,
                args.o,
                Request(
                    args.field,
                    args.grid_size,
                    args.spin,
                    args.elf_convention,
                    args.kpoint,
                    args.orbital,
                    args.component or ("density" if args.field == "spinor" else "magnitude"),
                    bool(args.track_orbitals or args.k_path),
                    args.degeneracy,
                    tuple(args.k_path or ()),
                    axis=tuple(args.spin_axis),
                    angle=args.spin_angle,
                    moments=moments,
                    operation=args.operation,
                    roots=tuple(args.root_pair),
                ),
            )
            return
        if args.density_points:
            import numpy as np
            from vibeviewer.qvf import QVFReader

            from .partial import point_density

            if args.i == "calculation.inp":
                raise ValueError("Provide a QVF with -i")
            points = np.loadtxt(args.density_points, ndmin=2)
            with QVFReader(args.i) as reader:
                values = point_density(reader, args.wf_section, points)
            target = np.column_stack([points, values])
            header = "x_A y_A z_A density_e_per_bohr3"
            if args.o == "calculation.out":
                np.savetxt(sys.stdout, target, header=header)
            else:
                with Path(args.o).open("x") as stream:
                    np.savetxt(stream, target, header=header)
            return
        if args.compare_active:
            from vibeviewer.qvf import QVFReader

            from .job_panel import compare
            from .observables import read

            items = []
            for path in args.compare_active:
                with QVFReader(path) as reader:
                    result = read(reader)
                    if (
                        result.get("method") != "Active space"
                        or not {"reference", "energy", "solver", "spin2", "occupations"}
                        <= result.keys()
                    ):
                        raise ValueError("Select active-space QVF results")
                    items.append(result)
            if len(items) < 2:
                raise ValueError("Select at least two active-space QVF results")
            print(compare(items))
            return
        if args.parameterize:
            from .amber import parameterize

            parameterize(args.parameterize, Path(args.o), args.ligand)
            return
        if args.validate_models:
            import json

            from .model_validation import validate_models

            result = validate_models(args.validate_models)
            print(json.dumps(result, indent=2, allow_nan=False))
            if not result["passed"]:
                raise SystemExit(1)
            return
        if args.model_info or args.compare_models:
            import json

            from .potentials import compare, inspect_model

            print(
                json.dumps(
                    inspect_model(args.model_info)
                    if args.model_info
                    else compare(args.compare_models),
                    indent=2,
                    allow_nan=False,
                )
            )
            return
        if args.ipi_beads or args.import_pint or args.index_md or args.view_md or args.validate_md:
            from time import monotonic

            updated = [0.0]

            def progress(stage, done, total):
                if monotonic() - updated[0] > 0.25 or done == total:
                    updated[0] = monotonic()
                    print(stage, f"{done}/{total}" if total else done, file=sys.stderr, flush=True)

        if args.validate_md:
            import json

            from .mdvalidate import validate_md

            print(json.dumps(validate_md(args.validate_md, progress=progress), indent=2))
            return
        if args.ipi_beads:
            from .ipi import import_beads

            if len(args.ipi_beads) < 2 or Path(args.o).suffix != ".qvf":
                raise ValueError("Supply the properties, XYZ bead files and -o rings.qvf")
            import_beads(args.ipi_beads[0], args.ipi_beads[1:], Path(args.o), progress=progress)
            return
        if args.ipi:
            from .ipi import launch

            launch(
                *args.ipi,
                Path(args.o),
                args.clients,
                args.ipi_timeout,
                int(args.omp or 1),
                args.ipi_extend,
            )
            return
        if args.import_pint:
            from .pint import polymer

            log = args.import_pint.resolve()
            inp = Path(args.i) if args.i != "calculation.inp" else log.with_suffix(".inp")
            body = input_text(inp)
            project = None
            complete = 0
            with log.open(errors="replace") as f:
                for line in f:
                    if match := re.search(r"GLOBAL\| Project name\s+(\S+)", line):
                        project = match[1]
                    complete += int("PROGRAM ENDED AT" in line)
                    if "[ABORT]" in line or "SCF run NOT converged" in line:
                        raise ValueError("Unsuccessful PINT calculation")
            if complete != 1 or not project or not re.search(r"(?im)^\s*RUN_TYPE\s+PINT\b", body):
                raise ValueError("Provide matching PINT input and completed output")
            outputs = polymer(log, project, body, progress=progress)
            if not outputs:
                raise ValueError(
                    "No new centroid. Check the original bead files and existing archives."
                )
            for name in outputs:
                print(name)
            return
        if args.view_md or args.index_md:
            import json

            try:
                from .playback import QVFError, view
            except ImportError as exc:
                raise ValueError("Playback requires the vibeviewer desktop package") from exc

            settings = json.loads(Path(args.settings).read_text()) if args.settings else {}
            if not isinstance(settings, dict) or not set(settings) <= {
                "block",
                "persist",
                "cell",
                "velocities",
                "forces",
                "nonperiodic",
            }:
                raise ValueError(
                    "Specify only block, persist, cell, velocities, forces and nonperiodic for playback"
                )
            try:
                settings["progress"] = progress
                if args.index_md:
                    from .playback import PlaybackReader

                    settings["persist"] = True
                    with PlaybackReader(args.index_md, **settings) as reader:
                        print(reader.path)
                else:
                    view(args.view_md, settings, args.viewer_port)
            except QVFError as exc:
                raise ValueError(str(exc)) from exc
            return
        if args.elastic_fit or args.analyze or args.stream_md:
            import json

            if args.stream_md:
                from .streaming import stream_md

                opts = json.loads(Path(args.settings).read_text()) if args.settings else {}
                if not isinstance(opts, dict) or "path" in opts:
                    raise ValueError("Supply a JSON object of MD settings")
                data = stream_md(args.stream_md, **opts)
            elif args.elastic_fit:
                import numpy as np

                from .dynamics import stiffness

                table = np.loadtxt(args.elastic_fit, ndmin=2)
                data = stiffness(table[:, :6], table[:, 6:])
            else:
                from vibeviewer.qvf import QVFReader

                from .analysis import analyze

                opts = json.loads(Path(args.settings).read_text()) if args.settings else {}
                with QVFReader(args.analyze) as reader:
                    try:
                        data = analyze(reader, **opts)
                    except (KeyError, TypeError) as exc:
                        raise ValueError("Invalid analysis settings or QVF data") from exc
            print(json.dumps(data, indent=2, allow_nan=False))
            return
        if args.observables:
            import json

            from vibeviewer.qvf import QVFReader

            from .observables import read

            with QVFReader(args.observables) as reader:
                print(json.dumps(read(reader), indent=2, allow_nan=False))
            return
        if args.join_restarts:
            from .restarts import join

            count = join(args.join_restarts, Path(args.o))
            print(f"Wrote {count} MD frames to {args.o}")
            return
        if args.wavefunction:
            if not args.o.lower().endswith(".qvf") or args.i == "calculation.inp":
                raise ValueError(
                    "Supply the companion CP2K log with -i and a new .qvf file with -o"
                )
            try:
                from .wavefunction import convert
            except ImportError as exc:
                raise ValueError("QVF export requires the viewer and qvf-writer packages") from exc
            if args.wavefunction.lower().endswith(".xyz"):
                from .trajectory import pack

                count = pack(
                    Path(args.i), Path(args.wavefunction), Path(args.o), density=args.density_matrix
                )
                print(f"Wrote {count} wavefunctions to {args.o}")
                return
            data = convert(
                Path(args.i),
                Path(args.wavefunction),
                Path(args.basis_file) if args.basis_file else None,
                density=args.density_matrix,
            )
            with Path(args.o).open("xb") as target:
                target.write(data)
            print(f"Wrote {args.o}")
        elif args.generate:
            from .api import Structure, build, load_settings

            settings = load_settings(args.settings) if args.settings else {}
            print(
                build(
                    Structure.from_xyz(args.generate),
                    settings,
                    args.charge,
                    args.multiplicity,
                    ranks=args.mpi,
                    target=args.target,
                ),
                end="",
            )
        elif args.settings:
            raise ValueError("--settings requires --generate")
        elif args.check:
            path = Path(args.i).absolute()
            from .physics import report

            print(report(preflight(path.parent, path.name)))
        elif args.find is not None or args.describe:
            from .schema import details, search, summary

            if args.describe:
                print(
                    summary(
                        details(args.describe.upper().replace("%", "/").removeprefix("CP2K_INPUT/"))
                    )
                )
            else:
                hits = search(args.find, limit=None)
                print(f"CP2K {hits['revision']} · {hits['total']} matches")
                for item in hits["items"]:
                    print(item["path"])
        else:
            Plan(args.mpi, args.omp).launch(
                args.i,
                args.o,
                convert=not args.no_qvf,
                density=args.density_matrix,
                mimic_replay=args.mimic_replay,
                mimic_server=args.mimic_server,
                server_ranks=args.server_ranks,
            )
    except (TypeError, ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


def check_text(text):
    from tempfile import TemporaryDirectory

    if not text.strip():
        raise ValueError("CP2K input is empty")
    if re.search(r"(?im)^\s*@INCLUDE", text):
        raise ValueError("Check includes in the native input directory with vibe-cp2k --check")
    with TemporaryDirectory(prefix="vibe-check-") as work:
        path = Path(work) / "calculation.inp"
        path.write_text(text)
        from .physics import report

        return report(preflight(work))
