"""Restricted and spin-resolved CI on CP2K's active-space socket."""

import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from .fields import AUTO_CI, SOLVERS
from .runtime import SOURCE, SUITE

DENSE_LIMIT = 2500

MARKER = "# vibe-cp2k solver = vibe-qc CASCI"
_installed = SUITE / "libexec/cp2k-active-space"
CLIENTS = Path(
    os.environ.get(
        "CP2K_ACTIVE_SPACE_TOOLS",
        _installed
        if (_installed / "embedding.py").is_file() and not os.getenv("CP2K_SOURCE_DIR")
        else SOURCE / "tools/active_space",
    )
)
QC = Path(os.environ.get("VIBE_QC_PYTHON", SUITE / "qc/bin/python"))


WORKER = Path(os.environ.get("CP2K_SOLVER_PYTHON", SUITE / "active-space/bin/python"))
if not WORKER.is_file() and not os.environ.get("CP2K_SOLVER_PYTHON"):
    WORKER = Path(sys.executable)


def dimensions(n, nel, solver="vibe-qc CASCI", mult=1, unrestricted=False):
    na = (nel + mult - 1) // 2
    nb = nel - na
    if (
        not 0 < nel < 2 * n
        or na - nb != mult - 1
        or mult < 1
        or nb < 0
        or na > n
        or (n > 63 and solver != "block2 DMRG")
        or (not unrestricted and mult != 1)
    ):
        raise ValueError("Check active electron count, spin multiplicity and orbital count")
    if solver == "block2 DMRG" and n < 3:
        raise ValueError("block2 requires at least three active orbitals")
    if unrestricted and solver == SOLVERS[0] and 2 * n > 63:
        raise ValueError("Use PySCF FCI for more than 31 separate alpha/beta orbitals")
    size = math.comb(n, na) * math.comb(n, nb)
    if solver == SOLVERS[0] and size > DENSE_LIMIT:
        raise ValueError(f"{size} determinants exceed this local dense CASCI setup ({DENSE_LIMIT})")
    if solver == "Qiskit VQE" and n > 8:
        raise ValueError("Use up to eight spatial orbitals for the local VQE statevector")
    return size


def space_plan(n, nel, mult=1, unrestricted=False):
    """Report exact fixed-Ms dimensions. Storage figures are per array, not peak memory."""
    separate = unrestricted or mult != 1
    count = dimensions(n, nel, "PySCF FCI", mult, separate)
    dense = count <= DENSE_LIMIT and (not separate or 2 * n <= 63)
    return {
        "electrons": nel,
        "orbitals": n,
        "multiplicity": mult,
        "determinants": count,
        "ci_vector_bytes": 8 * count,
        "dense_hamiltonian_bytes": 8 * count * count,
        "spatial_two_body_block_bytes": 8 * n**4,
        "solver": SOLVERS[0] if dense else "PySCF FCI",
    }


def schedule(text, final):
    stages = []
    for row in text.splitlines():
        if not row.strip():
            continue
        bond, sweeps = map(int, row.split())
        if not 2 <= bond <= final or sweeps < 4 or (stages and stages[-1][0] > bond):
            raise ValueError(
                "Use nondecreasing DMRG bonds up to the final dimension and at least four sweeps per stage"
            )
        stages.append([bond, sweeps])
    return stages


def block(o, total, axes, mult, natoms=None):
    from .quickstep import section

    if axes != "NONE" or o.dispersion != "None" or o.xc != "PBE" or o.hubbard:
        raise ValueError(
            "Select molecular HF with default XC and no dispersion or +U for active-space CI."
        )
    unrestricted = mult != 1 or o.spin == "UKS"
    chosen = o.active
    if chosen == AUTO_CI and o.as_selection != "Manual":
        # The number of selected orbitals is known only after projection.
        chosen = "PySCF FCI"
    if unrestricted and chosen not in (
        AUTO_CI,
        SOLVERS[0],
        "vibe-qc FCI",
        "PySCF FCI",
        "Qiskit VQE",
        "block2 DMRG",
    ):
        raise ValueError(
            "Choose vibe-qc CASCI or FCI, PySCF FCI, block2 DMRG or Qiskit VQE for separate spin orbitals"
        )
    nel = o.as_electrons
    if o.as_selection == "Canonical ROKS":
        if mult <= 1 or chosen not in ("block2 DMRG", "PySCF FCI", "vibe-qc FCI", SOLVERS[0]):
            raise ValueError(
                "Canonical ROKS requires high spin and a spin-resolved FCI, CASCI or DMRG solver"
            )
        n = o.as_orbitals
        dimensions(n, nel, chosen, mult, True)
        if (total - nel) % 2:
            raise ValueError("ROKS requires doubly occupied inactive orbitals")
        o.as_virtual = n - (nel - mult + 1) // 2
        selection = "ORBITAL_SELECTION CANONICAL"
    elif o.as_selection == "AVAS":
        atoms = list(map(int, o.as_atoms.replace(",", " ").split()))
        shells = o.as_shells.lower().split()
        if (
            not atoms
            or min(atoms) < 1
            or len(atoms) != len(set(atoms))
            or (natoms and max(atoms) > natoms)
            or len(shells) not in (1, len(atoms))
            or any(not re.fullmatch(r"(?:[1-9][spdfg])+", s) for s in shells)
        ):
            raise ValueError("AVAS needs unique atom indices and shell lists such as 2s2p")
        if not 0 < o.as_threshold < 1:
            raise ValueError("AVAS projection threshold must be between zero and one")
        o.as_virtual = -1
        selection = (
            f"PROJECTION_THRESHOLD {o.as_threshold:g}\nORBITAL_SELECTION AVAS\nSUBSPACE_ATOM "
            + " ".join(map(str, atoms))
            + "\nSUBSPACE_SHELL "
            + " ".join(shells)
        )
    else:
        lists = [list(map(int, part.replace(",", " ").split())) for part in o.as_indices.split("|")]
        if unrestricted and len(lists) == 1:
            lists *= 2
        n = len(lists[0])
        if len(lists) != 1 + unrestricted or any(
            not ids or len(ids) != n or len(set(ids)) != n or min(ids) < 1 for ids in lists
        ):
            raise ValueError("Use one unique active orbital list per spin with matching sizes")
        if chosen == AUTO_CI:
            chosen = space_plan(n, nel, mult, unrestricted)["solver"]
        count = dimensions(n, nel, chosen, mult, unrestricted)
        inactive = (total - nel) // 2
        occupied = [(total + mult - 1) // 2]
        if unrestricted:
            occupied.append(total - occupied[0])
        if (total - nel) % 2 or any(
            sum(i <= count for i in ids) != count - inactive
            for ids, count in zip(lists, occupied, strict=True)
        ):
            raise ValueError(
                "Check active MO indices and the number of selected occupied orbitals for each spin"
            )
        o.as_virtual = max(max(ids) for ids in lists) - min(occupied)
        selection = "ORBITAL_SELECTION MANUAL\nACTIVE_ORBITAL_INDICES " + " ".join(
            str(i) for ids in lists for i in ids
        )
    if (o.as_selection != "AVAS" and nel > total) or (
        o.active in ("vibe-qc SCI", "Native SCI") and o.as_target < 1
    ):
        raise ValueError("Check the active electron count or determinant target")
    solver = "# vibe-cp2k solver = " + chosen
    controls = {}
    if chosen in ("vibe-qc FCI", "PySCF FCI", "block2 DMRG"):
        if o.as_roots < 1 or (
            o.as_selection != "AVAS" and o.as_roots > dimensions(n, nel, chosen, mult, unrestricted)
        ):
            raise ValueError("Choose a positive root count within the determinant space")
        controls = {
            "roots": o.as_roots,
            "average": o.as_average == "On",
            "transitions": o.as_transitions == "On",
        }
        if controls["transitions"] and o.as_roots < 2:
            raise ValueError("Transition densities require at least two states")
        if o.as_weights:
            w = list(map(float, o.as_weights.replace(",", " ").split()))
            if (
                len(w) != o.as_roots
                or o.as_roots < 2
                or not all(math.isfinite(x) and x >= 0 for x in w)
                or not 0 < sum(w) < math.inf
            ):
                raise ValueError(
                    "Provide one nonnegative finite weight per state with a positive sum"
                )
            if chosen == "block2 DMRG" and min(w) <= 0:
                raise ValueError("Set positive MPS optimization weights for all roots")
            controls.update(average=True, weights=[x / sum(w) for x in w])
        if chosen == "vibe-qc FCI" and o.as_search:
            if unrestricted or int(o.as_search) < o.as_roots:
                raise ValueError(
                    "Singlet search requires restricted FCI and at least as many search roots as requested states"
                )
            controls["search"] = int(o.as_search)
    if chosen == "PyBEST":
        controls["method"] = o.pair_method
    if chosen == "Qiskit SQD":
        controls = {"seed": o.sqd_seed, "shots": o.sqd_shots, "counts": o.sqd_counts}
        if o.sqd_adaptive and not o.sqd_complete:
            raise ValueError("Set the spin-complete determinant budget for adaptive SQD")
        for key, value in (("spin_complete", o.sqd_complete), ("adaptive", o.sqd_adaptive)):
            if value:
                if int(value) < 1:
                    raise ValueError("Use positive integers for SQD")
                controls[key] = int(value)
    if o.as_gradient == "On":
        if o.as_selection != "Manual" or chosen not in (
            "vibe-qc CASCI",
            "vibe-qc FCI",
            "PySCF FCI",
            "block2 DMRG",
        ):
            raise ValueError(
                "Select canonical indices and a variational FCI or DMRG solver for gradients"
            )
        controls["gradient"] = True
    if controls:
        solver += "\n# vibe-cp2k controls = " + json.dumps(controls, separators=(",", ":"))
    if chosen == "block2 DMRG":
        if o.dmrg_threads < 1:
            raise ValueError("Allocate positive block2 threads")
        if o.dmrg_bond < 2 or o.dmrg_sweeps < 4:
            raise ValueError("DMRG needs a bond dimension of at least two and at least four sweeps")
        if o.dmrg_symmetry == "SZ" and not unrestricted:
            raise ValueError("Choose UKS or high-spin ROKS for SZ")
        weight = float(o.dmrg_weight) if o.dmrg_weight else None
        if weight is not None and not 0 < weight <= 1:
            raise ValueError("Check the maximum DMRG discarded weight")
        settings = {
            "threads": o.dmrg_threads,
            "schedule": schedule(o.dmrg_schedule, o.dmrg_bond),
            "symmetry": o.dmrg_symmetry.lower(),
            "bond": o.dmrg_bond,
            "sweeps": o.dmrg_sweeps,
            "tol": o.dmrg_tol,
            "weight": weight,
            "checkpoint": o.dmrg_checkpoint == "On",
            "restart": o.dmrg_restart,
        }
        solver += "\n# vibe-cp2k dmrg = " + json.dumps(settings, separators=(",", ":"))
    if o.active == AUTO_CI and o.as_selection == "Manual":
        solver += f"\n# Exact CI: {count} determinants, {count * 8} bytes per real vector"
    if o.active in ("vibe-qc SCI", "Native SCI"):
        solver += f"\n# vibe-cp2k determinants = {o.as_target}"
    from .schema import catalog

    path = "FORCE_EVAL/DFT/ACTIVE_SPACE/AS_SOLVER"
    schema = catalog()
    idx = schema["paths"].get(path)
    modern = idx is not None and "SOCKET" in schema["entries"][idx]["options"]
    return section(
        "ACTIVE_SPACE",
        solver,
        f"ACTIVE_ELECTRONS {nel}" if o.as_selection != "AVAS" else "",
        f"ACTIVE_ORBITALS {n}" if o.as_selection != "AVAS" else "",
        selection,
        section(
            "MOLDEN ON",
            "FILENAME =active.molden",
            "UNIT BOHR",
            "GTO_KIND SPHERICAL",
            "NDIGITS 16",
            "WRITE_PSEUDO T",
        )
        if "FORCE_EVAL/DFT/ACTIVE_SPACE/&MOLDEN" in schema["paths"]
        else "",
        "AS_SOLVER SOCKET" if modern else "AS_SOLVER QISKIT",
        "EPS_ITER 1E-11" if o.as_gradient == "On" else "EPS_ITER 1E-8",
        "EPS_RDM 1E-9" if o.as_gradient == "On" else "EPS_RDM 1E-6",
        f"MAX_ITER {o.as_steps}",
        "SCF_EMBEDDING T",
        section("SOCKET", "INET F", "HOST embedding_socket"),
        section(
            "ERI", "EPS_INTEGRAL 1E-10", "METHOD FULL_GPW", "OPERATOR COULOMB", "PERIODICITY 0 0 0"
        ),
        section("ERI_GPW", f"CUTOFF {o.cutoff:g}"),
        section(
            "MIXING",
            "ALPHA 0.05",
            "METHOD PULAY_MIXING",
            "NBUFFER 8",
            "PULAY_ALPHA 0.0",
            "PULAY_BETA 0.05",
        ),
    )


def worker_python(name):
    """Allow a dedicated vibe-qc installation beside PySCF/Qiskit workers."""
    if name == SOLVERS[0] or (name.startswith("vibe-qc ") and os.environ.get("VIBE_QC_PYTHON")):
        return QC
    return WORKER


def client_path(name):
    return CLIENTS / ("client-" + name.split()[-1].lower() + ".py")


def selected(text):
    matches = re.findall(r"(?m)^[ \t]*# vibe-cp2k solver = (.+?)\s*$", text)
    if not matches:
        return False
    if len(matches) != 1 or matches[0] not in SOLVERS:
        raise ValueError("Choose one supported local active-space client")
    if (
        not re.search(r"(?im)^\s*AS_SOLVER\s+(?:SOCKET|QISKIT)\b", text)
        or re.search(r"(?im)^\s*(?:INET\s+(?!F(?:ALSE)?\b)|HOST\s+(?!embedding_socket\b))", text)
        or not re.search(r"(?im)^\s*HOST\s+embedding_socket\b", text)
    ):
        raise ValueError("The local client requires the CP2K Unix embedding_socket")
    name = matches[0]
    if not (CLIENTS / "embedding.py").is_file() or not worker_python(name).is_file():
        raise ValueError("Configure CP2K_ACTIVE_SPACE_TOOLS and the solver Python environment")
    if name not in (SOLVERS[0], "External RDM") and not client_path(name).is_file():
        raise ValueError(f"{name} requires the corresponding CP2K active-space client")
    return name


def solver_controls(text):
    controls = re.search(r"(?m)^[ \t]*# vibe-cp2k controls = (.+)$", text)
    cfg = json.loads(controls[1]) if controls else {}
    if not isinstance(cfg, dict):
        raise TypeError("Invalid solver settings")
    return cfg


def worker_command(name, text):
    unrestricted = bool(
        re.search(r"(?im)^[ \t]*(?:UKS|LSD|ROKS)[ \t]+(?:T|TRUE|1|\.TRUE\.)(?=\s|$)", text)
    )
    suffix = ["--uhf"] if unrestricted else []
    if name == SOLVERS[0]:
        return [QC, "-I", Path(__file__).with_name("casci_client.py"), CLIENTS, *suffix]
    if name == "External RDM":
        if unrestricted:
            raise ValueError("Select restricted singlet orbitals")
        return [
            WORKER,
            "-IB",
            Path(__file__).with_name("rdm_client.py"),
            CLIENTS,
            "--output",
            "casci.npz",
        ]
    client = client_path(name)
    args = [
        worker_python(name),
        "-I",
        "-c",
        "import sys,runpy;sys.path.insert(0,sys.argv.pop(1));sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name='__main__')",
        client.parent,
        client,
        "--output",
        "casci.npz",
    ]
    cfg = solver_controls(text)
    if name in ("PySCF FCI", "vibe-qc FCI"):
        args += ["--nroots", str(int(cfg.get("roots", 1)))]
        if cfg.get("average"):
            args.append("--state-avg")
        if cfg.get("search"):
            args += ["--search-roots", str(int(cfg["search"]))]
    if name == "PyBEST":
        args += ["--method", cfg.get("method", "pccd")]
    if name == "Qiskit SQD":
        args += ["--seed", str(int(cfg.get("seed", 42)))]
        if cfg.get("counts"):
            path = Path(cfg["counts"]).expanduser()
            if not path.is_absolute() or not path.is_file():
                raise ValueError("Select an absolute path to the measured SQD counts")
            args += ["--counts", path]
        else:
            args += ["--shots", str(int(cfg.get("shots", 4096)))]
        for key in ("spin_complete", "adaptive"):
            if key in cfg:
                args += ["--" + key.replace("_", "-"), str(int(cfg[key]))]
    if name == "block2 DMRG":
        match = re.search(r"(?m)^[ \t]*# vibe-cp2k dmrg = (.+)$", text)
        settings = json.loads(match[1]) if match else {}
        if not isinstance(settings, dict):
            raise ValueError("Invalid DMRG settings")
        args += [
            "--threads",
            str(int(settings.get("threads", 1))),
            "--backend",
            "block2",
            "--bond-dimension",
            str(settings.get("bond", os.getenv("CP2K_DMRG_BOND", "128"))),
            "--sweeps",
            str(settings.get("sweeps", os.getenv("CP2K_DMRG_SWEEPS", "16"))),
            "--energy-tol",
            str(settings.get("tol", 1e-8)),
            "--symmetry",
            settings.get("symmetry", "auto"),
        ]
        if cfg.get("roots", 1) > 1:
            cfg["schedule"] = settings.get("schedule", [])
        elif settings.get("schedule"):
            args[2:6] = [
                Path(__file__).with_name("staged_dmrg.py"),
                client.parent,
                json.dumps(settings["schedule"]),
            ]
        if settings.get("weight") is not None:
            args += ["--max-discarded-weight", str(settings["weight"])]
        if settings.get("checkpoint"):
            args += ["--checkpoint", "dmrg.mps"]
        if settings.get("restart"):
            path = Path(settings["restart"]).expanduser()
            if not path.is_absolute() or not path.is_file():
                raise ValueError("Select an existing absolute DMRG checkpoint path")
            args += ["--restart", path]
    if name.startswith("vibe-qc"):
        args += ["--backend", "vibe"]
    if name == "PySCF SCI":
        args += ["--backend", "pyscf"]
    if name in ("vibe-qc SCI", "Native SCI"):
        m = re.search(r"(?m)^\s*# vibe-cp2k determinants = ([1-9]\d*)\s*$", text)
        if not m:
            raise ValueError("Missing SCI determinant target")
        args += ["--determinants", m[1]]
    if name in ("PySCF FCI", "vibe-qc FCI", "block2 DMRG") and cfg.get("roots", 1) > 1:
        args[2:6] = [
            Path(__file__).with_name("multistate.py"),
            client.parent,
            "dmrg" if name == "block2 DMRG" else "fci",
            json.dumps(cfg),
        ]
    return args + suffix


def worker_environment(command, env):
    """Keep the one socket client outside the CP2K MPI world."""
    worker = env | {"OMP_NUM_THREADS": "1"}
    step = env.get("SLURM_STEP_ID")
    if Path(command[0]).name == "srun" or (step is not None and not step.isdecimal()):
        # A batch shell may advertise PROCID=0 and STEP_ID=batch. Neither
        # describes this standalone Python process. Keep the allocation and
        # its CPU/GPU visibility, and pass the server its original environment.
        for key in ("SLURM_PROCID", "SLURM_LOCALID", "SLURM_STEP_ID", "SLURM_STEP_NUM_TASKS"):
            worker.pop(key, None)
    return worker


def launch(command, env, out, text):
    name = selected(text)
    args = worker_command(name, text)
    gradient = solver_controls(text).get("gradient", False)
    if gradient:
        from .response_io import clean_environment, native_input, select_engine

        if len(command) != 5 or command[1] != "-i" or command[3] != "-o":
            raise ValueError("Analytical response requires one CP2K MPI rank")
        if any(
            Path(f).exists() or Path(f).is_symlink()
            for f in (
                "response-grid.bin",
                "response-ao.bin",
                "gradient.npy",
                "response-grid.dat",
                "response-matrices.dat",
                "response-export.inp",
            )
        ):
            raise ValueError("Start a gradient calculation in a fresh directory")
        engine, protocol = select_engine("ao")
        command = [str(engine), *command[1:]]
        env = clean_environment(env)
        if protocol == "native":
            command[2] = "response-export.inp"
            exported = native_input(text, "EXPORT", grid=True)
        else:
            env["CP2K_AO_RESPONSE"] = "EXPORT"
    if name == "block2 DMRG" and int(args[args.index("--threads") + 1]) > int(
        env.get("SLURM_CPUS_PER_TASK") or env.get("OMP_NUM_THREADS") or 1
    ):
        raise ValueError("Allocate at least as many threads per CP2K rank as requested for block2")
    socket = Path("embedding_socket")
    state = Path("casci.npz")
    if "--checkpoint" in args and (Path("dmrg.mps").exists() or Path("dmrg.mps").is_symlink()):
        raise ValueError("Start DMRG in a new job directory to preserve the existing checkpoint")
    if any(
        p.exists() or p.is_symlink()
        for p in (socket, state, Path("solver.json"), Path("roots.npz"))
    ):
        raise ValueError(
            "Start CASCI in a clean job directory. Existing socket or CASCI results are preserved."
        )

    if gradient and protocol == "native":
        with Path(command[2]).open("x") as handle:
            handle.write(exported)

    def cancel(*_):
        raise SystemExit(143)

    previous = signal.signal(signal.SIGTERM, cancel)
    processes = []
    try:
        server = subprocess.Popen(command, env=env)
        processes.append(server)
        worker = subprocess.Popen(
            args,
            env=worker_environment(command, env),
        )
        processes.append(worker)
        while server.poll() is None and worker.poll() is None:
            time.sleep(0.15)
        if server.poll() or worker.poll():
            raise ValueError("Local active-space solver or CP2K failed. Check the calculation log.")
        for process in processes:
            try:
                status = process.wait(timeout=45)
            except subprocess.TimeoutExpired as exc:
                raise ValueError("CASCI socket peer did not finish") from exc
            if status:
                raise ValueError(f"CP2K or CASCI failed ({status})")
        log = Path(out).read_text(errors="replace")
        if (
            not state.is_file()
            or "embedding run converged" not in log
            or "PROGRAM ENDED AT" not in log
        ):
            raise ValueError("Active-space embedding did not converge")
        if solver_controls(text).get("transitions") and not Path("roots.npz").is_file():
            raise ValueError("The solver did not return transition densities")
        if gradient:
            import numpy as np

            from .socket_gradient import response

            if protocol == "native":
                from .response_io import pack_grid

                pack_grid(Path.cwd())
                Path("response-grid.dat").unlink()
            if not Path("response-grid.bin").is_file():
                raise RuntimeError("The selected CP2K build has no AO response extension")
            g = response(Path.cwd(), command[0], env, protocol=protocol)
            with Path("gradient.npy").open("xb") as file:
                np.save(file, g, allow_pickle=False)
            Path("response-grid.bin").unlink()
            Path("response-matrices.dat" if protocol == "native" else "response-ao.bin").unlink()
        Path("solver.json").write_text(
            json.dumps(
                {
                    "solver": name,
                    "converged": True,
                    "analytical_gradient": bool(gradient),
                    **({"response_protocol": protocol} if gradient else {}),
                }
            )
            + "\n"
        )
    finally:
        for process in reversed(processes):
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        if socket.is_socket() and not socket.is_symlink():
            socket.unlink()
        signal.signal(signal.SIGTERM, previous)
