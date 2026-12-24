"""Singlet CASCI on CP2K's restricted active-space socket."""

import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from .fields import SOLVERS
from .runtime import SOURCE, SUITE

MARKER = "# vibe-cp2k solver = vibe-qc CASCI"
CLIENTS = Path(os.environ.get("CP2K_ACTIVE_SPACE_TOOLS", SOURCE / "tools/active_space"))
QC = Path(os.environ.get("VIBE_QC_PYTHON", SUITE / "qc/bin/python"))


WORKER = Path(os.environ.get("CP2K_SOLVER_PYTHON", SUITE / "active-space/bin/python"))
if not WORKER.is_file() and not os.environ.get("CP2K_SOLVER_PYTHON"):
    WORKER = Path(sys.executable)


def dimensions(n, nel, solver="vibe-qc CASCI"):
    if not 0 < nel < 2 * n or nel % 2 or n > 63:
        raise ValueError(
            "CASCI needs an even electron count in a partially occupied restricted space"
        )
    size = math.comb(n, nel // 2) ** 2
    if solver == SOLVERS[0] and size > 2500:
        raise ValueError(f"{size} determinants exceed this local dense CASCI setup (2500)")
    if solver == "Qiskit VQE" and n > 8:
        raise ValueError("Use up to eight spatial orbitals for the local VQE statevector")
    return size


def block(o, total, axes, mult, natoms=None):
    from .quickstep import section

    if (
        axes != "NONE"
        or mult != 1
        or o.spin == "UKS"
        or o.dispersion != "None"
        or o.xc != "PBE"
        or o.hubbard
    ):
        raise ValueError(
            "CASCI uses a molecular restricted HF reference. Select isolated singlet, default XC and no dispersion or +U."
        )
    nel = o.as_electrons
    if o.as_selection == "AVAS":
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
        indices = list(map(int, o.as_indices.replace(",", " ").split()))
        n = len(indices)
        if (
            not n
            or len(set(indices)) != n
            or min(indices) < 1
            or sum(i <= total // 2 for i in indices) * 2 != nel
        ):
            raise ValueError("Check active MO indices and the number of selected occupied orbitals")
        o.as_virtual = max(indices) - total // 2
        selection = "ORBITAL_SELECTION MANUAL\nACTIVE_ORBITAL_INDICES " + " ".join(
            map(str, indices)
        )
        dimensions(n, nel, o.active)
    if (o.as_selection == "Manual" and nel > total) or (
        o.active == "vibe-qc SCI" and o.as_target < 1
    ):
        raise ValueError("Check the active electron count or determinant target")
    solver = "# vibe-cp2k solver = " + o.active
    if o.active == "vibe-qc SCI":
        solver += f"\n# vibe-cp2k determinants = {o.as_target}"
    from .schema import catalog

    path = "FORCE_EVAL/DFT/ACTIVE_SPACE/AS_SOLVER"
    schema = catalog()
    idx = schema["paths"].get(path)
    modern = idx is not None and "SOCKET" in schema["entries"][idx]["options"]
    return section(
        "ACTIVE_SPACE",
        solver,
        f"ACTIVE_ELECTRONS {nel}" if o.as_selection == "Manual" else "",
        f"ACTIVE_ORBITALS {n}" if o.as_selection == "Manual" else "",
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
        "EPS_ITER 1E-8",
        "EPS_RDM 1E-6",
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
    if (
        not (CLIENTS / "embedding.py").is_file()
        or not (QC if name == SOLVERS[0] else WORKER).is_file()
    ):
        raise ValueError("Configure CP2K_ACTIVE_SPACE_TOOLS and the solver Python environment")
    if (
        name != SOLVERS[0]
        and not (CLIENTS / ("client-" + name.split()[-1].lower() + ".py")).is_file()
    ):
        raise ValueError(f"{name} requires the corresponding CP2K active-space client")
    return name


def worker_command(name, text):
    if name == SOLVERS[0]:
        return [QC, "-I", Path(__file__).with_name("casci_client.py"), CLIENTS]
    client = CLIENTS / ("client-" + name.split()[-1].lower() + ".py")
    args = [
        WORKER,
        "-I",
        "-c",
        "import sys,runpy;sys.path.insert(0,sys.argv.pop(1));sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name='__main__')",
        CLIENTS,
        client,
        "--output",
        "casci.npz",
    ]
    if name.startswith("vibe-qc"):
        args += ["--backend", "vibe"]
    if name == "vibe-qc SCI":
        m = re.search(r"(?m)^\s*# vibe-cp2k determinants = ([1-9]\d*)\s*$", text)
        if not m:
            raise ValueError("Missing SCI determinant target")
        args += ["--determinants", m[1]]
    return args


def launch(command, env, out, text):
    name = selected(text)
    args = worker_command(name, text)
    socket = Path("embedding_socket")
    state = Path("casci.npz")
    if any(p.exists() or p.is_symlink() for p in (socket, state, Path("solver.json"))):
        raise ValueError(
            "Start CASCI in a clean job directory. Existing socket or CASCI results are preserved."
        )

    def cancel(*_):
        raise SystemExit(143)

    previous = signal.signal(signal.SIGTERM, cancel)
    processes = []
    try:
        server = subprocess.Popen(command, env=env)
        processes.append(server)
        worker = subprocess.Popen(
            args,
            env=env | {"OMP_NUM_THREADS": "1"},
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
        Path("solver.json").write_text(json.dumps({"solver": name, "converged": True}) + "\n")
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
