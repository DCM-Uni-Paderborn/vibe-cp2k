"""Guided native run types using the same structure and force environment as the editor."""

import json
import re

import numpy as np

from .edit import Block, parse, select
from .quickstep import section
from .subsystems import valid_group

GUIDED = {"MC", "TAMC", "TMC", "EHRENFEST_DYN", "BSSE", "NEGF", "MIMIC"}


def partition(text, n):
    groups = json.loads(text or "[]")
    if (
        not isinstance(groups, list)
        or len(groups) < 2
        or sorted(i for group in groups for i in valid_group(group, n)) != list(range(1, n + 1))
    ):
        raise ValueError("Supply disjoint 1-based lists covering the entire structure")
    return groups


def atom_list(ids):
    return "LIST " + " ".join(map(str, ids))


def bsse(o, symbols, sub, charge, mult):
    from .core import SYMBOL_TO_Z
    from .generator import integer

    groups = partition(o.bsse_groups, len(symbols))
    states = json.loads(o.bsse_states) if o.bsse_states else [[0, 1] for _ in groups]
    if (
        not isinstance(states, list)
        or len(states) != len(groups)
        or any(not isinstance(s, list) or len(s) != 2 for s in states)
    ):
        raise ValueError("Supply one [charge,multiplicity] pair per fragment")
    if sum(integer(s[0]) for s in states) != charge:
        raise ValueError("Counterpoise fragment charges must add to system charge")
    if len(groups) > 2 and any(s != [0, 1] for s in states):
        raise ValueError("Use explicit configurations for charged or open-shell many-body BSSE")
    for kind in list(sub.children):
        if isinstance(kind, Block) and kind.name == "KIND":
            basis = [
                line
                for line in kind.children
                if isinstance(line, str) and line.startswith(("BASIS_SET ", "ELEMENT "))
            ]
            sub.children.append(Block("KIND", kind.argument + "_ghost", [*basis, "GHOST"]))
    full = " ".join("1" for _ in groups)
    configs = []
    for i, (group, state) in enumerate(zip(groups, states, strict=True)):
        q, m = map(integer, state)
        n = sum(SYMBOL_TO_Z[symbols[j - 1]] for j in group) - q
        if not 1 <= m <= n + 1 or (n - m + 1) % 2:
            raise ValueError(f"Incompatible BSSE fragment {i + 1} charge or multiplicity")
        mask = " ".join(str(int(j == i)) for j in range(len(groups)))
        if len(groups) == 2:
            configs.extend(
                section(
                    "CONFIGURATION",
                    "GLB_CONF " + glb,
                    "SUB_CONF " + mask,
                    f"CHARGE {q}",
                    f"MULTIPLICITY {m}",
                )
                for glb in [mask, full]
            )
    if configs:
        configs.append(
            section(
                "CONFIGURATION",
                "GLB_CONF " + full,
                "SUB_CONF " + full,
                f"CHARGE {charge}",
                f"MULTIPLICITY {mult}",
            )
        )
    return section("BSSE", *(section("FRAGMENT", atom_list(g)) for g in groups), *configs)


def sampling(o, n, ranks):
    from .generator import integer, numbers

    if o.run == "MC":
        hybrid = o.sample_ensemble == "Hybrid MC"
        fraction = 0 if hybrid else 1 if o.sample_ensemble == "Translation" else 0.5
        return section(
            "MC",
            "ENSEMBLE TRADITIONAL",
            f"NSTEP {o.sample_steps}",
            f"TEMPERATURE {o.sample_temp:g}",
            "NMOVES 1",
            "IPRINT 1",
            "LSTOP F",
            "PRESSURE 1.013",
            "ETA 0",
            "VIRIAL_TEMPS 300",
            "RESTART_FILE_NAME mc_restart",
            section("AVBMC", "AVBMC_ATOM 1", "AVBMC_RMIN 1.0", "AVBMC_RMAX 5.0", "PBIAS 0.5"),
            "RESTART F",
            "LBIAS F",
            section(
                "MAX_DISPLACEMENTS",
                section("BOX_DISPLACEMENTS", "RMVOLUME 0.1"),
                section(
                    "MOL_DISPLACEMENTS",
                    f"RMTRANS {o.sample_move:g}",
                    "RMROT 15",
                    "RMANGLE 10",
                    "RMBOND 0.07",
                    "RMDIHEDRAL 3",
                ),
            ),
            section(
                "MOVE_PROBABILITIES",
                "PMAVBMC 0",
                "PMHMC 1" if hybrid else "PMHMC 0",
                "PMSWAP 0",
                "PMTRAION 0",
                f"PMTRANS {fraction:g}",
                "PMVOLUME 0",
                section("BOX_PROBABILITIES", "PMHMC_BOX 1", "PMVOL_BOX 1"),
                section(
                    "MOL_PROBABILITIES",
                    "PMAVBMC_MOL 1",
                    "PMROT_MOL 1",
                    "PMSWAP_MOL 1",
                    "PMTRAION_MOL 1",
                    "PMTRANS_MOL 1",
                ),
            ),
        )
    if o.run == "TMC":
        if ranks < 2 or o.tmc_levels < 2 or o.tmc_high <= o.sample_temp:
            raise ValueError(
                "Use multiple MPI ranks, at least two levels and increasing temperatures"
            )
        return section(
            "TMC",
            "ENERGY_FILE_NAME calculation.inp",
            "GROUP_ANALYSIS_NR 1",
            "GROUP_CC_SIZE 0",
            "GROUP_ENERGY_NR 1",
            "GROUP_ENERGY_SIZE 1",
            "INFO_OUT_STEP_SIZE 1",
            f"NR_TEMPERATURE {o.tmc_levels}",
            f"NUM_MC_ELEM {o.sample_steps}",
            "NUM_MV_ELEM_IN_CELL 0",
            "PRESSURE 1",
            "PRINT_CELL T",
            "PRINT_COORDS T",
            "PRINT_ENERGIES T",
            "PRINT_ONLY_ACC F",
            "RESTART_OUT",
            f"TEMPERATURE {o.sample_temp:g} {o.tmc_high:g}",
            section("MOVE_TYPE ATOM_TRANS", "PROB 1", f"SIZE {o.sample_move:g}"),
        )
    pair = [integer(i) for i in o.tamc_pair.split()]
    if len(valid_group(pair, n)) != 2:
        raise ValueError("Select exactly two distance atoms")
    vals = numbers(o.tamc_params)
    if len(vals) != 3 or min(vals) <= 0:
        raise ValueError("Supply positive TAMC mass, coupling and friction")
    return "\n".join(
        [
            section(
                "FREE_ENERGY METADYN",
                section(
                    "METADYN",
                    "LAGRANGE T",
                    "LANGEVIN T",
                    f"TAMCSTEPS {o.tamc_cycles}",
                    f"TEMPERATURE {o.tamc_temp:g}",
                    f"TIMESTEP {o.tamc_dt:g}",
                    section(
                        "METAVAR",
                        "COLVAR 1",
                        f"MASS {vals[0]:g}",
                        f"LAMBDA {vals[1]:g}",
                        f"GAMMA {vals[2]:g}",
                        "SCALE 1",
                    ),
                    section("PRINT", section("COLVAR", section("EACH", "MD 1"))),
                ),
            ),
            section(
                "MC",
                "ENSEMBLE TRADITIONAL",
                f"NSTEP {o.sample_steps}",
                "IPRINT 1",
                "RANDOMTOSKIP 0",
            ),
            section(
                "MD",
                "ENSEMBLE NVE",
                f"STEPS {o.tamc_steps}",
                f"TEMPERATURE {o.sample_temp:g}",
                f"TIMESTEP {o.tamc_dt:g}",
            ),
        ]
    )


def transport(o, symbols, xyz, ranks):
    from .generator import integer, numbers

    groups = partition(o.transport_layers, len(symbols))
    if len(groups) != 7:
        raise ValueError("Select seven ordered transport regions including two cells per contact")
    left, right = groups[:3], groups[-1:-4:-1]
    (bias,) = numbers(o.transport_bias)
    (shift,) = numbers(o.transport_shift)
    low, high, points = o.transport_window.split()
    low, high = numbers(low + " " + high)
    count = integer(points)
    fermi = numbers(o.transport_fermi)
    if (
        low >= high
        or not 2 <= count <= 100000
        or len(fermi) not in (0, 2)
        or ranks % o.transport_ranks
    ):
        raise ValueError("Check NEGF energy window, Fermi estimates and rank divisibility")
    contacts = []
    for i, (a, b, screen) in enumerate([left, right]):
        if [symbols[j - 1] for j in a] != [symbols[j - 1] for j in b]:
            raise ValueError("Match the two bulk cells at each contact in atom order")
        delta = xyz[np.array(a) - 1] - xyz[np.array(b) - 1]
        if not np.allclose(delta, delta[0], rtol=0, atol=1e-5) or np.linalg.norm(delta[0]) < 1e-6:
            raise ValueError("Bulk cells must be rigid translations")
        contacts.append(
            section(
                "CONTACT",
                f"ELECTRIC_POTENTIAL [eV] {bias * (0.5 - i):.12g}",
                f"TEMPERATURE [K] {o.transport_temp:g}",
                f"FERMI_LEVEL {fermi[i]:.12g}\nREFINE_FERMI_LEVEL" if fermi else "",
                section(
                    "BULK_REGION",
                    atom_list(sorted(a + b)),
                    *(section("CELL", atom_list(c)) for c in (a, b)),
                ),
                section("SCREENING_REGION", atom_list(screen)),
            )
        )
    return section(
        "NEGF",
        "INTEGRATION_METHOD SIMPSON",
        "ENERGY_LBOUND -2",
        "EPS_DENSITY 1E-5",
        f"MAX_SCF {o.max_scf}",
        f"NPROC_POINT {o.transport_ranks}",
        f"V_SHIFT {shift:.12g}",
        "V_SHIFT_MAX_ITERS 100",
        *contacts,
        section("SCATTERING_REGION", atom_list(groups[3])),
        section("MIXING", "ALPHA 0.2", "METHOD BROYDEN_MIXING", "NBUFFER 8"),
        section(
            "PRINT",
            *(
                section(
                    key,
                    "FILENAME " + name,
                    f"FROM_ENERGY [eV] {low:g}",
                    f"TILL_ENERGY [eV] {high:g}",
                    f"N_GRIDPOINTS {count}",
                )
                for key, name in [("TRANSMISSION", "transm"), ("DOS", "device")]
            ),
        ),
    )


def setup(text, o, symbols, xyz, axes, charge, mult, ranks):
    if o.run not in GUIDED:
        return text
    # Existing saved native configurations keep ownership of their run section.
    native = {"TAMC": "MC", "EHRENFEST_DYN": "REAL_TIME_PROPAGATION"}.get(o.run, o.run)
    if re.search(r"(?im)^\s*&" + native + r"\b", text):
        return text
    if o.method != "Quickstep" and not (o.run in ("MC", "TMC") and o.method == "FIST"):
        raise ValueError("Use Quickstep for this run type. FIST is available for MC and TMC.")
    root = parse(text)
    force = select(root, "FORCE_EVAL")
    sub = select(force, "SUBSYS")
    n = len(symbols)
    if o.run == "BSSE":
        if axes != "NONE" or o.electronic not in ("GPW", "GAPW", "GAPW · GTH"):
            raise ValueError("Use molecular GPW or GAPW for counterpoise correction")
        force.children.extend(parse(bsse(o, symbols, sub, charge, mult)).children)
    elif o.run in ("MC", "TMC", "TAMC"):
        if o.run == "MC":
            from pathlib import Path

            from .quickstep import quoted

            cell = select(sub, "CELL")
            if axes != "XYZ" or not all(isinstance(line, str) for line in cell.children):
                raise ValueError("MC needs a periodic orthorhombic cell")
            vectors = np.array(
                [
                    list(map(float, line.split()[1:]))
                    for line in cell.children
                    if line.split()[0] in ("A", "B", "C")
                ]
            )
            if (
                vectors.shape != (3, 3)
                or not np.allclose(vectors, np.diag(np.diag(vectors)))
                or min(vectors.diagonal()) <= 0
            ):
                raise ValueError("MC needs an axis-aligned orthorhombic cell")
            cell.children = ["ABC " + " ".join(map(str, vectors.diagonal())), "PERIODIC XYZ"]
            if o.sample_ensemble == "Hybrid MC":
                select(root, "MOTION").children.extend(
                    parse(
                        section(
                            "MD",
                            "ENSEMBLE NVE",
                            f"STEPS {o.hmc_steps}",
                            f"TEMPERATURE {o.sample_temp:g}",
                            f"TIMESTEP {o.hmc_dt:g}",
                        )
                    ).children
                )
            else:
                psf = Path(o.sample_psf).expanduser()
                if not psf.is_absolute() or not psf.is_file():
                    raise ValueError("Traditional molecular moves need one absolute molecule PSF")
                match = re.search(r"(?m)^\s*(\d+)\s+!NATOM", psf.read_text())
                size = int(match[1]) if match else 0
                if size < 1 or n % size or list(symbols[:size]) * (n // size) != list(symbols):
                    raise ValueError("Repeat a single PSF molecule in matching atom order")
                topo = select(sub, "TOPOLOGY")
                if any(c != "CONN_FILE_FORMAT OFF" for c in topo.children):
                    raise ValueError("Use Hybrid MC to retain the selected topology")
                topo.children = [
                    "CONN_FILE_FORMAT MOL_SET",
                    *parse(
                        section(
                            "MOL_SET",
                            section(
                                "MOLECULE",
                                f"NMOL {n // size}",
                                "CONN_FILE_NAME " + quoted(str(psf)),
                            ),
                        )
                    ).children,
                ]
        if o.run == "TMC":
            if (
                o.walltime
                and sum(int(x) * 60**i for i, x in enumerate(reversed(o.walltime.split(":")))) <= 20
            ):
                raise ValueError("TMC reserves 20 seconds to finish. Raise WALLTIME.")
            select(root, "GLOBAL").children.append("PROGRAM TMC")
            if not o.walltime:
                select(root, "GLOBAL").children.append("WALLTIME 3600")
        if o.run == "TAMC":
            sub.children.extend(
                parse(section("COLVAR", section("DISTANCE", "ATOMS " + o.tamc_pair))).children
            )
        select(root, "MOTION").children.extend(parse(sampling(o, n, ranks)).children)
    elif o.run == "EHRENFEST_DYN":
        if axes != "NONE" or o.electronic not in ("GPW", "GAPW", "GAPW · GTH"):
            raise ValueError("Use molecular GPW or GAPW for the Ehrenfest builder")
        dft = select(force, "DFT")
        direction = " ".join(str(int(k == o.ehrenfest_pulse)) for k in "XYZ")
        pulse = o.ehrenfest_pulse != "Off"
        dft.children.extend(
            parse(
                section(
                    "REAL_TIME_PROPAGATION",
                    "EPS_ITER 1E-8",
                    "MAX_ITER 30",
                    "INITIAL_WFN SCF_WFN",
                    "MAT_EXP PADE",
                    "PERIODIC F",
                    "PROPAGATOR ETRS",
                    "APPLY_DELTA_PULSE T" if pulse else "",
                    f"DELTA_PULSE_DIRECTION {direction}" if pulse else "",
                    f"DELTA_PULSE_SCALE {o.ehrenfest_scale:g}" if pulse else "",
                )
            ).children
        )
        select(dft, "PRINT").children.extend(parse(section("MOMENTS", "PERIODIC F")).children)
        select(root, "MOTION").children.extend(
            parse(
                section(
                    "MD",
                    "ENSEMBLE NVE",
                    f"STEPS {o.ehrenfest_steps}",
                    f"TIMESTEP [au_t] {o.ehrenfest_dt:g}",
                    f"TEMPERATURE {o.ehrenfest_temp:g}",
                )
            ).children
        )
    elif o.run == "NEGF":
        if (
            axes != "XYZ"
            or o.electronic != "GPW"
            or o.kmesh
            or mult != 1
            or o.scf not in ("Auto", "Diagonalization", "Smearing")
        ):
            raise ValueError(
                "Use a periodic GPW cell with multiplicity 1, Γ and diagonalization for NEGF"
            )
        scf = select(select(force, "DFT"), "SCF")
        scf.children = [
            c for c in scf.children if not isinstance(c, str) or not re.match(r"ADDED_MOS\b", c)
        ]
        scf.children.append("ADDED_MOS -1")
        if o.scf == "Diagonalization":
            scf.children.extend(
                parse(
                    section(
                        "SMEAR",
                        "METHOD FERMI_DIRAC",
                        f"ELECTRONIC_TEMPERATURE [K] {o.transport_temp:g}",
                    )
                ).children
            )
        if o.scf == "Auto":
            scf.children.extend(
                parse(section("MIXING", "ALPHA 0.3", "NBUFFER 8", "METHOD BROYDEN_MIXING")).children
            )
            scf.children.extend(
                parse(
                    section(
                        "SMEAR",
                        "METHOD FERMI_DIRAC",
                        f"ELECTRONIC_TEMPERATURE [K] {o.transport_temp:g}",
                    )
                ).children
            )
        root.children.extend(parse(transport(o, symbols, xyz, ranks)).children)
    elif o.run == "MIMIC":
        if axes != "NONE" or o.electronic != "GPW":
            raise ValueError("Choose isolated GPW for the MiMiC QM client")
        if o.mimic_mode == "CP2K + GROMACS":
            from .coupling import MARKER

            marker = f"{MARKER}{o.mimic_steps} {o.mimic_dt:.14g}"
            if o.mimic_ensemble == "Langevin":
                if o.mimic_seed > 2147483646:
                    raise ValueError("Choose a positive 31-bit thermostat seed")
                marker += f" {o.mimic_temp:.14g} {o.mimic_gamma:.14g} {o.mimic_seed}"
            root.children.insert(0, marker)
        else:
            root.children.insert(0, "# MiMiC QM client. Launch with the matching MCL server.")
    return "\n".join(root.lines()) + "\n"


def mimic_command(cmd, env, mpi, ranks, server, server_ranks, replay):
    """Build an explicit client launch. Never execute commands in an input file."""
    import os
    import subprocess

    from .discovery import mpi_command
    from .runtime import limits

    banner = subprocess.check_output([cmd[0], "--version"], text=True, timeout=20)
    if not re.search(r"(?im)^\s*cp2kflags:.*\bmimic\b", banner):
        raise ValueError("Select a CP2K build with MiMiC via CP2K_MIMIC_EXECUTABLE")
    if replay and server:
        raise ValueError("Choose MCL replay or an MPI server")
    if replay:
        if not replay.is_file() or replay.is_symlink():
            raise ValueError("Choose a regular MCL test log")
        env.update(MCL_COMM_MODE="TEST_STUB", MCL_PROGRAM="1", MCL_TEST_DATA=str(replay.resolve()))
    elif server:
        total = ranks + server_ranks
        cap = int(env.get("VQ_CPUS", limits()[0]))
        if server_ranks < 1 or total * int(env["OMP_NUM_THREADS"]) > cap:
            raise ValueError("Check partner ranks and total local thread count")
        if not os.path.isabs(server[0]) or not os.access(server[0], os.X_OK) or ":" in server:
            raise ValueError(
                "Supply the absolute executable path and arguments for one local MCL server"
            )
        launch = mpi_command(mpi, total)
        launch[2] = str(server_ranks)
        env.pop("MCL_COMM_MODE", None)
        return [*launch, *server, ":", "-np", str(ranks), *cmd]
    elif not env.get("MCL_COMM_MODE"):
        raise ValueError("Launch together with --mimic-server or select --mimic-replay")
    return [*mpi_command(mpi, ranks), *cmd] if ranks > 1 else cmd
