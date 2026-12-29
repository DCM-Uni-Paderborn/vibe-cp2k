"""Register as a Sketcher writer. Preserve the native species, job and run model."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .core import Atom, Structure
from .generator import build, integer
from .inputs import prepare
from .runtime import Plan

TASKS = {"sp": "single_point", "opt": "optimization", "freq": "frequencies"}


def installed_writer():
    """Return our provider, or the native writer when it has no panel attached."""
    from vibesketcher.inputs import writers

    current = next((w for w in writers() if w.name == "cp2k"), None)
    if current is None or type(current).__module__ == __name__:
        return current
    if type(current).__module__ == "vibesketcher.inputs.cp2k":
        from vibesketcher.inputs import registry

        panels = getattr(registry, "registered_panels", None)
        provider = panels().get("cp2k") if callable(panels) else None
        if provider is None:
            return current
        if type(provider).__module__ == __name__:
            return provider
    raise ValueError("cp2k is already registered by a different package")


def parameters(spec):
    data = getattr(spec, "engine_settings", None)
    if data is not None:
        if set(data) != {"cp2k"}:
            raise ValueError("Select CP2K settings for this calculation")
        return data["cp2k"]
    return getattr(spec, "cp2k", None)


def writer():
    """Load the writer only once Sketcher has initialized its registry."""
    from vibesketcher.document import JobSpec
    from vibesketcher.inputs.base import InputFile, InputWriter, first_conformer, needs_conformer

    extended = "engine_settings" in JobSpec.model_fields

    class CP2KWriter(InputWriter):
        name = "cp2k"
        title = "CP2K"
        periodic = True
        panel_api = launch_api = 1
        legacy_settings = True

        @staticmethod
        def routes(router, entry):
            from .sketch_routes import routes

            routes(router, entry)

        @staticmethod
        def module():
            return Path(__file__).with_name("sketch_panel.js").read_text()

        @staticmethod
        def staged_name(filename):
            return "calculation.inp"

        @staticmethod
        def launch(folder, runner, name, spec, ranks, minutes):
            return submit_job(folder, runner, name, spec, ranks, minutes)

        description = (
            "CP2K (Quickstep, FIST, QM/MM, EIP, NNP and native templates)"
            if extended
            else "CP2K Quickstep (GPW)"
        )
        tasks = frozenset(TASKS)
        if extended:
            tasks |= {"energy_force", "md", "pint", "cell_opt", "external"}
        fields = frozenset({"method", "basis", "resources"} if extended else {"method", "basis"})

        def _refusals(self, species, spec):
            reasons = needs_conformer(self.name, species)
            if not reasons and spec.task in self.tasks:
                try:
                    self._render(species, spec)
                except (ValueError, KeyError) as exc:
                    reasons.append(str(exc))
            return reasons

        def _render(self, species, spec):
            conf = first_conformer(species)
            if not extended:
                from .extensions import quickstep

                structure = Structure(
                    [
                        Atom(symbol, np.array(pos))
                        for symbol, pos in zip(conf.symbols, conf.xyz_angstrom, strict=True)
                    ]
                )
                text = quickstep(
                    structure,
                    TASKS[spec.task],
                    spec.method,
                    spec.basis,
                    species.charge,
                    species.multiplicity,
                )
                return [InputFile(f"{species.id}.inp", text, "text/plain")]

            from vibeviewer.elements import SYMBOL_TO_Z
            from vibeviewer.input_writers import InputSettings
            from vibeviewer.qvf import Atom as ViewerAtom
            from vibeviewer.qvf import StructureData

            atoms = [
                ViewerAtom(symbol, np.array(pos), SYMBOL_TO_Z[symbol])
                for symbol, pos in zip(conf.symbols, conf.xyz_angstrom, strict=True)
            ]
            structure = StructureData(atoms, (False, False, False), None, None)
            if parameters(spec) is not None:
                text = render(structure, spec, species.charge, species.multiplicity)
                return [InputFile(f"{species.id}.inp", text, "text/plain")]
            if spec.task not in TASKS:
                raise ValueError("This task requires a CP2K specification")
            settings = InputSettings(
                program="CP2K",
                method=spec.method or "",
                basis=spec.basis or "",
                task=TASKS[spec.task],
                charge=species.charge,
                multiplicity=species.multiplicity,
            )
            bundle = prepare(structure, settings)
            return [InputFile(f"{species.id}.inp", bundle.files[bundle.primary], "text/plain")]

    return CP2KWriter()


def submit_job(folder, runner, name, spec, ranks, minutes):
    from vibeviewer import vq_client

    cpus = spec.resources.nprocs if spec.resources else 1
    per_core = spec.resources.maxcore_mb if spec.resources else None
    if parameters(spec) is not None and ranks != integer(parameters(spec).get("mpi", 1)):
        raise ValueError("MPI rank count differs from the generated CP2K input")
    if ranks < 1 or cpus % ranks:
        raise ValueError("Requested CPUs must be divisible by the number of MPI ranks")
    plan = Plan(ranks, cpus // ranks, per_core * cpus if per_core else 4000, minutes)
    execution = (parameters(spec) or {}).get("execution", "Local")
    if execution != "Local":
        from .targets import submit

        return submit(folder, plan, execution, "vibe-sketcher", name)
    return plan.submit(vq_client.backend(), runner, folder, "vibe-sketcher", name)


def render(structure, spec, charge, mult):
    values = dict(parameters(spec) or {})
    ranks = values.pop("mpi", 1)
    execution = values.pop("execution", "Local")
    return build(structure, values, charge=charge, mult=mult, ranks=ranks, target=execution)


def periodic(solid, spec, minutes, submit, execution="Local"):
    if any(s.occupancy != 1 or s.disorder_group for s in solid.sites):
        raise ValueError("Resolve disorder and partial site occupancies before a CP2K calculation")
    cell = np.asarray(solid.lattice_angstrom, dtype=float)
    atoms = [Atom(s.symbol, np.asarray(s.fractional) @ cell) for s in solid.sites]
    structure = Structure(atoms, solid.pbc, cell)
    values = dict(parameters(spec) or {})
    # The Sketcher builder records the prototype, unlike a bare XYZ file.
    # An explicit mesh (including 1 1 1) always wins.
    builder = (getattr(solid, "provenance", None) or {}).get("builder")
    if (
        values.get("run") == "CELL_OPT"
        and values.get("method", "Quickstep") == "Quickstep"
        and not values.get("kmesh", "").strip()
        and getattr(solid, "cell_setting", "") == "primitive"
        and len(atoms) == 2
        and {a.symbol for a in atoms} == {"Mg", "O"}
        and isinstance(builder, dict)
        and builder.get("prototype") == "rocksalt"
    ):
        values["kmesh"] = "2 2 2"
    ranks = values.pop("mpi", 1)
    selected = values.pop("execution", execution)
    if submit and selected != execution:
        raise ValueError("The destination differs from the preview")
    text = build(
        structure,
        values,
        charge=solid.charge or 0,
        mult=solid.multiplicity or 1,
        ranks=ranks,
        target=selected,
    )
    if not submit:
        return {"text": text}
    with TemporaryDirectory(prefix="vibe-cp2k-") as directory:
        folder = Path(directory)
        (folder / "calculation.inp").write_text(text)
        if execution != "Local":
            from .targets import submit as remote

            ranks = integer((parameters(spec) or {}).get("mpi", 1))
            cpus = spec.resources.nprocs if spec.resources else 1
            if ranks < 1 or cpus % ranks:
                raise ValueError("Check MPI ranks and threads")
            mem = spec.resources.maxcore_mb if spec.resources else None
            plan = Plan(ranks, cpus // ranks, mem * cpus if mem else 4000, minutes)
            return {"job": remote(folder, plan, execution, "vibe-sketcher", "cp2k-" + solid.id)}
        from vibeviewer import vq_client

        runner = (vq_client.backend().programs().get("cp2k") or {}).get("binary")
        if not runner:
            raise ValueError("Register the local CP2K launcher in vq")
        job = submit_job(
            folder,
            runner,
            "cp2k-" + solid.id,
            spec,
            integer((parameters(spec) or {}).get("mpi", 1)),
            minutes,
        )
    return {"job": job}
