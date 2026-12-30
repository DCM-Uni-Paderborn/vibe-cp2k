"""File-independent evaluation of QVF orbitals and weighted electronic fields."""

from dataclasses import dataclass
from inspect import signature
from pathlib import Path

import numpy as np
from vibeviewer.qvf import QVFReader
from vibeviewer.renderers.bloch import BlochWavefunctionRenderer
from vibeviewer.renderers.wavefunction import WavefunctionRenderer

from . import plane_waves, transitions
from .spinor import COMPONENTS, orbital, projected

FIELDS = {
    **transitions.FIELDS,
    "spinor": "Pauli spinor",
    "mx": "Magnetization · x",
    "my": "Magnetization · y",
    "mz": "Magnetization · z",
    "density": "Total density",
    "spin": "Spin density",
    "elf": "ELF",
    "laplacian": "Laplacian of density",
    "nci": "NCI",
    "mo": "Orbital",
}
LEVELS = {
    "transition": 0.005,
    "nto_hole": 0.035,
    "nto_particle": 0.035,
    "spinor": 0.015,
    "mx": 0.01,
    "my": 0.01,
    "mz": 0.01,
    "density": 0.05,
    "spin": 0.02,
    "elf": 0.8,
    "laplacian": 1.0,
    "nci": 0.3,
    "mo": 0.05,
}


@dataclass(frozen=True)
class Request:
    field: str = "density"
    grid: int = 32
    spin: str = "alpha"
    convention: str = "becke"
    kpoint: int = 1
    orbital: int = 1
    component: str = "magnitude"
    track: bool = False
    degeneracy: float = 1e-6
    path: tuple[int, ...] = ()

    axis: tuple[float, ...] = (0.0, 0.0, 1.0)
    angle: float = 0.0
    moments: tuple[tuple[float, ...], ...] = ()
    operation: int = 0
    roots: tuple[int, int] = (0, 1)

    def __post_init__(self):
        if self.operation < 0 or (self.operation and self.field not in ("mo", "spinor")):
            raise ValueError(
                "Symmetry operations require an orbital and a positive operation index"
            )
        if self.angle and self.field not in ("spinor", "mx", "my", "mz"):
            raise ValueError("Select a spinor or magnetization for a spin rotation")

        if (
            self.field not in FIELDS
            or self.spin not in ("alpha", "beta")
            or self.convention not in ("cp2k", "becke")
        ):
            raise ValueError("Invalid field, spin or ELF convention")
        if not np.isfinite(self.degeneracy) or self.degeneracy < 0:
            raise ValueError("Use a nonnegative degeneracy tolerance in hartree")
        if self.track and self.field not in ("mo", "spinor"):
            raise ValueError("Tracking requires an orbital")
        if self.path and (not self.track or len(self.path) < 2 or min(self.path) < 1):
            raise ValueError("Use a sequence of at least two one-based k indices")
        if min(self.kpoint, self.orbital) < 1 or self.component not in (
            COMPONENTS
            if self.field == "spinor"
            else (
                "real",
                "imag",
                "magnitude",
            )
        ):
            raise ValueError("Use positive, one-based orbital and k-point numbers")
        if not 2 <= self.grid <= 120:
            raise ValueError("Choose 2 to 120 grid points per axis")


def frames(section):
    return getattr(section, "_cp2k_links", None) or (
        (section.model_extra or {}).get("x_wavefunction_frames", [])
        if section.kind == "trajectory"
        else []
    )


def resolve(reader, section, frame=0):
    """Match the electronic step to trajectory geometry, even for an external QVF."""
    if reader.has_edit_overlay:
        raise ValueError("Use the original, unedited calculation")
    if section.kind != "trajectory":
        return section
    index = frames(section)
    if not 0 <= frame < len(index):
        raise ValueError("Missing frame wavefunction. Coordinates alone contain no orbitals.")
    link = index[frame]
    wf = reader.get_section(link["wavefunction"])
    ref = link["structure"]
    if (
        reader.named_structure_ref(wf.id) != ref
        or (wf.model_extra or {}).get("x_trajectory_frame") != frame
    ):
        raise ValueError("Inconsistent frame reference")
    structure = reader.read_structure(ref, apply_edits=False)
    data = reader.read_trajectory(section.id)
    if (
        len(data.coords) != len(index)
        or [a.symbol for a in structure.atoms] != [a.symbol for a in data.atoms]
        or not np.allclose(
            data.coords[frame], [a.position for a in structure.atoms], atol=1e-6, rtol=0
        )
    ):
        raise ValueError("Frame coordinates do not match wavefunction")
    if any(structure.pbc) and (
        "lattice" not in section.members
        or not np.allclose(
            reader.read_binary_member(section.id, "lattice")[frame],
            structure.lattice_vectors,
            atol=1e-7,
            rtol=0,
        )
    ):
        raise ValueError("Frame lattice does not match wavefunction")
    return wf


def _plugin_gamma(meta):
    if not meta.get("x_gamma_only"):
        return False
    from vibeviewer.qvf import WavefunctionGTOData

    return (
        bool(meta.get("x_cp2k_periodicity"))
        or "gamma_only" not in WavefunctionGTOData.__annotations__
    )


def supported_fields(reader, section, frame=None):
    """Available quantities, using the wavefunction attached to the requested geometry.

    The Viewer v1 preflight asks about a whole trajectory without supplying its
    frame. In that case advertise the union and check the actual frame on sample.
    Never load the coefficient tensors just to populate a menu.
    """
    if getattr(reader, "has_edit_overlay", False):
        return ()
    if plane_waves.available(reader, section):
        return (
            ("spinor", "density", "mx", "my", "mz", "elf", "laplacian")
            if reader.read_json_member(plane_waves.identifiers(section)[0], "metadata")[
                "components"
            ]
            == 2
            else ("mo", "density", "elf", "laplacian")
        )
    if section.kind == "trajectory":
        links = frames(section)
        if not links:
            return ()
        if frame is None and getattr(section, "_cp2k_links", None):
            frame = 0
        if frame is not None:
            return supported_fields(reader, resolve(reader, section, frame))
        kinds = set()
        for link in links:
            step = reader.get_section(link["wavefunction"])
            if step is None:
                raise ValueError("Missing linked frame wavefunction")
            kinds.update(supported_fields(reader, step))
        return tuple(key for key in FIELDS if key in kinds)
    bloch = section.kind == "wavefunction.bloch"
    if not bloch and section.kind != "wavefunction.gto":
        return ()
    meta = reader.read_json_member(section.id, "mo_metadata")
    quantities = {"mo"}
    if transitions.available(reader, section):
        quantities.update(transitions.FIELDS)
    if bloch:
        from vibeviewer.renderers import bloch as renderer

        mesh = getattr(renderer, "mesh_declared", None)
        st = reader.read_structure(reader.named_structure_ref(section.id))
        if any(st.pbc) and (not all(st.pbc) or mesh is None):
            if not meta.get("x_complete_mesh"):
                return ("mo",)
        elif mesh is None or not mesh(reader, section.id):
            return ("mo",)
    soc = bloch and "x_spinor" in meta
    reference = meta.get("x_scalar_reference_only", False)
    quantities.update(("density", "laplacian", "nci"))
    if not soc:
        quantities.add("elf")
    if not reference:
        if meta.get("spin") == "unrestricted" or soc:
            quantities.add("spin")
        if bloch and (soc or len(set(meta.get("n_mo_per_k") or [])) <= 1):
            quantities.update(("spinor", "mx", "my", "mz"))
    return tuple(key for key in FIELDS if key in quantities)


def field_choices(reader, section):
    if plane_waves.available(reader, section):
        return [
            {"value": key, "title": FIELDS[key] + " · SIRIUS"}
            for key in supported_fields(reader, section)
        ]
    meta = reader.read_json_member(section.id, "mo_metadata")
    labels = dict(FIELDS)
    if "x_spinor" in meta:
        labels["mo"] = "Orbital · scalar reference"
        labels["spin"] = "Spin density · z"
    elif meta.get("x_scalar_reference_only"):
        labels = {key: title + " · scalar reference" for key, title in labels.items()}
    else:
        labels["spinor"] = "Spinor · collinear embedding"
        for key in ("mx", "my", "mz"):
            labels[key] += " · collinear"
    return [{"value": key, "title": labels[key]} for key in supported_fields(reader, section)]


def evaluate(reader, section, req, tracked=None):
    """Return one grid, scalar field and optional NCI colours or density integral."""
    if plane_waves.available(reader, section):
        return plane_waves.evaluate(reader, section, req, tracked)
    if req.field in transitions.FIELDS:
        return transitions.evaluate(reader, section, req)
    if req.operation and req.field == "mo":
        raise ValueError("For a GTO magnetic operation select a spinor")
    bloch = section.kind == "wavefunction.bloch"
    if not bloch and section.kind != "wavefunction.gto":
        raise ValueError("Select QVF Gaussian or Bloch orbitals")
    renderer = (BlochWavefunctionRenderer if bloch else WavefunctionRenderer)(section, reader)
    if req.track and tracked is None:
        raise ValueError("Track the preceding steps before evaluating this orbital")
    row = tracked.coefficients if tracked else None
    n = req.grid
    meta = reader.read_json_member(section.id, "mo_metadata") if bloch else {}
    soc = "x_spinor" in meta
    if meta.get("x_scalar_reference_only") and req.field in ("spinor", "mx", "my", "mz", "spin"):
        raise ValueError(
            "This SOC calculation contains only scalar reference orbitals. Use MO_KP SPINORS or spinor cubes."
        )
    if req.field in ("spinor", "mx", "my", "mz") and not bloch:
        raise ValueError("Pauli spinors require Bloch wavefunctions")
    plugin_bloch = bloch and (
        not all(reader.read_structure(reader.named_structure_ref(section.id)).pbc)
        or not hasattr(renderer, "evaluate_density")
    )
    if plugin_bloch and meta.get("x_complete_mesh"):
        if req.field == "spinor":
            return orbital(renderer, req, tracked)
        from dataclasses import replace

        from .partial import sample

        if req.field not in supported_fields(reader, section):
            raise ValueError(f"{req.field} unavailable for this wavefunction")
        if req.field in ("mx", "my", "mz") or (soc and req.field != "mo"):
            renderer = projected(renderer, req)
        if tracked:
            req = replace(req, kpoint=tracked.kpoint)
        return sample(reader, section, req, row, renderer.load())
    if bloch and not hasattr(renderer, "evaluate_density") and (req.field != "mo" or soc):
        raise ValueError(
            "This Viewer supports only scalar Bloch orbitals, not Bloch fields or spinors"
        )
    if (
        row is not None
        and "coefficients"
        not in signature(renderer.evaluate if bloch else renderer.evaluate_mo).parameters
    ):
        raise ValueError("Orbital tracking requires Viewer support for coefficient overrides")
    override = {"coefficients": row} if row is not None else {}
    if soc and req.field == "elf":
        raise ValueError("A collinear ELF cannot represent noncollinear SOC spinors")
    if req.field not in supported_fields(reader, section):
        raise ValueError(f"{req.field} unavailable for this wavefunction")
    if not bloch and _plugin_gamma(reader.read_json_member(section.id, "mo_metadata")):
        from .partial import sample

        return sample(reader, section, req, row)
    if req.field == "spinor":
        return orbital(renderer, req, tracked)
    if req.field in ("mx", "my", "mz") or (soc and req.field != "mo"):
        renderer = projected(renderer, req)
    if req.field == "density":
        return renderer.evaluate_density(n_per_dim=n)
    if req.field in ("spin", "mx", "my", "mz"):
        return renderer.evaluate_spin_density(n_per_dim=n)
    if req.field == "nci":
        return renderer.evaluate_nci(n_per_dim=n)
    if req.field == "laplacian":
        grid, val = renderer.evaluate_density_laplacian(n_per_dim=n)
    elif req.field == "elf":
        if "convention" in signature(renderer.evaluate_elf).parameters:
            grid, val = renderer.evaluate_elf(n_per_dim=n, spin=req.spin, convention=req.convention)
        elif (
            req.convention == "cp2k"
            and not bloch
            and renderer.load().spin == "restricted"
            and req.spin == "alpha"
        ):
            # The original molecular Viewer exposes the Becke value for one
            # spin. In a closed shell D_alpha / D_uniform(alpha) is also the
            # unregularized spin-summed ratio. Apply the CP2K density floor.
            grid, becke = renderer.evaluate_elf(n_per_dim=n)
            _, rho, _ = renderer.evaluate_density(n_per_dim=n)
            ratio = np.sqrt(np.maximum(0.0, 1.0 / np.maximum(becke.astype(float), 1.0e-30) - 1.0))
            uniform = (
                0.3 * (3 * np.pi**2) ** (2 / 3) * np.maximum(rho.astype(float), 1.0e-10) ** (5 / 3)
            )
            elf = 1.0 / (1.0 + (ratio + 2.87e-5 / uniform) ** 2)
            val = np.where(elf < 1e-4, 0.0, elf).astype(np.float32)
        elif req.spin == "alpha" and req.convention == "becke":
            grid, val = renderer.evaluate_elf(n_per_dim=n)
        else:
            raise ValueError("This Viewer only supports Becke ELF for alpha spin")
    elif bloch:
        grid, psi, dropped = renderer.evaluate(
            (tracked.kpoint if tracked else req.kpoint) - 1,
            int(req.spin == "beta"),
            req.orbital - 1,
            n_per_dim=n,
            **override,
        )
        if dropped > 0:
            raise ValueError("Unsupported shell in Bloch orbital")
        val = {"real": psi.real, "imag": psi.imag, "magnitude": np.abs(psi)}[req.component]
    else:
        wf = renderer.load()
        if req.kpoint != 1 or req.spin == "beta" and wf.spin == "restricted":
            raise ValueError("Unavailable spin or k point")
        channel = "restricted" if wf.spin == "restricted" else req.spin
        grid, val = renderer.evaluate_mo(
            req.orbital - 1, spin=channel, n_per_dim=n, component=req.component, **override
        )
    return grid, val, None


def export(source, output, req):
    """One Cube per step, in a new directory. No dependence on an open viewer."""
    from vibeviewer.cube_export import cube_text

    with QVFReader(Path(source)) as reader:
        sections = [s for s in reader.sections if frames(s)]
        if not sections:
            sections = [
                s
                for s in reader.sections
                if s.kind in ("wavefunction.bloch", "wavefunction.gto")
                or plane_waves.available(reader, s)
            ]
        if req.field in transitions.FIELDS:
            sections = [s for s in sections if s.id == "wf" and transitions.available(reader, s)]
        if len(sections) != 1:
            raise ValueError("Choose one electronic trajectory or calculation")
        section = sections[0]
        from .tracking import Tracker

        if req.operation and frames(section):
            raise ValueError(
                "Magnetic operation indices are frame specific. Select an individual MD frame in the viewer."
            )
        if req.path and (
            (section.kind != "wavefunction.bloch" and not plane_waves.available(reader, section))
            or frames(section)
        ):
            raise ValueError("For a k path use one Bloch calculation")
        if req.track and not req.path and not frames(section):
            raise ValueError("Choose a trajectory or provide a k path")
        tracker = Tracker(req) if req.track else None
        index = frames(section) or [{"step": i} for i in range(len(req.path) or 1)]
        dest = Path(output)
        dest.mkdir()
        for i, link in enumerate(index):
            step = int(link["step"])
            wf = resolve(reader, section, i)
            structure = reader.read_structure(reader.named_structure_ref(wf.id))
            tracked = tracker.advance(reader, wf, i) if tracker else None
            grid, val, aux = evaluate(reader, wf, req, tracked)
            if tracker:
                tracker.save(dest / "tracking.csv", step)
            if not req.path:
                reader.drop_cached(wf.id)
            arrays = {req.field: val}
            if req.field == "nci":
                arrays["signed_density"] = aux
            for key, values in arrays.items():
                with (dest / f"{key}-{step:08d}.cube").open("x") as stream:
                    stream.write(
                        cube_text(
                            structure,
                            grid,
                            values,
                            title=f"{key} · step {step}",
                            comment=f"QVF {wf.id}, lengths in bohr, periodic faces included",
                        )
                    )
            print(f"{i + 1}/{len(index)} · step {step}", flush=True)
