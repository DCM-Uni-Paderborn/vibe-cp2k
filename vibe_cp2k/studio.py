"""Portable CP2K workbench for unmodified public desktop releases.

The launchers own the document store or input reader. They neither replace host
methods nor reach into an existing Viewer session. Only verified previews run.
"""

import os
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from threading import RLock

from . import editor, regions
from .fields import installed_fields
from .generator import build, integer
from .physics import inspect
from .runtime import Plan, preflight


@dataclass
class Snapshot:
    structure: object
    charge: int
    mult: int
    frozen: tuple = ()


class SketchSource:
    def __init__(self, store):
        self.store = store

    def choices(self):
        for entry in self.store.entries():
            doc = entry.document
            for key, items in (("solid", doc.periodic_structures), ("species", doc.species)):
                for item in items:
                    if key == "species" and not item.conformers:
                        continue
                    yield {
                        "label": f"{entry.id} · {key} {item.id} · revision {doc.revision}",
                        "identifier": entry.id,
                        "document_revision": doc.revision,
                        key: item.id,
                    }

    def current(self, choice):
        return Snapshot(
            *regions.sketch_geometry(choice, self.store.get(choice["identifier"]).document)
        )


class ViewerSource:
    def __init__(self, reader, state, name):
        self.reader, self.state, self.name = reader, state, name
        self.opening_files = tuple(state.file_names or [])

    def selection(self):
        state = self.state
        if state.active_file_idx or tuple(state.file_names or []) != self.opening_files:
            raise ValueError(
                "This panel belongs to its launch file. Open the other file with vibe-cp2k-viewer."
            )
        if state.trajectory_playing:
            raise ValueError("Pause playback to use the displayed frame.")
        selected = next((s for s in self.reader.sections if s.id == state.selected_section), None)
        if selected and selected.kind == "reaction.path":
            raise ValueError(
                "Export the selected reaction-path geometry to QVF and open that structure."
            )
        return selected, int(
            state.trajectory_frame or 0
        ) if selected and selected.kind == "trajectory" else 0

    def choices(self):
        section, i = self.selection()
        label = self.name
        if section and section.kind == "trajectory":
            label += f" · frame {i + 1}"
        yield {"label": label, "frame": i, "section": section.id if section else None}

    def current(self, choice):
        if choice != next(self.choices()):
            raise ValueError("The displayed frame changed. Refresh the selection.")
        st = self.reader.read_structure()
        section, i = self.selection()
        state = self.state
        if section and section.kind == "trajectory":
            if self.reader.has_edit_overlay:
                raise ValueError(
                    "Choose the edited structure or reset the overlay before selecting a frame."
                )
            trajectory = self.reader.read_trajectory(section.id)
            if not 0 <= i < len(trajectory.coords):
                raise ValueError("Invalid frame")
            atoms = [
                replace(a, position=p.copy())
                for a, p in zip(trajectory.atoms, trajectory.coords[i], strict=True)
            ]
            lattice = st.lattice_vectors
            if "lattice" in section.members:
                lattice = self.reader.read_binary_member(section.id, "lattice")[i].copy()
            st = replace(st, atoms=atoms, lattice_vectors=lattice, bonds=None)
        return Snapshot(
            st,
            integer(state.calc_charge or 0),
            integer(state.calc_multiplicity or 1),
            tuple(state.frozen_atoms or ()),
        )

    def field(self, choice, options, folder):
        from vibeviewer.cube_export import cube_text

        from .evaluate import Request, evaluate, frames, resolve

        self.current(choice)
        section, i = self.selection()
        if not section or section.kind not in (
            "wavefunction.bloch",
            "wavefunction.gto",
            "trajectory",
        ):
            candidates = [
                s
                for s in self.reader.sections
                if s.kind in ("wavefunction.bloch", "wavefunction.gto") or frames(s)
            ]
            if len(candidates) != 1:
                raise ValueError("Select an electronic section or a trajectory with wavefunctions.")
            section = candidates[0]
        if self.reader.has_edit_overlay:
            raise ValueError("Use the original calculation for wavefunction fields.")
        req = Request(**options)
        if not 4 <= req.grid <= 120:
            raise ValueError("Use 4–120 points per axis.")
        wf = resolve(self.reader, section, i)
        structure = self.reader.read_structure(self.reader.named_structure_ref(wf.id))
        grid, values, aux = evaluate(self.reader, wf, req)
        items = {req.field: values}
        if req.field == "nci":
            items["signed_density"] = aux
        for key, data in items.items():
            dest = folder / f"{key}-{i + 1}.cube"
            dest.write_text(
                cube_text(
                    structure, grid, data, title=f"{key} · frame {i + 1}", comment=f"QVF {wf.id}"
                )
            )
        return folder / f"{req.field}-{i + 1}.cube"


class Studio:
    def __init__(self, source, jobs):
        self.source = source
        self.jobs = Path(jobs).resolve(strict=True)
        if not self.jobs.is_dir():
            raise ValueError("Choose an existing working directory")
        self.job = None
        self.folder = None
        self.outputs = []
        self.lock = RLock()
        self.windows = []

    def status(self):
        if self.job is None:
            return {"message": "No local job.", "running": False}
        code = self.job.poll()
        state = (
            "Running"
            if code is None
            else "Completed"
            if code == 0
            else f"Stopped (exit {code}). See run.log and calculation.out"
        )
        if code == 0:
            self.outputs = sorted(
                p for p in self.folder.glob("*.qvf") if p.is_file() and not p.is_symlink()
            )
        return {
            "message": f"{state} · {self.folder}",
            "running": code is None,
            "outputs": [p.name for p in self.outputs],
        }

    def show(self, path):
        self.windows = [p for p in self.windows if p.poll() is None]
        env = os.environ.copy()
        env.pop("VIBEVIEWER_ACCESS_TOKEN", None)
        self.windows.append(
            subprocess.Popen(
                [
                    sys.executable,
                    "-P",
                    "-m",
                    "vibe_cp2k.portable",
                    str(path),
                    "--jobs",
                    str(self.jobs),
                ],
                env=env,
            )
        )
        return {"message": f"Opening {path.name} in a new Viewer."}

    def dispatch(self, data):
        try:
            with self.lock:
                return self.handle(data)
        except (
            KeyError,
            AttributeError,
            IndexError,
            OSError,
            RuntimeError,
            ValueError,
            TypeError,
            subprocess.SubprocessError,
        ) as exc:
            return {"error": str(exc) or "Invalid request"}

    def handle(self, data):
        action = data["action"]
        if action == "list":
            return {
                "sources": list(self.source.choices()),
                "fields": installed_fields(),
                "jobs": str(self.jobs),
                "electronic": isinstance(self.source, ViewerSource),
            }
        if action == "status":
            return self.status()
        if action == "cancel":
            if self.job and self.job.poll() is None:
                os.killpg(self.job.pid, signal.SIGTERM)
            return self.status()
        if action == "open":
            for path in self.outputs:
                if path.name == data["name"] and path.is_file() and not path.is_symlink():
                    return self.show(path)
            raise ValueError("Choose an output from this job")
        if action == "editor":
            return editor.request(data["data"])
        choice = data["source"]
        frame = self.source.current(choice)
        if action == "describe":
            return {"charge": frame.charge, "mult": frame.mult, "atoms": len(frame.structure.atoms)}
        if action == "field" and isinstance(self.source, ViewerSource):
            path = self.source.field(
                choice, data["options"], Path(tempfile.mkdtemp(dir=self.jobs, prefix="fields-"))
            )
            return self.show(path)
        values = data["values"]
        ranks = integer(data["ranks"])
        charge, mult = integer(data["charge"]), integer(data["mult"])
        if action == "workflows":
            from .workflows import desktop, snapshot

            ctx = snapshot(
                frame.structure, values, charge, mult, ranks, integer(data["threads"]), frame.frozen
            )
            if isinstance(self.source, ViewerSource):
                reader = self.source.reader
                path = getattr(reader, "path", None)
                if path and str(path).lower().endswith(".qvf") and not reader.has_edit_overlay:
                    ctx["qvf"] = str(path)
            return desktop(ctx)
        if action in ("regions", "apply_regions"):
            return regions.edit(data, frame.structure, values, charge, mult, ranks, frame.frozen)
        if action not in ("preview", "run"):
            raise ValueError("Unexpected action")
        text = build(frame.structure, values, charge, mult, frame.frozen, ranks)
        if action == "preview":
            return {
                "text": text,
                "message": " ".join(inspect(text))
                or "Review the input and settings before running.",
            }
        if self.job and self.job.poll() is None:
            raise ValueError("Wait for the current job to finish or stop it.")
        if text != data.get("text"):
            raise ValueError("The geometry or input changed. Preview the updated calculation.")
        plan = Plan(ranks, integer(data["threads"]))
        plan.validate()
        folder = Path(tempfile.mkdtemp(dir=self.jobs, prefix="cp2k-"))
        (folder / "calculation.inp").write_text(text)
        preflight(folder)
        with (folder / "run.log").open("xb") as log:
            self.job = subprocess.Popen(
                [
                    sys.executable,
                    "-P",
                    "-c",
                    "from vibe_cp2k.runtime import main; main()",
                    "--mpi",
                    str(ranks),
                    "--omp",
                    str(plan.threads),
                    "-i",
                    "calculation.inp",
                    "-o",
                    "calculation.out",
                ],
                cwd=folder,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        self.folder = folder
        self.outputs = []
        return self.status()
