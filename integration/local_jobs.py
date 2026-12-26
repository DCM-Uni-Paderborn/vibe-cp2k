"""Opt-in real jobs through the local Sketcher REST route and Viewer submit action."""

import os
import re
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
from vibesketcher.document import load, new_document, save
from vibesketcher.document.model import JobSpec, Species
from vibesketcher.server import create_app
from vibesketcher.server.store import Store
from vibeviewer import input_writer_panel as panel
from vibeviewer.qvf import QVFReader


def sketcher():
    store = Store()
    doc = new_document().model_copy(update={"species": [Species(id="m1", smiles="O")]})
    entry = store.add(doc)
    with TestClient(create_app(store)) as client:
        response = client.post(
            f"/api/documents/{entry.id}/submit",
            json={
                "revision": 0,
                "program": "cp2k",
                "species": ["m1"],
                "mpi_ranks": 2,
                "wall_minutes": 10,
                "spec": {
                    "task": "sp",
                    "method": "PBE",
                    "basis": "DZVP-MOLOPT-SR-GTH",
                    "engine_settings": {
                        "cp2k": {"run": "ENERGY", "mpi": 2, "wavefunction": "Occupied + 3 virtual"}
                    },
                    "resources": {"nprocs": 4, "maxcore_mb": 1000},
                },
            },
        )
        if response.status_code != 200:
            raise ValueError(response.text[:600])
        body = response.json()
        assert not body["refused"], body["refused"]
        return body["submitted"][0]["run"]


def viewer():
    path = (
        Path(os.environ.get("VIBE_CP2K_PROJECT", Path(__file__).resolve().parents[2]))
        / "examples/vibyverse/water-pbe.qvf"
    )
    state = SimpleNamespace(
        calc_engine="CP2K",
        calc_writer_potentials="{}",
        calc_writer_method="",
        calc_writer_basis="",
        calc_charge=0,
        calc_multiplicity=1,
        calc_writer_task="single_point",
        frozen_atoms=[],
        calc_writer_raw="",
        calc_writer_states=5,
        calc_writer_cutoff=400,
        calc_writer_wall_minutes=10,
        cp2k_mpi=2,
        cp2k_omp=2,
        cpgen_run="ENERGY_FORCE",
        cpgen_properties="PDOS + density + ELF + Hartree",
        cpgen_xml_settings="FORCE_EVAL/DFT/MGRID/REL_CUTOFF = [Ry] 50",
        cp2k_mem=4000,
    )
    with QVFReader(path) as reader:
        window = SimpleNamespace(
            reader=reader,
            server=SimpleNamespace(state=state),
            queue=SimpleNamespace(vq_refresh_jobs=lambda: None),
        )
        assert panel.preview(window), state.status_message
        assert "REL_CUTOFF [Ry] 50" in state.calc_writer_preview
        assert "GTH-PBE-q6" in state.calc_writer_preview
        panel.submit(window)
        assert state.vq_panel_open and state.vq_monitor_active
        return re.search(r"\(([a-f0-9]+)\)", state.status_message).group(1)


def _completed(backend, run, deadline, program):
    from vibesketcher import queue
    from vibeviewer.engine_plugins import job_output

    while True:
        status = backend.status(run.id, tail=0)
        if status["state"] in queue.TERMINAL:
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Check queued run {run.id}")
        time.sleep(2)
    assert status["state"] == "completed", (run.id, status.get("failure_reason"))
    engine, _ = job_output(status.get("program"), status.get("tags"))
    assert engine == {"cp2k": "CP2K", "vibeqc": "vibe-qc", "orca": "ORCA"}[program]
    assert run.directory and run.directory == (status.get("cwd") or status.get("workdir"))
    return status


def verify_jobs(document, timeout=600):
    """Reopen results using the persisted links, independent of the current selection."""
    from vibeviewer import vq_client

    backend = vq_client.backend()
    deadline = time.monotonic() + timeout
    found = {}
    for job in document.jobs:
        assert job.species == "m1"
        for run in job.runs or []:
            _completed(backend, run, deadline, job.program)
            folder = Path(run.directory)
            archives = [folder / run.container] if run.container else list(folder.glob("*.qvf"))
            assert archives, run.id
            with QVFReader(archives[0]) as reader:
                assert any(s.kind == "wavefunction.gto" for s in reader.sections)
                assert [atom.symbol for atom in reader.read_structure().atoms].count("O") == 1
            found[run.group] = (job.program, bool(run.container))
    assert found == {
        "g1": ("cp2k", False),
        "g2": ("vibeqc", True),
        "g3": ("cp2k", False),
        "g4": ("vibeqc", False),
    }
    return len(found)


def _orca_water():
    from vibesketcher.document.embed import embed

    document = new_document().model_copy(update={"species": [Species(id="m1", smiles="O")]})
    document, _ = embed(document)
    spec = JobSpec.model_validate(
        {"task": "sp", "method": "B3LYP", "basis": "def2-SVP", "resources": {"nprocs": 1}}
    )
    return document, spec


def orca60_input():
    """Export just this water check for an external ORCA 6.0 calculation."""
    from vibesketcher.inputs import write_input

    document, spec = _orca_water()
    (inp,) = write_input(document, species="m1", program="orca", spec=spec).files
    lines = [
        line for line in inp.content.splitlines() if line.strip() != "%output JSONPropFile true end"
    ]
    if any("jsonpropfile" in line.lower() or "jsongbwfile" in line.lower() for line in lines):
        raise ValueError("Check the output block for ORCA 6.0 compatibility")
    return "\n".join(lines)


def orca():
    """Opt in to one registered ORCA water job. Never search PATH for the screen reader."""
    from vibesketcher import queue
    from vibeviewer import vq_client, vq_orca
    from vibeviewer.converters import convert_to_qvf
    from vibeviewer.engine_plugins import registered_binary

    backend = vq_client.backend()
    binary = Path(registered_binary(backend.programs(), "orca")).resolve()
    helpers = (binary.with_name(name) for name in ("orca_scf", "orca_leanscf"))
    if not any(path.is_file() and os.access(path, os.X_OK) for path in helpers):
        raise ValueError("This check requires orca_scf or orca_leanscf beside orca")
    document, spec = _orca_water()
    result = queue.submit(
        document,
        program="orca",
        species=["m1"],
        spec=spec,
    )
    assert len(result.submitted) == 1, result.refused
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "water.vsk"
        save(result.document, path)
        restored = load(path)
    assert restored.species == document.species
    (job,) = restored.jobs
    assert job.program == "orca" and job.species == "m1"
    (run,) = job.runs
    print("ORCA run", run.id, flush=True)
    status = _completed(backend, run, time.monotonic() + 600, job.program)
    folder = Path(run.directory)
    output = vq_orca.output_file(folder, status, backend)
    if output is None:
        (output,) = folder.glob("*.out")
    text = output.read_text(errors="replace")
    if text.count("ORCA TERMINATED NORMALLY") != 1:
        raise ValueError(f"No single normal ORCA termination in {output}")
    (energy,) = re.findall(r"FINAL SINGLE POINT ENERGY\s+(\S+)", text)
    assert -77 < float(energy) < -75, energy
    with QVFReader(convert_to_qvf(output, format_name="orca")) as reader:
        assert sorted(atom.symbol for atom in reader.read_structure().atoms) == ["H", "H", "O"]
    return f"{energy} Ha, {output}"


def paired():
    """Opt in to four local jobs with the enhanced hosts and a pinned vibe-qc runtime."""
    from vibesketcher import queue
    from vibesketcher.document.embed import embed

    document = new_document().model_copy(update={"species": [Species(id="m1", smiles="O")]})
    document, _ = embed(document)
    original = document.species[0]
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "water.vsk"
        for container, ranks in ((True, 2), (False, 1)):
            for program in ("cp2k", "vibeqc"):
                spec = JobSpec.model_validate(
                    {
                        "task": "sp",
                        "method": "PBE",
                        "basis": "DZVP-MOLOPT-SR-GTH",
                        "engine_settings": {
                            "cp2k": {
                                "run": "ENERGY",
                                "mpi": ranks,
                                "wavefunction": "Occupied + 3 virtual",
                            }
                        },
                        "resources": {"nprocs": 2, "maxcore_mb": 1500},
                    }
                    if program == "cp2k"
                    else {
                        "task": "sp",
                        "method": "B3LYP",
                        "basis": "def2-SVP",
                        "resources": {"nprocs": 2},
                    }
                )
                result = queue.submit(
                    document,
                    program=program,
                    spec=spec,
                    species=["m1"],
                    mpi_ranks=ranks if program == "cp2k" else 1,
                    container=container,
                )
                assert len(result.submitted) == 1, result.refused
                print(program, result.submitted[0]["run"], flush=True)
                save(result.document, path)
                document = load(path)
                assert document.species[0] == original
        return verify_jobs(document)


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["orca60-input"]:
        print(orca60_input())
        sys.exit(0)
    for target in sys.argv[1:]:
        print(
            target,
            {"sketcher": sketcher, "viewer": viewer, "paired": paired, "orca": orca}[target](),
            flush=True,
        )
