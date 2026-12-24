"""Opt-in real jobs through the local Sketcher REST route and Viewer submit action."""

import os
import re
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
from vibesketcher.document import new_document
from vibesketcher.document.model import Species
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


if __name__ == "__main__":
    import sys

    for target in sys.argv[1:]:
        print(target, {"sketcher": sketcher, "viewer": viewer}[target](), flush=True)
