"""Regression cases for CP2K integration on the local Mac, no queue submission."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient
from qvf._cp2k import import_cp2k_out
from vibesketcher.document import new_document
from vibesketcher.document.model import PeriodicStructure
from vibesketcher.server import create_app
from vibesketcher.server.store import Store
from vibeviewer.qvf import Atom, QVFReader, StructureData

from vibe_cp2k.fields import DEFAULTS
from vibe_cp2k.generator import build
from vibe_cp2k.runtime import ENGINE, TORCH, engine, preflight
from vibe_cp2k.viewer import current

EXAMPLES = (
    Path(os.environ.get("VIBE_CP2K_PROJECT", Path(__file__).resolve().parents[2]))
    / "examples/vibyverse"
)


def water():
    with QVFReader(EXAMPLES / "water-pbe.qvf") as reader:
        return reader.read_structure()


class Generator(unittest.TestCase):
    def test_pint(self):
        opts = {"method": "FIST", "run": "PINT", "beads": 4}
        text = build(water(), opts, ranks=8)
        self.assertIn("PROC_PER_REPLICA 2", text)
        self.assertIn("&BOND ADD", text)
        self.assertIn("KIND CHARMM", text)
        self.assertNotIn("&DFT", text)
        with self.assertRaises(ValueError):
            build(water(), opts | {"replica": 1}, ranks=8)
        with self.assertRaises(ValueError):
            build(water(), opts | {"transform": "STAGE", "pint_thermostat": "PILE"})

    def test_periodic_connectivity(self):
        cell = np.eye(3) * 15
        h = Atom("H", np.array([0.85, 0, 0]), 1)
        w = StructureData(
            [h, Atom("O", np.array([14.9, 0, 0]), 8), Atom("H", np.array([14.9, 0.95, 0]), 1)],
            (True,) * 3,
            cell,
            None,
        )
        text = build(w, {"method": "FIST"})
        for pair in ("ATOMS 2 1", "ATOMS 2 3"):
            self.assertIn(pair, text)
        with self.assertRaises(ValueError):
            build(w, {"method": "FIST", "boundary": "NONE"})
        with self.assertRaises(ValueError):
            build(w, {"method": "QMMM", "qm_atoms": "2", "qm_mult": 1})

    def test_input(self):
        for bad in (
            {"run": "CELL_OPT"},
            {"box": "1 1 0"},
            {"gth": '{"O":"GTH-PBE-q4"}'},
            {"boundary": "XYZ"},
            {"eps": "nan"},
            {"method": "FIST", "potential": "MACE · Cu test"},
            {"method": "Template", "template": "{{CELL}}"},
            {"run": "MD", "ensemble": "NPT_I"},
            {"run": "MD", "frozen": "1-4"},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                build(water(), bad)
        text = build(
            water(), {"method": "Template", "template": "&SUBSYS\n{{COORD}}\n{{CELL}}\n&END"}
        )
        self.assertIn("&COORD", text)
        self.assertIn("&CELL", text)
        self.assertNotIn("{{", text)

    def test_forces(self):
        with QVFReader(EXAMPLES / "water-forces.qvf") as reader:
            gradient = reader.read_binary_member("forces", "gradient")
            self.assertEqual(gradient.shape, (3, 3))
            self.assertAlmostEqual(gradient[0, 2], 0.0147646412, places=9)
        raw = (EXAMPLES / "water-forces.out").read_text()
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            source = folder / "calculation.out"
            target = folder / "result.qvf"
            source.write_text(raw.replace("FORCES|      2", "FORCES|      7", 1))
            with self.assertRaises(ValueError):
                import_cp2k_out(source, target)
            source.write_text(raw.replace("SCF run converged", "SCF run NOT converged", 1))
            report = import_cp2k_out(source, target)
            self.assertFalse(report["forces"])
            self.assertIsNone(report["energy_hartree"])

    def test_frame(self):
        with QVFReader(EXAMPLES / "argon-npt.qvf") as reader:
            state = SimpleNamespace(selected_section="trajectory", trajectory_frame=0)
            app = SimpleNamespace(reader=reader, server=SimpleNamespace(state=state))
            start = current(app)
            self.assertAlmostEqual(start.lattice_vectors[0, 0], 15.0, places=6)
            state.trajectory_frame = 1
            next_frame = current(app)
            self.assertNotEqual(start.lattice_vectors[0, 0], next_frame.lattice_vectors[0, 0])
            self.assertFalse(np.array_equal(start.atoms[0].position, next_frame.atoms[0].position))
            state.trajectory_playing = True
            with self.assertRaises(ValueError):
                current(app)

    def test_periodic_api(self):
        store = Store()
        crystal = PeriodicStructure(
            id="s1",
            lattice_angstrom=[[5.0, 0, 0], [1.0, 5.0, 0], [0, 0, 5.0]],
            sites=[{"id": "s1a", "symbol": "Si", "fractional": [0.25, 0.25, 0.25]}],
        )
        entry = store.add(new_document().model_copy(update={"periodic_structures": [crystal]}))
        url = f"/api/documents/{entry.id}/cp2k-periodic"
        body = {
            "structure": "s1",
            "revision": 0,
            "spec": {"task": "sp", "method": "PBE", "cp2k": DEFAULTS},
            "minutes": 5,
        }
        with TestClient(create_app(store)) as client:
            response = client.post(url, json=body)
            self.assertEqual(response.status_code, 200, response.text[:300])
            self.assertIn(
                "Si  1.500000000000 1.250000000000 1.250000000000", response.json()["text"]
            )
            self.assertEqual(client.post(url, json=body | {"revision": 1}).status_code, 409)

    def test_preflight(self):
        with tempfile.TemporaryDirectory() as work:
            inp = Path(work) / "calculation.inp"
            inp.write_text(build(water(), {"method": "FIST", "potential": "DeepMD · H₂O test"}))
            self.assertEqual(engine(inp), TORCH)
            preflight(work)
            inp.write_text(build(water(), {"run": "ENERGY_FORCE", "properties": "PDOS + density"}))
            self.assertEqual(engine(inp), ENGINE)
            preflight(work)
            inp.write_text("&NO_SUCH_SECTION\n")
            with self.assertRaisesRegex(ValueError, "NO_SUCH_SECTION"):
                preflight(work)
