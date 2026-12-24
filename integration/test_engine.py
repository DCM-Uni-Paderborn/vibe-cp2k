"""Small integration checks against the local macOS suite, no real jobs."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from vibesketcher.inputs import get_writer
from vibesketcher.server import create_app
from vibeviewer import input_writer_panel
from vibeviewer.input_writers import InputSettings
from vibeviewer.qvf import Atom, StructureData

from vibe_cp2k import native
from vibe_cp2k.inputs import prepare
from vibe_cp2k.runtime import Plan


class LocalEngine(unittest.TestCase):
    def test_limit(self):
        for plan in [Plan(4, 3), Plan(0, 1), Plan(1, 1, 100000), Plan(2, 1.5)]:
            with self.assertRaises(ValueError):
                plan.validate()
        self.assertEqual(Plan(4, 2).cpus, 8)

    def test_periodic_silicon(self):
        cell = np.eye(3) * 5.431
        structure = StructureData(
            [Atom("Si", np.array([0.0, 0.0, 0.0]), 14)], (True,) * 3, cell, None
        )
        inp = prepare(structure, InputSettings("CP2K")).files["calculation.inp"]
        self.assertIn("GTH-PBE-q4", inp)
        self.assertIn("PERIODIC XYZ", inp)
        self.assertIn("A 5.431000", inp)
        self.assertNotIn("automatic", inp)
        with self.assertRaises(ValueError):
            prepare(structure, InputSettings("CP2K", potentials={"Si": "GTH-PBE-q6"}))

    def test_molecule(self):
        structure = StructureData(
            [Atom("H", np.array([0.0, 0.0, 0.0]), 1), Atom("H", np.array([0.0, 0.0, 0.74]), 1)],
            (False,) * 3,
            None,
            None,
        )
        inp = prepare(structure, InputSettings("CP2K")).files["calculation.inp"]
        self.assertIn("PERIODIC NONE", inp)
        self.assertIn("GTH-PBE-q1", inp)
        self.assertIsNone(structure.lattice_vectors)
        self.assertEqual(structure.atoms[0].position.tolist(), [0, 0, 0])

    @patch.object(native, "LIBRARY", Path(__file__).parent / "fixtures")
    def test_viewer_native(self):
        state = SimpleNamespace(calc_engine="CP2K", cp2k_source="pint")
        v = SimpleNamespace(server=SimpleNamespace(state=state))
        inp = input_writer_panel.prepare(v).files["calculation.inp"]
        self.assertIn("RUN_TYPE PINT", inp)
        self.assertIn("METHOD FIST", inp)

    def test_examples_are_not_registered(self):
        self.assertNotIn("water-fist-pint", native.catalog()["names"])

    @patch.object(native, "LIBRARY", Path(__file__).parent / "fixtures")
    def test_sketcher_native(self):
        self.assertEqual(get_writer("cp2k").name, "cp2k")
        with TestClient(create_app()) as client:
            response = client.get("/api/cp2k-inputs")
            self.assertIn("pint", response.json()["names"])
            body = {
                "name": "pint",
                "ranks": 4,
                "threads": 1,
                "memory": 4000,
                "minutes": 10,
            }
            with patch.object(native, "submit", return_value="example") as sent:
                response = client.post("/api/cp2k-inputs", json=body)
                self.assertEqual(response.json(), {"job": "example"})
                sent.assert_called_once_with("pint", Plan(4, 1, 4000, 10), "vibe-sketcher")
            with self.assertRaises(ValueError):
                native.folder("../elsewhere")
            for override in [{"ranks": 0}, {"ranks": 12}, {"name": "../elsewhere"}]:
                self.assertEqual(
                    client.post("/api/cp2k-inputs", json=body | override).status_code, 422
                )


if __name__ == "__main__":
    unittest.main()
