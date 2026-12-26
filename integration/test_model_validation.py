"""Refuse sign, unit, model and geometry mistakes before summarizing residuals."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from vibe_cp2k.model_validation import KEYS, compare_backends, compare_sample, validate_models


class Reference(unittest.TestCase):
    def setUp(self):
        reader = self.reader = Mock()
        reader.read_structure.return_value = SimpleNamespace(
            pbc=(True,) * 3,
            lattice_vectors=np.eye(3) * 6,
            atoms=[SimpleNamespace(position=np.zeros(3), symbol="Cu")],
        )
        reader.read_forces.return_value = SimpleNamespace(
            gradient=np.array([[-1.0, 0.0, 0.0]]), stress=np.eye(3) * 0.2
        )
        reader.manifest_json.return_value = {
            "energies": {"total": {"units": "hartree", "value": -2}}
        }
        self.data = {
            "method": "MACE",
            "archive": "sample/calculation.qvf",
            "model_sha256": "a" * 64,
            "cell_A": (6 * np.eye(3)).tolist(),
            "symbols": ["Cu"],
            "positions_A": [[6.0, 0.0, 0.0]],
            "energy_Ha": -2,
            "forces_Ha_bohr": [[1.0, 0.0, 0.0]],
            "stress_Ha_bohr3": (0.2 * np.eye(3)).tolist(),
        }
        mock = patch(
            "vibe_cp2k.observables.read",
            return_value={"potential": "MACE", "model_sha256": "a" * 64},
        )
        mock.start()
        self.addCleanup(mock.stop)

    def test_pair(self):
        results = compare_backends(self.reader, self.reader)
        self.assertEqual(results["max_abs"], dict.fromkeys(KEYS, 0.0))
        with patch("vibe_cp2k.observables.read", return_value={"method": "SIRIUS"}):
            self.assertEqual(compare_backends(self.reader, self.reader)["method"], "SIRIUS")
        with (
            patch("vibe_cp2k.observables.read", return_value={"potential": "MACE"}),
            self.assertRaisesRegex(ValueError, "checksum"),
        ):
            compare_backends(self.reader, self.reader)

    def test_records(self):
        self.assertTrue(all(not v.any() for v in compare_sample(self.reader, self.data)))
        for delta in [
            {"method": "DeepMD"},
            {"model_sha256": "b" * 64},
            {"positions_A": [[1.0, 0.0, 0.0]]},
            {"stress_Ha_bohr3": [1]},
            {"energy_Ha": np.nan},
        ]:
            with self.assertRaises(ValueError):
                compare_sample(self.reader, self.data | delta)

    @patch("vibeviewer.qvf.QVFReader")
    def test_wrong_force_sign(self, qvf):
        qvf.return_value.__enter__.return_value = self.reader
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "reference.json"
            path.write_text(
                json.dumps(
                    {
                        "reference": "sample",
                        "stress_sign": "tension-positive",
                        "tolerance": dict.fromkeys(KEYS, 1.0e-6),
                        "samples": [self.data | {"forces_Ha_bohr": [[-1.0, 0.0, 0.0]]}],
                    }
                )
            )
            result = validate_models(path)
            self.assertFalse(result["passed"])
            self.assertEqual(result["errors"]["force_Ha_bohr"]["max_abs"], 2.0)
