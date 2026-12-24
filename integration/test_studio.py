"""Contracts shared by the CP2K editor clients."""

import unittest

from fastapi.testclient import TestClient
from test_editor import water
from vibesketcher.server import create_app

from vibe_cp2k.editor import commit, request
from vibe_cp2k.generator import build


class EditorRoundTrip(unittest.TestCase):
    def test_keywords_and_libraries(self):
        with TestClient(create_app()) as client:
            js = client.get("/api/cp2k-editor.js")
            self.assertIn("window.cp2kStudio", js.text)

            def call(**data):
                r = client.post("/api/cp2k-editor", json=data)
                self.assertEqual(r.status_code, 200)
                return r.json()

            self.assertIn("BASIS_MOLOPT", call(action="start")["basisFiles"])
            for p in ["GLOBAL", "FORCE_EVAL", "FORCE_EVAL/DFT", "FORCE_EVAL/DFT/XC/XC_FUNCTIONAL"]:
                self.assertTrue(call(action="children", path=p)["items"])
            table = call(
                action="choices",
                files=["BASIS_MOLOPT"],
                pot="GTH_POTENTIALS",
                element="O",
                basis="DZVP-MOLOPT-SR-GTH",
            )
            self.assertIn("DZVP-MOLOPT-SR-GTH", table["basis"])
            self.assertIn("GTH-PBE-q6", table["potentials"])
            self.assertNotIn("GTH-PBE-q4", table["potentials"])
            self.assertEqual(table["valence"], ["6"])

    def test_native_round_trip(self):
        s = water()
        original = build(s, {})
        changed = original.replace("CUTOFF 400", "CUTOFF 514").replace("MAX_SCF 80", "MAX_SCF 123")
        props = commit(original, changed, {})["values"]
        self.assertEqual(props, {"cutoff": 514, "max_scf": 123})
        self.assertEqual(build(s, props), changed)
        edited = changed.replace("&END GLOBAL", "  # maintain this comment\n  SEED 23\n&END GLOBAL")
        result = request({"action": "commit", "original": original, "text": edited, "values": {}})
        restored = build(s, result["values"])
        self.assertIn("SEED 23", restored)
        self.assertIn("# maintain this comment", restored)
        self.assertIn("{{COORD}}", result["values"]["template"])
        self.assertIn("passed", request({"action": "check", "text": restored})["message"])
        with self.assertRaisesRegex(ValueError, "COORD"):
            commit(original, original.replace("&COORD", "&COORD\n H 0 0 0"), {})
        with self.assertRaises(ValueError):
            commit(original, original + "\n&SCF\n", {})


class Compatibility(unittest.TestCase):
    def test_conflicts(self):
        from vibe_cp2k.editor import compatibility

        for code in (
            "&OT\n&KPOINTS",
            "&KPOINTS\n&MO_CUBES",
            "&KIND O\nBASIS_SET ABC-q4\nPOTENTIAL GTH-PBE-q6",
        ):
            with self.assertRaises(ValueError):
                compatibility("&FORCE_EVAL\n" + code)

    def test_linked_types(self):
        s = water()
        original = build(s, {"method": "FIST", "run": "ENERGY_FORCE"})
        edits = commit(original, original + "# Keep custom output\n", {})["values"]
        self.assertIn("# Keep custom output", build(s, edits))
