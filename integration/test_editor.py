"""Checks of the shared CP2K editor and the local desktop integrations."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from fastapi.encoders import jsonable_encoder
from fastapi.testclient import TestClient
from vibesketcher.chem.frameworks import catalog as frameworks
from vibesketcher.server import create_app
from vibesketcher.server.store import Store
from vibeviewer.app.helpers import _build_section_list
from vibeviewer.qvf import QVFReader

from vibe_cp2k import edit, schema, volumes
from vibe_cp2k.fields import installed_fields
from vibe_cp2k.generator import build
from vibe_cp2k.runtime import check_text

EXAMPLES = (
    Path(os.environ.get("VIBE_CP2K_PROJECT", Path(__file__).resolve().parents[2]))
    / "examples/vibyverse"
)
PATH = "FORCE_EVAL/DFT/MGRID/REL_CUTOFF"


def water():
    with QVFReader(EXAMPLES / "water-pbe.qvf") as reader:
        return reader.read_structure()


class Editor(unittest.TestCase):
    def test_xml_paths_and_defaults(self):
        item = schema.search("REL_CUTOFF")["items"][0]
        self.assertEqual(item["path"], PATH)
        self.assertEqual(item["unit"].lower(), "ry")
        self.assertIn("PINT", schema.details("GLOBAL/RUN_TYPE")["options"])
        self.assertIn("MIXED", installed_fields()[0]["options"])
        self.assertIn("BAND", installed_fields()[1]["options"])
        self.assertEqual(
            schema.search("MGRID", 35)["items"][0], schema.search("MGRID", limit=None)["items"][35]
        )

    def test_update_and_check(self):
        values = schema.upsert("", PATH, "40")
        values = schema.upsert(values, PATH, "[Ry] 50")
        values = schema.upsert(values, "FORCE_EVAL/DFT/SCF/OT/MINIMIZER", "DIIS")
        text = build(water(), {"xml_settings": values})
        self.assertIn("REL_CUTOFF [Ry] 50", text)
        self.assertEqual(text.count("MINIMIZER "), 1)
        self.assertIn("MINIMIZER DIIS", text)
        self.assertIn("passed", check_text(text))
        with self.assertRaises(ValueError):
            check_text(text.replace("MINIMIZER DIIS", "MINIMIZER INVALID"))

    def test_repeated_sections(self):
        original = build(water(), {})
        key = "FORCE_EVAL/SUBSYS/KIND/BASIS_SET"
        with self.assertRaisesRegex(ValueError, "Multiple"):
            edit.apply(original, key + " = H")
        changed = edit.apply(original, key.replace("KIND", "KIND[O]") + " = ALTERNATIVE")
        self.assertEqual(changed.count("BASIS_SET ALTERNATIVE"), 1)
        self.assertIn("&KIND H", changed)
        for override in (
            "GLOBAL/RUN_TYPE = MD",
            "FORCE_EVAL/SUBSYS/CELL/ABC = 2 3 4",
            "FORCE_EVAL/DFT/DOES_NOT_EXIST = 80",
            PATH + " = 50\n" + PATH + " = 35",
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                edit.apply(original, override)

    def test_template_follows_structure(self):
        system = water()
        original = build(system, {})
        template = edit.make_template(original)
        self.assertIn("{{CELL}}", template)
        self.assertIn("{{COORD}}", template)
        system.atoms[0].position[0] += 0.1
        updated = build(system, {"method": "Template", "template": template})
        self.assertNotEqual(
            updated.split("&COORD")[1].split("&END")[0],
            original.split("&COORD")[1].split("&END")[0],
        )
        self.assertIn("passed", check_text(updated))

    def test_sketcher_routes(self):
        app = create_app(Store())
        with TestClient(app) as client:
            response = client.get("/api/periodic/frameworks")
            self.assertEqual(response.json(), jsonable_encoder(frameworks()))
            response = client.get("/api/cp2k-keywords", params={"query": "REL_CUTOFF"})
            self.assertEqual(response.json()["items"][0]["path"], PATH)
            action = {"action": "apply", "text": "", "path": PATH, "value": "[Ry] 45"}
            self.assertEqual(
                client.post("/api/cp2k-tools", json=action).json()["text"], PATH + " = [Ry] 45"
            )
            self.assertEqual(
                client.post("/api/cp2k-tools", json=action | {"path": "UNKNOWN"}).status_code, 422
            )
            data = client.get("/api/cp2k-inputs").json()
            self.assertEqual(data["revision"], schema.catalog()["revision"])

    def test_viewer_fields(self):
        state = SimpleNamespace(density_outputs="PDOS + density + ELF + Hartree")
        volumes.setup_quickstep(SimpleNamespace(server=SimpleNamespace(state=state)))
        self.assertEqual(state.calc_engine, "CP2K")
        self.assertTrue(state.vq_submit_dialog)
        text = build(water(), {"run": state.cpgen_run, "properties": state.cpgen_properties})
        for key in ["E_DENSITY_CUBE", "V_HARTREE_CUBE", "ELF_CUBE", "PDOS", "FORCES"]:
            self.assertIn("&" + key, text)
        with QVFReader(EXAMPLES / "water-fields.qvf") as reader:
            items = _build_section_list(reader)
            self.assertEqual(len(items), 8)
            self.assertTrue(all(x["supported"] for x in items))
            self.assertTrue(volumes.matching(reader, reader))
            with QVFReader(EXAMPLES / "argon-npt.qvf") as other:
                self.assertFalse(volumes.matching(reader, other))

    def test_hartree_convention(self):
        with tempfile.TemporaryDirectory() as work:
            f = Path(work) / "field.cube"
            out = f.with_suffix(".qvf")
            f.write_text(
                "-Quickstep-\nHARTREE POTENTIAL\n1 0 0 0\n2 1 0 0\n2 0 1 0\n2 0 0 1\n1 0 0 0 0\n-1 0 1 2 3 4 5 6\n"
            )
            with self.assertRaises(ValueError):
                volumes.cube_field(f, out, "Electrostatic potential", "NONE", "Auto")
            volumes.cube_field(f, out, "Auto", "NONE", "Auto")
            with QVFReader(out) as reader:
                self.assertEqual(reader.get_section("volume").kind, "volume.generic")
                self.assertEqual(reader.read_volume_data("volume")[0, 0, 0], -1)
