"""Model and input hierarchy regressions, without submitting jobs."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from water_case import water

from vibe_cp2k import schema
from vibe_cp2k.fields import GRID, MODELS, NDDO, RUN_ALIASES, installed_fields
from vibe_cp2k.generator import build


class Methods(unittest.TestCase):
    def test_quickstep_coverage(self):
        names = {m.split(" · ")[0] if "xTB" not in m else "XTB" for m in MODELS}
        self.assertEqual(names, set(schema.details("FORCE_EVAL/DFT/QS/METHOD")["options"]))
        fields = {f["key"]: f for f in installed_fields()}
        self.assertEqual(
            set(fields["run"]["options"]) | set(RUN_ALIASES),
            set(schema.details("GLOBAL/RUN_TYPE")["options"]),
        )
        self.assertEqual(
            {m.upper() for m in fields["method"]["options"] if m != "Template"} | {"QS"},
            set(schema.details("FORCE_EVAL/METHOD")["options"]),
        )
        self.assertEqual(
            set(fields["eip"]["options"]),
            set(schema.details("FORCE_EVAL/EIP/EIP_MODEL")["options"]),
        )

    def test_sections(self):
        for topic in schema.topics():
            with self.subTest(topic=topic):
                result = schema.search(topic + "/*", limit=None)
                self.assertGreater(result["total"], 0)
                self.assertTrue(all(i["path"].rsplit("/", 1)[0] == topic for i in result["items"]))
        self.assertIn("FORCE_EVAL/DFT/ACTIVE_SPACE", schema.topics())
        self.assertIn(
            "FORCE_EVAL/DFT/&LS_SCF",
            {item["path"] for item in schema.search("FORCE_EVAL/DFT/*", limit=None)["items"]},
        )

    def test_model_switch(self):
        system = water()
        for model in MODELS:
            if model == "OFGPW":
                continue
            with self.subTest(model=model):
                text = build(system, {"electronic": model})
                self.assertIn("&QS", text)
                self.assertEqual("BASIS_SET_FILE_NAME" in text, model in GRID)
                self.assertEqual("&SE\n" in text, model in NDDO)
                self.assertEqual("POTENTIAL ALL" in text, model == "GAPW")
                self.assertEqual("LRI_AUX" in text, model == "LRIGPW")
                self.assertEqual("BASIS_SET RI_AUX" in text, model == "RIGPW")
        pm6 = build(
            system,
            {
                "electronic": "PM6",
                "xc": "PBE0",
                "scf": "OT",
                "gth": "bad json",
                "basis": "does-not-exist",
            },
        )
        self.assertNotIn("&OT", pm6)
        self.assertNotIn("&XC", pm6)
        self.assertIn("METHOD PM6", pm6)

    def test_automatic_selection(self):
        opts = {"auto_setup": "Match model", "electronic": "LRIGPW"}
        text = build(water(), opts)
        self.assertIn("ANALYTIC (NONE)", text)
        self.assertIn("LRI_AUX", text)
        self.assertIn("GTH-PBE-q6", text)
        with self.assertRaisesRegex(ValueError, "valence"):
            build(water(), opts | {"gth": '{"O":"GTH-PBE-q4"}'})
        with self.assertRaisesRegex(ValueError, "isolated"):
            build(water(), opts | {"kmesh": "1 1 1"})
        auto = {"auto_setup": "Choose GPW or all-electron GAPW"}
        self.assertIn("Automatic setup: GPW", build(water(), auto))
        with self.assertRaisesRegex(ValueError, "explicit"):
            build(water(), auto | {"basis": "TZV2P-MOLOPT-GTH"})

    def test_ri_auxiliary_valence(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "BASIS"
            path.write_text("O RI-GTH-q4\nO RI-GTH-q6\nH RI-GTH-q1\n")
            options = {"electronic": "RIGPW", "ri_basis_file": str(path), "ri_basis": "RI-GTH"}
            text = build(water(), options)
            self.assertIn("BASIS_SET RI_AUX RI-GTH-q6", text)
            self.assertIn("BASIS_SET RI_AUX RI-GTH-q1", text)
            with self.assertRaisesRegex(ValueError, "No RI_AUX basis RI-GTH for O"):
                build(water(), options | {"aux_by_element": '{"O":"RI-GTH"}'})

    def test_global_and_stress(self):
        text = build(
            water(),
            {
                "stress": "NUMERICAL",
                "echo": "On",
                "printing": "HIGH",
                "seed": "411",
                "walltime": "00:12:34",
                "extra_global": "FLUSH_SHOULD_FLUSH T",
            },
        )
        for part in [
            "STRESS_TENSOR NUMERICAL",
            "PRINT_LEVEL HIGH",
            "ECHO_INPUT T",
            "SEED 411",
            "WALLTIME 00:12:34",
            "FLUSH_SHOULD_FLUSH T",
        ]:
            self.assertIn(part, text)
        self.assertIn("RUN_TYPE ENERGY", build(water(), {"run": "WFN_OPT"}))

    def test_constraints(self):
        for bad in [
            {"method": "NNP"},
            {"method": "EIP"},
            {"method": "MIXED"},
            {"method": "IPI"},
            {"electronic": "OFGPW"},
            {"electronic": "GAPW", "scf": "LS_SCF"},
            {"poisson": "PERIODIC"},
            {"scf": "OT", "kmesh": "1 1 1", "boundary": "XYZ", "box": "12 12 12"},
            {"electronic": "PM6", "boundary": "XYZ", "box": "12 12 12", "se_gmax": 24},
            {"guess": "RESTART"},
            {"walltime": "12:60:00"},
            {"seed": "no"},
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                build(water(), bad)

    def test_scf_presets(self):
        for method, expected in [
            ("Smearing", "ELECTRONIC_TEMPERATURE"),
            ("OT", "MINIMIZER DIIS"),
            ("Diagonalization", "BROYDEN_MIXING"),
            ("LS_SCF", "PURIFICATION_METHOD SIGN"),
        ]:
            with self.subTest(method=method):
                text = build(water(), {"scf": method, "spin": "UKS", "outer": "On"})
                self.assertIn("UKS T", text)
                self.assertIn(expected, text)
                self.assertEqual("&OUTER_SCF" in text, method != "LS_SCF")
