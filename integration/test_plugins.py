"""Entry-point contracts with the optional apps installed."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from vibe_cp2k.extensions import SpinorDetails, cp2k_importer, viewer_generator


class PluginTests(unittest.TestCase):
    def test_queue_prefers_the_centroid_or_band_over_static_auxiliary_files(self):
        from vibe_cp2k.desktop import _result_priority

        files = [
            Path(name)
            for name in (
                "water-centroid-pos-1.qvf",
                "water-pos-1.qvf",
                "calculation.qvf",
                "water-pos-1.xyz",
            )
        ]
        self.assertEqual(sorted(files, key=_result_priority, reverse=True), files)
        self.assertGreater(
            _result_priority(Path("calculation-band.qvf")), _result_priority(files[2])
        )
        self.assertGreater(_result_priority(Path("embedded.qvf")), _result_priority(files[2]))

    def test_writer_keeps_the_builtin_name_free_and_maps_frozen_atoms(self):
        from vibeviewer.input_writers import PROGRAMS, InputSettings

        spec = viewer_generator()
        self.assertNotIn(spec.program, PROGRAMS)
        request = InputSettings(spec.program, task="optimization", frozen=(1,), method="pbe")
        with patch("vibe_cp2k.generator.build", return_value="sample") as build:
            bundle = spec.write("sample structure", request)
            self.assertEqual(bundle.files[bundle.primary], "sample")
            self.assertEqual(build.call_args.kwargs["frozen"], (1,))
            self.assertEqual(build.call_args.args[1]["run"], "GEO_OPT")
            self.assertEqual(build.call_args.args[1]["xc"], "PBE")
        with self.assertRaisesRegex(ValueError, "Frozen"):
            spec.write(None, InputSettings(spec.program, frozen=(0,)))

    def test_probe_needs_both_a_cp2k_log_and_its_own_molden_file(self):
        spec = cp2k_importer()
        with tempfile.TemporaryDirectory() as work:
            output = Path(work) / "water.out"
            output.write_text(" CP2K| version string: CP2K")
            self.assertFalse(spec.matches(output))
            output.with_suffix(".molden").touch()
            self.assertTrue(spec.matches(output))
            output.write_text("some other calculation")
            self.assertFalse(spec.matches(output))

    def test_both_spinor_kinds_use_the_same_renderer(self):
        from vibe_cp2k.extensions import legacy_spinor_renderer, spinor_renderer

        for factory, kind in (
            (spinor_renderer, "x_cp2k.spinors"),
            (legacy_spinor_renderer, "x_vibyverse.spinors"),
        ):
            spec = factory()
            self.assertEqual(spec.kind, kind)
            self.assertIs(spec.renderer, SpinorDetails)

    def test_spinor_details_keep_k_and_band_axes_and_reject_bad_occupations(self):
        data = {
            "x_spinor_energies": np.array([[-0.5, 0.1], [-0.4, 0.2]]),
            "x_spinor_occupations": np.array([[1.0, 0.0], [1.0, 0.0]]),
        }
        reader = SimpleNamespace(read_binary_member=lambda sid, name: data[name])
        panel = SpinorDetails(SimpleNamespace(id="s"), reader)
        self.assertIn("<td>2</td><td>1</td><td>-0.400000000</td>", panel.render_to_html())
        data["x_spinor_occupations"][0, 0] = 2
        with self.assertRaisesRegex(ValueError, "occupation"):
            panel.load()


class MissingRuntimeTests(unittest.TestCase):
    def test_analysis_survives_without_cp2k(self):
        from vibe_cp2k import desktop

        with patch("vibe_cp2k.runtime.ENGINE", Path(__file__).parent):
            self.assertIsNone(desktop.engine())
            self.assertIsNone(desktop.launcher())
            self.assertEqual(desktop.fields().program, "CP2K")
