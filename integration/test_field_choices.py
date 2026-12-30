"""Run these checks against the desktop interfaces and local reference calculations."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from test_editor import EXAMPLES
from vibeviewer.engine_plugins import FieldRequest, fields, sample
from vibeviewer.qvf import QVFReader

from vibe_cp2k import series_panel
from vibe_cp2k.archive import validate_archive
from vibe_cp2k.evaluate import field_choices, resolve
from vibe_cp2k.extensions import LEGACY_SPINOR_KIND, SPINOR_KIND


class FieldChoices(unittest.TestCase):
    def test_ci_transitions(self):
        from vibe_cp2k.transitions import nto, pair

        coeff = np.eye(2)[None]
        transitions = np.zeros((3, 1, 2, 2))
        transitions[:, 0, 1, 0] = [0.1, 0.2, -0.5]
        reader = SimpleNamespace(
            read_binary_member=lambda sid, key: {
                "active_coefficients": coeff,
                "transition_rdm1": transitions,
            }[key],
            read_json_member=lambda sid, key: {
                "energies_Ha": [-2, -1, 0],
                "pairs": "bra < ket, lexicographic",
                "convention": "D[p,q] = <bra|a†_q a_p|ket>",
            },
        )
        _, t = pair(reader, 1, 2)
        np.testing.assert_array_equal(pair(reader, 2, 1)[1][0], t[0].T)
        p, h, w = nto(t[0], 1)
        self.assertAlmostEqual(w, 0.25)
        np.testing.assert_allclose(np.outer(p, h) * w**0.5, t[0])
        with self.assertRaises(ValueError):
            pair(reader, 2, 2)
        with self.assertRaises(ValueError):
            nto(t[0], 2)
        transitions[0, 0, 1, 1] = 1
        with self.assertRaisesRegex(ValueError, "trace"):
            pair(reader, 0, 1)

    def test_legacy_electronic_playback(self):
        from vibeviewer.engine_plugins import frame_fields

        from vibe_cp2k.mdopen import load

        for name in ("hi-spinor-md", "silicon-symmetry-md", "water-md-gto"):
            with self.subTest(name=name), load(EXAMPLES / (name + ".qvf")) as reader:
                section = reader.get_section("trajectory")
                self.assertIn("density", frame_fields("CP2K", reader, section, 1))

    def test_bad_electronic_step_clears_the_menu_and_the_next_step_recovers(self):
        state = SimpleNamespace(trajectory_frame=0)
        with (
            QVFReader(EXAMPLES / "hi-spinor-md.qvf") as reader,
            patch.object(series_panel.host, "clear_surfaces") as clear,
        ):
            section = reader.get_section("trajectory")
            series_panel.activate(reader, reader, state, section)
            self.assertTrue(state.series_enabled and state.series_soc)
            state.trajectory_frame = 1
            with patch.object(series_panel, "resolve", side_effect=ValueError("bad link")):
                series_panel.refresh_choices(reader, reader, state, section)
            clear.assert_called_with(reader)
            self.assertEqual(state.series_frame_error, "bad link")
            self.assertFalse(state.series_enabled or state.series_soc or state.series_choices)
            self.assertTrue(state.series_md)
            state.trajectory_frame = 2
            series_panel.refresh_choices(reader, reader, state, section)
            self.assertTrue(state.series_enabled and state.series_soc)
            self.assertFalse(state.series_frame_error)

    def test_collinear_options_match_actual_evaluation(self):
        provider = fields()["CP2K"]
        for name, spin in (("silicon-bloch", False), ("oh-bloch", True)):
            with self.subTest(name=name), QVFReader(EXAMPLES / (name + ".qvf")) as reader:
                section = reader.get_section("wf")
                state = SimpleNamespace()
                with patch.object(series_panel.host, "clear_surfaces"):
                    series_panel.activate(reader, reader, state, section)
                choices = {item["value"]: item["title"] for item in state.series_choices}
                self.assertEqual(set(provider.supports(reader, section)), set(choices))
                self.assertEqual("spin" in choices, spin)
                self.assertIn("collinear", choices["spinor"])
                if not spin:
                    with self.assertRaisesRegex(ValueError, "unavailable"):
                        sample("CP2K", reader, section, FieldRequest("spin", grid=10))
                for key in choices:
                    result = sample("CP2K", reader, section, FieldRequest(key, grid=10))
                    self.assertTrue(np.isfinite(result.values).all())

    def test_replace_and_hide_an_actual_density_surface(self):
        import pyvista as pv

        from vibe_cp2k import host
        from vibe_cp2k.evaluate import Request, evaluate

        with QVFReader(EXAMPLES / "silicon-bloch.qvf") as reader:
            wf = reader.get_section("wf")
            request = Request("density", grid=15)
            data = evaluate(reader, wf, request)
            values = data[1]
            state = SimpleNamespace(series_iso=float((values.max() + values.min()) / 2))
            plotter = pv.Plotter(off_screen=True)
            cache = series_panel.Cache(reader, wf.id, request)
            try:
                cache.save(0, data)
                plotter.add_mesh(pv.Sphere(), name="preserved_structure")
                for _ in range(2):
                    series_panel._draw(plotter, state, cache, 0, wf)
                    self.assertEqual(
                        set(plotter.actors), {"preserved_structure", host.surface_name("1")}
                    )
                host.refresh(plotter)
                series_panel.clear(plotter, state)
                self.assertEqual(set(plotter.actors), {"preserved_structure"})
            finally:
                cache.temp.cleanup()
                plotter.close()

    def test_coordinate_only_trajectory(self):
        with QVFReader(EXAMPLES / "water128-md.qvf") as reader:
            self.assertEqual(
                fields()["CP2K"].supports(reader, reader.get_section("trajectory")), ()
            )

    def test_legacy_and_current_trajectory_fields(self):
        with tempfile.TemporaryDirectory() as work:
            old = EXAMPLES / "hi-spinor-md.qvf"
            new = Path(work) / "spinors.qvf"
            with ZipFile(old) as src, ZipFile(new, "w") as dst:
                manifest = json.loads(src.read("manifest.json"))
                for item in manifest["sections"]:
                    if item["kind"] == LEGACY_SPINOR_KIND:
                        item["kind"] = SPINOR_KIND
                manifest["extensions"]["x_cp2k"] = manifest["extensions"].pop("x_vibyverse")
                dst.writestr("manifest.json", json.dumps(manifest))
                for member in src.namelist():
                    if member != "manifest.json":
                        dst.writestr(member, src.read(member))
            for path in (old, new):
                validate_archive(path)
            with QVFReader(old) as first, QVFReader(new) as second:
                provider = fields()["CP2K"]
                for i in range(3):
                    traj = second.get_section("trajectory")
                    selected = resolve(second, traj, i)
                    expected = {entry["value"] for entry in field_choices(second, selected)}
                    self.assertEqual(set(provider.supports(second, traj, i)), expected)
                    state = SimpleNamespace(trajectory_frame=i)
                    with patch.object(series_panel.host, "clear_surfaces"):
                        series_panel.activate(second, second, state, traj)
                    self.assertEqual({row["value"] for row in state.series_choices}, expected)
                    self.assertTrue(state.series_soc)
                    self.assertNotIn("elf", expected)
                    for key in ("spinor", "density", "mx", "my", "mz"):
                        req = FieldRequest(
                            key,
                            frame=i,
                            grid=11,
                            orbital=8,
                            component="density" if key == "spinor" else "magnitude",
                        )
                        a, b = [
                            sample("CP2K", reader, reader.get_section("trajectory"), req)
                            for reader in (first, second)
                        ]
                        self.assertEqual(a.source, b.source)
                        self.assertEqual(a.source, f"wf_{i}")
                        np.testing.assert_array_equal(a.values, b.values)
