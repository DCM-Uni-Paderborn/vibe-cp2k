"""Installed-wheel contract with the two public hosts and their optional panel APIs."""

import os
import unittest
from importlib.metadata import entry_points
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from vibesketcher.document import Conformer, JobSpec, Species
from vibesketcher.inputs import get_writer, register, writers
from vibeviewer.input_generators import get_input_generator
from vibeviewer.input_writers import InputSettings
from vibeviewer.qvf import QVFReader
from vibeviewer.renderer_plugins import plugin_kinds
from water_case import water

from vibe_cp2k.diagnostics import installation
from vibe_cp2k.extensions import LEGACY_SPINOR_KIND, SPINOR_KIND
from vibe_cp2k.runtime import check_text
from vibe_cp2k.volumes import cube_field


class Desktop(unittest.TestCase):
    def test_regular_import(self):
        import base64

        from vibe_cp2k.mdopen import Transfer, load

        raw = b"1\n i = 0, time = 0, E = 0\n H 0 0 0\n1\n i = 1, time = 1, E = 0\n H 1 0 0\n"
        with TemporaryDirectory() as work:
            path = Path(work) / "short.xyz"
            path.write_bytes(raw)
            with load(path) as reader:
                self.assertEqual(reader.source_path, path.resolve())
                self.assertEqual(reader.arrays["coords"][1, 0, 0], 1)
            path.write_text("1\nStructure\nH 0 0 0\n")
            self.assertIsNone(load(path))
        task = Transfer()
        with self.assertRaises(ValueError):
            task.start("../outside.qvf", 1)
        task.start("water.xyz", len(raw))
        file = task.path
        try:
            task.append(0, base64.b64encode(raw[:7]).decode())
            with self.assertRaises(ValueError):
                task.append(0, "AAAA")
            with self.assertRaises(ValueError):
                task.finish()
            task.append(7, base64.b64encode(raw[7:]).decode())
            with task.finish() as reader:
                self.assertEqual(file.read_bytes(), raw)
                self.assertEqual(reader.arrays["coords"][-1, 0, 0], 1)
            self.assertFalse(file.exists())
        finally:
            task.cancel()

    def test_playback_launch(self):
        from unittest.mock import patch

        from vibeviewer.qvf import QVFError

        from vibe_cp2k.playback import view

        with TemporaryDirectory() as work:
            path = Path(work) / "short.xyz"
            path.write_text(
                "1\n i = 0, time = 0, E = 0\n H 0 0 0\n1\n i = 1, time = 1, E = 0\n H 1 0 0\n"
            )
            with (
                patch("vibeviewer.access_token.viewer_url", return_value="local-session") as url,
                patch("vibeviewer.app.create_app") as create,
                patch("vibeviewer.app.serve") as serve,
                patch("builtins.print") as announce,
            ):
                view(path, {"block": 1, "nonperiodic": True}, 8091)
                url.assert_called_once_with("127.0.0.1", 8091)
                announce.assert_any_call("CP2K trajectory viewer at", "local-session", flush=True)
                serve.assert_called_once_with(create.return_value, host="127.0.0.1", port=8091)
                reader = create.call_args.args[0][0]
                self.assertFalse(reader.path.exists())
                with self.assertRaises(QVFError):
                    np.asarray(reader.arrays["coords"])
            with self.assertRaises(ValueError):
                view(path, {}, 65536)

    def test_fixed_width_cp2k_cube(self):
        # A negative value can occupy an entire 13-character Fortran column.
        text = """-Quickstep-
 ELECTRON DENSITY
 1 0 0 0
 2 1 0 0
 2 0 1 0
 2 0 0 1
 1 1 0 0 0
-0.71677E-017-0.75463E-017 0.45646E-017-0.61975E-017-0.51510E-017-0.33588E-017
 0.19211E-002-0.11861E-002
"""
        expected = [
            -0.71677e-17,
            -0.75463e-17,
            0.45646e-17,
            -0.61975e-17,
            -0.51510e-17,
            -0.33588e-17,
            0.19211e-2,
            -0.11861e-2,
        ]
        with TemporaryDirectory() as work:
            cube = Path(work) / "field.cube"
            dest = Path(work) / "field.qvf"
            cube.write_text(text)
            self.assertEqual(cube_field(cube, dest, "Auto", "NONE", "Auto"), "Electron density")
            self.assertEqual(cube.read_text(), text)
            with QVFReader(dest) as reader:
                np.testing.assert_allclose(
                    reader.read_volume_data("volume").ravel(), expected, rtol=1e-6, atol=0
                )
            cube.write_text(text.replace("-0.11861E-002", ""))
            with self.assertRaises(ValueError):
                cube_field(cube, Path(work) / "invalid.qvf", "Auto", "NONE", "CP2K")

    def test_installed_interfaces(self):
        info = installation()
        points = entry_points(group="vibeview.trajectories", name="CP2K")
        self.assertEqual(len(points), 1)
        self.assertTrue(callable(next(iter(points)).load()))
        features = info["features"]
        self.assertEqual(
            set(info["viewer_public_hooks"]),
            {"watch_state", "adopt_reader", "refresh_view", "clear_field_surfaces"},
        )
        if os.environ.get("VIBE_CP2K_REQUIRE_PUBLIC_HOOKS") == "1":
            self.assertTrue(all(info["viewer_public_hooks"].values()), info["viewer_public_hooks"])
        for key in ("sketcher_writer", "viewer_input", "qvf_cp2k", "qvf_spinors"):
            self.assertTrue(features[key], info["problems"])
        self.assertIn("MD", info["cp2k"]["xml_options"]["GLOBAL/RUN_TYPE"])
        self.assertIn("GPW", info["cp2k"]["xml_options"]["FORCE_EVAL/DFT/QS/METHOD"])
        self.assertTrue({SPINOR_KIND, LEGACY_SPINOR_KIND}.issubset(plugin_kinds()))
        if os.environ.get("VIBE_CP2K_REQUIRE_DESKTOP") == "1":
            self.assertTrue(info["desktop_ready"], info["features"])
        if find_spec("vibeviewer.engine_plugins") is not None:
            from vibeviewer import engine_plugins

            self.assertTrue(engine_plugins.panels()["CP2K"].script())
            if hasattr(engine_plugins, "trajectories"):
                self.assertTrue(info["viewer_trajectory_import"])
                spec = engine_plugins.trajectories()["CP2K"]
                self.assertIn('addEventListener("drop"', spec.browser_script())
                with TemporaryDirectory() as work:
                    path = Path(work) / "run-pos-1.xyz"
                    path.write_text(
                        "1\n i = 0, time = 0, E = 0\n H 0 0 0\n"
                        "1\n i = 1, time = 1, E = 0\n H 1 0 0\n"
                    )
                    self.assertTrue(spec.candidate(path))
                    self.assertEqual(spec.summary(path)["count"], 1)
                    with spec.open_path(path) as reader:
                        self.assertEqual(reader.source_path, path.resolve())
                        self.assertEqual(reader.arrays["coords"][1, 0, 0], 1)
            else:
                self.assertFalse(info["viewer_trajectory_import"])
            res = engine_plugins.launchers()["CP2K"].resources(
                SimpleNamespace(cp2k_mpi=2, cp2k_omp=3, cp2k_mem=4096), 10
            )
            self.assertEqual((res.cpus, res.memory_mb, res.minutes), (6, 4096, 10))
            if hasattr(engine_plugins, "fields"):
                self.assertTrue(features["viewer_fields"])
                self.assertEqual(engine_plugins.fields()["CP2K"].api_version, 1)
            else:
                # The engine and launcher interfaces can ship before field providers.
                self.assertFalse(features["viewer_fields"])
                self.assertFalse(info["desktop_ready"])
        if "engine_settings" in JobSpec.model_fields:
            from vibe_cp2k.sketch import installed_writer

            self.assertTrue(features["sketcher_panel"])
            provider = installed_writer()
            self.assertIn("mount", provider.module())
            self.assertEqual(sum(w.name == "cp2k" for w in writers()), 1)
            if getattr(get_writer("cp2k"), "accepts_panel", False):
                self.assertIsNot(provider, get_writer("cp2k"))

    def test_both_hosts_generate_checked_input(self):
        entries = entry_points(group="vibesketcher.input_writers", name="cp2k")
        self.assertEqual(len(entries), 1)
        if not any(w.name == "cp2k" for w in writers()):
            # Same in-process registration as the public-release CLI shim.
            register(next(iter(entries)).load()())
        st = water()
        molecule = Species(
            id="water",
            conformers=[
                Conformer(
                    method="input",
                    symbols=[a.symbol for a in st.atoms],
                    xyz_angstrom=[a.position.tolist() for a in st.atoms],
                )
            ],
        )
        sketch = get_writer("cp2k").write(
            molecule, JobSpec(task="sp", method="PBE", basis="DZVP-MOLOPT-SR-GTH")
        )
        generator = get_input_generator("vibe-cp2k")
        view = generator.write(
            st, InputSettings(generator.program, task="single_point", method="PBE")
        )
        for text in (sketch.files[0].content, view.files[view.primary]):
            self.assertIn("GTH-PBE", text)
            self.assertIn("PERIODIC NONE", text)
            check_text(text)
