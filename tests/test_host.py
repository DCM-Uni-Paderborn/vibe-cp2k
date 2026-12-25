"""Public and transitional Viewer hooks, with no GUI installation required."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from vibe_cp2k import host


class ViewerContracts(unittest.TestCase):
    def test_public_operations_do_not_touch_old_controllers(self):
        api = Mock(spec=[*host.HOOKS, "fields"])
        api.fields.return_value = {"CP2K": SimpleNamespace(surface_prefix="example/")}
        viewer, reader, plotter = object(), object(), object()
        with patch.object(host, "plugins", return_value=api):
            self.assertTrue(all(host.public_hooks(api).values()))
            self.assertIs(host.watch(viewer, "step"), api.watch_state.return_value)
            host.adopt(viewer, reader)
            host.refresh(plotter)
            self.assertEqual(host.surface_name("nci"), "example/nci")
            host.clear_surfaces(plotter)
            host.clear_surfaces(plotter, bloch=True)
        api.watch_state.assert_called_once_with(viewer, "step")
        api.adopt_reader.assert_called_once_with(viewer, reader)
        api.refresh_view.assert_called_once_with(plotter)
        self.assertEqual(
            api.clear_field_surfaces.call_args_list,
            [call(plotter, provider="CP2K"), call(plotter, bloch=True)],
        )

    def test_transition_uses_only_the_hooks_already_available(self):
        api = SimpleNamespace(watch_state=Mock(), adopt_reader=Mock())
        view = object()
        with (
            patch.object(host, "plugins", return_value=api),
            patch.object(host.legacy, "refresh") as legacy,
        ):
            host.watch(view, "frame")
            host.refresh(view)
            self.assertEqual(host.surface_name("1"), "traj_volume_wf_1")
            api.watch_state.assert_called_once_with(view, "frame")
            legacy.assert_called_once_with(view)
        self.assertEqual(
            {name for name, ready in host.public_hooks(api).items() if ready},
            {"watch_state", "adopt_reader"},
        )

    def test_failed_public_operation_is_never_retried(self):
        api = SimpleNamespace(adopt_reader=Mock(side_effect=AttributeError("result failed")))
        with (
            patch.object(host, "plugins", return_value=api),
            patch.object(host.legacy, "adopt") as legacy,
        ):
            with self.assertRaisesRegex(AttributeError, "result failed"):
                host.adopt(object(), object())
            legacy.assert_not_called()
            api.adopt_reader.assert_called_once()

    def test_missing_optional_api_and_broken_installation_differ(self):
        for name in ("vibeviewer", "vibeviewer.engine_plugins", "inner_dependency"):
            with (
                self.subTest(name=name),
                patch.object(host, "import_module", side_effect=ModuleNotFoundError(name=name)),
            ):
                if name == "inner_dependency":
                    with self.assertRaises(ModuleNotFoundError):
                        host.plugins()
                else:
                    self.assertIsNone(host.plugins())

    def test_older_v1_registration(self):
        view = SimpleNamespace(
            lifecycle=SimpleNamespace(_watch_state=Mock()),
            files=SimpleNamespace(_adopt_reader=Mock()),
        )
        reader = object()
        with patch.object(host, "plugins", return_value=SimpleNamespace()):
            host.watch(view, "frame")
            host.adopt(view, reader)
        view.lifecycle._watch_state.assert_called_once_with("frame")
        view.files._adopt_reader.assert_called_once_with(reader)
