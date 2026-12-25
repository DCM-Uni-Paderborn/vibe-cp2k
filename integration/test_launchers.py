"""Cross-host checks that work without an engine registry or host patches."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient
from vibesketcher.document import Conformer, Species, new_document
from vibesketcher.server.store import Store

from vibe_cp2k.playback import PlaybackReader
from vibe_cp2k.portable import script, sketch_app
from vibe_cp2k.studio import Studio, ViewerSource


class PublicLaunchers(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def test_synchronized_frame_and_run(self):
        xyz = self.root / "sample-pos-1.xyz"
        xyz.write_text(
            "".join(
                f"3\n i = {j}, time = {j}, E = 1\nO 0 0 0\nH .757 0 .586\nH -.757 0 {0.586 + j * 0.1}\n"
                for j in range(3)
            )
        )
        state = SimpleNamespace(
            active_file_idx=0,
            file_names=[xyz.name],
            trajectory_playing=False,
            selected_section="trajectory",
            trajectory_frame=1,
            calc_charge=0,
            calc_multiplicity=1,
            frozen_atoms=[],
        )
        with PlaybackReader(xyz, persist=False) as reader:
            source = ViewerSource(reader, state, xyz.name)
            panel = Studio(source, self.root)
            choice = next(source.choices())
            self.assertAlmostEqual(source.current(choice).structure.atoms[2].position[-1], 0.686)
            params = {
                "action": "preview",
                "charge": 0,
                "mult": 1,
                "values": {"method": "FIST"},
                "ranks": 1,
                "threads": 1,
                "source": choice,
            }
            with patch("vibe_cp2k.studio.subprocess.Popen") as launch:
                reply = panel.dispatch(params)
                self.assertIn("METHOD FIST", reply["text"])
                self.assertIn(
                    "error", panel.dispatch(params | {"action": "run", "text": reply["text"] + "!"})
                )
                state.trajectory_frame = 0
                self.assertIn("error", panel.dispatch(params))
                state.trajectory_playing = True
                self.assertIn("error", panel.dispatch(params))
                self.assertIn("error", panel.dispatch({"action": "open", "name": "../out.qvf"}))
                launch.assert_not_called()

    def test_sketch_document_and_access(self):
        store = Store()
        doc = new_document()
        doc.species.append(
            Species(
                id="water",
                conformers=[
                    Conformer(
                        method="input",
                        symbols=["O", "H", "H"],
                        xyz_angstrom=[[0.0, 0.0, 0.0], [0.757, 0, 0.586], [-0.757, 0, 0.586]],
                    )
                ],
            )
        )
        store.add(doc)
        url = "http://127.0.0.1:8123"
        app = sketch_app(store, self.root, 8123, "local-test")
        with TestClient(app, base_url=url) as client:
            target = "/cp-workbench/api"
            params = {"action": "list"}
            headers = {"Origin": url, "X-CP-Session": "local-test"}
            self.assertEqual(client.post(target, json=params).status_code, 403)
            self.assertEqual(
                client.post(
                    target, json=params, headers=headers | {"Origin": "https://example.org"}
                ).status_code,
                403,
            )
            self.assertEqual(
                client.post(
                    target, json=params, headers=headers | {"Host": "example.org"}
                ).status_code,
                403,
            )

            def call(data):
                return client.post(target, json=data, headers=headers).json()

            sources = call(params)["sources"]
            self.assertEqual(len(sources), 1)
            choice = sources[0]
            self.assertEqual(call({"action": "describe", "source": choice})["atoms"], 3)
            choice["document_revision"] += 1
            self.assertIn("error", call({"action": "describe", "source": choice}))
            self.assertTrue(
                all(k in script() for k in ("cp_workbench", "cp2kStudio", "cp2kRegions"))
            )
