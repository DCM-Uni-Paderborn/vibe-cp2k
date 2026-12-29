import json
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path

from vibe_cp2k.runtime import arguments
from vibe_cp2k.workflows import Session, cards, command, serve


class Workflows(unittest.TestCase):
    def test_form_arguments(self):
        forms = cards()
        covered = {d["key"] for c in forms for d in c["fields"]}
        parser = arguments()
        self.assertEqual(covered, {a.dest for a in parser._actions} - {"help", "version"})
        self.assertGreaterEqual(
            {c["key"] for c in forms},
            {a.dest for a in parser._mutually_exclusive_groups[0]._group_actions},
        )
        sample = next(c for c in forms if c["key"] == "space_plan")
        self.assertEqual(command(sample, {"space_plan": [4, 6]}), ["--space-plan", "4", "6"])
        with self.assertRaises(ValueError):
            command(sample, {"space_plan": [4, 6], "mimic_server": "/bin/sh"})

    def test_local_session(self):
        with tempfile.TemporaryDirectory() as work:
            session = Session(Path(work), {})
            with serve(session) as srv:
                t = threading.Thread(target=srv.serve_forever, daemon=True)
                t.start()
                try:
                    headers = {"Origin": "http://" + srv.authority}
                    for code in (403, 200):
                        client = HTTPConnection(srv.authority, timeout=5)
                        client.request(
                            "POST", "/api", json.dumps({"action": "catalog"}), headers=headers
                        )
                        reply = client.getresponse()
                        self.assertEqual(reply.status, code)
                        reply.read()
                        client.close()
                        headers["X-Session"] = srv.token
                finally:
                    srv.shutdown()
                    t.join()
            session.run(
                {
                    "key": "free_energy",
                    "fields": {},
                    "config": {
                        "grid": [[0, 2, 2]],
                        "temperature": 298.15,
                        "windows": [{"center": [1], "K": [0], "samples": [0.5, 1.5]}],
                    },
                }
            )
            self.assertEqual(session.job.wait(timeout=45), 0, session.status()["errors"])
            self.assertEqual(json.loads(session.status()["text"])["probability"], [0.5, 0.5])
