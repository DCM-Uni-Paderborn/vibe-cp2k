"""Verify later windows even when the first window and the entire ZIP CRC are valid."""

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from vibe_cp2k.mdvalidate import validate_md

EXAMPLES = (
    Path(os.environ.get("VIBE_CP2K_PROJECT", Path(__file__).resolve().parents[2]))
    / "examples/vibyverse"
)


class Audit(unittest.TestCase):
    def test_all_windows(self):
        for name, n in (
            ("hi-spinor-md", 3),
            ("water-md-gto", 25),
            ("water-md", 3),
            ("water128-md", 401),
        ):
            with self.subTest(name=name):
                result = validate_md(EXAMPLES / (name + ".qvf"), budget=250000)
                self.assertEqual(result["frames"], n)
                self.assertEqual(result["electronic"], name in ("hi-spinor-md", "water-md-gto"))

    def test_damaged_tail(self):
        with tempfile.TemporaryDirectory() as work, ZipFile(EXAMPLES / "hi-spinor-md.qvf") as src:
            path = Path(work) / "bad.qvf"
            for case, match in [
                ("hash", "SHA-256"),
                ("structure", "geometry"),
                ("time", "time"),
                ("count", "energies"),
                ("extra", "Unreferenced"),
            ]:
                with self.subTest(case=case):
                    doc = json.loads(src.read("manifest.json"))
                    sections = {s["id"]: s for s in doc["sections"]}
                    members = sections["trajectory"]["members"]
                    changes = {}
                    if case == "extra":
                        changes["hidden.bin"] = b"x"
                    elif case == "hash":
                        next(iter(sections["wf_2"]["members"].values()))["sha256"] = "0" * 64
                    else:
                        if case == "structure":
                            m = sections["geometry_2"]["members"]["structure"]
                            atoms = json.loads(src.read(m["path"]))
                            atoms["atoms"][0]["position"][0] += 1
                            data = json.dumps(atoms).encode()
                        elif case == "time":
                            m = members["times"]
                            data = src.read(m["path"])[:-8] + bytes(8)
                        else:
                            m = members["metadata"]
                            meta = json.loads(src.read(m["path"]))
                            meta["energies"].pop()
                            data = json.dumps(meta).encode()
                        changes[m["path"]] = data
                        m["sha256"] = hashlib.sha256(data).hexdigest()
                    changes["manifest.json"] = json.dumps(doc).encode()
                    with ZipFile(path, "w") as out:
                        for k in src.namelist():
                            out.writestr(k, changes.pop(k, src.read(k)))
                        for k, v in changes.items():
                            out.writestr(k, v)
                    with self.assertRaisesRegex(ValueError, match):
                        validate_md(path, budget=128)
