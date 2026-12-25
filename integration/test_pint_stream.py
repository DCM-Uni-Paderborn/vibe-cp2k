"""Small analytic ring, interrupted imports and reusable geometry indexes."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from vibeviewer.qvf import QVFReader

from vibe_cp2k import mdopen, pint_archive, schema
from vibe_cp2k.checkpoint import Cancelled
from vibe_cp2k.pint import polymer
from vibe_cp2k.playback import PlaybackReader
from vibe_cp2k.streaming import stream_md


class Rings(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        cache = patch.object(schema, "CACHE", self.root / "cache")
        cache.start()
        self.addCleanup(cache.stop)
        self.log = self.root / "p.out"
        self.log.write_text("CELL| Periodicity NONE\n")
        self.body = "&PINT\n P 2\n&END PINT\n"
        self.rings = self.root / "p-rings-1.qvf"
        for key, d in [("centroid-pos", 0), ("pos-1", 1), ("pos-2", -1)]:
            (self.root / f"p-{key}-1.xyz").write_text(
                "".join(
                    f"1\n i = {j}, time = {j * 0.5}, E = {-j}\n He {j + 0.1 * d} 0 0\n"
                    for j in range(9)
                )
            )
        (self.root / "p-centroid-gyr-1.dat").write_text(".1\n" * 9)

    def convert(self, **kwargs):
        return polymer(self.log, "p", self.body, block=3, **kwargs)

    def test_resume_and_validate_each_block(self):
        with self.assertRaises(Cancelled):
            self.convert(progress=lambda stage, d, t: stage != "Read PINT" or d < 3)
        self.assertFalse(list(self.root.glob("*.qvf")))
        events = []
        with patch.object(pint_archive, "WINDOW", 256), patch.object(pint_archive, "INLINE", 2):
            (c,) = self.convert(progress=lambda *args: events.append(args))
        self.assertIn(("Resume PINT", 3, None), events)
        with QVFReader(c) as r:
            self.assertNotIn("step", r.read_json_member("cp2k_results", "metadata"))
        for key in ("mean_gyration_A", "gyration_A:1", "mode_1_rms_A"):
            series = stream_md(self.rings, observable=key, points=3)
            np.testing.assert_allclose(series["series"][key], [0.1] * 3)
            self.assertEqual(series["statistics"][key]["count"], 9)
        with mdopen.load(self.rings) as r:
            self.assertEqual(r.pint["beads"], 2)
            self.assertEqual(len(r.read_json_member("structure", "bonds")["pairs"]), 1)
            np.testing.assert_allclose(r.arrays["coords"][-1, :, 0], [8.1, 7.9])
            self.assertEqual(r.arrays["energy"][-1], -8)

    def test_legacy_gyration(self):
        import json
        from zipfile import ZipFile

        self.convert()
        dest = self.root / "legacy.qvf"
        with ZipFile(self.rings) as src, ZipFile(dest, "w") as out:
            manifest = json.loads(src.read("manifest.json"))
            members = manifest["sections"][-1]["members"]
            for role in list(members):
                if role.startswith("x_pint_"):
                    del members[role]
            for section in manifest["sections"]:
                for member in section["members"].values():
                    out.writestr(member["path"], src.read(member["path"]))
            out.writestr("manifest.json", json.dumps(manifest))
        for key in ("mean_gyration_A", "gyration_A:1"):
            result = stream_md(dest, observable=key, points=3)
            np.testing.assert_allclose(result["series"][key], 0.1)
        with self.assertRaisesRegex(ValueError, "atom index"):
            stream_md(dest, observable="gyration_A:2", points=3)

    def test_alignment_and_no_partial_publication(self):
        bad = self.root / "p-centroid-gyr-1.dat"
        bad.write_text(".1\n" * 8 + ".2\n")
        with self.assertRaisesRegex(ValueError, "gyration"):
            self.convert()
        self.assertFalse(list(self.root.glob("*.qvf")))
        bad.write_text(".1\n" * 8)
        with self.assertRaisesRegex(ValueError, "length"):
            self.convert()

    def test_resume_and_reuse(self):
        self.convert()
        events = []
        with self.assertRaises(Cancelled):
            PlaybackReader(
                self.rings,
                persist=True,
                block=3,
                progress=lambda s, d, n: s != "Index frames" or d < 3,
            )
        with PlaybackReader(
            self.rings, persist=True, block=2, progress=lambda *x: events.append(x)
        ) as a:
            self.assertFalse(a.reused)
            self.assertIn(("Resume frames", 3, 9), events)
            path = a.path
        with (
            patch("vibe_cp2k.mdcache.source", side_effect=AssertionError),
            PlaybackReader(self.rings, persist=True) as b,
        ):
            self.assertTrue(b.reused)
            self.assertEqual(b.path, path)
        path.write_bytes(b"corrupt")
        with PlaybackReader(self.rings, persist=True) as c:
            self.assertFalse(c.reused)
            self.assertEqual(c.arrays["energy"][-1], -8)

    def test_xyz_changed_same_size(self):
        x = self.root / "p-pos-1-1.xyz"
        with PlaybackReader(x, persist=True) as a:
            old = a.path
        x.write_text(x.read_text().replace("8.1 ", "8.9 "))
        with PlaybackReader(x, persist=True) as b:
            self.assertNotEqual(old, b.path)
            self.assertAlmostEqual(b.arrays["coords"][-1, 0, 0], 8.9)

    def test_periodic_ring(self):
        self.log.write_text(
            "".join(
                f"CELL| Vector {a} [angstrom]: {v} |{a}| = 10.0\n"
                for a, v in zip("abc", ("10 0 0", "0 10 0", "0 0 10"), strict=True)
            )
            + "CELL| Periodicity XYZ\n"
        )
        x = self.root / "p-pos-2-1.xyz"
        x.write_text(x.read_text().replace("He -0.1 ", "He 9.9 "))
        self.convert()
        with mdopen.load(self.rings) as r:
            np.testing.assert_allclose(r.arrays["coords"][0, :, 0], [0.1, -0.1])
            np.testing.assert_allclose(r.arrays["lattice"][0], 10 * np.eye(3))

    def test_bad_final_hash_never_becomes_a_checkpoint(self):
        from vibe_cp2k.mdsource import Checked

        self.convert()
        original = Checked.finish

        def damaged(stream):
            original(stream)
            if stream.member["path"].endswith("/coords.bin"):
                raise ValueError("Damaged coordinates")

        with patch.object(Checked, "finish", damaged):
            for _ in range(2):
                with self.assertRaisesRegex(ValueError, "Damaged coordinates"):
                    PlaybackReader(self.rings, persist=True)
        with PlaybackReader(self.rings, persist=True) as reader:
            self.assertFalse(reader.reused)

    def test_disk_checks_and_cancelled_upload(self):
        from types import SimpleNamespace

        self.convert()
        task = mdopen.Transfer()
        with patch("shutil.disk_usage", return_value=SimpleNamespace(free=0)):
            with self.assertRaisesRegex(ValueError, "Insufficient space"):
                PlaybackReader(self.rings, persist=True)
            with self.assertRaisesRegex(ValueError, "Upload requires"):
                task.start("test.xyz", 123)
        task.start("test.xyz", 123)
        path = task.path
        task.cancel()
        self.assertFalse(path.exists())

    def test_ipi_synchronization(self):
        from vibe_cp2k.ipi import import_beads

        prop = self.root / "water.properties"
        names = ["step", "time{femtosecond}", "potential", "kinetic_cv", "temperature{kelvin}"]
        prop.write_text(
            "".join(f"# column {k} --> {name} : data\n" for k, name in enumerate(names, 1))
            + "0 0 -1 0.1 300\n1 0.5 -2 0.2 301\n"
        )
        (self.root / "server.xml").write_text(
            '<simulation><system><initialize nbeads="2"/></system></simulation>'
        )
        paths = [self.root / f"bead{j}.xyz" for j in range(2)]
        for j, path in enumerate(paths):
            path.write_text(
                "".join(
                    f"1\n# CELL(abcABC): 10 10 10 90 90 90 Step: {i} Bead: {j} positions{{angstrom}} cell{{angstrom}}\nHe {0.1 if j else 9.9} 0 0\n"
                    for i in range(2)
                )
            )
        with self.assertRaisesRegex(ValueError, "Expected 2"):
            import_beads(prop, paths[:1], self.rings)
        text = paths[1].read_text()
        paths[1].write_text(text.replace("Step: 1", "Step: 2"))
        with self.assertRaisesRegex(ValueError, "bead 1, step 1"):
            import_beads(prop, paths, self.rings)
        self.assertFalse(self.rings.exists())
        paths[1].write_text(text)
        with patch.object(pint_archive, "INLINE", 1):
            import_beads(prop, paths, self.rings)
        with mdopen.load(self.rings) as r:
            self.assertEqual(r.pint["method"], "i-PI")
            self.assertAlmostEqual(r.arrays["energy"][-1], -2.0)
        values = stream_md(self.rings, observable="mean_gyration_A", points=2)
        np.testing.assert_allclose(values["series"]["mean_gyration_A"], 0.1)
