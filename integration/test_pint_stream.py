"""Small analytic ring, interrupted imports and reusable geometry indexes."""

import base64
import hashlib
import os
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

    def test_compressed_replicas(self):
        import bz2
        import gzip

        for i, path in enumerate(sorted(self.root.glob("*.xyz"))):
            codec, suffix = (gzip, ".gz") if i % 2 else (bz2, ".bz2")
            path.with_suffix(".xyz" + suffix).write_bytes(codec.compress(path.read_bytes()))
            path.unlink()
        self.convert()
        with mdopen.load(self.rings) as r:
            np.testing.assert_allclose(r.arrays["coords"][-1, :, 0], [8.1, 7.9])

    def test_skew_ipi_gzip(self):
        import gzip

        from vibeviewer.units import BOHR_TO_ANGSTROM

        from vibe_cp2k.ipi import import_beads

        prop = self.root / "data.properties.gz"
        columns = [
            "step",
            "temperature{kelvin}",
            "time{femtosecond}",
            "potential{hartree}",
            "kinetic_cv",
            "other",
        ]
        prop.write_bytes(
            gzip.compress(
                (
                    "".join(f"# column {k} --> {s} : value\n" for k, s in enumerate(columns, 1))
                    + "0 300 0 -2 0.1 22\n1 301 1 -3 0.2 23\n"
                ).encode()
            )
        )
        files = []
        for j in range(2):
            path = self.root / f"pos-{j}.xyz.gz"
            files.append(path)
            path.write_bytes(
                gzip.compress(
                    "".join(
                        f"1\n# CELL(abcABC): 10 10 10 90 90 60 Step: {i} Bead: {j} positions{{bohr}} cell{{bohr}}\nHe {0.1 if j else 9.9} 0 0\n"
                        for i in range(2)
                    ).encode()
                )
            )
        import_beads(prop, files, self.rings, block=1)
        with mdopen.load(self.rings) as r:
            self.assertAlmostEqual(r.arrays["lattice"][0, 1, 0], 5 * BOHR_TO_ANGSTROM)
            self.assertAlmostEqual(r.arrays["energy"][-1], -3.0)
            self.assertAlmostEqual(
                abs(np.diff(r.arrays["coords"][0, :, 0])[0]), 0.2 * BOHR_TO_ANGSTROM
            )

    def test_resume_and_validate_each_block(self):
        with self.assertRaises(Cancelled):
            self.convert(progress=lambda stage, d, t: stage != "Read PINT" or d < 3)
        self.assertFalse(list(self.root.glob("*.qvf")))
        events = []
        with patch.object(pint_archive, "WINDOW", 256), patch.object(pint_archive, "INLINE", 2):
            (c,) = self.convert(progress=lambda *args: events.append(args))
        self.assertIn(("Resume PINT", 3, None), events)
        from vibe_cp2k.mdvalidate import validate_md

        self.assertEqual(validate_md(self.rings, budget=256)["frames"], 9)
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
        with (
            patch(
                "vibe_cp2k.checkpoint.digest", side_effect=AssertionError("unexpected full scan")
            ),
            PlaybackReader(x, persist=True) as cached,
        ):
            self.assertTrue(cached.reused)
        with patch.dict(os.environ, VIBE_CP2K_VERIFY_CACHE="1"):
            events = []
            with PlaybackReader(
                x, persist=True, progress=lambda s, d, n: events.append(s)
            ) as strict:
                self.assertTrue(strict.reused)
            self.assertIn("Verify " + x.name, events)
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

    def test_interrupted_upload_reopens_in_a_new_viewer(self):
        blob = b"1\n i = 0, time = 0, E = 0\n H 0 0 0\n1\n i = 1, time = 1, E = 0\n H 1 0 0\n"
        first, second = mdopen.Transfer(), mdopen.Transfer()
        with patch.object(mdopen, "CHUNK", 24):
            start = first.start("water.xyz", len(blob), persistent=True)
            first.append(0, base64.b64encode(blob[:24]).decode())
            with first.path.open("ab") as stream:
                stream.write(b"unsaved")
            resumed = second.start("water.xyz", len(blob), persistent=True, ticket=start["ticket"])
            self.assertEqual(resumed["offset"], 24)
            self.assertEqual(resumed["prefix"], hashlib.sha256(bytes(32) + blob[:24]).hexdigest())
            with self.assertRaisesRegex(ValueError, "another window"):
                first.append(24, base64.b64encode(blob[24:48]).decode())
            first.cancel()
            self.assertTrue(second.path.exists())
            for i in range(24, len(blob), 24):
                second.append(i, base64.b64encode(blob[i : i + 24]).decode())
            with second.finish() as reader:
                self.assertEqual(reader.arrays["coords"][-1, 0, 0], 1)
                self.assertEqual(second.path.read_bytes(), blob)
            self.assertFalse(second.path.exists())
            self.assertFalse(list((schema.CACHE / "uploads").iterdir()))

    def test_bad_upload_cannot_replace_the_checkpoint(self):
        from types import SimpleNamespace

        task = mdopen.Transfer()
        with self.assertRaisesRegex(ValueError, "ticket"):
            task.start("water.xyz", 5, persistent=True, ticket="../outside")
        n = mdopen.CHUNK
        ticket = task.start("water.xyz", n + 1, persistent=True)["ticket"]
        task.append(0, base64.b64encode(bytes(n)).decode())
        partial = task.path
        task.detach()
        with (
            patch("shutil.disk_usage", return_value=SimpleNamespace(free=0)),
            self.assertRaisesRegex(ValueError, "Upload requires"),
        ):
            task.start("water.xyz", n + 1, persistent=True, ticket=ticket)
        task.detach()
        self.assertEqual(partial.stat().st_size, n)
        with self.assertRaisesRegex(ValueError, "differs"):
            task.start("other.xyz", n + 1, persistent=True, ticket=ticket)
        with partial.open("r+b") as f:
            f.write(b"x")
        with self.assertRaisesRegex(ValueError, "Damaged"):
            task.start("water.xyz", n + 1, persistent=True, ticket=ticket)
        os.utime(partial.parent, (0, 0))
        task.start("water.xyz", n + 1, persistent=True)
        self.assertFalse(partial.exists())
        task.cancel()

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
        with self.assertRaises(Cancelled):
            import_beads(
                prop,
                paths,
                self.rings,
                block=1,
                progress=lambda s, d, n: s != "Read i-PI" or d != 1,
            )
        self.assertFalse(self.rings.exists())
        folder = next((self.root / "cache/ipi").glob("*/checkpoint.json")).parent
        with (folder / "rings").open("ab") as tail:
            tail.write(b"partial frame")
        events = []
        from vibe_cp2k import ipi

        with (
            patch.object(pint_archive, "INLINE", 1),
            patch.object(ipi, "_frame", wraps=ipi._frame) as read,
        ):
            import_beads(prop, paths, self.rings, progress=lambda *args: events.append(args))
        self.assertIn(("Resume i-PI", 1, None), events)
        self.assertEqual(read.call_count, 2)
        self.assertFalse((folder / "checkpoint.json").exists())
        with mdopen.load(self.rings) as r:
            self.assertEqual(r.pint["method"], "i-PI")
            self.assertAlmostEqual(r.arrays["energy"][-1], -2.0)
        values = stream_md(self.rings, observable="mean_gyration_A", points=2)
        np.testing.assert_allclose(values["series"]["mean_gyration_A"], 0.1)
