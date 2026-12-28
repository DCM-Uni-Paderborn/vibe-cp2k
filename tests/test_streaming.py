"""Frame-boundary invariants without desktop packages or a running CP2K."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from vibe_cp2k.dynamics import rdf, transport, unwrap
from vibe_cp2k.mdopen import auxiliary, candidate, detect, provider, summary
from vibe_cp2k.restarts import checkpoint_key, join
from vibe_cp2k.streaming import stream_md


def archive(path, x, cells, v, bad=False, start=None, predecessor=None, energy=0, step_error=0):
    n = len(x)
    symbols = ["H", "O", "H", "O"]
    pbc = [True] * 3
    sections = []
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as z:

        def add(sid, **items):
            members = {}
            sections.append({"id": sid, "kind": sid, "members": members})
            for name, data in items.items():
                target = f"sections/{sid}/{name}"
                member = {"path": target}
                if isinstance(data, np.ndarray):
                    raw = data.astype("<f8").tobytes()
                    member.update(dtype="float64", format="binary", shape=data.shape)
                else:
                    raw = json.dumps(data).encode()
                    member.update(format="json")
                member["sha256"] = (
                    "0" * 64 if bad and name == "coords" else hashlib.sha256(raw).hexdigest()
                )
                z.writestr(target, raw)
                members[name] = member

        add(
            "structure",
            structure={
                "atoms": [
                    {"symbol": s, "position": row.tolist()}
                    for s, row in zip(symbols, x[-1], strict=True)
                ],
                "pbc": pbc,
            },
        )
        steps = list(range(start or 0, (start or 0) + n))
        md = {"kind": "md", "energies": [energy] + [0] * (n - 1)} if start is not None else {}
        add(
            "trajectory",
            coords=x,
            times=np.array(steps) * 0.25,
            lattice=cells,
            metadata={"symbols": symbols, "n_frames": n, **md},
        )
        report = {"potential_Ha": [None, *range(1, n)]}
        if start is not None:
            sections[-1].update(structure_ref="structure", x_cp2k_run_type="MD", x_cp2k_steps=steps)
            if predecessor:
                sections[-1]["x_cp2k_previous"] = predecessor
            report.update(
                step=[k + step_error for k in steps],
                stress_GPa=[None, *cells[1:].tolist()],
                qm_atoms_1based=[1, 2],
            )
        add(
            "cp2k_results",
            metadata=report,
            x_velocities_A_fs=v,
            x_forces_Ha_bohr=v * 2,
        )
        sections[-1].update(kind="x_cp2k.analysis", structure_ref="structure")
        z.writestr(
            "manifest.json",
            json.dumps({"qvf_version": 1, "byte_order": "little", "sections": sections}),
        )


class Streaming(unittest.TestCase):
    def test_implicit_byte_order(self):
        from io import BytesIO

        from vibe_cp2k.mdsource import manifest

        data = {"qvf_version": 1, "sections": [{"id": "trajectory", "kind": "trajectory"}]}

        def parse():
            return manifest(BytesIO(json.dumps(data).encode()))

        self.assertIn("trajectory", parse())
        data["byte_order"] = "little"
        self.assertIn("trajectory", parse())
        for wrong in ("big", None, 0):
            data["byte_order"] = wrong
            with self.assertRaisesRegex(ValueError, "little-endian"):
                parse()

    def test_browser_preview(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "electronic.qvf"
            items = [{"kind": "trajectory", "id": "series", "x_cp2k_run_type": "MD"}]
            items.extend({"id": f"wf_{i}", "kind": "wavefunction.gto"} for i in range(5000))
            manifest = {
                "source": {"program": "CP2K", "version": "2026", "calculation": "water"},
                "provenance": {"scf_converged": False, "scf_energy": {"value": -1.2}},
                "sections": items,
            }

            def save():
                with ZipFile(path, "w", compression=ZIP_DEFLATED) as z:
                    z.writestr("manifest.json", json.dumps(manifest))

            save()
            info = summary(path)
            self.assertEqual(info["count"], 5001)
            self.assertEqual(len(info["sections"]), 8)
            self.assertEqual(info["sections"][0], ("series", "trajectory"))
            self.assertEqual(info["provenance"], manifest["provenance"])
            self.assertEqual(info["calculation"], "water")
            self.assertEqual(detect(path), {})
            items.append({"id": "changes", "kind": "structure.edits"})
            save()
            self.assertIsNone(summary(path))
            items.pop()
            items[0]["x_cp2k_run_type"] = "GEO_OPT"
            save()
            self.assertIsNone(detect(path))
            with patch.dict("os.environ", VIBE_CP2K_NATIVE_OPEN="1"):
                self.assertIsNone(provider())

    def test_scan_positions_and_vectors(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "run-pos-1.xyz"
            frame = "1\n i = 0, time = 0, E = 0\n H 0 0 0\n"
            path.write_text(frame)
            self.assertFalse(candidate(path))
            # Directory discovery reads two geometries only.
            path.write_text(frame * 2 + "invalid third frame\n")
            self.assertTrue(candidate(path))
            self.assertEqual(summary(path)["program"], "CP2K")
            self.assertFalse(auxiliary(path))
            cell = path.with_name("run-1.cell")
            cell.touch()
            self.assertEqual(detect(path), {"cell": str(cell)})
            deck = path.with_name("run.inp")
            qm = "&QMMM\n &CELL\n PERIODIC NONE\n &END CELL\n&END QMMM\n"
            full = "&SUBSYS\n &CELL\n PERIODIC XYZ\n &END CELL\n&END SUBSYS\n"
            deck.write_text("PROJECT run\n" + qm + full)
            self.assertEqual(detect(path), {"cell": str(cell)})
            isolated = full.replace("XYZ", "NONE")
            deck.write_text('PROJECT_NAME "run"\n' + qm + isolated)
            self.assertEqual(detect(path), {"nonperiodic": True})
            for prefix in ("PROJECT other\n", "PROJECT run\n@INCLUDE extra\n"):
                deck.write_text(prefix + qm + isolated)
                self.assertEqual(detect(path), {"cell": str(cell)})
            for name in ("run-frc-1.xyz", "run-vel-1.xyz"):
                vector = path.with_name(name)
                vector.write_text(frame * 2)
                self.assertTrue(auxiliary(vector))
                self.assertFalse(candidate(vector))
                vector.write_text("1\nOther program\nH 0 0 0\n")
                self.assertFalse(auxiliary(vector))

    def test_restart_join(self):
        with tempfile.TemporaryDirectory() as work:
            a, b, c, out = [Path(work) / (k + ".qvf") for k in ("a", "b", "c", "joined")]
            x = np.arange(4102 * 12, dtype=float).reshape(-1, 4, 3)
            cells = np.eye(3)[None] * np.arange(1, 4103)[:, None, None]
            v = x / 5
            archive(a, x[:4099], cells[:4099], v[:4099], start=0)
            archive(b, x[4098:4100], cells[4098:4100], v[4098:4100], start=4098)
            prev = checkpoint_key(4099, 4099 * 0.25, 0, x[4099], cells[4099])
            archive(c, x[-2:], cells[-2:], v[-2:], start=4100, predecessor=prev)
            self.assertEqual(join([a, b, c], out), len(x))
            with ZipFile(out) as z:
                m = json.loads(z.read("manifest.json"))
                self.assertEqual(m["sections"][1]["x_cp2k_steps"], list(range(len(x))))
                report = json.loads(z.read("sections/cp2k_results/metadata"))
                self.assertEqual(report["step"], list(range(len(x))))
                self.assertEqual(report["qm_atoms_1based"], [1, 2])
                self.assertEqual(report["stress_GPa"][4098], cells[4098].tolist())
                for key, expected in [
                    ("trajectory/coords", x),
                    ("trajectory/lattice", cells),
                    ("cp2k_results/x_forces_Ha_bohr", 2 * v),
                ]:
                    self.assertEqual(z.read("sections/" + key), expected.astype("<f8").tobytes())
            with self.assertRaises(FileExistsError):
                join([a, b], out)
            self.assertEqual(stream_md(out, points=4)["frames_1based"][-1], len(x))

    def test_orbital_restart(self):
        from vibe_cp2k.zipindex import IndexedZip

        def segment(path, start, broken=None):
            xyz = np.arange(start, start + 3)[:, None, None] * np.ones((3, 4, 3))
            cell = np.tile(np.eye(3), (3, 1, 1))
            base = path.with_suffix(".base")
            archive(base, xyz, cell, xyz, start=start)
            with ZipFile(base) as src, ZipFile(path, "w", compression=ZIP_DEFLATED) as z:
                m = json.loads(src.read("manifest.json"))
                for name in src.namelist():
                    if name != "manifest.json":
                        z.writestr(name, src.read(name))
                links = []
                m["sections"][1]["x_wavefunction_frames"] = links
                for i, coords in enumerate(xyz):
                    step = start + i
                    gid, sid = f"geometry_{step}", f"wf_{step}"
                    links.append({"step": step, "structure": gid, "wavefunction": sid})
                    if i == 1 and broken == "geometry":
                        coords[0, 0] += 1
                    st = {
                        "atoms": [
                            {"symbol": k, "position": v.tolist()}
                            for k, v in zip("HOHO", coords, strict=True)
                        ],
                        "pbc": [True] * 3,
                        "lattice_vectors": np.eye(3).tolist(),
                    }
                    for key, kind, role, data in [
                        (gid, "structure", "structure", st),
                        (sid, "wavefunction.gto", "mo_metadata", {"segment": start}),
                    ]:
                        raw = json.dumps(data).encode()
                        name = f"sections/{key}/{role}.json"
                        z.writestr(name, raw)
                        member = {
                            "path": name,
                            "format": "json",
                            "sha256": hashlib.sha256(raw).hexdigest(),
                        }
                        section = {
                            "id": key,
                            "kind": kind,
                            "members": {role: member},
                            "x_trajectory_frame": i,
                        }
                        if key == sid:
                            section["structure_ref"] = gid
                            if broken == "hash" and i == 0:
                                member["sha256"] = "0" * 64
                            if broken == "ref" and i == 2:
                                section["structure_ref"] = f"geometry_{step - 1}"
                        m["sections"].append(section)
                z.writestr("manifest.json", json.dumps(m))

        with tempfile.TemporaryDirectory() as work:
            a, b, out = [Path(work) / (k + ".qvf") for k in ("a", "b", "joined")]
            segment(a, 0)
            for problem in ("geometry", "ref", "hash"):
                segment(b, 2, problem)
                with self.assertRaises(ValueError):
                    join([a, b], out)
                self.assertFalse(out.exists())
            segment(b, 2)
            self.assertEqual(join([a, b], out), 5)
            with IndexedZip(out) as z:
                m = json.loads(z.read("manifest.json"))
                self.assertEqual(
                    [link["step"] for link in m["sections"][1]["x_wavefunction_frames"]],
                    list(range(5)),
                )
                self.assertEqual(
                    [sec["x_trajectory_frame"] for sec in m["sections"][3:]],
                    [i // 2 for i in range(10)],
                )
                self.assertEqual(json.loads(z.read("sections/wf_2/mo_metadata.json"))["segment"], 0)

    def test_restart_rejections(self):
        with tempfile.TemporaryDirectory() as work:
            a, b, out = [Path(work) / (k + ".qvf") for k in ("a", "b", "joined")]
            x = np.zeros((3, 4, 3))
            cell = np.tile(np.eye(3), (3, 1, 1))
            archive(a, x, cell, x, start=0)
            for start, box, opts in [
                (2, cell, {"bad": True}),
                (2, cell, {"energy": 1}),
                (2, cell * 2, {}),
                (4, cell, {}),
                (3, cell, {"predecessor": "bad"}),
                (2, cell, {"step_error": 1}),
            ]:
                with self.subTest(start=start, opts=opts):
                    archive(b, x, box, x, start=start, **opts)
                    with self.assertRaises(ValueError):
                        join([a, b], out)
                    self.assertEqual(set(Path(work).iterdir()), {a, b})

    def test_compressed_boundaries(self):
        rng = np.random.default_rng(42)
        v = rng.normal(size=(207, 4, 3))
        x = np.cumsum(v, axis=0) % 12
        cells = np.tile(np.eye(3) * 12, (len(x), 1, 1))
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "tiny.qvf"
            archive(path, x, cells, v)
            t = np.arange(len(x)) * 0.25
            fit = [0.25, 2]
            ref = transport(unwrap(x, cells, (True,) * 3), t, v, fit, True)
            for block in (1, 7, 43):
                got = stream_md(path, "transport", block=block, max_lag=11, fit=fit, drift=True)
                for key in (
                    "msd_A2",
                    "vacf_A2_fs2",
                    "D_vacf_m2_s",
                    "D_tensor_m2_s",
                    "D_block_values_m2_s",
                    "D_block_se_m2_s",
                ):
                    expected = ref[key]
                    if key in ("msd_A2", "vacf_A2_fs2", "D_vacf_m2_s"):
                        expected = expected[:12]
                    np.testing.assert_allclose(got[key], expected, atol=2.0e-12, rtol=1.0e-10)
            summary = stream_md(path, points=5)
            self.assertEqual(len(summary["frames_1based"]), 5)
            self.assertEqual(summary["statistics"]["potential_Ha"]["mean"], 103.5)
            self.assertEqual(summary["statistics"]["potential_Ha"]["missing"], 1)
            forces = stream_md(path, "forces", species="O", start=1, stop=99, block=3)
            self.assertAlmostEqual(
                forces["max_Ha_bohr"], np.linalg.norm(2 * v[1:99, 1::2], axis=2).max()
            )
            cells[-1] *= 0.8
            archive(path, x, cells, v)
            a = np.array([True, False] * 2)
            result = stream_md(path, "rdf", "H", "O", block=13)
            for key, expected in rdf(x, cells, a, ~a).items():
                np.testing.assert_allclose(result[key], expected, atol=1.0e-12)
            self.assertNotIn("D_vacf_m2_s", stream_md(path, "transport", block=13))
            archive(path, x, cells, v, bad=True)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                stream_md(path, "forces", stop=1)

    def test_xyz_alignment(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "pos.xyz"
            path.write_text(
                "".join(f"1\n i = {i}, time = {i}, E = 0\n H {i % 4} 0 0\n" for i in range(10))
            )
            cell = (np.eye(3) * 4).tolist()
            result = stream_md(path, "transport", max_lag=4, cell=cell, block=2)
            np.testing.assert_allclose(result["msd_A2"], [0, 1, 4, 9, 16])
            np.testing.assert_allclose(result["vacf_A2_fs2"], np.ones(5))
            with self.assertRaisesRegex(ValueError, "periodic"):
                stream_md(path, "transport")
            vel = path.with_name("vel.xyz")
            vel.write_text(path.read_text().replace("time = 3", "time = 3.2"))
            with self.assertRaisesRegex(ValueError, "time differs"):
                stream_md(path, "transport", velocities=vel, cell=cell)
