"""Frame-boundary invariants without desktop packages or a running CP2K."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from vibe_cp2k.dynamics import rdf, transport, unwrap
from vibe_cp2k.streaming import stream_md


def archive(path, x, cells, v, bad=False):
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

        add("structure", structure={"atoms": [{"symbol": s} for s in symbols], "pbc": pbc})
        add(
            "trajectory",
            coords=x,
            times=np.arange(n) * 0.25,
            lattice=cells,
            metadata={"symbols": symbols, "n_frames": n},
        )
        add(
            "cp2k_results",
            metadata={"potential_Ha": [None, *range(1, n)]},
            x_velocities_A_fs=v,
            x_forces_Ha_bohr=v * 2,
        )
        z.writestr(
            "manifest.json",
            json.dumps({"qvf_version": 1, "byte_order": "little", "sections": sections}),
        )


class Streaming(unittest.TestCase):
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
