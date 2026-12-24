"""Crystallographic images, Bloch gauges and continuous orbital transport."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from test_editor import EXAMPLES
from vibeviewer.qvf import BasisShell, QVFReader
from vibeviewer.renderers.wavefunction import _angular_terms, _evaluate_terms

from vibe_cp2k.crystal import Reduction, angular_matrix, expand
from vibe_cp2k.evaluate import Request, evaluate, export, resolve
from vibe_cp2k.generator import build
from vibe_cp2k.overlap import Basis, cross_overlap
from vibe_cp2k.tracking import Tracker, assign


class CrystalTests(unittest.TestCase):
    def test_generator(self):
        with QVFReader(EXAMPLES / "silicon-bloch.qvf") as reader:
            st = reader.read_structure()
            old = st.lattice_vectors.copy()
            text = build(st, {"kmesh": "3 3 3", "k_reduction": "Crystal symmetry · rotate cell"})
            for keyword in [
                "SYMMETRY T",
                "VERBOSE T",
                "FULL_GRID F",
                "A 3.839589821843 0.000000000000 0.000000000000",
            ]:
                self.assertIn(keyword, text)
            np.testing.assert_array_equal(st.lattice_vectors, old)
            text = build(st, {"kmesh": "2 2 2", "k_reduction": "Time reversal"})
            self.assertIn("INVERSION_SYMMETRY_ONLY T", text)
            with self.assertRaisesRegex(ValueError, "equal weights"):
                build(st, {"kmesh": "0 0 0 1\n0.25 0 0 2", "k_reduction": "Crystal symmetry"})

    def test_improper_rotation(self):
        # Direct evaluation is independent of the quadrature used to form D.
        xyz = np.random.default_rng(42).normal(size=(37, 3))
        q, _ = np.linalg.qr([[1.0, 2.0, 3.0], [1.0, 4.0, 5.0], [2.0, 1.0, 0.0]])
        q[:, 0] *= -np.linalg.det(q)
        for l in range(5):
            d = angular_matrix(l, tuple(q.flat))
            terms = _angular_terms(BasisShell(0, l, np.ones(1), np.ones(1)))
            y = np.stack([_evaluate_terms(t, *xyz.T) for t in terms], axis=1)
            ref = np.stack([_evaluate_terms(t, *(xyz @ q).T) for t in terms], axis=1)
            np.testing.assert_allclose(y @ d, ref, atol=1.0e-11)

    def test_screw_and_reversal(self):
        # A twofold screw exchanges the centres and takes the second one
        # through a cell face. The half translation cannot be discarded.
        k = np.array([0.17, 0.23, 0.31])
        other = np.array([-0.17, -0.23, 0.31])
        rows = [(k, 0, 0, 1), (other, 0, 0, 7), (-k, 0, 0, -1), (-other, 0, 0, -7)]
        red = Reduction(1, True, rows, {7: np.array([1, 0])}, 3e-6)
        c = np.array([[[[0.25 + 0.3j, 0.32 - 0.1j]]]])
        shell = {"l": 0, "pure": True, "exponents": [1.0], "coefficients": [1.0]}
        args = [
            red,
            None,
            np.diag([3.0, 4.0, 5.0]),
            [[0.3, 0.8, 0.0], [2.7, 3.2, 2.5]],
            [1, 1],
            [shell | {"center": i} for i in range(2)],
            k[None, :],
            np.ones(1),
            c,
            np.zeros((1, 1, 1)),
            np.ones((1, 1, 1)),
        ]
        _, weights, images, *_ = expand(*args)
        np.testing.assert_allclose(weights, 0.25)
        np.testing.assert_allclose(images[2:], images[:2].conj(), atol=1e-12)
        ratio = images[1, 0, 0, 0] / images[1, 0, 0, 1]
        np.testing.assert_allclose(
            ratio, (c[0, 0, 0, 1] / c[0, 0, 0, 0]) * np.exp(-2j * np.pi * k[2])
        )
        rows[1] = ([0.2, 0.3, 0.4], 0, 0, 7)
        with self.assertRaisesRegex(ValueError, "No valid"):
            expand(*args)

    def test_moving_crystal(self):
        with QVFReader(EXAMPLES / "silicon-symmetry-md.qvf") as r:
            section = r.get_section("trajectory")
            tracker = Tracker(Request(field="mo", track=True, orbital=2, kpoint=5))
            for i, n in enumerate((3, 4, 4)):
                wf = resolve(r, section, i)
                kp = r._read_json_member(wf.id, "kpoints")
                self.assertEqual(kp["x_reconstruction"]["irreducible"], n)
                self.assertEqual(len(kp["kpoints"]), 8)
                tracker.advance(r, wf, i)
                self.assertGreater(tracker.assignment.score[1], 0.99)

    def test_cubic_density(self):
        with QVFReader(EXAMPLES / "silicon-symmetry.qvf") as r:
            self.assertEqual(
                r._read_json_member("wf", "kpoints")["x_reconstruction"]["irreducible"], 1
            )
            sid = next(s.id for s in r.sections if s.kind == "volume.density")
            ref = r.read_binary_member(sid, "data")
            _, rho, nel = evaluate(r, r.get_section("wf"), Request(grid=len(ref) + 1))
            self.assertAlmostEqual(nel, 32, delta=1e-4)
            self.assertLess(np.linalg.norm(rho[:-1, :-1, :-1] - ref) / np.linalg.norm(ref), 1e-5)


class TrackingTests(unittest.TestCase):
    def test_moving_basis(self):
        shell = BasisShell(0, 0, np.array([0.8]), np.ones(1))
        a = Basis([shell], np.zeros((1, 3)), None, np.zeros(3))
        b = Basis([shell], np.array([[0.4, 0.8, -0.4]]), None, np.zeros(3))
        self.assertAlmostEqual(cross_overlap(a, b)[0, 0], np.exp(-0.4 * 0.96))
        a.lattice = np.diag([3.2, 4.2, 5.1])
        b.lattice = np.array([[3.5, 0, 0], [0.1, 4.2, 0], [0, 0, 5.1]])
        a.k = np.array([0.1, 0.2, 0.3])
        b.k = np.array([0.25, 0.25, 0.25])
        np.testing.assert_allclose(cross_overlap(a, b), cross_overlap(b, a).T.conj(), atol=1.0e-10)

    def test_unitary_gauge(self):
        rng = np.random.default_rng(95)
        u, _ = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
        rotated = assign(u, np.ones(3), np.ones(3), 1.0e-6)
        np.testing.assert_allclose(rotated.transform @ u.T, np.eye(3), atol=1.0e-13)
        self.assertFalse(rotated.uncertain.any())
        split = assign(u, np.arange(3), np.ones(3), 1.0e-6)
        self.assertEqual(np.count_nonzero(split.transform), 3)
        blocked = assign(u, np.ones(3), np.arange(3), 1.0e-6)
        self.assertEqual(np.count_nonzero(blocked.transform), 3)
        self.assertTrue(assign(u * 0.3, np.ones(3), np.ones(3), 1e-6).uncertain.all())

    def test_real_crossing(self):
        with TemporaryDirectory() as work:
            folder = Path(work) / "fields"
            export(
                EXAMPLES / "h4-crossing.qvf",
                folder,
                Request("mo", 10, orbital=2, component="real", track=True),
            )
            with (folder / "tracking.csv").open() as f:
                rows = [row for row in csv.DictReader(f) if row["track"] == "2"]
            self.assertEqual([int(row["band"]) for row in rows], [2] * 4 + [3] * 5)
            self.assertGreater(min(float(row["overlap"]) for row in rows), 0.9998)
            self.assertEqual(len(list(folder.glob("*.cube"))), 9)

    def test_bloch_path(self):
        req = Request("mo", 10, orbital=3, track=True, path=(5, 6, 7))
        tracker = Tracker(req)
        with QVFReader(EXAMPLES / "silicon-kpath.qvf") as r:
            for i, k in enumerate(req.path):
                step = tracker.advance(r, r.get_section("wf"), i)
                self.assertEqual(step.kpoint, k)
                self.assertGreater(tracker.assignment.score[2], 0.97)
                if i == 1:
                    self.assertGreater(
                        np.count_nonzero(abs(tracker.assignment.transform[2]) > 1e-6), 1
                    )
