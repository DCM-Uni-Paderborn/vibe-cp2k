"""Magnetic double groups, noncollinear inputs and SOC QVF regressions."""

import os
import unittest
from pathlib import Path

import numpy as np
import spglib
from numpy.testing import assert_allclose
from vibeviewer.app.helpers import _build_section_list
from vibeviewer.qvf import QVFReader
from vibeviewer.renderers.bloch import orbital_rows

from vibe_cp2k.core import Atom, Structure
from vibe_cp2k.evaluate import Request, evaluate, resolve
from vibe_cp2k.generator import build
from vibe_cp2k.magnetism import T, action, components, lift, magnetic_group, rotation
from vibe_cp2k.runtime import check_text
from vibe_cp2k.tracking import Tracker

EXAMPLES = (
    Path(os.environ.get("VIBE_CP2K_PROJECT", Path(__file__).resolve().parents[2]))
    / "examples/vibyverse"
)


def moment(psi):
    v = components(*psi)
    return np.array([v[c] for c in ("mx", "my", "mz")])


class Spinors(unittest.TestCase):
    def test_double_cover(self):
        assert_allclose(rotation([0, 2, 1], 360), -np.eye(2), atol=1e-14)
        assert_allclose(rotation([1, 0, 0], 720), np.eye(2), atol=1e-14)
        assert_allclose(T @ T.conj(), -np.eye(2))
        assert_allclose(lift(-np.eye(3), False), np.eye(2))
        with self.assertRaises(ValueError):
            rotation([0, 0, 0], 90)

    def test_all_magnetic_groups(self):
        # Construct an invariant metric for each conventional setting. Test
        # every distinct point action including antiunitary partners.
        psi = np.array([0.5 - 0.2j, 0.3 + 0.8j])
        m = moment(psi)
        tested = set()
        for uni in range(1, 1652):
            sym = spglib.get_magnetic_symmetry_from_database(uni)
            rs = sym["rotations"]
            metric = np.mean(rs.transpose(0, 2, 1) @ np.diag([8.0, 9.0, 10.0]) @ rs, axis=0)
            cell = np.linalg.cholesky(metric)
            cart = cell.T @ rs @ np.linalg.inv(cell.T)
            for q, rev in zip(cart, sym["time_reversals"], strict=True):
                key = tuple(q.round(10).flat) + (int(rev),)
                if key in tested:
                    continue
                tested.add(key)
                u = lift(q, rev)
                assert_allclose(u @ u.conj().T, np.eye(2), atol=1e-12)
                assert_allclose(
                    moment(u @ (psi.conj() if rev else psi)),
                    (-1 if rev else 1) * np.linalg.det(q) * q @ m,
                    atol=1e-10,
                )
        self.assertGreater(len(tested), 80)

    def test_antiferromagnetic_translation(self):
        cell = np.diag([4.0, 3.0, 5.0])
        frac = np.array([[0, 0, 0], [0.5, 0, 0]])
        af = magnetic_group(cell, frac, [1, 1], [[0, 0, 1], [0, 0, -1]])
        self.assertEqual(af.kind, 4)
        op, rev = next(
            (o, t) for o, t in af.operations if t and np.array_equal(o.rotation, np.eye(3))
        )
        k = np.array([0.25, 0.0, 0.0])
        row = np.array([[1.0, 2j], [2.0, -3.0]], complex)
        shells = [
            {"center": i, "l": 0, "pure": True, "exponents": [1.0], "coefficients": [1.0]}
            for i in range(2)
        ]
        q, rot = action(row, op, rev, k, shells)
        assert_allclose(q, -k)
        _, again = action(rot, op, rev, q, shells)
        assert_allclose(again, -np.exp(-2j * np.pi * k[0]) * row, atol=1e-12)
        with self.assertRaises(ValueError):
            magnetic_group(cell, frac, [1, 1], [[1, 2, 3]])

    def test_pw_scf(self):
        fe = Structure(
            [Atom("Fe", np.array(v)) for v in ([0.0, 0.0, 0.0], [1.43] * 3)],
            (True,) * 3,
            np.eye(3) * 2.86,
        )
        options = {
            "method": "SIRIUS",
            "sirius_spin": "Noncollinear",
            "site_moments": "1 1 0\n0 0 -2",
            "pw_symmetry": "Magnetic symmetry",
        }
        inp = build(fe, options)
        self.assertIn("USE_SYMMETRY T", inp)
        self.assertIn("NUM_MAG_DIMS 3", inp)
        self.assertEqual(inp.count("SITE_MOMENT "), 2)
        check_text(inp)
        with self.assertRaises(ValueError):
            build(fe, {**options, "site_moments": "1 1 0"})

    def test_soc_builder(self):
        with QVFReader(EXAMPLES / "hi-spinor.qvf") as r:
            st = r.read_structure()
            opts = {
                "soc": "Self-consistent",
                "kmesh": "2 1 1",
                "k_reduction": "Time reversal",
                "wavefunction": "Occupied",
                "basis_by_element": '{"I":"SZV-MOLOPT-SR-GTH","H":"DZVP-MOLOPT-SR-GTH"}',
            }
            inp = build(st, opts)
            for keyword in [
                "&MO_KP ON",
                "SYMMETRY F",
                "FULL_GRID F",
                "GTH_SOC_POTENTIALS",
                "ADDED_MOS -1",
            ]:
                self.assertIn(keyword, inp)
            from vibe_cp2k.schema import MO_KP_SPINORS, catalog

            self.assertNotIn("&SOC_SPINORS", inp)
            self.assertEqual("SPINORS T" in inp, MO_KP_SPINORS in catalog()["paths"])
            check_text(inp)
            cubes = build(st, {**opts, "spinor_cubes": "HOMO + LUMO"})
            self.assertIn("&MO_CUBES", cubes)
            check_text(cubes)
            for override in (
                {"spin": "UKS"},
                {"k_reduction": "Crystal symmetry"},
                {"scf": "OT"},
            ):
                with self.assertRaises(ValueError):
                    build(st, {**opts, **override})

    def test_spinor_fields_and_rows(self):
        with QVFReader(EXAMPLES / "hi-spinor.qvf") as r:
            wf = r.get_section("wf")
            data = r.read_wavefunction_bloch(wf.id)
            self.assertEqual(data.spinors.coefficients.shape, (2, 18, 2, 9))
            self.assertEqual(len(orbital_rows(data)), 54)
            self.assertEqual(len([s for s in r.sections if s.kind.startswith("volume.")]), 8)
            from vibeviewer.units import HARTREE_TO_EV

            bands = r.read_bands("spinor_bands")
            assert_allclose(bands.eigenvalues[0], data.spinors.energies * HARTREE_TO_EV)
            self.assertTrue(r._read_json_member("spinor_bands", "kpath")["spinor"])
            self.assertFalse(any(row.get("id") == "wf_spinors" for row in _build_section_list(r)))

            def sample(key, k=1, angle=0):
                return evaluate(
                    r,
                    wf,
                    Request(
                        "spinor",
                        11,
                        kpoint=k,
                        orbital=8,
                        component=key,
                        axis=(0, 0, 1),
                        angle=angle,
                    ),
                )[1]

            n, x, y, z = (sample(key) for key in ("density", "mx", "my", "mz"))
            assert_allclose(n**2, x**2 + y**2 + z**2, atol=2e-14)
            assert_allclose(sample("my", angle=90), x, atol=2e-14)
            assert_allclose(sample("up-real", angle=360), -sample("up-real"), atol=2e-14)
            assert_allclose(sample("density", 2), n, atol=2e-8)
            assert_allclose(sample("my", 2), -y, atol=2e-8)
            with self.assertRaises(ValueError):
                evaluate(r, wf, Request("elf", 10))

    def test_spinor_md(self):
        with QVFReader(EXAMPLES / "hi-spinor-md.qvf") as r:
            traj = r.get_section("trajectory")
            req = Request("spinor", 10, orbital=8, component="density", track=True)
            tracker = Tracker(req)
            for i in range(3):
                wf = resolve(r, traj, i)
                data = r.read_wavefunction_bloch(wf.id)
                self.assertEqual(len(data.kpoints), 2)
                c = data.spinors.coefficients
                assert_allclose(c[1], T @ c[0].conj(), atol=1e-10)
                row = tracker.advance(r, wf, i)
                self.assertEqual(row.coefficients.shape, (2, 9))
                if i == 0:
                    from tempfile import TemporaryDirectory

                    with TemporaryDirectory() as work:
                        csv = Path(work) / "tracking.csv"
                        tracker.save(csv, i)
                        self.assertEqual(csv.read_text().splitlines()[1].split(",")[5], "spinor")
                self.assertGreater(np.max(evaluate(r, wf, req, row)[1]), 0)

    def test_bad_expansion(self):
        from tempfile import TemporaryDirectory

        from vibe_cp2k.spinor import expansion

        with TemporaryDirectory() as work:
            p = Path(work) / "test.sokp"
            args = (p, np.array([[0, 0, 0, 1.0]]), np.array([[[-1.0]]]), 2)
            with self.assertRaisesRegex(ValueError, "matching"):
                expansion(*args)
            text = "# CP2K_SOC_MO 1 1 1\nK 1 0 0 0 1\n-1\nB 1 -1 1\n1 0 0 0\nB 2 -1 1\n0 0 1 0\n# END\n"
            p.write_text(text)
            self.assertEqual(expansion(*args)[0].shape, (1, 2, 2, 1))
            for bad in (
                text.replace("0 0 1 0", "1 0 0 0"),
                text.replace("\n-1\n", "\n0\n"),
                text[:-6],
            ):
                p.write_text(bad)
                with self.assertRaises(ValueError):
                    expansion(*args)

    def test_native_capabilities(self):
        from vibe_cp2k.runtime import capabilities

        info = capabilities()
        self.assertTrue(
            all(
                info[key]
                for key in ("quickstep_soc", "spinor_export", "openmp", "sirius", "site_moments")
            )
        )
        for name in ("iron-noncollinear", "hydrogen-magnetic", "hi-spinor", "hi-spinor-md"):
            check_text((EXAMPLES / (name + ".inp")).read_text())
