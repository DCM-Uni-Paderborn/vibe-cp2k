"""Analytic reference Hamiltonians for magnetic operations and band transport."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from vibe_cp2k.magnetism import action, components, lift, magnetic_group
from vibe_cp2k.tracking import assign

PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


class PhysicalLimits(unittest.TestCase):
    def test_soc_p_shell_multiplets(self):
        # Cartesian l=1 generators in the p_x,p_y,p_z basis, hbar=1.
        angular = np.array([1j * np.cross(np.eye(3), axis) for axis in np.eye(3)])
        h = sum(np.kron(l, s) / 2 for l, s in zip(angular, PAULI, strict=True))
        assert_allclose(np.linalg.eigvalsh(h), [-1, -1, 0.5, 0.5, 0.5, 0.5], atol=2e-14)
        # Proper and improper rotations, with and without time reversal.
        from scipy.spatial.transform import Rotation

        for sign in (-1, 1):
            r = sign * Rotation.from_rotvec([0.31, -0.27, 0.69]).as_matrix()
            for reverse in (False, True):
                u = np.kron(r, lift(r, reverse))
                assert_allclose(u @ (h.conj() if reverse else h) @ u.conj().T, h, atol=2.0e-14)

    def test_noncollinear_order_covariance(self):
        frac = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
        moments = np.array([[1.0, 1.0, 1.0], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]]) / np.sqrt(3)
        group = magnetic_group(np.eye(3) * 4.0, frac, [1] * 4, moments)
        shells = [
            {"center": i, "l": 0, "pure": True, "exponents": [1.0], "coefficients": [1.0]}
            for i in range(4)
        ]
        # Occupy the lower level of each local exchange Hamiltonian -m·sigma.
        spinors = np.stack(
            [np.linalg.eigh(-np.einsum("i,ijk->jk", m, PAULI))[1][:, 0] for m in moments], axis=1
        )
        self.assertEqual({rev for op, rev in group.operations}, {False, True})
        for op, rev in group.operations:
            _, out = action(spinors, op, rev, np.array([0.173, 0.093, -0.117]), shells)
            fields = components(*out)
            m = np.column_stack([fields[key] for key in ("mx", "my", "mz")])
            assert_allclose(fields["density"], 1.0, atol=1.0e-13)
            assert_allclose(m, moments, atol=1.0e-13)
            assert_allclose(np.sum(m, axis=0), 0.0, atol=1.0e-13)

    def test_avoided_and_protected_crossings(self):
        # H(x)=x sigma_z + gap sigma_x. Compare transported eigenvectors
        # with the independent Hellmann–Feynman derivative dE/dx.
        rng = np.random.default_rng(59)
        for gap in (0.0, 0.08):
            previous = None
            for x in np.linspace(-1, 1, 201):
                e, vec = np.linalg.eigh(x * PAULI[2] + gap * PAULI[0])
                v = vec.T * np.exp(1j * rng.uniform(-np.pi, np.pi, (2, 1)))
                if previous is not None:
                    if x == 0 and gap == 0:
                        v = np.array([[1, 1j], [1j, 1]]) @ v / np.sqrt(2)
                    plan = assign(previous.conj() @ v.T, e, np.ones(2), 1.0e-9)
                    self.assertFalse(plan.uncertain.any())
                    v = plan.transform @ v
                    overlaps = np.diag(previous.conj() @ v.T)
                    assert_allclose(overlaps.imag, 0.0, atol=1.0e-13)
                    self.assertGreater(min(overlaps.real), 0.99)
                response = np.vdot(v[0], PAULI[2] @ v[0])
                assert_allclose(response, 1.0 if gap == 0 else -x / np.hypot(x, gap), atol=1e-12)
                previous = v
