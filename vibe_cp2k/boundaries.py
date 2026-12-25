"""Boundary conditions shared by the input writer and the orbital reader."""

import numpy as np


def check_kpoints(pbc, *, mesh=None, points=None):
    """Fractional components along open directions cannot encode a Bloch phase."""
    free = ~np.asarray(pbc, bool)
    if mesh is not None and np.any(np.asarray(mesh)[free] != 1):
        raise ValueError("Use one mesh point along each nonperiodic axis")
    if points is not None:
        k = np.asarray(points, float)
        if not np.isfinite(k).all() or np.any(abs(k[:, free]) > 1e-10):
            raise ValueError("Use zero fractional k along each nonperiodic axis")
