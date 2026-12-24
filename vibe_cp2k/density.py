"""Unweighted reference AO density matrices for portable wavefunctions."""

import numpy as np


def add_density(builder, sid, meta, channels):
    """Build D_ij(k,s) = sum_m f_m C_mi conj(C_mj), in the exported AO gauge.

    channels[k][s] contains (MO-by-AO coefficients, occupations). UKS
    channels can have different orbital counts. Never include k weights here.
    """
    na = meta["n_ao"]
    shape = (len(channels), len(channels[0]), na, na)
    dm = np.empty(shape, dtype=np.complex128)
    for k, point in enumerate(channels):
        if len(point) != shape[1]:
            raise ValueError("Inconsistent spin channels in AO density")
        for spin, (c, occ) in enumerate(point):
            if c.shape != (len(occ), na) or not np.isfinite(occ).all() or np.any(occ < 0):
                raise ValueError("Invalid AO coefficients or occupations")
            dm[k, spin] = (c.T * occ) @ c.conj()
            if not np.isfinite(dm[k, spin]).all():
                raise ValueError("Non-finite AO density")
    target = sid + "_density"
    meta["x_density_matrix"] = {
        "section": target,
        "role": "x_ao_density",
        "weighted": False,
        "scalar_reference": True,
    }
    builder.set_root(
        "extensions",
        {
            **builder.manifest.get("extensions", {}),
            "x_vibyverse": {"version": "1.0", "critical": False},
        },
    )
    builder.add_binary(
        target,
        "x_vibyverse.density_matrix",
        "x_ao_density",
        dm.view(np.float64).reshape(*shape, 2),
        "float64",
        section_extra={"x_parent": sid},
    )
