"""Small end-to-end CP2K runs and Viewer reads. Output goes to a new directory."""

import subprocess
import sys
from pathlib import Path

import numpy as np
from local_matrix import a, h2o, lj, structure, w
from vibeviewer.qvf import QVFReader
from vibeviewer.renderers.derivatives import pressure_gpa

from vibe_cp2k.archive import validate_archive
from vibe_cp2k.generator import build
from vibe_cp2k.runtime import SUITE, preflight


def run(root, case, st, **opts):
    folder = root / case
    folder.mkdir(parents=True)
    (folder / "calculation.inp").write_text(
        build(st, {"cutoff": 160, "run": "ENERGY_FORCE"} | opts)
    )
    preflight(folder)
    subprocess.run(
        [SUITE / "bin/vibe-cp2k", "--omp", "2", "-i", "calculation.inp", "-o", "calculation.out"],
        cwd=folder,
        check=True,
    )
    subprocess.run(
        [SUITE / "libexec/cp2k-results"], cwd=folder, check=True, stdout=subprocess.DEVNULL
    )
    for archive in folder.glob("*.qvf"):
        validate_archive(archive)
        with QVFReader(archive) as reader:
            print(case, archive.name, [(s.id, s.kind) for s in reader.sections], flush=True)
    # MD produces one trajectory archive per position stream.
    if opts.get("run") == "MD":
        (trajectory,) = folder.glob("calculation-pos-*.qvf")
        return QVFReader(trajectory)
    return QVFReader(folder / "calculation.qvf")


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    with run(
        root,
        "periodic",
        structure("OHH", h2o + 3, 7),
        stress="ANALYTICAL",
        band_path="Gamma 0 0 0\nX 0.5 0 0\nM 0.5 0.5 0",
        band_steps=3,
        band_virtual=2,
    ) as r:
        import re

        log = (root / "periodic/calculation.out").read_text()
        trace = float(re.search(r"STRESS\| 1/3 Trace\s+(\S+)", log)[1])
        np.testing.assert_allclose(pressure_gpa(r.read_forces("forces")), trace * 1e-4, rtol=1e-6)
        assert r.read_bands("bands").eigenvalues.shape == (1, 7, 6)
    with run(root, "orbitals", w, orbital_cubes="HOMO + LUMO", properties="PDOS") as r:
        assert len([s for s in r.sections if s.kind == "volume.orbital"]) == 2
        assert any(s.kind == "dos.total" for s in r.sections)
    with run(root, "infrared", w, run="VIBRATIONAL_ANALYSIS", infrared="On", electronic="PM6") as r:
        assert len(r.read_vibrations("modes").frequencies) == 3
        assert np.all(r.read_spectra("ir").intensities > 0)
    with run(root, "argon", a, run="MD", ensemble="NPT_I", steps=2, **lj) as r:
        assert len(r.read_trajectory("trajectory").coords) == 3
