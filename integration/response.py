"""Match a CP2K TDDFPT root and reconstruct its unrelaxed density from native NTO grids."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from local_portable import run_cp2k
from vibeviewer.qvf import QVFReader
from water_case import water

from vibe_cp2k.core import Atom, Structure
from vibe_cp2k.generator import build
from vibe_cp2k.observables import read


def main():
    with TemporaryDirectory() as work:
        d = Path(work)
        st = Structure([Atom(a.symbol, a.position + 4) for a in water().atoms])
        (d / "calculation.inp").write_text(
            build(
                st,
                {
                    "run": "ENERGY",
                    "box": "8 8 8",
                    "cutoff": 170,
                    "tddft": "On",
                    "nstates": 2,
                    "nto_states": "1",
                },
            )
        )
        run_cp2k(d, 1, 1)
        with QVFReader(d / "calculation.qvf") as reader:
            first, second = read(reader)["excitations"]
            assert "nto_pairs" not in second
            load = reader.read_volume_data
            ground = load("field_electron_density_electron_density_1_0")
            pairs = first["nto_pairs"]
            assert pairs and abs(sum(p["weight"] for p in pairs) - 1.0) < 5.0e-5
            difference = sum(
                p["weight"] * (load(p["particle"]) ** 2 - load(p["hole"]) ** 2) for p in pairs
            )
            np.testing.assert_allclose(load(first["difference_density"]), difference, atol=1.0e-12)
            np.testing.assert_allclose(
                load(first["unrelaxed_density"]), ground + difference, atol=1.0e-12
            )
            assert abs(first["integrated_difference_e"]) < 0.01
            print(
                "NTO pairs",
                len(pairs),
                "density difference integral",
                first["integrated_difference_e"],
            )


if __name__ == "__main__":
    main()
