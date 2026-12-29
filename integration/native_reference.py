"""Optional comparison of independent CP2K wavefunction exports on the same binary."""

import argparse
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from vibeviewer.qvf import QVFReader
from water_case import water

from vibe_cp2k import api
from vibe_cp2k.archive import validate_archive
from vibe_cp2k.evaluate import Request, evaluate
from vibe_cp2k.queue_adapter import collect
from vibe_cp2k.runtime import DATA, ENGINE


def run(root, structure, options, mode):
    folder = root / mode
    folder.mkdir()
    deck = api.build(structure, options | {"wf_writer": mode, "wf_density": "On"})
    assert ("&QVF ON" in deck) == (mode == "Native")
    inp, log = folder / "calculation.inp", folder / "calculation.out"
    inp.write_text(deck)
    api.preflight(folder)
    subprocess.run(
        [ENGINE, "-i", inp.name, "-o", log.name],
        cwd=folder,
        env=dict(
            os.environ, CP2K_DATA_DIR=str(DATA), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
        ),
        timeout=240,
        check=True,
    )
    collect(inp, log)
    path = folder / ("calculation-pos-1.qvf" if options.get("run") == "MD" else "calculation.qvf")
    assert not validate_archive(path)
    return path


def single(path, soc):
    with QVFReader(path) as reader:
        assert reader.has_section("wf_density")
        result = {"energy": reader.manifest_json()["energies"]["total"]["value"]}
        if soc:
            assert reader.has_section("wf_spinors")
            result["bands"] = reader.read_bands("spinor_bands").eigenvalues
            assert result["bands"].shape[1] == 2
            fields = ("density", "mz")
        else:
            result["forces"] = -reader.read_forces("forces").gradient
            fields = ("mo", "density", "elf")
        for field in fields:
            data = evaluate(
                reader,
                reader.get_section("wf"),
                Request(field=field, orbital=2, grid=14 if soc else 18),
            )[1]
            result[field] = data**2 if field == "mo" else data
        return result


def compare(structure, options, *, soc=False):
    with TemporaryDirectory() as work:
        pair = [
            single(run(Path(work), structure, options, mode), soc)
            for mode in ("Native", "Portable")
        ]
        for name, value in pair[0].items():
            limit = {"energy": 1e-8, "forces": 1e-6}.get(name, 1e-5)
            assert np.isfinite(value).all()
            other = pair[1][name]
            np.testing.assert_allclose(value, other, rtol=0, atol=limit, err_msg=name)
            print(name, "max absolute difference", np.max(np.abs(value - other)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--soc", action="store_true", help="Include the HI spinor case")
    args = parser.parse_args()
    caps = api.capabilities()
    if not caps["native_qvf"] or (args.soc and not caps["mo_kp_spinors"]):
        parser.error("Select a CP2K build with QVF and, for --soc, MO_KP SPINORS")
    compare(water(), {"run": "ENERGY_FORCE", "wavefunction": "Occupied + 3 virtual", "cutoff": 140})
    with TemporaryDirectory() as work:
        for mode in ("Native", "Portable"):
            path = run(
                Path(work),
                water(),
                {
                    "run": "MD",
                    "cutoff": 140,
                    "steps": 4,
                    "md_stride": 2,
                    "md_wavefunction": "Occupied",
                },
                mode,
            )
            assert api.read_results(path, "trajectory / energy (Ha)")["x"] == [0, 2, 4]
            with QVFReader(path) as reader:
                states = [s for s in reader.sections if s.kind == "wavefunction.gto"]
                assert (
                    len(states) == 3
                    and len({reader.named_structure_ref(s.id) for s in states}) == 3
                )
                print(mode, "three electronic frames")
    if args.soc:
        hi = api.Structure(
            [api.Atom("I", np.zeros(3)), api.Atom("H", np.array([0.0, 0.0, 1.61]))],
            (True,) * 3,
            np.array([[4.5, 0.0, 0.0], [-2.25, 3.897114317, 0.0], [0.0, 0.0, 5.0]]),
        )
        compare(
            hi,
            {
                "soc": "Self-consistent",
                "kmesh": "2 1 1",
                "cutoff": 250,
                "wavefunction": "Occupied",
                "wf_spinors": "On",
                "basis_by_element": '{"I":"SZV-MOLOPT-SR-GTH","H":"DZVP-MOLOPT-SR-GTH"}',
            },
            soc=True,
        )


if __name__ == "__main__":
    main()
