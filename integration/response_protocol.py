"""Short CP2K integration checks for a native response build or the 1.5 patch."""

import argparse
import json
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from vibe_cp2k import dfet_gradient, editor, response_io
from vibe_cp2k.core import Atom, Structure
from vibe_cp2k.embedding import result
from vibe_cp2k.generator import build
from vibe_cp2k.queue_adapter import collect
from vibe_cp2k.runtime import Plan


def run(protocol, work):
    status = response_io.capabilities()
    for feature in ("ao", "dfet", "bse"):
        assert status[feature]["protocol"] == protocol, status
    panel = editor.request({"action": "start"})
    assert set(panel["response"]) == {"ao", "dfet", "bse"}
    if protocol == "native":
        keys = {v["name"] for v in editor.children("FORCE_EVAL/DFT/AO_RESPONSE")}
        assert {"TASK", "FIELD_FILE_NAME", "GRID_FILE_NAME"} <= keys, keys
    plan = Plan(1, 1)
    hydrogen = Structure([Atom("H", np.array([0.0, 0.0, h])) for h in (0.0, 0.8)])
    opts = {"box": "6 6 6", "wavefunction": "Off", "run": "ENERGY", "cutoff": 200}
    for name, method in (
        (
            "fci",
            {
                "active": "PySCF FCI",
                "as_gradient": "On",
                "electronic": "GAPW",
                "as_electrons": 2,
                "as_indices": "1 2",
                "as_steps": 30,
            },
        ),
        (
            "bse",
            {
                "correlation": "G0W0",
                "bse": "Singlet",
                "bse_vectors": "On",
                "bse_count": 3,
                "bse_solver": "TDA",
                "boundary": "NONE",
                "scf": "Diagonalization",
            },
        ),
    ):
        folder = work / name
        folder.mkdir()
        with chdir(folder):
            text = build(hydrogen, opts | method)
            Path("calculation.inp").write_text(text)
            plan.launch("calculation.inp", "calculation.out", convert=False, replace_process=False)
            collect(Path("calculation.inp"), Path("calculation.out"))
            if name == "fci":
                assert Path("embedded.qvf").is_file()
                assert json.loads(Path("solver.json").read_text())["response_protocol"] == protocol
                gradient = np.asarray(result(folder)["gradient_Ha_bohr"])
                np.testing.assert_allclose(gradient[0, 2], -0.028687205, rtol=0, atol=2e-6)
                print("FCI", protocol, gradient[0, 2], flush=True)
            else:
                assert ("PRINT_SIGNED_VECTORS T" in text) == (protocol == "native")
                with np.load("exciton.npz", allow_pickle=False) as archive:
                    x = archive["bse"].reshape(3, -1)
                    np.testing.assert_allclose(x @ x.T, np.eye(3), atol=2e-6)
                    print("BSE", protocol, archive["energies"], flush=True)
    geometry = Structure(
        [
            Atom("H", np.array(x))
            for x in [[2.0, 2.0, 1.5], [2.0, 2.0, 2.3], [2.0, 4.0, 1.3], [2.1, 4.0, 2.1]]
        ]
    )
    settings = {
        "method": "EMBED",
        "run": "ENERGY",
        "embed_indices": "[[1,2],[3,4]]",
        "embed_high": '{"xc":"BLYP"}',
        "embed_settings": json.dumps(
            {
                "basis": "SZV-MOLOPT-GTH",
                "basis_file": "BASIS_MOLOPT",
                "scf": "Diagonalization",
                "cutoff": 180,
                "rel_cutoff": 55,
            }
        ),
        "box": "7 7 7",
    }
    cfg = {"embedding_modes": "0 1 0 1\n0 0 1 0", "embedding_penalty": 0.25}
    report = dfet_gradient.run(geometry, settings, cfg, work, plan, 0, 1)
    assert report["response_protocol"] == protocol
    value = report["gradient_Ha_bohr"][-1][2]
    np.testing.assert_allclose(value, 0.124451343, rtol=0, atol=3e-6)
    print("DFET", protocol, value, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", choices=["native", "legacy"])
    args = parser.parse_args()
    with TemporaryDirectory() as work:
        run(args.protocol, Path(work).resolve())
