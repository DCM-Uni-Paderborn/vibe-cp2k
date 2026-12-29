"""Run desktop-generated inputs, then read the archived numerical results in Viewer."""

import json
import re
import subprocess
from importlib.metadata import entry_points
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from local_portable import CLI
from vibesketcher.document import Conformer, JobSpec, Species
from vibesketcher.inputs import register, writers
from vibeviewer.input_generators import get_input_generator
from vibeviewer.input_writers import InputSettings
from vibeviewer.qvf import QVFReader
from water_case import water

from vibe_cp2k.archive import validate_archive
from vibe_cp2k.core import Atom, Structure
from vibe_cp2k.generator import build
from vibe_cp2k.observables import lines, read
from vibe_cp2k.sketch import installed_writer


def sketch(st, task, settings):
    if not any(w.name == "cp2k" for w in writers()):
        (entry,) = entry_points(group="vibesketcher.input_writers", name="cp2k")
        register(entry.load()())
    extended = "engine_settings" in JobSpec.model_fields
    molecule = Species(
        id="sample",
        conformers=[
            Conformer(
                method="input",
                symbols=[a.symbol for a in st.atoms],
                xyz_angstrom=[a.position.tolist() for a in st.atoms],
            )
        ],
    )
    if not extended:
        # The host now ships its own CP2K writer. Exercise the installed
        # extension, keeping the host's default writer untouched.
        installed = entry_points(group="vibesketcher.extensions", name="vibe-cp2k")
        from importlib.util import find_spec

        if find_spec("vibesketcher.extension_api") is not None:
            from vibesketcher.document.io import new_document

            (entry,) = installed
            extension = entry.load()
            (exporter,) = extension.exporters
            doc = new_document()
            doc.species.append(molecule)
            return exporter.export(doc, exporter.options(settings=json.dumps(settings))).decode()
        if task != "sp":
            return build(st, settings)
    kw = {"engine_settings": {"cp2k": settings}} if extended else {}
    spec = JobSpec(task=task, method="PBE", basis="DZVP-MOLOPT-SR-GTH", **kw)
    return installed_writer().write(molecule, spec).files[0].content


def run(root, name, text, output="calculation.qvf"):
    path = root / name
    path.mkdir()
    (path / "calculation.inp").write_text(text)
    subprocess.run([CLI, "--omp", "1"], cwd=path, check=True, timeout=240)
    out = path / output
    validate_archive(out)
    print(name, out.name, flush=True)
    return out


def main():
    st = water()
    with TemporaryDirectory() as work:
        root = Path(work)
        text = sketch(st, "sp", {"run": "ENERGY", "cutoff": 160})
        cutoff = float(re.search(r"(?m)^\s*CUTOFF\s+([0-9.]+)", text)[1])
        gen = get_input_generator("vibe-cp2k")
        bundle = gen.write(
            st,
            InputSettings(
                gen.program,
                task="single_point",
                method="PBE",
                basis="DZVP-MOLOPT-SR-GTH",
                cutoff=cutoff,
            ),
        )
        energies = []
        for name, inp in (("sketcher", text), ("viewer", bundle.files[bundle.primary])):
            with QVFReader(run(root, name, inp)) as r:
                assert [a.symbol for a in r.read_structure().atoms] == ["O", "H", "H"]
                energies.append(r.manifest_json()["energies"]["total"]["value"])
                assert r.read_wavefunction_gto("wf").n_ao > 0
                from vibe_cp2k.partial import point_density

                at_nuclei = point_density(r, "wf", [a.position for a in r.read_structure().atoms])
                assert np.isfinite(at_nuclei).all() and np.min(at_nuclei) > 0
                np.testing.assert_allclose(at_nuclei[1], at_nuclei[2], rtol=0.005)
        np.testing.assert_allclose(*energies, rtol=0, atol=1e-7)
        md = sketch(
            st,
            "md",
            {
                "run": "MD",
                "method": "FIST",
                "steps": 4,
                "force_history": "On",
                "vel_history": "On",
                "components": "On",
            },
        )
        with QVFReader(run(root, "fist", md, "calculation-pos-1.qvf")) as r:
            report = read(r)
            from vibe_cp2k.analysis import analyze

            assert report["step"] == list(range(5)) and len(report["all_max_Ha_per_bohr"]) == 5
            assert len(report["bond_kcal_mol"]) == 5
            assert np.shape(analyze(r, "forces")["forces_Ha_bohr"]) == (5, 3, 3)
            assert analyze(r, "transport")["velocity_source"] == "saved"
            assert "temperature K" in lines(report, 2)
        from vibe_cp2k.live import stage
        from vibe_cp2k.restarts import join

        continuation = root / "continuation"
        stage(root / "fist", continuation, 3)
        subprocess.run([CLI, "--omp", "1"], cwd=continuation, check=True, timeout=240)
        dest = root / "full.qvf"
        name = "calculation-pos-1.qvf"
        assert join([root / "fist" / name, continuation / name], dest) == 8
        from vibe_cp2k.playback import PlaybackReader

        validate_archive(dest)
        with QVFReader(dest) as r, PlaybackReader(dest, block=3) as disk:
            cached = disk.path
            validate_archive(cached)
            frame = disk.read_trajectory("trajectory").coords
            ref = r.read_trajectory("trajectory").coords
            for i in (0, 7, 4, -1, 1):
                np.testing.assert_array_equal(frame[i], ref[i])
            assert "frame 8/8" in disk.frame_label(7)
            assert read(r)["step"] == list(range(8))
            assert len(read(r)["bond_kcal_mol"]) == 8
            assert np.shape(analyze(r, "forces")["forces_Ha_bohr"]) == (8, 3, 3)
            assert len(analyze(r, "transport")["D_vacf_m2_s"]) == 8

        assert not cached.exists()
        with PlaybackReader(
            root / "fist" / "calculation-pos-1.xyz", nonperiodic=True, block=2
        ) as raw:
            np.testing.assert_allclose(raw.arrays["coords"][-1], ref[4], atol=1e-8, rtol=0)

        pint = sketch(st, "pint", {"run": "PINT", "method": "FIST", "steps": 2, "beads": 4})
        with QVFReader(run(root, "pint", pint, "calculation-rings-1.qvf")) as r:
            rings = r.read_trajectory("trajectory").coords.reshape(3, 4, 3, 3)
            assert len(r.read_json_member("structure", "bonds")["pairs"]) == 12
            with QVFReader(root / "pint/calculation-centroid-pos-1.qvf") as c:
                centroid = c.read_trajectory("trajectory").coords
                np.testing.assert_allclose(rings.mean(axis=1), centroid, atol=1e-7, rtol=0)
                assert np.shape(read(c)["gyration_A"]) == (3, 3)
        pair = Structure(
            [Atom(a.symbol, np.asarray(a.position) + [d, 0, 0]) for d in (0, 3) for a in st.atoms]
        )
        qm = sketch(
            pair,
            "energy_force",
            {
                "method": "QMMM",
                "qm_atoms": "1-3",
                "coupling": "GAUSS",
                "run": "ENERGY_FORCE",
                "cutoff": 120,
            },
        )
        with QVFReader(run(root, "qmmm", qm)) as r:
            assert read(r)["qm_atoms_1based"] == [1, 2, 3]
            assert len(r.read_json_member("structure", "structure")["regions"]) == 2
            assert read(r)["mm_rms_Ha_per_bohr"] >= 0


if __name__ == "__main__":
    main()
