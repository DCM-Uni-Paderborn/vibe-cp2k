"""Exercise the portable QVF conversion and compare with independent CP2K density cubes."""

import re
import subprocess
import sys
import tempfile
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from vibeviewer.qvf import QVFReader
from water_case import water

from vibe_cp2k.archive import validate_archive
from vibe_cp2k.core import Structure
from vibe_cp2k.evaluate import Request, evaluate, resolve
from vibe_cp2k.generator import build
from vibe_cp2k.volumes import cube_values


def check_ao(reader, sid):
    meta = reader.read_json_member(sid, "mo_metadata")
    key = meta["x_density_matrix"]["section"]
    raw = reader.read_binary_member(key, "x_ao_density")
    dm = raw[..., 0] + 1j * raw[..., 1]
    if reader.get_section(sid).kind == "wavefunction.bloch":
        wf = reader.read_wavefunction_bloch(sid)
        c = wf.coefficients
        occ = wf.occupations
        expected = np.einsum("ksmi,ksm,ksmj->ksij", c, occ, c.conj())
    else:
        wf = reader.read_wavefunction_gto(sid)
        if wf.spin == "restricted":
            pairs = [(wf.mo_coefficients, wf.occupations)]
        else:
            pairs = [
                (wf.mo_coefficients_alpha, wf.alpha_occupations),
                (wf.mo_coefficients_beta, wf.beta_occupations),
            ]
        expected = np.array([[(v.T * f) @ v for v, f in pairs]])
    np.testing.assert_allclose(dm, expected, rtol=1.0e-10, atol=1.0e-10)
    np.testing.assert_allclose(dm, dm.swapaxes(-1, -2).conj(), atol=1.0e-12)


CLI = Path(sys.executable).with_name("vibe-cp2k")


def run_cp2k(folder, ranks, threads):
    """Check that the requested parallel layout reached CP2K."""
    subprocess.run([CLI, "--check", "-i", "calculation.inp"], cwd=folder, check=True, timeout=90)
    try:
        subprocess.run(
            [CLI, "--mpi", str(ranks), "--omp", str(threads)],
            cwd=folder,
            check=True,
            timeout=300,
        )
    except subprocess.SubprocessError:
        output = folder / "calculation.out"
        if output.exists():
            print(output.read_text(errors="replace")[-2000:])
        raise
    log = (folder / "calculation.out").read_text()
    for label, count in [
        ("Total number of message passing processes", ranks),
        ("Number of threads for this process", threads),
    ]:
        match = re.search(rf"GLOBAL\| {label}\s+(\d+)", log)
        assert match and int(match[1]) == count, (label, count)
    assert "PROGRAM ENDED AT" in log and "SCF run converged" in log
    assert "SCF run NOT converged" not in log
    print(f"CP2K confirmed {ranks} MPI ranks and {threads} threads per rank")
    return log


def orbital_density(reader, section, grid):
    """Public Viewer 4.1.8 evaluates individual Bloch sums normalized over the BvK cell."""
    data = reader.read_wavefunction_bloch(section.id)
    np.testing.assert_array_equal(data.mesh, [2, 1, 1])
    np.testing.assert_allclose(data.weights, [0.5, 0.5])
    assert data.n_spin == 1
    rho = np.zeros((grid,) * 3)
    for k, spin, band in np.argwhere(data.occupations > 0):
        req = Request(field="mo", kpoint=k + 1, orbital=band + 1, component="magnitude", grid=grid)
        _, amplitude, _ = evaluate(reader, section, req)
        rho += data.weights[k] * data.occupations[k, spin, band] * amplitude**2
    return rho * np.prod(data.mesh)


def check_frame(reader, trajectory, index, wf, rho):
    """Check both the field and the editor on a paused frame with Viewer v1."""
    from vibeviewer.engine_plugins import FieldRequest, panels, sample

    field = sample("CP2K", reader, trajectory, FieldRequest("density", frame=index, grid=len(rho)))
    assert field.source == wf.id
    np.testing.assert_allclose(field.values, rho, rtol=2e-6, atol=1e-8)
    state = SimpleNamespace(
        selected_section=trajectory.id,
        trajectory_frame=index,
        calc_charge=0,
        calc_multiplicity=1,
        frozen_atoms=(),
        cp2k_mpi=2,
    )
    viewer = SimpleNamespace(reader=reader, server=SimpleNamespace(state=state))
    bundle = panels()["CP2K"].prepare(viewer)
    block = bundle.files[bundle.primary].split("&COORD", 1)[1].split("&END", 1)[0].strip()
    xyz = np.array([line.split()[1:] for line in block.splitlines()], float)
    np.testing.assert_allclose(
        xyz, reader.read_trajectory(trajectory.id).coords[index], atol=1e-7, rtol=0
    )
    print("Viewer verified trajectory geometry and density for", wf.id)


def check(folder, *, threads=2, individual_orbitals=False):
    atoms = water().atoms
    for atom in atoms:
        atom.position[:] += [2.4, 1.9, 1.8]
    st = Structure(atoms, (True,) * 3, np.eye(3) * 4.7)
    settings = {
        "run": "MD",
        "ensemble": "NVE",
        "steps": 2,
        "dt": 0.4,
        "kmesh": "2 1 1",
        "cutoff": 190,
        "md_wavefunction": "Occupied",
        "wf_writer": "Portable + density matrix",
    }
    inp = build(st, settings, ranks=2).replace(
        "&MO_KP ON",
        "&E_DENSITY_CUBE ON\n STRIDE 2 2 2\n &EACH\n MD 1\n &END EACH\n &END E_DENSITY_CUBE\n &MO_KP ON",
    )
    (folder / "calculation.inp").write_text(inp)
    run_cp2k(folder, 2, threads)
    out = folder / "calculation-pos-1.qvf"
    assert out.exists() and not list(folder.glob("calculation-orbitals-*.qvf"))
    validate_archive(out)
    with QVFReader(out) as reader:
        tr = reader.get_section("trajectory")
        for i in range(3):
            wf = resolve(reader, tr, i)
            check_ao(reader, wf.id)
            with (folder / f"calculation-ELECTRON_DENSITY-1_{i}.cube").open() as f:
                next(f)
                next(f)
                atoms = int(next(f).split()[0])
                shape = tuple(int(next(f).split()[0]) for _ in range(3))
                for _ in range(atoms):
                    next(f)
                ref = np.fromstring(cube_values(f.read()), sep=" ").reshape(shape)
            if individual_orbitals:
                rho = orbital_density(reader, wf, shape[0] + 1)
            else:
                _, rho, _ = evaluate(reader, wf, Request(grid=shape[0] + 1))
            relative = np.linalg.norm(rho[:-1, :-1, :-1] - ref) / np.linalg.norm(ref)
            print("step", i, "relative density error", relative)
            assert relative < 3.0e-5
            if find_spec("vibeviewer.engine_plugins") is not None:
                check_frame(reader, tr, i, wf, rho)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        check(Path(work))
