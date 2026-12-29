"""Replay selected ionic snapshots with SIRIUS and stream one electronic frame at a time."""

import json
import zipfile
from contextlib import chdir
from pathlib import Path

import numpy as np

from .core import Atom, Structure
from .generator import build, indices


def combine(paths, steps, target, times=None):
    from vibeviewer.qvf import QVFReader
    from vibeviewer.qvf_writer import QVFArchiveBuilder

    from .archive import validate_archive
    from .plane_waves import available

    if len(steps) < 2 or len(steps) != len(paths) or len(set(steps)) != len(steps):
        raise ValueError("Select at least two distinct frames")
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    root = QVFArchiveBuilder()
    links = []
    coords = []
    cells = []
    part = target.with_suffix(".partial.qvf")
    with zipfile.ZipFile(part, "x", compression=zipfile.ZIP_DEFLATED) as z:
        extras = []
        for i, (path, step) in enumerate(zip(paths, steps, strict=True)):
            with QVFReader(path) as r:
                if not available(r, r.get_section("bands")):
                    raise ValueError(f"No plane waves for frame {step}")
                st = r.read_structure()
                names = [a.symbol for a in st.atoms]
                if not i:
                    symbols = names
                    root.add_json(
                        "structure",
                        "structure",
                        "structure",
                        r.read_json_member("structure", "structure"),
                    )
                elif names != symbols:
                    raise ValueError("Inconsistent atom order")
                coords.append([a.position for a in st.atoms])
                cells.append(st.lattice_vectors)
                suffix = f"_{step}"
                ref = "geometry" + suffix
                b = QVFArchiveBuilder()
                links.append({"step": step, "structure": ref, "wavefunction": "bands" + suffix})
                for sec in r.manifest_json()["sections"]:
                    old = sec["id"]
                    if old not in (
                        "structure",
                        "pw",
                        "bands",
                        "rho",
                        "mx",
                        "my",
                        "mz",
                        "dos_total",
                        "cp2k_results",
                    ):
                        continue
                    new = ref if old == "structure" else old + suffix
                    extra = {k: v for k, v in sec.items() if k not in ("id", "kind", "members")}
                    if old != "structure":
                        extra["structure_ref"] = ref
                    extra["x_trajectory_frame"] = i
                    if old == "bands":
                        extra["x_pw_suffix"] = suffix
                    for key, m in sec["members"].items():
                        if "shape" in m:
                            val = r.read_binary_member(old, key)
                            b.add_binary(
                                new, sec["kind"], key, val, str(val.dtype), section_extra=extra
                            )
                        else:
                            val = r.read_json_member(old, key)
                            if isinstance(val, dict) and val.get("structure_ref") == "structure":
                                val["structure_ref"] = ref
                            b.add_json(new, sec["kind"], key, val, section_extra=extra)
                extras.extend(b.manifest["sections"])
                for key, data in b.members():
                    z.writestr(key, data)
        t = "trajectory"
        root.add_json(
            t,
            t,
            "metadata",
            {"symbols": symbols, "n_frames": len(steps), "pbc": [True] * 3, "kind": "md"},
            section_extra={
                "label": "SIRIUS · electronic trajectory",
                "structure_ref": "structure",
                "x_wavefunction_frames": links,
                "x_cp2k_steps": steps,
                "x_cp2k_run_type": "MD",
            },
        )
        root.add_binary(t, t, "coords", np.array(coords))
        root.add_binary(t, t, "lattice", np.array(cells))
        if times is not None:
            root.add_binary(t, t, "times", np.array(times))
        root.set_root("viewer_defaults", {"auto_open": [t]})
        root.set_root("extensions", {"x_cp2k": {"version": "1.0", "critical": False}})
        manifest = root.manifest
        manifest["sections"].extend(extras)
        for key, data in root.members():
            z.writestr(key, data)
        z.writestr(
            "manifest.json", json.dumps(manifest, allow_nan=False), compress_type=zipfile.ZIP_STORED
        )
    validate_archive(part)
    target.hardlink_to(part)
    part.unlink()
    return target


def replay(trajectory, dest, plan, settings, frames=None, charge=0, mult=1):
    from .mdsource import source

    dest = Path(dest).absolute()
    dest.mkdir()
    paths = []
    steps = []
    times = []
    with source(Path(trajectory).absolute()) as src:
        chosen = set(indices(frames, src.n)) if frames else None
        if (len(chosen) if chosen else src.n) < 2:
            raise ValueError("Choose at least two snapshots")
        keys = ["coords"] + [k for k in ("times", "lattice") if k in src.members]
        opts = settings | {
            "method": "SIRIUS",
            "run": "ENERGY",
            "boundary": "XYZ",
            "sirius_results": "Plane waves and FFT grids",
            "pw_symmetry": "Full grid",
        }
        if "lattice" in keys:
            opts["box"] = ""
        for step, b in enumerate(src.batches(keys, 0, src.n, 1), 1):
            if chosen and step not in chosen:
                continue
            st = Structure(
                [Atom(str(a), x) for a, x in zip(src.symbols, b["coords"][0], strict=True)],
                (True,) * 3,
                b["lattice"][0] if "lattice" in b else None,
            )
            text = build(st, opts, charge, mult, ranks=plan.ranks)
            folder = dest / f"frame-{step}"
            folder.mkdir()
            with chdir(folder):
                Path("calculation.inp").write_text(text)
                plan.launch("calculation.inp", "calculation.out")
            paths.append(folder / "calculation.qvf")
            steps.append(step)
            if "times" in b:
                times.append(float(b["times"][0]))
    return combine(paths, steps, dest / "trajectory.qvf", times or None)


def fermi_levels(path):
    from .pw_spectra import EV

    pending = False
    with path.open(errors="replace") as stream:
        for line in stream:
            if line.startswith("[find] converged after "):
                if pending:
                    raise ValueError("Missing SIRIUS Fermi level")
                pending = True
            elif pending and line.startswith("[find] Efermi"):
                pending = False
                yield float(line.split()[-1]) * EV
    if pending:
        raise ValueError("Incomplete SIRIUS SCF summary")


def direct(log, project):
    """Match one converged SIRIUS callback to each printed MD step."""
    import tempfile

    from vibeviewer.qvf_writer import QVFArchiveBuilder, structure_payload

    from .core import SYMBOL_TO_Z
    from .observables import attach as report
    from .plane_waves import attach
    from .pw_fields import read, volumes
    from .pw_spectra import EV
    from .xmol import _xyz_frames, cells

    folder = log.parent
    target = log.with_suffix(".qvf")
    if target.exists():
        return target
    xyz = _xyz_frames(folder / f"{project}-pos-1.xyz")
    lattice = cells(folder / f"{project}-1.cell")
    paths, steps, times = [], [], []
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        for i, (snapshot, cell, fermi) in enumerate(
            zip(xyz, lattice, fermi_levels(folder / "sirius.txt"), strict=True)
        ):
            step, time, energy, symbols, coords, _ = snapshot
            if (
                step != cell[0]
                or time is None
                or abs(time - cell[1]) > 5.0e-4
                or (steps and step != steps[-1] + 1)
                or not np.isfinite(fermi)
            ):
                raise ValueError("Expected synchronous SIRIUS positions and cells at every MD step")
            work = Path(tmp) / str(i)
            work.mkdir()
            for suffix in ["fields", "pw"]:
                path = folder / f"sirius-{i:08d}.{suffix}"
                if path.is_symlink() or not path.is_file():
                    raise ValueError(
                        "Missing MD frame. Update the SIRIUS adapter and print every step."
                    )
                (work / f"sirius.{suffix}").hardlink_to(path)
            full = read(work)
            _, k, e, f, grids = full
            nel = float(k[:, 3] @ f.sum(axis=1))
            b = QVFArchiveBuilder()
            atoms = [
                {"symbol": s, "atomic_number": SYMBOL_TO_Z[s], "position": r.tolist()}
                for s, r in zip(symbols, coords, strict=True)
            ]
            b.add_json(
                "structure",
                "structure",
                "structure",
                structure_payload(atoms, [True] * 3, cell[2].tolist()),
            )
            b.add_json(
                "bands",
                "bands",
                "kpath",
                {
                    "kpoints": k[:, :3].tolist(),
                    "n_spin": 1,
                    "n_kpoints": len(k),
                    "n_bands": e.shape[1],
                    "spinor": len(grids) > 1,
                    "fermi": fermi,
                },
                section_extra={"structure_ref": "structure", "label": "SIRIUS · SCF mesh"},
            )
            b.add_binary("bands", "bands", "eigenvalues", e[None] * EV, "float64")
            b.add_binary("bands", "bands", "occupations", f[None], "float64")
            report(
                b,
                {
                    "method": "SIRIUS",
                    "step": step,
                    "time_fs": time,
                    "total_Ha": energy,
                    "fermi_eV": fermi,
                    "fft_integrals": volumes(b, grids, nel),
                    **attach(b, work, full),
                },
            )
            path = work / "snapshot.qvf"
            b.write(path)
            steps.append(step)
            times.append(time)
            paths.append(path)
        if any(len(list(folder.glob(f"sirius-*.{key}"))) != len(steps) for key in ["fields", "pw"]):
            raise ValueError("SIRIUS frame count differs from MD output")
        return combine(paths, steps, target, times)
