"""Cross-check path integral bead files against CP2K's centroid and gyration."""

import re
import tempfile
from pathlib import Path

import numpy as np
from vibeviewer.qvf import QVFReader

from .archive import validate_archive
from .observables import attach
from .trajectory import _xyz_frames, import_positions
from .volumes import builder_for


def aligned(path, steps, columns):
    v = np.loadtxt(path, ndmin=2)
    if (
        v.shape != (len(steps), columns)
        or not np.isfinite(v).all()
        or not np.array_equal(v[:, 0], steps)
    ):
        raise ValueError(f"{path.name} differs from the saved PINT steps")
    return v


def polymer(log, project, body):
    folder = log.parent
    block = re.search(r"(?ims)^\s*&PINT\b(.*?)^\s*&END\b", body)
    beads = re.search(r"(?im)^\s*P\s+(\d+)\b", block[1]) if block else None
    if not beads:
        return []
    published = []
    n = int(beads[1])
    for xyz in folder.glob(project + "-centroid-pos-*.xyz"):
        match = re.fullmatch(re.escape(project) + r"-centroid-pos-(\d+)\.xyz", xyz.name)
        if not match or xyz.is_symlink():
            continue
        run = match[1]
        candidates = list(folder.glob(f"{project}-pos-*-{run}.xyz"))
        if n > len(candidates):
            raise ValueError("Incomplete PINT bead set")
        bead_files = [folder / f"{project}-pos-{b + 1}-{run}.xyz" for b in range(n)]
        if not n or not all(p.is_file() and not p.is_symlink() for p in bead_files):
            raise ValueError("Incomplete PINT bead set")
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            work = Path(tmp)
            from .dynamics import image

            history = folder / f"{project}-{run}.cell"
            if (
                history.is_file()
                and not history.is_symlink()
                and not xyz.with_name(f"{project}-centroid-{run}.cell").exists()
            ):
                import shutil

                shutil.copyfile(xyz, work / xyz.name)
                shutil.copyfile(history, work / f"{project}-centroid-{run}.cell")
                import_positions(log, work / xyz.name, work / "base.qvf")
            else:
                import_positions(log, xyz, work / "base.qvf")
            with QVFReader(work / "base.qvf") as reader:
                base = reader.read_json_member("structure", "structure")
                meta = reader.read_json_member("trajectory", "metadata")
                symbols = meta["symbols"]
                na = len(symbols)
                coords = np.memmap(
                    work / "beads.bin",
                    mode="w+",
                    dtype="float64",
                    shape=(meta["n_frames"], n, na, 3),
                )
                steps = []
                radii = []
                cell = np.asarray(base.get("lattice_vectors")) if any(base["pbc"]) else None
                varying = (
                    reader.read_binary_member("trajectory", "lattice")
                    if "lattice" in reader.get_section("trajectory").members
                    else None
                )
                modes = []
                streams = map(_xyz_frames, [xyz, *bead_files])
                for i, (center, *group) in enumerate(zip(*streams, strict=True)):
                    step, _, _, names, origin, _ = center
                    if (
                        names != symbols
                        or any(
                            row[0] != step or row[1] != center[1] or row[3] != names
                            for row in group
                        )
                        or (steps and step <= steps[-1])
                    ):
                        raise ValueError("PINT step or atom order mismatch")
                    delta = np.stack([r[4] for r in group]) - origin
                    if cell is not None:
                        delta = image(
                            delta,
                            varying[i] if varying is not None else cell,
                            np.array(base["pbc"], bool),
                        )
                    if np.max(abs(delta.mean(axis=0))) > 1e-6:
                        raise ValueError(f"PINT centroid differs from bead average at step {step}")
                    powers = (np.abs(np.fft.rfft(delta, axis=0) / n) ** 2).sum(axis=-1)
                    powers[1 : (n + 1) // 2] *= 2
                    if not np.allclose(
                        powers.sum(axis=0),
                        np.mean((delta**2).sum(axis=-1), axis=0),
                        rtol=1.0e-10,
                        atol=1.0e-14,
                    ):
                        raise ValueError("PINT normal modes do not recover the variance")
                    modes.append(np.sqrt(powers.mean(axis=1)))
                    coords[i] = origin + delta
                    radii.append(np.sqrt(np.mean(np.sum(delta**2, axis=-1), axis=0)))
                    steps.append(step)
                gyr = folder / f"{project}-centroid-gyr-{run}.dat"
                if gyr.is_file() and not gyr.is_symlink():
                    ref = np.loadtxt(gyr, ndmin=2)
                    if ref.shape != np.shape(radii) or not np.allclose(
                        ref, radii, atol=1e-6, rtol=0
                    ):
                        raise ValueError("Beads disagree with CP2K gyration radii")
                report = {
                    "method": "PINT",
                    "beads": n,
                    "step": steps,
                    "gyration_A": np.asarray(radii).tolist(),
                }
                for key, labels in (
                    (
                        "energy",
                        "kinetic_Ha virial_kinetic_Ha temperature_K potential_Ha conserved_Ha cpu_s",
                    ),
                    ("action", "link_action_au potential_action_au"),
                ):
                    path = folder / f"{project}-{key}-{run}.dat"
                    if path.is_file() and not path.is_symlink():
                        fields = labels.split()
                        matrix = aligned(path, steps, len(fields) + 2)
                        for j, label in enumerate(["time_fs", *fields], 1):
                            v = matrix[:, j].tolist()
                            if label in report and v != report[label]:
                                raise ValueError("PINT time axes disagree")
                            report[label] = v
                for j, series in enumerate(np.array(modes).T):
                    if j:
                        report[f"mode_{j}_rms_A"] = series.tolist()
                if "virial_kinetic_Ha" in report and "potential_Ha" in report:
                    report["virial_total_Ha"] = (
                        np.asarray(report["virial_kinetic_Ha"]) + report["potential_Ha"]
                    ).tolist()
                for rings in (False, True):
                    dest = (
                        xyz.with_suffix(".qvf")
                        if not rings
                        else folder / f"{project}-rings-{run}.qvf"
                    )
                    if dest.exists() or dest.is_symlink():
                        continue
                    builder = builder_for(reader)
                    m = dict(meta)
                    if rings:
                        # Display replicas in bead order. Edges connect copies of the same nucleus.
                        atoms = [
                            dict(a, position=coords[-1, b, k].tolist())
                            for b in range(n)
                            for k, a in enumerate(base["atoms"])
                        ]
                        builder.add_json(
                            "structure", "structure", "structure", dict(base, atoms=atoms)
                        )
                        pairs = [
                            {"i": b * na + k, "j": ((b + 1) % n) * na + k, "order": 1}
                            for b in range(n if n > 2 else n - 1)
                            for k in range(na)
                        ]
                        builder.add_json("structure", "structure", "bonds", {"pairs": pairs})
                        m["symbols"] = symbols * n
                        builder.add_binary(
                            "trajectory",
                            "trajectory",
                            "coords",
                            coords.reshape(len(steps), na * n, 3),
                            "float64",
                        )
                    label = "Ring polymers · replica links" if rings else "PINT centroid"
                    builder.add_json(
                        "trajectory",
                        "trajectory",
                        "metadata",
                        m,
                        section_extra={
                            "label": label,
                            "structure_ref": "structure",
                            "x_cp2k_steps": steps,
                        },
                    )
                    if "time_fs" in report:
                        builder.add_binary(
                            "trajectory",
                            "trajectory",
                            "times",
                            np.asarray(report["time_fs"]),
                            "float64",
                        )
                    attach(builder, dict(report, representation="rings" if rings else "centroid"))
                    builder.set_root("viewer_defaults", {"auto_open": ["trajectory"]})
                    out = work / dest.name
                    builder.write(out)
                    validate_archive(out)
                    dest.hardlink_to(out)
                    if not rings:
                        published.append(dest)
    return published
