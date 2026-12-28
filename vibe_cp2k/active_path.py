"""Molecular active spaces along ordered geometries, using cross-geometry AO overlaps."""

import json
from contextlib import chdir
from pathlib import Path

import numpy as np
from vibeviewer.qvf import QVFReader
from vibeviewer.qvf_writer import QVFArchiveBuilder

from .archive import validate_archive
from .core import Atom, Structure
from .evaluate import frames, resolve
from .overlap import Basis, cross_overlap


def channels(wf):
    if wf.spin == "restricted":
        yield wf.mo_coefficients, wf.occupations, wf.energies
    elif wf.spin == "unrestricted":
        for name in ("alpha", "beta"):
            yield (
                getattr(wf, "mo_coefficients_" + name),
                getattr(wf, name + "_occupations"),
                getattr(wf, name + "_energies"),
            )
    else:
        raise ValueError("Choose restricted or unrestricted molecular orbitals")


def _seed(text, counts, sizes):
    if text:
        if not isinstance(text, str):
            raise ValueError("Specify initial indices as text")
        ids = [
            np.array([int(v) for v in group.replace(",", " ").split()], int) - 1
            for group in text.split("|")
        ]
        if len(ids) == 1 and len(counts) == 2:
            ids *= 2
    else:
        # Keep the singly occupied levels and one orbital on either side, if present.
        start = max(0, min(counts) - 1)
        end = min(min(sizes), max(counts) + 1)
        ids = [np.arange(start, end)] * len(counts)
    if (
        len(ids) != len(counts)
        or len({len(v) for v in ids}) != 1
        or any(
            not len(v) or len(set(v)) != len(v) or v.min() < 0 or v.max() >= n
            for v, n in zip(ids, sizes, strict=True)
        )
    ):
        raise ValueError(
            "Provide unique initial MO indices in each spin channel, including virtual orbitals"
        )
    return ids


def _match(overlap, occupied, taken, minimum):
    """Select the canonical projector with maximum trace overlap at fixed filling."""
    score = np.sum(abs(overlap) ** 2, axis=0)
    selected = []
    for group, n in ((occupied, taken), (~occupied, len(overlap) - taken)):
        choices = np.flatnonzero(group)
        order = choices[np.argsort(-score[choices], kind="stable")]
        if len(order) < n:
            raise ValueError("Too few candidate orbitals at this step")
        if 0 < n < len(order) and score[order[n - 1]] - score[order[n]] < 0.05:
            raise ValueError(
                "Ambiguous active-space boundary. Include the competing orbitals or refine the path"
            )
        selected.extend(order[:n])
    ids = np.sort(selected)
    singular = np.linalg.svd(overlap[:, ids], compute_uv=False)
    if not np.isfinite(singular).all() or singular.max() > 1.002 or singular.min() < minimum:
        raise ValueError(
            f"Unreliable active subspace (minimum overlap {singular.min():.5g}). Refine the path"
        )
    return ids, float(singular.min())


class ActivePath:
    def __init__(self, indices=None, minimum=0.7):
        if not 0 < minimum <= 1:
            raise ValueError("Choose a minimum overlap in (0,1]")
        self.minimum = minimum
        self.initial = indices
        self.previous = None
        self.rows = []

    def advance(self, reader, sid):
        if reader.has_edit_overlay or reader.get_section(sid).kind != "wavefunction.gto":
            raise ValueError("Choose unedited molecular Gaussian orbitals")
        wf = reader.read_wavefunction_gto(sid)
        st = reader.read_structure(wf.structure_ref)
        if any(st.pbc) or wf.orbital_kind != "canonical":
            raise ValueError("Active-space tracking requires canonical molecular orbitals")
        basis = Basis.from_structure(wf.shells, st, np.zeros(3))
        data = list(channels(wf))
        cap = 2 // len(data)
        counts = []
        for c, occ, energy in data:
            if (
                occ is None
                or energy is None
                or not np.isfinite(energy).all()
                or not np.isfinite(c).all()
                or not np.isfinite(occ).all()
                or np.any(np.minimum(abs(occ), abs(occ - cap)) > 1.0e-6)
            ):
                raise ValueError("Expected integer occupations and finite canonical orbitals")
            counts.append(int(np.count_nonzero(np.asarray(occ) > 0.5)))
        signature = ([a.symbol for a in st.atoms], counts)
        if self.previous is None:
            seed = _seed(self.initial, counts, [len(c) for c, _, _ in data])
        else:
            if self.signature != signature:
                raise ValueError("Atom order or reference spin populations changed along the path")
            metric = cross_overlap(self.basis, basis)
        selected = []
        scores = []
        indices = []
        taken = []
        for i, (c, f, e) in enumerate(data):
            occupied = np.asarray(f) > 0.5
            if self.previous is None:
                ids = seed[i]
                score = 1.0
            else:
                ids, score = _match(
                    self.previous[i].conj() @ metric @ c.T, occupied, self.taken[i], self.minimum
                )
            e = np.asarray(e)
            other = np.setdiff1d(np.arange(len(e)), ids)
            if np.any(abs(e[ids, None] - e[other]) < 1.0e-6):
                raise ValueError(
                    "An active boundary splits degenerate MOs. Include the complete manifold"
                )
            selected.append(c[ids].copy())
            taken.append(int(occupied[ids].sum()))
            indices.append((ids + 1).tolist())
            scores.append(score)
        nel = sum(taken) * cap
        n = len(selected[0])
        if not 0 < nel < 2 * n or len(set(np.subtract(counts, taken))) != 1:
            raise ValueError(
                "Leave a paired inactive space and include occupied and empty spin orbitals"
            )
        self.previous, self.taken, self.basis, self.signature = selected, taken, basis, signature
        row = {
            "frame": len(self.rows),
            "as_indices": " | ".join(" ".join(map(str, v)) for v in indices),
            "as_electrons": nel,
            "as_selection": "Manual",
            "active_orbitals": n,
            "minimum_overlap": min(scores),
            "spin_overlaps": scores,
        }
        self.rows.append(row)
        return row

    def extend(self, reader):
        series = [s for s in reader.sections if frames(s)]
        if len(series) == 1:
            for i in range(len(frames(series[0]))):
                self.advance(reader, resolve(reader, series[0], i).id)
        elif not series and reader.has_section("wf"):
            self.advance(reader, "wf")
        else:
            raise ValueError("Select one electronic trajectory or molecular calculation")

    def verify(self, reader):
        """Check the actual embedded space, allowing rotations within the selected span."""
        wf = reader.read_wavefunction_gto("wf")
        st = reader.read_structure(wf.structure_ref)
        basis = Basis.from_structure(wf.shells, st, np.zeros(3))
        metric = cross_overlap(self.basis, basis)
        m = reader.read_json_member("wf", "mo_metadata")
        scores = []
        for prev, (coeff, _, _) in zip(self.previous, channels(wf), strict=True):
            current = coeff[m["x_inactive_orbitals"] :]
            if len(current) != len(prev):
                raise ValueError("Embedded space has a different size")
            scores.extend(np.linalg.svd(prev.conj() @ metric @ current.T, compute_uv=False))
        if not np.allclose(scores, 1, rtol=0, atol=2e-3):
            raise ValueError("CP2K embedded different orbitals from the selected reference")
        self.rows[-1]["embedded_overlap"] = float(min(scores))


def track_files(paths, indices=None, minimum=0.7):
    path = ActivePath(indices, minimum)
    for source in paths:
        with QVFReader(source) as reader:
            path.extend(reader)
    return path.rows


def _geometries(source):
    with Path(source).open() as f:
        for line in f:
            if not line.strip():
                continue
            n = int(line)
            comment = f.readline()
            if n < 1 or "Lattice=" in comment or "pbc=" in comment:
                raise ValueError("Use plain molecular XYZ frames with coordinates in angstrom")
            atoms = []
            for _ in range(n):
                el, x, y, z = f.readline().split()
                atoms.append(Atom(el, np.array([x, y, z], float)))
            yield Structure(atoms)


def solve_path(source, folder, settings, charge, mult, plan, indices=None, minimum=0.7):
    """Run isolated single points. Retain the last checked frame if continuation fails."""
    import fcntl
    import os

    from .checkpoint import digest, save
    from .runtime import ENGINE

    source, folder = Path(source).absolute(), Path(folder).absolute()
    identity = {
        "format": 1,
        "xyz": digest(source),
        "settings": settings,
        "charge": charge,
        "multiplicity": mult,
        "indices": indices,
        "minimum": minimum,
        "engine": digest(ENGINE),
    }
    manifest = folder / "path.json"
    if folder.is_symlink():
        raise ValueError("Use a regular path directory")
    if not folder.exists():
        folder.mkdir()
        save(manifest, identity)
    if (
        manifest.is_symlink()
        or not manifest.is_file()
        or json.loads(manifest.read_text()) != identity
    ):
        raise ValueError(
            "Active path input, settings, solver or executable changed. Choose a new directory."
        )
    fd = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _solve(source, folder, settings, charge, mult, plan, indices, minimum, identity)
    finally:
        os.close(fd)


def _solve(source, folder, settings, charge, mult, plan, indices, minimum, identity):
    from uuid import uuid4

    from .checkpoint import digest, save
    from .generator import build, options
    from .observables import read
    from .provenance import inventory
    from .runtime import preflight

    config = options(settings)
    if (
        config.as_selection != "Manual"
        or config.active == "Off"
        or config.run != "ENERGY"
        or config.method != "Quickstep"
    ):
        raise ValueError("Choose a manual molecular active-space ENERGY configuration")
    if (
        config.electronic not in ("GPW", "GAPW")
        or config.tddft != "Off"
        or config.kmesh
        or config.boundary not in ("NONE", "Structure")
    ):
        raise ValueError("Use GPW or GAPW without periodicity or TDDFPT for a molecular path")
    plan.validate()
    path = ActivePath(indices or settings.get("as_indices"), minimum)
    if not settings.get("box"):
        # A fixed box preserves the relative coordinates of the molecular frames.
        low, high = np.full(3, np.inf), np.full(3, -np.inf)
        for st in _geometries(source):
            pos = np.array([a.position for a in st.atoms])
            low = np.minimum(low, pos.min(axis=0))
            high = np.maximum(high, pos.max(axis=0))
        if not np.isfinite(low).all() or not np.isfinite(high).all():
            raise ValueError("Empty or invalid XYZ path")
        length = float(np.ceil(max(high - low) + 10))
        settings = dict(settings, box=" ".join([str(length)] * 3))
        offset = (length - low - high) / 2
    else:
        offset = np.zeros(3)
    settings = dict(settings, wavefunction="All available")
    incomplete = False
    for i, st in enumerate(_geometries(source)):
        st = Structure([Atom(a.symbol, a.position + offset) for a in st.atoms])
        step = folder / f"step-{i:04d}"
        marker = step / "verified.json"
        if step.is_symlink() or marker.is_symlink():
            raise ValueError("Invalid active path checkpoint")
        reuse = marker.is_file()
        files = (
            "reference/calculation.inp",
            "reference/calculation.qvf",
            "calculation.inp",
            "embedded.qvf",
            "selection.json",
        )
        if reuse:
            if (
                incomplete
                or (step / "reference").is_symlink()
                or any((step / f).is_symlink() or not (step / f).is_file() for f in files)
            ):
                raise ValueError(f"Incomplete or noncontiguous active path checkpoint at {i}")
            prior = json.loads(marker.read_text())
            if prior.get("files") != {f: digest(step / f) for f in files} or prior.get(
                "input"
            ) != inventory(step / "calculation.inp"):
                raise ValueError(f"Active path checkpoint changed at {i}")
        else:
            incomplete = True
            if step.exists():
                step.rename(folder / f"attempt-{i:04d}-{uuid4().hex}")
            step.mkdir()
        for reference in (True, False):
            job = step / "reference" if reference else step
            if reference and not reuse:
                job.mkdir()
            inp = build(st, settings, charge, mult, ranks=plan.ranks, hf_reference=reference)
            if reuse:
                if (job / "calculation.inp").read_text() != inp:
                    raise ValueError(f"Regenerated active input differs at frame {i}")
            else:
                (job / "calculation.inp").write_text(inp)
                preflight(job)
                with chdir(job):
                    plan.launch("calculation.inp", "calculation.out")
            if reference:
                with QVFReader(job / "calculation.qvf") as reader:
                    row = path.advance(reader, "wf")
                if (
                    i == 0
                    and "as_electrons" in settings
                    and settings["as_electrons"] != row["as_electrons"]
                ):
                    raise ValueError(
                        "Initial active electron count differs from the selected orbitals"
                    )
                settings.update(
                    {key: row[key] for key in ("as_selection", "as_indices", "as_electrons")}
                )
            else:
                with QVFReader(job / "embedded.qvf") as reader:
                    path.verify(reader)
                    result = read(reader)
                    row["energy_Ha"] = result["energy"]
                    row["spin2"] = result["spin2"]
                    for key in (
                        "max_pair_entropy_nats",
                        "occupations",
                        "nonidempotency",
                        "effective_unpaired_electrons",
                        "natural_fractionality",
                        "pair_entropy_nats",
                        "occupation_covariance",
                        "most_entangled_pair_1based",
                    ):
                        if key in result:
                            row[key] = result[key]
                if reuse:
                    if json.loads((step / "selection.json").read_text()) != json.loads(
                        json.dumps(row, allow_nan=False)
                    ):
                        raise ValueError(f"Active space selection differs at frame {i}")
                else:
                    save(step / "selection.json", row)
                    save(
                        marker,
                        {
                            "files": {f: digest(step / f) for f in files},
                            "input": inventory(step / "calculation.inp"),
                        },
                    )
    if not path.rows:
        raise ValueError("Empty XYZ path")
    if digest(source) != identity["xyz"]:
        raise ValueError("XYZ changed during the calculation")
    dest = folder / "active.qvf"
    final = folder / "completed.json"
    if final.exists():
        if (
            incomplete
            or final.is_symlink()
            or dest.is_symlink()
            or digest(dest) != json.loads(final.read_text())["sha256"]
        ):
            raise ValueError("Changed active path result")
        return dest
    save(folder / "tracking.json", path.rows)
    if dest.exists():
        dest.rename(folder / f"unfinished-{uuid4().hex}.qvf")
    _archive(folder, path.rows)
    save(final, {"sha256": digest(dest)})
    return dest


def _archive(folder, rows):
    """Link the independently checked natural orbitals to their own geometries."""
    from .observables import attach

    b = QVFArchiveBuilder(program="CP2K", calculation="Active space")
    links = []
    coords = []
    for i, row in enumerate(rows):
        ref, sid = f"geometry_{i}", f"wf_{i}"
        with QVFReader(folder / f"step-{i:04d}" / "embedded.qvf") as r:
            st = r.read_structure()
            geom = r.read_json_member("structure", "structure")
            coords.append([a.position for a in st.atoms])
            if not i:
                symbols = [a.symbol for a in st.atoms]
                b.add_json("structure", "structure", "structure", geom)
            b.add_json(ref, "structure", "structure", geom)
            kind = "wavefunction.gto"
            for role in r.get_section("wf").members:
                if role in ("basis", "mo_metadata"):
                    doc = r.read_json_member("wf", role)
                    if role == "basis":
                        doc["structure_ref"] = ref
                    b.add_json(
                        sid,
                        kind,
                        role,
                        doc,
                        section_extra={"structure_ref": ref, "x_trajectory_frame": i},
                    )
                else:
                    b.add_binary(sid, kind, role, r.read_binary_member("wf", role), "float64")
            links.append({"structure": ref, "wavefunction": sid, "step": i})
    b.add_json(
        "trajectory",
        "trajectory",
        "metadata",
        {"symbols": symbols, "n_frames": len(rows), "energies": [r["energy_Ha"] for r in rows]},
        section_extra={
            "structure_ref": "structure",
            "label": "CP2K · active space",
            "x_wavefunction_frames": links,
        },
    )
    b.add_binary("trajectory", "trajectory", "coords", np.array(coords), "float64")
    attach(
        b,
        {
            "method": "Active space",
            "step": list(range(len(rows))),
            **{
                k: [r[k] for r in rows]
                for k in rows[0]
                if k != "frame" and all(k in r for r in rows)
            },
        },
    )
    from tempfile import TemporaryDirectory

    dest = folder / "active.qvf"
    with TemporaryDirectory(dir=folder, prefix=".archive-") as work:
        temp = Path(work) / dest.name
        temp.write_bytes(b.to_bytesio().getvalue())
        validate_archive(temp)
        with QVFReader(temp) as r:
            for i in range(len(rows)):
                resolve(r, r.get_section("trajectory"), i)
        dest.hardlink_to(temp)
    return dest


def adapt(paths, width, minimum=0.7):
    """Expand a frontier window globally; never splice unlike CAS energies."""
    from scipy.constants import physical_constants

    if not np.isfinite(width) or width < 0:
        raise ValueError("Provide a nonnegative frontier padding in eV")
    margin = width / physical_constants["Hartree energy in eV"][0]
    required = []
    populations = set()
    sizes = []
    for source in paths:
        with QVFReader(source) as reader:
            series = [s for s in reader.sections if frames(s)]
            if len(series) > 1:
                raise ValueError("Choose one molecular series")
            ids = (
                [resolve(reader, series[0], i).id for i in range(len(frames(series[0])))]
                if series
                else ["wf"]
            )
            for sid in ids:
                wf = reader.read_wavefunction_gto(sid)
                if wf.spin != "restricted" or wf.energies is None or wf.occupations is None:
                    raise ValueError(
                        "Window selection needs canonical restricted orbitals with energies and occupations"
                    )
                e = np.asarray(wf.energies)
                occ = np.asarray(wf.occupations) > 0.5
                n = int(occ.sum())
                if n < 1 or n >= len(e) or not np.all(occ[:n]) or np.any(np.diff(e) < -1e-8):
                    raise ValueError("Provide energy-ordered occupied and virtual orbitals")
                populations.add(n)
                sizes.append(len(e))
                required.append(
                    set(
                        np.flatnonzero(
                            (e >= e[n - 1] - margin - 1e-6) & (e <= e[n] + margin + 1e-6)
                        )
                        + 1
                    )
                )
    if len(populations) != 1:
        raise ValueError("All frames must have the same closed-shell electron count")
    wanted = set.union(*required)
    start, end = min(wanted), max(wanted)
    while end <= min(sizes):
        initial = " ".join(map(str, range(start, end + 1)))
        try:
            rows = track_files(paths, initial, minimum)
        except ValueError as exc:
            if "Unreliable active subspace" not in str(exc) and "boundary splits" not in str(exc):
                raise
        else:
            if all(
                w.issubset(map(int, r["as_indices"].split()))
                for w, r in zip(required, rows, strict=True)
            ):
                return {"window_eV": width, "initial_indices": initial, "frames": rows}
        if start == 1 and end == min(sizes):
            break
        start = max(1, start - 1)
        end = min(end + 1, min(sizes))
    raise ValueError(
        "No common reliable active space. Refine the path or export more virtual orbitals."
    )
