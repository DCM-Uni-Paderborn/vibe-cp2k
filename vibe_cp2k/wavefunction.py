"""Translate Quickstep orbital data to the ordinary, self-contained QVF GTO model."""

import math
import re
import tempfile
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from vibeviewer.qvf import QVFReader
from vibeviewer.units import BOHR_TO_ANGSTROM

from vibe_cp2k.archive import validate_archive

from .runtime import DATA

MOLDEN = "calculation.molden"


@dataclass
class Orbitals:
    coefficients: np.ndarray
    energies: np.ndarray
    occupations: np.ndarray


def _shell(center, angular, exponents, coefficients):
    # CP2K's GCCs before primitive normalization are not unit contractions.
    # CP2K applies the contraction norm separately in the spherical transform.
    if not 0 <= angular <= 4:
        raise ValueError("This orbital exchange supports real s through g shells")
    shell = {
        "center": center,
        "l": angular,
        "pure": True,
        "exponents": exponents,
        "coefficients": coefficients,
    }
    # Overlap of normalised, concentric primitives of the same angular momentum.
    a = np.asarray(exponents, dtype=float)
    c = np.asarray(coefficients, dtype=float)
    if a.ndim != 1 or not a.size or a.shape != c.shape or not np.isfinite(a).all() or a.min() <= 0:
        raise ValueError("Invalid Gaussian exponents or coefficients")
    r = np.sqrt(np.minimum.outer(a, a) / np.maximum.outer(a, a))
    square = c @ (2 * r / (1 + r * r)) ** (angular + 1.5) @ c
    if not np.isfinite(square) or square <= 1e-14:
        raise ValueError("Invalid Gaussian contraction norm")
    norm = math.sqrt(square)
    shell["coefficients"] = [c / norm for c in coefficients]
    return shell


def _numbers(row, length):
    values = [float(x.replace("D", "E").replace("d", "e")) for x in row.split()]
    if len(values) != length or not all(map(math.isfinite, values)):
        raise ValueError("Invalid orbital data or insufficient numeric precision")
    return values


def _molden(stream, atoms, lattice, effective, nao, nspin):
    # CP2K writes no Sym header, omits near-zero coefficients and can emit
    # Cell and Pseudo. Do not relax the generic QVF Molden reader for this.
    rows = (s.strip() for s in stream if s.strip())
    if next(rows).lower() != "[molden format]":
        raise ValueError("Expected CP2K MO_MOLDEN output")
    header = next(rows).lower()
    if header.startswith("[cell]"):
        cell = np.array([_numbers(next(rows), 3) for _ in range(3)])
        if header == "[cell] au":
            cell *= BOHR_TO_ANGSTROM
        elif header != "[cell] angs":
            raise ValueError("Unknown Molden cell unit")
        if lattice is not None and not np.allclose(lattice, cell, atol=6e-4, rtol=0):
            raise ValueError("Molden cell differs from CP2K output")
        header = next(rows).lower()
    if header not in ("[atoms] au", "[atoms] angs"):
        raise ValueError("Missing Molden coordinates or units")
    factor = BOHR_TO_ANGSTROM if header.endswith(" au") else 1.0
    for i, atom in enumerate(atoms, 1):
        fields = next(rows).split()
        if (
            len(fields) != 6
            or int(fields[1]) != i
            or int(fields[2]) != atom.atomic_number
            or fields[0].title() != atom.symbol
            or not np.allclose(
                np.array(fields[3:], float) * factor, atom.position, atol=1.5e-6, rtol=0
            )
        ):
            raise ValueError(f"Molden geometry or atom order differs at atom {i}")
    header = next(rows).lower()
    if header == "[pseudo]":
        for i, z in enumerate(effective, 1):
            el, index, charge = next(rows).split()
            if int(index) != i or el.title() != atoms[i - 1].symbol or int(charge) != z:
                raise ValueError("Molden valence charges differ from CP2K output")
        header = next(rows).lower()
    if header != "[gto]":
        raise ValueError("Missing CP2K Gaussian basis")
    shells = []
    line = next(rows)
    for center in range(len(atoms)):
        if line.split() != [str(center + 1), "0"]:
            raise ValueError("Molden basis centers must follow the atom order")
        line = next(rows)
        while line.split()[0].lower() in {"s", "p", "d", "f", "g"}:
            name, n, scale = line.split()
            if float(scale) != 1 or not 1 <= int(n) <= 512:
                raise ValueError("Unsupported CP2K Gaussian contraction")
            exps, cs = zip(*[_numbers(next(rows), 2) for _ in range(int(n))], strict=True)
            shells.append(_shell(center, "spdfg".index(name.lower()), list(exps), list(cs)))
            line = next(rows)
    if [line.upper(), next(rows).upper(), next(rows).upper()] != ["[5D7F]", "[9G]", "[MO]"]:
        raise ValueError("CP2K requires GTO_KIND SPHERICAL")
    order = []
    for shell in shells:
        start = len(order)
        # Molden p functions use x,y,z. Higher shells use 0,+1,-1,+2,-2,...
        ell = shell["l"]
        magnetic = (1, -1, 0) if ell == 1 else (0, *(m for j in range(1, ell + 1) for m in (j, -j)))
        order.extend(start + ell + m for m in magnetic)
    if len(order) != nao:
        raise ValueError("Molden AO count differs from CP2K, possibly truncated high-l shells")
    channels = [[] for _ in range(nspin)]
    line = next(rows, None)
    while line is not None:
        if not line.startswith("Ene="):
            raise ValueError("Expected a CP2K orbital energy")
        energy = _numbers(line[4:], 1)[0]
        spin = next(rows).split()
        if spin not in (["Spin=", "Alpha"], ["Spin=", "Beta"]):
            raise ValueError("Missing CP2K spin channel")
        channel = int(spin[1] == "Beta")
        line = next(rows)
        if not line.startswith("Occup=") or channel >= nspin or len(channels[channel]) >= nao:
            raise ValueError("Inconsistent CP2K spin or orbital header")
        occ = _numbers(line[6:], 1)[0]
        row = np.zeros(nao)
        previous = 0
        line = next(rows, None)
        while line is not None and not line.startswith("Ene="):
            key, value = line.split()
            index = int(key)
            if not previous < index <= nao:
                raise ValueError("Invalid CP2K MO coefficient index")
            row[order[index - 1]] = float(value)
            previous = index
            line = next(rows, None)
        channels[channel].append((row, energy, occ))
    if not all(channels):
        raise ValueError("Molden lacks expected spin orbitals")
    return shells, [
        Orbitals(*(np.array(col) for col in zip(*block, strict=True))) for block in channels
    ]


def _library(path, requested):
    """Read only the atom/name combinations confirmed by the companion log."""
    result = {}
    with nullcontext(path) if hasattr(path, "read") else path.open() as stream:
        lines = (s.split("#", 1)[0].strip() for s in stream)
        rows = (s for s in lines if s)
        for line in rows:
            words = line.upper().split()
            matches = {(words[0], name) for name in words[1:] if (words[0], name) in requested}
            if not matches:
                continue
            sets = []
            for _ in range(int(next(rows))):
                _, lo, hi, n, *counts = map(int, next(rows).split())
                if (
                    not 0 <= lo <= hi <= 4
                    or len(counts) != hi - lo + 1
                    or min(counts) < 0
                    or not 1 <= n <= 512
                ):
                    raise ValueError("Unsupported CP2K basis set block")
                table = np.array([_numbers(next(rows), 1 + sum(counts)) for _ in range(n)])
                angular = [lval for lval, count in enumerate(counts, lo) for _ in range(count)]
                sets.append(
                    [
                        (a, table[:, 0].tolist(), column.tolist())
                        for a, column in zip(angular, table[:, 1:].T, strict=True)
                    ]
                )
            for key in matches:
                if key in result:
                    raise ValueError(f"Ambiguous basis {key}")
                result[key] = sets
    return result


def _restart(stream, atoms, kinds, log, nao, electrons, library):
    """CP2K qs_mo_io.write_mo_set_low, standard real Fortran sequential records."""
    names = {
        int(k): name.upper()
        for k, name in re.findall(
            r"(?ms)^\s*(\d+)\. Atomic kind:.*?^\s*Orbital Basis Set\s+(\S+)", log
        )
    }
    if library is None:
        files = re.findall(r"(?m)^\s*GLOBAL\| Basis set file name\s+([^\n]+)", log)
        if (
            len(files) != 1
            or Path(files[0]).name != files[0]
            or not files[0].startswith(("BASIS", "ALL_BASIS"))
        ):
            raise ValueError("Select the original CP2K basis file for this restart")
        library = DATA / files[0]
    keys = [(atom.symbol.upper(), names.get(k, "")) for atom, k in zip(atoms, kinds, strict=True)]
    basis = _library(library, set(keys))
    if set(keys) != basis.keys():
        raise ValueError("The CP2K orbital basis is missing from this basis file")
    sets = [basis[key] for key in keys]
    shells = [_shell(i, *sh) for i, blocks in enumerate(sets) for group in blocks for sh in group]
    if sum(2 * s["l"] + 1 for s in shells) != nao:
        raise ValueError("Restart basis dimension does not match the output")
    size = stream.seek(0, 2)
    stream.seek(0)
    marker = stream.read(4)
    endian = "<" if marker == b"\x14\0\0\0" else ">"
    stream.seek(0)

    def record(count, kind="i4"):
        dtype = np.dtype(endian + kind)
        length = count * dtype.itemsize
        tag = stream.read(4)
        if (
            len(tag) != 4
            or int.from_bytes(tag, "little" if endian == "<" else "big") != length
            or size - stream.tell() < length + 4
        ):
            raise ValueError("Inconsistent or truncated CP2K WFN record")
        values = np.frombuffer(stream.read(length), dtype)
        if stream.read(4) != tag:
            raise ValueError("WFN record end marker mismatch")
        return values

    nat, nspin, norb, nsets, ngroups = map(int, record(5))
    if (
        (nat, nspin, norb) != (len(atoms), len(electrons), nao)
        or not 1 <= nsets <= nao
        or not 1 <= ngroups <= nao
    ):
        raise ValueError("Restart dimensions differ from CP2K output")
    counts = record(nat)
    groups = record(nat * nsets).reshape(nat, nsets)
    widths = record(nat * nsets * ngroups).reshape(nat, nsets, ngroups)
    for i, blocks in enumerate(sets):
        if counts[i] != len(blocks) or len(blocks) > nsets:
            raise ValueError("WFN shell set mismatch")
        for j, group in enumerate(blocks):
            if groups[i, j] != len(group) or widths[i, j, : len(group)].tolist() != [
                2 * a + 1 for a, _, _ in group
            ]:
                raise ValueError("WFN shell order differs from CP2K basis")
    channels = []
    for total in electrons:
        nmo, _, _, nel = map(int, record(4))
        if not 0 < nmo <= nao or nel != total or size - stream.tell() < 8 * nmo * (nao + 2):
            raise ValueError("Restart orbital or electron count mismatch")
        energies, occupations = record(2 * nmo, "f8").reshape(2, nmo)
        coefficients = np.empty((nmo, nao))
        for row in coefficients:
            # CP2K spherical rows already use QVF's m=-l,...,+l convention.
            row[:] = record(nao, "f8")
        channels.append(Orbitals(coefficients, energies, occupations))
    if stream.read(1):
        raise ValueError("Extra WFN blocks, possibly complex or time-dependent orbitals")
    return shells, channels


def attach(builder, reader, log, source, library=None, *, density=False):
    """Require a single, converged Quickstep result and complete occupations."""
    structure = reader.read_structure()
    atoms = structure.atoms
    if (
        not atoms
        or reader.has_edit_overlay
        or any(s["id"] == "wf" for s in builder.manifest["sections"])
    ):
        raise ValueError("Use the original calculation with its unmodified geometry")
    info = orbital_info(log, structure)
    return add_orbitals(
        builder,
        "wf",
        reader.shown_structure_id,
        structure,
        info,
        source,
        log,
        library,
        density=density,
    )


@dataclass
class OrbitalInfo:
    method: str
    nao: int
    electrons: list[int]
    effective: list[float]
    kinds: list[int]
    nk: int
    mesh: list[int] | None
    reductions: list
    frame: int = 0
    soc: bool = False


def _kpoint_count(log):
    """CP2K 2026.2 prints the count in the table heading, newer builds on its own line."""
    counts = {
        int(value)
        for value in re.findall(
            r"(?m)^[ \t]*BRILLOUIN\| (?:Number of k-points|List of Kpoints \[2 Pi/Bohr\])"
            r"[ \t]+(\d+)[ \t]*$",
            log,
        )
    }
    if len(counts) != 1 or 0 in counts:
        raise ValueError("Missing or inconsistent initial k-point count")
    return counts.pop()


def orbital_info(log, structure, frames=0, *, orbital_free=False):
    atoms = structure.atoms
    runs = re.findall(r"GLOBAL\| Run type\s+(\S+)", log)
    optimizing = bool(frames) and runs in (["GEO_OPT"], ["CELL_OPT"])
    if (
        not optimizing
        and runs not in ([["MD"]] if frames else [["ENERGY"], ["ENERGY_FORCE"]])
        or log.count("PROGRAM ENDED AT") != 1
        or "SCF run converged" not in log
        or "SCF run NOT converged" in log
        or "[ABORT]" in log
    ):
        raise ValueError("Expected one completed, converged CP2K calculation of the selected type")
    if any(structure.pbc) and not all(structure.pbc) and structure.lattice_vectors is None:
        raise ValueError("Partial periodicity requires a cell")
    nk = 0
    mesh = None
    if "BRILLOUIN|" in log:
        nk = _kpoint_count(log)
        grid = re.search(r"BRILLOUIN\| K-Point grid\s+(\d+)\s+(\d+)\s+(\d+)", log, re.IGNORECASE)
        if grid:
            mesh = list(map(int, grid.groups()))
            if math.prod(mesh) < nk:
                raise ValueError("More k points than declared mesh sites")
        elif not re.search(r"BRILLOUIN\| K-point scheme\s+General", log, re.IGNORECASE):
            raise ValueError("Cannot verify k-point coverage")
    if frames and log.count("SCF run converged") < frames:
        raise ValueError("Missing converged MD steps")
    methods = re.findall(r"QS\| Method:\s+(\S+)", log)
    if len(methods) != 1 or methods[0] not in (
        ("OFGPW",) if orbital_free else ("GPW", "GAPW", "GAPW_XC", "LRIGPW", "RIGPW")
    ):
        raise ValueError("Requires a single supported Gaussian Quickstep calculation")
    dims = re.findall(r"Number of orbital functions:\s+(\d+)", log)
    electrons = list(map(int, re.findall(r"Number of electrons:\s+(\d+)", log)))
    spins = re.findall(r"DFT\| Number of spin states\s+(\d+)", log)
    if frames and len(spins) == 1:
        ns = int(spins[0])
        if (
            not dims
            or len(set(dims)) != 1
            or len(electrons) != ns * len(dims)
            or electrons != electrons[:ns] * len(dims)
        ):
            raise ValueError("Missing or inconsistent orbital dimensions in MD output")
        dims = dims[:1]
        electrons = electrons[:ns]
    if len(dims) != 1 or len(electrons) not in (1, 2) or (spins and spins != [str(len(electrons))]):
        raise ValueError("Missing or ambiguous orbital dimensions in CP2K output")
    nao = int(dims[0])
    if nao < 1:
        raise ValueError("Invalid orbital dimensions")
    positions = re.findall(
        r"(?m)^\s*(\d+)\s+(\d+)\s+([A-Za-z]+)\s+(\d+)\s+([-+.\d]+)\s+([-+.\d]+)\s+([-+.\d]+)\s+([-+.\d]+)\s+[-+.\d]+\s*$",
        log,
    )
    if len(positions) != len(atoms):
        raise ValueError("Expected one CP2K geometry including effective charges")
    kinds = []
    effective = []
    for i, (atom, (idx, kind, el, z, x, y, zz, eff)) in enumerate(
        zip(atoms, positions, strict=True), 1
    ):
        if (
            int(idx) != i
            or int(z) != atom.atomic_number
            or atom.symbol != el
            or float(eff) <= 0
            # Optimization histories can begin after the initial geometry.
            # The Molden or MO_KP file is checked against each saved step separately.
            or (
                not optimizing
                and not np.allclose(
                    atom.position, [float(x), float(y), float(zz)], atol=1e-6, rtol=0
                )
            )
        ):
            raise ValueError("CP2K geometry differs or contains unsupported ghost atoms")
        kinds.append(int(kind))
        effective.append(float(eff))
    charges = re.findall(r"(?m)^\s*DFT\| Charge\s+([-+.\d]+)\s*$", log)
    if len(charges) != 1 or abs(sum(effective) - float(charges[0]) - sum(electrons)) > 1e-4:
        raise ValueError("Electron count does not match the effective charges")
    from .crystal import reductions

    tables = reductions(log, nk, frames) if nk else []
    return OrbitalInfo(
        methods[0],
        nao,
        electrons,
        effective,
        kinds,
        nk,
        mesh,
        tables,
        soc="SOC| Number of spinors" in log,
    )


def add_orbitals(
    builder, sid, ref, structure, info, source, log="", library=None, *, density=False
):
    atoms = structure.atoms
    effective, kinds, nao, electrons = info.effective, info.kinds, info.nao, info.electrons
    props = {
        "structure_ref": ref,
        "label": "CP2K · "
        + info.method
        + (
            " · valence"
            if any(z < a.atomic_number for z, a in zip(effective, atoms, strict=True))
            else " · all-electron"
        ),
    }
    if info.nk:
        from .bloch import attach_bloch

        if source.suffix.lower() != ".mokp":
            raise ValueError("A k-point calculation requires the full weighted Bloch set (.mokp)")
        return attach_bloch(
            builder, sid, props, structure, source, info, refine_cell=bool(log), density=density
        )
    restart = source.suffix.lower() == ".wfn"
    try:
        if restart:
            with source.open("rb") as stream:
                shells, channels = _restart(stream, atoms, kinds, log, nao, electrons, library)
        else:
            with source.open() as stream:
                shells, channels = _molden(
                    stream, atoms, structure.lattice_vectors, effective, nao, len(electrons)
                )
    except (StopIteration, IndexError, OverflowError) as exc:
        raise ValueError("Invalid or truncated CP2K orbital data") from exc
    meta = {
        "n_ao": nao,
        "spin": "unrestricted" if len(channels) == 2 else "restricted",
        "orbital_kind": "custom" if restart else "canonical",
        "occupation_semantics": "electron_occupation",
        "x_source_format": "CP2K WFN" if restart else "CP2K MO_MOLDEN",
        "x_effective_charges": effective,
    }
    if any(structure.pbc):
        meta.update(k_point=[0.0, 0.0, 0.0], x_gamma_only=True)
        if not all(structure.pbc):
            meta["x_cp2k_periodicity"] = list(map(bool, structure.pbc))
    matrices = {}
    for channel, block, total in zip(
        ("alpha", "beta")[: len(channels)], channels, electrons, strict=True
    ):
        if not all(
            np.isfinite(a).all() for a in (block.coefficients, block.energies, block.occupations)
        ) or not np.all(np.any(block.coefficients != 0, axis=1)):
            raise ValueError("Invalid or empty MO coefficients")
        if (
            np.any(block.occupations < 0)
            or np.any(block.occupations > 2 / len(channels))
            or abs(block.occupations.sum() - total) > max(1e-5, len(block.occupations) * 5.1e-8)
        ):
            raise ValueError("Incomplete or inconsistent orbital occupations")
        values = {
            "occupations": block.occupations.tolist(),
            "energies": block.energies.tolist(),
            "n_mo": len(block.energies),
        }
        if len(channels) == 2:
            meta[channel] = values
            matrices["mo_coefficients_" + channel] = block.coefficients
        else:
            meta.update(values)
            matrices["mo_coefficients"] = block.coefficients
    builder.add_json(
        sid,
        "wavefunction.gto",
        "basis",
        {"n_ao": nao, "structure_ref": ref, "pure": True, "shells": shells},
        section_extra=props,
    )
    if density:
        from .density import add_density

        add_density(builder, sid, meta, [[(b.coefficients, b.occupations) for b in channels]])
    builder.add_json(sid, "wavefunction.gto", "mo_metadata", meta)
    for role, values in matrices.items():
        builder.add_binary(sid, "wavefunction.gto", role, values, "float64")
    return sid


def convert(log, source, library=None, *, density=False):
    """Pair a user-selected orbital file with its original CP2K output, in memory."""
    from qvf.convert import import_cp2k_out

    from .volumes import builder_for

    with tempfile.TemporaryDirectory(prefix="cp2k-orbitals-") as work:
        path = Path(work) / "single.qvf"
        import_cp2k_out(log, path)
        with QVFReader(path) as reader:
            builder = builder_for(reader)
            attach(builder, reader, log.read_text(), source, library, density=density)
        path.write_bytes(builder.to_bytesio().getvalue())
        validate_archive(path)
        return path.read_bytes()
