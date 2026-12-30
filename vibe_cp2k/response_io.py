"""CP2K response protocols. Keep the public inputs separate from 1.5 raw files."""

import os
import re
import subprocess
from functools import lru_cache
from pathlib import Path


def clean_environment(env):
    return {k: v for k, v in env.items() if k not in ("CP2K_BSE_VECTORS", "CP2K_AO_RESPONSE")}


def signed_input(text):
    """Upgrade an older workflow input without modifying the source file."""
    if re.search(r"(?im)^\s*PRINT_SIGNED_VECTORS\b", text):
        if not re.search(r"(?im)^\s*PRINT_SIGNED_VECTORS\s+(T|TRUE|ON|YES|1)\b", text):
            raise ValueError("Conflicting signed BSE vector request")
        return text
    section = r"(?im)^([ \t]*)&BSE\b[^\n]*$"
    if len(re.findall(section, text)) != 1:
        raise ValueError("Expected a single BSE section for signed vectors")
    return re.sub(section, r"\g<0>\n\1  PRINT_SIGNED_VECTORS T", text)


def bse_command(cmd, env, text):
    engine, protocol = select_engine("bse")
    env = clean_environment(env)
    cmd = [str(engine), *cmd[1:]]
    if protocol == "native":
        updated = signed_input(text)
        if updated != text:
            target = Path(cmd[2]).with_suffix(".signed.inp")
            with target.open("x") as stream:
                stream.write(updated)
            cmd[2] = str(target)
    else:
        env["CP2K_BSE_VECTORS"] = "1"
    return cmd, env


def native_input(text, task, *, grid=False, field=False):
    """Add the requested CP2K print/probe section only to the generated DFT block."""
    if task not in ("EXPORT", "FOCK", "FORCE") or (grid and (field or task != "EXPORT")):
        raise ValueError("Invalid AO response task")
    pattern = r"(?im)^([ \t]*)&DFT[ \t]*(?:[#!][^\n]*)?$"
    if len(re.findall(pattern, text)) != 1 or re.search(r"(?im)^\s*&AO_RESPONSE\b", text):
        raise ValueError("Expected one DFT section without existing AO_RESPONSE settings")
    lines = ["&AO_RESPONSE", f"  TASK {task}", "  OUTPUT_FILE_NAME response-matrices.dat"]
    if grid:
        lines.append("  GRID_FILE_NAME response-grid.dat")
    if task != "EXPORT":
        lines.append("  INPUT_FILE_NAME response-density.dat")
    if field:
        lines.append("  FIELD_FILE_NAME response-field.dat")
    lines.append("&END AO_RESPONSE")
    return re.sub(
        pattern, lambda m: m[0] + "".join("\n" + m[1] + "  " + row for row in lines), text
    )


def write_density(dest, batch, w=None):
    """Each full matrix starts on a new record in Fortran array order."""
    import numpy as np

    batch = np.asarray(batch, dtype=float)
    m, ns, n, k = batch.shape
    if (
        n != k
        or n < 1
        or ns not in (1, 2)
        or m < 1
        or (w is not None and np.shape(w) != batch.shape[1:])
    ):
        raise ValueError("Invalid CP2K density dimensions")
    with (dest / "response-density.dat").open("x") as f:
        print("CP2K_DENSITY_V1", n, ns, m, file=f)
        for group in (batch,) if w is None else (batch, np.asarray(w, dtype=float)):
            if not np.isfinite(group).all() or not np.allclose(
                group, group.swapaxes(-1, -2), rtol=0, atol=1.0e-10
            ):
                raise ValueError("Expected finite symmetric CP2K density matrices")
            for matrix in group.reshape(-1, n, n):
                np.savetxt(f, matrix.T, fmt="%.17e")


def _header(f, kind, count):
    parts = f.readline().split()
    if len(parts) != count + 1 or parts[0] != f"CP2K_{kind}_V1".encode():
        raise ValueError(f"Missing or incompatible CP2K {kind} header")
    return parts[1:]


def matrices(dest, shape=None):
    """Read the versioned EXPORT or FOCK records; reject stale dimensions and extra data."""
    import numpy as np

    with (dest / "response-matrices.dat").open("rb") as f:
        tag = "AO" if shape is None else "FOCK"
        n, ns, count = map(int, _header(f, tag, 3))
        if min(n, count) < 1 or ns not in (1, 2):
            raise ValueError("Invalid AO dimensions")
        if shape is None:
            sizes = np.array(f.readline().split(), dtype=int)
            if len(sizes) != count or min(sizes) < 1 or sum(sizes) != n:
                raise ValueError("Invalid AO centers")
            dims = (1 + 2 * ns, n, n)
        else:
            dims = (count, ns, n, n)
            if dims != shape:
                raise ValueError("Incompatible Fock matrix dimensions")
        data = np.asarray(f.read().split(), dtype=float).reshape(dims).swapaxes(-1, -2)
    if not np.isfinite(data).all() or not np.allclose(
        data, data.swapaxes(-1, -2), rtol=0, atol=1.0e-8
    ):
        raise ValueError("Invalid symmetric AO matrix")
    return (sizes, data[0], data[1::2], data[2::2]) if shape is None else data


def pack_grid(dest):
    """Stream the expensive text grid into the existing memory-mapped contraction layout."""
    import numpy as np

    with (
        (dest / "response-grid.dat").open("rb") as f,
        (dest / "response-grid.bin").open("xb") as out,
    ):
        header = _header(f, "GRID", 5)
        ng, ns, m, n = map(int, header[:4])
        dv = float(header[4])
        if (
            min(ng, m, n) < 1
            or ns not in (1, 2)
            or not 0 < dv < np.inf
            or max(ng, n, m) > np.iinfo("i4").max
        ):
            raise ValueError("Invalid response grid dimensions")
        np.asarray([ng, ns, m, n], dtype="i4").tofile(out)
        np.asarray([dv], dtype="f8").tofile(out)

        def copy_values(count):
            while count:
                size = min(count, 131072)
                block = np.fromfile(f, dtype="f8", count=size, sep=" ")
                if block.size != size or not np.isfinite(block).all():
                    raise ValueError("Incomplete or nonfinite CP2K grid")
                block.tofile(out)
                count -= size

        copy_values(ns * m * n + 4 * n * ng)
        seen = set()
        while True:
            row = f.readline().split()
            if row == [b"END"]:
                if not seen or f.read().strip():
                    raise ValueError("Invalid end of CP2K grid")
                break
            if len(row) != 3:
                raise ValueError("Missing CP2K grid pair or END")
            s, i, j = key = tuple(map(int, row))
            if not (1 <= s <= ns and 1 <= i <= j <= m) or key in seen:
                raise ValueError("Invalid GPW orbital pair")
            seen.add(key)
            np.asarray(key, dtype="i4").tofile(out)
            copy_values(ng)


def write_field(dest, modes, parameters):
    """Reference Fourier amplitudes followed by one vector per density."""
    import numpy as np

    q = np.asarray(modes, dtype=float)
    u = np.asarray(parameters, dtype=float)
    if (
        q.ndim != 2
        or q.shape[1] != 4
        or not len(q)
        or not np.isfinite(q).all()
        or not np.equal(q[:, :3], np.rint(q[:, :3])).all()
        or np.any((q[:, :3] == 0).all(axis=1))
    ):
        raise ValueError("Invalid Fourier modes for CP2K")
    if u.ndim != 2 or u.shape[1] != len(q) or not len(u) or not np.isfinite(u).all():
        raise ValueError("Invalid Fourier amplitudes for CP2K")
    with (dest / "response-field.dat").open("x") as f:
        print("CP2K_FIELD_V1", len(q), len(u) - 1, file=f)
        np.savetxt(f, q, fmt=["%d", "%d", "%d", "%.17e"])
        np.savetxt(f, u, fmt="%.17e")


DFT = "FORCE_EVAL/DFT/"
BSE = DFT + "XC/WF_CORRELATION/RI_RPA/GW/BSE/PRINT_SIGNED_VECTORS"
AO = DFT + "AO_RESPONSE/"


def supported(data):
    """Check all required records. The three CP2K proposals can land independently."""
    paths = data["paths"]
    found = set()
    if BSE in paths:
        found.add("bse")
    if DFT + "&AO_RESPONSE" in paths and all(
        AO + k in paths for k in ("TASK", "INPUT_FILE_NAME", "OUTPUT_FILE_NAME")
    ):
        options = data["entries"][paths[AO + "TASK"]]["options"]
        if {"FOCK", "EXPORT", "FORCE"} <= set(options):
            if AO + "GRID_FILE_NAME" in paths:
                found.add("ao")
            if AO + "FIELD_FILE_NAME" in paths:
                found.add("dfet")
    return found


def response_build():
    from .runtime import companion

    if (
        not os.getenv("CP2K_RESPONSE_EXECUTABLE")
        and os.getenv("CP2K_RESPONSE_PROTOCOL", "auto").lower() != "legacy"
    ):
        from .runtime import ENGINE

        candidate = companion("response-native")
        if candidate != ENGINE:
            return candidate
    return companion("response")


def fingerprint():
    from .runtime import ENGINE, native_executable

    files = []
    result_override = os.environ.get("CP2K_RESPONSE_EXECUTABLE", "")
    for path in dict.fromkeys((native_executable(ENGINE), response_build())):
        for folder in (path.parent, path.parent.parent / "lib", path.parent.parent / "src"):
            files.extend(sorted(folder.glob("libcp2k.*")))
        files.append(path)
    result = ["response-v1", result_override, os.getenv("CP2K_RESPONSE_PROTOCOL", "auto")]
    for path in dict.fromkeys(files):
        if path.is_file():
            stat = path.stat()
            result.extend((str(path), stat.st_size, stat.st_mtime_ns))
        else:
            result.extend((str(path), None))
    return result


def add_schema(data, work):
    """Expose the response build's XML in the common editor and preserve engine attribution."""

    from .runtime import ENGINE
    from .schema import read_xml

    special = response_build()
    engines = {str(ENGINE): sorted(supported(data))}
    if special != ENGINE and special.is_file() and os.access(special, os.X_OK):
        directory = work / "response"
        directory.mkdir()
        from xml.etree.ElementTree import ParseError

        try:
            subprocess.run(
                [str(special), "--xml"],
                cwd=directory,
                timeout=90,
                check=True,
                capture_output=True,
                env=clean_environment(os.environ)
                | {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
            )
            extra = read_xml(directory / "cp2k_input.xml")
        except (OSError, ValueError, ParseError, subprocess.SubprocessError) as exc:
            # The optional companion must not take the primary editor offline.
            data["response_error"] = f"{special}: {exc}"
            data["response_engines"] = engines
            return
        engines[str(special)] = sorted(supported(extra))
        for path, idx in extra["paths"].items():
            if path not in data["paths"] and (
                path == BSE or path == DFT + "&AO_RESPONSE" or path.startswith(AO)
            ):
                data["paths"][path] = len(data["entries"])
                data["entries"].append(extra["entries"][idx])
    data["response_engines"] = engines


def _legacy_features(path):
    """The 1.5 patch has no XML keywords. Recognize its executable and shared library."""
    import mmap

    from .runtime import native_executable

    path = native_executable(path)
    markers = {"ao": b"CP2K_AO_RESPONSE", "dfet": b"DFET_KERNEL", "bse": b"CP2K_BSE_VECTORS"}
    found = set()
    files = [path]
    for folder in (path.parent, path.parent.parent / "lib", path.parent.parent / "src"):
        files.extend(sorted(folder.glob("libcp2k.*")))
    for file in dict.fromkeys(p.resolve() for p in files):
        if file.is_file() and file.stat().st_size:
            with (
                file.open("rb") as stream,
                mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as binary,
            ):
                found.update(key for key, marker in markers.items() if binary.find(marker) >= 0)
    return found


def capabilities():
    from .runtime import ENGINE
    from .schema import catalog

    data = catalog()
    return _capabilities(
        str(ENGINE),
        str(response_build()),
        tuple(data["fingerprint"]),
        tuple((k, tuple(v)) for k, v in data["response_engines"].items()),
    )


@lru_cache(maxsize=4)
def _capabilities(main, special, signature, engines):
    mode = os.getenv("CP2K_RESPONSE_PROTOCOL", "auto").lower()
    if mode not in ("auto", "native", "legacy"):
        raise ValueError("CP2K_RESPONSE_PROTOCOL must be auto, native or legacy")
    candidates = (
        [special]
        if os.environ.get("CP2K_RESPONSE_EXECUTABLE")
        else list(dict.fromkeys((main, special)))
    )
    result = {}
    if mode != "legacy":
        for path in candidates:
            for feature in dict(engines).get(path, ()):
                result.setdefault(feature, {"protocol": "native", "executable": path})
    if mode != "native":
        for path in reversed(candidates):
            if len(result) == 3:
                break
            if not Path(path).is_file() or not os.access(path, os.X_OK):
                continue
            if mode == "legacy" and os.getenv("CP2K_RESPONSE_EXECUTABLE"):
                features = {"ao", "dfet", "bse"}
            elif path in dict(engines):
                features = _legacy_features(Path(path))
            else:
                continue
            for feature in features:
                result.setdefault(feature, {"protocol": "legacy", "executable": path})
    return result


def select_engine(feature, executable=None, *, native=False):
    choice = capabilities().get(feature)
    if not choice or (native and choice["protocol"] != "native"):
        raise ValueError(
            f"No compatible CP2K {feature.upper()} response. Check CP2K_RESPONSE_EXECUTABLE and its XML."
        )
    path = Path(choice["executable"])
    if executable and Path(executable).resolve() != path.resolve():
        raise ValueError("Use the configured CP2K response executable for all probes")
    return path, choice["protocol"]


def labels():
    """Short, path-free local status for Sketcher, Viewer and Workflows."""
    try:
        status = capabilities()
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError):
        return {}
    return {
        key: {"native": "native", "legacy": "1.5 patch"}[row["protocol"]]
        for key, row in status.items()
    }


def input_engine(text):
    """Manual XML inputs require the native interface, including queued jobs."""
    if re.search(r"(?im)^\s*&AO_RESPONSE\b", text):
        feature = "dfet" if re.search(r"(?im)^\s*FIELD_FILE_NAME\b", text) else "ao"
        return select_engine(feature, native=True)[0]
    if re.search(r"(?im)^\s*PRINT_SIGNED_VECTORS\b", text):
        return select_engine("bse", native=True)[0]
    return None
