"""Reproducible CP2K inputs, material files and restart checks for local jobs."""

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path

from .checkpoint import digest, save

RECORD = "cp2k-job.json"
KEYS = {
    "BASIS_SET_FILE_NAME",
    "POTENTIAL_FILE_NAME",
    "MM_POTENTIAL_FILE_NAME",
    "PARM_FILE_NAME",
    "CONN_FILE_NAME",
    "COORD_FILE_NAME",
    "POT_FILE_NAME",
    "PARAMETER_FILE_NAME",
    "KERNEL_FILE_NAME",
    "GTH_POTENTIAL_FILE_NAME",
    "LDA_CORE_CORRECTION_FILE_NAME",
    "WFN_RESTART_FILE_NAME",
    "RESTART_FILE_NAME",
    "PARAM_FILE_NAME",
    "DISPERSION_PARAMETER_FILE",
    "MODEL_FILE",
    "MODEL_FILE_NAME",
    "MM_POTENTIAL_FILE",
    "BASIS_FILE_NAME",
    "RI_BASIS_SET_FILE_NAME",
    "REFERENCE_FILE_NAME",
    "UFF_FORCE_FIELD",
}
VAR = re.compile(r"\$\{([A-Za-z_]\w*)(?:-([^}]*))?\}|\$([A-Za-z_]\w*)")


def _condition(expr):
    """CP2K compares strings lexically, without parsing arithmetic."""
    parts = re.split(r"(==|/=)", expr.strip())
    if len(parts) == 1:
        return parts[0] not in ("", "0")
    if len(parts) != 3:
        raise ValueError("Ambiguous CP2K @IF condition")
    left, op, right = parts
    left = left.split("(", 1)[-1].strip()
    right = right.split(")", 1)[0].strip()
    if not right:
        raise ValueError("Missing second operand in CP2K @IF")
    return (left == right) == (op == "==")


def _expand(source, *, allowed=None):
    """Resolve simple CP2K preprocessors. The native parser checks equivalence on export."""
    variables = {}
    files = {}

    def replace(m):
        name = m[1] or m[3]
        if name in variables:
            return variables[name]
        if m[2] is not None:
            return m[2]
        raise ValueError(f"Unresolved input variable {name}")

    def lines(path, parents):
        path = path.resolve(strict=allowed is None)
        if allowed is not None and path not in allowed:
            raise ValueError("Include only staged CP2K inputs")
        if path in parents or len(parents) >= 32:
            raise ValueError("Cycle or excessive nesting in CP2K includes")
        if not path.is_file():
            raise ValueError("Expected a regular input file")
        data = path.read_bytes()
        files[path] = hashlib.sha256(data).hexdigest()
        condition = None
        for raw in data.decode().splitlines():
            instruction = raw.strip().split(maxsplit=1)
            directive = instruction[0].upper() if instruction else ""
            if directive == "@ENDIF":
                if condition is None:
                    raise ValueError("Unmatched CP2K @ENDIF")
                condition = None
                continue
            if directive == "@IF":
                if condition is not None:
                    raise ValueError("Nested CP2K @IF is ambiguous. Use separate blocks.")
                expr = instruction[1] if len(instruction) > 1 else ""
                condition = _condition(VAR.sub(replace, re.split("[#!]", expr, 1)[0]))
                continue
            if directive in ("@ELSE", "@ELIF"):
                raise ValueError(f"Unsupported CP2K directive {directive}")
            if condition is False:
                # Inactive input may refer to nonexistent variables and files.
                continue
            if not raw.strip() or raw.lstrip().startswith(("#", "!")):
                # Active-space and conversion controls are encoded in comments.
                yield raw
                continue
            line = VAR.sub(replace, raw)
            if line.lstrip().startswith("@"):
                words = shlex.split(line, comments=True)
                directive = words[0].upper()
                if (
                    directive == "@SET"
                    and len(words) >= 3
                    and re.fullmatch(r"[A-Za-z_]\w*", words[1])
                ):
                    variables[words[1]] = " ".join(words[2:])
                elif directive == "@INCLUDE" and len(words) == 2:
                    yield from lines(source.parent / words[1], parents + (path,))
                else:
                    raise ValueError(f"Cannot safely archive {directive}. Use an expanded input.")
            else:
                yield line
        if condition is not None:
            raise ValueError(f"Missing CP2K @ENDIF in {path.name}")

    return "\n".join(lines(source, ())) + "\n", files


def staged_text(source, files):
    """Expand a portable job using only files selected for transfer."""
    source = Path(source)
    raw = source.read_text()
    if not re.search(r"(?m)^\s*@", raw):
        return raw
    return _expand(source, allowed={Path(p).resolve(strict=True) for p in files})[0]


def input_text(source):
    """Use the active branch for engine selection and result conversion.

    The CP2K parser remains authoritative for directives outside our subset.
    Portable export deliberately calls _expand directly, requiring exact support.
    """
    source = Path(source)
    raw = source.read_text(errors="replace")
    if re.search(r"(?m)^\s*@", raw):
        try:
            return _expand(source)[0]
        except (OSError, ValueError):
            pass
    return raw


def _arguments(value):
    lexer = shlex.shlex(value, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = "#!"
    return list(lexer)


def _blocks(lines, section):
    """Locate a section and its direct keywords without mixing FORCE_EVAL blocks."""
    stack = []
    for i, raw in enumerate(lines):
        words = raw.split(maxsplit=1)
        if not words:
            continue
        key = words[0].upper()
        if key == "&END":
            if stack:
                tag, start, entries = stack.pop()
                if tag == section:
                    yield start, i, entries
        elif key.startswith("&"):
            stack.append((key, i, {}))
        elif stack and stack[-1][0] == section and key[0] not in "#!":
            stack[-1][2].setdefault(key, []).append(i)


def orbital_requests(body):
    """Read enabled print sections independently of keyword order and nested EACH blocks."""
    upper = body.upper()
    lines = body.splitlines()
    for tag in ("QVF", "MO_KP", "MO_MOLDEN"):
        if "&" + tag not in upper:
            continue
        for start, _, entries in _blocks(lines, "&" + tag):
            header = _arguments(lines[start])
            if len(header) > 1 and header[1].upper() in {"OFF", "FALSE", "F", ".FALSE.", "NO", "0"}:
                continue
            keys = {}
            for name in ("FILENAME", "DENSITY_MATRIX", "SPINORS"):
                if name in entries:
                    words = _arguments(lines[entries[name][-1]])
                    keys[name] = words[1] if len(words) > 1 else "T"
            yield tag, keys


def cell_axes(body):
    """Use the full system, never the isolated &QMMM/&CELL printed by some builds."""
    lines = body.splitlines()
    axes = set()
    for start, end, _ in _blocks(lines, "&SUBSYS"):
        subsystem = lines[start + 1 : end]
        for _, _, entries in _blocks(subsystem, "&CELL"):
            for index in entries.get("PERIODIC", ()):
                value = re.split("[#!]", subsystem[index], 1)[0].split()[-1].upper()
                if value in ("NONE", "X", "Y", "Z", "XY", "XZ", "YZ", "XYZ"):
                    axes.add(value)
    if len(axes) > 1:
        raise ValueError("Ambiguous SUBSYS cell periodicity for trajectory")
    return next(iter(axes), None)


def _default_libraries(lines):
    """A Quickstep KIND may refer to a library without naming its file."""
    for start, end, _ in _blocks(lines, "&FORCE_EVAL"):
        force = lines[start + 1 : end]
        kinds = [entries for _, _, entries in _blocks(force, "&KIND")]
        for _, _, dft in _blocks(force, "&DFT"):
            for entry, name in (("BASIS_SET", "BASIS_SET"), ("POTENTIAL", "POTENTIAL")):
                key = entry + "_FILE_NAME"
                if key not in dft and any(entry in kind for kind in kinds):
                    yield key, name


def _dftb_files(lines, collect, relocate):
    """Collect only declared Slater–Koster lists and tables, never whole directories."""
    handled = set()
    for start, end, _ in _blocks(lines, "&DFTB"):
        for _, _, entries in _blocks(lines[start + 1 : end], "&PARAMETER"):
            base = Path(".")
            for key, width in (("PARAM_FILE_PATH", 1), ("PARAM_FILE_NAME", 1), ("SK_FILE", 3)):
                positions = entries.get(key, [])
                if key != "SK_FILE" and len(positions) > 1:
                    raise ValueError(f"Ambiguous DFTB {key}")
                for pos in positions:
                    ix = start + 1 + pos
                    handled.add(ix)
                    args = _arguments(lines[ix])[1:]
                    if len(args) != width or not args[-1]:
                        raise ValueError(f"Invalid DFTB {key}")
                    if key == "PARAM_FILE_PATH":
                        base = Path(args[0])
                        if relocate:
                            lines[ix] = "PARAM_FILE_PATH ."
                        continue
                    name = args[-1]
                    if not re.fullmatch(r"[A-Za-z0-9_+-][A-Za-z0-9._+-]*", name):
                        raise ValueError(f"Use a plain DFTB filename for {key}")
                    path = collect(key, str(base / name))
                    if key == "SK_FILE":
                        continue
                    with path.open() as stream:
                        for row in stream:
                            tokens = _arguments(row)
                            if not tokens:
                                continue
                            if len(tokens) != 3 or not re.fullmatch(
                                r"[A-Za-z0-9_+-][A-Za-z0-9._+-]*", tokens[2]
                            ):
                                raise ValueError(f"Invalid Slater–Koster file entry in {name}")
                            collect("SK_FILE", str(base / tokens[2]))
    return handled


def _material(text, folder, output=None):
    from .runtime import DATA

    files = {}

    def collect(key, name):
        local = folder / name
        path = local if local.exists() else DATA / name
        if not path.is_file():
            raise ValueError(f"Missing {key}: {name}")
        if name in files:
            return path
        checksum = digest(path)
        files[name] = checksum
        if output is not None:
            leaf = path.name
            if not re.fullmatch(r"[A-Za-z0-9._+-]+", leaf):
                raise ValueError(f"Use a portable filename for {key}")
            dest = output / leaf
            if dest.exists() and digest(dest) != checksum:
                raise ValueError(f"Conflicting material files named {leaf}")
            if not dest.exists():
                shutil.copyfile(path, dest)
            if digest(dest) != checksum:
                raise ValueError(f"Changed during copy: {name}")
        return path

    lines = text.splitlines()
    for keyword, default in _default_libraries(lines):
        collect(keyword, default)
    handled = _dftb_files(lines, collect, output is not None)
    for i, line in enumerate(lines):
        if i in handled:
            continue
        words = line.split(maxsplit=1)
        key = words[0].upper() if words else ""
        if key in KEYS or (key == "MODEL" and re.search(r"(?i)\.fun\b", line)):
            args = _arguments(words[1]) if len(words) > 1 else []
            if len(args) != 1 or not args[0] or args[0] in ("-", "NONE"):
                raise ValueError(f"Expected a single filename for {key}")
            path = collect(key, args[0])
            if output is not None:
                lines[i] = f"{key} {path.name}"
        elif key in ("PARAM_FILE_PATH", "SK_FILE", "SK_FILE_PATH", "MODEL_PATH") or (
            key.endswith("_FILE_NAME") and key not in {"OUTPUT_FILE_NAME", "LOG_FILE_NAME"}
        ):
            raise ValueError(f"Unsupported external data keyword {key}. Stage it explicitly.")
    return "\n".join(lines) + "\n", files


def _packages():
    versions = {"python": sys.version.split()[0]}
    for package in ("vibe-cp2k", "qvf-writer", "vibe-qc", "pyscf"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    return versions


def _linked_cp2k(lines):
    """Find libcp2k in macOS dyld or Linux glibc loader messages."""
    libraries = {}
    for line in lines:
        match = re.match(
            r"^(?:dyld\[\d+\]:\s+(?:<[^>]+>\s+)?|\s*\d+:\s+calling init:\s+)"
            r"(/.*/libcp2k(?:\.\d+)*(?:\.dylib|\.so(?:\.\d+)*))\s*$",
            line,
        )
        if match:
            path = Path(match[1]).resolve(strict=True)
            libraries[path.name] = digest(path)
    return libraries


def _program(inp):
    from .runtime import engine, native_executable

    exe = engine(inp)
    binary = native_executable(exe)
    env = dict(os.environ, OMP_NUM_THREADS="1")
    if sys.platform == "darwin":
        env["DYLD_PRINT_LIBRARIES"] = "1"
    elif sys.platform == "linux":
        env["LD_DEBUG"] = "libs"
        env.pop("LD_DEBUG_OUTPUT", None)
    out = subprocess.check_output(
        [str(binary), "--version"], text=True, timeout=20, env=env, stderr=subprocess.STDOUT
    )
    checksum = digest(exe)
    return {
        "sha256": checksum,
        "name": exe.name,
        "native_sha256": digest(binary) if binary != exe else checksum,
        "libraries": _linked_cp2k(out.splitlines()),
        "version": [
            line.strip()
            for line in out.splitlines()
            if re.search(r"CP2K version|Source code revision", line, re.IGNORECASE)
        ],
        "flags": sorted(
            {
                flag
                for line in out.splitlines()
                if "cp2kflags:" in line.lower()
                for flag in line.split(":", 1)[1].split()
            }
        ),
        "packages": _packages(),
    }


def _echo(inp):
    from .runtime import DATA, engine

    run = subprocess.run(
        [str(engine(inp)), "-e", "-i", inp.name],
        check=False,
        cwd=inp.parent,
        env=dict(os.environ, CP2K_DATA_DIR=str(DATA), OMP_NUM_THREADS="1"),
        capture_output=True,
        timeout=60,
        text=True,
    )
    if run.returncode or "&GLOBAL" not in run.stdout.upper():
        raise ValueError(f"CP2K could not expand {inp.name}. Check the native input.")
    return run.stdout


def inventory(inp):
    text, sources = _expand(inp)
    # _expand resolves each source. Relativize from the same physical directory
    # so a symlink in the job path does not leak staging paths into the record.
    base = inp.parent.resolve(strict=True)
    _, materials = _material(text, inp.parent)
    return {
        "format": 1,
        "input": inp.name,
        "sources": {os.path.relpath(k, base): v for k, v in sources.items()},
        "expanded_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "materials": materials,
        "program": _program(inp),
    }


def _changes(saved, now):
    diff = []
    for key in ("format", "input", "sources", "expanded_sha256", "materials", "program"):
        if saved.get(key) == now[key]:
            continue
        if key in ("materials", "sources", "program"):
            old = saved.get(key, {})
            for name in sorted(set(old) | set(now[key])):
                before, after = old.get(name), now[key].get(name)
                if (
                    key == "program"
                    and name == "packages"
                    and isinstance(before, dict)
                    and isinstance(after, dict)
                ):
                    for pkg in sorted(set(before) | set(after)):
                        if before.get(pkg) != after.get(pkg):
                            diff.append(
                                f"{pkg}: {before.get(pkg, 'absent')} -> {after.get(pkg, 'absent')}"
                            )
                elif before != after:
                    diff.append(f"{key}: {name}")
            if key == "program":
                missing = set(old.get("flags", [])) - set(now[key]["flags"])
                if missing:
                    diff.append("Missing capabilities: " + ", ".join(sorted(missing)))
        else:
            diff.append(key)
    return diff


def _portable_echo(text, files):
    """Compare only documented filename substitutions, never arbitrary substrings."""
    lines = text.splitlines()
    for start, end, _ in _blocks(lines, "&DFTB"):
        for _, _, entries in _blocks(lines[start + 1 : end], "&PARAMETER"):
            for i in entries.get("PARAM_FILE_PATH", []):
                lines[start + 1 + i] = "PARAM_FILE_PATH ."
    for i, line in enumerate(lines):
        words = line.split(maxsplit=1)
        if len(words) == 2 and words[0].upper() in KEYS:
            args = _arguments(words[1])
            if len(args) == 1 and args[0] in files:
                lines[i] = f"{words[0]} {Path(args[0]).name}"
    return "\n".join(lines).split()


def archive_job(inp, dest):
    """Create a new, relocatable directory. Never execute the calculation."""
    from .runtime import preflight

    inp = Path(inp).absolute()
    dest = Path(dest).absolute()
    if dest.exists() or dest.is_symlink():
        raise ValueError("Choose a new directory for the portable job")
    text, sources = _expand(inp)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".cp2k-input-") as work:
        root = Path(work) / "job"
        root.mkdir(mode=0o700)
        target = root / "calculation.inp"
        portable, files = _material(text, inp.parent, root)
        if any((root / k).exists() for k in (target.name, RECORD, "effective.inp", "sources")):
            raise ValueError("Reserved filename in material files")
        target.write_text(portable)
        preflight(root)
        filenames = set(files) | {Path(k).name for k in files}
        original = _portable_echo(_echo(inp), filenames)
        replay = _echo(target)
        if original != _portable_echo(replay, filenames):
            raise ValueError("Native CP2K expansions differ after relocation. No bundle written.")
        (root / "effective.inp").write_text(replay)
        (root / "sources").mkdir()
        for i, (source, expected) in enumerate(sources.items()):
            copy = root / "sources" / f"{i:04d}.inp"
            shutil.copyfile(source, copy)
            if digest(copy) != expected:
                raise ValueError("Source changed during export")
        record = inventory(target)
        record["artifacts"] = {
            p.relative_to(root).as_posix(): digest(p) for p in root.rglob("*") if p.is_file()
        }
        save(root / RECORD, record)
        verify(root)
        root.rename(dest)
    return dest


def verify(folder):
    folder = Path(folder).absolute()
    manifest = folder / RECORD
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError("Missing job record")
    record = json.loads(manifest.read_text())
    if (
        not isinstance(record, dict)
        or record.get("format") != 1
        or record.get("input") != "calculation.inp"
    ):
        raise ValueError("Invalid job record")
    if any(
        not isinstance(record.get(k, {}), dict)
        for k in ("artifacts", "checkpoints", "sources", "materials", "program")
    ):
        raise ValueError("Invalid job record sections")
    for name, expected in record.get("checkpoints", {}).items():
        path = folder / name
        if path.name != name or path.is_symlink() or not path.is_file() or digest(path) != expected:
            raise ValueError(f"Restart file missing or changed: {name}")
    for name, checksum in record.get("artifacts", {}).items():
        path = folder / name
        if (
            not path.resolve().is_relative_to(folder.resolve())
            or path.is_symlink()
            or not path.is_file()
            or digest(path) != checksum
        ):
            raise ValueError(f"Changed or missing job file: {name}")
    inp = folder / "calculation.inp"
    diff = _changes(record, inventory(inp))
    if diff:
        raise ValueError("Job no longer matches: " + ", ".join(diff))
    if (
        "artifacts" in record
        and _echo(inp).split() != (folder / "effective.inp").read_text().split()
    ):
        raise ValueError("Effective CP2K input changed")
    return record


def record_md(inp, plan):
    """Keep a lightweight record alongside an MD run without duplicating large models."""
    inp = Path(inp).absolute()
    if inp.name != "calculation.inp":
        return
    manifest = inp.parent / RECORD
    if manifest.exists() or manifest.is_symlink():
        verify(inp.parent)
        return manifest
    body = input_text(inp)
    if not re.search(r"(?im)^\s*RUN_TYPE\s+(?:MD|MOLECULAR_DYNAMICS)\b", body):
        return
    try:
        record = inventory(inp)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"CP2K input record unavailable: {exc}", file=sys.stderr)
        return
    save(manifest, record | {"ranks": plan.ranks, "threads": plan.threads})
    return manifest


def seal_restart(manifest, plan):
    """Protect completed MD restart assets, including a numerically valid but unrelated restart."""
    if manifest is None:
        return
    folder = manifest.parent
    record = json.loads(manifest.read_text())
    files = {}
    for path in folder.iterdir():
        if (
            path.name.endswith((".restart", ".wfn", ".kp"))
            and path.is_file()
            and not path.is_symlink()
        ):
            files[path.name] = digest(path)
    if any(k.endswith(".restart") for k in files):
        record.update(checkpoints=files, ranks=plan.ranks, threads=plan.threads)
        save(manifest, record)
