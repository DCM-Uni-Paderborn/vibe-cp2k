"""Private, content-addressed, restartable workspaces for trajectory import."""

import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


class Cancelled(RuntimeError):
    pass


def notify(progress, stage, done, total=None):
    if progress is not None and progress(stage, done, total) is False:
        raise Cancelled("Paused. Reopen the same inputs to resume.")


def digest(path, progress=None):
    h = hashlib.sha256()
    size = path.stat().st_size
    with path.open("rb") as f:
        done = 0
        while raw := f.read(1024 * 1024):
            h.update(raw)
            done += len(raw)
            notify(progress, "Verify " + path.name, done, size)
    if done != size:
        raise ValueError("File changed during verification")
    return h.hexdigest()


def stamp(paths):
    return [
        (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns) for s in map(Path.stat, paths)
    ]


def playback_digest(path, progress=None):
    """Reuse a previously hashed local file while its identity and change times match."""
    from .schema import CACHE

    path = Path(path).absolute()
    before = stamp([path])
    stat = path.stat()
    if (
        os.environ.get("VIBE_CP2K_VERIFY_CACHE") == "1"
        or stat.st_uid != os.getuid()
        or stat.st_mode & 0o022
    ):
        return digest(path, progress)
    root = CACHE / "fingerprints"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.is_symlink() or root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
        return digest(path, progress)
    marker = root / (hashlib.sha256(os.fsencode(path)).hexdigest() + ".json")
    try:
        if not marker.is_symlink() and marker.stat().st_size < 1024:
            data = json.loads(marker.read_text())
            checksum = data["sha256"]
            if (
                data["stat"] == list(before[0])
                and isinstance(checksum, str)
                and len(checksum) == 64
                and len(bytes.fromhex(checksum)) == 32
            ):
                notify(progress, "Reuse checksum " + path.name, stat.st_size, stat.st_size)
                return checksum
    except (OSError, KeyError, TypeError, ValueError):
        pass
    checksum = digest(path, progress)
    if stamp([path]) != before:
        raise ValueError("File changed during verification")
    save(marker, {"stat": before[0], "sha256": checksum})
    return checksum


def save(path, record):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as out:
        temp = Path(out.name)
        try:
            json.dump(record, out, allow_nan=False)
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


@contextmanager
def workspace(group, paths, settings, progress=None):
    """Use a process lock for writers. Never serialize or load executable objects."""
    import fcntl

    from .schema import CACHE

    paths = [Path(p).absolute() for p in paths]
    snapshot = stamp(paths)
    checksum = playback_digest if group in ("frames", "ipi") else digest
    inputs = [(str(p), checksum(p, progress)) for p in paths]

    def plain(value):
        if isinstance(value, Path):
            return str(value)
        if hasattr(value, "tolist"):
            return value.tolist()
        raise TypeError("Unsupported trajectory setting")

    payload = json.dumps(
        [2, inputs, settings], sort_keys=True, allow_nan=False, default=plain
    ).encode()
    directory = CACHE / group / hashlib.sha256(payload).hexdigest()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if directory.is_symlink() or directory.stat().st_uid != os.getuid():
        raise ValueError("Unsafe workspace directory")
    with (directory / "lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("This trajectory is already being indexed") from exc

        def unchanged():
            if stamp(paths) != snapshot:
                raise ValueError("Input changed during import. Reopen the trajectory.")

        unchanged()
        yield directory, unchanged


def resume(directory, keys):
    """Resume only at a completely written batch with verified prefix hashes."""
    path = directory / "checkpoint.json"
    hashes = {k: hashlib.sha256() for k in keys}
    if not path.exists():
        return 0, hashes
    rec = json.loads(path.read_text())
    for k, h in hashes.items():
        size, expected = rec["files"][k]
        with (directory / k).open("r+b") as f:
            if not 0 <= size <= os.fstat(f.fileno()).st_size:
                raise ValueError("Incomplete trajectory checkpoint")
            f.truncate(size)
            while chunk := f.read(1048576):
                h.update(chunk)
        if expected != h.hexdigest():
            raise ValueError("Damaged trajectory checkpoint")
    return rec["frames"], hashes


def checkpoint(directory, count, files, hashes, *, cursor=None):
    records = {}
    for key, f in files.items():
        f.flush()
        if cursor is not None:
            os.fsync(f.fileno())
        records[key] = (f.tell(), hashes[key].hexdigest())
    record = {"frames": count, "files": records}
    if cursor is not None:
        record["cursor"] = cursor
    save(directory / "checkpoint.json", record)
