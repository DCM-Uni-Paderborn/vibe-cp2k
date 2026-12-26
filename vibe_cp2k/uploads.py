"""Short-lived, resumable local uploads. A ticket refers only to server-created data."""

import fcntl
import hashlib
import json
import os
import re
import secrets
import time
from contextlib import contextmanager

from .checkpoint import save

LIFETIME = 24 * 3600
TICKET = re.compile(r"[0-9a-f]{64}")


def _private(path):
    stat = path.lstat()
    if path.is_symlink() or stat.st_uid != os.getuid() or stat.st_mode & 0o077:
        raise ValueError("Unsafe upload directory")


@contextmanager
def _lock(folder):
    _private(folder)
    with (folder / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _remove(folder):
    for name in ("data", "record.json", "lock"):
        (folder / name).unlink(missing_ok=True)
    folder.rmdir()


def _expire(root):
    cutoff = time.time() - LIFETIME
    with os.scandir(root) as entries:
        for item in entries:
            if not TICKET.fullmatch(item.name) or not item.is_dir(follow_symlinks=False):
                continue
            folder = root / item.name
            try:
                if folder.stat().st_mtime < cutoff:
                    with _lock(folder):
                        if folder.stat().st_mtime < cutoff:
                            _remove(folder)
            except (ValueError, OSError):
                continue


class PartialUpload:
    """A new session supersedes a disconnected page, even on the same server."""

    def __init__(self, root, name, size, block, ticket=None):
        root = root / "uploads"
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        _private(root)
        _expire(root)
        if ticket is not None and (not isinstance(ticket, str) or not TICKET.fullmatch(ticket)):
            raise ValueError("Invalid upload ticket")
        previous = ticket is not None and (root / ticket).is_dir()
        self.ticket = ticket if previous else secrets.token_hex(32)
        self.folder = root / self.ticket
        self.record = self.folder / "record.json"
        self.path = self.folder / "data"
        self.lease = secrets.token_hex(16)
        self.size = size
        self.block = block
        self.identity = hashlib.sha256(name.encode()).hexdigest()
        self.offset = 0
        self.prefix = bytes(32)
        if not previous:
            self.folder.mkdir(mode=0o700)
        with _lock(self.folder):
            if previous:
                state = self._read()
                if (state["identity"], state["size"], state["block"]) != (
                    self.identity,
                    size,
                    block,
                ):
                    raise ValueError("The selected file differs from the paused upload")
                self.offset = state["offset"]
                if not 0 <= self.offset <= size or (self.offset != size and self.offset % block):
                    raise ValueError("Invalid upload checkpoint")
                self.prefix = bytes.fromhex(state["prefix"])
                with self.path.open("r+b") as stream:
                    if os.fstat(stream.fileno()).st_size < self.offset:
                        raise ValueError("Incomplete upload checkpoint")
                    stream.truncate(self.offset)
                    calculated = bytes(32)
                    while chunk := stream.read(block):
                        calculated = hashlib.sha256(calculated + chunk).digest()
                    if calculated != self.prefix:
                        raise ValueError("Damaged upload checkpoint")
            else:
                self.path.touch(mode=0o600, exist_ok=False)
            self._save(self.offset, self.prefix)

    def _read(self):
        _private(self.record)
        _private(self.path)
        return json.loads(self.record.read_text())

    def _save(self, offset, prefix):
        save(
            self.record,
            {
                "identity": self.identity,
                "lease": self.lease,
                "size": self.size,
                "block": self.block,
                "offset": offset,
                "prefix": prefix.hex(),
            },
        )

    def _check(self):
        state = self._read()
        if state["lease"] != self.lease or state["offset"] != self.offset:
            raise ValueError("This transfer was resumed in another window")

    def append(self, raw):
        if len(raw) != min(self.block, self.size - self.offset):
            raise ValueError("Unexpected upload block length")
        with _lock(self.folder):
            self._check()
            prefix = hashlib.sha256(self.prefix + raw).digest()
            offset = self.offset + len(raw)
            with self.path.open("r+b") as stream:
                stream.seek(self.offset)
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            self._save(offset, prefix)
            self.offset, self.prefix = offset, prefix

    def pause(self):
        with _lock(self.folder):
            self._check()
            os.utime(self.folder, None)

    def publish(self, path):
        with _lock(self.folder):
            self._check()
            if self.offset != self.size or self.path.stat().st_size != self.size:
                raise ValueError("Incomplete upload")
            path.hardlink_to(self.path)
            _remove(self.folder)

    def cancel(self):
        if self.folder.exists():
            with _lock(self.folder):
                if self._read()["lease"] == self.lease:
                    _remove(self.folder)
