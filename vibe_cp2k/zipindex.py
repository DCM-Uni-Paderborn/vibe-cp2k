"""Disk-backed directory for single-volume QVF ZIP and ZIP64 archives.

Keep the standard library's member I/O, CRC checks, compression and ZIP64
writer. Replace its in-memory directory with a temporary SQLite index.
"""

import json
import sqlite3
import struct
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile, ZipInfo

_CENTRAL = struct.Struct("<4s6H3I5H2I")
_ATTRS = (
    "file_size",
    "compress_size",
    "CRC",
    "compress_type",
    "flag_bits",
    "extract_version",
    "create_version",
    "external_attr",
)


def _sizes(extra, size, compressed, offset):
    values = [size, compressed, offset]
    if 0xFFFFFFFF not in values:
        return values
    while len(extra) >= 4:
        tag, n = struct.unpack_from("<HH", extra)
        if tag == 1:
            raw = extra[4 : 4 + n]
            for i, v in enumerate(values):
                if v == 0xFFFFFFFF:
                    if len(raw) < 8:
                        raise BadZipFile("Missing ZIP64 member size or offset")
                    values[i] = int.from_bytes(raw[:8], "little")
                    raw = raw[8:]
            return values
        extra = extra[4 + n :]
    raise BadZipFile("Missing ZIP64 extra field")


class _Directory:
    def __init__(self, db, cached=False):
        self.db = db
        self.end = None
        if cached:
            self.count = db.execute("SELECT COUNT(*) FROM entry").fetchone()[0]
            return
        db.execute(
            "CREATE TABLE entry(name TEXT UNIQUE, pos INTEGER UNIQUE, attrs TEXT, used INTEGER DEFAULT 0)"
        )
        self.count = 0

    def append(self, info):
        data = [info.date_time, *[getattr(info, k) for k in _ATTRS]]
        try:
            self.db.execute(
                "INSERT INTO entry(name,pos,attrs) VALUES (?,?,?)",
                (info.filename, info.header_offset, json.dumps(data)),
            )
        except (sqlite3.IntegrityError, OverflowError) as exc:
            raise BadZipFile("Duplicate member or invalid ZIP offset") from exc
        self.count += 1

    def __len__(self):
        return self.count

    def __contains__(self, name):
        return self.db.execute("SELECT 1 FROM entry WHERE name=?", (name,)).fetchone() is not None

    def __setitem__(self, name, info):
        # ZipFile also writes NameToInfo immediately after filelist.append.
        if name != info.filename:
            raise BadZipFile("Inconsistent ZIP name")

    def _info(self, row):
        name, pos, raw = row
        dt, *attrs = json.loads(raw)
        info = ZipInfo(name, tuple(dt))
        info.header_offset = pos
        for k, v in zip(_ATTRS, attrs, strict=True):
            setattr(info, k, v)
        if self.end is not None:
            following = self.db.execute(
                "SELECT min(pos) FROM entry WHERE pos>?", (pos,)
            ).fetchone()[0]
            info._end_offset = following if following is not None else self.end
        return info

    def get(self, name):
        try:
            return self[name]
        except KeyError:
            return None

    def __getitem__(self, name):
        row = self.db.execute("SELECT name,pos,attrs FROM entry WHERE name=?", (name,)).fetchone()
        if row is None:
            raise KeyError(name)
        return self._info(row)

    def __iter__(self):
        for row in self.db.execute("SELECT name,pos,attrs FROM entry ORDER BY rowid"):
            yield self._info(row)


class IndexedZip(ZipFile):
    """Bounded directory storage. Only new output or read-only input."""

    def __init__(self, path, mode="r", *, scratch=None, cached=None, **kwargs):
        if mode not in ("r", "x"):
            raise ValueError("Expected read or exclusive create")
        self.work = TemporaryDirectory(dir=scratch, prefix="qvf-index-")
        self.fp = None
        self.cached = cached is not None
        if self.cached and mode != "r":
            raise ValueError("A persisted ZIP index is read only")
        self.db = sqlite3.connect(
            cached.as_uri() + "?mode=ro&immutable=1"
            if self.cached
            else Path(self.work.name) / "index.db",
            uri=self.cached,
            check_same_thread=False,
        )
        try:
            # A reusable index is opened read-only after verifying its checksum.
            for option in (
                "journal_mode=OFF",
                "synchronous=OFF",
                "cache_size=-2048",
                "temp_store=FILE",
                "mmap_size=0",
            ):
                if not self.cached or not option.startswith(("journal_mode", "synchronous")):
                    self.db.execute("PRAGMA " + option)
            self.directory = _Directory(self.db, self.cached)
            super().__init__(path, mode, **kwargs)
            self.filelist = self.NameToInfo = self.directory
        except BaseException:
            self.close()
            raise

    def _RealGetContents(self):
        # Read exactly one central record at a time. CP2K archives start
        # at byte zero, so offsets include no self-extracting prefix.
        f = self.fp
        end = zipfile._EndRecData(f)
        if not end:
            raise BadZipFile("not a valid zip archive (missing ZIP directory)")
        _, disk, origin, local, total, size, start, _, comment, *_ = end
        if disk or origin or local != total:
            raise BadZipFile("Expected a single-volume ZIP")
        self._comment = comment
        self.start_dir = self.directory.end = start
        if start + size > f.seek(0, 2):
            raise BadZipFile("Invalid ZIP directory extent")
        if self.cached:
            if len(self.directory) != total:
                raise BadZipFile("Stale directory index")
            return
        f.seek(start)
        for _ in range(total):
            raw = f.read(_CENTRAL.size)
            if len(raw) != _CENTRAL.size:
                raise BadZipFile("Truncated ZIP directory")
            (
                magic,
                _,
                version,
                flags,
                method,
                _,
                _,
                crc,
                packed,
                actual,
                n,
                extra,
                note,
                disk,
                _,
                _,
                pos,
            ) = _CENTRAL.unpack(raw)
            if magic != b"PK\x01\x02" or disk or flags & 1:
                raise BadZipFile("Expected unencrypted ZIP entries")
            name = f.read(n).decode("utf-8" if flags & 2048 else "cp437")
            if not name or "\0" in name:
                raise BadZipFile("Invalid ZIP name")
            info = ZipInfo(name)
            info.file_size, info.compress_size, info.header_offset = _sizes(
                f.read(extra), actual, packed, pos
            )
            f.seek(note, 1)
            if info.header_offset + info.compress_size > start:
                raise BadZipFile("Invalid member extent")
            info.CRC = crc
            info.extract_version = version & 255
            info.flag_bits = flags
            info.compress_type = method
            self.directory.append(info)
        if f.tell() != start + size:
            raise BadZipFile("Incorrect ZIP directory length")

    def close(self):
        try:
            super().close()
        finally:
            if getattr(self, "db", None) is not None:
                self.db.close()
                self.db = None
                self.work.cleanup()
