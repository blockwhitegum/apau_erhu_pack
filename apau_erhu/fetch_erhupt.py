"""Selectively stage ErhuPT members using HTTP byte ranges."""

import binascii
import io
import re
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from http.client import HTTPException
from pathlib import Path

ERHUPT_URL = "https://zenodo.org/records/4320991/files/ErhuPT.zip?download=1"
_CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)")
_CHUNK_BYTES = 1024 * 1024
_RETRY_STATUS = {408, 425, 429, 500, 502, 503, 504}


def _read_exact(stream, count: int) -> bytes:
    """Keep reading until the full range arrives, even after a short TLS read."""
    data = bytearray()
    while len(data) < count:
        block = stream.read(count - len(data))
        if not block:
            raise EOFError(f"Truncated HTTP range: read {len(data)} of {count} bytes")
        data.extend(block)
    return bytes(data)


class RangeZipReader(io.RawIOBase):
    """A seekable file for zipfile.ZipFile that fetches only the ranges it reads."""

    def __init__(self, url: str = ERHUPT_URL, *, opener=None, timeout: float = 30.0,
                 attempts: int = 4, backoff: float = 0.5):
        super().__init__()
        if attempts < 1:
            raise ValueError("attempts must be positive")
        self.url = url
        self.timeout = timeout
        self.attempts = attempts
        self.backoff = backoff
        self._open = opener if opener is not None else urllib.request.urlopen
        self._offset = 0
        self._size = None
        _, self._size = self._range(0, 0)

    def _request(self, start: int, end: int) -> tuple[bytes, int]:
        request = urllib.request.Request(self.url, headers={
            "Range": f"bytes={start}-{end}",
            "Accept-Encoding": "identity",
            "User-Agent": "apau-erhu/1.0",
        })
        with self._open(request, timeout=self.timeout) as response:
            if response.getcode() != 206:
                raise OSError(f"Expected HTTP 206 from range server, got {response.getcode()}")
            match = _CONTENT_RANGE.fullmatch(response.headers.get("Content-Range", ""))
            if match is None:
                raise OSError("Missing or invalid Content-Range")
            actual_start, actual_end, size = (int(field) for field in match.groups())
            if (actual_start, actual_end) != (start, end) or size <= end:
                raise OSError(f"Unexpected Content-Range: {match[0]}")
            if self._size is not None and size != self._size:
                raise OSError("The remote archive size changed between requests")
            if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                raise OSError("Expected an uncompressed HTTP byte range")
            return _read_exact(response, end - start + 1), size

    def _range(self, start: int, end: int) -> tuple[bytes, int]:
        for attempt in range(self.attempts):
            try:
                return self._request(start, end)
            except (OSError, EOFError, HTTPException) as exc:
                if isinstance(exc, urllib.error.HTTPError):
                    exc.close()
                    if exc.code not in _RETRY_STATUS:
                        raise
                if attempt + 1 == self.attempts:
                    raise OSError(f"Unable to fetch archive bytes {start}-{end}: {exc}") from exc
            time.sleep(self.backoff * 2 ** attempt)
        raise AssertionError("unreachable")

    def readable(self) -> bool:
        return not self.closed

    def seekable(self) -> bool:
        return not self.closed

    def tell(self) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed range reader")
        return self._offset

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed range reader")
        if whence == io.SEEK_CUR:
            offset += self._offset
        elif whence == io.SEEK_END:
            offset += self._size
        elif whence != io.SEEK_SET:
            raise ValueError(f"Invalid whence: {whence}")
        if offset < 0:
            raise ValueError("Cannot seek before the beginning of the archive")
        self._offset = offset
        return offset

    def read(self, size: int = -1) -> bytes:
        start = self.tell()
        stop = self._size if size < 0 else min(self._size, start + size)
        blocks = [
            self._range(cursor, min(cursor + _CHUNK_BYTES, stop) - 1)[0]
            for cursor in range(start, stop, _CHUNK_BYTES)
        ]
        data = b"".join(blocks)
        self._offset += len(data)
        return data

    def readinto(self, buffer) -> int:
        buffer = memoryview(buffer).cast("B")
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


def _verified_member(archive: zipfile.ZipFile, member: zipfile.ZipInfo) -> bytes:
    data = archive.read(member)
    if len(data) != member.file_size or binascii.crc32(data) & 0xFFFFFFFF != member.CRC:
        raise zipfile.BadZipFile(f"CRC32 or size mismatch for {member.filename}")
    return data


def fetch_assets(source_root: Path | str, *, url: str = ERHUPT_URL) -> list[Path]:
    """Fetch the 29 specified paths, validating each ZIP member before writing it."""
    from .build_u2_task import required_sources

    source_root = Path(source_root)
    paths = required_sources()
    with RangeZipReader(url) as reader, zipfile.ZipFile(reader) as archive:
        members = {}
        for source in paths:
            suffix = source.as_posix()
            matches = [
                item for item in archive.infolist()
                if not item.is_dir() and (item.filename == suffix or item.filename.endswith("/" + suffix))
            ]
            if len(matches) != 1:
                raise zipfile.BadZipFile(f"Expected one ZIP member for {suffix}, found {len(matches)}")
            members[source] = matches[0]
        for source, member in members.items():
            path = source_root / source
            if path.is_file():
                data = path.read_bytes()
                if len(data) == member.file_size and binascii.crc32(data) & 0xFFFFFFFF == member.CRC:
                    continue
            data = _verified_member(archive, member)
            path.parent.mkdir(parents=True, exist_ok=True)
            # Verify first and publish atomically so a retry can reuse complete staged WAVs.
            with tempfile.TemporaryDirectory(dir=path.parent, prefix=".erhupt-") as scratch:
                temporary = Path(scratch) / path.name
                temporary.write_bytes(data)
                temporary.replace(path)
    return [source_root / path for path in paths]
