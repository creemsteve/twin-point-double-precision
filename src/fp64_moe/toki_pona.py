"""TP4 v1 text codes and streaming corpus framing."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from bisect import bisect_right
from collections.abc import Callable, Iterable, Iterator
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from struct import Struct
from typing import BinaryIO

import numpy as np

DIRECT = "aeijklmnopstuw "
PUNCTUATION = ".,\n"
ESCAPE = 15
TOKI_PONA_SUFFIX = ".tp4"
TOKI_PONA_VOCAB_SIZE = 16
TOKI_PONA_PROMPT = "toki pona li"
_MAGIC = b"TP4\x01"
_HEADER = Struct(">4sQ")
_CODES = {char: bytes([code]) for code, char in enumerate(DIRECT)}
_CODES.update({char.upper(): code for char, code in tuple(_CODES.items())})
_CODES.update({char: bytes([ESCAPE, code]) for code, char in enumerate(PUNCTUATION)})
# Map supported ASCII chars to 0..15 Latin-1 codepoints and unsupported Latin-1 chars to
# a non-Latin-1 sentinel (\u0100) so encode("latin-1") rejects any unsupported char in C.
_ENCODE_TABLE = str.maketrans({
    cp: (_CODES[chr(cp)].decode("latin-1") if chr(cp) in _CODES else "\u0100")
    for cp in range(256)
})
_HIGH = bytes(value >> 4 for value in range(256))
_LOW = bytes(value & 15 for value in range(256))
_ESCAPED_HIGH_LIMIT = len(PUNCTUATION) << 4
_ESCAPED_LOW_LIMIT = (ESCAPE << 4) + len(PUNCTUATION)


def encode_codes(text: str) -> bytes:
    """Encode Latin Toki Pona text with case folding and LF line endings."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    try:
        return text.translate(_ENCODE_TABLE).encode("latin-1")
    except UnicodeEncodeError:
        for char in text:
            if char not in _CODES:
                raise ValueError(f"Unsupported TP4 character {char!r}.") from None
        raise


def _unpack(data: bytes) -> bytes:
    codes = bytearray(2 * len(data))
    codes[::2] = data.translate(_HIGH)
    codes[1::2] = data.translate(_LOW)
    return bytes(codes)


class TP4Writer:
    """Write one frame, retaining at most one nibble between chunks."""

    def __init__(self, output: BinaryIO) -> None:
        self.output = output
        self.start = output.tell()
        output.write(_HEADER.pack(_MAGIC, 0))
        self.count = 0
        self.pending = b""
        self._escaped = False
        self._finished = False

    def write_codes(self, codes: bytes) -> None:
        if self._finished:
            raise ValueError("Cannot write to a finished TP4 frame.")
        values = np.frombuffer(codes, dtype=np.uint8)
        if not values.size:
            return
        if np.any(values >= TOKI_PONA_VOCAB_SIZE):
            raise ValueError("TP4 codes must be between 0 and 15.")
        # Validate escape pairs (15 followed by 0..2) before mutating state or writing.
        if self._escaped and int(values[0]) >= len(PUNCTUATION):
            raise ValueError("Invalid TP4 punctuation escape.")
        sub = values[1:] if self._escaped else values
        if sub.size > 1 and np.any((sub[:-1] == ESCAPE) & (sub[1:] >= len(PUNCTUATION))):
            raise ValueError("Invalid TP4 punctuation escape.")
        next_escaped = bool(sub.size and int(sub[-1]) == ESCAPE)

        # Pack an odd-chunk boundary directly without copying the full codes buffer.
        if self.pending:
            self.output.write(bytes([(self.pending[0] << 4) | int(values[0])]))
            rest = values[1:]
        else:
            rest = values
        paired = len(rest) & ~1
        if paired:
            # The first code occupies the high nibble. Carry any trailing odd code forward.
            self.output.write(((rest[:paired:2] << 4) | rest[1:paired:2]).tobytes())
        self.pending = bytes([int(rest[-1])]) if (len(rest) & 1) else b""
        self.count += len(codes)
        self._escaped = next_escaped

    def finish(self) -> int:
        if self._finished:
            return _HEADER.size + (self.count + 1) // 2
        if self._escaped:
            raise ValueError("Incomplete TP4 punctuation escape.")
        if self.pending:
            self.output.write(bytes([self.pending[0] << 4]))
            self.pending = b""
        end = self.output.tell()
        self.output.seek(self.start)
        self.output.write(_HEADER.pack(_MAGIC, self.count))
        self.output.seek(end)
        self._finished = True
        return end - self.start


def _iter_payloads(read: Callable[[int], bytes], size: int, chunk_bytes: int,
                   on_frame: Callable[[int], None] | None = None) -> Iterator[tuple[bytes, bool]]:
    """Yield validated packed chunks and flag the unused nibble on odd frames."""
    if size < _HEADER.size:
        raise ValueError("Missing TP4 frame header.")
    if chunk_bytes <= 0:
        raise ValueError("TP4 chunk size must be positive.")
    while size:
        header = read(min(size, _HEADER.size))
        if len(header) != _HEADER.size:
            raise ValueError("Truncated TP4 frame header.")
        magic, count = _HEADER.unpack(header)
        payload = (count + 1) // 2
        if magic != _MAGIC or payload + _HEADER.size > size:
            raise ValueError("Invalid or truncated TP4 frame.")
        if on_frame is not None:
            on_frame(count)
        size -= _HEADER.size + payload
        escaped = False
        while payload:
            length = min(payload, chunk_bytes)
            data = read(length)
            if len(data) != length:
                raise ValueError("Truncated TP4 payload.")
            payload -= length
            padded = not payload and count % 2 == 1
            if padded and data[-1] & 15:
                raise ValueError("Nonzero TP4 padding nibble.")
            # An escape can be in the high nibble (same byte), the low nibble
            # (next byte), or the final nibble of the preceding chunk.
            values = np.frombuffer(data, dtype=np.uint8)
            if ((escaped and data[0] >= _ESCAPED_HIGH_LIMIT)
                    or np.any(values >= _ESCAPED_LOW_LIMIT)
                    or np.any(((values[:-1] & 15) == ESCAPE) & (values[1:] >= _ESCAPED_HIGH_LIMIT))):
                raise ValueError("Invalid TP4 punctuation escape.")
            escaped = (data[-1] >> 4 if padded else data[-1] & 15) == ESCAPE
            # Reject a trailing escape before yielding the final payload chunk.
            if not payload and escaped:
                raise ValueError("Incomplete TP4 punctuation escape.")
            yield data, padded


def iter_tp4_codes(read: Callable[[int], bytes], size: int, chunk_bytes: int) -> Iterator[bytes]:
    """Validate and unpack a stream of complete TP4 frames in bounded chunks."""
    for packed, padded in _iter_payloads(read, size, chunk_bytes):
        codes = _unpack(packed)
        yield codes[:-1] if padded else codes


@dataclass(frozen=True, slots=True)
class _TP4Frame:
    token_start: int
    byte_start: int
    count: int


@dataclass(frozen=True, slots=True)
class TP4Index:
    """Validated logical token and physical payload offsets for each frame."""

    frames: tuple[_TP4Frame, ...] = ()
    count: int = 0
    size: int = 0

    def with_appended_frames(self, counts: Iterable[int]) -> TP4Index:
        """Extend an index with the token counts of known valid complete frames."""
        frames = list(self.frames)
        tokens, size = self.count, self.size
        for count in counts:
            byte_start = size + _HEADER.size
            frames.append(_TP4Frame(tokens, byte_start, count))
            tokens += count
            size = byte_start + (count + 1) // 2
        return TP4Index(tuple(frames), tokens, size)


def index_tp4(source: BinaryIO, size: int, chunk_bytes: int, *,
              report: Callable[[int], None] | None = None,
              digest: Callable[[bytes], None] | None = None) -> TP4Index:
    """Validate the original packed payload without materializing unpacked tokens."""
    source.seek(0)
    counts: list[int] = []
    scanned = 0
    if report is not None:
        report(scanned)

    def read(length: int) -> bytes:
        nonlocal scanned
        data = source.read(length)
        scanned += len(data)
        if digest is not None:
            digest(data)
        if report is not None:
            report(scanned)
        return data

    for _ in _iter_payloads(read, size, chunk_bytes, counts.append):
        pass
    return TP4Index().with_appended_frames(counts)


def _cache_path(path: Path, cache_dir: Path) -> Path:
    key = hashlib.sha256(os.fsencode(path.resolve())).hexdigest()
    return cache_dir / f"{key}.json"


def _file_identity(snapshot: os.stat_result) -> list[int]:
    return [snapshot.st_dev, snapshot.st_ino, snapshot.st_size, snapshot.st_mtime_ns, snapshot.st_ctime_ns]


def _headers_match(source: BinaryIO, index: TP4Index) -> bool:
    # Odd and even frame lengths can occupy the same number of packed bytes.
    # Confirm the cached logical counts against the original headers before seeking by token.
    for frame in index.frames:
        source.seek(frame.byte_start - _HEADER.size)
        if source.read(_HEADER.size) != _HEADER.pack(_MAGIC, frame.count):
            return False
    return True


def cached_tp4_index(source: BinaryIO, path: Path, snapshot: os.stat_result, chunk_bytes: int, *,
                     cache_dir: Path | None = None, report: Callable[[int], None] | None = None) -> TP4Index:
    """Validate an unseen file, or reuse the frame index for an unchanged snapshot."""
    identity = _file_identity(snapshot)
    if _file_identity(os.fstat(source.fileno())) != identity:
        raise ValueError("The TP4 corpus changed before validation.")
    cached = None
    if cache_dir is not None:
        try:
            metadata = json.loads(_cache_path(path, cache_dir).read_text(encoding="utf-8"))
            if (isinstance(metadata, dict) and metadata.get("version") == 1
                    and metadata.get("identity") == identity):
                counts = metadata.get("counts")
                if (isinstance(counts, list) and counts
                        and all(type(count) is int and 0 <= count < 2**64 for count in counts)):
                    cached = TP4Index().with_appended_frames(counts)
        except (OSError, ValueError):
            # Invalid or unavailable cache entries are rebuilt from the original file.
            pass
    if cached is not None and cached.size == snapshot.st_size and _headers_match(source, cached):
        if _file_identity(os.fstat(source.fileno())) != identity:
            raise ValueError("The TP4 corpus changed during validation.")
        if report is not None:
            report(cached.size)
        return cached
    index = index_tp4(source, snapshot.st_size, chunk_bytes, report=report)
    if _file_identity(os.fstat(source.fileno())) != identity:
        raise ValueError("The TP4 corpus changed during validation.")
    save_tp4_index(path, snapshot, index, cache_dir)
    return index


def save_tp4_index(path: Path, snapshot: os.stat_result, index: TP4Index, cache_dir: Path | None) -> None:
    """Cache frame lengths for this file identity without exposing partial writes."""
    if cache_dir is None or index.size != snapshot.st_size:
        return
    temporary = None
    try:
        target = _cache_path(path, cache_dir)
        cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=cache_dir, delete=False) as output:
            temporary = Path(output.name)
            json.dump({"version": 1, "identity": _file_identity(snapshot),
                       "counts": [frame.count for frame in index.frames]}, output)
        temporary.replace(target)
    except OSError:
        # A disposable index can always be regenerated from the packed file.
        pass
    finally:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)


class TP4TokenReader:
    """Read logical token windows across validated packed TP4 frames."""

    def __init__(self, source: BinaryIO, count: int | TP4Index) -> None:
        self.source = source
        index = count if isinstance(count, TP4Index) else TP4Index().with_appended_frames((count,))
        self.count = index.count
        self._frames = tuple(frame for frame in index.frames if frame.count)
        self._starts = tuple(frame.token_start for frame in self._frames)
        self.position = 0

    def seek(self, position: int) -> None:
        if position < 0:
            raise ValueError("TP4 token position must be nonnegative.")
        self.position = position

    def tell(self) -> int:
        return self.position

    def read(self, size: int) -> bytes:
        remaining = max(0, min(size, self.count - self.position))
        result = bytearray()
        while remaining:
            frame = self._frames[bisect_right(self._starts, self.position) - 1]
            frame_offset = self.position - frame.token_start
            offset, skip = divmod(frame_offset, 2)
            length = min(remaining, frame.count - frame_offset)
            self.source.seek(frame.byte_start + offset)
            packed_length = (skip + length + 1) // 2
            packed = self.source.read(packed_length)
            if len(packed) != packed_length:
                raise ValueError("The TP4 corpus changed after validation.")
            result.extend(_unpack(packed)[skip:skip + length])
            self.position += length
            remaining -= length
        return bytes(result)
