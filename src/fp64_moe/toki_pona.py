"""TP4 v1 text codes and streaming corpus framing."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from struct import Struct
from typing import BinaryIO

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
_HIGH = bytes(value >> 4 for value in range(256))
_LOW = bytes(value & 15 for value in range(256))


def encode_codes(text: str) -> bytes:
    """Encode Latin Toki Pona text with case folding and LF line endings."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    try:
        return b"".join(_CODES[char] for char in text)
    except KeyError as exc:
        raise ValueError(f"Unsupported TP4 character {exc.args[0]!r}.") from exc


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

    def write_codes(self, codes: bytes) -> None:
        self.count += len(codes)
        codes = self.pending + codes
        self.output.write(bytes((high << 4) | low for high, low in zip(codes[::2], codes[1::2])))
        self.pending = codes[-1:] if len(codes) % 2 else b""

    def finish(self) -> int:
        if self.pending:
            self.output.write(bytes([self.pending[0] << 4]))
        end = self.output.tell()
        self.output.seek(self.start)
        self.output.write(_HEADER.pack(_MAGIC, self.count))
        self.output.seek(end)
        return end - self.start


def iter_tp4_codes(read: Callable[[int], bytes], size: int, chunk_bytes: int) -> Iterator[bytes]:
    """Validate and unpack a stream of complete TP4 frames in bounded chunks."""
    if size < _HEADER.size:
        raise ValueError("Missing TP4 frame header.")
    while size:
        header = read(min(size, _HEADER.size))
        if len(header) != _HEADER.size:
            raise ValueError("Truncated TP4 frame header.")
        magic, count = _HEADER.unpack(header)
        payload = (count + 1) // 2
        if magic != _MAGIC or payload + _HEADER.size > size:
            raise ValueError("Invalid or truncated TP4 frame.")
        size -= _HEADER.size + payload
        escaped = False
        while payload:
            length = min(payload, chunk_bytes)
            data = read(length)
            if len(data) != length:
                raise ValueError("Truncated TP4 payload.")
            payload -= length
            codes = _unpack(data)
            if not payload and count % 2:
                if codes[-1]:
                    raise ValueError("Nonzero TP4 padding nibble.")
                codes = codes[:-1]
            for code in codes:
                if escaped and code >= len(PUNCTUATION):
                    raise ValueError("Invalid TP4 punctuation escape.")
                escaped = not escaped and code == ESCAPE
            yield codes
        if escaped:
            raise ValueError("Incomplete TP4 punctuation escape.")


class TP4TokenReader:
    """Read logical token windows from a single validated, seekable TP4 frame."""

    def __init__(self, source: BinaryIO, count: int) -> None:
        self.source = source
        self.count = count
        self.position = 0

    def seek(self, position: int) -> None:
        self.position = position

    def read(self, size: int) -> bytes:
        size = max(0, min(size, self.count - self.position))
        if not size:
            return b""
        offset, skip = divmod(self.position, 2)
        self.source.seek(_HEADER.size + offset)
        codes = _unpack(self.source.read((skip + size + 1) // 2))[skip:skip + size]
        self.position += len(codes)
        return codes
