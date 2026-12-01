from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SpecialTokens:
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    unk_id: int = 3


class ByteTokenizer:
    """Deterministic UTF-8 byte-level tokenizer with zero external dependencies."""

    def __init__(self, vocab_size: int = 512) -> None:
        if vocab_size < 260:
            raise ValueError("vocab_size must be >= 260 (4 special tokens + 256 byte tokens)")
        self.vocab_size = vocab_size
        self.special = SpecialTokens()
        self._byte_offset = 4

    @property
    def pad_token_id(self) -> int:
        return self.special.pad_id

    @property
    def bos_token_id(self) -> int:
        return self.special.bos_id

    @property
    def eos_token_id(self) -> int:
        return self.special.eos_id

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = False) -> list[int]:
        tokens = self.encode_bytes(text.encode("utf-8", errors="replace"))
        if add_bos:
            tokens.insert(0, self.special.bos_id)
        if add_eos:
            tokens.append(self.special.eos_id)
        return tokens

    def encode_bytes(self, data: bytes) -> list[int]:
        """Encode a byte window, which may start or end inside a UTF-8 character."""
        return [self._byte_offset + byte for byte in data]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        raw = bytearray()
        for tid in token_ids:
            if tid < self._byte_offset:
                if not skip_special_tokens:
                    if tid == self.special.bos_id:
                        raw.extend(b"<bos>")
                    elif tid == self.special.eos_id:
                        raw.extend(b"<eos>")
                    elif tid == self.special.pad_id:
                        raw.extend(b"<pad>")
                    else:
                        raw.extend(b"<unk>")
                continue
            byte_val = tid - self._byte_offset
            if 0 <= byte_val < 256:
                raw.append(byte_val)
            else:
                # Reserved extended token id; emit placeholder symbol
                raw.extend(f"<{tid}>".encode("ascii"))
        return raw.decode("utf-8", errors="replace")
