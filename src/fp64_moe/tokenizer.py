from __future__ import annotations

import codecs
import functools
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, get_args
from unicodedata import category, normalize

from .toki_pona import DIRECT, ESCAPE, PUNCTUATION, TOKI_PONA_VOCAB_SIZE, encode_codes


TokenizerName = Literal["byte", "ita2", "toki-pona"]
TOKENIZERS = get_args(TokenizerName)
ITA2_VOCAB_SIZE = 36
ITA2_CODE_OFFSET = 4
ITA2_LETTERS_SHIFT = 31
ITA2_FIGURES_SHIFT = 27


@dataclass(frozen=True)
class SpecialTokens:
    pad_id: int | None = 0
    bos_id: int | None = 1
    eos_id: int | None = 2
    unk_id: int | None = 3


class DecoderCallable(Protocol):
    def __call__(self, token_ids: Sequence[int], *, final: bool = False) -> str: ...


class Tokenizer:
    special = SpecialTokens()
    name: TokenizerName
    vocab_size: int

    @property
    def pad_token_id(self) -> int | None:
        return self.special.pad_id

    @property
    def bos_token_id(self) -> int | None:
        return self.special.bos_id

    @property
    def eos_token_id(self) -> int | None:
        return self.special.eos_id

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = False) -> list[int]:
        raise NotImplementedError

    def decoder(
        self,
        prompt_ids: Iterable[int] = (),
        *,
        skip_special_tokens: bool = True,
    ) -> DecoderCallable:
        """Create a decoder for the continuation of one prompt."""
        del prompt_ids

        def _decode(token_ids: Sequence[int], *, final: bool = False) -> str:
            del final
            return self.decode(list(token_ids), skip_special_tokens=skip_special_tokens)

        return _decode

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        raise NotImplementedError


class ByteTokenizer(Tokenizer):
    """Deterministic UTF-8 byte-level tokenizer with zero external dependencies."""

    name = "byte"
    _SPECIAL_NAMES = ("<pad>", "<bos>", "<eos>", "<unk>")
    _BYTE_TOKEN_IDS = tuple(range(4, 260))

    def __init__(self, vocab_size: int = 512) -> None:
        if vocab_size < 260:
            raise ValueError("vocab_size must be >= 260 (4 special tokens + 256 byte tokens)")
        self.vocab_size = vocab_size
        self._byte_offset = 4

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = False) -> list[int]:
        tokens = [self.special.bos_id] if add_bos else []
        tokens.extend(self.encode_bytes(text.encode("utf-8", errors="replace")))
        if add_eos:
            tokens.append(self.special.eos_id)
        return tokens

    def encode_bytes(self, data: bytes) -> list[int]:
        """Encode a byte window, which may start or end inside a UTF-8 character."""
        table = self._BYTE_TOKEN_IDS
        return [table[byte] for byte in data]

    def _decode_tokens(
        self,
        token_ids: Sequence[int],
        dec: codecs.IncrementalDecoder,
        skip_special_tokens: bool,
        *,
        final: bool = False,
    ) -> str:
        out: list[str] = []
        raw = bytearray()
        special_names = self._SPECIAL_NAMES

        def flush_raw(*, is_final: bool = False) -> None:
            if raw:
                # codecs.IncrementalDecoder accepts bytearray directly without copying to bytes.
                out.append(dec.decode(raw, final=False))
                raw.clear()
            if is_final:
                # Flush incomplete trailing UTF-8 bytes before non-byte tokens or end of stream.
                flushed = dec.decode(b"", final=True)
                if flushed:
                    out.append(flushed)

        for tid in token_ids:
            if 0 <= tid < self._byte_offset:
                # Always flush UTF-8 state at special-token boundaries so incomplete
                # bytes before <eos>/<pad> cannot glue onto bytes after them.
                flush_raw(is_final=True)
                if not skip_special_tokens:
                    out.append(special_names[tid])
                continue
            byte_val = tid - self._byte_offset
            if 0 <= byte_val < 256:
                raw.append(byte_val)
            else:
                # Reserved extended or negative token ID; flush UTF-8 state before placeholder.
                flush_raw(is_final=True)
                out.append(f"<{tid}>")
        flush_raw(is_final=final)
        return "".join(out)

    def decoder(
        self,
        prompt_ids: Iterable[int] = (),
        *,
        skip_special_tokens: bool = True,
    ) -> DecoderCallable:
        """Create a stateful incremental UTF-8 decoder for streaming chunks."""
        del prompt_ids
        dec = codecs.getincrementaldecoder("utf-8")("replace")

        def _decode(token_ids: Sequence[int], *, final: bool = False) -> str:
            return self._decode_tokens(token_ids, dec, skip_special_tokens, final=final)

        return _decode

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        dec = codecs.getincrementaldecoder("utf-8")("replace")
        return self._decode_tokens(token_ids, dec, skip_special_tokens, final=True)


# ITU-T S.1, Table 1. The first transmitted bit is the low bit.
# National-use figures and nonprinting controls have no text representation.
_ITA2_LETTERS = (
    "", "E", "\n", "A", " ", "S", "I", "U", "\r", "D", "R", "J", "N", "F", "C", "K",
    "T", "Z", "L", "W", "H", "Y", "P", "Q", "O", "B", "G", "", "M", "X", "V", "",
)
_ITA2_FIGURES = (
    "", "3", "\n", "-", " ", "'", "8", "7", "\r", "", "4", "", ",", "", ":", "(",
    "5", "+", ")", "2", "", "6", "0", "1", "9", "?", "", "", ".", "/", "=", "",
)
_ITA2_MAPS = tuple({char: code for code, char in enumerate(table) if char}
                   for table in (_ITA2_LETTERS, _ITA2_FIGURES))
_ITA2_CHARACTERS = _ITA2_MAPS[0].keys() | _ITA2_MAPS[1].keys()

# These forms either lack a Unicode decomposition or need an ITA2 substitute.
_ITA2_APPROXIMATIONS = {
    "‘": "'", "’": "'", "“": "'", "”": "'", '"': "'",
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-",
    "!": ".", ";": ":", "…": "...", "⁄": "/",
    "[": "(", "]": ")", "{": "(", "}": ")",
    "×": "X", "÷": "/", "·": ".", "•": "-", "_": "-",
    "Æ": "AE", "Œ": "OE", "Ø": "O", "Ł": "L", "Đ": "D", "Ð": "D",
    "Þ": "TH", "ẞ": "SS",
    "\t": " ", "\u2028": "\n", "\u2029": "\n",
}


@functools.lru_cache(maxsize=2048)
def _approximate_ita2(char: str) -> str | None:
    upper = char.upper()
    if upper in _ITA2_CHARACTERS:
        return upper
    if upper in _ITA2_APPROXIMATIONS:
        return _ITA2_APPROXIMATIONS[upper]

    # Decompose each character independently so the result is stable across
    # read boundaries, including when a combining accent arrives on its own.
    parts = []
    for part in normalize("NFKD", upper):
        if category(part).startswith("M"):
            continue
        part = part.upper()
        if part not in _ITA2_CHARACTERS:
            part = _ITA2_APPROXIMATIONS.get(part, part)
            if not all(symbol in _ITA2_CHARACTERS for symbol in part):
                return None
        parts.append(part)
    return "".join(parts)


class ITA2Tokenizer(Tokenizer):
    """ITA2 text tokenizer with four extra model tokens at IDs 0 through 3."""

    name = "ita2"
    vocab_size = ITA2_VOCAB_SIZE
    _offset = ITA2_CODE_OFFSET
    _letters = _offset + ITA2_LETTERS_SHIFT
    _figures = _offset + ITA2_FIGURES_SHIFT

    def _encode_into(
        self,
        text: str,
        tokens: list[int],
        figures: bool = False,
        *,
        replace_with_question: bool = False,
    ) -> bool:
        """Append encoded ITA2 tokens into `tokens` and return the final shift state."""
        # Hoist map tables outside the per-character loop to avoid repeated indexing.
        letters_map, figures_map = _ITA2_MAPS
        current_map = figures_map if figures else letters_map
        offset = self._offset
        unk_id = self.special.unk_id
        for char in text:
            approximation = _approximate_ita2(char)
            if approximation is None:
                if not replace_with_question:
                    tokens.append(unk_id)
                    continue
                # Binary ITA2 has no equivalent of the model's unknown token.
                approximation = "?"
            for symbol in approximation:
                code = current_map.get(symbol)
                if code is None:
                    figures = not figures
                    current_map = figures_map if figures else letters_map
                    tokens.append(self._figures if figures else self._letters)
                    code = current_map[symbol]
                tokens.append(offset + code)
        return figures

    def encode_chunk(self, text: str, figures: bool = False, *,
                     replace_with_question: bool = False) -> tuple[list[int], bool]:
        """Encode a text chunk and return the shift state for the next chunk."""
        tokens: list[int] = []
        figures = self._encode_into(text, tokens, figures, replace_with_question=replace_with_question)
        return tokens, figures

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = False) -> list[int]:
        tokens = [self.bos_token_id] if add_bos else []
        self._encode_into(text, tokens)
        if add_eos:
            tokens.append(self.eos_token_id)
        return tokens

    def decoder(self, prompt_ids: Iterable[int] = (), *,
                skip_special_tokens: bool = True) -> DecoderCallable:
        figures = False
        # Seed continuation decoding with the shift left by the prompt.
        for token in prompt_ids:
            if token == self._figures:
                figures = True
            elif token in (self._letters, self.bos_token_id):
                figures = False

        def _decode(token_ids: Sequence[int], *, final: bool = False) -> str:
            del final
            nonlocal figures
            chars = []
            for token in token_ids:
                if token == self._figures:
                    figures = True
                elif token == self._letters:
                    figures = False
                elif 0 <= token < self._offset:
                    if token == self.bos_token_id:
                        figures = False
                    if not skip_special_tokens:
                        chars.append(("<pad>", "<bos>", "<eos>", "<unk>")[token])
                    elif token == self.special.unk_id:
                        chars.append("�")
                elif self._offset <= token < self.vocab_size:
                    table = _ITA2_FIGURES if figures else _ITA2_LETTERS
                    chars.append(table[token - self._offset])
                else:
                    chars.append(f"<{token}>")
            return "".join(chars)

        return _decode

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return self.decoder(skip_special_tokens=skip_special_tokens)(token_ids, final=True)


class TokiPonaTokenizer(Tokenizer):
    """Use TP4 nibbles directly as the 16 model token IDs."""

    name = "toki-pona"
    vocab_size = TOKI_PONA_VOCAB_SIZE

    special = SpecialTokens(pad_id=None, bos_id=None, eos_id=None, unk_id=None)

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = False) -> list[int]:
        if add_eos:
            raise ValueError("TP4 has no standalone end-of-sequence token.")
        codes = list(encode_codes(text))
        # An empty generation prompt needs one context token. Nonempty prompts
        # already contain context, and each of the 16 IDs belongs to the encoding.
        return codes or ([DIRECT.index(" ")] if add_bos else [])

    def decoder(
        self,
        prompt_ids: Iterable[int] = (),
        *,
        skip_special_tokens: bool = True,
    ) -> DecoderCallable:
        del skip_special_tokens
        escaped = False
        for code in prompt_ids:
            escaped = not escaped and code == ESCAPE

        def _decode(token_ids: Sequence[int], *, final: bool = False) -> str:
            del final
            nonlocal escaped
            chars = []
            for code in token_ids:
                if escaped:
                    if 0 <= code < len(PUNCTUATION):
                        chars.append(PUNCTUATION[code])
                    # An unconstrained model can generate a reserved suffix.
                    escaped = False
                elif code == ESCAPE:
                    escaped = True
                elif 0 <= code < len(DIRECT):
                    chars.append(DIRECT[code])
            return "".join(chars)

        return _decode

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return self.decoder()(token_ids, final=True)


def create_tokenizer(name: TokenizerName, vocab_size: int | None = None) -> Tokenizer:
    if name == "byte":
        return ByteTokenizer(260 if vocab_size is None else vocab_size)
    if name == "ita2":
        if vocab_size is not None and vocab_size != ITA2_VOCAB_SIZE:
            raise ValueError(f"ITA2 requires a vocabulary of {ITA2_VOCAB_SIZE} tokens")
        return ITA2Tokenizer()
    if name == "toki-pona":
        if vocab_size is not None and vocab_size != TOKI_PONA_VOCAB_SIZE:
            raise ValueError(f"Toki Pona requires a vocabulary of {TOKI_PONA_VOCAB_SIZE} tokens")
        return TokiPonaTokenizer()
    raise ValueError(f"Unknown tokenizer: {name!r}")
