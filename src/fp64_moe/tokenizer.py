from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal, get_args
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

    def decoder(self, prompt_ids: Iterable[int] = ()) -> Callable[[list[int]], str]:
        """Create a decoder for the continuation of one prompt."""
        return self.decode

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        raise NotImplementedError


class ByteTokenizer(Tokenizer):
    """Deterministic UTF-8 byte-level tokenizer with zero external dependencies."""

    name = "byte"

    def __init__(self, vocab_size: int = 512) -> None:
        if vocab_size < 260:
            raise ValueError("vocab_size must be >= 260 (4 special tokens + 256 byte tokens)")
        self.vocab_size = vocab_size
        self._byte_offset = 4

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

    def encode_chunk(self, text: str, figures: bool = False, *,
                     replace_with_question: bool = False) -> tuple[list[int], bool]:
        """Encode a text chunk and return the shift state for the next chunk."""
        tokens = []
        for char in text:
            approximation = _approximate_ita2(char)
            if approximation is None:
                if not replace_with_question:
                    tokens.append(self.special.unk_id)
                    continue
                # Binary ITA2 has no equivalent of the model's unknown token.
                approximation = "?"
            for symbol in approximation:
                code = _ITA2_MAPS[figures].get(symbol)
                if code is None:
                    figures = not figures
                    tokens.append(self._figures if figures else self._letters)
                    code = _ITA2_MAPS[figures][symbol]
                tokens.append(self._offset + code)
        return tokens, figures

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = False) -> list[int]:
        tokens, _ = self.encode_chunk(text)
        if add_bos:
            tokens.insert(0, self.bos_token_id)
        if add_eos:
            tokens.append(self.eos_token_id)
        return tokens

    def decoder(self, prompt_ids: Iterable[int] = (), *,
                skip_special_tokens: bool = True) -> Callable[[list[int]], str]:
        figures = False
        # Seed continuation decoding with the shift left by the prompt.
        for token in prompt_ids:
            if token == self._figures:
                figures = True
            elif token in (self._letters, self.bos_token_id):
                figures = False

        def decode_chunk(token_ids: list[int]) -> str:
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

        return decode_chunk

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return self.decoder(skip_special_tokens=skip_special_tokens)(token_ids)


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

    def decoder(self, prompt_ids: Iterable[int] = ()) -> Callable[[list[int]], str]:
        escaped = False
        for code in prompt_ids:
            escaped = not escaped and code == ESCAPE

        def decode_chunk(token_ids: list[int]) -> str:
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

        return decode_chunk

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return self.decoder()(token_ids)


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
