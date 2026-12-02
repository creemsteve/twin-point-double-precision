"""Local training workflow and pipe protocol for the native macOS studio."""

from __future__ import annotations

import argparse
import codecs
import hashlib
import io
import json
import logging
import math
import os
import platform
import stat
import sys
import tempfile
import time
import uuid
from bisect import bisect_right
from concurrent.futures import CancelledError
from collections.abc import Callable, Iterator
from contextlib import ExitStack, closing, contextmanager, suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Lock, Thread
from typing import BinaryIO, Literal

import numpy as np
from pydantic import BaseModel, Field, ValidationError, model_validator

from .backend import backend_info
from .config import ModelConfig, MoEConfig, Precision
from .input_formats import (
    BINARY_CORPUS_SUFFIXES, COMPRESSED_SUFFIXES, DOCUMENT_SUFFIXES, ITA2_SUFFIX, extract_text, is_supported_input, unicode_bom,
)
from .model import FP64MoETransformer
from .ops import cross_entropy_loss
from .speculative import autoregressive_generate
from .tokenizer import (
    ITA2_CODE_OFFSET, ITA2_FIGURES_SHIFT, ITA2_LETTERS_SHIFT, ITA2_VOCAB_SIZE,
    ITA2Tokenizer, TokenizerName, create_tokenizer,
)
from .toki_pona import TOKI_PONA_SUFFIX, TP4TokenReader, TP4Writer, encode_codes, iter_tp4_codes
from .train import FP64AdamW, train_step

MAX_DATA_BYTES = 2 * 1024 * 1024
DATA_CHUNK_BYTES = 1024 * 1024
CORPUS_FORMATS: dict[TokenizerName, tuple[str, str]] = {
    "byte": (".txt", "UTF-8 text"),
    "ita2": (ITA2_SUFFIX, "Binary ITA2"),
    "toki-pona": (TOKI_PONA_SUFFIX, "Packed Toki Pona"),
}
ACTIVE = frozenset({"preparing", "training", "stopping", "saving"})
LOGGER = logging.getLogger(__name__)

SAMPLE_TEXT = """The morning begins by the harbor.
The boats wait quietly by the pier.
The wind moves gently across the water.
The gulls circle slowly above the bay.
The lighthouse shines brightly after dark.
The keeper walks along the shore.

The bus brings the keeper down to the docks before sunrise.
She carries a small notebook in her coat. On calm days she writes
down the names of the boats as they leave the harbor. The first
boat takes blue nets out to sea. The second boat follows a line
of gulls toward the point. A third boat stays to mend its sail.

At noon the clouds drift over the bay. A painter sits near the
pier and mixes gray and blue. She paints the water first and then
adds the boats. The little waves leave white lines against the
shore. By the time she washes her brushes the sun has returned.

In the afternoon the wind turns toward the water. The keeper
climbs the stairs and opens the windows at the top of the tower.
She hears a bell across the bay. Below her the tide moves slowly
across the sand. Two children follow the edge of the water and
look for shells beside the rocks.

The evening settles over the harbor. The boats return quietly to
the pier. One brings a basket of fish. Another brings a story
about a seal that followed it home. The gulls rest above the bay.
The keeper takes a final look at the shore before turning on the
lamp. Across the water its light passes over the painted boats.

Late at night a narrow boat crosses the bay. The lighthouse
shows it the way between the rocks and the pier. The wind is
quiet and the water is still. By morning the boat will be gone.
"""

TOKI_PONA_SAMPLE = """tenpo suno la, jan li tawa telo.
ona li lukin e tomo tawa lon telo.
waso li tawa kon sewi. telo li tawa lili.
jan li kute e kalama pi telo lili.

tenpo pimeja la, jan li kama lon tomo.
ona li toki e ni. telo li pona tawa mi.
suno li weka. mun li lon sewi.
jan li lape lon tomo ona.
"""


# The picker and training use the same byte vocabulary so their parameter counts agree.
STUDIO_VOCAB_SIZE = 260

PRESETS = {
    "practice": ModelConfig.tiny_draft,
    "tiny": ModelConfig.tiny_target,
    "small": ModelConfig.small_target,
    "small_draft": ModelConfig.small_draft,
    "medium": lambda vocab_size=STUDIO_VOCAB_SIZE, seed=42: ModelConfig(
        name="fp64-moe-medium-target", vocab_size=vocab_size, hidden_dim=512,
        num_layers=8, num_heads=8, num_kv_heads=4, max_seq_len=2048,
        moe=MoEConfig(num_experts=16, num_experts_per_tok=2, num_shared_experts=2,
                      expert_hidden_dim=768), seed=seed,
    ),
    "large": lambda vocab_size=STUDIO_VOCAB_SIZE, seed=42: ModelConfig(
        name="fp64-moe-large-target", vocab_size=vocab_size, hidden_dim=1024,
        num_layers=12, num_heads=16, num_kv_heads=8, max_seq_len=2048,
        moe=MoEConfig(num_experts=32, num_experts_per_tok=4, num_shared_experts=2,
                      expert_hidden_dim=1536), seed=seed,
    ),
}
def parameter_counts(config: ModelConfig) -> tuple[int, int]:
    """Count model parameters from tensor shapes without allocating model weights."""
    hidden = config.hidden_dim
    kv_width = config.num_kv_heads * config.head_dim
    per_layer = 2 * hidden * hidden + 2 * hidden * kv_width + 2 * hidden
    if config.moe is None:
        per_layer += 3 * hidden * config.dense_intermediate_dim
    else:
        moe = config.moe
        shared_width = moe.shared_expert_hidden_dim or moe.expert_hidden_dim
        per_layer += moe.num_experts * hidden
        per_layer += 3 * hidden * moe.expert_hidden_dim * moe.num_experts
        per_layer += 3 * hidden * shared_width * moe.num_shared_experts
    total = config.vocab_size * hidden + hidden + config.num_layers * per_layer
    if not config.tie_word_embeddings:
        total += config.vocab_size * hidden
    inactive = 0 if config.moe is None else (
        config.num_layers * (config.moe.num_experts - config.moe.num_experts_per_tok)
        * 3 * hidden * config.moe.expert_hidden_dim
    )
    return total, total - inactive


def hardware_guidance(total_parameters: int, precision: Precision = "fp64") -> str:
    """Give a conservative RAM tier for weights, gradients, and AdamW state."""
    # Weights, gradients, three AdamW state arrays, scratch buffers, and the OS all need RAM.
    config = ModelConfig(precision=precision)
    bytes_per_parameter = config.parameter_dtype.itemsize + 7 * config.compute_dtype.itemsize
    required_bytes = total_parameters * bytes_per_parameter + 2 * 1024**3
    tiers_gb = (4, 8, 16, 32, 64, 128, 256)
    ram_gb = next((tier for tier in tiers_gb if required_bytes <= tier * 1024**3), 256)
    cpu_cores = 16 if ram_gb >= 64 else 8 if ram_gb >= 16 else 4
    return f"Suggested hardware: {cpu_cores}+ CPU cores · {ram_gb} GB RAM · GPU optional"


def custom_model_config(*, hidden_dim: int = 128, layers: int = 4, experts: int = 8,
                        experts_per_tok: int = 2, vocab_size: int = STUDIO_VOCAB_SIZE,
                        seed: int = 42) -> ModelConfig:
    """Build a validated custom MoE using dimensions supported by the studio controls."""
    return ModelConfig(
        name="fp64-moe-custom",
        vocab_size=vocab_size,
        hidden_dim=hidden_dim,
        num_layers=layers,
        num_heads=hidden_dim // 32,
        num_kv_heads=max(1, (hidden_dim // 32) // 2) if (hidden_dim // 32) % 2 == 0 else 1,
        max_seq_len=1024,
        moe=MoEConfig(
            num_experts=experts,
            num_experts_per_tok=experts_per_tok,
            num_shared_experts=1,
            expert_hidden_dim=hidden_dim * 3 // 2,
        ),
        seed=seed,
    )


class TrainingSettings(BaseModel):
    source: Literal["sample", "custom", "file", "corpus"] = "sample"
    text: str = Field(default="", max_length=MAX_DATA_BYTES)
    file_path: Path | None = None
    input_paths: tuple[Path, ...] = ()
    precision: Precision = "fp64"
    tokenizer: TokenizerName = "byte"
    preset: Literal["practice", "tiny", "small", "small_draft", "medium", "large", "custom"] = "practice"
    custom_hidden_dim: int = Field(default=128, ge=32, le=1024, multiple_of=32)
    custom_layers: int = Field(default=4, ge=1, le=24)
    custom_experts: int = Field(default=8, ge=2, le=64)
    custom_experts_per_tok: int = Field(default=2, ge=1, le=64)
    # Keep a positive step count without imposing an arbitrary maximum run length.
    steps: int = Field(default=60, ge=1)
    # None preserves the original automatic schedule. The first and last steps always validate.
    validation_interval: int | None = Field(default=None, ge=1)
    # Match the longest built-in model window so longer studio runs are not rejected here.
    context: int = Field(default=32, ge=8, le=2048)
    batch_size: int = Field(default=2, ge=1, le=8)
    learning_rate: float = Field(default=0.001, ge=0.00001, le=0.01)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)

    @model_validator(mode="after")
    def validate_custom_routing(self) -> TrainingSettings:
        if self.preset == "custom" and self.custom_experts_per_tok > self.custom_experts:
            raise ValueError("Routed experts per token cannot exceed the total expert count.")
        return self


class SampleRequest(BaseModel):
    run_id: str
    prompt: str = Field(min_length=1, max_length=256)


@dataclass(frozen=True)
class InputProgress:
    stage: str
    files: int = 0
    path: Path | None = None
    processed_bytes: int = 0
    total_bytes: int = 0


@dataclass
class Run:
    id: str
    summary: dict
    status: str = "preparing"
    history: list[dict] = field(default_factory=list)
    cancel: Event = field(default_factory=Event)
    started_at: float = field(default_factory=time.monotonic)
    elapsed: float | None = None
    scanned_bytes: int = 0
    input_progress: InputProgress | None = None
    stage_seconds: dict[str, float] = field(default_factory=dict)
    active_stage: tuple[str, float] | None = None
    checkpoint: Path | None = None
    error: str | None = None


def _hardware() -> dict:
    native = backend_info()
    # NumPy also handles matrix products in the analytical backward pass.
    try:
        blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"]
    except (KeyError, TypeError, AttributeError):
        blas = "unknown"
    return {
        "architecture": platform.machine(),
        "platform": "macOS" if platform.system() == "Darwin" else platform.system(),
        "cores": os.cpu_count(),
        "native": native["simd_backend"] if native["native_loaded"] else None,
        "accelerate": native["accelerate_enabled"] or "accelerate" in blas.lower(),
        "neon": native["neon_enabled"],
        "numpy_blas": blas,
    }


def _check_dataset_size(size: int, window: int) -> None:
    minimum = 2 * window
    if size < minimum:
        raise ValueError(f"Add text or reduce context. This context needs at least {minimum} UTF-8 bytes.")


def _raise_walk_error(error: OSError) -> None:
    raise error


def _input_files(paths: tuple[Path, ...], cancel: Event) -> Iterator[Path]:
    """Expand directory sources in a stable order and check for cancellation during discovery."""
    for source in paths:
        if cancel.is_set():
            return
        source = source.expanduser().resolve(strict=True)
        if not source.is_dir():
            yield source
            continue
        found = False
        # Follow explicitly selected paths, but skip symlinks encountered inside folders.
        for folder, directories, names in os.walk(source, onerror=_raise_walk_error):
            directories.sort()
            for name in sorted(names):
                if cancel.is_set():
                    return
                path = Path(folder) / name
                if is_supported_input(path) and not path.is_symlink():
                    found = True
                    yield path
            if cancel.is_set():
                return
        if not found:
            raise ValueError(f"No supported training files found in {source}.")


class _FileCorpus:
    """Expose multiple files as a seekable byte corpus with a newline between files."""

    def __init__(self, paths: tuple[Path, ...], cancel: Event, *, pdf_cache: Path | None = None,
                 progress: Callable[[InputProgress], None] | None = None):
        self.files: list[tuple[Path, os.stat_result]] = []
        self.sources: list[tuple[Path, os.stat_result]] = []
        self.starts: list[int] = []
        self.size = 0
        self.position = 0
        self._index = -1
        self._data: BinaryIO | None = None
        self.scan_cache_path: Path | None = None
        with ExitStack() as cleanup:
            self._prepare(paths, cancel, cleanup, pdf_cache, progress)
            self._cleanup = cleanup.pop_all()

    @staticmethod
    def _pdf_cache_path(cache: Path, path: Path, source: os.stat_result) -> Path:
        from pypdf import __version__ as parser_version

        # Include both extraction format and file identity so edits and replacements miss.
        identity = ("pdf-text-v1", parser_version, str(path), source.st_dev, source.st_ino,
                    source.st_size, source.st_mtime_ns, source.st_ctime_ns)
        key = hashlib.sha256(repr(identity).encode("utf-8", errors="surrogatepass")).hexdigest()
        return cache / f"{key}.utf8"

    def _prepare(self, paths: tuple[Path, ...], cancel: Event, cleanup: ExitStack,
                 pdf_cache: Path | None, progress: Callable[[InputProgress], None] | None) -> None:
        seen: set[Path] = set()
        scratch = None
        if progress is not None:
            progress(InputProgress("discovering"))
        for path in _input_files(paths, cancel):
            if path in seen:
                continue
            if progress is not None:
                progress(InputProgress("importing", len(self.files), path, self.size))
            before = path.stat()
            if not stat.S_ISREG(before.st_mode):
                raise ValueError(f"Choose a regular training file. Cannot use {path}.")
            seen.add(path)
            original = (path, before)
            with self._open_checked(path, before) as source:
                if path.suffix.lower() not in BINARY_CORPUS_SUFFIXES and (
                    path.suffix.lower() in DOCUMENT_SUFFIXES | COMPRESSED_SUFFIXES or unicode_bom(source.peek(4))
                ):
                    cache_path = (self._pdf_cache_path(pdf_cache, path, before)
                                  if pdf_cache is not None and path.suffix.lower() == ".pdf" else None)
                    extracted = cache_path
                    if cache_path is None or cache_path.is_symlink() or not cache_path.is_file():
                        # Stage to a private temporary file. A cache on an unavailable
                        # directory or filesystem falls back to the normal scratch corpus.
                        output = None
                        if cache_path is not None:
                            with suppress(OSError):
                                cache_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                                output = tempfile.NamedTemporaryFile(dir=cache_path.parent, delete=False)
                        if output is None:
                            if scratch is None:
                                scratch = Path(cleanup.enter_context(
                                    tempfile.TemporaryDirectory(prefix="fp64-inputs-")))
                            extracted = scratch / f"{len(self.files)}.txt"
                            output = extracted.open("wb")
                        else:
                            extracted = Path(output.name)
                            cleanup.callback(extracted.unlink, missing_ok=True)
                        with output:
                            extract_text(path, source, output, cancel)
                        if cancel.is_set():
                            return
                        self._check_unchanged(path, before, os.fstat(source.fileno()))
                        self._check_unchanged(path, before, path.stat())
                        if cache_path is not None and extracted.parent == cache_path.parent:
                            # Publish atomically without replacing a file another run may be reading.
                            try:
                                os.link(extracted, cache_path)
                            except FileExistsError:
                                if cache_path.is_file() and not cache_path.is_symlink():
                                    extracted = cache_path
                            except OSError:
                                pass
                            else:
                                extracted = cache_path
                    self._check_unchanged(path, before, os.fstat(source.fileno()))
                    self._check_unchanged(path, before, path.stat())
                    assert extracted is not None
                    path, before = extracted, extracted.stat()
            self.sources.append(original)
            if self.files:
                self.size += 1
            self.starts.append(self.size)
            self.files.append((path, before))
            self.size += before.st_size
            if progress is not None:
                progress(InputProgress("discovering", len(self.files), processed_bytes=self.size))

        # A scan summary is safe to reuse only for the exact extracted corpus from one PDF.
        if len(self.files) == 1 and len(self.sources) == 1 and pdf_cache is not None:
            source_path, source_stat = self.sources[0]
            expected_pdf_text = self._pdf_cache_path(pdf_cache, source_path, source_stat)
            if self.files[0][0] == expected_pdf_text:
                self.scan_cache_path = expected_pdf_text.with_suffix(".scan.json")

    def cached_scan_split(self, window: int) -> int | None:
        """Reuse a prior UTF-8 scan for a large, unchanged, cached single-PDF corpus."""
        if self.scan_cache_path is None or self.size <= 10 * window:
            return None
        try:
            metadata = json.loads(self.scan_cache_path.read_text(encoding="utf-8"))
            _, current = self.files[0]
            if not isinstance(metadata, dict):
                return None
            cached_split = int(metadata["split"])
            if (
                metadata.get("version") == 1
                and metadata.get("size") == current.st_size == self.size
                and metadata.get("inode") == current.st_ino
                and metadata.get("mtime_ns") == current.st_mtime_ns
                and metadata.get("ctime_ns") == current.st_ctime_ns
                and window <= cached_split <= self.size - window
            ):
                return cached_split
        except (OSError, ValueError, TypeError, KeyError):
            return None
        return None

    def save_scan_split(self, split: int, window: int) -> None:
        """Persist scan results atomically so later runs can skip reading the full PDF text."""
        if self.scan_cache_path is None or self.size <= 10 * window:
            return
        path, current = self.files[0]
        metadata = {
            "version": 1,
            "size": current.st_size,
            "inode": current.st_ino,
            "mtime_ns": current.st_mtime_ns,
            "ctime_ns": current.st_ctime_ns,
            "split": split,
        }
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.scan_cache_path.parent,
                prefix=f".{self.scan_cache_path.name}.", delete=False,
            ) as output:
                temporary = Path(output.name)
                json.dump(metadata, output, separators=(",", ":"))
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, self.scan_cache_path)
        except OSError:
            # Cache writes are optional; the validated scan result remains usable this run.
            if temporary is not None:
                with suppress(OSError):
                    temporary.unlink(missing_ok=True)

    @staticmethod
    def _check_unchanged(path: Path, before: os.stat_result, after: os.stat_result) -> None:
        if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns
        ):
            raise ValueError(f"The training file changed during the run: {path}")

    @classmethod
    def _open_checked(cls, path: Path, before: os.stat_result) -> BinaryIO:
        # Avoid blocking if a file was replaced by a pipe.
        nonblocking = getattr(os, "O_NONBLOCK", 0)
        data = open(path, "rb", opener=lambda name, flags: os.open(name, flags | nonblocking))
        try:
            cls._check_unchanged(path, before, os.fstat(data.fileno()))
        except BaseException:
            data.close()
            raise
        return data

    def _open(self, index: int) -> BinaryIO:
        if self._data is None or index != self._index:
            if self._data is not None:
                self._data.close()
                self._data = None
            path, before = self.files[index]
            self._data = self._open_checked(path, before)
            self._index = index
        return self._data

    def seek(self, position: int) -> None:
        self.position = position

    def file_at(self, position: int) -> Path:
        # A separator belongs to the preceding file for UTF-8 error reporting.
        return self.sources[bisect_right(self.starts, position) - 1][0]

    def read(self, size: int) -> bytes:
        end = min(self.position + size, self.size)
        result = bytearray()
        while self.position < end:
            index = bisect_right(self.starts, self.position) - 1
            path, before = self.files[index]
            offset = self.position - self.starts[index]
            if offset == before.st_size:
                result.append(ord("\n"))
                self.position += 1
                continue
            count = min(end - self.position, before.st_size - offset)
            data = self._open(index)
            data.seek(offset)
            chunk = data.read(count)
            if len(chunk) != count:
                raise ValueError(f"The training file changed during the run: {path}")
            result.extend(chunk)
            self.position += count
        return bytes(result)

    def binary_spans(self, suffix: str) -> Iterator[tuple[int, int, Path]]:
        """Locate binary files of one format in the combined stream, excluding separator bytes."""
        for start, (path, info) in zip(self.starts, self.sources):
            if path.suffix.lower() == suffix:
                yield start, start + info.st_size, path

    def validate(self, cancel: Event) -> None:
        for path, before in self.sources:
            if cancel.is_set():
                return
            self._check_unchanged(path, before, path.stat())

    def close(self) -> None:
        try:
            if self._data is not None:
                self._data.close()
                self._data = None
        finally:
            self._cleanup.close()


def _require_matching_corpus(corpus: _FileCorpus, allowed_suffix: str = "") -> None:
    for suffix, label in ((ITA2_SUFFIX, "ITA2"), (TOKI_PONA_SUFFIX, "Toki Pona")):
        if suffix != allowed_suffix:
            binary = next(corpus.binary_spans(suffix), None)
            if binary is not None:
                raise ValueError(f"Select the {label} text encoding to use this corpus: {binary[2]}")


# The file stores standard code values. Only the model stream uses the vocabulary offset.
_ITA2_TO_IDS = bytes.maketrans(bytes(range(32)), bytes(range(ITA2_CODE_OFFSET, ITA2_VOCAB_SIZE)))
_IDS_TO_ITA2 = bytes.maketrans(bytes(range(ITA2_CODE_OFFSET, ITA2_VOCAB_SIZE)), bytes(range(32)))


def _write_ita2_stream(data: BinaryIO | _FileCorpus, size: int, output: BinaryIO,
                       cancel: Event, progress: Callable[[int], None], *, raw: bool = False) -> int:
    """Convert text and existing ITA2 files to a continuous, bounded stream."""
    tokenizer = ITA2Tokenizer()
    figures = False
    has_content = False
    scanned = 0

    def read_chunk(end: int) -> bytes:
        nonlocal scanned
        if cancel.is_set():
            raise CancelledError
        chunk = data.read(min(DATA_CHUNK_BYTES, end - scanned))
        if not chunk:
            raise ValueError("The training file changed during the run. Choose a stable file and try again.")
        scanned += len(chunk)
        return chunk

    def write_text(end: int) -> None:
        nonlocal figures, has_content
        decoder = codecs.getincrementaldecoder("utf-8")()
        while scanned < end:
            offset = scanned - len(decoder.getstate()[0])
            try:
                chunk = decoder.decode(read_chunk(end), final=scanned == end)
            except UnicodeDecodeError as exc:
                path = f" Affected file: {data.file_at(offset + exc.start)}" if isinstance(data, _FileCorpus) else ""
                raise ValueError(f"Save the input as UTF-8 plain text and try again.{path}") from exc
            has_content = has_content or bool(chunk.strip())
            ids, figures = tokenizer.encode_chunk(chunk, figures, replace_with_question=raw)
            encoded = bytes(ids)
            output.write(encoded.translate(_IDS_TO_ITA2) if raw else encoded)
            progress(scanned)

    spans = data.binary_spans(ITA2_SUFFIX) if isinstance(data, _FileCorpus) else ()
    for start, end, path in spans:
        write_text(start)
        if start == end:
            continue
        # Each binary source begins in Letters mode. Keep its original codes and
        # insert a reset when the preceding source left the stream in Figures mode.
        if figures:
            shift = bytes([ITA2_LETTERS_SHIFT])
            output.write(shift if raw else shift.translate(_ITA2_TO_IDS))
            figures = False
        while scanned < end:
            chunk = read_chunk(end)
            if max(chunk) >= 32:
                raise ValueError(f"Invalid ITA2 data in {path}. Expected one code (0–31) per byte.")
            letters = chunk.rfind(bytes([ITA2_LETTERS_SHIFT]))
            figures_shift = chunk.rfind(bytes([ITA2_FIGURES_SHIFT]))
            if max(letters, figures_shift) >= 0:
                figures = figures_shift > letters
            output.write(chunk if raw else chunk.translate(_ITA2_TO_IDS))
            has_content = True
            progress(scanned)
    write_text(size)
    if cancel.is_set():
        raise CancelledError
    if not has_content or output.tell() == 0:
        raise ValueError("Choose inputs that contain some text or ITA2 codes.")
    return output.tell()


def _write_tp4_stream(data: BinaryIO | _FileCorpus, size: int, output: BinaryIO,
                      cancel: Event, progress: Callable[[int], None]) -> tuple[int, int]:
    """Build one packed frame from text and/or existing TP4 sources."""
    writer = TP4Writer(output)
    scanned = 0
    has_content = False

    def read(count: int) -> bytes:
        nonlocal scanned
        if cancel.is_set():
            raise CancelledError
        chunk = data.read(count)
        if len(chunk) != count:
            raise ValueError("The training file changed during the run. Choose a stable file and try again.")
        scanned += count
        return chunk

    def write_text(end: int) -> None:
        nonlocal has_content
        # Preserve CRLF handling across chunk boundaries, including one-byte reads.
        decoder = io.IncrementalNewlineDecoder(codecs.getincrementaldecoder("utf-8")(), translate=True)
        while scanned < end:
            offset = scanned
            try:
                text = decoder.decode(read(min(DATA_CHUNK_BYTES, end - scanned)), final=scanned == end)
                writer.write_codes(encode_codes(text))
            except ValueError as exc:
                path = f" Affected file: {data.file_at(offset)}" if isinstance(data, _FileCorpus) else ""
                raise ValueError(f"{exc}{path}") from exc
            has_content = has_content or bool(text.strip())
            progress(scanned)

    spans = data.binary_spans(TOKI_PONA_SUFFIX) if isinstance(data, _FileCorpus) else ()
    for start, end, path in spans:
        write_text(start)
        try:
            for codes in iter_tp4_codes(read, end - start, DATA_CHUNK_BYTES):
                writer.write_codes(codes)
                has_content = has_content or bool(codes)
                progress(scanned)
        except ValueError as exc:
            raise ValueError(f"{exc} Affected file: {path}") from exc
    write_text(size)
    if not has_content:
        raise ValueError("Choose inputs that contain some text.")
    return writer.count, writer.finish()


def _append_corpus(staged: Path, destination: Path, corpus: _FileCorpus, written: int,
                   cancel: Event, progress: Callable[[InputProgress], None], *, suffix: str) -> int:
    if not destination.is_file():
        raise ValueError("Choose an existing corpus file to append to.")

    nonblocking = getattr(os, "O_NONBLOCK", 0)
    with (
        open(destination, "r+b", buffering=0, opener=lambda name, flags: os.open(name, flags | nonblocking)) as output,
        staged.open("rb") as additions,
    ):
        original = os.fstat(output.fileno())
        if not stat.S_ISREG(original.st_mode) or not os.path.samestat(original, destination.stat()):
            raise ValueError(f"The corpus changed before the append: {destination}")
        # Serialize Studio appends, including rollback. Closing the file releases the lock.
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(output.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(output.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

        original = os.fstat(output.fileno())
        if any(os.path.samestat(original, source) for _, source in corpus.sources):
            raise ValueError("Choose a corpus destination outside the input files.")
        if suffix not in BINARY_CORPUS_SUFFIXES and unicode_bom(output.read(4)):
            raise ValueError("Choose an existing UTF-8 corpus to append to.")
        output.seek(0, os.SEEK_END)
        # New exports start in Letters mode. LF is valid in either mode, so reset
        # after the separator without scanning the existing binary corpus for shifts.
        separator = b""
        if suffix == TOKI_PONA_SUFFIX:
            # A separate newline frame keeps the preceding frame and its padding intact.
            output.seek(0)
            for _ in iter_tp4_codes(output.read, original.st_size, DATA_CHUNK_BYTES):
                if cancel.is_set():
                    raise CancelledError
            frame = io.BytesIO()
            writer = TP4Writer(frame)
            writer.write_codes(encode_codes("\n"))
            writer.finish()
            separator = frame.getvalue()
        elif original.st_size:
            separator = bytes([2, ITA2_LETTERS_SHIFT]) if suffix == ITA2_SUFFIX else b"\n"
        total = len(separator) + written
        progress(InputProgress("appending", len(corpus.files), destination, 0, total))
        if cancel.is_set():
            raise CancelledError
        appended = 0
        try:
            while appended < total:
                chunk = separator if appended < len(separator) else additions.read(DATA_CHUNK_BYTES)
                if not chunk or output.write(chunk) != len(chunk):
                    raise OSError(f"Could not finish writing to {destination}.")
                appended += len(chunk)
                progress(InputProgress("appending", len(corpus.files), destination, appended, total))
                if cancel.is_set():
                    raise CancelledError
            os.fsync(output.fileno())
            if not os.path.samestat(original, destination.stat()):
                raise ValueError(f"The corpus was replaced during the append: {destination}")
            if cancel.is_set():
                raise CancelledError
        except BaseException:
            # Discard only this append on cancellation or write errors, including partial writes.
            output.truncate(original.st_size)
            raise
    return appended


def export_corpus(paths: tuple[Path, ...], destination: Path, cancel: Event, *,
                  pdf_cache: Path, progress: Callable[[InputProgress], None],
                  tokenizer_name: str = "byte", append: bool = False) -> InputProgress:
    """Write an ordered UTF-8, ITA2, or TP4 corpus, optionally appending in place."""
    create_tokenizer(tokenizer_name)
    binary_suffix = {"ita2": ITA2_SUFFIX, "toki-pona": TOKI_PONA_SUFFIX}.get(tokenizer_name)
    suffix = destination.suffix.lower()
    if binary_suffix is not None and suffix != binary_suffix:
        raise ValueError(f"Use the {binary_suffix} extension for the selected encoding.")
    if binary_suffix is None and suffix in BINARY_CORPUS_SUFFIXES:
        raise ValueError("Choose a text extension for a UTF-8 corpus.")
    if append and binary_suffix is None and suffix != ".txt":
        raise ValueError("Choose a UTF-8 .txt corpus to append to.")
    with closing(_FileCorpus(paths, cancel, pdf_cache=pdf_cache, progress=progress)) as corpus:
        if cancel.is_set():
            raise CancelledError
        if destination.resolve() in {path.resolve() for path, _ in corpus.sources}:
            raise ValueError("Choose a corpus destination outside the input files.")
        _require_matching_corpus(corpus, suffix)

        def report(processed: int) -> None:
            progress(InputProgress("writing", len(corpus.files),
                                   processed_bytes=processed, total_bytes=corpus.size))

        # Stage beside the destination so cancellation and validation errors preserve existing files.
        with tempfile.TemporaryDirectory(prefix=".fp64-corpus-", dir=destination.parent) as scratch:
            staged = Path(scratch) / "corpus.tmp"
            with staged.open("wb") as output:
                report(0)
                if suffix == TOKI_PONA_SUFFIX:
                    _, written = _write_tp4_stream(corpus, corpus.size, output, cancel, report)
                elif suffix == ITA2_SUFFIX:
                    written = _write_ita2_stream(corpus, corpus.size, output, cancel, report, raw=True)
                else:
                    decoder = codecs.getincrementaldecoder("utf-8")()
                    has_text = False
                    while corpus.position < corpus.size:
                        if cancel.is_set():
                            raise CancelledError
                        offset = corpus.position - len(decoder.getstate()[0])
                        chunk = corpus.read(DATA_CHUNK_BYTES)
                        try:
                            decoded = decoder.decode(chunk, final=corpus.position == corpus.size)
                        except UnicodeDecodeError as exc:
                            path = corpus.file_at(offset + exc.start)
                            raise ValueError(f"Save this input as UTF-8 plain text and try again: {path}") from exc
                        has_text = has_text or bool(decoded.strip())
                        output.write(chunk)
                        report(corpus.position)
                    if not has_text:
                        raise ValueError("Choose inputs that contain some text.")
                    written = output.tell()
            corpus.validate(cancel)
            if cancel.is_set():
                raise CancelledError
            if append:
                written = _append_corpus(staged, destination, corpus, written, cancel, progress, suffix=suffix)
            else:
                staged.replace(destination)
        return InputProgress("complete", len(corpus.files), destination, written, written)


def _read_windows(data: BinaryIO | _FileCorpus | TP4TokenReader, token_offset: int,
                  starts: np.ndarray, window: int) -> np.ndarray:
    batch = np.empty((len(starts), window), dtype=np.int64)
    for index, start in enumerate(starts):
        data.seek(int(start))
        excerpt = data.read(window)
        if len(excerpt) != window:
            raise ValueError("The training file changed during the run. Choose a stable file and try again.")
        # UTF-8 bytes need the byte-token offset. Binary corpus readers return token IDs.
        batch[index] = np.frombuffer(excerpt, dtype=np.uint8).astype(np.int64) + token_offset
    return batch


class TrainingStudio:
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.lock = Lock()
        self.run: Run | None = None
        self.worker: Thread | None = None

    def snapshot(self) -> dict | None:
        with self.lock:
            run = self.run
            if run is None:
                return None
            durations = run.stage_seconds.copy()
            if run.active_stage is not None:
                stage, started = run.active_stage
                durations[stage] = durations.get(stage, 0.0) + time.monotonic() - started
            return {
                "stage_seconds": durations,
                "active_stage": run.active_stage[0] if run.active_stage else None,
                "id": run.id,
                "status": run.status,
                "settings": run.summary,
                "history": run.history.copy(),
                "scanned_bytes": run.scanned_bytes,
                "input_progress": vars(run.input_progress) | {
                    "path": str(run.input_progress.path) if run.input_progress.path else None
                } if run.input_progress else None,
                "elapsed": run.elapsed if run.elapsed is not None else time.monotonic() - run.started_at,
                "checkpoint": str(run.checkpoint) if run.checkpoint else None,
                "error": run.error,
            }

    def start(self, settings: TrainingSettings) -> dict:
        dataset: bytes | tuple[Path, ...]
        byte_count = None
        if settings.source == "file":
            # Keep accepting the original single-file setting used by pipe clients.
            legacy = (settings.file_path,) if settings.file_path is not None else ()
            dataset = legacy + settings.input_paths
            if not dataset:
                raise ValueError("Add training files or folders in Input Data before training.")
        elif settings.source == "corpus":
            if settings.file_path is None:
                raise ValueError("Choose a corpus file before training.")
            path = settings.file_path.expanduser().resolve()
            suffix, label = CORPUS_FORMATS[settings.tokenizer]
            if path.suffix.lower() != suffix:
                raise ValueError(f"Choose a {label} ({suffix}) corpus for the selected text encoding.")
            if not path.is_file():
                raise ValueError(f"Choose an existing corpus file. Cannot use {path}.")
            # Pass only the chosen corpus to the existing disk-backed training reader.
            dataset = (path,)
        else:
            if settings.source == "sample":
                source_text = TOKI_PONA_SAMPLE if settings.tokenizer == "toki-pona" else SAMPLE_TEXT
            else:
                source_text = settings.text
            if not source_text.strip():
                raise ValueError("Add some text before training.")
            try:
                dataset = source_text.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise ValueError("Paste valid UTF-8 text.") from exc
            byte_count = len(dataset)
            if byte_count > MAX_DATA_BYTES:
                raise ValueError("Paste 2 MiB of text or less, or add files in Input Data.")
            if settings.tokenizer == "byte":
                _check_dataset_size(byte_count, settings.context + 1)

        with self.lock:
            if self.run and self.run.status in ACTIVE:
                raise ValueError("Training is already running.")
            summary = settings.model_dump(exclude={"text", "file_path", "input_paths"})
            if byte_count is not None:
                summary["dataset_bytes"] = byte_count
            run = Run(id=uuid.uuid4().hex, summary=summary)
            self.run = run
            self.worker = Thread(target=self._train, args=(run, settings, dataset), name="fp64-training")
            self.worker.start()
        return {"id": run.id}

    def stop(self, run_id: str) -> None:
        with self.lock:
            run = self.run
            if run is None or run.id != run_id:
                raise ValueError("This run is no longer available.")
            if run.status in {"preparing", "training", "stopping"}:
                run.cancel.set()
                run.status = "stopping"

    def shutdown(self) -> None:
        with self.lock:
            if self.run and self.run.status in {"preparing", "training", "stopping"}:
                self.run.cancel.set()
            worker = self.worker
        if worker:
            worker.join()

    def _finish(self, run: Run, status: str, *, error: str | None = None) -> None:
        with self.lock:
            run.status = status
            run.error = error
            run.elapsed = time.monotonic() - run.started_at

    @contextmanager
    def _time_stage(self, run: Run, stage: str) -> Iterator[None]:
        # Hold the lock only for bookkeeping so Studio can show elapsed time during each stage.
        with self.lock:
            started = time.monotonic()
            run.active_stage = (stage, started)
        try:
            yield
        finally:
            with self.lock:
                duration = time.monotonic() - started
                run.stage_seconds[stage] = run.stage_seconds.get(stage, 0.0) + duration
                run.active_stage = None

    def _scan_dataset(self, data: BinaryIO | _FileCorpus, size: int, window: int, run: Run) -> int | None:
        # Find the nearest eligible newline while validating UTF-8 in a single bounded pass.
        split = min(size * 9 // 10, size - window)
        tolerance = size // 20
        first_split = max(window, split - tolerance)
        last_split = min(size - window, split + tolerance)
        nearest = (tolerance + 1, split)
        decoder = codecs.getincrementaldecoder("utf-8")()
        has_text = False
        scanned = 0
        pending = 0
        try:
            while scanned < size:
                if run.cancel.is_set():
                    return None
                chunk = data.read(min(DATA_CHUNK_BYTES, size - scanned))
                if not chunk:
                    raise ValueError("The training file changed during the run. Choose a stable file and try again.")
                pending = len(decoder.getstate()[0])
                decoded = decoder.decode(chunk, final=scanned + len(chunk) == size)
                if not has_text:
                    has_text = bool(decoded.strip())

                # Check at most one newline on each side of the desired split per chunk.
                start = max(0, first_split - 1 - scanned)
                end = min(len(chunk), last_split - scanned)
                if start < end:
                    middle = min(end, max(start, split - scanned))
                    for index in (chunk.rfind(b"\n", start, middle), chunk.find(b"\n", middle, end)):
                        if index >= 0:
                            candidate = scanned + index + 1
                            nearest = min(nearest, (abs(candidate - split), candidate))
                scanned += len(chunk)
                with self.lock:
                    run.scanned_bytes = scanned
        except UnicodeDecodeError as exc:
            path = f" Affected file: {data.file_at(scanned - pending + exc.start)}" if isinstance(data, _FileCorpus) else ""
            raise ValueError(f"Save the training file as UTF-8 plain text and try again.{path}") from exc
        if not has_text:
            raise ValueError("Choose a training file that contains some text.")
        return nearest[1]

    def _fit(self, run: Run, settings: TrainingSettings,
             data: BinaryIO | _FileCorpus, size: int,
             cached_split: int | None = None) -> FP64MoETransformer | None:
        window = settings.context + 1
        if isinstance(data, _FileCorpus):
            allowed = {"ita2": ITA2_SUFFIX, "toki-pona": TOKI_PONA_SUFFIX}.get(settings.tokenizer, "")
            _require_matching_corpus(data, allowed)
        if settings.tokenizer != "byte":
            # Keep the corpus on disk. TP4 windows unpack only the bytes needed
            # by the batch, even when a window starts on a low nibble.
            with tempfile.TemporaryFile() as tokens:
                with self._time_stage(run, "scan"):
                    if settings.tokenizer == "ita2":
                        token_count = self._encode_ita2_corpus(data, size, tokens, run)
                    else:
                        token_count = self._encode_corpus(data, size, tokens, run, "toki-pona")
                if token_count is None or run.cancel.is_set():
                    return None
                if token_count < 2 * window:
                    label = "TP4" if settings.tokenizer == "toki-pona" else "ITA2"
                    raise ValueError(f"Add text or reduce context. This context needs at least {2 * window} {label} tokens.")
                split = min(token_count * 9 // 10, token_count - window)
                source = TP4TokenReader(tokens, token_count) if settings.tokenizer == "toki-pona" else tokens
                return self._fit_windows(run, settings, source, token_count, split, token_offset=0)

        _check_dataset_size(size, window)
        with self._time_stage(run, "scan"):
            if cached_split is None:
                split = self._scan_dataset(data, size, window, run)
                if split is not None and isinstance(data, _FileCorpus):
                    data.save_scan_split(split, window)
            else:
                # Report a completed scan stage while reusing the previously validated corpus.
                split = cached_split
                with self.lock:
                    run.scanned_bytes = size
        if split is None or run.cancel.is_set():
            return None

        return self._fit_windows(run, settings, data, size, split, token_offset=4)

    def _encode_ita2_corpus(self, data: BinaryIO | _FileCorpus, size: int,
                           tokens: BinaryIO, run: Run) -> int | None:
        return self._encode_corpus(data, size, tokens, run, "ita2")

    def _encode_corpus(self, data: BinaryIO | _FileCorpus, size: int, tokens: BinaryIO,
                       run: Run, tokenizer: TokenizerName) -> int | None:
        def report(scanned: int) -> None:
            with self.lock:
                run.scanned_bytes = scanned

        try:
            if tokenizer == "toki-pona":
                count, _ = _write_tp4_stream(data, size, tokens, run.cancel, report)
                return count
            return _write_ita2_stream(data, size, tokens, run.cancel, report)
        except CancelledError:
            return None

    def _fit_windows(self, run: Run, settings: TrainingSettings, data: BinaryIO | _FileCorpus | TP4TokenReader,
                     size: int, split: int, *, token_offset: int) -> FP64MoETransformer | None:
        window = settings.context + 1
        vocab_size = create_tokenizer(settings.tokenizer).vocab_size
        if settings.preset == "custom":
            if settings.custom_experts_per_tok > settings.custom_experts:
                raise ValueError("Routed experts per token cannot exceed the total expert count.")
            # The fixed width choices keep attention head counts and RoPE dimensions valid.
            config = custom_model_config(
                hidden_dim=settings.custom_hidden_dim, layers=settings.custom_layers,
                experts=settings.custom_experts, experts_per_tok=settings.custom_experts_per_tok,
                seed=settings.seed, vocab_size=vocab_size,
            )
        else:
            config = PRESETS[settings.preset](vocab_size=vocab_size, seed=settings.seed)
        # Small and practice presets default to 1024 positions; extend their RoPE tables and
        # KV caches when a longer training context is requested (up to the studio limit).
        config.precision = settings.precision
        config.max_seq_len = max(config.max_seq_len, settings.context)
        config.tokenizer = settings.tokenizer
        rng = np.random.default_rng(settings.seed)
        last_start = size - split - window
        # Integer spacing preserves offsets even in very large files.
        intervals = min(3, last_start)
        denominator = max(1, intervals)
        validation_starts = np.array(
            [split + i * last_start // denominator for i in range(intervals + 1)], dtype=np.int64
        )
        held_out = _read_windows(data, token_offset, validation_starts, window)
        with self._time_stage(run, "setup"):
            model = FP64MoETransformer(config)
            optimizer = FP64AdamW(model.named_parameters(), lr=settings.learning_rate)

        with self.lock:
            unit = "bytes" if settings.tokenizer == "byte" else "tokens"
            run.summary = dict(run.summary, parameters=model.parameter_count(),
                               **{f"training_{unit}": split, f"validation_{unit}": size - split})
            if not run.cancel.is_set():
                run.status = "training"

        interval = settings.validation_interval or max(1, settings.steps // 20)
        # Space saves across the run and cap interim snapshots at four.
        checkpoint_interval = math.ceil(settings.steps / 5)
        for step in range(1, settings.steps + 1):
            if run.cancel.is_set():
                break
            with self._time_stage(run, "train"):
                started = time.monotonic()
                starts = rng.integers(0, split - window + 1, size=settings.batch_size)
                batch = _read_windows(data, token_offset, starts, window)
                result = train_step(model, optimizer, batch[:, :-1], batch[:, 1:])
                speed = settings.batch_size * settings.context / max(time.monotonic() - started, 1e-9)
            val_loss = None
            if not run.cancel.is_set() and (step == 1 or step % interval == 0 or step == settings.steps):
                with self._time_stage(run, "validation"):
                    predictions = model.forward(held_out[:, :-1]).logits
                    val_loss, _ = cross_entropy_loss(
                        predictions.reshape(-1, config.vocab_size), held_out[:, 1:]
                    )
            if not math.isfinite(result.ce_loss) or (val_loss is not None and not math.isfinite(val_loss)):
                raise ValueError("Loss became non-finite. Lower the learning rate and try again.")
            with self.lock:
                run.history.append({"step": step, "loss": result.ce_loss,
                                    "validation": val_loss, "tokens_per_second": speed})
            if step < settings.steps and step % checkpoint_interval == 0 and not run.cancel.is_set():
                self._save_checkpoint(run, settings, model, step=step)
        return model

    def _fit_files(self, run: Run, settings: TrainingSettings, paths: tuple[Path, ...]) -> FP64MoETransformer | None:
        def report(progress: InputProgress) -> None:
            with self.lock:
                run.input_progress = progress

        try:
            with self._time_stage(run, "import"):
                corpus = _FileCorpus(paths, run.cancel, pdf_cache=self.output_dir / ".pdf-text-cache", progress=report)
            with closing(corpus) as data:
                if run.cancel.is_set():
                    return None
                with self.lock:
                    run.summary = dict(run.summary, dataset_bytes=data.size)
                cached_split = data.cached_scan_split(settings.context + 1) if settings.tokenizer == "byte" else None
                model = self._fit(run, settings, data, data.size, cached_split=cached_split)
                data.validate(run.cancel)
                return model
        except OSError as exc:
            raise ValueError(f"Could not read the training inputs. Check that they are available and readable. {exc}") from exc

    def _save_checkpoint(self, run: Run, settings: TrainingSettings,
                         model: FP64MoETransformer, *, step: int | None = None) -> None:
        try:
            with self._time_stage(run, "checkpoint"):
                self.output_dir.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
                suffix = f"-step-{step:04d}" if step is not None else ""
                checkpoint = self.output_dir / f"{stamp}-{settings.preset}-{run.id[:8]}{suffix}"
                # Publish only after both files are written, leaving earlier snapshots intact.
                with tempfile.TemporaryDirectory(dir=self.output_dir) as temp:
                    model.save_checkpoint(Path(temp) / "model").rename(checkpoint)
                with self.lock:
                    run.checkpoint = checkpoint
        except OSError as exc:
            raise ValueError(
                f"Could not save the checkpoint. Check available disk space and folder permissions. {exc}"
            ) from exc

    def _train(self, run: Run, settings: TrainingSettings, dataset: bytes | tuple[Path, ...]) -> None:
        try:
            if run.cancel.is_set():
                self._finish(run, "cancelled")
                return
            if isinstance(dataset, bytes):
                with io.BytesIO(dataset) as data:
                    model = self._fit(run, settings, data, len(dataset))
            else:
                model = self._fit_files(run, settings, dataset)

            with self.lock:
                cancelled = run.cancel.is_set()
                if not cancelled:
                    # Once writing starts, report saving and finish the atomic checkpoint.
                    run.status = "saving"
            if cancelled or model is None:
                self._finish(run, "cancelled")
                return

            self._save_checkpoint(run, settings, model)
            self._finish(run, "complete")
        except Exception as exc:
            LOGGER.exception("Training Studio run failed")
            if isinstance(exc, ValueError):
                message = str(exc)
            else:
                message = "Training stopped unexpectedly. Try a new run with the starter settings."
            self._finish(run, "failed", error=message)

    def generate(self, request: SampleRequest) -> dict:
        with self.lock:
            run = self.run
            if run is None or run.id != request.run_id or run.checkpoint is None:
                raise ValueError("Complete a training run before trying a prompt.")
            checkpoint = run.checkpoint
        if not request.prompt.strip():
            raise ValueError("Enter a prompt with some text.")
        try:
            model = FP64MoETransformer.load_checkpoint(checkpoint)
        except OSError as exc:
            raise ValueError("The saved checkpoint could not be opened.") from exc
        tokenizer = create_tokenizer(model.config.tokenizer, model.config.vocab_size)
        prompt = tokenizer.encode(request.prompt)
        if len(prompt) + 80 > model.config.max_seq_len:
            raise ValueError("Shorten the prompt to leave room for a continuation.")
        generated, _ = autoregressive_generate(model, prompt, max_new_tokens=80, temperature=0.7,
                                                top_k=16, seed=42, eos_token_id=tokenizer.eos_token_id)
        return {"text": tokenizer.decoder(prompt)(generated)}


def serve_pipes(output_dir: Path) -> None:
    """Read one JSON request per line. Closing stdin stops the current run."""
    studio = TrainingStudio(output_dir.expanduser().resolve())
    try:
        for line in sys.stdin:
            request_id = None
            try:
                request = json.loads(line)
                request_id = request["id"]
                command = request["command"]
                payload = request.get("payload")
                if command == "details":
                    result = {
                        "hardware": _hardware(),
                        "defaults": TrainingSettings().model_dump(exclude={"text", "file_path", "input_paths"}),
                        "sample_preview": SAMPLE_TEXT.splitlines()[:4],
                        "sample_bytes": len(SAMPLE_TEXT.encode("utf-8")),
                        "max_data_bytes": MAX_DATA_BYTES,
                        "output_dir": str(studio.output_dir),
                    }
                elif command == "snapshot":
                    result = studio.snapshot()
                elif command == "start":
                    result = studio.start(TrainingSettings.model_validate(payload))
                elif command == "stop":
                    studio.stop(payload["run_id"])
                    result = None
                elif command == "generate":
                    result = studio.generate(SampleRequest.model_validate(payload))
                else:
                    raise ValueError("Unknown training command.")
                response = {"id": request_id, "result": result}
            except ValidationError as exc:
                issue = exc.errors(include_input=False)[0]
                field = str(issue["loc"][-1]) if issue["loc"] else "Settings"
                response = {"id": request_id, "error": f"{field.replace('_', ' ').capitalize()}: {issue['msg']}"}
            except (ValueError, KeyError, TypeError) as exc:
                response = {"id": request_id, "error": str(exc)}
            except Exception:
                LOGGER.exception("Training Studio command failed")
                response = {"id": request_id, "error": "The training worker could not finish that action."}
            # The native app reads stdout as a protocol. Diagnostics go to stderr.
            print(json.dumps(response, allow_nan=False), flush=True)
    finally:
        studio.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Training worker for the native Twin Point app")
    parser.add_argument("--output-dir", type=Path, required=True)
    serve_pipes(parser.parse_args().output_dir)
