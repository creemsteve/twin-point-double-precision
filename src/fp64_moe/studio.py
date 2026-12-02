"""Local training workflow and pipe protocol for the native macOS studio."""

from __future__ import annotations

import argparse
import codecs
import errno
import hashlib
import importlib.util
import io
import json
import logging
import math
import os
import platform
import re
import stat
import sys
import tempfile
import time
import uuid
from bisect import bisect_right
from collections import OrderedDict
from concurrent.futures import CancelledError, ThreadPoolExecutor
from collections.abc import Callable, Iterator
from contextlib import ExitStack, closing, contextmanager, suppress
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Lock, Thread
from typing import BinaryIO, Literal

import numpy as np
from pydantic import BaseModel, Field, ValidationError, model_validator

from .attention import training_attention_query_rows
from .backend import BACKEND, backend_info
from .config import ModelConfig, MoEConfig, Precision, SpeculativeConfig
from .input_formats import (
    BINARY_CORPUS_SUFFIXES, COMPRESSED_SUFFIXES, DOCUMENT_SUFFIXES, ITA2_SUFFIX, extract_text, is_supported_input, unicode_bom,
)
from .model import FP64MoETransformer
from .ops import cross_entropy_loss
from .speculative import SpeculativeDecoder, autoregressive_generate
from .tokenizer import (
    ITA2_CODE_OFFSET, ITA2_FIGURES_SHIFT, ITA2_LETTERS_SHIFT, ITA2_VOCAB_SIZE,
    ITA2Tokenizer, TokenizerName, TokiPonaTokenizer, create_tokenizer,
)
from .toki_pona import (
    TOKI_PONA_PROMPT, TOKI_PONA_SUFFIX, TP4Index, TP4TokenReader, TP4Writer, cached_tp4_index, encode_codes,
    iter_tp4_codes, save_tp4_index,
)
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


def attention_workspace_bytes(config: ModelConfig, batch_size: int, context: int, *,
                              validation_batch_size: int = 0) -> int:
    """Estimate retained attention probabilities and score-sized work buffers."""
    rows = training_attention_query_rows(config, batch_size, context)
    dense_bytes = batch_size * config.num_heads * context**2 * config.compute_dtype.itemsize
    # Backward handles one layer at a time. Only the dense path retains probabilities for every layer.
    retained = config.num_layers * dense_bytes if rows == context else 0
    tile_bytes = batch_size * config.num_heads * rows * context * config.compute_dtype.itemsize
    # Evaluation uses dense attention, but releases each layer's scores before the next.
    validation_bytes = validation_batch_size * config.num_heads * context**2 * config.compute_dtype.itemsize
    return max(retained + 4 * tile_bytes, 4 * validation_bytes)


def hardware_guidance(total_parameters: int, precision: Precision = "fp64", *,
                      attention_bytes: int = 0) -> str:
    """Estimate RAM for model state, training scratch space, and attention."""
    # Weights, gradients, three AdamW state arrays, scratch buffers, and the OS all need RAM.
    config = ModelConfig(precision=precision)
    bytes_per_parameter = config.parameter_dtype.itemsize + 7 * config.compute_dtype.itemsize
    required_bytes = total_parameters * bytes_per_parameter + attention_bytes + 2 * 1024**3
    ram_gb = 4
    while required_bytes > ram_gb * 1024**3:
        ram_gb *= 2
    cpu_cores = 16 if ram_gb >= 64 else 8 if ram_gb >= 16 else 4
    return f"Suggested hardware: {cpu_cores}+ CPU cores · {ram_gb} GiB RAM · GPU optional"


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
    validation_path: Path | None = None
    precision: Precision = "fp64"
    tokenizer: TokenizerName = "byte"
    preset: Literal["practice", "tiny", "small", "small_draft", "medium", "large", "custom"] = "practice"
    training_backend: Literal["auto", "numpy", "torch"] = "auto"
    torch_device: str = "auto"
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
    max_new_tokens: int = Field(default=80, ge=1, le=2048)
    temperature: float = Field(default=0.7, ge=0.0, le=5.0)
    top_k: int = Field(default=16, ge=0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    seed: int | None = Field(default=42, ge=0)
    draft_checkpoint: Path | None = None
    use_speculative: bool = False
    draft_steps: int = Field(default=4, ge=1, le=32)
    adaptive_draft_steps: bool = True


@dataclass(frozen=True)
class InputProgress:
    stage: str
    files: int = 0
    path: Path | None = None
    processed_bytes: int = 0
    total_bytes: int = 0
    sources: tuple[Path, ...] = field(default=(), compare=False, repr=False)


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


def _probe_torch_runtime() -> dict:
    """Detect optional PyTorch and CUDA availability without failing when torch is absent."""
    if importlib.util.find_spec("torch") is None:
        return {"available": False, "version": None, "cuda_available": False, "cuda_count": 0}
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        cuda_count = int(torch.cuda.device_count()) if cuda_ok else 0
        return {
            "available": True,
            "version": str(getattr(torch, "__version__", "unknown")),
            "cuda_available": cuda_ok,
            "cuda_count": cuda_count,
        }
    except (ImportError, OSError, RuntimeError):
        return {"available": False, "version": None, "cuda_available": False, "cuda_count": 0}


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
        "avx2_fma": native["avx2_fma_enabled"],
        "int4_kernel": native["int4_cpu_kernel"],
        "cuda_device": native["cuda_device"],
        "cuda_devices": list(native["cuda_devices"]),
        "cuda_error": native["cuda_error"],
        "tpu_device": native["tpu_device"],
        "tpu_error": native["tpu_error"],
        "force_fallback": os.environ.get("FP64_MOE_DISABLE_NATIVE", "0") == "1",
        "torch": _probe_torch_runtime(),
        "numpy_blas": blas,
    }


def reload_backend(
    *,
    cuda_devices: str | None = None,
    tpu_device: str | None = None,
    force_fallback: bool | None = None,
) -> dict:
    """Apply accelerator environment settings, reload BACKEND, and return updated hardware info."""
    if cuda_devices is not None:
        cleaned_cuda = cuda_devices.strip()
        if cleaned_cuda:
            os.environ["FP64_MOE_CUDA_DEVICES"] = cleaned_cuda
        else:
            os.environ.pop("FP64_MOE_CUDA_DEVICES", None)
            os.environ.pop("FP64_MOE_CUDA_DEVICE", None)
    if tpu_device is not None:
        cleaned_tpu = tpu_device.strip()
        if cleaned_tpu:
            os.environ["FP64_MOE_TPU_DEVICE"] = cleaned_tpu
        else:
            os.environ.pop("FP64_MOE_TPU_DEVICE", None)
    if force_fallback is not None:
        os.environ["FP64_MOE_DISABLE_NATIVE"] = "1" if force_fallback else "0"
    BACKEND.reload()
    return _hardware()


def _check_dataset_size(size: int, window: int, *, separate_validation: bool = False) -> None:
    minimum = window if separate_validation else 2 * window
    if size < minimum:
        raise ValueError(f"Add text or reduce context. This context needs at least {minimum} UTF-8 bytes.")


def _raise_walk_error(error: OSError) -> None:
    raise error


_BENCHMARK_ARTIFACT = re.compile(r"(?:quac|triviaqa)-(?:report|answers|(?:answers-)?\d{8}-\d{6}-\d{6})\.json")


def _append_journal_path(destination: Path) -> Path:
    # Hash the name to keep the sibling journal below filename length limits.
    name = hashlib.sha256(os.fsencode(destination.name)).hexdigest()
    return destination.with_name(f".fp64-append-{name}.journal")


def _check_append_complete(resolved_path: Path) -> None:
    if os.path.lexists(_append_journal_path(resolved_path)):
        raise ValueError(f"Interrupted corpus append: {resolved_path}. Retry the append to recover the corpus.")


def _input_files(paths: tuple[Path, ...], cancel: Event, *, destination: Path | None = None) -> Iterator[Path]:
    """Expand directory sources in a stable order and check for cancellation during discovery."""
    output_info = None
    if destination is not None:
        with suppress(FileNotFoundError):
            output_info = destination.stat()
    for source in paths:
        if cancel.is_set():
            return
        source = source.expanduser().resolve(strict=True)
        if not source.is_dir():
            if source == destination or (output_info is not None and os.path.samestat(source.stat(), output_info)):
                raise ValueError("Choose a corpus destination outside the explicitly selected input files.")
            yield source
            continue
        found = False
        # Follow explicitly selected paths, but skip symlinks encountered inside folders.
        for folder, directories, names in os.walk(source, onerror=_raise_walk_error):
            # Exclude project-generated caches and interrupted export staging directories.
            directories[:] = sorted(
                name for name in directories
                if name not in {".pdf-text-cache", ".tp4-index-cache"} and not name.startswith(".fp64-corpus-")
            )
            for name in sorted(names):
                if cancel.is_set():
                    return
                path = Path(folder) / name
                # Explicit selections may still import these files. A lone config.json
                # can be legitimate source data and is skipped only beside model weights.
                if (path == destination or _BENCHMARK_ARTIFACT.fullmatch(name)
                        or (name == "config.json" and (path.parent / "weights_fp64.npz").is_file())):
                    continue
                if is_supported_input(path) and not path.is_symlink():
                    if output_info is not None and os.path.samestat(path.stat(), output_info):
                        continue
                    found = True
                    yield path
            if cancel.is_set():
                return
        if not found:
            raise ValueError(f"No supported training files found in {source}.")


class _FileCorpus:
    """Expose multiple files as a seekable byte corpus with a newline between files."""

    def __init__(self, paths: tuple[Path, ...], cancel: Event, *, pdf_cache: Path | None = None,
                 progress: Callable[[InputProgress], None] | None = None, destination: Path | None = None):
        self.files: list[tuple[Path, os.stat_result]] = []
        self.sources: list[tuple[Path, os.stat_result]] = []
        self.starts: list[int] = []
        self.size = 0
        self.position = 0
        # Bounded LRU cache of open source FDs to avoid open/fstat/close thrashing across reads.
        self._open_files: OrderedDict[int, BinaryIO] = OrderedDict()
        self._max_open_files = 32
        self.scan_cache_path: Path | None = None
        with ExitStack() as cleanup:
            self._prepare(paths, cancel, cleanup, pdf_cache, progress, destination)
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
                 pdf_cache: Path | None, progress: Callable[[InputProgress], None] | None,
                 destination: Path | None) -> None:
        scratch = None
        if progress is not None:
            progress(InputProgress("discovering"))
        # Discover the full ordered source list before running costly extractors.
        paths = tuple(dict.fromkeys(_input_files(paths, cancel, destination=destination)))
        if cancel.is_set():
            return
        if progress is not None:
            progress(InputProgress("discovered", len(paths), sources=paths))
        for path in paths:
            if cancel.is_set():
                return
            if progress is not None:
                progress(InputProgress("importing", len(self.files), path, self.size))
            before = path.stat()
            if not stat.S_ISREG(before.st_mode):
                raise ValueError(f"Choose a regular training file. Cannot use {path}.")
            _check_append_complete(path)
            original = (path, before)
            with self._open_checked(path, before) as source:
                # BufferedReader.peek(4) may return fewer than 4 bytes; read and rewind on short peeks.
                header = source.peek(4)
                if len(header) < 4:
                    pos = source.tell()
                    header = source.read(4)
                    source.seek(pos)
                if path.suffix.lower() not in BINARY_CORPUS_SUFFIXES and (
                    path.suffix.lower() in DOCUMENT_SUFFIXES | COMPRESSED_SUFFIXES or unicode_bom(header)
                ):
                    cache_path = (self._pdf_cache_path(pdf_cache, path, before)
                                  if pdf_cache is not None and path.suffix.lower() == ".pdf" else None)
                    extracted = cache_path
                    checked_source = False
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
                            temp_path = None
                        else:
                            temp_path = Path(output.name)
                            extracted = temp_path

                            # Bind target per-iteration; unlink(missing_ok=True) is idempotent without a shared flag.
                            def _unlink_temp(target: Path = temp_path) -> None:
                                with suppress(OSError):
                                    target.unlink(missing_ok=True)

                            cleanup.callback(_unlink_temp)
                        with output:
                            extract_text(path, source, output, cancel)
                            if not cancel.is_set() and cache_path is not None and extracted.parent == cache_path.parent:
                                # Ensure extracted text is durable on disk before publishing via hard link.
                                output.flush()
                                os.fsync(output.fileno())
                        if cancel.is_set():
                            return
                        if cache_path is not None and extracted.parent == cache_path.parent:
                            # Verify source stability before publishing to the shared PDF cache.
                            self._check_unchanged(path, before, os.fstat(source.fileno()))
                            self._check_unchanged(path, before, path.stat())
                            checked_source = True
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
                                # Drop the temporary hard link before statting cache_path so cleanup
                                # on close() does not later reduce st_nlink and change st_ctime_ns.
                                if temp_path is not None:
                                    with suppress(OSError):
                                        temp_path.unlink(missing_ok=True)
                    if not checked_source:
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
        if len(self.files) == 1 and self.sources[0][0].suffix.lower() == ".pdf" and pdf_cache is not None:
            source_path, source_stat = self.sources[0]
            expected_pdf_text = self._pdf_cache_path(pdf_cache, source_path, source_stat)
            if self.files[0][0] == expected_pdf_text:
                self.scan_cache_path = expected_pdf_text.with_suffix(".scan.json")

    def cached_scan_split(self, window: int) -> int | None:
        """Reuse a prior UTF-8 scan for a large, unchanged, cached single-PDF corpus."""
        if (
            self.scan_cache_path is None
            or self.scan_cache_path.is_symlink()
            or not self.scan_cache_path.is_file()
            or self.size <= 10 * window
        ):
            return None
        try:
            metadata = json.loads(self.scan_cache_path.read_text(encoding="utf-8"))
            _, current = self.files[0]
            if not isinstance(metadata, dict):
                return None
            cached_split = int(metadata["split"])
            if (
                metadata.get("version") == 2
                # The context window changes which newline offsets are eligible.
                and metadata.get("window") == window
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
            "version": 2,
            "window": window,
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
        data = self._open_files.get(index)
        if data is not None:
            self._open_files.move_to_end(index)
            return data
        if len(self._open_files) >= self._max_open_files:
            _, evicted = self._open_files.popitem(last=False)
            evicted.close()
        path, before = self.files[index]
        data = self._open_checked(path, before)
        self._open_files[index] = data
        return data

    def seek(self, position: int) -> None:
        self.position = position

    def file_at(self, position: int) -> Path:
        # A separator belongs to the preceding file for UTF-8 error reporting.
        return self.sources[bisect_right(self.starts, position) - 1][0]

    def next_file_start(self, position: int) -> int:
        """Return the next source boundary, including the newline after the current source."""
        index = bisect_right(self.starts, position)
        return self.starts[index] if index < len(self.starts) else self.size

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
            while self._open_files:
                _, handle = self._open_files.popitem(last=False)
                with suppress(OSError):
                    handle.close()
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
            # Match the training IDs obtained from a pre-generated binary corpus.
            ids, figures = tokenizer.encode_chunk(chunk, figures, replace_with_question=True)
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
            # A chunk contains text from a single input so unsupported characters can
            # be attributed correctly without converting character offsets to byte offsets.
            boundary = data.next_file_start(scanned) if isinstance(data, _FileCorpus) else end
            offset = scanned - len(decoder.getstate()[0])
            raw = read(min(DATA_CHUNK_BYTES, end - scanned, boundary - scanned))
            try:
                text = decoder.decode(raw, final=scanned == end)
                writer.write_codes(encode_codes(text))
            except ValueError as exc:
                if isinstance(exc, UnicodeDecodeError):
                    offset += exc.start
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


def _sync_corpus_directory(directory: Path) -> None:
    if os.name != "nt":
        fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        except OSError as exc:
            # Some mounted filesystems do not support syncing directory entries.
            if exc.errno not in (errno.EINVAL, errno.ENOTSUP):
                raise
        finally:
            os.close(fd)


@contextmanager
def _lock_corpus_publication(directory: Path) -> Iterator[None]:
    if os.name == "nt":
        import msvcrt

        # Windows cannot flock() a directory handle; coordinate via a lock file in that directory.
        lock_path = directory / ".fp64-publication.lock"
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        locked = False
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                locked = True
            except OSError as exc:
                raise BlockingIOError(errno.EAGAIN, "Another corpus update is active", directory) from exc
            yield
        finally:
            if locked:
                with suppress(OSError):
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            os.close(fd)
        return
    import fcntl

    # Replacing a corpus changes its inode. The directory remains stable and
    # also coordinates publication when a destination does not exist yet.
    fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise BlockingIOError(exc.errno, "Another corpus update is active", directory) from exc
        yield
    finally:
        os.close(fd)


@contextmanager
def _corpus_publication_locks(destination: Path, target: Path, *, append: bool) -> Iterator[None]:
    """Lock the publication directory (and resolved target directory for appends) in canonical order."""
    candidates = [destination.parent.resolve()]
    if append and target.parent.is_dir():
        # Appending through a symlink mutates target and its journal in target.parent while
        # replacement locks destination.parent; lock both in canonical order to prevent deadlocks.
        candidates.append(target.parent)
    unique: dict[tuple[int, int], Path] = {}
    for directory in candidates:
        info = directory.stat()
        unique.setdefault((info.st_dev, info.st_ino), directory)
    with ExitStack() as stack:
        for directory in sorted(unique.values(), key=str):
            stack.enter_context(_lock_corpus_publication(directory))
        yield


def _append_prefix_digest(output: BinaryIO, size: int) -> str:
    # Check the original tail before truncating a recovered file.
    tail_size = min(size, 4096)
    output.seek(size - tail_size)
    return hashlib.sha256(output.read(tail_size)).hexdigest()


def _save_append_journal(journal: Path, output: BinaryIO, original: os.stat_result, added: int) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=journal.parent, mode="w", encoding="utf-8", delete=False) as data:
            temporary = Path(data.name)
            json.dump({"version": 1, "device": original.st_dev, "inode": original.st_ino,
                       "size": original.st_size, "limit": original.st_size + added,
                       "tail": _append_prefix_digest(output, original.st_size)}, data)
            data.flush()
            os.fsync(data.fileno())
        temporary.replace(journal)
        _sync_corpus_directory(journal.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _recover_corpus_append(journal: Path, output: BinaryIO, current: os.stat_result) -> None:
    if not os.path.lexists(journal):
        return
    try:
        if journal.is_symlink() or not journal.is_file():
            raise ValueError("Expected a regular journal file")
        entry = json.loads(journal.read_text(encoding="utf-8"))
        size = entry["size"]
        if (entry["version"] != 1 or (entry["device"], entry["inode"]) != (current.st_dev, current.st_ino)
                or type(size) is not int or not 0 <= size <= current.st_size <= entry["limit"]
                or entry["tail"] != _append_prefix_digest(output, size)):
            raise ValueError("Corpus identity or contents changed")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"Cannot recover the interrupted append recorded in {journal}. {exc}") from exc
    output.truncate(size)
    os.fsync(output.fileno())
    journal.unlink()
    _sync_corpus_directory(journal.parent)


def _validate_append_destination(output: BinaryIO, destination: Path, size: int, suffix: str,
                                 cancel: Event, report: Callable[[int], None]) -> None:
    decoder = None if suffix == ITA2_SUFFIX else codecs.getincrementaldecoder("utf-8")()
    scanned = 0
    # Stream-validation also catches truncated UTF-8 at EOF, before adding any bytes.
    while scanned < size:
        if cancel.is_set():
            raise CancelledError
        chunk = output.read(min(DATA_CHUNK_BYTES, size - scanned))
        if not chunk:
            raise ValueError(f"The corpus changed during validation: {destination}")
        scanned += len(chunk)
        if decoder is None:
            if max(chunk) >= 32:
                raise ValueError(f"Invalid ITA2 data in {destination}. Expected one code (0–31) per byte.")
        else:
            try:
                decoder.decode(chunk, final=scanned == size)
            except UnicodeDecodeError as exc:
                raise ValueError(f"Choose an existing UTF-8 corpus to append to: {destination}") from exc
        report(scanned)


def _append_corpus(staged: Path, destination: Path, corpus: _FileCorpus, written: int,
                   cancel: Event, progress: Callable[[InputProgress], None], *, suffix: str,
                   tp4_token_count: int | None, tp4_cache: Path) -> int:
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
        if not os.path.samestat(original, destination.stat()):
            raise ValueError(f"The corpus changed before the append: {destination}")
        if any(os.path.samestat(original, source) for _, source in corpus.sources):
            raise ValueError("Choose a corpus destination outside the input files.")
        journal = _append_journal_path(destination.resolve())
        _recover_corpus_append(journal, output, original)
        original = os.fstat(output.fileno())
        output.seek(0)

        def report_validated(count: int) -> None:
            if cancel.is_set():
                raise CancelledError
            progress(InputProgress("validating", len(corpus.files), destination, count, original.st_size))

        report_validated(0)
        # New exports start in Letters mode. LF is valid in either mode, so reset
        # after the separator without scanning the existing binary corpus for shifts.
        index = None
        separator = b""
        if tp4_token_count is not None:
            index = cached_tp4_index(output, destination, original, DATA_CHUNK_BYTES,
                                     cache_dir=tp4_cache, report=report_validated)
            # A separate newline frame keeps the preceding frame and its padding intact.
            frame = io.BytesIO()
            writer = TP4Writer(frame)
            writer.write_codes(encode_codes("\n"))
            writer.finish()
            separator = frame.getvalue()
        else:
            _validate_append_destination(output, destination, original.st_size, suffix, cancel, report_validated)
            if original.st_size:
                separator = bytes([2, ITA2_LETTERS_SHIFT]) if suffix == ITA2_SUFFIX else b"\n"
        corpus._check_unchanged(destination, original, destination.stat())
        total = len(separator) + written
        progress(InputProgress("appending", len(corpus.files), destination, 0, total))
        if cancel.is_set():
            raise CancelledError
        # Publish rollback metadata before mutating the destination. A killed process
        # cannot execute the exception handler, so the next append can recover under lock.
        _save_append_journal(journal, output, original, total)
        output.seek(original.st_size)
        appended = 0
        try:
            while appended < total:
                chunk = separator if appended < len(separator) else additions.read(DATA_CHUNK_BYTES)
                if not chunk:
                    raise OSError(f"Could not finish writing to {destination}.")
                # Raw FileIO (with O_NONBLOCK) may return short writes, None, or BlockingIOError;
                # loop over a memoryview slice until the full chunk is written.
                with memoryview(chunk) as view:
                    offset = 0
                    blocked = 0
                    while offset < len(view):
                        if cancel.is_set():
                            raise CancelledError
                        try:
                            written_now = output.write(view[offset:])
                        except BlockingIOError:
                            written_now = None
                        if written_now is None:
                            blocked += 1
                            if blocked > 16:
                                raise OSError(f"Could not finish writing to {destination}.")
                            time.sleep(0.001)
                            continue
                        if written_now <= 0:
                            raise OSError(f"Could not finish writing to {destination}.")
                        blocked = 0
                        offset += written_now
                appended += len(chunk)
                progress(InputProgress("appending", len(corpus.files), destination, appended, total))
                if cancel.is_set():
                    raise CancelledError
            os.fsync(output.fileno())
            if not os.path.samestat(original, destination.stat()):
                raise ValueError(f"The corpus was replaced during the append: {destination}")
            if cancel.is_set():
                raise CancelledError
            journal.unlink()
        except BaseException:
            # Discard only this append on cancellation or write errors, including partial writes.
            output.truncate(original.st_size)
            os.fsync(output.fileno())
            journal.unlink(missing_ok=True)
            _sync_corpus_directory(journal.parent)
            raise
        try:
            _sync_corpus_directory(journal.parent)
        except OSError:
            # The data is durable and the journal has been removed. Report commit
            # consistently so a retry after a cleanup error cannot duplicate data.
            LOGGER.warning("Could not synchronize the committed corpus directory %s", journal.parent, exc_info=True)
        if index is not None and tp4_token_count is not None:
            # The staged additions and separator were encoded as complete frames.
            save_tp4_index(destination, os.fstat(output.fileno()),
                           index.with_appended_frames((2, tp4_token_count)), tp4_cache)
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
    target = destination.resolve()
    if not append:
        _check_append_complete(target)
    tp4_cache = pdf_cache.parent / ".tp4-index-cache"
    with closing(_FileCorpus(paths, cancel, pdf_cache=pdf_cache, progress=progress, destination=target)) as corpus:
        if cancel.is_set():
            raise CancelledError
        _require_matching_corpus(corpus, suffix)

        def report(processed: int) -> None:
            progress(InputProgress("writing", len(corpus.files),
                                   processed_bytes=processed, total_bytes=corpus.size))

        # Stage beside the destination so cancellation and validation errors preserve existing files.
        with tempfile.TemporaryDirectory(prefix=".fp64-corpus-", dir=destination.parent) as scratch:
            staged = Path(scratch) / "corpus.tmp"
            tp4_token_count = None
            with staged.open("wb") as output:
                report(0)
                if suffix == TOKI_PONA_SUFFIX:
                    tp4_token_count, written = _write_tp4_stream(corpus, corpus.size, output, cancel, report)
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
                if not append:
                    # Flush and fsync the staged file before atomic replacement.
                    output.flush()
                    os.fsync(output.fileno())
            corpus.validate(cancel)
            if cancel.is_set():
                raise CancelledError
            # Lock destination.parent for atomic replacement, plus target.parent when appending
            # through a symlink so replacement and append cannot race on the resolved file.
            with _corpus_publication_locks(destination, target, append=append):
                if target != destination.resolve():
                    raise ValueError(f"The corpus destination changed: {destination}")
                if append:
                    written = _append_corpus(staged, destination, corpus, written, cancel, progress, suffix=suffix,
                                             tp4_token_count=tp4_token_count, tp4_cache=tp4_cache)
                else:
                    _check_append_complete(target)
                    snapshot = staged.stat() if tp4_token_count is not None else None
                    staged.replace(destination)
                    _sync_corpus_directory(destination.parent)
                    if snapshot is not None and tp4_token_count is not None:
                        with suppress(OSError):
                            current = destination.stat()
                            # Skip the cache if a concurrent writer replaced this file.
                            if os.path.samestat(snapshot, current) and snapshot.st_mtime_ns == current.st_mtime_ns:
                                save_tp4_index(destination, current,
                                               TP4Index().with_appended_frames((tp4_token_count,)), tp4_cache)
        return InputProgress("complete", len(corpus.files), destination, written, written,
                             sources=tuple(path for path, _ in corpus.sources))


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


def validation_window_starts(start: int, stop: int, window: int) -> np.ndarray:
    """Spread non-overlapping validation windows across a held-out range."""
    count = min(16, (stop - start) // window)
    if not count:
        return np.empty(0, dtype=np.int64)
    # Use integer offsets so very large corpora keep exact window boundaries.
    span = stop - start - window
    denominator = max(1, count - 1)
    return np.array([start + i * span // denominator for i in range(count)], dtype=np.int64)


class TrainingStudio:
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.lock = Lock()
        self.run: Run | None = None
        self.worker: Thread | None = None
        self._cached_model: tuple[Path, tuple[int, ...], FP64MoETransformer] | None = None

    def snapshot(self, since_step: int | None = None) -> dict | None:
        if since_step is not None and (isinstance(since_step, bool) or not isinstance(since_step, int)):
            raise TypeError("since_step must be an integer or None.")
        with self.lock:
            run = self.run
            if run is None:
                return None
            if since_step is None or since_step < 0:
                history = run.history.copy()
            elif not run.history or run.history[-1]["step"] <= since_step:
                history = []
            elif since_step == 0:
                history = run.history.copy()
            elif since_step <= len(run.history) and run.history[since_step - 1]["step"] == since_step:
                # Common case: contiguous 1-based steps allow an O(delta) tail slice.
                history = run.history[since_step:]
            else:
                history = [entry for entry in run.history if entry["step"] > since_step]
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
                "history": history,
                "scanned_bytes": run.scanned_bytes,
                "input_progress": {
                    "stage": run.input_progress.stage,
                    "files": run.input_progress.files,
                    "path": str(run.input_progress.path) if run.input_progress.path else None,
                    "processed_bytes": run.input_progress.processed_bytes,
                    "total_bytes": run.input_progress.total_bytes,
                } if run.input_progress else None,
                "elapsed": run.elapsed if run.elapsed is not None else time.monotonic() - run.started_at,
                "checkpoint": str(run.checkpoint) if run.checkpoint else None,
                "error": run.error,
            }

    def start(self, settings: TrainingSettings) -> dict:
        dataset: bytes | tuple[Path, ...]
        byte_count = None
        if settings.validation_path is not None:
            path = settings.validation_path.expanduser().resolve()
            suffix, label = CORPUS_FORMATS[settings.tokenizer]
            if path.suffix.lower() not in {".txt", suffix} or not path.is_file():
                raise ValueError(f"Choose an existing UTF-8 text or {label} ({suffix}) validation corpus.")
            settings = settings.model_copy(update={"validation_path": path})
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
                _check_dataset_size(byte_count, settings.context + 1,
                                    separate_validation=settings.validation_path is not None)

        with self.lock:
            if self.run and self.run.status in ACTIVE:
                raise ValueError("Training is already running.")
            previous_worker = self.worker
        if previous_worker is not None and previous_worker.is_alive():
            # Ensure the previous worker has fully exited before starting a new run.
            previous_worker.join()
        with self.lock:
            if self.run and self.run.status in ACTIVE:
                raise ValueError("Training is already running.")
            summary = settings.model_dump(exclude={"text", "file_path", "input_paths", "validation_path"})
            summary["separate_validation"] = settings.validation_path is not None
            if byte_count is not None:
                summary["dataset_bytes"] = byte_count
            run = Run(id=uuid.uuid4().hex, summary=summary)
            self.run = run
            self._cached_model = None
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

    def _scan_dataset(self, data: BinaryIO | _FileCorpus, size: int, window: int, run: Run,
                      *, report_progress: bool = True) -> int | None:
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
                if report_progress:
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
            if settings.tokenizer == "toki-pona" and len(data.sources) == 1:
                path, snapshot = data.sources[0]
                if path.suffix.lower() == TOKI_PONA_SUFFIX:
                    source = data._open(0)
                    try:
                        with self._time_stage(run, "scan"):
                            index = cached_tp4_index(
                                source, path, snapshot, DATA_CHUNK_BYTES,
                                cache_dir=self.output_dir / ".tp4-index-cache",
                                report=lambda scanned: self._report_scan(run, scanned),
                            )
                    except CancelledError:
                        return None
                    except ValueError as exc:
                        raise ValueError(f"{exc} Affected file: {path}") from exc
                    data.validate(run.cancel)
                    return self._fit_encoded(run, settings, TP4TokenReader(source, index), index.count)
        if settings.tokenizer != "byte":
            # Keep the corpus on disk. TP4 windows unpack only the bytes needed
            # by the batch, even when a window starts on a low nibble.
            with tempfile.TemporaryFile() as tokens:
                with self._time_stage(run, "scan"):
                    if settings.tokenizer == "ita2":
                        token_count = self._encode_ita2_corpus(data, size, tokens, run)
                    else:
                        token_count = self._encode_corpus(data, size, tokens, run, "toki-pona")
                if token_count is None:
                    return None
                source = TP4TokenReader(tokens, token_count) if settings.tokenizer == "toki-pona" else tokens
                return self._fit_encoded(run, settings, source, token_count)

        _check_dataset_size(size, window, separate_validation=settings.validation_path is not None)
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

    def _fit_encoded(self, run: Run, settings: TrainingSettings, source: BinaryIO | TP4TokenReader,
                     token_count: int) -> FP64MoETransformer | None:
        if run.cancel.is_set():
            return None
        window = settings.context + 1
        minimum = window if settings.validation_path is not None else 2 * window
        if token_count < minimum:
            label = "TP4" if settings.tokenizer == "toki-pona" else "ITA2"
            raise ValueError(f"Add text or reduce context. This context needs at least {minimum} {label} tokens.")
        split = min(token_count * 9 // 10, token_count - window)
        return self._fit_windows(run, settings, source, token_count, split, token_offset=0)

    def _report_scan(self, run: Run, scanned: int) -> None:
        if run.cancel.is_set():
            raise CancelledError
        with self.lock:
            run.scanned_bytes = scanned

    def _encode_ita2_corpus(self, data: BinaryIO | _FileCorpus, size: int,
                           tokens: BinaryIO, run: Run) -> int | None:
        return self._encode_corpus(data, size, tokens, run, "ita2")

    def _encode_corpus(self, data: BinaryIO | _FileCorpus, size: int, tokens: BinaryIO,
                       run: Run, tokenizer: TokenizerName) -> int | None:
        def report(scanned: int) -> None:
            self._report_scan(run, scanned)

        try:
            if tokenizer == "toki-pona":
                count, _ = _write_tp4_stream(data, size, tokens, run.cancel, report)
                return count
            return _write_ita2_stream(data, size, tokens, run.cancel, report)
        except CancelledError:
            return None

    def _read_validation_file(self, run: Run, path: Path, tokenizer: TokenizerName,
                              window: int) -> tuple[np.ndarray, int]:
        def check_cancel(_: int) -> None:
            if run.cancel.is_set():
                raise CancelledError

        with ExitStack() as stack:
            corpus = stack.enter_context(closing(_FileCorpus((path,), run.cancel)))
            check_cancel(0)
            size = corpus.size
            source = corpus
            token_offset = 4
            if tokenizer == "byte":
                if size < window:
                    raise ValueError(f"The validation corpus needs at least {window} tokens for the selected context.")
                if self._scan_dataset(corpus, size, window, run, report_progress=False) is None:
                    raise CancelledError
            elif path.suffix.lower() == TOKI_PONA_SUFFIX:
                _, snapshot = corpus.sources[0]
                packed = corpus._open(0)
                index = cached_tp4_index(packed, path, snapshot, DATA_CHUNK_BYTES, report=check_cancel,
                                         cache_dir=self.output_dir / ".tp4-index-cache")
                source, size, token_offset = TP4TokenReader(packed, index), index.count, 0
            else:
                tokens = stack.enter_context(tempfile.TemporaryFile())
                if tokenizer == "ita2":
                    size = _write_ita2_stream(corpus, size, tokens, run.cancel, check_cancel)
                    source = tokens
                else:
                    size, _ = _write_tp4_stream(corpus, size, tokens, run.cancel, check_cancel)
                    source = TP4TokenReader(tokens, size)
                token_offset = 0
            starts = validation_window_starts(0, size, window)
            if not starts.size:
                raise ValueError(f"The validation corpus needs at least {window} tokens for the selected context.")
            windows = _read_windows(source, token_offset, starts, window)
            corpus.validate(run.cancel)
            check_cancel(0)
            return windows, size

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
        if settings.validation_path is None:
            validation_size = size - split
            validation_starts = validation_window_starts(split, size, window)
            held_out = _read_windows(data, token_offset, validation_starts, window)
        else:
            split = size
            try:
                with self._time_stage(run, "scan"):
                    held_out, validation_size = self._read_validation_file(
                        run, settings.validation_path, settings.tokenizer, window
                    )
            except CancelledError:
                return None
        with self._time_stage(run, "setup"):
            device_trainer = None
            use_torch = False
            if settings.training_backend == "torch":
                if settings.precision != "fp32":
                    raise ValueError("Resident PyTorch training requires Precision set to fp32.")
                use_torch = True
            elif settings.training_backend == "auto" and settings.precision == "fp32":
                torch_info = _probe_torch_runtime()
                if torch_info["available"] and torch_info["cuda_available"] and settings.torch_device.strip().lower() != "cpu":
                    use_torch = True

            model = FP64MoETransformer(config)
            if use_torch:
                try:
                    from .torch_training import FP32DeviceTrainer
                except ImportError as exc:
                    raise ValueError("Install PyTorch (pip install -e '.[cuda-training]') to use resident PyTorch training.") from exc
                try:
                    device_trainer = FP32DeviceTrainer(
                        model,
                        lr=settings.learning_rate,
                        devices=settings.torch_device or "auto",
                    )
                except (RuntimeError, ValueError) as exc:
                    raise ValueError(f"Could not initialize PyTorch device training: {exc}") from exc
                optimizer = None
                active_backend = "torch"
            else:
                optimizer = FP64AdamW(model.named_parameters(), lr=settings.learning_rate)
                active_backend = "numpy"

        with self.lock:
            unit = "bytes" if settings.tokenizer == "byte" else "tokens"
            run.summary = dict(run.summary, parameters=model.parameter_count(),
                               validation_windows=len(held_out),
                               active_training_backend=active_backend,
                               **{f"training_{unit}": split, f"validation_{unit}": validation_size})
            if not run.cancel.is_set():
                run.status = "training"

        interval = settings.validation_interval or max(1, settings.steps // 20)
        # Space saves across the run and cap interim snapshots at four.
        checkpoint_interval = math.ceil(settings.steps / 5)
        try:
            for step in range(1, settings.steps + 1):
                if run.cancel.is_set():
                    break
                with self._time_stage(run, "train"):
                    started = time.monotonic()
                    starts = rng.integers(0, split - window + 1, size=settings.batch_size)
                    batch = _read_windows(data, token_offset, starts, window)
                    if device_trainer is not None:
                        result = device_trainer.step(batch[:, :-1], batch[:, 1:])
                    else:
                        assert optimizer is not None
                        result = train_step(model, optimizer, batch[:, :-1], batch[:, 1:])
                    speed = settings.batch_size * settings.context / max(time.monotonic() - started, 1e-9)
                val_loss = None
                if not run.cancel.is_set() and (step == 1 or step % interval == 0 or step == settings.steps):
                    with self._time_stage(run, "validation"):
                        loss_sum = 0.0
                        # Score one excerpt at a time to bound dense attention memory.
                        for start in range(len(held_out)):
                            if run.cancel.is_set():
                                break
                            val_batch = held_out[start:start + 1]
                            if device_trainer is not None:
                                batch_loss = device_trainer.validation_loss(val_batch[:, :-1], val_batch[:, 1:])
                            else:
                                predictions = model.forward(val_batch[:, :-1]).logits
                                batch_loss, _ = cross_entropy_loss(
                                    predictions.reshape(-1, config.vocab_size), val_batch[:, 1:]
                                )
                            loss_sum += len(val_batch) * batch_loss
                        # Skip recording a partial validation average if stopped mid-loop.
                        if not run.cancel.is_set():
                            val_loss = loss_sum / len(held_out)
                if not math.isfinite(result.ce_loss) or (val_loss is not None and not math.isfinite(val_loss)):
                    raise ValueError("Loss became non-finite. Lower the learning rate and try again.")
                with self.lock:
                    run.history.append({
                        "step": step,
                        "loss": result.ce_loss,
                        "aux_loss": result.aux_loss,
                        "z_loss": result.z_loss,
                        "grad_norm": result.grad_norm,
                        "validation": val_loss,
                        "tokens_per_second": speed,
                    })
                if step < settings.steps and step % checkpoint_interval == 0 and not run.cancel.is_set():
                    if device_trainer is not None:
                        device_trainer.copy_weights_to_host()
                    self._save_checkpoint(run, settings, model, step=step)
            if device_trainer is not None and not run.cancel.is_set():
                device_trainer.copy_weights_to_host()
        finally:
            if device_trainer is not None:
                device_trainer.close()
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
                if settings.validation_path is not None:
                    validation_stat = settings.validation_path.stat()
                    if any(os.path.samestat(validation_stat, info) for _, info in data.sources):
                        raise ValueError("Choose a validation corpus outside the training inputs.")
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

    @staticmethod
    def _checkpoint_signature(checkpoint: Path) -> tuple[int, ...]:
        weights = checkpoint / "weights_fp64.npz"
        target = weights if weights.exists() else checkpoint
        st = target.stat()
        return (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)

    def generate(self, request: SampleRequest) -> dict:
        with self.lock:
            run = self.run
            if run is None or run.id != request.run_id or run.checkpoint is None:
                raise ValueError("Complete a training run before trying a prompt.")
            checkpoint = run.checkpoint
            cached = self._cached_model
        if not request.prompt.strip():
            raise ValueError("Enter a prompt with some text.")
        try:
            signature = self._checkpoint_signature(checkpoint)
            if cached is not None and cached[0] == checkpoint and cached[1] == signature:
                model = cached[2]
            else:
                model = FP64MoETransformer.load_checkpoint(checkpoint)
                with self.lock:
                    if self.run is not None and self.run.id == request.run_id and self.run.checkpoint == checkpoint:
                        self._cached_model = (checkpoint, signature, model)
        except OSError as exc:
            raise ValueError("The saved checkpoint could not be opened.") from exc

        draft = None
        if request.use_speculative and request.draft_checkpoint is not None:
            try:
                draft = FP64MoETransformer.load_checkpoint(request.draft_checkpoint)
            except OSError as exc:
                raise ValueError("The selected draft checkpoint could not be opened.") from exc

        return generate_from_models(
            model,
            request.prompt,
            draft=draft,
            use_speculative=request.use_speculative,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_k=request.top_k,
            top_p=request.top_p,
            draft_steps=request.draft_steps,
            adaptive_draft_steps=request.adaptive_draft_steps,
            seed=request.seed,
        )


def decode_corpus_preview(
    path: Path,
    tokenizer_name: str | None = None,
    *,
    max_bytes: int = 128 * 1024,
) -> tuple[str, bool]:
    """Decode a bounded UTF-8 preview of a .tp4, .ita2, or .txt corpus file."""
    resolved = path.expanduser().resolve(strict=True)
    if not resolved.is_file():
        raise ValueError(f"Choose an existing corpus file. Cannot use {path}.")
    _check_append_complete(resolved)

    suffix = resolved.suffix.lower()
    if tokenizer_name is None:
        if suffix == TOKI_PONA_SUFFIX:
            encoding = "toki-pona"
        elif suffix == ITA2_SUFFIX:
            encoding = "ita2"
        else:
            encoding = "byte"
    else:
        encoding = tokenizer_name

    chunks: list[str] = []
    collected_bytes = 0
    truncated = False
    with resolved.open("rb") as source:
        if encoding == "toki-pona":
            decode = TokiPonaTokenizer().decoder()
            file_size = os.fstat(source.fileno()).st_size
            for codes in iter_tp4_codes(source.read, file_size, DATA_CHUNK_BYTES):
                piece = decode(codes)
                encoded_len = len(piece.encode("utf-8"))
                if collected_bytes + encoded_len > max_bytes:
                    remaining = max(0, max_bytes - collected_bytes)
                    chunks.append(piece.encode("utf-8")[:remaining].decode("utf-8", errors="ignore"))
                    truncated = True
                    break
                chunks.append(piece)
                collected_bytes += encoded_len
        elif encoding == "ita2":
            decode = ITA2Tokenizer().decoder()
            while raw := source.read(DATA_CHUNK_BYTES):
                if max(raw) >= 32:
                    raise ValueError(f"Invalid ITA2 data in {resolved}. Expected one code (0–31) per byte.")
                token_ids = raw.translate(_ITA2_TO_IDS)
                piece = decode(token_ids)
                encoded_len = len(piece.encode("utf-8"))
                if collected_bytes + encoded_len > max_bytes:
                    remaining = max(0, max_bytes - collected_bytes)
                    chunks.append(piece.encode("utf-8")[:remaining].decode("utf-8", errors="ignore"))
                    truncated = True
                    break
                chunks.append(piece)
                collected_bytes += encoded_len
        else:
            decoder = codecs.getincrementaldecoder("utf-8")("replace")
            while collected_bytes < max_bytes:
                raw = source.read(min(DATA_CHUNK_BYTES, max_bytes - collected_bytes))
                if not raw:
                    break
                chunks.append(decoder.decode(raw, final=False))
                collected_bytes += len(raw)
            if collected_bytes >= max_bytes and source.read(1):
                truncated = True
            else:
                chunks.append(decoder.decode(b"", final=True))
    return "".join(chunks), truncated


def unpack_corpus(
    source: Path,
    destination: Path,
    cancel: Event,
    *,
    tokenizer_name: str | None = None,
) -> int:
    """Decode a .tp4 or .ita2 corpus atomically to a UTF-8 text file."""
    src = source.expanduser().resolve(strict=True)
    dst = destination.expanduser().resolve()
    if src == dst:
        raise ValueError("Choose a destination different from the source corpus.")
    _check_append_complete(src)
    suffix = src.suffix.lower()
    encoding = tokenizer_name or (
        "toki-pona" if suffix == TOKI_PONA_SUFFIX else "ita2" if suffix == ITA2_SUFFIX else "byte"
    )
    if encoding not in ("toki-pona", "ita2"):
        raise ValueError("Choose a .tp4 or .ita2 corpus to decode.")

    dst.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=dst.parent,
            prefix=f".{dst.stem}-",
            suffix=".tmp",
            mode="w",
            encoding="utf-8",
            delete=False,
        ) as out:
            tmp_path = Path(out.name)
            with src.open("rb") as handle:
                if encoding == "toki-pona":
                    decode = TokiPonaTokenizer().decoder()
                    size = os.fstat(handle.fileno()).st_size
                    for codes in iter_tp4_codes(handle.read, size, DATA_CHUNK_BYTES):
                        if cancel.is_set():
                            raise CancelledError
                        piece = decode(codes)
                        out.write(piece)
                        written += len(piece.encode("utf-8"))
                else:
                    decode = ITA2Tokenizer().decoder()
                    while raw := handle.read(DATA_CHUNK_BYTES):
                        if cancel.is_set():
                            raise CancelledError
                        if max(raw) >= 32:
                            raise ValueError(f"Invalid ITA2 data in {src}. Expected one code (0–31) per byte.")
                        piece = decode(raw.translate(_ITA2_TO_IDS))
                        out.write(piece)
                        written += len(piece.encode("utf-8"))
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp_path, dst)
        tmp_path = None
    finally:
        if tmp_path is not None:
            with suppress(OSError):
                tmp_path.unlink(missing_ok=True)
    return written


def load_studio_models(
    target_ckpt: str | Path | None = None,
    draft_ckpt: str | Path | None = None,
    *,
    preset: str = "tiny",
    precision: Precision | None = None,
    tokenizer: TokenizerName | None = None,
) -> tuple[FP64MoETransformer, FP64MoETransformer]:
    """Load or construct matching target and draft models for Studio inference and benchmarking."""
    vocab_size = create_tokenizer(tokenizer).vocab_size if tokenizer is not None else 512
    if target_ckpt:
        target = FP64MoETransformer.load_checkpoint(target_ckpt, precision=precision)
        if tokenizer is not None and tokenizer != target.config.tokenizer:
            raise ValueError("The requested tokenizer differs from the target checkpoint.")
    else:
        t_cfg = (
            ModelConfig.small_target(vocab_size=vocab_size)
            if preset == "small"
            else ModelConfig.tiny_target(vocab_size=vocab_size)
        )
        t_cfg = replace(
            t_cfg,
            precision=precision or t_cfg.precision,
            tokenizer=tokenizer or t_cfg.tokenizer,
        )
        target = FP64MoETransformer(t_cfg)

    if draft_ckpt:
        draft = FP64MoETransformer.load_checkpoint(draft_ckpt, precision=precision)
        if draft.config.vocab_size != target.config.vocab_size or draft.config.tokenizer != target.config.tokenizer:
            raise ValueError("Draft checkpoint vocabulary and tokenizer must match the target model.")
    else:
        d_cfg = (
            ModelConfig.small_draft(vocab_size=target.config.vocab_size)
            if preset == "small"
            else ModelConfig.tiny_draft(vocab_size=target.config.vocab_size)
        )
        d_cfg = replace(
            d_cfg,
            precision=precision or target.config.precision,
            tokenizer=target.config.tokenizer,
            max_seq_len=target.config.max_seq_len,
        )
        draft = FP64MoETransformer(d_cfg)
    return target, draft


def generate_from_models(
    target: FP64MoETransformer,
    prompt_text: str,
    *,
    draft: FP64MoETransformer | None = None,
    use_speculative: bool = False,
    max_new_tokens: int = 80,
    temperature: float = 0.7,
    top_k: int = 16,
    top_p: float = 1.0,
    draft_steps: int = 4,
    adaptive_draft_steps: bool = True,
    seed: int | None = 42,
) -> dict:
    """Generate continuation text with optional speculative decoding and return stats."""
    if not prompt_text.strip():
        raise ValueError("Enter a prompt with some text.")
    tokenizer = create_tokenizer(target.config.tokenizer, target.config.vocab_size)
    prompt = tokenizer.encode(prompt_text)
    if len(prompt) + max_new_tokens > target.config.max_seq_len:
        raise ValueError("Shorten the prompt or lower max tokens to fit the model context.")

    if use_speculative:
        if draft is None:
            raise ValueError("Choose a draft checkpoint to run speculative decoding.")
        if draft.config.vocab_size != target.config.vocab_size or draft.config.tokenizer != target.config.tokenizer:
            raise ValueError("Draft checkpoint vocabulary and tokenizer must match the target model.")
        spec_cfg = SpeculativeConfig(
            draft_steps=draft_steps,
            max_draft_steps=max(8, draft_steps),
            adaptive_draft_steps=adaptive_draft_steps,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
        )
        generated, stats = SpeculativeDecoder(target, draft).generate(
            prompt,
            max_new_tokens=max_new_tokens,
            config=spec_cfg,
            eos_token_id=tokenizer.eos_token_id,
        )
    else:
        generated, stats = autoregressive_generate(
            target,
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
            eos_token_id=tokenizer.eos_token_id,
        )
    return {
        "text": tokenizer.decoder(prompt)(generated, final=True),
        "stats": stats.to_dict() if stats is not None else None,
        "used_speculative": bool(use_speculative and draft is not None),
    }


def run_speculative_benchmark(
    *,
    target_ckpt: str | Path | None = None,
    draft_ckpt: str | Path | None = None,
    preset: str = "tiny",
    precision: Precision | None = None,
    tokenizer: TokenizerName | None = None,
    prompt: str | None = None,
    max_tokens: int = 32,
    draft_steps: int = 4,
    adaptive_draft_steps: bool = True,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    seed: int | None = 42,
) -> dict:
    """Compare speculative decoding against autoregressive decoding and return a JSON report."""
    target, draft = load_studio_models(
        target_ckpt, draft_ckpt, preset=preset, precision=precision, tokenizer=tokenizer
    )
    tok = create_tokenizer(target.config.tokenizer, target.config.vocab_size)
    default_prompt = (
        TOKI_PONA_PROMPT if tok.name == "toki-pona" else "FP64 precision enables exact MoE routing:"
    )
    chosen_prompt = default_prompt if not prompt or not prompt.strip() else prompt
    prompt_ids = tok.encode(chosen_prompt)
    if len(prompt_ids) + max_tokens > target.config.max_seq_len:
        raise ValueError("Shorten the prompt or reduce max tokens to fit the model context.")

    spec_cfg = SpeculativeConfig(
        draft_steps=draft_steps,
        max_draft_steps=max(8, draft_steps),
        adaptive_draft_steps=adaptive_draft_steps,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        seed=seed,
    )
    decoder = SpeculativeDecoder(target, draft)
    spec_tokens, spec_stats = decoder.generate(
        prompt_ids,
        max_new_tokens=max_tokens,
        config=spec_cfg,
        eos_token_id=tok.eos_token_id,
    )
    base_tokens, base_stats = autoregressive_generate(
        target,
        prompt_ids,
        max_new_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        eos_token_id=tok.eos_token_id,
        seed=seed,
    )
    decode_out = tok.decoder(prompt_ids)
    spec_text = decode_out(spec_tokens, final=True)
    return {
        "target_precision": target.config.precision,
        "draft_precision": draft.config.precision,
        "tokenizer": target.config.tokenizer,
        "target_model": target.config.name,
        "draft_model": draft.config.name,
        "prompt": chosen_prompt,
        "max_tokens": max_tokens,
        "draft_steps": draft_steps,
        "adaptive_draft_steps": adaptive_draft_steps,
        "temperature": temperature,
        "exact_greedy_match": (spec_tokens == base_tokens) if temperature == 0.0 else None,
        "speedup": (
            base_stats.total_time_s / spec_stats.total_time_s
            if spec_stats.total_time_s > 0.0
            else 0.0
        ),
        "speculative": spec_stats.to_dict(),
        "autoregressive": base_stats.to_dict(),
        "generated_text": spec_text,
        "backend": backend_info(),
    }


def _pipe_error_response(request_id, exc: BaseException) -> dict:
    if isinstance(exc, ValidationError):
        issue = exc.errors(include_input=False)[0]
        field = str(issue["loc"][-1]) if issue["loc"] else "Settings"
        return {"id": request_id, "error": f"{field.replace('_', ' ').capitalize()}: {issue['msg']}"}
    if isinstance(exc, (ValueError, KeyError, TypeError)):
        return {"id": request_id, "error": str(exc)}
    LOGGER.exception("Training Studio command failed")
    return {"id": request_id, "error": "The training worker could not finish that action."}


def serve_pipes(output_dir: Path) -> None:
    """Read one JSON request per line. Closing stdin stops the current run."""
    studio = TrainingStudio(output_dir.expanduser().resolve())
    stdout_lock = Lock()
    # Bound concurrent generation workers so request bursts cannot exhaust RAM.
    generate_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="fp64-pipe-generate")

    def send(response: dict) -> None:
        # The native app reads stdout as a protocol. Diagnostics go to stderr.
        with stdout_lock:
            print(json.dumps(response, allow_nan=False), flush=True)

    def run_generate(request_id, sample_request: SampleRequest) -> None:
        try:
            response = {"id": request_id, "result": studio.generate(sample_request)}
        except BaseException as exc:
            response = _pipe_error_response(request_id, exc)
        send(response)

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
                    if payload is not None and not isinstance(payload, dict):
                        raise TypeError("Snapshot payload must be an object or null.")
                    since_step = payload.get("since_step") if payload else None
                    result = studio.snapshot(since_step=since_step)
                elif command == "start":
                    result = studio.start(TrainingSettings.model_validate(payload))
                elif command == "stop":
                    studio.stop(payload["run_id"])
                    result = None
                elif command == "generate":
                    # Run generation off the pipe loop so snapshot/stop/details stay responsive.
                    sample_request = SampleRequest.model_validate(payload)
                    generate_pool.submit(run_generate, request_id, sample_request)
                    continue
                else:
                    raise ValueError("Unknown training command.")
                response = {"id": request_id, "result": result}
            except Exception as exc:
                response = _pipe_error_response(request_id, exc)
            send(response)
    finally:
        studio.shutdown()
        generate_pool.shutdown(wait=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Training worker for the native Twin Point app")
    parser.add_argument("--output-dir", type=Path, required=True)
    serve_pipes(parser.parse_args().output_dir)
