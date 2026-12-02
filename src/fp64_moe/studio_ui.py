"""Cross-platform Python desktop interface for the local training studio.

The UI uses Tk's native widgets with Carbon Gray 10 colors and IBM Plex font
preferences. Missing IBM Plex fonts fall back to the platform's sans-serif.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import tkinter as tk
from collections import deque
from collections.abc import Sequence
from concurrent.futures import CancelledError
from contextlib import suppress
from pathlib import Path
from queue import Empty, Queue, SimpleQueue
from threading import Event, Thread
from tkinter import filedialog, font, messagebox, ttk

from .config import PRECISIONS, ServerConfig
from .model import FP64MoETransformer
from .tokenizer import TOKENIZERS, create_tokenizer
from .toki_pona import TOKI_PONA_PROMPT
from .input_formats import INPUT_SUFFIXES
from .qa_benchmark import evaluate_benchmark
from .benchmark_results import save_benchmark_result
from .studio import (
    ACTIVE,
    CORPUS_FORMATS,
    PRESETS,
    SAMPLE_TEXT,
    TOKI_PONA_SAMPLE,
    InputProgress,
    SampleRequest,
    TrainingSettings,
    TrainingStudio,
    _hardware,
    custom_model_config,
    decode_corpus_preview,
    export_corpus,
    generate_from_models,
    load_studio_models,
    attention_workspace_bytes,
    hardware_guidance,
    parameter_counts,
    reload_backend,
    run_speculative_benchmark,
    unpack_corpus,
)

COLORS = {
    "background": "#f4f4f4",
    "layer": "#ffffff",
    "text": "#161616",
    "secondary": "#525252",
    "border_subtle": "#e0e0e0",
    "border_field": "#8d8d8d",
    "blue": "#0f62fe",
    "blue_hover": "#0050e6",
    "blue_active": "#002d9c",
    "hover": "#e8e8e8",
    "disabled": "#c6c6c6",
    "text_disabled": "#6f6f6f",
    "red": "#da1e28",
}

QA_DATASETS = {"QuAC": "quac", "TriviaQA": "triviaqa"}
QA_METRICS = {
    "exact_match": "Exact match",
    "f1": "Token F1",
    "unfiltered_f1": "Unfiltered token F1",
    "heqq": "Human equivalence per question",
    "heqd": "Human equivalence per dialogue",
    "unanswerable_accuracy": "Unanswerable accuracy",
    "yesno_accuracy": "Yes/no accuracy",
    "followup_accuracy": "Follow-up accuracy",
}


def _preferences_path() -> Path:
    """Keep UI preferences in the user's home directory across launch locations."""
    return Path.home() / ".fp64-moe" / "studio-settings.json"


def _load_preferences(path: Path) -> dict:
    """Load only a JSON object; invalid or unavailable preferences use defaults."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _atomic_write_json(target: Path, payload: dict) -> None:
    """Write JSON atomically via a unique temporary file in the target directory."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent,
            prefix=f".{target.stem}-",
            suffix=".tmp",
            mode="w",
            encoding="utf-8",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            with suppress(OSError):
                tmp_path.unlink(missing_ok=True)


def _downsample_chart_series(
    points: Sequence[float | None],
    max_buckets: int,
) -> list[tuple[int, float | None]]:
    """Downsample a metric series to canvas width while preserving endpoints, extrema, and None gaps."""
    total = len(points)
    if total == 0 or max_buckets <= 0 or total <= max_buckets:
        return list(enumerate(points))

    buckets = max(1, max_buckets)
    sampled: list[tuple[int, float | None]] = []
    last_was_none = False

    def append_none(idx: int) -> None:
        nonlocal last_was_none
        if not last_was_none:
            sampled.append((idx, None))
            last_was_none = True

    def append_point(idx: int, value: float) -> None:
        nonlocal last_was_none
        sampled.append((idx, value))
        last_was_none = False

    for bucket in range(buckets):
        start = (bucket * total) // buckets
        end = ((bucket + 1) * total) // buckets
        if start >= end:
            continue

        idx = start
        while idx < end:
            if points[idx] is None:
                append_none(idx)
                while idx < end and points[idx] is None:
                    idx += 1
                continue

            run_start = idx
            min_idx = max_idx = idx
            min_val = max_val = points[idx]
            assert min_val is not None and max_val is not None
            idx += 1
            while idx < end and points[idx] is not None:
                val = points[idx]
                assert val is not None
                if val < min_val:
                    min_val = val
                    min_idx = idx
                if val > max_val:
                    max_val = val
                    max_idx = idx
                idx += 1
            run_end = idx - 1

            # Always preserve overall endpoints and bucket extrema in index order.
            chosen: list[int] = []
            if run_start == 0:
                chosen.append(0)
            chosen.append(min_idx)
            if max_idx != min_idx:
                chosen.append(max_idx)
            if run_end == total - 1:
                chosen.append(run_end)
            for point_idx in sorted(set(chosen)):
                val = points[point_idx]
                assert val is not None
                append_point(point_idx, val)

    return sampled


def _model_size_options() -> dict[str, tuple[str, str]]:
    options = {}
    for preset in PRESETS:
        label = preset.replace("_", " ").title()
        options[label] = (preset, "")
    options["Custom · configure model"] = ("custom", "Set model width, layers, and expert routing")
    return options


class TrainingWindow:
    """Keep Tk calls on the main thread and poll the Python training worker."""

    def __init__(self, root: tk.Tk, output_dir: Path | None, settings_dir: Path | None = None):
        self.root = root
        # Keep the selected settings folder separate from the checkpoint output folder.
        # The default preferences file acts as a small pointer so a custom folder is
        # remembered even after the app is restarted.
        default_preferences = _preferences_path()
        pointer = _load_preferences(default_preferences)
        saved_settings_dir = pointer.get("settings_dir")
        valid_settings_dir = (
            Path(saved_settings_dir)
            if isinstance(saved_settings_dir, str) and saved_settings_dir.strip()
            else None
        )
        self._settings_dir_cli_override = settings_dir is not None
        chosen_settings_dir = settings_dir or valid_settings_dir
        self.settings_dir = (chosen_settings_dir or default_preferences.parent).expanduser().resolve()
        self._preferences_file = self.settings_dir / default_preferences.name
        self._preferences = _load_preferences(self._preferences_file)
        saved_output_dir = self._preferences.get("checkpoint_dir")
        valid_output_dir = (
            Path(saved_output_dir)
            if isinstance(saved_output_dir, str) and saved_output_dir.strip()
            else None
        )
        chosen_output_dir = output_dir or valid_output_dir
        self.trainer = TrainingStudio((chosen_output_dir or default_preferences.parent / "checkpoints").expanduser().resolve())
        self._preference_save_job: str | None = None
        self.checkpoint_dir = tk.StringVar(value=str(self.trainer.output_dir))
        self.settings_dir_var = tk.StringVar(value=str(self.settings_dir))
        self.source = tk.StringVar(value="sample")
        self.corpus_path = tk.StringVar()
        self.validation_path = tk.StringVar()
        self.model_sizes = _model_size_options()
        default_preset = TrainingSettings().preset
        default_size = next(label for label, (preset, _) in self.model_sizes.items() if preset == default_preset)
        self.model_size = tk.StringVar(value=default_size)
        self.precision = tk.StringVar(value=TrainingSettings().precision)
        self.tokenizer = tk.StringVar(value=TrainingSettings().tokenizer)
        self.training_backend = tk.StringVar(value=TrainingSettings().training_backend)
        self.torch_device = tk.StringVar(value=TrainingSettings().torch_device)
        self.model_detail = tk.StringVar()
        self.steps = tk.StringVar(value="60")
        self.validation_interval = tk.StringVar()
        self.context = tk.StringVar(value="32")
        self.batch = tk.StringVar(value="2")
        self.rate = tk.StringVar(value="0.001")
        self.seed = tk.StringVar(value="42")
        self.custom_hidden_dim = tk.StringVar(value="128")
        self.custom_layers = tk.StringVar(value="4")
        self.custom_experts = tk.StringVar(value="8")
        self.custom_experts_per_tok = tk.StringVar(value="2")
        self.input_sources: dict[Path, str] = {}
        self.input_count = tk.StringVar()
        self.corpus_status = tk.StringVar()
        self.corpus_cancel: Event | None = None
        self.corpus_worker: Thread | None = None
        self.last_corpus_export: tuple[InputProgress, bool] | None = None
        self.status = tk.StringVar(value="Ready to train")
        self.prompt = tk.StringVar()
        self.gen_checkpoint = tk.StringVar()
        self.gen_draft_checkpoint = tk.StringVar()
        self.gen_use_speculative = tk.BooleanVar(value=False)
        self.gen_max_tokens = tk.StringVar(value="80")
        self.gen_temperature = tk.StringVar(value="0.7")
        self.gen_top_k = tk.StringVar(value="16")
        self.gen_top_p = tk.StringVar(value="1.0")
        self.gen_draft_steps = tk.StringVar(value="4")
        self.gen_seed = tk.StringVar(value="42")
        self.generation_stats = tk.StringVar()
        self._last_generation_stats: str = ""
        self.latest_checkpoint: str | None = None
        self.qa_cancel: Event | None = None
        self.qa_result: tuple[dict, dict[str, str] | None] | None = None
        self.spec_source_mode = tk.StringVar(value="preset")
        self.spec_preset = tk.StringVar(value="tiny")
        self.spec_precision = tk.StringVar(value="fp64")
        self.spec_tokenizer = tk.StringVar(value="byte")
        self.spec_target_ckpt = tk.StringVar()
        self.spec_draft_ckpt = tk.StringVar()
        self.spec_prompt = tk.StringVar(value="FP64 precision enables exact MoE routing:")
        self.spec_max_tokens = tk.StringVar(value="32")
        self.spec_draft_steps = tk.StringVar(value="4")
        self.spec_adaptive = tk.BooleanVar(value=True)
        self.spec_temperature = tk.StringVar(value="0.0")
        self.spec_top_k = tk.StringVar(value="0")
        self.spec_top_p = tk.StringVar(value="1.0")
        self.spec_seed = tk.StringVar(value="42")
        self.spec_status = tk.StringVar(value="Configure target and draft models to compare decoding speed.")
        self.spec_cancel: Event | None = None
        self.spec_result: dict | None = None
        self.srv_host = tk.StringVar(value="127.0.0.1")
        self.srv_port = tk.StringVar(value="8000")
        self.srv_max_tokens = tk.StringVar(value="128")
        self.srv_draft_steps = tk.StringVar(value="4")
        self.srv_max_concurrent = tk.StringVar()
        self.srv_timeout = tk.StringVar()
        self.srv_status = tk.StringVar(value="Server stopped")
        self.srv_metrics_var = tk.StringVar(value="No requests served yet.")
        self._uvicorn_server = None
        self._server_thread: Thread | None = None
        self._server_app = None
        self._server_generation = 0
        self._generation_queue: Queue[tuple[str, str, str]] = Queue()
        self._generating = False
        self._chart_cache_keys: dict[tk.Canvas, tuple] = {}
        self._stashed_custom_text = ""
        self._editor_mode = "sample"
        self._history_run_id: str | None = None
        self._history_cache: list[dict] = []
        self._loss_series: list[float] = []
        self._val_series: list[float | None] = []
        self._tps_series: list[float] = []
        self._last_step = 0
        self._idle_rendered_key: tuple | None = None
        self._hw = _hardware()
        self.header_backend_var = tk.StringVar()
        self.cuda_devices_var = tk.StringVar(
            value=os.environ.get("FP64_MOE_CUDA_DEVICES") or os.environ.get("FP64_MOE_CUDA_DEVICE") or ""
        )
        self.tpu_device_var = tk.StringVar(value=os.environ.get("FP64_MOE_TPU_DEVICE") or "")
        self.force_fallback_var = tk.BooleanVar(value=bool(self._hw.get("force_fallback", False)))
        self._closed = False

        root.title("Twin Point Training Studio")
        root.geometry("1100x790")
        root.minsize(840, 710)
        root.configure(background=COLORS["background"])
        self._style()
        self._build()
        self._restore_preferences()
        self._bind_preference_saving()
        root.protocol("WM_DELETE_WINDOW", self._close)
        root.after(300, self._refresh)

    def _restore_preferences(self) -> None:
        """Restore form values after widgets exist so dependent controls can update."""
        preferences = self._preferences
        # Keep stale or manually edited preference files from selecting invalid UI states.
        valid_values = {
            "source": {"sample", "custom", "file", "corpus"},
            "model_size": set(self.model_sizes),
            "precision": set(PRECISIONS),
            "tokenizer": set(TOKENIZERS),
            "training_backend": {"auto", "numpy", "torch"},
            "qa_dataset": set(QA_DATASETS),
            "qa_mode": {"checkpoint", "predictions"},
            "spec_source_mode": {"preset", "checkpoint"},
            "spec_preset": {"tiny", "small"},
            "spec_precision": set(PRECISIONS),
            "spec_tokenizer": set(TOKENIZERS),
        }
        variables = {
            "source": self.source,
            "corpus_path": self.corpus_path,
            "validation_path": self.validation_path,
            "model_size": self.model_size,
            "precision": self.precision,
            "tokenizer": self.tokenizer,
            "training_backend": self.training_backend,
            "torch_device": self.torch_device,
            "steps": self.steps,
            "validation_interval": self.validation_interval,
            "context": self.context,
            "batch": self.batch,
            "rate": self.rate,
            "seed": self.seed,
            "custom_hidden_dim": self.custom_hidden_dim,
            "custom_layers": self.custom_layers,
            "custom_experts": self.custom_experts,
            "custom_experts_per_tok": self.custom_experts_per_tok,
            "prompt": self.prompt,
            "gen_checkpoint": self.gen_checkpoint,
            "gen_draft_checkpoint": self.gen_draft_checkpoint,
            "gen_max_tokens": self.gen_max_tokens,
            "gen_temperature": self.gen_temperature,
            "gen_top_k": self.gen_top_k,
            "gen_top_p": self.gen_top_p,
            "gen_draft_steps": self.gen_draft_steps,
            "gen_seed": self.gen_seed,
            "qa_dataset": self.qa_dataset,
            "qa_mode": self.qa_mode,
            "qa_data": self.qa_data,
            "qa_predictions": self.qa_predictions,
            "qa_checkpoint": self.qa_checkpoint,
            "qa_evidence": self.qa_evidence,
            "qa_limit": self.qa_limit,
            "qa_answer_tokens": self.qa_answer_tokens,
            "spec_source_mode": self.spec_source_mode,
            "spec_preset": self.spec_preset,
            "spec_precision": self.spec_precision,
            "spec_tokenizer": self.spec_tokenizer,
            "spec_target_ckpt": self.spec_target_ckpt,
            "spec_draft_ckpt": self.spec_draft_ckpt,
            "spec_prompt": self.spec_prompt,
            "spec_max_tokens": self.spec_max_tokens,
            "spec_draft_steps": self.spec_draft_steps,
            "spec_temperature": self.spec_temperature,
            "spec_top_k": self.spec_top_k,
            "spec_top_p": self.spec_top_p,
            "spec_seed": self.spec_seed,
            "srv_host": self.srv_host,
            "srv_port": self.srv_port,
            "srv_max_tokens": self.srv_max_tokens,
            "srv_draft_steps": self.srv_draft_steps,
            "srv_max_concurrent": self.srv_max_concurrent,
            "srv_timeout": self.srv_timeout,
        }
        for name, variable in variables.items():
            value = preferences.get(name)
            if name == "model_size" and isinstance(value, str) and value.endswith(" parameters"):
                # Older preferences stored the parameter count in the preset label.
                value = value.partition(" · ")[0]
            if isinstance(value, str) and (name not in valid_values or value in valid_values[name]):
                variable.set(value)
        for bool_name, bool_var in (
            ("gen_use_speculative", self.gen_use_speculative),
            ("spec_adaptive", self.spec_adaptive),
        ):
            value = preferences.get(bool_name)
            if isinstance(value, bool):
                bool_var.set(value)
        sources = preferences.get("input_sources")
        if isinstance(sources, dict):
            for path, kind in sources.items():
                if path and kind in ("File", "Folder"):
                    self.input_sources[Path(path)] = kind
        else:
            # Migrate the previous single-file preference, including paths currently offline.
            legacy_path = preferences.get("file_path")
            if isinstance(legacy_path, str) and legacy_path:
                self.input_sources[Path(legacy_path)] = "File"
        self._refresh_input_sources()
        text = preferences.get("training_text")
        if isinstance(text, str):
            if self.source.get() == "sample":
                # Keep custom pasted text stashed when restoring a session set to sample mode.
                if text.strip() not in ("", SAMPLE_TEXT.strip(), TOKI_PONA_SAMPLE.strip()):
                    self._stashed_custom_text = text
                self._editor_mode = "sample"
            else:
                self.data_text.delete("1.0", "end")
                self.data_text.insert("1.0", text)
                self._stashed_custom_text = text
                self._editor_mode = "custom"
        self._source_changed()
        self._model_size_changed()
        self._qa_source_changed()
        self._spec_source_changed()
        self._update_generate_button()

    def _bind_preference_saving(self) -> None:
        """Save edits as they happen, including text pasted into the training editor."""
        for variable in (
            self.source, self.corpus_path, self.model_size, self.precision, self.tokenizer,
            self.training_backend, self.torch_device,
            self.steps, self.context, self.batch, self.rate, self.seed,
            self.validation_interval, self.validation_path,
            self.custom_hidden_dim, self.custom_layers, self.custom_experts,
            self.custom_experts_per_tok, self.prompt,
            self.gen_checkpoint, self.gen_draft_checkpoint, self.gen_use_speculative,
            self.gen_max_tokens, self.gen_temperature, self.gen_top_k, self.gen_top_p,
            self.gen_draft_steps, self.gen_seed,
            self.qa_dataset, self.qa_mode, self.qa_data, self.qa_predictions,
            self.qa_checkpoint, self.qa_evidence, self.qa_limit, self.qa_answer_tokens,
            self.spec_source_mode, self.spec_preset, self.spec_precision, self.spec_tokenizer,
            self.spec_target_ckpt, self.spec_draft_ckpt, self.spec_prompt, self.spec_max_tokens,
            self.spec_draft_steps, self.spec_adaptive, self.spec_temperature,
            self.spec_top_k, self.spec_top_p, self.spec_seed,
            self.srv_host, self.srv_port, self.srv_max_tokens, self.srv_draft_steps,
            self.srv_max_concurrent, self.srv_timeout,
        ):
            variable.trace_add("write", self._schedule_preference_saving)
        self.data_text.bind("<<Modified>>", self._training_text_changed)
        self.data_text.edit_modified(False)

    def _training_text_changed(self, _event: tk.Event) -> None:
        if self.data_text.edit_modified():
            self.data_text.edit_modified(False)
            self._schedule_preference_saving()

    def _schedule_preference_saving(self, *_: str) -> None:
        """Coalesce rapid field edits so typing large text does not block the UI."""
        if self._preference_save_job is not None:
            self.root.after_cancel(self._preference_save_job)
        self._preference_save_job = self.root.after(300, self._save_preferences)

    def _save_preferences(self, *_: str) -> None:
        """Write preferences atomically so an interrupted launch cannot truncate them."""
        if self._preference_save_job is not None:
            self.root.after_cancel(self._preference_save_job)
            self._preference_save_job = None
        training_text = (
            self._stashed_custom_text
            if self._editor_mode == "sample"
            else self.data_text.get("1.0", "end-1c")
        )
        preferences = {
            "checkpoint_dir": str(self.trainer.output_dir),
            "source": self.source.get(),
            "corpus_path": self.corpus_path.get(),
            "validation_path": self.validation_path.get(),
            "training_text": training_text,
            "model_size": self.model_size.get(),
            "precision": self.precision.get(),
            "tokenizer": self.tokenizer.get(),
            "training_backend": self.training_backend.get(),
            "torch_device": self.torch_device.get(),
            "steps": self.steps.get(),
            "validation_interval": self.validation_interval.get(),
            "context": self.context.get(),
            "batch": self.batch.get(),
            "rate": self.rate.get(),
            "seed": self.seed.get(),
            "custom_hidden_dim": self.custom_hidden_dim.get(),
            "custom_layers": self.custom_layers.get(),
            "custom_experts": self.custom_experts.get(),
            "custom_experts_per_tok": self.custom_experts_per_tok.get(),
            "input_sources": {str(path): kind for path, kind in self.input_sources.items()},
            "prompt": self.prompt.get(),
            "gen_checkpoint": self.gen_checkpoint.get(),
            "gen_draft_checkpoint": self.gen_draft_checkpoint.get(),
            "gen_use_speculative": self.gen_use_speculative.get(),
            "gen_max_tokens": self.gen_max_tokens.get(),
            "gen_temperature": self.gen_temperature.get(),
            "gen_top_k": self.gen_top_k.get(),
            "gen_top_p": self.gen_top_p.get(),
            "gen_draft_steps": self.gen_draft_steps.get(),
            "gen_seed": self.gen_seed.get(),
            "qa_dataset": self.qa_dataset.get(),
            "qa_mode": self.qa_mode.get(),
            "qa_data": self.qa_data.get(),
            "qa_predictions": self.qa_predictions.get(),
            "qa_checkpoint": self.qa_checkpoint.get(),
            "qa_evidence": self.qa_evidence.get(),
            "qa_limit": self.qa_limit.get(),
            "qa_answer_tokens": self.qa_answer_tokens.get(),
            "spec_source_mode": self.spec_source_mode.get(),
            "spec_preset": self.spec_preset.get(),
            "spec_precision": self.spec_precision.get(),
            "spec_tokenizer": self.spec_tokenizer.get(),
            "spec_target_ckpt": self.spec_target_ckpt.get(),
            "spec_draft_ckpt": self.spec_draft_ckpt.get(),
            "spec_prompt": self.spec_prompt.get(),
            "spec_max_tokens": self.spec_max_tokens.get(),
            "spec_draft_steps": self.spec_draft_steps.get(),
            "spec_adaptive": self.spec_adaptive.get(),
            "spec_temperature": self.spec_temperature.get(),
            "spec_top_k": self.spec_top_k.get(),
            "spec_top_p": self.spec_top_p.get(),
            "spec_seed": self.spec_seed.get(),
            "srv_host": self.srv_host.get(),
            "srv_port": self.srv_port.get(),
            "srv_max_tokens": self.srv_max_tokens.get(),
            "srv_draft_steps": self.srv_draft_steps.get(),
            "srv_max_concurrent": self.srv_max_concurrent.get(),
            "srv_timeout": self.srv_timeout.get(),
        }
        try:
            _atomic_write_json(self._preferences_file, preferences)
            # Persist the custom settings location in the stable default location unless
            # --settings-dir was explicitly supplied on the CLI for this session.
            # Resolve _preferences_path() so symlinked home directories match self._preferences_file.
            default_preferences = _preferences_path().resolve()
            if not self._settings_dir_cli_override and default_preferences != self._preferences_file.resolve():
                pointer = _load_preferences(default_preferences)
                pointer["settings_dir"] = str(self.settings_dir)
                _atomic_write_json(default_preferences, pointer)
        except OSError:
            # A read-only home directory should not prevent using the training studio.
            return

    def _style(self) -> None:
        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        families = set(font.families(self.root))
        sans = "IBM Plex Sans" if "IBM Plex Sans" in families else font.nametofont("TkDefaultFont").actual("family")
        mono = "IBM Plex Mono" if "IBM Plex Mono" in families else font.nametofont("TkFixedFont").actual("family")
        self.sans_font = (sans, 10)
        self.mono_font = (mono, 10)
        dark = COLORS["text"]
        layer = COLORS["layer"]
        field = COLORS["background"]

        style.configure("TFrame", background=field)
        style.configure("TNotebook", background=field, borderwidth=0, tabmargins=(0, 0, 0, 0))
        style.configure("TNotebook.Tab", background=field, foreground=COLORS["secondary"],
                        font=self.sans_font, padding=(16, 10), borderwidth=0)
        style.map("TNotebook.Tab",
                  background=[("selected", layer), ("active", COLORS["hover"])],
                  foreground=[("selected", dark), ("active", dark)],
                  expand=[("selected", (0, 0, 0, 2))])
        style.configure("Layer.TFrame", background=layer)
        style.configure("TLabel", background=field, foreground=dark, font=self.sans_font)
        style.configure("Title.TLabel", font=(sans, 24))
        style.configure("SectionTitle.TLabel", background=layer, font=(sans, 18))
        style.configure("Footer.TLabel", foreground=COLORS["secondary"], font=(sans, 9))
        style.configure("Layer.TLabel", background=layer)
        style.configure("LayerHeading.TLabel", background=layer, font=(sans, 15))
        style.configure("FieldLabel.TLabel", background=layer, foreground=COLORS["secondary"], font=(sans, 9))
        style.configure("Metric.TLabel", background=layer, font=(mono, 14))
        style.configure("SystemValue.TLabel", background=layer, font=(sans, 12))
        style.configure("Error.TLabel", background=layer, foreground=COLORS["red"])
        style.configure("TSeparator", background=COLORS["border_subtle"])

        style.configure("TButton", font=self.sans_font, padding=(12, 8), width=0, relief="flat",
                        borderwidth=0, focusthickness=2, focuscolor=COLORS["blue"])
        style.configure("Accent.TButton", background=COLORS["blue"], foreground=layer, focuscolor=layer)
        style.configure("Secondary.TButton", background=dark, foreground=layer, focuscolor=layer)
        style.configure("Tertiary.TButton", background=layer, foreground=COLORS["blue"],
                        borderwidth=1, bordercolor=COLORS["blue"],
                        lightcolor=COLORS["blue"], darkcolor=COLORS["blue"], focuscolor=layer)
        for name, hover, active in (
            ("Accent", COLORS["blue_hover"], COLORS["blue_active"]),
            ("Secondary", "#353535", "#525252"),
        ):
            style.map(f"{name}.TButton",
                      background=[("disabled", COLORS["disabled"]), ("pressed", active), ("active", hover)],
                      foreground=[("disabled", COLORS["text_disabled"])],
                      relief=[("pressed", "flat")])
        style.map("Tertiary.TButton",
                  background=[("disabled", layer), ("pressed", COLORS["blue_active"]),
                              ("active", COLORS["blue_hover"]), ("focus", COLORS["blue"])],
                  foreground=[("disabled", COLORS["text_disabled"]), ("pressed", layer),
                              ("active", layer), ("focus", layer)],
                  relief=[("pressed", "flat")],
                  bordercolor=[("disabled", COLORS["disabled"])],
                  lightcolor=[("disabled", COLORS["disabled"])],
                  darkcolor=[("disabled", COLORS["disabled"])])

        # Clam lets readonly selectors use the same filled field and focus colors as entries.
        self.root.option_add("*TCombobox*Listbox.font", self.sans_font)
        self.root.option_add("*TCombobox*Listbox.background", layer)
        self.root.option_add("*TCombobox*Listbox.foreground", dark)
        self.root.option_add("*TCombobox*Listbox.selectBackground", "#e0e0e0")
        self.root.option_add("*TCombobox*Listbox.selectForeground", dark)
        for widget_style in ("TEntry", "TCombobox"):
            style.configure(widget_style, padding=(12, 7), foreground=dark, fieldbackground=field,
                            background=field, bordercolor=field, lightcolor=field, darkcolor=field,
                            insertcolor=dark, selectbackground="#d0e2ff", selectforeground=dark)
            style.map(widget_style, bordercolor=[("focus", COLORS["blue"])],
                      fieldbackground=[("readonly", field)],
                      selectbackground=[("readonly", field)], selectforeground=[("readonly", dark)])
        style.configure("TCombobox", arrowsize=12, arrowcolor=dark)

        style.configure("Horizontal.TProgressbar", troughcolor=COLORS["border_subtle"],
                        background=COLORS["blue"], borderwidth=0, thickness=4,
                        lightcolor=COLORS["blue"], darkcolor=COLORS["blue"])
        style.configure("TRadiobutton", background=layer, foreground=dark, font=self.sans_font,
                        focuscolor=COLORS["blue"], indicatorcolor=layer)
        style.map("TRadiobutton", background=[("active", COLORS["hover"])],
                  indicatorcolor=[("selected", COLORS["blue"])])
        style.configure("TCheckbutton", background=layer, foreground=dark, font=self.sans_font,
                        focuscolor=COLORS["blue"], indicatorcolor=layer)
        style.map("TCheckbutton", background=[("active", COLORS["hover"])],
                  indicatorcolor=[("selected", COLORS["blue"])])

    @staticmethod
    def _make_scrollable_tab(tabs: ttk.Notebook, title: str) -> tuple[ttk.Frame, tk.Canvas, ttk.Frame]:
        """Create a vertically scrollable notebook tab with responsive width."""
        tab = ttk.Frame(tabs)
        tabs.add(tab, text=title)
        canvas = tk.Canvas(tab, background=COLORS["background"], highlightthickness=0)
        scrollbar = ttk.Scrollbar(tab, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        body = ttk.Frame(canvas, padding=(24, 20))
        window_id = canvas.create_window((0, 0), window=body, anchor="nw")
        body.bind("<Configure>", lambda _event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(window_id, width=event.width))
        return tab, canvas, body

    def _build(self) -> None:
        header = tk.Frame(self.root, bg=COLORS["text"], height=48)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(header, text="Twin Point", bg=COLORS["text"], fg="white",
                 font=(*self.sans_font, "bold")).pack(side="left", padx=16)
        tk.Frame(header, bg="#525252", width=1).pack(side="left", fill="y", pady=14)
        tk.Label(header, text="Training Studio", bg=COLORS["text"], fg="#f4f4f4",
                 font=self.sans_font).pack(side="left", padx=16)
        self._update_header_backend_badge()
        tk.Label(header, textvariable=self.header_backend_var, bg=COLORS["text"], fg="#c6c6c6",
                 font=self.sans_font).pack(side="right", padx=16)

        tabs = ttk.Notebook(self.root)
        self.tabs = tabs
        tabs.pack(fill="both", expand=True)
        self.training_tab, self.training_canvas, body = self._make_scrollable_tab(tabs, "Training")
        self.root.bind_all("<MouseWheel>", self._scroll_training_page)
        self.root.bind_all("<Button-4>", self._scroll_training_page)
        self.root.bind_all("<Button-5>", self._scroll_training_page)
        self.input_tab = ttk.Frame(tabs, padding=(24, 20))
        tabs.add(self.input_tab, text="Input Data")
        self.speculative_tab, self.speculative_canvas, speculative_body = self._make_scrollable_tab(
            tabs, "Speculative & Serve"
        )
        benchmark = ttk.Frame(tabs, padding=(24, 20))
        tabs.add(benchmark, text="QA benchmark")
        self.system_tab, self.system_canvas, system_body = self._make_scrollable_tab(tabs, "System")
        self._build_input_data(self.input_tab)
        self._build_benchmark(benchmark)
        self._build_speculative_and_serve(speculative_body)
        self._build_system(system_body)
        ttk.Label(body, text="Train a language model", style="Title.TLabel").pack(anchor="w", pady=(0, 16))

        columns = ttk.Frame(body)
        columns.pack(fill="both", expand=True)
        columns.columnconfigure(0, weight=3, minsize=420)
        columns.columnconfigure(1, weight=2, minsize=320)
        columns.rowconfigure(0, weight=1)
        left = ttk.Frame(columns, style="Layer.TFrame", padding=16)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        right = ttk.Frame(columns, style="Layer.TFrame", padding=16)
        right.grid(row=0, column=1, sticky="nsew")

        ttk.Label(left, text="Training data", style="LayerHeading.TLabel").pack(anchor="w")
        source_row = ttk.Frame(left, style="Layer.TFrame")
        source_row.pack(fill="x", pady=(8, 8))
        source_options = (("Sample text", "sample"), ("Paste text", "custom"), ("Input Data", "file"),
                          ("Direct corpus", "corpus"))
        source_buttons = [ttk.Radiobutton(source_row, text=label, variable=self.source, value=value,
                                          command=self._source_changed) for label, value in source_options]

        def layout_source_buttons(event: tk.Event) -> None:
            # Wrap the choices on narrow windows so the last label stays visible.
            columns = 4 if event.width >= sum(button.winfo_reqwidth() + 6 for button in source_buttons) else 2
            for index, button in enumerate(source_buttons):
                row, column = divmod(index, columns)
                button.grid(row=row, column=column, sticky="w", padx=(0, 6))

        source_row.bind("<Configure>", layout_source_buttons)
        # Keep source controls in one container so changing source preserves section order.
        source_input = ttk.Frame(left, style="Layer.TFrame")
        source_input.pack(fill="x")
        self.data_editor, self.data_text = self._text_area(source_input, height=6)
        self.data_text.insert("1.0", SAMPLE_TEXT)
        self.input_row = ttk.Frame(source_input, style="Layer.TFrame")
        ttk.Label(self.input_row, textvariable=self.input_count, style="Layer.TLabel").pack(side="left")
        ttk.Button(self.input_row, text="Manage inputs…", style="Tertiary.TButton",
                   command=lambda: self.tabs.select(self.input_tab)).pack(side="left", padx=(8, 0))
        self.direct_corpus_row = ttk.Frame(source_input, style="Layer.TFrame")
        ttk.Button(self.direct_corpus_row, text="Choose corpus…", style="Tertiary.TButton",
                   command=self._choose_direct_corpus).pack(side="left")
        ttk.Entry(self.direct_corpus_row, textvariable=self.corpus_path, state="readonly", width=1).pack(
            side="left", fill="x", expand=True, padx=(8, 0)
        )
        validation_row = ttk.Frame(left, style="Layer.TFrame")
        validation_row.pack(fill="x", pady=(8, 0))
        ttk.Button(validation_row, text="Validation corpus…", style="Tertiary.TButton",
                   command=self._choose_validation_corpus).pack(side="left")
        ttk.Entry(validation_row, textvariable=self.validation_path, state="readonly", width=1).pack(
            side="left", fill="x", expand=True, padx=8
        )
        ttk.Button(validation_row, text="Clear", style="Tertiary.TButton",
                   command=lambda: self.validation_path.set("")).pack(side="left")

        ttk.Separator(left).pack(fill="x", pady=16)
        ttk.Label(left, text="Model settings", style="LayerHeading.TLabel").pack(anchor="w", pady=(0, 12))
        ttk.Label(left, text="Model size", style="FieldLabel.TLabel").pack(anchor="w", pady=(0, 6))
        self._input(left, self.model_size, choices=tuple(self.model_sizes)).pack(fill="x")
        self.model_detail_label = ttk.Label(
            left, textvariable=self.model_detail, style="FieldLabel.TLabel", justify="left"
        )
        self.model_detail_label.pack(anchor="w", fill="x", pady=(4, 12))
        self.model_detail_label.bind(
            "<Configure>", lambda event: self.model_detail_label.configure(wraplength=event.width)
        )
        self.model_size.trace_add("write", self._model_size_changed)
        ttk.Label(left, text="Precision", style="FieldLabel.TLabel").pack(anchor="w", pady=(0, 6))
        self._input(left, self.precision, choices=PRECISIONS).pack(fill="x", pady=(0, 8))
        self.precision.trace_add("write", self._model_size_changed)
        ttk.Label(left, text="Text encoding", style="FieldLabel.TLabel").pack(anchor="w", pady=(0, 6))
        self._input(left, self.tokenizer, choices=TOKENIZERS).pack(fill="x", pady=(0, 8))
        self.tokenizer.trace_add("write", self._tokenizer_changed)

        engine_row = ttk.Frame(left, style="Layer.TFrame")
        engine_row.pack(fill="x", pady=(0, 8))
        engine_row.columnconfigure(0, weight=1, uniform="engine")
        engine_row.columnconfigure(1, weight=1, uniform="engine")
        eng_col = ttk.Frame(engine_row, style="Layer.TFrame")
        eng_col.grid(row=0, column=0, sticky="ew", padx=(0, 12))
        ttk.Label(eng_col, text="Training engine", style="FieldLabel.TLabel").pack(anchor="w", pady=(0, 6))
        self._input(eng_col, self.training_backend, choices=("auto", "numpy", "torch")).pack(fill="x")
        self.training_backend.trace_add("write", self._model_size_changed)
        dev_col = ttk.Frame(engine_row, style="Layer.TFrame")
        dev_col.grid(row=0, column=1, sticky="ew")
        ttk.Label(dev_col, text="PyTorch device (FP32)", style="FieldLabel.TLabel").pack(anchor="w", pady=(0, 6))
        self._input(dev_col, self.torch_device, choices=("auto", "cpu", "cuda:0", "0,1"), editable=True).pack(fill="x")

        self.custom_frame = ttk.Frame(left, style="Layer.TFrame")
        self._custom_field(self.custom_frame, "Model width", self.custom_hidden_dim, ("64", "128", "256"), 0)
        self._custom_field(self.custom_frame, "Layers", self.custom_layers,
                           tuple(str(n) for n in range(1, 13)), 1)
        self._custom_field(self.custom_frame, "Routed experts", self.custom_experts,
                           tuple(str(n) for n in (2, 4, 8, 16)), 2)
        self._custom_field(self.custom_frame, "Experts per token", self.custom_experts_per_tok,
                           tuple(str(n) for n in (1, 2, 3, 4)), 3)
        for variable in (self.custom_hidden_dim, self.custom_layers, self.custom_experts,
                         self.custom_experts_per_tok):
            variable.trace_add("write", self._model_size_changed)
        self._model_size_changed()

        settings = ttk.Frame(left, style="Layer.TFrame")
        settings.pack(fill="x")
        self._field(settings, "Training steps", self.steps, 0)
        self._field(settings, "Context length", self.context, 1)
        self.context.trace_add("write", self._model_size_changed)
        self.batch.trace_add("write", self._model_size_changed)
        self._field(settings, "Excerpts per step", self.batch, 2)
        self._field(settings, "Learning rate", self.rate, 3)
        self._field(settings, "Random seed", self.seed, 4)
        self._field(settings, "Validate every N steps", self.validation_interval, 5)

        ttk.Label(right, text="Training run", style="LayerHeading.TLabel").pack(anchor="w")
        status_label = ttk.Label(right, textvariable=self.status, style="Layer.TLabel", justify="left")
        status_label.pack(fill="x", pady=(8, 6))
        self.progress = ttk.Progressbar(right, mode="determinate", maximum=100, length=1)
        self.progress.pack(fill="x")
        self.stage_timing = tk.StringVar()
        ttk.Label(right, textvariable=self.stage_timing, style="Layer.TLabel", justify="left").pack(
            fill="x", pady=(6, 0)
        )

        metrics = ttk.Frame(right, style="Layer.TFrame")
        metrics.pack(fill="x", pady=(12, 12))
        self.metrics = {}
        for col, (key, label) in enumerate((("loss", "Loss"), ("validation", "Validation loss"),
                                            ("speed", "Tokens / sec"))):
            metrics.columnconfigure(col, weight=1, uniform="metric")
            ttk.Label(metrics, text=label, style="FieldLabel.TLabel").grid(row=0, column=col, sticky="w")
            value = ttk.Label(metrics, text="—", style="Metric.TLabel")
            value.grid(row=1, column=col, sticky="w")
            self.metrics[key] = value

        # Keep the charts dependency-free so the desktop studio works with its existing Tk install.
        ttk.Label(right, text="Loss over training", style="FieldLabel.TLabel").pack(anchor="w")
        self.loss_chart = tk.Canvas(right, height=118, bg=COLORS["layer"], highlightthickness=0)
        self.loss_chart.pack(fill="x", pady=(2, 8))
        self.loss_chart.bind("<Configure>", lambda _event: self._draw_training_graphs())
        ttk.Label(right, text="Training performance", style="FieldLabel.TLabel").pack(anchor="w")
        self.performance_chart = tk.Canvas(right, height=100, bg=COLORS["layer"], highlightthickness=0)
        self.performance_chart.pack(fill="x", pady=(2, 8))
        self.performance_chart.bind("<Configure>", lambda _event: self._draw_training_graphs())

        ttk.Label(right, text="Training log", style="FieldLabel.TLabel").pack(anchor="w", pady=(0, 6))
        # The log grows into available space and yields it to the prompt controls on resize.
        log_area, self.log = self._text_area(right, height=1, readonly=True)
        log_area.pack(fill="both", expand=True, pady=(0, 12))
        buttons = ttk.Frame(right, style="Layer.TFrame")
        buttons.pack(fill="x")
        self.start_button = ttk.Button(buttons, text="Start training", style="Accent.TButton", command=self._start)
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(buttons, text="Stop", style="Secondary.TButton",
                                      command=self._stop, state="disabled")
        self.stop_button.pack(side="left", padx=(8, 0))

        ttk.Separator(right).pack(fill="x", pady=16)
        ttk.Label(right, text="Try a prompt", style="LayerHeading.TLabel").pack(anchor="w", pady=(0, 8))
        ckpt_row = ttk.Frame(right, style="Layer.TFrame")
        ckpt_row.pack(fill="x", pady=(0, 6))
        ttk.Label(ckpt_row, text="Checkpoint (optional; blank uses latest run)",
                  style="FieldLabel.TLabel").pack(anchor="w", pady=(0, 4))
        ckpt_controls = ttk.Frame(ckpt_row, style="Layer.TFrame")
        ckpt_controls.pack(fill="x")
        self._input(ckpt_controls, self.gen_checkpoint, readonly=True).pack(side="left", fill="x", expand=True)
        ttk.Button(ckpt_controls, text="Browse…", style="Tertiary.TButton",
                   command=self._choose_gen_checkpoint).pack(side="left", padx=(6, 0))
        ttk.Button(ckpt_controls, text="Clear",
                   command=self._clear_gen_checkpoint).pack(side="left", padx=(4, 0))
        self.gen_checkpoint.trace_add("write", lambda *_: self._update_generate_button())

        spec_row = ttk.Frame(right, style="Layer.TFrame")
        spec_row.pack(fill="x", pady=(0, 6))
        ttk.Checkbutton(spec_row, text="Speculative decoding", variable=self.gen_use_speculative,
                        command=self._update_generate_button).pack(side="left")
        ttk.Button(spec_row, text="Draft ckpt…", style="Tertiary.TButton",
                   command=self._choose_gen_draft_checkpoint).pack(side="left", padx=(8, 0))
        ttk.Entry(spec_row, textvariable=self.gen_draft_checkpoint, state="readonly", width=1).pack(
            side="left", fill="x", expand=True, padx=(6, 0)
        )
        ttk.Button(spec_row, text="Clear",
                   command=lambda: self.gen_draft_checkpoint.set("")).pack(side="left", padx=(4, 0))

        gen_params = ttk.Frame(right, style="Layer.TFrame")
        gen_params.pack(fill="x", pady=(0, 6))
        for idx, (label, var) in enumerate((
            ("Max tokens", self.gen_max_tokens),
            ("Temp", self.gen_temperature),
            ("Top-K", self.gen_top_k),
            ("Top-P", self.gen_top_p),
            ("Draft steps", self.gen_draft_steps),
            ("Seed", self.gen_seed),
        )):
            self._field(gen_params, label, var, idx)

        ttk.Label(right, text="Prompt", style="FieldLabel.TLabel").pack(anchor="w", pady=(0, 6))
        self._input(right, self.prompt).pack(fill="x", pady=(0, 8))
        gen_action_row = ttk.Frame(right, style="Layer.TFrame")
        gen_action_row.pack(fill="x")
        self.generate_button = ttk.Button(gen_action_row, text="Generate continuation", style="Tertiary.TButton",
                                          command=self._generate, state="disabled")
        self.generate_button.pack(side="left")
        ttk.Label(gen_action_row, textvariable=self.generation_stats, style="FieldLabel.TLabel").pack(
            side="left", padx=(10, 0)
        )
        result_area, self.generated = self._text_area(right, height=2, readonly=True)
        # Allocate a fixed-height scrollable result so long output cannot push controls off-screen.
        result_area.pack(fill="x", pady=(8, 0))
        status_label.bind("<Configure>", lambda event: status_label.configure(wraplength=event.width))

        hw = self._hw
        footer = ttk.Frame(body)
        footer.pack(fill="x", pady=(12, 0))
        ttk.Label(footer, text=f"{hw['platform']} · {hw['architecture']} · {hw['cores'] or '?'} CPU cores",
                  style="Footer.TLabel").pack(side="right", padx=(12, 0))
        ttk.Label(footer, text="Checkpoints:", style="Footer.TLabel").pack(side="left", padx=(0, 4))
        self.footer_checkpoint_label = ttk.Label(footer, textvariable=self.checkpoint_dir, style="Footer.TLabel")
        self.footer_checkpoint_label.pack(side="left", fill="x", expand=True)
        self.status_label = status_label
        self._source_changed()

    def _build_input_data(self, body: ttk.Frame) -> None:
        ttk.Label(body, text="Training sources", style="Title.TLabel").pack(anchor="w", pady=(0, 6))
        ttk.Label(body, text="Add documents, slides, spreadsheets, ebooks, datasets, Wikipedia ZIM archives,\n"
                             "source code, or images with text.\n"
                             "Folders include supported files in their subfolders.",
                  ).pack(anchor="w", pady=(0, 16))

        panel = ttk.Frame(body, style="Layer.TFrame", padding=16)
        panel.pack(fill="both", expand=True)
        toolbar = ttk.Frame(panel, style="Layer.TFrame")
        toolbar.pack(fill="x", pady=(0, 12))
        ttk.Button(toolbar, text="Add files…", style="Accent.TButton", command=self._add_input_files).pack(side="left")
        ttk.Button(toolbar, text="Add folder…", style="Tertiary.TButton",
                   command=self._add_input_folder).pack(side="left", padx=8)
        self.remove_input_button = ttk.Button(toolbar, text="Remove selected", command=self._remove_input_sources)
        self.remove_input_button.pack(side="left")
        self.clear_input_button = ttk.Button(toolbar, text="Clear list", command=self._clear_input_sources)
        self.clear_input_button.pack(side="left", padx=(8, 0))
        ttk.Button(toolbar, text="Decode / inspect corpus…", style="Tertiary.TButton",
                   command=self._inspect_corpus).pack(side="right")

        table = ttk.Frame(panel, style="Layer.TFrame")
        table.pack(fill="both", expand=True)
        table.columnconfigure(0, weight=1)
        table.rowconfigure(0, weight=1)
        self.input_tree = ttk.Treeview(table, columns=("kind", "path"), show="headings", selectmode="extended")
        self.input_tree.heading("kind", text="Type")
        self.input_tree.heading("path", text="Path")
        self.input_tree.column("kind", width=85, stretch=False)
        self.input_tree.column("path", width=400)
        self.input_tree.grid(row=0, column=0, sticky="nsew")
        vertical = ttk.Scrollbar(table, orient="vertical", command=self.input_tree.yview)
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal = ttk.Scrollbar(table, orient="horizontal", command=self.input_tree.xview)
        horizontal.grid(row=1, column=0, sticky="ew")
        self.input_tree.configure(xscrollcommand=horizontal.set, yscrollcommand=vertical.set)
        self.input_tree.bind("<<TreeviewSelect>>", self._update_input_actions)

        footer = ttk.Frame(panel, style="Layer.TFrame")
        footer.pack(fill="x", pady=(12, 0))
        ttk.Label(footer, textvariable=self.input_count, style="Layer.TLabel").pack(side="left")
        self.use_input_button = ttk.Button(footer, text="Use for training", style="Secondary.TButton",
                                           command=self._use_input_sources)
        self.use_input_button.pack(side="right")
        self.corpus_button = ttk.Button(footer, text="Pre-generate corpus…", style="Accent.TButton",
                                        command=self._start_corpus)
        self.corpus_button.pack(side="right", padx=8)
        self.append_corpus_button = ttk.Button(footer, text="Append to corpus…",
                                               command=lambda: self._start_corpus(append=True))
        self.append_corpus_button.pack(side="right", padx=(0, 8))
        self.corpus_stop_button = ttk.Button(footer, text="Cancel", state="disabled", command=self._stop_corpus)
        self.corpus_stop_button.pack(side="right")
        self.corpus_progress = ttk.Progressbar(panel, length=1, maximum=100)
        self.corpus_progress.pack(fill="x", pady=(10, 4))
        status_row = ttk.Frame(panel, style="Layer.TFrame")
        status_row.pack(fill="x")
        corpus_status_label = ttk.Label(status_row, textvariable=self.corpus_status, style="Layer.TLabel",
                                        wraplength=680)
        corpus_status_label.pack(side="left", fill="x", expand=True)
        corpus_status_label.bind("<Configure>", lambda event: corpus_status_label.configure(
            wraplength=max(1, event.width)))
        self.corpus_sources_button = ttk.Button(status_row, text="View corpus sources…", state="disabled",
                                                command=self._view_corpus_sources)
        self.corpus_sources_button.pack(side="right", padx=(8, 0))

    def _add_input_files(self) -> None:
        # Keep the picker in sync with recursive folder discovery.
        patterns = " ".join(f"*{suffix}" for suffix in sorted(INPUT_SUFFIXES))
        paths = filedialog.askopenfilenames(
            parent=self.root, title="Add training files",
            filetypes=(("Supported training files", patterns), ("All files", "*")),
        )
        self._add_input_sources(paths, "File")

    def _add_input_folder(self) -> None:
        path = filedialog.askdirectory(parent=self.root, title="Add a training data folder", mustexist=True)
        if path:
            self._add_input_sources((path,), "Folder")

    def _add_input_sources(self, paths: tuple[str, ...], kind: str) -> None:
        # The list stores references to the original paths. Duplicate selections keep their order.
        for path in paths:
            self.input_sources.setdefault(Path(path), kind)
        if paths:
            self._input_sources_changed()

    def _remove_input_sources(self) -> None:
        for item in self.input_tree.selection():
            self.input_sources.pop(Path(item), None)
        self._input_sources_changed()

    def _clear_input_sources(self) -> None:
        self.input_sources.clear()
        self._input_sources_changed()

    def _input_sources_changed(self) -> None:
        self._refresh_input_sources()
        self._schedule_preference_saving()

    def _refresh_input_sources(self) -> None:
        self.input_tree.delete(*self.input_tree.get_children())
        path_font = font.nametofont("TkDefaultFont")
        path_width = 400
        for path, kind in self.input_sources.items():
            self.input_tree.insert("", "end", iid=str(path), values=(kind, str(path)))
            path_width = max(path_width, path_font.measure(str(path)) + 16)
        # Keep long paths readable through the horizontal scrollbar instead of truncating them.
        self.input_tree.column("path", minwidth=path_width, width=path_width)
        count = len(self.input_sources)
        self.input_count.set(f"{count} {'source' if count == 1 else 'sources'}" if count else "No sources added")
        self._update_input_actions()

    def _update_input_actions(self, _event: tk.Event | None = None) -> None:
        selected = self.input_tree.selection()
        self.remove_input_button.configure(state="normal" if selected else "disabled")
        state = "normal" if self.input_sources else "disabled"
        self.clear_input_button.configure(state=state)
        self.use_input_button.configure(state=state)
        self.corpus_button.configure(state="disabled" if self.corpus_cancel is not None else state)
        self.append_corpus_button.configure(state="normal" if selected and self.corpus_cancel is None else "disabled")

    def _start_corpus(self, *, append: bool = False) -> None:
        # Use only the selected entries for appends, in the same order as full exports.
        selected = set(self.input_tree.selection()) if append else set()
        paths = tuple(path for path in self.input_sources if not append or str(path) in selected)
        if not paths or self.corpus_cancel is not None:
            return
        tokenizer_name = self.tokenizer.get()
        suffix, label = CORPUS_FORMATS[tokenizer_name]
        filetypes = ((label, f"*{suffix}"),)
        if append:
            destination = filedialog.askopenfilename(parent=self.root, title="Choose a training corpus to append to",
                                                     filetypes=filetypes)
        else:
            destination = filedialog.asksaveasfilename(
                parent=self.root, title="Save training corpus", initialfile=f"corpus{suffix}",
                defaultextension=suffix, filetypes=filetypes,
            )
        if not destination:
            return
        pdf_cache = self.trainer.output_dir / ".pdf-text-cache"
        cancel = Event()
        self.corpus_cancel = cancel
        # Only the latest update matters to the polling UI, even for folders with many tiny files.
        updates: deque[InputProgress | str] = deque(maxlen=1)

        def work() -> None:
            try:
                updates.append(export_corpus(paths, Path(destination), cancel,
                                             pdf_cache=pdf_cache, progress=updates.append,
                                             tokenizer_name=tokenizer_name, append=append))
            except CancelledError:
                updates.append("Corpus append cancelled." if append else "Corpus generation cancelled.")
            except Exception as exc:
                action = "append to" if append else "generate"
                updates.append(f"Could not {action} the corpus. {exc}")

        self._update_input_actions()
        self.corpus_stop_button.configure(state="normal")
        self.corpus_status.set("Finding supported files…")
        self.corpus_progress.configure(mode="indeterminate")
        self.corpus_progress.start()
        self.corpus_worker = Thread(target=work, name="fp64-corpus")
        self.corpus_worker.start()
        self.root.after(100, self._poll_corpus, updates, append)

    def _stop_corpus(self) -> None:
        if self.corpus_cancel is not None:
            self.corpus_cancel.set()
            self.corpus_stop_button.configure(state="disabled")
            self.corpus_status.set("Cancelling…")

    @staticmethod
    def _import_status(stage: str, files: int, path: Path | None, processed_bytes: int) -> str:
        summary = f"{files:,} files processed · {processed_bytes:,} corpus bytes"
        if stage == "importing" and path is not None:
            return f"Processing {path.name} · {summary}"
        if stage == "discovered":
            return f"Found {files:,} source files."
        return f"Finding supported files… · {summary}"

    def _poll_corpus(self, updates: deque[InputProgress | str], append: bool) -> None:
        if self._closed:
            return
        if updates:
            update = updates.pop()
            if isinstance(update, str) or update.stage == "complete":
                self.corpus_progress.stop()
                self.corpus_progress.configure(mode="determinate", value=0 if isinstance(update, str) else 100)
                if isinstance(update, str):
                    self.corpus_status.set(update)
                else:
                    self.last_corpus_export = update, append
                    self.corpus_sources_button.state(["!disabled"])
                    action = "Appended to" if append else "Corpus saved to"
                    self.corpus_status.set(
                        f"{action} {update.path} · {update.files:,} source files · {update.total_bytes:,} bytes"
                    )
                self.corpus_cancel = None
                self.corpus_worker = None
                self.corpus_stop_button.configure(state="disabled")
                self._update_input_actions()
                return
            if self.corpus_cancel is not None and not self.corpus_cancel.is_set():
                if update.stage in ("writing", "validating", "appending"):
                    percent = 100 * update.processed_bytes / max(1, update.total_bytes)
                    if self.corpus_progress.cget("mode") == "indeterminate":
                        self.corpus_progress.stop()
                    self.corpus_progress.configure(mode="determinate", value=percent)
                    action = {
                        "writing": f"Writing corpus from {update.files:,} files",
                        "validating": "Validating existing corpus",
                        "appending": f"Appending to corpus from {update.files:,} files",
                    }[update.stage]
                    self.corpus_status.set(f"{action} · {update.processed_bytes:,} / "
                                           f"{update.total_bytes:,} bytes ({percent:.0f}%)")
                else:
                    self.corpus_status.set(self._import_status(
                        update.stage, update.files, update.path, update.processed_bytes))
        elif self.corpus_worker is not None and not self.corpus_worker.is_alive():
            self.corpus_progress.stop()
            self.corpus_progress.configure(mode="determinate", value=0)
            cancelled = self.corpus_cancel is not None and self.corpus_cancel.is_set()
            self.corpus_status.set("Corpus operation cancelled." if cancelled else "Corpus operation stopped unexpectedly.")
            self.corpus_cancel = None
            self.corpus_worker = None
            self.corpus_stop_button.configure(state="disabled")
            self._update_input_actions()
            return
        self.root.after(100, self._poll_corpus, updates, append)

    def _view_corpus_sources(self) -> None:
        if self.last_corpus_export is None:
            return
        result, append = self.last_corpus_export
        viewer = tk.Toplevel(self.root)
        viewer.title("Corpus sources")
        viewer.transient(self.root)
        viewer.geometry("760x420")
        panel = ttk.Frame(viewer, style="Layer.TFrame", padding=16)
        panel.pack(fill="both", expand=True)
        action = "appended to" if append else "used for"
        ttk.Label(panel, text=f"{result.files:,} source files {action} {result.path}", style="Layer.TLabel",
                  wraplength=700).pack(anchor="w", pady=(0, 8))
        frame, text = self._text_area(panel, height=12, readonly=True)
        frame.pack(fill="both", expand=True)
        paths = "\n".join(str(path) for path in result.sources)
        self._set_readonly_text(text, paths)

        def copy_paths() -> None:
            self.root.clipboard_clear()
            self.root.clipboard_append(paths)

        ttk.Button(panel, text="Copy paths", command=copy_paths).pack(anchor="e", pady=(8, 0))

    def _use_input_sources(self) -> None:
        self.source.set("file")
        self._source_changed()
        self.tabs.select(self.training_tab)

    def _inspect_corpus(self) -> None:
        """Open a .tp4, .ita2, or .txt corpus, preview its decoded UTF-8 text, and optionally save it."""
        path = filedialog.askopenfilename(
            parent=self.root,
            title="Decode or inspect corpus",
            filetypes=(
                ("Supported corpora", "*.tp4 *.ita2 *.txt"),
                ("Packed Toki Pona", "*.tp4"),
                ("Binary ITA2", "*.ita2"),
                ("UTF-8 text", "*.txt"),
                ("All files", "*"),
            ),
        )
        if not path:
            return
        source_path = Path(path)
        try:
            preview, truncated = decode_corpus_preview(source_path)
        except Exception as exc:
            messagebox.showerror("Cannot read corpus", str(exc), parent=self.root)
            return

        viewer = tk.Toplevel(self.root)
        viewer.title(f"Corpus preview · {source_path.name}")
        viewer.transient(self.root)
        viewer.geometry("760x480")
        panel = ttk.Frame(viewer, style="Layer.TFrame", padding=16)
        panel.pack(fill="both", expand=True)
        note = "Showing first 128 KiB of decoded UTF-8 text." if truncated else "Showing full decoded UTF-8 text."
        ttk.Label(panel, text=f"{source_path} · {note}", style="Layer.TLabel", wraplength=700).pack(
            anchor="w", pady=(0, 8)
        )
        frame, text = self._text_area(panel, height=14, readonly=True)
        frame.pack(fill="both", expand=True)
        self._set_readonly_text(text, preview)

        actions = ttk.Frame(panel, style="Layer.TFrame")
        actions.pack(fill="x", pady=(8, 0))
        status_var = tk.StringVar()
        ttk.Label(actions, textvariable=status_var, style="FieldLabel.TLabel").pack(side="left", fill="x", expand=True)

        def copy_preview() -> None:
            self.root.clipboard_clear()
            self.root.clipboard_append(preview)
            status_var.set("Copied preview to clipboard.")

        def save_decoded() -> None:
            destination = filedialog.asksaveasfilename(
                parent=viewer,
                title="Save decoded UTF-8 text",
                initialfile=f"{source_path.stem}-decoded.txt",
                defaultextension=".txt",
                filetypes=(("UTF-8 text", "*.txt"),),
            )
            if not destination:
                return
            try:
                if source_path.suffix.lower() in (".tp4", ".ita2"):
                    written = unpack_corpus(source_path, Path(destination), Event())
                else:
                    # Copy full text for plain UTF-8 files without truncating at the preview limit.
                    content, _ = decode_corpus_preview(source_path, max_bytes=1024 * 1024 * 1024)
                    Path(destination).write_text(content, encoding="utf-8")
                    written = len(content.encode("utf-8"))
                status_var.set(f"Saved {written:,} UTF-8 bytes to {Path(destination).name}.")
            except Exception as exc:
                messagebox.showerror("Cannot save decoded corpus", str(exc), parent=viewer)

        ttk.Button(actions, text="Save decoded UTF-8…", style="Tertiary.TButton", command=save_decoded).pack(
            side="right", padx=(8, 0)
        )
        ttk.Button(actions, text="Copy preview", command=copy_preview).pack(side="right")

    def _update_header_backend_badge(self) -> None:
        """Keep the header backend summary synchronized with active hardware state."""
        hw = self._hw
        parts: list[str] = []
        if hw.get("cuda_devices"):
            devices = ", ".join(str(idx) for idx in hw["cuda_devices"])
            parts.append(f"CUDA {devices}")
        if hw.get("tpu_device") is not None:
            parts.append(f"TPU {hw['tpu_device']}")
        if not parts:
            parts.append(hw.get("native") or "NumPy fallback")
        torch_info = hw.get("torch") or {}
        if torch_info.get("cuda_available"):
            parts.append(f"PyTorch CUDA ({torch_info.get('cuda_count', 0)})")
        self.header_backend_var.set(" · ".join(parts))

    def _build_system(self, body: ttk.Frame) -> None:
        """Present runtime, accelerator configuration, and artifact details in a Carbon-style workspace tab."""
        ttk.Label(body, text="System overview", style="Title.TLabel").pack(anchor="w", pady=(0, 6))
        ttk.Label(
            body,
            text="Local runtime, hardware accelerators, numerical backend, and checkpoint location.",
            style="TLabel",
        ).pack(anchor="w", pady=(0, 16))

        locations = ttk.Frame(body, style="Layer.TFrame", padding=16)
        locations.pack(fill="x", pady=(0, 16))
        ttk.Label(locations, text="Storage locations", style="LayerHeading.TLabel").pack(anchor="w")
        self._location_picker(locations, "Checkpoint folder", self.checkpoint_dir, self._choose_checkpoint_dir)
        self._location_picker(locations, "Settings folder", self.settings_dir_var, self._choose_settings_dir)

        accel = ttk.Frame(body, style="Layer.TFrame", padding=16)
        accel.pack(fill="x", pady=(0, 16))
        ttk.Label(accel, text="Accelerator configuration", style="LayerHeading.TLabel").pack(anchor="w", pady=(0, 8))
        accel_grid = ttk.Frame(accel, style="Layer.TFrame")
        accel_grid.pack(fill="x")
        accel_grid.columnconfigure(0, weight=1, uniform="accel")
        accel_grid.columnconfigure(1, weight=1, uniform="accel")
        cuda_col = ttk.Frame(accel_grid, style="Layer.TFrame")
        cuda_col.grid(row=0, column=0, sticky="ew", padx=(0, 12))
        ttk.Label(cuda_col, text="CUDA devices (e.g. 0, 0,1, all)", style="FieldLabel.TLabel").pack(anchor="w", pady=(0, 4))
        self._input(cuda_col, self.cuda_devices_var).pack(fill="x")
        tpu_col = ttk.Frame(accel_grid, style="Layer.TFrame")
        tpu_col.grid(row=0, column=1, sticky="ew")
        ttk.Label(tpu_col, text="TPU device index (e.g. 0)", style="FieldLabel.TLabel").pack(anchor="w", pady=(0, 4))
        self._input(tpu_col, self.tpu_device_var).pack(fill="x")
        accel_actions = ttk.Frame(accel, style="Layer.TFrame")
        accel_actions.pack(fill="x", pady=(10, 0))
        ttk.Checkbutton(accel_actions, text="Force NumPy fallback (disable native/GPU/TPU)",
                        variable=self.force_fallback_var).pack(side="left")
        ttk.Button(accel_actions, text="Apply & reload backend", style="Tertiary.TButton",
                   command=self._apply_backend_config).pack(side="right")

        cards = ttk.Frame(body)
        cards.pack(fill="both", expand=True)
        for column in range(2):
            cards.columnconfigure(column, weight=1, uniform="system_card")
        cards.rowconfigure(0, weight=1)
        cards.rowconfigure(1, weight=1)

        runtime = ttk.Frame(cards, style="Layer.TFrame", padding=18)
        runtime.grid(row=0, column=0, sticky="nsew", padx=(0, 12), pady=(0, 12))
        backend = ttk.Frame(cards, style="Layer.TFrame", padding=18)
        backend.grid(row=0, column=1, sticky="nsew", pady=(0, 12))
        precision = ttk.Frame(cards, style="Layer.TFrame", padding=18)
        precision.grid(row=1, column=0, sticky="nsew", padx=(0, 12))
        artifacts = ttk.Frame(cards, style="Layer.TFrame", padding=18)
        artifacts.grid(row=1, column=1, sticky="nsew")

        self.sys_os_var = tk.StringVar()
        self.sys_arch_var = tk.StringVar()
        self.sys_cores_var = tk.StringVar()
        self.sys_torch_var = tk.StringVar()
        self.sys_native_var = tk.StringVar()
        self.sys_int4_var = tk.StringVar()
        self.sys_cuda_var = tk.StringVar()
        self.sys_tpu_var = tk.StringVar()
        self.sys_simd_flags_var = tk.StringVar()
        self.sys_blas_var = tk.StringVar()

        self._system_card(runtime, "Runtime", (
            ("Operating system", self.sys_os_var),
            ("Architecture", self.sys_arch_var),
            ("CPU cores", self.sys_cores_var),
            ("PyTorch resident FP32", self.sys_torch_var),
        ))
        self._system_card(backend, "Numerical backend", (
            ("FP64 CPU kernels", self.sys_native_var),
            ("INT4 CPU kernel", self.sys_int4_var),
            ("CUDA / cuBLAS", self.sys_cuda_var),
            ("Google Cloud TPU", self.sys_tpu_var),
            ("CPU acceleration", self.sys_simd_flags_var),
            ("NumPy BLAS", self.sys_blas_var),
        ))
        self._system_card(precision, "Compute profile", (
            ("Model precision", ", ".join(p.upper() for p in PRECISIONS)),
            ("Text encodings", ", ".join(TOKENIZERS)),
            ("Sampling dtype", "float64"),
            ("Model family", "Mixture of Experts transformer"),
        ))
        self._system_card(artifacts, "Training artifacts", (
            ("Checkpoint folder", self.checkpoint_dir),
            ("Model configuration", "config.json"),
            ("Model weights", "weights_fp64.npz"),
        ))
        self._refresh_system_cards()

    def _refresh_system_cards(self) -> None:
        hw = self._hw
        self.sys_os_var.set(str(hw["platform"]))
        self.sys_arch_var.set(str(hw["architecture"]))
        self.sys_cores_var.set(str(hw["cores"] or "Unknown"))

        torch_info = hw.get("torch") or {}
        if torch_info.get("available"):
            cuda_suffix = (
                f" · {torch_info['cuda_count']} CUDA GPU(s)"
                if torch_info.get("cuda_available")
                else " · CPU only"
            )
            self.sys_torch_var.set(f"PyTorch {torch_info.get('version')}{cuda_suffix}")
        else:
            self.sys_torch_var.set("Not installed (pip install -e '.[cuda-training]')")

        self.sys_native_var.set(hw["native"] or "NumPy fallback")
        self.sys_int4_var.set("Available" if hw.get("int4_kernel") else "Integer fallback")

        if hw.get("cuda_devices"):
            devices = ", ".join(str(idx) for idx in hw["cuda_devices"])
            self.sys_cuda_var.set(f"Active (devices: {devices})")
        elif hw.get("cuda_error"):
            self.sys_cuda_var.set(f"Error: {hw['cuda_error']}")
        else:
            self.sys_cuda_var.set("Not configured")

        if hw.get("tpu_device") is not None:
            self.sys_tpu_var.set(f"Active (device {hw['tpu_device']})")
        elif hw.get("tpu_error"):
            self.sys_tpu_var.set(f"Error: {hw['tpu_error']}")
        else:
            self.sys_tpu_var.set("Not configured")

        flags = [
            f"Accelerate: {'Yes' if hw.get('accelerate') else 'No'}",
            f"NEON: {'Yes' if hw.get('neon') else 'No'}",
            f"AVX2+FMA: {'Yes' if hw.get('avx2_fma') else 'No'}",
        ]
        self.sys_simd_flags_var.set(" · ".join(flags))
        self.sys_blas_var.set(str(hw["numpy_blas"]))
        self._update_header_backend_badge()

    def _apply_backend_config(self) -> None:
        self._hw = reload_backend(
            cuda_devices=self.cuda_devices_var.get(),
            tpu_device=self.tpu_device_var.get(),
            force_fallback=self.force_fallback_var.get(),
        )
        self._refresh_system_cards()
        self._model_size_changed()

    def _build_speculative_and_serve(self, body: ttk.Frame) -> None:
        """Expose lossless speculative decoding benchmarks and the OpenAI-compatible local server."""
        ttk.Label(body, text="Speculative decoding & server", style="Title.TLabel").pack(anchor="w", pady=(0, 16))
        columns = ttk.Frame(body)
        columns.pack(fill="both", expand=True)
        columns.columnconfigure(0, weight=1, uniform="spec_col")
        columns.columnconfigure(1, weight=1, uniform="spec_col")
        columns.rowconfigure(0, weight=1)

        bench_panel = ttk.Frame(columns, style="Layer.TFrame", padding=16)
        bench_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        srv_panel = ttk.Frame(columns, style="Layer.TFrame", padding=16)
        srv_panel.grid(row=0, column=1, sticky="nsew")

        ttk.Label(bench_panel, text="Speculative benchmark", style="LayerHeading.TLabel").pack(anchor="w", pady=(0, 8))
        mode_row = ttk.Frame(bench_panel, style="Layer.TFrame")
        mode_row.pack(fill="x", pady=(0, 8))
        for label, value in (("Use preset", "preset"), ("Use checkpoints", "checkpoint")):
            ttk.Radiobutton(mode_row, text=label, value=value, variable=self.spec_source_mode,
                            command=self._spec_source_changed).pack(side="left", padx=(0, 12))

        source_container = ttk.Frame(bench_panel, style="Layer.TFrame")
        source_container.pack(fill="x")
        self.spec_preset_row = ttk.Frame(source_container, style="Layer.TFrame")
        for idx, (label, var, choices) in enumerate((
            ("Preset", self.spec_preset, ("tiny", "small")),
            ("Precision", self.spec_precision, PRECISIONS),
            ("Encoding", self.spec_tokenizer, TOKENIZERS),
        )):
            col = ttk.Frame(self.spec_preset_row, style="Layer.TFrame")
            col.grid(row=0, column=idx, sticky="ew", padx=(0, 8) if idx < 2 else 0, pady=(0, 8))
            self.spec_preset_row.columnconfigure(idx, weight=1, uniform="spec_preset")
            ttk.Label(col, text=label, style="FieldLabel.TLabel").pack(anchor="w", pady=(0, 4))
            self._input(col, var, choices=choices).pack(fill="x")
        self.spec_tokenizer.trace_add("write", self._spec_tokenizer_changed)

        self.spec_ckpt_row = ttk.Frame(source_container, style="Layer.TFrame")
        self._qa_path(self.spec_ckpt_row, "Target checkpoint folder", self.spec_target_ckpt).pack(fill="x")
        self.spec_latest_button = ttk.Button(
            self.spec_ckpt_row, text="Use latest training checkpoint", state="disabled",
            command=lambda: self.spec_target_ckpt.set(self.latest_checkpoint or ""),
        )
        self.spec_latest_button.pack(anchor="w", pady=(0, 8))
        self._qa_path(self.spec_ckpt_row, "Draft checkpoint folder (optional)",
                      self.spec_draft_ckpt, clearable=True).pack(fill="x")

        ttk.Label(bench_panel, text="Prompt (blank uses tokenizer default)", style="FieldLabel.TLabel").pack(
            anchor="w", pady=(4, 4)
        )
        self._input(bench_panel, self.spec_prompt).pack(fill="x", pady=(0, 8))

        params_grid = ttk.Frame(bench_panel, style="Layer.TFrame")
        params_grid.pack(fill="x", pady=(0, 4))
        for idx, (label, var) in enumerate((
            ("Max tokens", self.spec_max_tokens),
            ("Draft steps", self.spec_draft_steps),
            ("Temperature", self.spec_temperature),
            ("Top-K", self.spec_top_k),
            ("Top-P", self.spec_top_p),
            ("Seed", self.spec_seed),
        )):
            self._field(params_grid, label, var, idx)
        ttk.Checkbutton(bench_panel, text="Adaptive draft steps (1–8+)", variable=self.spec_adaptive).pack(
            anchor="w", pady=(0, 10)
        )

        bench_actions = ttk.Frame(bench_panel, style="Layer.TFrame")
        bench_actions.pack(fill="x", pady=(0, 8))
        self.spec_run_button = ttk.Button(bench_actions, text="Run benchmark", style="Accent.TButton",
                                          command=self._spec_start)
        self.spec_run_button.pack(side="left")
        self.spec_stop_button = ttk.Button(bench_actions, text="Stop", state="disabled", command=self._spec_stop)
        self.spec_stop_button.pack(side="left", padx=(8, 0))
        self.spec_save_button = ttk.Button(bench_actions, text="Save report…", state="disabled",
                                           command=self._spec_export)
        self.spec_save_button.pack(side="right")

        spec_status_lbl = ttk.Label(bench_panel, textvariable=self.spec_status, style="Layer.TLabel", justify="left")
        spec_status_lbl.pack(fill="x", pady=(0, 6))
        spec_status_lbl.bind("<Configure>", lambda event: spec_status_lbl.configure(wraplength=event.width))
        self.spec_progress = ttk.Progressbar(bench_panel, mode="indeterminate", length=1)
        self.spec_progress.pack(fill="x", pady=(0, 8))
        spec_area, self.spec_output = self._text_area(bench_panel, height=10, readonly=True)
        spec_area.pack(fill="both", expand=True)

        ttk.Label(srv_panel, text="Local API server", style="LayerHeading.TLabel").pack(anchor="w", pady=(0, 8))
        ttk.Label(
            srv_panel,
            text="Serves the target/draft models selected on the left via FastAPI + Uvicorn.",
            style="FieldLabel.TLabel",
            justify="left",
        ).pack(anchor="w", pady=(0, 10))
        srv_grid = ttk.Frame(srv_panel, style="Layer.TFrame")
        srv_grid.pack(fill="x", pady=(0, 8))
        for idx, (label, var) in enumerate((
            ("Host", self.srv_host),
            ("Port", self.srv_port),
            ("Default max tokens", self.srv_max_tokens),
            ("Default draft steps", self.srv_draft_steps),
            ("Max concurrent (opt.)", self.srv_max_concurrent),
            ("Timeout s (opt.)", self.srv_timeout),
        )):
            self._field(srv_grid, label, var, idx)

        srv_buttons = ttk.Frame(srv_panel, style="Layer.TFrame")
        srv_buttons.pack(fill="x", pady=(0, 10))
        self.srv_start_button = ttk.Button(srv_buttons, text="Start server", style="Accent.TButton",
                                         command=self._server_start)
        self.srv_start_button.pack(side="left")
        self.srv_stop_button = ttk.Button(srv_buttons, text="Stop server", style="Secondary.TButton",
                                        state="disabled", command=self._server_stop)
        self.srv_stop_button.pack(side="left", padx=(8, 0))
        self.srv_refresh_button = ttk.Button(srv_buttons, text="Refresh metrics", style="Tertiary.TButton",
                                           state="disabled", command=self._server_refresh_metrics)
        self.srv_refresh_button.pack(side="right")

        srv_status_lbl = ttk.Label(srv_panel, textvariable=self.srv_status, style="Layer.TLabel", justify="left")
        srv_status_lbl.pack(fill="x", pady=(0, 8))
        srv_status_lbl.bind("<Configure>", lambda event: srv_status_lbl.configure(wraplength=event.width))

        ttk.Label(srv_panel, text="Endpoints", style="FieldLabel.TLabel").pack(anchor="w", pady=(0, 4))
        endpoints_area, endpoints_text = self._text_area(srv_panel, height=6, readonly=True)
        endpoints_area.pack(fill="x", pady=(0, 12))
        self._set_readonly_text(
            endpoints_text,
            "GET  /health\n"
            "GET  /v1/models\n"
            "GET  /v1/metrics\n"
            "POST /v1/completions (JSON + SSE)\n"
            "POST /v1/chat/completions (JSON + SSE)\n"
            "POST /v1/speculative/benchmark",
        )
        ttk.Label(srv_panel, text="Live server metrics", style="FieldLabel.TLabel").pack(anchor="w", pady=(0, 4))
        srv_metrics_lbl = ttk.Label(srv_panel, textvariable=self.srv_metrics_var, style="SystemValue.TLabel",
                                    justify="left")
        srv_metrics_lbl.pack(anchor="w", fill="x")
        srv_metrics_lbl.bind("<Configure>", lambda event: srv_metrics_lbl.configure(wraplength=event.width))
        self._spec_source_changed()

    def _spec_tokenizer_changed(self, *_: str) -> None:
        default_byte = "FP64 precision enables exact MoE routing:"
        current = self.spec_prompt.get().strip()
        if current in ("", default_byte, TOKI_PONA_PROMPT):
            self.spec_prompt.set(TOKI_PONA_PROMPT if self.spec_tokenizer.get() == "toki-pona" else default_byte)

    def _spec_source_changed(self, *_: str) -> None:
        self.spec_preset_row.pack_forget()
        self.spec_ckpt_row.pack_forget()
        if self.spec_source_mode.get() == "checkpoint":
            self.spec_ckpt_row.pack(fill="x")
        else:
            self.spec_preset_row.pack(fill="x")

    def _spec_model_kwargs(self) -> dict:
        if self.spec_source_mode.get() == "checkpoint":
            target = self.spec_target_ckpt.get().strip()
            if not target:
                raise ValueError("Choose a target checkpoint folder or switch to Preset mode.")
            draft = self.spec_draft_ckpt.get().strip() or None
            return {"target_ckpt": Path(target), "draft_ckpt": Path(draft) if draft else None}
        return {
            "preset": self.spec_preset.get(),
            "precision": self.spec_precision.get(),
            "tokenizer": self.spec_tokenizer.get(),
        }

    def _spec_start(self) -> None:
        if self.spec_cancel is not None:
            return
        try:
            model_kwargs = self._spec_model_kwargs()
            max_tokens = self._parse_int(self.spec_max_tokens.get(), "Max tokens")
            draft_steps = self._parse_int(self.spec_draft_steps.get(), "Draft steps")
            temperature = self._parse_float(self.spec_temperature.get(), "Temperature")
            top_k = self._parse_int(self.spec_top_k.get(), "Top-K")
            top_p = self._parse_float(self.spec_top_p.get(), "Top-P")
            seed_raw = self.spec_seed.get().strip()
            seed = self._parse_int(seed_raw, "Seed") if seed_raw else None
            if max_tokens < 1 or draft_steps < 1 or temperature < 0.0 or top_k < 0 or not (0.0 < top_p <= 1.0):
                raise ValueError("Check that benchmark parameters are within valid bounds.")
        except ValueError as exc:
            self.spec_status.set(str(exc))
            return

        cancel = self.spec_cancel = Event()
        messages: SimpleQueue = SimpleQueue()
        self.spec_result = None
        self._set_readonly_text(self.spec_output, "")
        self.spec_run_button.state(["disabled"])
        self.spec_save_button.state(["disabled"])
        self.spec_stop_button.state(["!disabled"])
        self.spec_status.set("Running speculative vs autoregressive benchmark…")
        self.spec_progress.start()

        prompt = self.spec_prompt.get()
        adaptive = self.spec_adaptive.get()

        def work() -> None:
            try:
                report = run_speculative_benchmark(
                    **model_kwargs,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    draft_steps=draft_steps,
                    adaptive_draft_steps=adaptive,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    seed=seed,
                )
                if cancel.is_set():
                    messages.put(("cancelled", None))
                else:
                    messages.put(("complete", report))
            except Exception as exc:
                messages.put(("failed", str(exc)))

        Thread(target=work, name="fp64-spec-benchmark", daemon=True).start()
        self.root.after(100, self._spec_poll, messages)

    def _spec_stop(self) -> None:
        if self.spec_cancel is not None:
            self.spec_cancel.set()
            self.spec_stop_button.state(["disabled"])
            self.spec_status.set("Stopping after current generation finishes…")

    def _spec_poll(self, messages: SimpleQueue) -> None:
        if self._closed:
            return
        try:
            event, data = messages.get_nowait()
        except Empty:
            self.root.after(100, self._spec_poll, messages)
            return

        self.spec_progress.stop()
        cancelled = bool(self.spec_cancel and self.spec_cancel.is_set())
        self.spec_cancel = None
        self.spec_run_button.state(["!disabled"])
        self.spec_stop_button.state(["disabled"])
        if cancelled or event == "cancelled":
            self.spec_status.set("Benchmark stopped.")
            return
        if event == "failed":
            self.spec_status.set(f"Benchmark failed · {data}")
            return

        assert isinstance(data, dict)
        self.spec_result = data
        self.spec_save_button.state(["!disabled"])
        try:
            saved_path = save_benchmark_result(self.trainer.output_dir, "speculative", data)
            self.spec_status.set(f"Benchmark complete · saved to {saved_path.name}")
        except OSError as exc:
            self.spec_status.set(f"Benchmark complete · could not save report: {exc}")

        spec = data["speculative"]
        base = data["autoregressive"]
        greedy_match = data.get("exact_greedy_match")
        match_text = "Exact match" if greedy_match is True else ("Mismatch" if greedy_match is False else "Stochastic")
        lines = [
            f"Target: {data['target_model']} ({data['target_precision'].upper()}) · Draft: {data['draft_model']} ({data['draft_precision'].upper()})",
            f"Encoding: {data['tokenizer']} · Verification: {match_text} · Speedup: {data['speedup']:.2f}x",
            "",
            f"{'Speculative':<18} {spec['tokens_per_second']:>7.1f} tok/s  ({spec['total_time_s']*1000:.1f} ms · prefill {spec['prefill_time_s']*1000:.1f} ms · decode {spec['decode_time_s']*1000:.1f} ms)",
            f"{'Autoregressive':<18} {base['tokens_per_second']:>7.1f} tok/s  ({base['total_time_s']*1000:.1f} ms · prefill {base['prefill_time_s']*1000:.1f} ms · decode {base['decode_time_s']*1000:.1f} ms)",
            "",
            f"Acceptance rate: {spec['acceptance_rate']*100:.1f}% ({spec['total_draft_accepted']}/{spec['total_draft_proposed']})",
            f"Mean tokens/round: {spec['mean_tokens_per_round']:.2f} · Final draft depth: {spec['final_draft_steps']}",
            f"Max prob-sum drift: {spec['max_prob_sum_drift']:.3e}",
            "",
            "Sample continuation:",
            data.get("generated_text", ""),
        ]
        self._set_readonly_text(self.spec_output, "\n".join(lines))

    def _spec_export(self) -> None:
        if self.spec_result is None:
            return
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Save speculative benchmark report",
            defaultextension=".json",
            initialfile="speculative-report.json",
            filetypes=(("JSON files", "*.json"),),
        )
        if not path:
            return
        try:
            _atomic_write_json(Path(path).resolve(), self.spec_result)
        except OSError as exc:
            messagebox.showerror("Cannot save report", str(exc), parent=self.root)

    def _server_start(self) -> None:
        if self._uvicorn_server is not None:
            return
        try:
            model_kwargs = self._spec_model_kwargs()
            host = self.srv_host.get().strip() or "127.0.0.1"
            port = self._parse_int(self.srv_port.get(), "Port")
            max_tokens = self._parse_int(self.srv_max_tokens.get(), "Default max tokens")
            draft_steps = self._parse_int(self.srv_draft_steps.get(), "Default draft steps")
            conc_raw = self.srv_max_concurrent.get().strip()
            max_concurrent = self._parse_int(conc_raw, "Max concurrent requests") if conc_raw else None
            timeout_raw = self.srv_timeout.get().strip()
            timeout_s = self._parse_float(timeout_raw, "Inference timeout") if timeout_raw else None
            target, draft = load_studio_models(**model_kwargs)
            server_cfg = ServerConfig(
                host=host,
                port=port,
                default_max_tokens=max_tokens,
                default_draft_steps=draft_steps,
                max_concurrent_requests=max_concurrent,
                inference_timeout_s=timeout_s,
            )
            import uvicorn
            from .server import create_app

            app = create_app(target_model=target, draft_model=draft, server_config=server_cfg)
            config = uvicorn.Config(app, host=host, port=port, log_level="warning")
            server = uvicorn.Server(config)
            # Keep background server thread from altering main-thread signal handlers.
            server.install_signal_handlers = lambda: None
        except Exception as exc:
            messagebox.showerror("Cannot start server", str(exc), parent=self.root)
            return

        self._server_generation += 1
        generation = self._server_generation
        self._uvicorn_server = server
        self._server_app = app
        self.srv_start_button.state(["disabled"])
        self.srv_stop_button.state(["!disabled"])
        self.srv_refresh_button.state(["!disabled"])
        self.srv_status.set(f"Running at http://{host}:{port} · {target.config.name} ({target.config.precision.upper()})")
        self._server_refresh_metrics()

        def serve() -> None:
            error = None
            try:
                server.run()
            except Exception as exc:
                error = str(exc)
            # Deliver exit notification via the main Tk thread when not closed.
            if not self._closed:
                with suppress(tk.TclError):
                    self.root.after(0, self._server_exited, generation, error)

        self._server_thread = Thread(target=serve, name="fp64-server", daemon=True)
        self._server_thread.start()

    def _server_exited(self, generation: int, error: str | None) -> None:
        if self._closed or generation != self._server_generation:
            return
        self._uvicorn_server = None
        self._server_thread = None
        self._server_app = None
        self.srv_start_button.state(["!disabled"])
        self.srv_stop_button.state(["disabled"])
        self.srv_refresh_button.state(["disabled"])
        self.srv_status.set(f"Server error: {error}" if error else "Server stopped")

    def _server_stop(self) -> None:
        if self._uvicorn_server is not None:
            self._uvicorn_server.should_exit = True
            self.srv_stop_button.state(["disabled"])
            self.srv_status.set("Stopping server…")

    def _server_refresh_metrics(self) -> None:
        if self._server_app is None:
            return
        metrics = self._server_app.state.metrics.to_dict()
        hist = metrics.get("expert_routing_histogram") or []
        hist_summary = f"{len(hist)} experts tracked" if hist else "None yet"
        self.srv_metrics_var.set(
            f"Requests: {metrics['total_requests']} "
            f"(speculative {metrics['speculative_requests']} · autoregressive {metrics['autoregressive_requests']})\n"
            f"Tokens: {metrics['total_prompt_tokens']} prompt · {metrics['total_generated_tokens']} generated\n"
            f"Acceptance: {metrics['mean_acceptance_rate']*100:.1f}% "
            f"({metrics['total_draft_accepted']}/{metrics['total_draft_proposed']})\n"
            f"Max prob drift: {metrics['max_prob_sum_drift']:.3e} · Routing: {hist_summary}"
        )

    def _location_picker(self, parent: ttk.Frame, label: str, variable: tk.StringVar, command) -> None:
        """Show a selectable folder path and keep its chooser beside the field."""
        row = ttk.Frame(parent, style="Layer.TFrame")
        row.pack(fill="x", pady=(10, 0))
        ttk.Label(row, text=label, style="FieldLabel.TLabel").pack(anchor="w")
        controls = ttk.Frame(row, style="Layer.TFrame")
        controls.pack(fill="x", pady=(3, 0))
        ttk.Entry(controls, textvariable=variable, state="readonly").pack(side="left", fill="x", expand=True)
        ttk.Button(controls, text="Choose…", command=command).pack(side="left", padx=(8, 0))
        variable.trace_add("write", self._schedule_preference_saving)

    def _choose_checkpoint_dir(self) -> None:
        """Change where future training runs save checkpoints."""
        current = self.trainer.snapshot()
        if current and current["status"] in ACTIVE:
            messagebox.showinfo("Training in progress", "Choose a checkpoint folder after the current run finishes.", parent=self.root)
            return
        selected = filedialog.askdirectory(parent=self.root, title="Choose checkpoint folder",
                                           initialdir=self.trainer.output_dir, mustexist=False)
        if selected:
            resolved = Path(selected).expanduser().resolve()
            with self.trainer.lock:
                if self.trainer.run and self.trainer.run.status in ACTIVE:
                    active = True
                else:
                    active = False
                    self.trainer.output_dir = resolved
            if active:
                messagebox.showinfo("Training in progress", "Choose a checkpoint folder after the current run finishes.", parent=self.root)
                return
            self.checkpoint_dir.set(str(resolved))

    def _choose_settings_dir(self) -> None:
        """Move Studio preferences to a user-selected folder and save them there."""
        selected = filedialog.askdirectory(parent=self.root, title="Choose settings folder",
                                           initialdir=self.settings_dir, mustexist=False)
        if selected:
            self.settings_dir = Path(selected).expanduser().resolve()
            self._settings_dir_cli_override = False
            self._preferences_file = self.settings_dir / _preferences_path().name
            # Updating settings_dir_var schedules a debounced save; _save_preferences cancels it
            # so only one write occurs.
            self.settings_dir_var.set(str(self.settings_dir))
            self._save_preferences()

    @staticmethod
    def _system_card(parent: ttk.Frame, title: str, rows: tuple[tuple[str, str | tk.StringVar], ...]) -> None:
        """Keep system facts in consistent label/value rows for quick scanning."""
        ttk.Label(parent, text=title, style="LayerHeading.TLabel").pack(anchor="w", pady=(0, 12))
        for label, value in rows:
            row = ttk.Frame(parent, style="Layer.TFrame")
            row.pack(fill="x", pady=(0, 10))
            ttk.Label(row, text=label, style="FieldLabel.TLabel").pack(anchor="w")
            label_kwargs = {"textvariable": value} if isinstance(value, tk.StringVar) else {"text": value}
            value_label = ttk.Label(row, **label_kwargs, style="SystemValue.TLabel", justify="left", wraplength=1)
            value_label.pack(anchor="w", fill="x", pady=(2, 0))
            value_label.bind("<Configure>", lambda event, widget=value_label: widget.configure(wraplength=event.width))

    def _build_benchmark(self, body: ttk.Frame) -> None:
        self.qa_dataset = tk.StringVar(value="QuAC")
        self.qa_mode = tk.StringVar(value="checkpoint")
        self.qa_data = tk.StringVar()
        self.qa_predictions = tk.StringVar()
        self.qa_checkpoint = tk.StringVar()
        self.qa_evidence = tk.StringVar()
        self.qa_limit = tk.StringVar(value="5")
        self.qa_answer_tokens = tk.StringVar(value="64")
        self.qa_limit_label = tk.StringVar()
        self.qa_status = tk.StringVar(value="Choose a dataset file and an answer source.")

        ttk.Label(body, text="Evaluate question answering", style="Title.TLabel").pack(anchor="w", pady=(0, 16))
        columns = ttk.Frame(body)
        columns.pack(fill="both", expand=True)
        columns.columnconfigure(0, weight=1, uniform="benchmark")
        columns.columnconfigure(1, weight=1, uniform="benchmark")
        columns.rowconfigure(0, weight=1)
        form = ttk.Frame(columns, style="Layer.TFrame", padding=16)
        form.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        results = ttk.Frame(columns, style="Layer.TFrame", padding=16)
        results.grid(row=0, column=1, sticky="nsew")

        ttk.Label(form, text="Setup", style="LayerHeading.TLabel").pack(anchor="w", pady=(0, 12))
        ttk.Label(form, text="Dataset", style="FieldLabel.TLabel").pack(anchor="w", pady=(0, 4))
        self._input(form, self.qa_dataset, choices=tuple(QA_DATASETS)).pack(fill="x", pady=(0, 10))
        self._qa_path(form, "Labeled dataset JSON", self.qa_data, patterns="*.json").pack(fill="x")

        modes = ttk.Frame(form, style="Layer.TFrame")
        modes.pack(fill="x", pady=(4, 8))
        for label, value in (("Use checkpoint", "checkpoint"), ("Score predictions", "predictions")):
            ttk.Radiobutton(modes, text=label, value=value, variable=self.qa_mode,
                            command=self._qa_source_changed).pack(side="left", padx=(0, 12))
        source = ttk.Frame(form, style="Layer.TFrame")
        source.pack(fill="x")
        self.qa_checkpoint_row = ttk.Frame(source, style="Layer.TFrame")
        self._qa_path(self.qa_checkpoint_row, "Checkpoint folder", self.qa_checkpoint).pack(fill="x")
        self.qa_latest_button = ttk.Button(
            self.qa_checkpoint_row, text="Use latest training checkpoint", state="disabled",
            command=lambda: self.qa_checkpoint.set(self.latest_checkpoint or ""),
        )
        self.qa_latest_button.pack(anchor="w", pady=(0, 8))
        self.qa_evidence_row = self._qa_path(
            self.qa_checkpoint_row, "TriviaQA evidence folder (optional)", self.qa_evidence,
        )
        self.qa_predictions_row = self._qa_path(
            source, "Prediction file", self.qa_predictions, patterns="*.json *.jsonl",
        )

        limits = ttk.Frame(form, style="Layer.TFrame")
        limits.pack(fill="x", pady=(0, 12))
        limit = ttk.Frame(limits, style="Layer.TFrame")
        limit.pack(side="left", fill="x", expand=True, padx=(0, 12))
        ttk.Label(limit, textvariable=self.qa_limit_label, style="FieldLabel.TLabel").pack(anchor="w", pady=(0, 4))
        self._input(limit, self.qa_limit).pack(fill="x")
        self.qa_tokens_row = ttk.Frame(limits, style="Layer.TFrame")
        ttk.Label(self.qa_tokens_row, text="Max answer tokens", style="FieldLabel.TLabel").pack(anchor="w", pady=(0, 4))
        self._input(self.qa_tokens_row, self.qa_answer_tokens).pack(fill="x")

        actions = ttk.Frame(form, style="Layer.TFrame")
        actions.pack(fill="x")
        self.qa_run_button = ttk.Button(actions, text="Run benchmark", style="Accent.TButton", command=self._qa_start)
        self.qa_run_button.pack(side="left")
        self.qa_stop_button = ttk.Button(actions, text="Stop", state="disabled", command=self._qa_stop)
        self.qa_stop_button.pack(side="left", padx=(8, 0))

        ttk.Label(results, text="Results", style="LayerHeading.TLabel").pack(anchor="w")
        status = ttk.Label(results, textvariable=self.qa_status, style="Layer.TLabel", justify="left")
        status.pack(fill="x", pady=(8, 6))
        status.bind("<Configure>", lambda event: status.configure(wraplength=event.width))
        self.qa_progress = ttk.Progressbar(results, mode="determinate", maximum=100, length=1)
        self.qa_progress.pack(fill="x")
        area, self.qa_output = self._text_area(results, height=1, readonly=True)
        area.pack(fill="both", expand=True, pady=12)
        exports = ttk.Frame(results, style="Layer.TFrame")
        exports.pack(fill="x")
        self.qa_report_button = ttk.Button(
            exports, text="Save report…", state="disabled", command=lambda: self._qa_export(answers=False),
        )
        self.qa_report_button.pack(side="left")
        self.qa_answers_button = ttk.Button(
            exports, text="Save answers…", state="disabled", command=lambda: self._qa_export(answers=True),
        )
        self.qa_answers_button.pack(side="left", padx=(8, 0))
        self.qa_dataset.trace_add("write", self._qa_source_changed)
        self._qa_source_changed()

    def _qa_path(
        self, parent: ttk.Frame, label: str, variable: tk.StringVar, *,
        patterns: str | None = None, clearable: bool = False,
    ) -> ttk.Frame:
        frame = ttk.Frame(parent, style="Layer.TFrame")
        ttk.Label(frame, text=label, style="FieldLabel.TLabel").pack(anchor="w", pady=(0, 4))
        row = ttk.Frame(frame, style="Layer.TFrame")
        row.pack(fill="x", pady=(0, 10))
        self._input(row, variable, readonly=True).pack(side="left", fill="x", expand=True)

        def choose() -> None:
            if patterns is None:
                path = filedialog.askdirectory(parent=self.root, title=label, mustexist=True)
            else:
                path = filedialog.askopenfilename(
                    parent=self.root, title=label, filetypes=(("Dataset and prediction files", patterns), ("All files", "*")),
                )
            if path:
                variable.set(path)

        ttk.Button(row, text="Browse…", style="Tertiary.TButton", command=choose).pack(side="left", padx=(8, 0))
        if clearable or variable is getattr(self, "qa_evidence", None):
            ttk.Button(row, text="Clear", command=lambda: variable.set("")).pack(side="left", padx=(4, 0))
        return frame

    def _qa_source_changed(self, *_: str) -> None:
        trivia = self.qa_dataset.get() == "TriviaQA"
        self.qa_limit_label.set("Example limit (blank for all)" if trivia else "Dialogue limit (blank for all)")
        for row in (self.qa_checkpoint_row, self.qa_predictions_row, self.qa_evidence_row, self.qa_tokens_row):
            row.pack_forget()
        if self.qa_mode.get() == "checkpoint":
            self.qa_checkpoint_row.pack(fill="x")
            self.qa_tokens_row.pack(side="left", fill="x", expand=True)
            if trivia:
                self.qa_evidence_row.pack(fill="x")
        else:
            self.qa_predictions_row.pack(fill="x")

    def _qa_start(self) -> None:
        if self.qa_cancel is not None:
            return
        # Snapshot the form on the main thread. The worker only sends data
        # through the queue, including on cancellation or window shutdown.
        benchmark = QA_DATASETS[self.qa_dataset.get()]
        generate = self.qa_mode.get() == "checkpoint"
        data = self.qa_data.get()
        source = self.qa_checkpoint.get() if generate else self.qa_predictions.get()
        if not data or not source:
            self.qa_status.set("Choose a labeled dataset and a checkpoint or prediction file.")
            return
        try:
            limit = int(self.qa_limit.get()) if self.qa_limit.get().strip() else None
            max_tokens = int(self.qa_answer_tokens.get()) if generate else 64
            if (limit is not None and limit < 1) or max_tokens < 1:
                raise ValueError
        except ValueError:
            self.qa_status.set("Use positive whole numbers for the limit and answer tokens.")
            return
        evidence = self.qa_evidence.get() if generate and benchmark == "triviaqa" else ""
        cancel = self.qa_cancel = Event()
        messages = SimpleQueue()
        self.qa_result = None
        self._set_readonly_text(self.qa_output, "")
        self.qa_progress.configure(value=0)
        self.qa_status.set("Loading benchmark inputs…")
        for button in (self.qa_run_button, self.qa_report_button, self.qa_answers_button):
            button.state(["disabled"])
        self.qa_stop_button.state(["!disabled"])

        def progress(done: int, total: int) -> None:
            if cancel.is_set():
                raise CancelledError
            messages.put(("progress", (done, total)))

        def work() -> None:
            try:
                result = evaluate_benchmark(
                    benchmark, Path(data), checkpoint=Path(source) if generate else None,
                    prediction_file=None if generate else Path(source), limit=limit,
                    max_answer_tokens=max_tokens, evidence_dir=Path(evidence) if evidence else None,
                    progress=progress,
                )
                messages.put(("complete", result))
            except CancelledError:
                messages.put(("cancelled", None))
            except Exception as exc:
                messages.put(("failed", str(exc)))

        Thread(target=work, name="fp64-benchmark", daemon=True).start()
        self.root.after(100, self._qa_poll, messages)

    def _qa_stop(self) -> None:
        if self.qa_cancel is not None:
            self.qa_cancel.set()
            self.qa_stop_button.state(["disabled"])
            self.qa_status.set("Stopping after the current operation…")

    def _qa_poll(self, messages: SimpleQueue) -> None:
        if self._closed:
            return
        # Coalesce bursts of progress updates into one widget refresh per poll tick.
        latest_progress: tuple[int, int] | None = None
        terminal: tuple[str, object] | None = None
        while True:
            try:
                event, data = messages.get_nowait()
            except Empty:
                break
            if event == "progress":
                latest_progress = data
            else:
                terminal = (event, data)
                break
        cancelled = bool(self.qa_cancel and self.qa_cancel.is_set())
        if terminal is None:
            if latest_progress is not None and not cancelled:
                done, total = latest_progress
                self.qa_progress.configure(value=100 * done / max(1, total))
                if done:
                    self.qa_status.set(f"Evaluating · {done:,} of {total:,} questions")
            self.root.after(100, self._qa_poll, messages)
            return
        event, data = terminal
        self.qa_cancel = None
        self.qa_run_button.state(["!disabled"])
        self.qa_stop_button.state(["disabled"])
        if cancelled or event == "cancelled":
            self.qa_status.set("Benchmark stopped.")
        elif event == "failed":
            self.qa_status.set(f"Benchmark failed · {data}")
        else:
            self.qa_result = data
            report, answers = data
            try:
                result_path = save_benchmark_result(self.trainer.output_dir, report["benchmark"], report)
                if answers is not None:
                    save_benchmark_result(
                        self.trainer.output_dir, f"{report['benchmark']}-answers", answers,
                    )
            except OSError as exc:
                self.qa_status.set(f"Benchmark complete · could not save results: {exc}")
            else:
                self.qa_status.set(f"Benchmark complete · results saved to {result_path.name}")
            dataset = next(label for label, key in QA_DATASETS.items() if key == report["benchmark"])
            source = "Checkpoint" if answers is not None else "Saved predictions"
            lines = [f"{dataset} · {source}", ""]
            for key, label in QA_METRICS.items():
                if key in report:
                    value = report[key]
                    lines.append(f"{label:<33} {'—' if value is None else f'{value:.2f}%'}")
            coverage = f"{report['predicted_questions']:,} / {report['questions']:,}"
            lines.extend(("", f"{'Predictions found':<33} {coverage}"))
            for key, label in (
                ("missing_predictions", "Missing predictions"), ("dialogues", "Dialogues"),
                ("scored_questions", "Questions in filtered scores"), ("truncated_prompts", "Prompts truncated"),
            ):
                if key in report:
                    lines.append(f"{label:<33} {report[key]:,}")
            self._set_readonly_text(self.qa_output, "\n".join(lines))
            self.qa_progress.configure(value=100)
            self.qa_report_button.state(["!disabled"])
            if answers is not None:
                self.qa_answers_button.state(["!disabled"])
        return

    def _qa_export(self, *, answers: bool) -> None:
        if self.qa_result is None:
            return
        report, generated = self.qa_result
        data = generated if answers else report
        if data is None:
            return
        name = "answers" if answers else "report"
        path = filedialog.asksaveasfilename(
            parent=self.root, title=f"Save benchmark {name}", defaultextension=".json",
            initialfile=f"{report['benchmark']}-{name}.json", filetypes=(("JSON files", "*.json"),),
        )
        if not path:
            return
        try:
            output = Path(path).resolve()
            inputs = [Path(report["data"])]
            if report["mode"] == "predictions":
                inputs.append(Path(report["predictions"]))
            else:
                checkpoint = Path(report["checkpoint"])
                inputs.extend((checkpoint / "config.json", checkpoint / "weights_fp64.npz"))
            if any(output == source.resolve() for source in inputs):
                raise ValueError("Choose a different file from the benchmark inputs.")
            _atomic_write_json(output, data)
        except (OSError, ValueError) as exc:
            messagebox.showerror(f"Cannot save {name}", str(exc), parent=self.root)

    def _input(
        self, parent: ttk.Frame, variable: tk.StringVar, *,
        choices: tuple[str, ...] = (), readonly: bool = False, editable: bool = False,
    ) -> ttk.Frame:
        frame = ttk.Frame(parent, style="Layer.TFrame")
        if choices:
            widget = ttk.Combobox(frame, textvariable=variable, values=choices,
                                  state="normal" if editable else "readonly",
                                  font=self.sans_font, width=1)
            # Tk's default combobox wheel binding changes its value. Route the gesture
            # to the Training page instead, or consume it on the other tabs.
            widget.bind("<MouseWheel>", self._scroll_from_combobox)
            widget.bind("<Button-4>", self._scroll_from_combobox)
            widget.bind("<Button-5>", self._scroll_from_combobox)
        else:
            widget = ttk.Entry(frame, textvariable=variable, state="readonly" if readonly else "normal",
                               font=self.sans_font, width=1)
        widget.pack(fill="x")
        tk.Frame(frame, background=COLORS["border_field"], height=1).pack(fill="x")
        return frame

    def _scroll_from_combobox(self, event: tk.Event) -> str:
        """Keep wheel gestures from changing a readonly setting's selected value."""
        self._scroll_training_page(event)
        return "break"

    def _scroll_training_page(self, event: tk.Event) -> str | None:
        """Scroll the active scrollable tab while leaving text areas and popups independently scrollable."""
        widget = getattr(event, "widget", None)
        if not isinstance(widget, tk.Misc):
            return None
        # Ignore wheel events originating in Toplevel popups (e.g., corpus viewer or dialogs).
        if widget.winfo_toplevel() != self.root:
            return None
        if widget.winfo_class() == "Text":
            return None
        selected = self.tabs.select()
        canvas = {
            str(self.training_tab): self.training_canvas,
            str(self.speculative_tab): self.speculative_canvas,
            str(self.system_tab): self.system_canvas,
        }.get(selected)
        if canvas is None:
            return None
        num = getattr(event, "num", None)
        if num == 4:
            direction, units = -1, 1
        elif num == 5:
            direction, units = 1, 1
        else:
            delta = getattr(event, "delta", 0)
            # Ignore horizontal trackpad swipes / zero-delta wheel events.
            if not delta:
                return None
            direction = -1 if delta > 0 else 1
            # macOS reports small deltas; Windows reports multiples of 120.
            units = max(1, abs(delta) // 120)
        canvas.yview_scroll(direction * units, "units")
        return "break"

    def _text_area(self, parent: ttk.Frame, height: int, readonly: bool = False) -> tuple[ttk.Frame, tk.Text]:
        frame = ttk.Frame(parent, style="Layer.TFrame")
        text = tk.Text(frame, height=height, width=1, wrap="word", font=self.mono_font,
                       bg=COLORS["background"], fg=COLORS["text"], insertbackground=COLORS["text"],
                       selectbackground="#d0e2ff", selectforeground=COLORS["text"],
                       padx=12, pady=6, relief="flat", borderwidth=0, highlightthickness=2,
                       highlightbackground=COLORS["background"], highlightcolor=COLORS["blue"],
                       state="disabled" if readonly else "normal")
        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        text.pack(side="left", fill="both", expand=True)
        return frame, text

    def _field(self, parent: ttk.Frame, label: str, variable: tk.StringVar, index: int) -> None:
        row, col = divmod(index, 3)
        cell = ttk.Frame(parent, style="Layer.TFrame")
        cell.grid(row=row, column=col, sticky="ew", padx=(0, 12) if col < 2 else 0, pady=(0, 10))
        parent.columnconfigure(col, weight=1, uniform="setting")
        ttk.Label(cell, text=label, style="FieldLabel.TLabel").pack(anchor="w", pady=(0, 6))
        self._input(cell, variable).pack(fill="x")

    def _custom_field(self, parent: ttk.Frame, label: str, variable: tk.StringVar,
                      choices: tuple[str, ...], index: int) -> None:
        row, col = divmod(index, 2)
        cell = ttk.Frame(parent, style="Layer.TFrame")
        cell.grid(row=row, column=col, sticky="ew", padx=(0, 12) if col == 0 else 0, pady=(0, 8))
        parent.columnconfigure(col, weight=1, uniform="custom_setting")
        ttk.Label(cell, text=label, style="FieldLabel.TLabel").pack(anchor="w", pady=(0, 5))
        # Keep common values one click away while allowing users to type their own.
        self._input(cell, variable, choices=choices, editable=True).pack(fill="x")

    def _model_size_changed(self, *_: str) -> None:
        preset, detail = self.model_sizes[self.model_size.get()]
        vocab_size = create_tokenizer(self.tokenizer.get()).vocab_size
        config = None
        if preset == "custom":
            self.custom_frame.pack(fill="x", pady=(8, 4))
            try:
                hidden_dim = int(self.custom_hidden_dim.get())
                layers = int(self.custom_layers.get())
                experts = int(self.custom_experts.get())
                experts_per_tok = int(self.custom_experts_per_tok.get())
            except (ValueError, TypeError):
                detail = "Enter whole numbers for model width, layers, and experts"
            else:
                try:
                    config = custom_model_config(
                        hidden_dim=hidden_dim, layers=layers,
                        experts=experts, experts_per_tok=experts_per_tok,
                        vocab_size=vocab_size,
                    )
                except (ValueError, TypeError) as exc:
                    detail = str(exc) or "Invalid custom model configuration"
        else:
            self.custom_frame.pack_forget()
            config = PRESETS[preset](vocab_size=vocab_size)
        if config is not None:
            # Count shapes directly so the picker can show estimates without allocating a model.
            total, active = parameter_counts(config)
            detail = f"{total:,} parameters · {active:,} active per token · {config.num_layers} layers"
            if config.moe is not None:
                detail += f"\n{config.moe.num_experts_per_tok} of {config.moe.num_experts} routed experts per token"
                if config.moe.num_shared_experts:
                    detail += f" + {config.moe.num_shared_experts} shared"
            try:
                context, batch = int(self.context.get()), int(self.batch.get())
            except ValueError:
                context = batch = 0
            if 8 <= context <= 2048 and 1 <= batch <= 8:
                config.precision = self.precision.get()
                attention_bytes = attention_workspace_bytes(config, batch, context, validation_batch_size=1)
                detail += f"\n{hardware_guidance(total, config.precision, attention_bytes=attention_bytes)}"
        if self.tokenizer.get() == "ita2":
            detail += "\nITA2 uses uppercase and approximates accents and punctuation. Corpora use ? for unmapped characters."
        elif self.tokenizer.get() == "toki-pona":
            detail += "\nTP4 packs 16 token IDs. Use Toki Pona text or a .tp4 corpus."
        prec = self.precision.get()
        if prec == "int4":
            kernel = "native INT4 CPU kernel" if self._hw.get("int4_kernel") else "portable integer fallback"
            detail += f"\nINT4 packs 2 signed nibbles/byte with INT32 accumulation ({kernel})."
        elif prec == "fp32":
            if self.training_backend.get() == "torch" or (
                self.training_backend.get() == "auto" and (self._hw.get("torch") or {}).get("cuda_available")
            ):
                detail += "\nFP32 uses resident PyTorch training (single/multi-GPU or CPU)."
            elif self._hw.get("tpu_device") is not None:
                detail += f"\nFP32 accelerates matrix products on TPU {self._hw['tpu_device']}."
            elif self._hw.get("cuda_devices"):
                detail += "\nFP32 accelerates matrix products on CUDA/cuBLAS."
        elif prec in ("fp8", "fp4", "int2", "int1"):
            detail += f"\n{prec.upper()} emulates scaled quantization in FP32 buffers with straight-through gradients."
        if self.training_backend.get() == "torch" and prec != "fp32":
            detail += "\nResident PyTorch training requires Precision set to fp32."
        self.model_detail.set(detail)

    def _tokenizer_changed(self, *_: str) -> None:
        self._model_size_changed()
        if self.source.get() == "sample":
            self._source_changed()

    def _source_changed(self) -> None:
        mode = self.source.get()
        self.input_row.pack_forget()
        self.direct_corpus_row.pack_forget()
        if mode in {"file", "corpus"}:
            if self._editor_mode == "custom":
                self._stashed_custom_text = self.data_text.get("1.0", "end-1c")
            self.data_editor.pack_forget()
            row = self.input_row if mode == "file" else self.direct_corpus_row
            row.pack(fill="x")
        else:
            self.data_editor.pack(fill="x")
            if mode == "sample":
                if self._editor_mode == "custom":
                    self._stashed_custom_text = self.data_text.get("1.0", "end-1c")
                self.data_text.configure(state="normal")
                self.data_text.delete("1.0", "end")
                sample = TOKI_PONA_SAMPLE if self.tokenizer.get() == "toki-pona" else SAMPLE_TEXT
                self.data_text.insert("1.0", sample)
                self.data_text.configure(state="disabled")
                self._editor_mode = "sample"
            else:
                self.data_text.configure(state="normal")
                if self._editor_mode == "sample":
                    self.data_text.delete("1.0", "end")
                    if self._stashed_custom_text:
                        self.data_text.insert("1.0", self._stashed_custom_text)
                    self._editor_mode = "custom"

    def _choose_direct_corpus(self) -> None:
        current = self.corpus_path.get()
        path = filedialog.askopenfilename(
            parent=self.root, title="Choose a training corpus",
            initialdir=str(Path(current).parent) if current else None,
            filetypes=tuple((label, f"*{suffix}") for suffix, label in CORPUS_FORMATS.values()),
        )
        if not path:
            return
        suffix = Path(path).resolve().suffix.lower()
        for tokenizer, (corpus_suffix, _) in CORPUS_FORMATS.items():
            if suffix == corpus_suffix:
                # Match the encoding to the selected export format before training.
                self.tokenizer.set(tokenizer)
                self.corpus_path.set(path)
                return
        messagebox.showerror("Unsupported corpus", "Choose a .txt, .ita2, or .tp4 corpus.", parent=self.root)

    def _choose_validation_corpus(self) -> None:
        current = self.validation_path.get()
        formats = dict.fromkeys((CORPUS_FORMATS["byte"], CORPUS_FORMATS[self.tokenizer.get()]))
        path = filedialog.askopenfilename(
            parent=self.root, title="Choose a validation corpus",
            initialdir=str(Path(current).parent) if current else None,
            filetypes=tuple((label, f"*{suffix}") for suffix, label in formats),
        )
        if path:
            self.validation_path.set(path)

    @staticmethod
    def _parse_int(value: str, label: str) -> int:
        try:
            return int(value.strip())
        except ValueError as exc:
            raise ValueError(f"{label} must be a whole number.") from exc

    @staticmethod
    def _parse_float(value: str, label: str) -> float:
        try:
            return float(value.strip())
        except ValueError as exc:
            raise ValueError(f"{label} must be a number.") from exc

    def _settings(self) -> TrainingSettings:
        mode = self.source.get()
        preset, _ = self.model_sizes[self.model_size.get()]
        validation_interval = self.validation_interval.get().strip()
        corpus_path = self.corpus_path.get() if mode == "corpus" else ""
        validation_path = self.validation_path.get()
        # Only parse custom architecture inputs when the custom preset is active.
        custom_kwargs = (
            {
                "custom_hidden_dim": self._parse_int(self.custom_hidden_dim.get(), "Hidden size"),
                "custom_layers": self._parse_int(self.custom_layers.get(), "Layers"),
                "custom_experts": self._parse_int(self.custom_experts.get(), "Experts"),
                "custom_experts_per_tok": self._parse_int(self.custom_experts_per_tok.get(), "Active experts"),
            }
            if preset == "custom"
            else {}
        )
        return TrainingSettings(
            source=mode, text=self.data_text.get("1.0", "end-1c") if mode == "custom" else "",
            file_path=Path(corpus_path) if corpus_path else None,
            validation_path=Path(validation_path) if validation_path else None,
            input_paths=tuple(self.input_sources) if mode == "file" else (),
            preset=preset, precision=self.precision.get(), tokenizer=self.tokenizer.get(),
            training_backend=self.training_backend.get(),
            torch_device=self.torch_device.get().strip() or "auto",
            steps=self._parse_int(self.steps.get(), "Steps"),
            context=self._parse_int(self.context.get(), "Context"),
            validation_interval=self._parse_int(validation_interval, "Validation interval") if validation_interval else None,
            batch_size=self._parse_int(self.batch.get(), "Batch size"),
            learning_rate=self._parse_float(self.rate.get(), "Learning rate"),
            seed=self._parse_int(self.seed.get(), "Seed"),
            **custom_kwargs,
        )

    def _start(self) -> None:
        try:
            self.trainer.start(self._settings())
        except Exception as exc:
            messagebox.showerror("Cannot start training", str(exc), parent=self.root)
            return
        self.progress.configure(value=0)
        self.stage_timing.set("")
        self.status_label.configure(style="Layer.TLabel")
        self._set_readonly_text(self.generated, "")
        self._set_readonly_text(self.log, "")
        for metric in self.metrics.values():
            metric.configure(text="—")
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.generate_button.configure(state="disabled")
        run = self.trainer.snapshot()
        self._history_run_id = run["id"] if run else None
        self._reset_history_series(list(run["history"]) if run else [])
        self._idle_rendered_key = None
        self._draw_training_graphs([], run_id=self._history_run_id)

    def _reset_history_series(self, history: list[dict]) -> None:
        self._history_cache = history
        self._loss_series = [item["loss"] for item in history]
        self._val_series = [item["validation"] for item in history]
        self._tps_series = [item["tokens_per_second"] for item in history]
        self._last_step = history[-1]["step"] if history else 0

    def _stop(self) -> None:
        run = self.trainer.snapshot()
        if run:
            self.trainer.stop(run["id"])
            self.stop_button.configure(state="disabled")
            self.status.set("Stopping after the current operation…")

    def _snapshot_with_history(self) -> tuple[dict | None, list[dict]]:
        """Fetch only unseen steps from the trainer and append them to the cached history."""
        if self._history_run_id is None:
            run = self.trainer.snapshot()
            if run is None:
                return None, []
            self._history_run_id = run["id"]
            self._reset_history_series(list(run["history"]))
            return run, self._history_cache
        run = self.trainer.snapshot(since_step=self._last_step)
        if run is None:
            self._history_run_id = None
            self._reset_history_series([])
            self._idle_rendered_key = None
            return None, []
        if run["id"] != self._history_run_id:
            full = self.trainer.snapshot()
            if full is None:
                return None, []
            self._history_run_id = full["id"]
            self._reset_history_series(list(full["history"]))
            self._idle_rendered_key = None
            return full, self._history_cache
        if run["history"]:
            new_entries = run["history"]
            self._history_cache.extend(new_entries)
            # Append incrementally so chart redraws do not rebuild O(N) series every tick.
            self._loss_series.extend(item["loss"] for item in new_entries)
            self._val_series.extend(item["validation"] for item in new_entries)
            self._tps_series.extend(item["tokens_per_second"] for item in new_entries)
            self._last_step = self._history_cache[-1]["step"]
        return run, self._history_cache

    def _refresh(self) -> None:
        if self._closed:
            return
        self._drain_generation_queue()
        if self._server_app is not None:
            self._server_refresh_metrics()
        run, history = self._snapshot_with_history()
        if run:
            active = run["status"] in ACTIVE
            stage_seconds = run.get("stage_seconds", {})
            if not active:
                idle_key = (
                    run["id"], run["status"], len(history), run.get("checkpoint"),
                    run.get("error"), run.get("elapsed"), tuple(sorted(stage_seconds.items())),
                )
                if self._idle_rendered_key == idle_key:
                    self.root.after(500, self._refresh)
                    return
                self._idle_rendered_key = idle_key
            else:
                self._idle_rendered_key = None

            steps = max(1, run["settings"].get("steps", 1))
            done = len(history)
            self.progress.configure(value=100 * done / steps)
            self.status.set(f"{run['status'].capitalize()} · step {done} of {steps} · {run['elapsed']:.1f}s")
            if run["status"] == "training" and run["active_stage"] == "checkpoint":
                self.status.set(f"Saving checkpoint · step {done} of {steps}")
            if run["status"] == "preparing":
                stage = run["active_stage"]
                if stage == "import" and (entry := run["input_progress"]):
                    path = Path(entry["path"]) if entry["path"] else None
                    self.status.set(self._import_status(entry["stage"], entry["files"], path,
                                                        entry["processed_bytes"]))
                elif stage == "scan":
                    total = run["settings"].get("dataset_bytes", 0)
                    scanned = run["scanned_bytes"]
                    percent = 100 * scanned / max(1, total)
                    self.progress.configure(value=percent)
                    self.status.set(f"Validating UTF-8 · {scanned:,} / {total:,} bytes ({percent:.0f}%)")
                elif stage == "setup":
                    self.status.set("Setting up the model…")
            # Show completed and current stages separately from the training throughput metric.
            rows = (("import", "scan", "setup"), ("train", "validation", "checkpoint"))
            timing_lines = [
                " · ".join(f"{name.capitalize()} {stage_seconds[name]:.1f}s"
                           for name in row if name in stage_seconds)
                for row in rows
            ]
            self.stage_timing.set("\n".join(line for line in timing_lines if line))
            if history:
                last = history[-1]
                validation = "—" if last["validation"] is None else f"{last['validation']:.4f}"
                self.metrics["loss"].configure(text=f"{last['loss']:.4f}")
                self.metrics["validation"].configure(text=validation)
                self.metrics["speed"].configure(text=f"{last['tokens_per_second']:.1f}")
                self._draw_training_graphs(history, run_id=run["id"])
                self._update_log(history)
            self.start_button.configure(state="disabled" if active else "normal")
            self.stop_button.configure(
                state="normal" if run["status"] in {"preparing", "training"} else "disabled"
            )
            self._update_generate_button(run)
            if run["error"]:
                self.status_label.configure(style="Error.TLabel")
                self.status.set(run["error"])
            elif run["status"] == "complete" and run["checkpoint"]:
                self.status.set(f"Complete · {Path(run['checkpoint']).name}")
            # An interrupted run can still leave a usable checkpoint.
            if run["checkpoint"]:
                self.latest_checkpoint = run["checkpoint"]
                self.qa_latest_button.state(["!disabled"])
                self.spec_latest_button.state(["!disabled"])
        self.root.after(500, self._refresh)

    def _draw_training_graphs(self, history: list[dict] | None = None, run_id: str | None = None) -> None:
        """Redraw live loss and throughput plots when run data or canvas size changes."""
        if history is None:
            run, history = self._snapshot_with_history()
            run_id = run["id"] if run else None

        # Check both canvas cache keys before allocating O(N) series lists.
        history_len = len(history)
        stale_canvases: list[tuple[tk.Canvas, tuple[str | None, int, int, int], str]] = []
        for canvas, value_label in (
            (self.loss_chart, "cross-entropy"),
            (self.performance_chart, "tokens / sec"),
        ):
            width = max(180, canvas.winfo_width())
            height = max(72, canvas.winfo_height())
            cache_key = (run_id, history_len, width, height)
            if self._chart_cache_keys.get(canvas) != cache_key:
                stale_canvases.append((canvas, cache_key, value_label))

        if not stale_canvases:
            return

        for canvas, cache_key, value_label in stale_canvases:
            self._chart_cache_keys[canvas] = cache_key
            if canvas is self.loss_chart:
                if history is self._history_cache:
                    loss_points, val_points = self._loss_series, self._val_series
                else:
                    loss_points = [item["loss"] for item in history]
                    val_points = [item["validation"] for item in history]
                series = [
                    ("Train", loss_points, COLORS["blue"]),
                    ("Validation", val_points, COLORS["red"]),
                ]
            else:
                tps_points = (
                    self._tps_series
                    if history is self._history_cache
                    else [item["tokens_per_second"] for item in history]
                )
                series = [
                    ("Tokens/sec", tps_points, "#198038"),
                ]
            self._draw_chart(canvas, series, value_label=value_label)

    @staticmethod
    def _draw_chart(canvas: tk.Canvas, series: list[tuple[str, list[float | None], str]],
                    value_label: str) -> None:
        """Plot each metric against training step, including a clear empty state."""
        canvas.delete("all")
        width = max(180, canvas.winfo_width())
        height = max(72, canvas.winfo_height())
        left, right, top, bottom = 42, width - 12, 10, height - 20
        if right <= left or bottom <= top:
            return

        values = [value for _, points, _ in series for value in points if value is not None]
        if not values:
            canvas.create_text(width / 2, height / 2, text="Waiting for training data",
                               fill=COLORS["secondary"], font=("TkDefaultFont", 9))
            return

        low, high = min(values), max(values)
        if high == low:
            margin = max(abs(high) * 0.08, 0.01)
            low, high = low - margin, high + margin
        else:
            margin = (high - low) * 0.08
            low, high = low - margin, high + margin
        # Three faint guides make changing values easier to compare without crowding the compact chart.
        for fraction in (0.0, 0.5, 1.0):
            y = bottom - fraction * (bottom - top)
            canvas.create_line(left, y, right, y, fill=COLORS["border_subtle"])
            label = low + fraction * (high - low)
            canvas.create_text(left - 5, y, text=f"{label:.3g}", anchor="e",
                               fill=COLORS["secondary"], font=("TkDefaultFont", 8))
        canvas.create_text(left, 2, text=value_label, anchor="nw",
                           fill=COLORS["secondary"], font=("TkDefaultFont", 8))

        max_points = max(len(points) for _, points, _ in series)
        plot_width = max(2, int(right - left))
        legend_idx = 0
        for name, points, color in series:
            if not any(value is not None for value in points):
                continue
            segment: list[float] = []
            # Downsample long histories to canvas width while keeping original step x-positions and None gaps.
            for index, value in _downsample_chart_series(points, plot_width):
                if value is None:
                    if len(segment) >= 4:
                        canvas.create_line(*segment, fill=color, width=2, smooth=False)
                    elif segment:
                        canvas.create_oval(segment[0] - 2, segment[1] - 2, segment[0] + 2,
                                           segment[1] + 2, fill=color, outline=color)
                    segment = []
                    continue
                x = left + (right - left) * (index / max(1, max_points - 1))
                y = bottom - ((value - low) / (high - low)) * (bottom - top)
                if segment:
                    segment.extend((x, y))
                else:
                    segment = [x, y]
            if len(segment) >= 4:
                canvas.create_line(*segment, fill=color, width=2, smooth=False)
            elif segment:
                canvas.create_oval(segment[0] - 2, segment[1] - 2, segment[0] + 2, segment[1] + 2,
                                   fill=color, outline=color)
            # Offset each legend row vertically so multi-series labels never overlap.
            legend_y = 7 + legend_idx * 12
            legend_idx += 1
            canvas.create_line(right - 95, legend_y, right - 81, legend_y, fill=color, width=2)
            canvas.create_text(right - 77, legend_y, text=name, anchor="w",
                               fill=COLORS["text"], font=("TkDefaultFont", 8))

    def _update_log(self, history: list[dict]) -> None:
        lines = []
        for item in history[-10:]:
            line = f"{item['step']:>4}  train {item['loss']:.5f}"
            if item.get("aux_loss") is not None:
                line += f"  aux {item['aux_loss']:.4f}"
            if item.get("grad_norm") is not None:
                line += f"  gnorm {item['grad_norm']:.2f}"
            if item["validation"] is not None:
                line += f"  val {item['validation']:.5f}"
            lines.append(line)
        contents = "\n".join(lines)
        if contents != self.log.get("1.0", "end-1c"):
            self._set_readonly_text(self.log, contents)
            self.log.see("end")

    @staticmethod
    def _set_readonly_text(widget: tk.Text, value: str) -> None:
        widget.configure(state="normal")
        widget.replace("1.0", "end", value)
        widget.configure(state="disabled")

    def _choose_gen_checkpoint(self) -> None:
        path = filedialog.askdirectory(
            parent=self.root,
            title="Choose checkpoint folder",
            initialdir=str(self.trainer.output_dir),
            mustexist=True,
        )
        if path:
            self.gen_checkpoint.set(path)
            self._update_generate_button()

    def _clear_gen_checkpoint(self) -> None:
        self.gen_checkpoint.set("")
        self._update_generate_button()

    def _choose_gen_draft_checkpoint(self) -> None:
        path = filedialog.askdirectory(
            parent=self.root,
            title="Choose draft checkpoint folder",
            initialdir=str(self.trainer.output_dir),
            mustexist=True,
        )
        if path:
            self.gen_draft_checkpoint.set(path)
            self.gen_use_speculative.set(True)
            self._update_generate_button()

    def _update_generate_button(self, run: dict | None = None) -> None:
        """Enable generation when a run or selected checkpoint is available and generation is idle."""
        has_manual = bool(self.gen_checkpoint.get().strip())
        if run is None:
            run = self.trainer.snapshot()
        active = bool(run and run["status"] in {"preparing", "training", "stopping", "saving"})
        can_generate = not self._generating and (has_manual or bool(run and run.get("checkpoint") and not active))
        self.generate_button.configure(state="normal" if can_generate else "disabled")

    def _drain_generation_queue(self) -> bool:
        """Drain background generation results onto Tk widgets on the main thread."""
        handled = False
        while True:
            try:
                run_id, kind, payload = self._generation_queue.get_nowait()
            except Empty:
                break
            handled = True
            self._generating = False
            current = self.trainer.snapshot()
            if run_id == "__external__" or (current and current["id"] == run_id):
                if kind == "ok":
                    self._set_readonly_text(self.generated, payload)
                    self.generation_stats.set(self._last_generation_stats)
                else:
                    self.generation_stats.set("")
                    messagebox.showerror("Generation failed", payload, parent=self.root)
            self._update_generate_button(current)
        return handled

    def _poll_generation(self) -> None:
        """Poll the generation result queue from the main Tk thread until finished or closed."""
        if self._closed:
            return
        self._drain_generation_queue()
        if self._generating:
            self.root.after(50, self._poll_generation)

    @staticmethod
    def _format_generation_stats(stats: dict | None, used_speculative: bool) -> str:
        if not stats:
            return ""
        mode = "Speculative" if used_speculative else "Autoregressive"
        parts = [f"{mode} · {stats.get('tokens_per_second', 0.0):.1f} tok/s"]
        if used_speculative and stats.get("total_draft_proposed", 0) > 0:
            parts.append(f"accept {stats.get('acceptance_rate', 0.0) * 100:.0f}%")
        drift = stats.get("max_prob_sum_drift")
        if drift is not None and drift > 0.0:
            parts.append(f"drift {drift:.1e}")
        return " · ".join(parts)

    def _generate(self) -> None:
        manual_ckpt = self.gen_checkpoint.get().strip()
        run = None if manual_ckpt else self.trainer.snapshot()
        prompt = self.prompt.get()
        if (not manual_ckpt and not run) or not prompt.strip():
            messagebox.showinfo("Try a prompt", "Enter a prompt after a training run completes or select a checkpoint.", parent=self.root)
            return
        if self._generating:
            return
        try:
            max_tokens = self._parse_int(self.gen_max_tokens.get(), "Max tokens")
            temperature = self._parse_float(self.gen_temperature.get(), "Temp")
            top_k = self._parse_int(self.gen_top_k.get(), "Top-K")
            top_p = self._parse_float(self.gen_top_p.get(), "Top-P")
            draft_steps = self._parse_int(self.gen_draft_steps.get(), "Draft steps")
            seed_raw = self.gen_seed.get().strip()
            seed = self._parse_int(seed_raw, "Seed") if seed_raw else None
        except ValueError as exc:
            messagebox.showerror("Invalid generation settings", str(exc), parent=self.root)
            return

        draft_raw = self.gen_draft_checkpoint.get().strip()
        draft_path = Path(draft_raw) if draft_raw else None
        use_speculative = bool(self.gen_use_speculative.get())
        if use_speculative and draft_path is None:
            messagebox.showerror("Missing draft checkpoint", "Select a draft checkpoint for speculative decoding.", parent=self.root)
            return

        self._generating = True
        self._last_generation_stats = ""
        self.generation_stats.set("Generating…")
        self.generate_button.configure(state="disabled")
        run_id = "__external__" if manual_ckpt else run["id"]

        def work() -> None:
            # Never touch Tk widgets from the worker thread; post outcomes via thread-safe Queue.
            try:
                if manual_ckpt:
                    if use_speculative:
                        target, draft = load_studio_models(Path(manual_ckpt), draft_path)
                    else:
                        target = FP64MoETransformer.load_checkpoint(Path(manual_ckpt))
                        draft = None
                    result = generate_from_models(
                        target,
                        prompt,
                        draft=draft,
                        use_speculative=use_speculative,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        draft_steps=draft_steps,
                        seed=seed,
                    )
                else:
                    result = self.trainer.generate(
                        SampleRequest(
                            run_id=run_id,
                            prompt=prompt,
                            max_new_tokens=max_tokens,
                            temperature=temperature,
                            top_k=top_k,
                            top_p=top_p,
                            seed=seed,
                            draft_checkpoint=draft_path,
                            use_speculative=use_speculative,
                            draft_steps=draft_steps,
                        )
                    )
                self._last_generation_stats = self._format_generation_stats(
                    result.get("stats"), bool(result.get("used_speculative"))
                )
                self._generation_queue.put((run_id, "ok", result["text"]))
            except Exception as exc:
                self._generation_queue.put((run_id, "error", str(exc)))

        Thread(target=work, name="fp64-generation", daemon=True).start()
        self.root.after(50, self._poll_generation)

    def _close(self) -> None:
        self._closed = True
        if self._preference_save_job is not None:
            self.root.after_cancel(self._preference_save_job)
            self._preference_save_job = None
        self._save_preferences()
        if self.qa_cancel is not None:
            self.qa_cancel.set()
        if self.spec_cancel is not None:
            self.spec_cancel.set()
        if self._uvicorn_server is not None:
            self._uvicorn_server.should_exit = True
        if self._server_thread is not None:
            self._server_thread.join(timeout=2.0)
        if self.corpus_cancel is not None:
            self.corpus_cancel.set()
        if self.corpus_worker is not None:
            self.corpus_worker.join()
        self.trainer.shutdown()
        self.root.destroy()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Cross-platform Python Training Studio")
    parser.add_argument("--output-dir", type=Path, help="Choose where training checkpoints are saved")
    parser.add_argument("--settings-dir", type=Path, help="Choose where Studio settings are stored")
    args = parser.parse_args(argv)
    root = tk.Tk()
    TrainingWindow(root, args.output_dir, args.settings_dir)
    root.mainloop()


if __name__ == "__main__":
    main()
