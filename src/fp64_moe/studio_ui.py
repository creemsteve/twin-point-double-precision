"""Cross-platform Python desktop interface for the local training studio.

The UI uses Tk's native widgets with Carbon Gray 10 colors and IBM Plex font
preferences. Missing IBM Plex fonts fall back to the platform's sans-serif.
"""

from __future__ import annotations

import argparse
import json
import tkinter as tk
from collections import deque
from concurrent.futures import CancelledError
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread
from tkinter import filedialog, font, messagebox, ttk

from .config import PRECISIONS
from .tokenizer import TOKENIZERS, create_tokenizer
from .input_formats import INPUT_SUFFIXES
from .qa_benchmark import evaluate_benchmark
from .benchmark_results import save_benchmark_result
from .studio import (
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
    export_corpus,
    hardware_guidance,
    parameter_counts,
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
        chosen_settings_dir = settings_dir or (Path(saved_settings_dir) if isinstance(saved_settings_dir, str) else None)
        self.settings_dir = (chosen_settings_dir or default_preferences.parent).expanduser().resolve()
        self._preferences_file = self.settings_dir / default_preferences.name
        self._preferences = _load_preferences(self._preferences_file)
        saved_output_dir = self._preferences.get("checkpoint_dir")
        chosen_output_dir = output_dir or (Path(saved_output_dir) if isinstance(saved_output_dir, str) else None)
        self.trainer = TrainingStudio((chosen_output_dir or default_preferences.parent / "checkpoints").expanduser().resolve())
        self._preference_save_job: str | None = None
        self.checkpoint_dir = tk.StringVar(value=str(self.trainer.output_dir))
        self.settings_dir_var = tk.StringVar(value=str(self.settings_dir))
        self.source = tk.StringVar(value="sample")
        self.corpus_path = tk.StringVar()
        self.model_sizes = _model_size_options()
        default_preset = TrainingSettings().preset
        default_size = next(label for label, (preset, _) in self.model_sizes.items() if preset == default_preset)
        self.model_size = tk.StringVar(value=default_size)
        self.precision = tk.StringVar(value=TrainingSettings().precision)
        self.tokenizer = tk.StringVar(value=TrainingSettings().tokenizer)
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
        self.status = tk.StringVar(value="Ready to train")
        self.prompt = tk.StringVar()
        self.latest_checkpoint: str | None = None
        self.qa_cancel: Event | None = None
        self.qa_result: tuple[dict, dict[str, str] | None] | None = None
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
            "qa_dataset": set(QA_DATASETS),
            "qa_mode": {"checkpoint", "predictions"},
        }
        variables = {
            "source": self.source,
            "corpus_path": self.corpus_path,
            "model_size": self.model_size,
            "precision": self.precision,
            "tokenizer": self.tokenizer,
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
            "qa_dataset": self.qa_dataset,
            "qa_mode": self.qa_mode,
            "qa_data": self.qa_data,
            "qa_predictions": self.qa_predictions,
            "qa_checkpoint": self.qa_checkpoint,
            "qa_evidence": self.qa_evidence,
            "qa_limit": self.qa_limit,
            "qa_answer_tokens": self.qa_answer_tokens,
        }
        for name, variable in variables.items():
            value = preferences.get(name)
            if name == "model_size" and isinstance(value, str) and value.endswith(" parameters"):
                # Older preferences stored the parameter count in the preset label.
                value = value.partition(" · ")[0]
            if isinstance(value, str) and (name not in valid_values or value in valid_values[name]):
                variable.set(value)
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
        self.data_text.delete("1.0", "end")
        text = preferences.get("training_text")
        if isinstance(text, str):
            self.data_text.insert("1.0", text)
        self._source_changed()
        self._model_size_changed()
        self._qa_source_changed()

    def _bind_preference_saving(self) -> None:
        """Save edits as they happen, including text pasted into the training editor."""
        for variable in (
            self.source, self.corpus_path, self.model_size, self.precision, self.tokenizer,
            self.steps, self.context, self.batch, self.rate, self.seed,
            self.validation_interval,
            self.custom_hidden_dim, self.custom_layers, self.custom_experts,
            self.custom_experts_per_tok, self.prompt,
            self.qa_dataset, self.qa_mode, self.qa_data, self.qa_predictions,
            self.qa_checkpoint, self.qa_evidence, self.qa_limit, self.qa_answer_tokens,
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
        self._preference_save_job = None
        preferences = {
            "checkpoint_dir": str(self.trainer.output_dir),
            "source": self.source.get(),
            "corpus_path": self.corpus_path.get(),
            "training_text": self.data_text.get("1.0", "end-1c"),
            "model_size": self.model_size.get(),
            "precision": self.precision.get(),
            "tokenizer": self.tokenizer.get(),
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
            "qa_dataset": self.qa_dataset.get(),
            "qa_mode": self.qa_mode.get(),
            "qa_data": self.qa_data.get(),
            "qa_predictions": self.qa_predictions.get(),
            "qa_checkpoint": self.qa_checkpoint.get(),
            "qa_evidence": self.qa_evidence.get(),
            "qa_limit": self.qa_limit.get(),
            "qa_answer_tokens": self.qa_answer_tokens.get(),
        }
        try:
            self._preferences_file.parent.mkdir(parents=True, exist_ok=True)
            temporary = self._preferences_file.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(preferences, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            temporary.replace(self._preferences_file)
            # Persist the custom settings location in the stable default location.
            default_preferences = _preferences_path()
            if default_preferences != self._preferences_file:
                default_preferences.parent.mkdir(parents=True, exist_ok=True)
                pointer = _load_preferences(default_preferences)
                pointer["settings_dir"] = str(self.settings_dir)
                temporary = default_preferences.with_suffix(".json.tmp")
                temporary.write_text(json.dumps(pointer, indent=2) + "\n", encoding="utf-8")
                temporary.replace(default_preferences)
            else:
                preferences.pop("settings_dir", None)
                temporary = default_preferences.with_suffix(".json.tmp")
                temporary.write_text(json.dumps(preferences, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                temporary.replace(default_preferences)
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

    def _build(self) -> None:
        header = tk.Frame(self.root, bg=COLORS["text"], height=48)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(header, text="Twin Point", bg=COLORS["text"], fg="white",
                 font=(*self.sans_font, "bold")).pack(side="left", padx=16)
        tk.Frame(header, bg="#525252", width=1).pack(side="left", fill="y", pady=14)
        tk.Label(header, text="Training Studio", bg=COLORS["text"], fg="#f4f4f4",
                 font=self.sans_font).pack(side="left", padx=16)
        tk.Label(header, text="Local training", bg=COLORS["text"], fg="#c6c6c6",
                 font=self.sans_font).pack(side="right", padx=16)

        tabs = ttk.Notebook(self.root)
        self.tabs = tabs
        tabs.pack(fill="both", expand=True)
        self.training_tab = ttk.Frame(tabs)
        tabs.add(self.training_tab, text="Training")
        self.training_canvas = tk.Canvas(
            self.training_tab, background=COLORS["background"], highlightthickness=0,
        )
        training_scrollbar = ttk.Scrollbar(
            self.training_tab, orient="vertical", command=self.training_canvas.yview,
        )
        self.training_canvas.configure(yscrollcommand=training_scrollbar.set)
        training_scrollbar.pack(side="right", fill="y")
        self.training_canvas.pack(side="left", fill="both", expand=True)
        body = ttk.Frame(self.training_canvas, padding=(24, 20))
        self._training_window = self.training_canvas.create_window((0, 0), window=body, anchor="nw")
        body.bind("<Configure>", lambda _event: self.training_canvas.configure(
            scrollregion=self.training_canvas.bbox("all")
        ))
        self.training_canvas.bind("<Configure>", lambda event: self.training_canvas.itemconfigure(
            self._training_window, width=event.width
        ))
        self.root.bind_all("<MouseWheel>", self._scroll_training_page)
        self.root.bind_all("<Button-4>", self._scroll_training_page)
        self.root.bind_all("<Button-5>", self._scroll_training_page)
        self.input_tab = ttk.Frame(tabs, padding=(24, 20))
        tabs.add(self.input_tab, text="Input Data")
        benchmark = ttk.Frame(tabs, padding=(24, 20))
        tabs.add(benchmark, text="QA benchmark")
        system = ttk.Frame(tabs, padding=(24, 20))
        tabs.add(system, text="System")
        self._build_input_data(self.input_tab)
        self._build_benchmark(benchmark)
        self._build_system(system)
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
        ttk.Label(right, text="Try a prompt", style="LayerHeading.TLabel").pack(anchor="w", pady=(0, 10))
        ttk.Label(right, text="Prompt", style="FieldLabel.TLabel").pack(anchor="w", pady=(0, 6))
        self._input(right, self.prompt).pack(fill="x", pady=(0, 8))
        self.generate_button = ttk.Button(right, text="Generate continuation", style="Tertiary.TButton",
                                          command=self._generate, state="disabled")
        self.generate_button.pack(anchor="w")
        result_area, self.generated = self._text_area(right, height=2, readonly=True)
        # Allocate a fixed-height scrollable result so long output cannot push controls off-screen.
        result_area.pack(fill="x", pady=(8, 0))
        status_label.bind("<Configure>", lambda event: status_label.configure(wraplength=event.width))

        hw = _hardware()
        footer = ttk.Frame(body)
        footer.pack(fill="x", pady=(12, 0))
        ttk.Label(footer, text=f"{hw['platform']} · {hw['architecture']} · {hw['cores'] or '?'} CPU cores",
                  style="Footer.TLabel").pack(side="right", padx=(12, 0))
        ttk.Label(footer, text=f"Checkpoints: {self.trainer.output_dir}",
                  style="Footer.TLabel").pack(side="left", fill="x", expand=True)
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
        ttk.Label(panel, textvariable=self.corpus_status, style="Layer.TLabel",
                  wraplength=680).pack(anchor="w")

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
                if update.stage in ("writing", "appending"):
                    percent = 100 * update.processed_bytes / max(1, update.total_bytes)
                    if self.corpus_progress.cget("mode") == "indeterminate":
                        self.corpus_progress.stop()
                    self.corpus_progress.configure(mode="determinate", value=percent)
                    action = "Appending to corpus" if update.stage == "appending" else "Writing corpus"
                    self.corpus_status.set(f"{action} from {update.files:,} files · {update.processed_bytes:,} / "
                                           f"{update.total_bytes:,} bytes ({percent:.0f}%)")
                else:
                    self.corpus_status.set(self._import_status(
                        update.stage, update.files, update.path, update.processed_bytes))
        self.root.after(100, self._poll_corpus, updates, append)

    def _use_input_sources(self) -> None:
        self.source.set("file")
        self._source_changed()
        self.tabs.select(self.training_tab)

    def _build_system(self, body: ttk.Frame) -> None:
        """Present runtime and artifact details in a dedicated Carbon-style workspace tab."""
        hw = _hardware()
        ttk.Label(body, text="System overview", style="Title.TLabel").pack(anchor="w", pady=(0, 6))
        ttk.Label(
            body,
            text="Local runtime, numerical backend, and checkpoint location.",
            style="TLabel",
        ).pack(anchor="w", pady=(0, 16))

        locations = ttk.Frame(body, style="Layer.TFrame", padding=16)
        locations.pack(fill="x", pady=(0, 16))
        ttk.Label(locations, text="Storage locations", style="LayerHeading.TLabel").pack(anchor="w")
        self._location_picker(locations, "Checkpoint folder", self.checkpoint_dir, self._choose_checkpoint_dir)
        self._location_picker(locations, "Settings folder", self.settings_dir_var, self._choose_settings_dir)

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

        self._system_card(runtime, "Runtime", (
            ("Operating system", hw["platform"]),
            ("Architecture", hw["architecture"]),
            ("CPU cores", str(hw["cores"] or "Unknown")),
        ))
        backend_name = hw["native"] or "NumPy fallback"
        self._system_card(backend, "Numerical backend", (
            ("FP64 kernels", backend_name),
            ("Apple Accelerate", "Available" if hw["accelerate"] else "Not detected"),
            ("ARM NEON", "Enabled" if hw["neon"] else "Not enabled"),
            ("NumPy BLAS", str(hw["numpy_blas"])),
        ))
        self._system_card(precision, "Compute profile", (
            ("Model precision", "FP64, FP32, FP16, FP8, FP4, INT4, INT2, or INT1"),
            ("Sampling dtype", "float64"),
            ("Model family", "Mixture of Experts transformer"),
        ))
        self._system_card(artifacts, "Training artifacts", (
            ("Checkpoint folder", str(self.trainer.output_dir)),
            ("Model configuration", "config.json"),
            ("Model weights", "weights_fp64.npz"),
        ))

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
        if current and current["status"] in {"preparing", "training", "saving", "cancelling"}:
            messagebox.showinfo("Training in progress", "Choose a checkpoint folder after the current run finishes.", parent=self.root)
            return
        selected = filedialog.askdirectory(parent=self.root, title="Choose checkpoint folder",
                                           initialdir=self.trainer.output_dir, mustexist=False)
        if selected:
            self.trainer.output_dir = Path(selected).expanduser().resolve()
            self.checkpoint_dir.set(str(self.trainer.output_dir))

    def _choose_settings_dir(self) -> None:
        """Move Studio preferences to a user-selected folder and save them there."""
        selected = filedialog.askdirectory(parent=self.root, title="Choose settings folder",
                                           initialdir=self.settings_dir, mustexist=False)
        if selected:
            self.settings_dir = Path(selected).expanduser().resolve()
            self.settings_dir_var.set(str(self.settings_dir))
            self._preferences_file = self.settings_dir / _preferences_path().name
            self._save_preferences()

    @staticmethod
    def _system_card(parent: ttk.Frame, title: str, rows: tuple[tuple[str, str], ...]) -> None:
        """Keep system facts in consistent label/value rows for quick scanning."""
        ttk.Label(parent, text=title, style="LayerHeading.TLabel").pack(anchor="w", pady=(0, 12))
        for label, value in rows:
            row = ttk.Frame(parent, style="Layer.TFrame")
            row.pack(fill="x", pady=(0, 10))
            ttk.Label(row, text=label, style="FieldLabel.TLabel").pack(anchor="w")
            value_label = ttk.Label(row, text=value, style="SystemValue.TLabel", justify="left", wraplength=1)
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
        self, parent: ttk.Frame, label: str, variable: tk.StringVar, *, patterns: str | None = None,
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
        if variable is self.qa_evidence:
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
        while True:
            try:
                event, data = messages.get_nowait()
            except Empty:
                self.root.after(100, self._qa_poll, messages)
                return
            cancelled = self.qa_cancel.is_set()
            if event == "progress":
                if not cancelled:
                    done, total = data
                    self.qa_progress.configure(value=100 * done / total)
                    if done:
                        self.qa_status.set(f"Evaluating · {done:,} of {total:,} questions")
                continue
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
            output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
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
        """Scroll the Training page while leaving embedded text areas independently scrollable."""
        if self.tabs.select() != str(self.training_tab) or event.widget.winfo_class() == "Text":
            return None
        if getattr(event, "num", None) == 4:
            direction, units = -1, 1
        elif getattr(event, "num", None) == 5:
            direction, units = 1, 1
        else:
            delta = getattr(event, "delta", 0)
            direction = -1 if delta > 0 else 1
            # macOS reports small deltas; Windows reports multiples of 120.
            units = max(1, abs(delta) // 120)
        self.training_canvas.yview_scroll(direction * units, "units")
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
                config = custom_model_config(
                    hidden_dim=int(self.custom_hidden_dim.get()), layers=int(self.custom_layers.get()),
                    experts=int(self.custom_experts.get()),
                    experts_per_tok=int(self.custom_experts_per_tok.get()), vocab_size=vocab_size,
                )
            except (ValueError, TypeError):
                detail = "Experts per token cannot exceed routed experts"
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
            detail += f"\n{hardware_guidance(total, self.precision.get())}"
        if self.tokenizer.get() == "ita2":
            detail += "\nITA2 uses uppercase and approximates accents and punctuation. Unmapped characters appear as � in model text or ? in binary exports."
        elif self.tokenizer.get() == "toki-pona":
            detail += "\nTP4 packs 16 token IDs. Use Toki Pona text or a .tp4 corpus."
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
            self.data_editor.pack_forget()
            row = self.input_row if mode == "file" else self.direct_corpus_row
            row.pack(fill="x")
        else:
            self.data_editor.pack(fill="x")
            if mode == "sample":
                self.data_text.delete("1.0", "end")
                sample = TOKI_PONA_SAMPLE if self.tokenizer.get() == "toki-pona" else SAMPLE_TEXT
                self.data_text.insert("1.0", sample)
            elif self.data_text.get("1.0", "end-1c").strip() in (SAMPLE_TEXT.strip(), TOKI_PONA_SAMPLE.strip()):
                self.data_text.delete("1.0", "end")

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

    def _settings(self) -> TrainingSettings:
        mode = self.source.get()
        preset, _ = self.model_sizes[self.model_size.get()]
        validation_interval = self.validation_interval.get().strip()
        corpus_path = self.corpus_path.get() if mode == "corpus" else ""
        return TrainingSettings(
            source=mode, text=self.data_text.get("1.0", "end-1c") if mode == "custom" else "",
            file_path=Path(corpus_path) if corpus_path else None,
            input_paths=tuple(self.input_sources) if mode == "file" else (),
            preset=preset, precision=self.precision.get(), tokenizer=self.tokenizer.get(), steps=int(self.steps.get()), context=int(self.context.get()),
            validation_interval=int(validation_interval) if validation_interval else None,
            batch_size=int(self.batch.get()), learning_rate=float(self.rate.get()), seed=int(self.seed.get()),
            custom_hidden_dim=int(self.custom_hidden_dim.get()), custom_layers=int(self.custom_layers.get()),
            custom_experts=int(self.custom_experts.get()),
            custom_experts_per_tok=int(self.custom_experts_per_tok.get()),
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

    def _stop(self) -> None:
        run = self.trainer.snapshot()
        if run:
            self.trainer.stop(run["id"])
            self.status.set("Stopping after the current operation…")

    def _refresh(self) -> None:
        if self._closed:
            return
        run = self.trainer.snapshot()
        if run:
            steps = max(1, run["settings"].get("steps", 1))
            done = len(run["history"])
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
            stage_seconds = run.get("stage_seconds", {})
            rows = (("import", "scan", "setup"), ("train", "validation", "checkpoint"))
            timing_lines = [
                " · ".join(f"{name.capitalize()} {stage_seconds[name]:.1f}s"
                           for name in row if name in stage_seconds)
                for row in rows
            ]
            self.stage_timing.set("\n".join(line for line in timing_lines if line))
            if run["history"]:
                last = run["history"][-1]
                validation = "—" if last["validation"] is None else f"{last['validation']:.4f}"
                self.metrics["loss"].configure(text=f"{last['loss']:.4f}")
                self.metrics["validation"].configure(text=validation)
                self.metrics["speed"].configure(text=f"{last['tokens_per_second']:.1f}")
                self._draw_training_graphs(run["history"])
                self._update_log(run["history"])
            active = run["status"] in {"preparing", "training", "stopping", "saving"}
            self.start_button.configure(state="disabled" if active else "normal")
            self.stop_button.configure(state="normal" if active else "disabled")
            self.generate_button.configure(state="normal" if run["checkpoint"] and not active else "disabled")
            if run["error"]:
                self.status_label.configure(style="Error.TLabel")
                self.status.set(run["error"])
            elif run["status"] == "complete" and run["checkpoint"]:
                self.status.set(f"Complete · {Path(run['checkpoint']).name}")
            # An interrupted run can still leave a usable checkpoint.
            if run["checkpoint"]:
                self.latest_checkpoint = run["checkpoint"]
                self.qa_latest_button.state(["!disabled"])
        self.root.after(500, self._refresh)

    def _draw_training_graphs(self, history: list[dict] | None = None) -> None:
        """Redraw live loss and throughput plots from the trainer's latest snapshot."""
        if history is None:
            run = self.trainer.snapshot()
            history = run["history"] if run else []
        self._draw_chart(
            self.loss_chart,
            [("Train", [item["loss"] for item in history], COLORS["blue"]),
             ("Validation", [item["validation"] for item in history], COLORS["red"])],
            value_label="cross-entropy",
        )
        self._draw_chart(
            self.performance_chart,
            [("Tokens/sec", [item["tokens_per_second"] for item in history], "#198038")],
            value_label="tokens / sec",
        )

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
        for name, points, color in series:
            if not any(value is not None for value in points):
                continue
            segment = []
            for index, value in enumerate(points):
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
            # A compact legend clarifies the two loss curves and the throughput line.
            canvas.create_line(right - 95, 7, right - 81, 7, fill=color, width=2)
            canvas.create_text(right - 77, 7, text=name, anchor="w",
                               fill=COLORS["text"], font=("TkDefaultFont", 8))

    def _update_log(self, history: list[dict]) -> None:
        lines = [f"{item['step']:>4}  train {item['loss']:.5f}" + (f"  val {item['validation']:.5f}" if item["validation"] is not None else "") for item in history[-10:]]
        contents = "\n".join(lines)
        if contents != self.log.get("1.0", "end-1c"):
            self._set_readonly_text(self.log, contents)
            self.log.see("end")

    @staticmethod
    def _set_readonly_text(widget: tk.Text, value: str) -> None:
        widget.configure(state="normal")
        widget.replace("1.0", "end", value)
        widget.configure(state="disabled")

    def _generate(self) -> None:
        run = self.trainer.snapshot()
        prompt = self.prompt.get()
        if not run or not prompt.strip():
            messagebox.showinfo("Try a prompt", "Enter a prompt after a training run completes.", parent=self.root)
            return
        self.generate_button.configure(state="disabled")
        def work() -> None:
            try:
                result = self.trainer.generate(SampleRequest(run_id=run["id"], prompt=prompt))
                self.root.after(0, lambda: self._set_readonly_text(self.generated, result["text"]))
            except Exception as exc:
                error = str(exc)
                self.root.after(0, lambda: messagebox.showerror("Generation failed", error, parent=self.root))
            finally:
                self.root.after(0, lambda: self.generate_button.configure(state="normal"))
        Thread(target=work, name="fp64-generation", daemon=True).start()

    def _close(self) -> None:
        self._closed = True
        if self._preference_save_job is not None:
            self.root.after_cancel(self._preference_save_job)
            self._preference_save_job = None
        self._save_preferences()
        if self.qa_cancel is not None:
            self.qa_cancel.set()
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
