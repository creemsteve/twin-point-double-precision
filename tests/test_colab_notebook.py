import hashlib
import json
import subprocess
import sys
import weakref
from contextlib import nullcontext
from copy import copy
from importlib.machinery import ModuleSpec
from io import BytesIO
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile

import numpy as np
import pytest

import fp64_moe
from fp64_moe.toki_pona import TP4Writer, encode_codes

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def notebook(monkeypatch):
    cells = {
        cell["id"]: "".join(cell["source"])
        for cell in json.loads((ROOT / "notebooks/train_and_benchmark.ipynb").read_text())["cells"]
        if cell["cell_type"] == "code"
    }
    # Exercise the real cell entry points without installing Colab-only tooling.
    plots = Mock()
    plots.subplots.return_value = (Mock(), Mock())
    plots.subplots.return_value[1].lines = [Mock(), Mock()]
    for name, attrs in {
        "matplotlib": {"__path__": [], "pyplot": plots},
        "matplotlib.pyplot": {name: getattr(plots, name) for name in ("subplots", "show", "close")},
        "IPython": {"__path__": []},
        "IPython.display": {"Markdown": str, "display": lambda _: None},
        "threadpoolctl": {"threadpool_limits": lambda **_: nullcontext()},
    }.items():
        module = ModuleType(name)
        module.__spec__ = ModuleSpec(name, loader=None, is_package="__path__" in attrs)
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(subprocess, "run", lambda *_, **__: None)
    monkeypatch.setattr(subprocess, "check_output", lambda command, **_: "" if "status" in command else "test-revision")
    monkeypatch.setattr(sys, "path", sys.path.copy())
    for name in ("FP64_MOE_TPU_DEVICE", "FP64_MOE_CUDA_DEVICE", "FP64_MOE_CUDA_DEVICES"):
        monkeypatch.setenv(name, "")
    # Setup resets backend state. Keep other tests on the original backend.
    monkeypatch.setattr(fp64_moe, "BACKEND", copy(fp64_moe.BACKEND))

    namespace = {}

    def run(cell, **settings):
        lines = cells[cell].splitlines()
        # Substitute form values the same way Colab does before executing the cell.
        for i, line in enumerate(lines):
            name = line.partition(" = ")[0]
            if name in settings and "# @param" in line:
                lines[i] = f"{name} = {settings[name]!r}"
        exec(compile("\n".join(lines), cell, "exec"), namespace)

    run("setup", compute_backend="cpu")
    return namespace, run


def test_cpu_notebook_releases_state_before_and_after_interrupted_rerun(notebook):
    ns, run = notebook
    settings = dict(training_steps=1, sequence_length=4, batch_size=1, target_preset="practice")
    make_optimizer = ns["FP64AdamW"]
    optimizers = []

    def track_optimizer(*args, **kwargs):
        optimizer = make_optimizer(*args, **kwargs)
        optimizers.append(weakref.ref(optimizer))
        return optimizer

    ns["FP64AdamW"] = track_optimizer
    run("train", **settings)
    assert all(ref() is None for ref in optimizers)
    run("benchmark", new_tokens=2, draft_depths="1", repeats=1)
    assert ns["benchmark_report"]["exact_greedy_match"]
    previous_models = [weakref.ref(ns[name]) for name in ("target", "draft")]
    real_step = ns["train_step"]
    interrupted = []

    def stop(model, optimizer, inputs, labels):
        assert all(ref() is None for ref in previous_models)
        # Check that a retained traceback cannot keep a stopped step's inputs alive.
        interrupted.extend(weakref.ref(obj) for obj in (model, optimizer, inputs.base))
        raise KeyboardInterrupt

    ns["train_step"] = stop
    with pytest.raises(KeyboardInterrupt) as stopped:
        run("train", **settings)
    assert stopped.value.__traceback__ is not None
    assert all(ref() is None for ref in interrupted + optimizers)
    assert all(ns[name] is None for name in ("target", "draft", "training_run", "benchmark_report"))

    ns["train_step"] = real_step
    run("train", **settings)
    assert len(ns["training_run"]["history"]) == 1


@pytest.mark.parametrize("interrupt", [False, True])
def test_resident_notebook_releases_trainers_before_emptying_cuda_cache(notebook, monkeypatch, interrupt):
    ns, run = notebook
    ns.update(matrix_backend="cuda", backend_status=SimpleNamespace(cuda_device=0))
    trainers = []
    cleanup_calls = []
    transfer = Mock(side_effect=lambda value, **_: value)

    class Trainer:
        def __init__(self, model, **_):
            self.model = model
            trainers.append(weakref.ref(self))

        def step(self, *_):
            if interrupt:
                raise KeyboardInterrupt
            return SimpleNamespace(ce_loss=1.0)

        def copy_weights_to_host(self):
            pass

    def empty_cache():
        assert len(trainers) == 2
        assert all(ref() is None for ref in trainers)
        cleanup_calls.append(True)

    cuda = SimpleNamespace(
        is_available=lambda: True, is_initialized=lambda: True, reset_peak_memory_stats=lambda _: None,
        max_memory_allocated=lambda _: 42, empty_cache=empty_cache,
        mem_get_info=lambda _: (1024**3, 1024**3),
    )
    functional = SimpleNamespace(rms_norm=object())
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=cuda, nn=SimpleNamespace(functional=functional), as_tensor=transfer,
    ))
    monkeypatch.setitem(sys.modules, "fp64_moe.torch_training", SimpleNamespace(FP32DeviceTrainer=Trainer))

    settings = dict(precision="fp32", training_steps=1, sequence_length=4, target_preset="practice")
    if interrupt:
        with pytest.raises(KeyboardInterrupt):
            run("train", **settings)
        assert ns["training_run"] is None
    else:
        run("train", **settings)
        assert ns["training_run"]["cuda_peak_allocated_bytes"] == 42
    assert cleanup_calls == [True]
    transfer.assert_called_once()


def test_notebook_setup_rejects_an_import_from_another_checkout(notebook, monkeypatch, tmp_path):
    ns, run = notebook
    monkeypatch.setattr(fp64_moe, "__file__", str(tmp_path / "fp64_moe/__init__.py"))
    with pytest.raises(RuntimeError, match="Restart the runtime"):
        run("setup", compute_backend="cpu")
    assert ns["matrix_backend"] is None


def test_notebook_setup_rejects_new_revision_at_the_same_path(notebook, monkeypatch):
    ns, run = notebook
    imported = ns["_notebook_imported_source"]
    monkeypatch.setattr(subprocess, "check_output", lambda command, **_: "" if "status" in command else "another-revision")
    with pytest.raises(RuntimeError, match="Restart the runtime"):
        run("setup", compute_backend="cpu")
    assert ns["_notebook_imported_source"] == imported


def test_notebook_checks_resident_source_before_allocating_weights(notebook):
    ns, run = notebook
    make_model = Mock(side_effect=AssertionError("Weights allocated before preflight"))
    ns.update(
        matrix_backend="cuda", backend_status=SimpleNamespace(cuda_device=0),
        resident_trainer_available=False, FP64MoETransformer=make_model,
    )
    with pytest.raises(RuntimeError, match="revision lacks the resident FP32 trainer"):
        run("train", precision="fp32", fp32_cuda_training="resident")
    make_model.assert_not_called()


def test_notebook_auto_fp32_falls_back_on_a_revision_without_the_trainer(notebook, capsys):
    ns, run = notebook
    ns.update(matrix_backend="cuda", backend_status=SimpleNamespace(cuda_device=0), resident_trainer_available=False)
    run("train", precision="fp32", training_steps=1, sequence_length=4, target_preset="practice")
    assert "Using cuBLAS matrix-only training" in capsys.readouterr().out
    assert ns["training_run"]["backend"] == "cuda"
    assert ns["training_run"]["cuda_peak_allocated_bytes"] is None


def test_notebook_auto_fp32_falls_back_when_resident_weights_exceed_gpu_memory(notebook, monkeypatch, capsys):
    ns, run = notebook
    ns.update(matrix_backend="cuda", backend_status=SimpleNamespace(cuda_device=0), resident_trainer_available=True)
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True, is_initialized=lambda: False, mem_get_info=lambda _: (0, 1024),
        ),
        nn=SimpleNamespace(functional=SimpleNamespace(rms_norm=object())),
    )
    trainer = Mock(side_effect=AssertionError("GPU weights allocated despite the memory check"))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "fp64_moe.torch_training", SimpleNamespace(FP32DeviceTrainer=trainer))
    settings = dict(precision="fp32", training_steps=1, sequence_length=4, target_preset="practice")
    run("train", **settings)
    assert "exceed free GPU memory. Using cuBLAS matrix-only training." in capsys.readouterr().out
    assert ns["training_run"]["backend"] == "cuda"
    with pytest.raises(ValueError, match="exceed free GPU memory"):
        run("train", fp32_cuda_training="resident", **settings)
    trainer.assert_not_called()


def test_notebook_rejects_insufficient_host_ram_before_allocating_weights(notebook):
    ns, run = notebook
    make_model = Mock(side_effect=AssertionError("Weights allocated before memory check"))
    ns.update(available_host_memory=lambda: 20 * 2**30, FP64MoETransformer=make_model)
    with pytest.raises(ValueError, match="exceeds available host RAM"):
        run("train", target_preset="large")
    make_model.assert_not_called()


@pytest.mark.parametrize(("tokenizer_mode", "suffix"), [
    ("byte", ".txt"), ("ita2", ".txt"), ("ita2", ".ita2"), ("toki-pona", ".txt"), ("toki-pona", ".tp4"),
])
def test_uploaded_corpus_stages_exact_token_ids(notebook, tmp_path, tokenizer_mode, suffix):
    ns, run = notebook
    path = tmp_path / f"corpus{suffix}"
    tokenizer = fp64_moe.create_tokenizer(tokenizer_mode)
    text = ("suno li pona.\r\njan li moku.\n" if tokenizer_mode == "toki-pona" else "12 café 😀\r\nTwin Point.\n")
    if suffix == ".tp4":
        packed = BytesIO()
        # Both frames must survive streaming without inserting any model tokens.
        for passage in (text, "soweli li lape."):
            writer = TP4Writer(packed)
            writer.write_codes(encode_codes(passage))
            writer.finish()
        data = packed.getvalue()
        expected = list(encode_codes(text + "soweli li lape."))
    elif suffix == ".ita2":
        data = bytes([3, 4, 27, 5, 6, 31, 7])
        expected = [byte + 4 for byte in data]
    else:
        data = text.encode("utf-8")
        expected = (
            tokenizer.encode_chunk(text, replace_with_question=True)[0]
            if tokenizer_mode == "ita2" else tokenizer.encode(text, add_bos=False)
        )
    path.write_bytes(data)
    if suffix == ".tp4":
        ns["TemporaryFile"] = Mock(side_effect=AssertionError("A packed corpus should not be restaged"))
    run("train", corpus_path=str(path), tokenizer_mode=tokenizer_mode,
        training_steps=1, sequence_length=4, batch_size=1, target_preset="practice")
    with ns["open_token_corpus"](path, None, tokenizer, len(expected)) as (count, digest, read_windows):
        assert count == len(expected)
        actual = read_windows(np.asarray([0]))[0]
    np.testing.assert_array_equal(actual, expected)
    assert ns["training_run"]["corpus_sha256"] == digest == hashlib.sha256(data).hexdigest()


def test_pasted_tp4_crlf_survives_chunk_boundary(notebook):
    ns, run = notebook
    text = "a\r\na\r\na\r\na"
    run("train", tokenizer_mode="toki-pona", training_text=text, training_steps=1,
        sequence_length=4, target_preset="practice")
    ns["CORPUS_CHUNK_SIZE"] = 2
    with BytesIO() as tokens:
        ns["stage_text_tokens"](tokens, ns["text_chunks"](text), ns["tokenizer"])
        assert tokens.getvalue() == encode_codes(text)


def test_notebook_validation_uses_a_separate_corpus(notebook, tmp_path):
    ns, run = notebook
    training = tmp_path / "training.txt"
    training.write_bytes(b"hello")
    validation = tmp_path / "validation.txt"
    validation.write_bytes(b"another held-out document\n" * 8)
    common = dict(corpus_path=str(training), training_steps=1, sequence_length=4, target_preset="practice")
    run("train", validation_corpus_path=str(validation), **common)
    report = ns["training_run"]
    assert report["training_tokens"] == 5
    assert report["validation_tokens"] == validation.stat().st_size
    assert report["validation_windows"] == 16
    assert report["history"][0]["target_validation_ce"] > 0

    with pytest.raises(ValueError, match="separate file"):
        run("train", validation_corpus_path=str(training), **common)


def test_notebook_validates_on_a_distinct_passage_and_switches_decoding_backend(notebook):
    ns, run = notebook
    run("train", training_steps=1, sequence_length=64, batch_size=1, target_preset="practice",
        validate_every_n_steps=1)
    training = ns["training_run"]
    assert training["validation_corpus_sha256"] != training["corpus_sha256"]
    assert training["validation_tokens"] >= 65
    assert 1 <= training["validation_windows"] <= 4
    assert training["history"][0]["target_validation_ce"] > 0
    assert training["minimum_host_memory_bytes"] > 0

    selections = []

    def select_backend(cuda):
        selections.append(cuda)
        return SimpleNamespace(cuda_device=0 if cuda else None)

    ns["select_matrix_backend"] = select_backend
    run("benchmark", decoding_backend="cuda", new_tokens=2, draft_depths="1", repeats=1)
    assert selections == [True, False]
    report = ns["benchmark_report"]
    assert report["backend"] == "cuda"
    assert report["cuda_device"] == 0
    assert report["exact_greedy_match"]
    timings = report["results"][0]
    for method in ("autoregressive", "speculative"):
        assert timings[f"{method}_prefill_median_ms"] > 0
        assert timings[f"{method}_decode_median_ms"] > 0
        assert timings[f"{method}_median_ms"] > 0


def test_notebook_benchmark_rejects_a_different_continuation_between_pairs(notebook):
    ns, run = notebook
    run("train", training_steps=1, sequence_length=4, batch_size=1, target_preset="practice")
    # Both methods agree within each trial, but the timed trial changes the token.
    generated = [([token], SimpleNamespace(to_dict=dict)) for token in (1, 2)]
    ns["autoregressive_generate"] = Mock(side_effect=generated)
    ns["SpeculativeDecoder"] = Mock(return_value=SimpleNamespace(
        generate=Mock(side_effect=generated),
    ))
    with pytest.raises(RuntimeError, match="Greedy verification failed"):
        run("benchmark", new_tokens=1, draft_depths="1", repeats=1)
    assert ns["benchmark_report"] is None


def test_notebook_export_publishes_loadable_checkpoints_and_cleans_failed_exports(notebook, monkeypatch, tmp_path):
    ns, run = notebook
    run("train", training_steps=1, sequence_length=4, batch_size=1, target_preset="practice")
    run("benchmark", new_tokens=1, draft_depths="1", repeats=1)
    monkeypatch.chdir(tmp_path)
    run("export")
    (archive,) = tmp_path.iterdir()
    assert archive.suffix == ".zip"
    with ZipFile(archive) as bundle:
        report = json.loads(bundle.read("report.json"))
        assert report["benchmark"]["exact_greedy_match"]
        assert len(report["training"]["history"]) == 1
        bundle.extractall(tmp_path / "checkpoints")
    for name in ("target", "draft"):
        model = fp64_moe.FP64MoETransformer.load_checkpoint(tmp_path / "checkpoints" / name)
        np.testing.assert_array_equal(model.embed_tokens, ns[name].embed_tokens)

    # A partial checkpoint or ZIP from a failed save must not be published.
    monkeypatch.setattr(ns["draft"], "save_checkpoint", Mock(side_effect=OSError("out of space")))
    with pytest.raises(OSError, match="out of space"):
        run("export")
    assert {path.name for path in tmp_path.iterdir()} == {"checkpoints", archive.name}

def test_notebook_locks_source_if_package_import_fails_partway(notebook, monkeypatch):
    ns, run = notebook
    original_source = ns.pop("_notebook_imported_source")
    with monkeypatch.context() as broken_import:
        broken_import.delattr(sys.modules["fp64_moe.studio"], "parameter_counts")
        with pytest.raises(ImportError, match="parameter_counts"):
            run("setup", compute_backend="cpu")
    assert ns["_notebook_imported_source"] == original_source
    monkeypatch.setattr(subprocess, "check_output", lambda command, **_: "" if "status" in command else "other-revision")
    with pytest.raises(RuntimeError, match="Restart the runtime"):
        run("setup", compute_backend="cpu")


def test_notebook_auto_probes_cuda_when_gpu_inventory_times_out(notebook, monkeypatch):
    ns, run = notebook
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(ns["shutil"], "which", lambda _: "/usr/bin/nvidia-smi")
    path_exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda self: self == Path("/dev/nvidiactl") or path_exists(self))

    def timeout(command, **kwargs):
        assert command == ["nvidia-smi", "-L"]
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", timeout)
    mock_backend = SimpleNamespace(
        set_force_fallback=Mock(), status=lambda: SimpleNamespace(cuda_device=0, tpu_device=None),
    )
    monkeypatch.setattr(fp64_moe, "BACKEND", mock_backend)
    run("setup", compute_backend="auto")
    mock_backend.set_force_fallback.assert_called_once_with(False)
    assert ns["matrix_backend"] == "cuda"


def test_notebook_detects_and_trains_across_multiple_gpus(notebook, monkeypatch):
    ns, run = notebook
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setattr(ns["shutil"], "which", lambda _: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda command, **_: SimpleNamespace(
            returncode=0,
            stdout="GPU 0: NVIDIA A100\nGPU 1: NVIDIA A100\n",
        )
        if command == ["nvidia-smi", "-L"]
        else None,
    )
    mock_backend = SimpleNamespace(
        set_force_fallback=Mock(),
        status=lambda: SimpleNamespace(cuda_device=0, cuda_devices=(0, 1), tpu_device=None),
    )
    monkeypatch.setattr(fp64_moe, "BACKEND", mock_backend)
    run("setup", compute_backend="auto")
    assert ns["detected_gpu_count"] == 2
    assert ns["active_cuda_devices"] == (0, 1)

    trainer_devices = []

    class MultiTrainer:
        def __init__(self, model, **kwargs):
            self.model = model
            trainer_devices.append(kwargs.get("devices"))

        def step(self, *_):
            return SimpleNamespace(ce_loss=1.0)

        def copy_weights_to_host(self):
            pass

    reset_calls = []
    cuda = SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: True,
        reset_peak_memory_stats=lambda dev: reset_calls.append(dev),
        max_memory_allocated=lambda dev: 100 if dev == "cuda:0" else 50,
        empty_cache=lambda: None,
        mem_get_info=lambda _: (1024**3, 1024**3),
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=cuda, nn=SimpleNamespace(functional=SimpleNamespace(rms_norm=object()))),
    )
    monkeypatch.setitem(
        sys.modules,
        "fp64_moe.torch_training",
        SimpleNamespace(FP32DeviceTrainer=MultiTrainer),
    )

    run("train", precision="fp32", training_steps=1, sequence_length=4, batch_size=2, target_preset="practice")
    assert trainer_devices == [["cuda:0", "cuda:1"], ["cuda:0", "cuda:1"]]
    assert reset_calls == ["cuda:0", "cuda:1"]
    assert ns["training_run"]["backend"] == "cuda-resident-multi"
    assert ns["training_run"]["cuda_devices"] == [0, 1]
    assert ns["training_run"]["cuda_peak_allocated_bytes"] == 150
