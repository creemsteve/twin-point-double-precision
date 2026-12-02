from dataclasses import replace

import numpy as np
import pytest

from fp64_moe import BACKEND, FP64AdamW, FP64MoETransformer, ModelConfig, MoEConfig, train_step
from fp64_moe.ops import cross_entropy_loss

torch = pytest.importorskip("torch", minversion="2.5")

from fp64_moe.torch_training import FP32DeviceTrainer, _partition_batch, resolve_torch_devices


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
])
@pytest.mark.parametrize("architecture", ["dense", "moe", "capacity", "all_experts", "all_experts_capacity"])
def test_device_training_matches_reference(device, architecture, monkeypatch, tmp_path):
    monkeypatch.setattr(BACKEND, "_force_fallback", True)
    has_capacity = architecture in ("capacity", "all_experts_capacity")
    config = ModelConfig(
        precision="fp32", vocab_size=260, hidden_dim=32, num_layers=2,
        # The dense case also exercises attention projection width independent
        # of the residual stream width.
        num_heads=4, num_kv_heads=2, head_dim=10 if architecture == "dense" else None, max_seq_len=16,
        dense_intermediate_dim=48, tie_word_embeddings=architecture != "dense",
        moe=None if architecture == "dense" else MoEConfig(
            num_experts=4, num_experts_per_tok=4 if architecture.startswith("all_experts") else 2,
            num_shared_experts=2, expert_hidden_dim=48,
            shared_expert_hidden_dim=32,
            capacity_factor=0.25 if has_capacity else None,
            norm_topk_prob=not has_capacity,
        ),
    )
    reference = FP64MoETransformer(config)
    trained = FP64MoETransformer(replace(config))
    optimizer = FP64AdamW(reference.named_parameters(), lr=0.001, weight_decay=0.0)
    trainer = FP32DeviceTrainer(trained, lr=0.001, device=device)
    assert trainer._weights.device == torch.device(device)
    assert trainer._moment.device == trainer._weights.device
    assert trainer._variance.device == trainer._weights.device
    assert trainer._residual.device == trainer._weights.device

    windows = np.array([[2, 4, 7, 4, 12, 8], [6, 54, 4, 13, 60, 3]])
    for inputs, labels in (
        (windows[:, :-1], windows[:, 1:]),
        (windows[:, 1:], np.full_like(windows[:, 1:], -3)),
        (windows[:, :-1], windows[:, 1:]),
    ):
        expected = train_step(reference, optimizer, inputs, labels)
        actual = trainer.step(inputs, labels)
        assert actual.step == expected.step
        for key in ("total_loss", "ce_loss", "aux_loss", "z_loss", "grad_norm"):
            assert getattr(actual, key) == pytest.approx(getattr(expected, key), rel=5e-5, abs=2e-6)

    # Validation uses the live device weights. The existing archive loader
    # consumes NumPy weights in the original order and names.
    trainer.copy_weights_to_host()
    checkpoint = FP64MoETransformer.load_checkpoint(trained.save_checkpoint(tmp_path / "model"))
    for name, param in checkpoint.named_parameters().items():
        np.testing.assert_allclose(param, reference.named_parameters()[name], rtol=1e-3, atol=1e-5)
    logits = checkpoint.forward(windows[:, :-1]).logits
    expected_ce, _ = cross_entropy_loss(logits.reshape(-1, config.vocab_size), windows[:, 1:])
    assert trainer.validation_loss(windows[:, :-1], windows[:, 1:]) == pytest.approx(expected_ce, abs=2e-6)


def test_validation_uses_fp32_for_device_tokens_under_autocast():
    config = ModelConfig(
        precision="fp32", vocab_size=260, hidden_dim=16, num_layers=1,
        num_heads=2, num_kv_heads=1, max_seq_len=4, dense_intermediate_dim=24, moe=None,
    )
    trainer = FP32DeviceTrainer(FP64MoETransformer(config), lr=0.001, device="cpu")
    window = torch.tensor([2, 8, 5, 13, 3])
    expected = trainer.validation_loss(window[None, :-1], window[None, 1:])

    # Reused device-resident windows can be one-dimensional, like model.forward inputs.
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert trainer.validation_loss(window[:-1], window[1:]) == expected

    with pytest.raises(ValueError, match="context length"):
        trainer.validation_loss(window, window)
    with pytest.raises(ValueError, match="same number of tokens"):
        trainer.validation_loss(window[:-1], window)


def test_device_trainer_skips_non_finite_gradient_update():
    config = ModelConfig(
        precision="fp32", vocab_size=260, hidden_dim=16, num_layers=1,
        num_heads=2, num_kv_heads=1, max_seq_len=4, dense_intermediate_dim=24, moe=None,
    )
    trainer = FP32DeviceTrainer(FP64MoETransformer(config), lr=0.001, device="cpu")
    before_weights = trainer._weights.clone()

    grads = torch.zeros_like(trainer._weights)
    grads[0] = float("inf")
    norm_inf = trainer._update(grads)
    assert not torch.isfinite(norm_inf)
    assert trainer.step_count == 0
    assert torch.equal(trainer._weights, before_weights)
    assert torch.all(trainer._moment == 0)
    assert torch.all(trainer._variance == 0)
    assert torch.all(trainer._residual == 0)


def test_device_trainer_applies_router_jitter_only_during_training():
    cfg_jitter = ModelConfig(
        precision="fp32", vocab_size=260, hidden_dim=16, num_layers=1,
        num_heads=2, num_kv_heads=1, max_seq_len=8, dense_intermediate_dim=24,
        moe=MoEConfig(
            num_experts=4, num_experts_per_tok=2, num_shared_experts=1,
            expert_hidden_dim=16, router_jitter_noise=0.4,
        ),
    )
    cfg_clean = replace(cfg_jitter, moe=replace(cfg_jitter.moe, router_jitter_noise=0.0))

    trainer_jitter = FP32DeviceTrainer(FP64MoETransformer(cfg_jitter), lr=0.001, device="cpu")
    trainer_clean = FP32DeviceTrainer(FP64MoETransformer(cfg_clean), lr=0.001, device="cpu")
    inputs = np.array([[2, 4, 7, 9]], dtype=np.int64)
    targets = np.array([[4, 7, 9, 3]], dtype=np.int64)

    # Validation loss disables router jitter so it stays deterministic and matches clean weights.
    val1 = trainer_jitter.validation_loss(inputs, targets)
    val2 = trainer_jitter.validation_loss(inputs, targets)
    assert val1 == val2 == pytest.approx(trainer_clean.validation_loss(inputs, targets), abs=1e-6)

    torch.manual_seed(123)
    res_jitter = trainer_jitter.step(inputs, targets)
    res_clean = trainer_clean.step(inputs, targets)
    assert np.isfinite(res_jitter.total_loss)
    assert res_jitter.aux_loss != pytest.approx(res_clean.aux_loss, abs=1e-6)


def test_device_trainer_nonbinding_capacity_matches_reference(monkeypatch):
    monkeypatch.setattr(BACKEND, "_force_fallback", True)
    config = ModelConfig(
        precision="fp32", vocab_size=260, hidden_dim=16, num_layers=1,
        num_heads=2, num_kv_heads=1, max_seq_len=8, dense_intermediate_dim=24,
        moe=MoEConfig(
            num_experts=4, num_experts_per_tok=2, num_shared_experts=0,
            expert_hidden_dim=16, capacity_factor=4.0,
        ),
    )
    reference = FP64MoETransformer(config)
    trained = FP64MoETransformer(replace(config))
    optimizer = FP64AdamW(reference.named_parameters(), lr=0.001, weight_decay=0.0)
    trainer = FP32DeviceTrainer(trained, lr=0.001, device="cpu")

    inputs = np.array([[2, 4, 7, 9]], dtype=np.int64)
    targets = np.array([[4, 7, 9, 3]], dtype=np.int64)
    expected = train_step(reference, optimizer, inputs, targets)
    actual = trainer.step(inputs, targets)
    assert actual.total_loss == pytest.approx(expected.total_loss, rel=5e-5, abs=2e-6)
    assert actual.grad_norm == pytest.approx(expected.grad_norm, rel=5e-5, abs=2e-6)


def test_device_trainer_validates_shapes_and_id_bounds():
    config = ModelConfig(
        precision="fp32", vocab_size=32, hidden_dim=16, num_layers=1,
        num_heads=2, num_kv_heads=1, max_seq_len=8, dense_intermediate_dim=24, moe=None,
    )
    trainer = FP32DeviceTrainer(FP64MoETransformer(config), lr=0.001, device="cpu")

    # Mismatched 2D shapes with equal numel must be rejected.
    with pytest.raises(ValueError, match="same shape"):
        trainer.validation_loss([[1, 2, 3, 4]], [[1, 2], [3, 4]])
    with pytest.raises(ValueError, match="Token IDs"):
        trainer.validation_loss([[1, 32]], [[1, 2]])
    with pytest.raises(ValueError, match="Token IDs"):
        trainer.validation_loss([[-1, 2]], [[1, 2]])


def test_device_trainer_exposes_optimizer_hyperparameters_and_preserves_state_on_nan(monkeypatch):
    monkeypatch.setattr(BACKEND, "_force_fallback", True)
    config = ModelConfig(
        precision="fp32", vocab_size=32, hidden_dim=16, num_layers=1,
        num_heads=2, num_kv_heads=1, max_seq_len=8, dense_intermediate_dim=24, moe=None,
    )
    reference = FP64MoETransformer(config)
    trained = FP64MoETransformer(replace(config))
    opt_kwargs = {
        "lr": 0.002,
        "betas": (0.85, 0.99),
        "eps": 1e-8,
        "weight_decay": 0.05,
        "max_grad_norm": 0.5,
        "compensated_update": False,
    }
    optimizer = FP64AdamW(reference.named_parameters(), **opt_kwargs)
    trainer = FP32DeviceTrainer(trained, device="cpu", **opt_kwargs)
    assert trainer._residual is None

    inputs = np.array([[1, 2, 3, 4]], dtype=np.int64)
    targets = np.array([[2, 3, 4, 5]], dtype=np.int64)
    expected = train_step(reference, optimizer, inputs, targets)
    actual = trainer.step(inputs, targets)
    assert actual.step == expected.step == 1
    assert actual.total_loss == pytest.approx(expected.total_loss, rel=5e-5, abs=2e-6)

    # Subsequent non-finite gradient step must leave non-zero moments and weights intact.
    w_before = trainer._weights.clone()
    m_before = trainer._moment.clone()
    v_before = trainer._variance.clone()
    bad_grads = torch.zeros_like(trainer._weights)
    bad_grads[0] = float("nan")
    norm = trainer._update(bad_grads)
    assert torch.isnan(norm)
    assert trainer.step_count == 1
    assert torch.equal(trainer._weights, w_before)
    assert torch.equal(trainer._moment, m_before)
    assert torch.equal(trainer._variance, v_before)


def test_device_trainer_rejects_out_of_range_targets_and_invalid_hyperparams():
    config = ModelConfig(
        precision="fp32", vocab_size=32, hidden_dim=16, num_layers=1,
        num_heads=2, num_kv_heads=1, max_seq_len=8, dense_intermediate_dim=24, moe=None,
    )
    model = FP64MoETransformer(config)
    for kwargs in (
        {"lr": -1e-3},
        {"lr": 1e-3, "betas": (1.0, 0.999)},
        {"lr": 1e-3, "betas": (0.9, -0.1)},
        {"lr": 1e-3, "eps": 0.0},
        {"lr": 1e-3, "weight_decay": -0.1},
        {"lr": 1e-3, "max_grad_norm": -0.5},
    ):
        with pytest.raises(ValueError):
            FP32DeviceTrainer(model, device="cpu", **kwargs)

    trainer = FP32DeviceTrainer(model, lr=0.001, device="cpu")
    # Negative targets remain valid ignore indices, while >= vocab_size must raise ValueError.
    loss = trainer.validation_loss(np.array([[1, 2]]), np.array([[-100, 3]]))
    assert np.isfinite(loss)
    with pytest.raises(ValueError, match="Target token IDs"):
        trainer.validation_loss(np.array([[1, 2]]), np.array([[1, 32]]))
    with pytest.raises(ValueError, match="Target token IDs"):
        trainer.validation_loss(torch.tensor([[1, 2]]), torch.tensor([[1, 32]]))


def test_device_trainer_clamps_variance_overflow_without_clipping():
    config = ModelConfig(
        precision="fp32", vocab_size=32, hidden_dim=16, num_layers=1,
        num_heads=2, num_kv_heads=1, max_seq_len=8, dense_intermediate_dim=24, moe=None,
    )
    trainer = FP32DeviceTrainer(FP64MoETransformer(config), lr=0.001, device="cpu", max_grad_norm=None)
    # Seed variance near float32 max so a finite grad_norm (1e19) overflows addcmul_ and v / bc2.
    trainer._variance.fill_(torch.finfo(torch.float32).max * 0.999)
    big_grads = torch.zeros_like(trainer._weights)
    big_grads[0] = 1e19
    norm = trainer._update(big_grads)
    assert torch.isfinite(norm)
    assert trainer.step_count == 1
    assert torch.all(torch.isfinite(trainer._weights))
    assert torch.all(torch.isfinite(trainer._variance))


def test_device_trainer_overflow_keeps_residual_finite():
    config = ModelConfig(
        precision="fp32", vocab_size=32, hidden_dim=16, num_layers=1,
        num_heads=2, num_kv_heads=1, max_seq_len=8, dense_intermediate_dim=24, moe=None,
    )
    trainer = FP32DeviceTrainer(
        FP64MoETransformer(config), lr=1e38, device="cpu", weight_decay=0.0, max_grad_norm=None
    )
    trainer._weights.fill_(torch.finfo(torch.float32).max * 0.9)
    grads = torch.full_like(trainer._weights, -1.0)
    norm = trainer._update(grads)
    assert torch.isfinite(norm)
    assert trainer.step_count == 1
    assert torch.all(torch.isfinite(trainer._residual))
    assert torch.all(trainer._residual == 0.0)


def test_resolve_torch_devices() -> None:
    assert resolve_torch_devices("cpu") == (torch.device("cpu"),)
    assert resolve_torch_devices("0,1") == (torch.device("cuda:0"), torch.device("cuda:1"))
    assert resolve_torch_devices(["cuda:0", "cuda:2"]) == (torch.device("cuda:0"), torch.device("cuda:2"))
    assert resolve_torch_devices(["cpu", "cpu"]) == (torch.device("cpu"), torch.device("cpu"))
    if not torch.cuda.is_available():
        assert resolve_torch_devices("auto") == (torch.device("cpu"),)
    for bad in ("", "0,", []):
        with pytest.raises(ValueError):
            resolve_torch_devices(bad)
    with pytest.raises(ValueError, match="Duplicate CUDA"):
        resolve_torch_devices("cuda:0,0")


@pytest.mark.parametrize("devices", [
    ["cpu", "cpu"],
    ["cpu", "cpu", "cpu"],
    pytest.param(
        ["cuda:0", "cuda:1"],
        marks=pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >=2 CUDA GPUs"),
    ),
])
@pytest.mark.parametrize("architecture", ["dense", "moe", "capacity"])
def test_multi_device_training_matches_reference(devices, architecture, monkeypatch):
    monkeypatch.setattr(BACKEND, "_force_fallback", True)
    has_capacity = architecture == "capacity"
    config = ModelConfig(
        precision="fp32", vocab_size=260, hidden_dim=32, num_layers=2,
        num_heads=4, num_kv_heads=2, max_seq_len=16, dense_intermediate_dim=48,
        tie_word_embeddings=architecture != "dense",
        moe=None if architecture == "dense" else MoEConfig(
            num_experts=4, num_experts_per_tok=2, num_shared_experts=1,
            expert_hidden_dim=48, shared_expert_hidden_dim=32,
            capacity_factor=0.25 if has_capacity else None,
            norm_topk_prob=not has_capacity,
        ),
    )
    reference = FP64MoETransformer(config)
    single_model = FP64MoETransformer(replace(config))
    trained = FP64MoETransformer(replace(config))
    optimizer = FP64AdamW(reference.named_parameters(), lr=0.001, weight_decay=0.01)
    single_ref = FP32DeviceTrainer(single_model, lr=0.001, weight_decay=0.01, device="cpu")
    trainer = FP32DeviceTrainer(trained, lr=0.001, weight_decay=0.01, devices=devices)
    try:
        assert trainer.world_size == len(devices)
        assert len(trainer._replicas) == len(devices)

        # Exercise uneven batch sizes (3 across 2 or 3 devices), ignored tokens, and single-item tail.
        batch3 = np.array([[2, 4, 7, 4, 12], [6, 54, 4, 13, 60], [9, 15, 22, 5, 3]])
        for inputs, labels in (
            (batch3[:, :-1], batch3[:, 1:]),
            (batch3[:, 1:], np.full_like(batch3[:, 1:], -100)),
            (batch3[:1, :-1], batch3[:1, 1:]),
        ):
            expected = train_step(reference, optimizer, inputs, labels)

            # Accumulate exact shard losses/gradients on a single device to mirror DDP MoE semantics.
            ranges = _partition_batch(inputs.shape[0], min(len(devices), inputs.shape[0]))
            total_tokens = inputs.size
            total_valid = max(int((labels >= 0).sum()), 1)
            accum_grads = torch.zeros_like(single_ref._weights)
            s_loss = s_ce = s_aux = s_z = 0.0
            for start, end in ranges:
                ids_s = torch.as_tensor(inputs[start:end], dtype=torch.long)
                tgt_s = torch.as_tensor(labels[start:end], dtype=torch.long)
                ce_sum, _, aux_s, z_s = single_ref._loss_components_on(
                    single_ref._replicas[0], ids_s, tgt_s, training=True
                )
                w = ids_s.numel() / total_tokens
                ce_term = ce_sum / total_valid
                aux_term = aux_s * w
                z_term = z_s * w
                loss_s = ce_term if config.moe is None else (
                    ce_term + config.moe.aux_loss_coef * aux_term + config.moe.router_z_loss_coef * z_term
                )
                loss_s.backward()
                accum_grads.add_(torch.cat([p.grad.reshape(-1) for p in single_ref._parameters.values()]))
                for p in single_ref._parameters.values():
                    p.grad = None
                s_loss += float(loss_s.item())
                s_ce += float(ce_term.item())
                s_aux += float(aux_term.item())
                s_z += float(z_term.item())
            with torch.no_grad():
                s_norm = float(single_ref._update(accum_grads).item())

            actual = trainer.step(inputs, labels)
            assert actual.step == expected.step == single_ref.step_count
            assert actual.total_loss == pytest.approx(s_loss, rel=1e-5, abs=1e-6)
            assert actual.ce_loss == pytest.approx(s_ce, rel=1e-5, abs=1e-6)
            assert actual.aux_loss == pytest.approx(s_aux / config.num_layers, rel=1e-5, abs=1e-6)
            assert actual.z_loss == pytest.approx(s_z / config.num_layers, rel=1e-5, abs=1e-6)
            assert actual.grad_norm == pytest.approx(s_norm, rel=1e-5, abs=1e-6)
            assert torch.allclose(trainer._weights.cpu(), single_ref._weights.cpu(), rtol=1e-5, atol=1e-6)

            if architecture == "dense":
                for key in ("total_loss", "ce_loss", "aux_loss", "z_loss", "grad_norm"):
                    assert getattr(actual, key) == pytest.approx(getattr(expected, key), rel=5e-5, abs=2e-6)
            elif architecture == "moe" and actual.step == 1:
                # On step 1 (identical initial weights), CE and z-loss match the global batch exactly.
                assert actual.ce_loss == pytest.approx(expected.ce_loss, rel=5e-5, abs=2e-6)
                assert actual.z_loss == pytest.approx(expected.z_loss, rel=5e-5, abs=2e-6)

            for replica in trainer._replicas[1:]:
                assert torch.equal(replica.weights.cpu(), trainer._weights.cpu())

        # Validation loss shards across devices for multi-item batches and agrees with reference.
        val_in, val_tgt = batch3[:, :-1], batch3[:, 1:]
        trainer.copy_weights_to_host()
        if not has_capacity:
            logits = trained.forward(val_in).logits
            expected_ce, _ = cross_entropy_loss(logits.reshape(-1, config.vocab_size), val_tgt)
            assert trainer.validation_loss(val_in, val_tgt) == pytest.approx(expected_ce, abs=2e-6)
        else:
            # Capacity dropping is shard-local; verify multi-device validation matches shard-summed single-device eval.
            ranges = _partition_batch(val_in.shape[0], min(len(devices), val_in.shape[0]))
            ce_sum_total = 0.0
            valid_total = 0
            for start, end in ranges:
                ce_s, valid_s, _, _ = single_ref._loss_components_on(
                    single_ref._replicas[0],
                    torch.as_tensor(val_in[start:end], dtype=torch.long),
                    torch.as_tensor(val_tgt[start:end], dtype=torch.long),
                    training=False,
                )
                ce_sum_total += float(ce_s.item())
                valid_total += int(valid_s.item())
            assert trainer.validation_loss(val_in, val_tgt) == pytest.approx(ce_sum_total / valid_total, abs=2e-6)
    finally:
        trainer.close()


def test_distributed_flag_validation_and_gloo_parity(monkeypatch, tmp_path):
    import torch.distributed as dist
    import torch.multiprocessing as mp

    config = ModelConfig(
        precision="fp32", vocab_size=64, hidden_dim=16, num_layers=1,
        num_heads=2, num_kv_heads=1, max_seq_len=8, dense_intermediate_dim=24, moe=None,
    )
    model = FP64MoETransformer(config)
    with pytest.raises(RuntimeError, match="distributed=True requires"):
        FP32DeviceTrainer(model, lr=0.001, device="cpu", distributed=True)
    with pytest.raises(ValueError, match="Cannot combine"):
        FP32DeviceTrainer(model, lr=0.001, devices=["cpu", "cpu"], distributed=True)

    # Single-process reference on global batch of size 4.
    monkeypatch.setattr(BACKEND, "_force_fallback", True)
    ref_model = FP64MoETransformer(replace(config))
    ref_trainer = FP32DeviceTrainer(ref_model, lr=0.002, device="cpu", weight_decay=0.0)
    full_in = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]], dtype=np.int64)
    full_tgt = np.array([[2, 3, 4, 5], [6, -100, 8, 9], [10, 11, 12, 13], [14, 15, 16, 17]], dtype=np.int64)
    expected = ref_trainer.step(full_in, full_tgt)
    expected_val = ref_trainer.validation_loss(full_in, full_tgt)
    ref_weights = ref_trainer._weights.detach().clone()

    # Exercise real 2-rank torch.distributed gloo reduction using a file-based store.
    init_file = str(tmp_path / "dist_init")
    out_file = tmp_path / "rank_results.pt"
    ctx = mp.get_context("spawn")
    ctx.Process  # ensure spawn context works
    mp.spawn(
        _run_distributed_worker,
        args=(2, init_file, config.to_dict(), full_in, full_tgt, str(out_file)),
        nprocs=2,
        join=True,
    )
    rank_results = torch.load(out_file, weights_only=False)
    for rank_res in rank_results:
        assert rank_res["total_loss"] == pytest.approx(expected.total_loss, rel=1e-5, abs=1e-6)
        assert rank_res["ce_loss"] == pytest.approx(expected.ce_loss, rel=1e-5, abs=1e-6)
        assert rank_res["grad_norm"] == pytest.approx(expected.grad_norm, rel=1e-5, abs=1e-6)
        assert rank_res["val_loss"] == pytest.approx(expected_val, rel=1e-5, abs=1e-6)
        assert torch.allclose(rank_res["weights"], ref_weights, rtol=1e-5, atol=1e-6)


def _run_distributed_worker(
    rank: int,
    world_size: int,
    init_file: str,
    config_dict: dict,
    full_in: np.ndarray,
    full_tgt: np.ndarray,
    out_file: str,
) -> None:
    import torch.distributed as dist

    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        cfg = ModelConfig.from_dict(config_dict)
        trainer = FP32DeviceTrainer(FP64MoETransformer(cfg), lr=0.002, device="cpu", weight_decay=0.0)
        assert trainer.distributed is True
        assert trainer.world_size == world_size
        # Give rank 0 rows 0..1 and rank 1 rows 2..3.
        s, e = rank * 2, (rank + 1) * 2
        res = trainer.step(full_in[s:e], full_tgt[s:e])
        val = trainer.validation_loss(full_in[s:e], full_tgt[s:e])
        payload = {
            "total_loss": res.total_loss,
            "ce_loss": res.ce_loss,
            "grad_norm": res.grad_norm,
            "val_loss": val,
            "weights": trainer._weights.detach().cpu(),
        }
        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, payload)
        if rank == 0:
            torch.save(gathered, out_file)
    finally:
        dist.destroy_process_group()
