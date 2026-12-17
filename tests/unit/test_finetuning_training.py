"""
Unit tests for fine-tuning training utilities.

Tests the training module functions including collate, loss computation,
modality configuration, and utility functions.
"""

import pytest
import torch
from torch import Tensor

from alphagenome_pytorch.extensions.finetuning.training import (
    create_lr_scheduler,
    compute_finetuning_loss,
    collate_genomic,
    MODALITY_CONFIGS,
    ModalityConfig,
)

@pytest.mark.unit
class TestCollateGenomic:
    """Tests for collate_genomic function."""

    def test_collate_rnaseq_format(self):
        """Test collate with RNA-seq dict format."""
        # Simulate RNA-seq dataset output: (seq, {res: targets})
        batch = [
            (torch.randn(256, 4), {128: torch.randn(256, 3)}),
            (torch.randn(256, 4), {128: torch.randn(256, 3)}),
        ]

        sequences, targets_dict = collate_genomic(batch)

        assert sequences.shape == (2, 256, 4)
        assert 128 in targets_dict
        assert targets_dict[128].shape == (2, 256, 3)

    def test_collate_atac_format(self):
        """Test collate with ATAC tensor format."""
        # Simulate ATAC dataset output: (seq, {res: targets})
        batch = [
            (torch.randn(256, 4), {128: torch.randn(256, 5)}),
            (torch.randn(256, 4), {128: torch.randn(256, 5)}),
        ]

        sequences, targets_dict = collate_genomic(batch)

        assert sequences.shape == (2, 256, 4)
        assert 128 in targets_dict
        assert targets_dict[128].shape == (2, 256, 5)


@pytest.mark.unit
class TestCreateLrScheduler:
    """Tests for learning rate scheduler creation."""

    def test_scheduler_warmup(self):
        """Test scheduler produces warmup behavior."""
        model = torch.nn.Linear(10, 10)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        scheduler = create_lr_scheduler(optimizer, warmup_steps=100, total_steps=1000)

        # At step 0, LR should be 0
        assert scheduler.get_last_lr()[0] == 0.0

        # Step through warmup
        for _ in range(50):
            scheduler.step()

        # At step 50 (halfway through warmup), LR should be ~0.5
        assert 0.4e-3 < scheduler.get_last_lr()[0] < 0.6e-3

    def test_scheduler_decay(self):
        """Test scheduler produces cosine decay after warmup."""
        model = torch.nn.Linear(10, 10)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        scheduler = create_lr_scheduler(optimizer, warmup_steps=100, total_steps=1000)

        # Complete warmup
        for _ in range(100):
            scheduler.step()

        # At end of warmup, LR should be ~1.0
        lr_at_warmup_end = scheduler.get_last_lr()[0]
        assert 0.9e-3 < lr_at_warmup_end < 1.1e-3

        # Continue stepping
        for _ in range(450):  # step 100-550
            scheduler.step()

        # At halfway through decay, LR should be ~0.5
        lr_at_mid = scheduler.get_last_lr()[0]
        assert 0.4e-3 < lr_at_mid < 0.6e-3

    def test_plateau_warmup_then_hold(self):
        """Plateau schedule warms up per-step, then holds at base LR (no per-step decay)."""
        model = torch.nn.Linear(10, 10)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scheduler = create_lr_scheduler(
            optimizer, warmup_steps=100, total_steps=1000, schedule="plateau"
        )

        assert scheduler.get_last_lr()[0] == 0.0            # step 0
        for _ in range(50):
            scheduler.step()
        assert 0.4e-3 < scheduler.get_last_lr()[0] < 0.6e-3  # mid-warmup
        for _ in range(50):
            scheduler.step()
        assert 0.9e-3 < scheduler.get_last_lr()[0] < 1.1e-3  # end of warmup -> base
        for _ in range(500):                                 # plateau does NOT decay per step
            scheduler.step()
        assert scheduler.get_last_lr()[0] == pytest.approx(1e-3, rel=1e-6)

    def test_plateau_reduces_on_stalled_val(self):
        """step_metric halves the LR after `patience` epochs without improvement."""
        model = torch.nn.Linear(10, 10)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scheduler = create_lr_scheduler(
            optimizer, warmup_steps=0, total_steps=0, schedule="plateau",
            plateau_factor=0.5, plateau_patience=2,
        )

        # Improving val loss: LR stays at base.
        for val in (1.0, 0.9, 0.8):
            scheduler.step_metric(val)
        assert scheduler.get_last_lr()[0] == pytest.approx(1e-3, rel=1e-6)

        # Stalled val loss for > patience epochs: LR halves.
        for val in (0.8, 0.8, 0.8):
            scheduler.step_metric(val)
        assert scheduler.get_last_lr()[0] == pytest.approx(0.5e-3, rel=1e-3)

    def test_plateau_state_dict_roundtrips(self):
        """state_dict / load_state_dict restore step count and plateau state (for resume)."""
        model = torch.nn.Linear(10, 10)
        opt1 = torch.optim.AdamW(model.parameters(), lr=1e-3)
        s1 = create_lr_scheduler(opt1, warmup_steps=10, total_steps=0, schedule="plateau")
        for _ in range(10):
            s1.step()
        s1.step_metric(1.0)
        state = s1.state_dict()

        opt2 = torch.optim.AdamW(model.parameters(), lr=1e-3)
        s2 = create_lr_scheduler(opt2, warmup_steps=10, total_steps=0, schedule="plateau")
        s2.load_state_dict(state)
        assert s2.state_dict()["step"] == state["step"]


@pytest.mark.unit
class TestComputeFinetuningLoss:
    """Tests for compute_finetuning_loss function."""

    def test_loss_single_resolution(self):
        """Test loss computation with single resolution (NLC format)."""
        # NLC format: (B, S, C) = (2, 5, 256) where S=5 seq positions, C=256 tracks
        predictions = {128: torch.randn(2, 5, 256).abs()}
        targets = {128: torch.randn(2, 5, 256).abs()}
        resolution_weights = {128: 1.0}
        device = torch.device("cpu")

        loss, loss_dict = compute_finetuning_loss(
            predictions=predictions,
            targets=targets,
            resolution_weights=resolution_weights,
            positional_weight=5.0,
            device=device,
            channels_last=True,
        )

        assert loss.ndim == 0  # Scalar
        assert "loss" in loss_dict
        assert "loss_128bp" in loss_dict

    def test_loss_dual_resolution(self):
        """Test loss computation with dual resolution (NLC format)."""
        predictions = {
            1: torch.randn(2, 3, 256).abs(),
            128: torch.randn(2, 3, 256).abs(),
        }
        targets = {
            1: torch.randn(2, 3, 256).abs(),
            128: torch.randn(2, 3, 256).abs(),
        }
        resolution_weights = {1: 1.0, 128: 1.0}
        device = torch.device("cpu")

        loss, loss_dict = compute_finetuning_loss(
            predictions=predictions,
            targets=targets,
            resolution_weights=resolution_weights,
            positional_weight=5.0,
            device=device,
            channels_last=True,
        )

        assert loss.ndim == 0  # Scalar
        assert "loss" in loss_dict
        assert "loss_1bp" in loss_dict
        assert "loss_128bp" in loss_dict

    def test_loss_ncl_format(self):
        """Test loss computation with NCL format (B, C, S)."""
        # NCL format: (B, C, S) = (2, 256, 5)
        predictions = {128: torch.randn(2, 256, 5).abs()}
        targets = {128: torch.randn(2, 256, 5).abs()}
        resolution_weights = {128: 1.0}
        device = torch.device("cpu")

        loss, loss_dict = compute_finetuning_loss(
            predictions=predictions,
            targets=targets,
            resolution_weights=resolution_weights,
            positional_weight=5.0,
            device=device,
            channels_last=False,
        )

        assert loss.ndim == 0  # Scalar
        assert "loss" in loss_dict
        assert "loss_128bp" in loss_dict

        # Verify it gives same result as transposed NLC
        predictions_nlc = {128: predictions[128].transpose(1, 2)}
        targets_nlc = {128: targets[128].transpose(1, 2)}
        loss_nlc, _ = compute_finetuning_loss(
            predictions=predictions_nlc,
            targets=targets_nlc,
            resolution_weights=resolution_weights,
            positional_weight=5.0,
            device=device,
            channels_last=True,
        )
        assert torch.isclose(loss, loss_nlc)

    def test_loss_weighted_resolutions(self):
        """Test loss computation respects resolution weights."""
        # NLC format: (B, S, C)
        predictions = {
            1: torch.randn(2, 3, 256).abs(),
            128: torch.randn(2, 3, 256).abs(),
        }
        targets = {
            1: torch.randn(2, 3, 256).abs(),
            128: torch.randn(2, 3, 256).abs(),
        }
        device = torch.device("cpu")

        # Equal weights
        loss_equal, _ = compute_finetuning_loss(
            predictions=predictions,
            targets=targets,
            resolution_weights={1: 1.0, 128: 1.0},
            positional_weight=5.0,
            device=device,
        )

        # Zero weight on 1bp
        loss_128_only, loss_dict = compute_finetuning_loss(
            predictions=predictions,
            targets=targets,
            resolution_weights={1: 0.0, 128: 1.0},
            positional_weight=5.0,
            device=device,
        )

        # They should differ (unless by chance 1bp loss is 0)
        # At minimum, the 128-only should be >= just the 128bp component
        assert loss_128_only.item() == pytest.approx(
            loss_dict["loss_128bp"].item(), rel=1e-5
        )

    def test_loss_rejects_missing_resolutions(self):
        tracks = {128: torch.rand(2, 3, 256)}
        with pytest.raises(KeyError, match="1"):
            compute_finetuning_loss(
                tracks, tracks, {1: 1.0, 128: 1.0}, 5.0, torch.device("cpu")
            )

    def test_dynamic_multinomial_resolution(self):
        """Test that multinomial_resolution is computed dynamically from seq_len."""
        # NLC format: (B, S, C)
        predictions_256 = {128: torch.randn(2, 256, 3).abs()}
        targets_256 = {128: torch.randn(2, 256, 3).abs()}

        predictions_64 = {128: torch.randn(2, 64, 3).abs()}
        targets_64 = {128: torch.randn(2, 64, 3).abs()}

        device = torch.device("cpu")

        # Both should work without errors (different multinomial_resolution internally)
        loss_256, _ = compute_finetuning_loss(
            predictions=predictions_256,
            targets=targets_256,
            resolution_weights={128: 1.0},
            positional_weight=5.0,
            device=device,
        )

        loss_64, _ = compute_finetuning_loss(
            predictions=predictions_64,
            targets=targets_64,
            resolution_weights={128: 1.0},
            positional_weight=5.0,
            device=device,
        )

        assert loss_256.ndim == 0
        assert loss_64.ndim == 0


@pytest.mark.unit
class TestModalityConfigs:
    """Tests for MODALITY_CONFIGS registry."""

    def test_all_modalities_present(self):
        """Test all expected modalities are defined."""
        expected = {
            'rna_seq', 'atac', 'dnase', 'procap', 'cage', 'chip_tf', 'chip_histone',
            'splice', 'splice_junction',
        }
        assert set(MODALITY_CONFIGS.keys()) == expected

    def test_all_configs_are_modality_config(self):
        """Test all configs are ModalityConfig instances."""
        for name, config in MODALITY_CONFIGS.items():
            assert isinstance(config, ModalityConfig), f"{name} is not ModalityConfig"

    def test_chip_modalities_128bp_only(self):
        """Test ChIP modalities only support 128bp resolution."""
        assert MODALITY_CONFIGS['chip_tf'].resolutions == (128,)
        assert MODALITY_CONFIGS['chip_histone'].resolutions == (128,)
        assert MODALITY_CONFIGS['chip_tf'].default_resolution_weights == {128: 1.0}
        assert MODALITY_CONFIGS['chip_histone'].default_resolution_weights == {128: 1.0}

    def test_dual_resolution_modalities(self):
        """Test modalities that support both 1bp and 128bp."""
        dual_res_types = ['rna_seq', 'atac', 'dnase', 'procap', 'cage']
        for mod_name in dual_res_types:
            config = MODALITY_CONFIGS[mod_name]
            assert config.resolutions == (1, 128), f"{mod_name} should have dual resolution"
            assert 1 in config.default_resolution_weights
            assert 128 in config.default_resolution_weights

    def test_all_modalities_have_embedding_dim(self):
        """Test all modalities have embedding_dim set."""
        for name, config in MODALITY_CONFIGS.items():
            assert config.embedding_dim == 3072, f"{name} should have embedding_dim=3072"

    def test_modality_config_name_matches_key(self):
        """Test that config.name matches the dict key."""
        for key, config in MODALITY_CONFIGS.items():
            assert config.name == key, f"Config name '{config.name}' doesn't match key '{key}'"


@pytest.mark.unit
def test_epoch_helpers_use_model_space_and_both_heads():
    from alphagenome_pytorch.extensions.finetuning.training import train_epoch, validate
    from alphagenome_pytorch.heads import GenomeTracksHead
    from alphagenome_pytorch.training import AlphaGenomeLoss

    class Trunk(torch.nn.Module):
        def forward(self, x, organism_idx, **kwargs):
            return {"embeddings_1bp": x, "embeddings_128bp": x[:, :, ::128]}

    model = Trunk()
    head = GenomeTracksHead(2, 1, num_organisms=1, track_means=torch.tensor([[0.25]]))
    model.heads = torch.nn.ModuleDict({"atac": head})
    x = torch.rand(1, 2, 512)
    counts = torch.rand(1, 512, 1)
    batch = [(x, {1: counts, 128: counts.view(1, 4, 128, 1).sum(2)})]
    org = torch.tensor([0])
    preds = head({1: x, 128: x[:, :, ::128]}, org, return_scaled=True)
    criterion = AlphaGenomeLoss(model, heads=["atac"], num_segments=2)
    expected = criterion({"atac": preds}, {"atac": counts}, org)["loss"].item()
    # Keep parameters fixed, but verify that each projection gets a gradient.
    grads = {}
    for res, layer in head.convs.items():
        def save_gradient(grad, key=res):
            grads[key] = grad.detach().abs().sum()
        next(layer.parameters()).register_hook(save_gradient)
    optimizer = torch.optim.SGD(head.parameters(), lr=0.)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
    options = dict(device=torch.device("cpu"), resolution_weights={1: 1., 128: 1.},
                   positional_weight=5., num_segments=2)
    training = train_epoch(model, head, batch, optimizer, scheduler, epoch=1, log_every=1, **options)
    validation = validate(model, head, batch, **options)
    assert set(grads) == {"1", "128"}
    assert all(value > 0 for value in grads.values())
    assert training == pytest.approx(expected)
    assert validation == pytest.approx(expected)


@pytest.mark.unit
def test_epoch_helpers_resolution_subset_and_mismatch():
    from alphagenome_pytorch.extensions.finetuning.training import train_epoch, validate
    from alphagenome_pytorch.heads import GenomeTracksHead

    class Trunk(torch.nn.Module):
        def forward(self, x, organism_idx, **kwargs):
            return {"embeddings_1bp": x, "embeddings_128bp": x[:, :, ::128]}

    model = Trunk()
    head = GenomeTracksHead(2, 1, resolutions=[128], num_organisms=1, track_means=torch.tensor([[0.25]]))
    x = torch.rand(1, 2, 512)
    batch = [(x, {128: torch.rand(1, 4, 1)})]
    opt = torch.optim.SGD(head.parameters(), lr=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)

    # Selecting resolutions=(128,) with default {1: 1.0, 128: 1.0} weights works cleanly.
    t_loss = train_epoch(
        model, head, batch, opt, sched,
        device=torch.device("cpu"),
        resolution_weights=MODALITY_CONFIGS["atac"].default_resolution_weights,
        positional_weight=5.0, epoch=1, log_every=1,
        resolutions=(128,), count_weight=2.0,
    )
    v_loss = validate(
        model, head, batch,
        device=torch.device("cpu"),
        resolution_weights=MODALITY_CONFIGS["atac"].default_resolution_weights,
        positional_weight=5.0,
        resolutions=(128,), count_weight=2.0,
    )
    assert t_loss == pytest.approx(v_loss)

    # Requesting a resolution not present in resolution_weights raises upfront.
    with pytest.raises(ValueError, match="Missing resolution_weights"):
        train_epoch(
            model, head, batch, opt, sched,
            device=torch.device("cpu"),
            resolution_weights={128: 1.0},
            positional_weight=5.0, epoch=1, log_every=1,
            resolutions=(1, 128),
        )


@pytest.mark.unit
def test_target_scaling_small_and_padded_means():
    from alphagenome_pytorch.heads import targets_scaling

    means = torch.tensor([[1e-9, 0.]])
    counts = means[:, None, :]
    scaled = targets_scaling(counts, means, resolution=1, apply_squashing=False)
    torch.testing.assert_close(scaled, torch.tensor([[[1., 0.]]]))


@pytest.mark.unit
def test_resolve_sp_num_segments():
    from alphagenome_pytorch.extensions.finetuning.training import _resolve_sp_num_segments

    assert _resolve_sp_num_segments(None, world_size=4) is None
    assert _resolve_sp_num_segments(8, world_size=1) == 8
    assert _resolve_sp_num_segments(8, world_size=2) == 4
    assert _resolve_sp_num_segments(8, world_size=8) == 1

    for bad in (1, 3, 6):
        with pytest.raises(ValueError, match="divisible by sequence-parallel"):
            _resolve_sp_num_segments(bad, world_size=4)
    for non_pos in (0, -2, True):
        with pytest.raises(ValueError, match="positive"):
            _resolve_sp_num_segments(non_pos, world_size=2)


@pytest.mark.unit
def test_sequence_parallel_num_segments_matches_single_gpu(monkeypatch):
    """Explicit num_segments under SP is global: 2-GPU SP matches 1-GPU loss & grads."""
    import torch.distributed as dist
    from alphagenome_pytorch.extensions.finetuning.training import train_epoch_multihead
    from alphagenome_pytorch.heads import GenomeTracksHead

    torch.manual_seed(0)
    seq_len = 4096  # divisible by world_size * 128 * 16 = 4096 (no SP padding)
    x = torch.rand(1, seq_len, 2)
    counts_1 = torch.rand(1, seq_len, 2) + 0.1
    counts_128 = counts_1.view(1, seq_len // 128, 128, 2).sum(dim=2)
    batch = [(x, {"atac": {1: counts_1, 128: counts_128}})]

    class Trunk(torch.nn.Module):
        def forward(self, seq, organism_idx, **kwargs):
            ncl = seq.transpose(1, 2)
            return {"embeddings_1bp": ncl, "embeddings_128bp": ncl[:, :, ::128]}

    class FakeSP:
        def __init__(self, rank: int, world_size: int):
            self.rank = rank
            self.world_size = world_size

        def forward(self, model, sequence, organism_index, resolutions, original_length=None):
            ncl = sequence.transpose(1, 2)
            local_1 = ncl.shape[-1] // self.world_size
            local_128 = (ncl.shape[-1] // 128) // self.world_size
            s1 = self.rank * local_1
            s128 = self.rank * local_128
            emb_1 = ncl[:, :, s1:s1 + local_1]
            emb_128 = ncl[:, :, ::128][:, :, s128:s128 + local_128]
            return emb_1, emb_128, None, (1 in resolutions)

    def run_once(*, sp=None, rank=0, world_size=1, num_segments=8):
        torch.manual_seed(7)
        model = Trunk()
        head = GenomeTracksHead(2, 2, num_organisms=1, track_means=torch.tensor([[0.25, 0.75]]))
        grads = {}
        for name, param in head.named_parameters():
            def _save(g, key=name):
                grads[key] = g.detach().clone()
            param.register_hook(_save)
        opt = torch.optim.SGD(head.parameters(), lr=0.0)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
        loss, _ = train_epoch_multihead(
            model=model,
            heads={"atac": head},
            train_loader=batch,
            optimizer=opt,
            scheduler=sched,
            device=torch.device("cpu"),
            modality_weights={"atac": 1.0},
            resolution_weights={"atac": {1: 1.0, 128: 1.0}},
            positional_weight=5.0,
            count_weight=1.0,
            epoch=1,
            log_every=10,
            use_amp=False,
            frozen_backbone=True,
            num_segments=num_segments,
            rank=rank,
            world_size=world_size,
            max_grad_norm=0.0,
            sequence_parallel=sp,
        )
        return loss, grads

    ref_loss, ref_grads = run_once(sp=None, rank=0, world_size=1, num_segments=8)

    monkeypatch.setattr(dist, "all_reduce", lambda tensor, op=None, group=None: None)
    # With no-op all_reduce, reduce_tensor divides each rank's loss by world_size,
    # so summing across ranks recovers the exact distributed average loss.
    sp_loss_0, sp_grads_0 = run_once(sp=FakeSP(0, 2), rank=0, world_size=2, num_segments=8)
    sp_loss_1, sp_grads_1 = run_once(sp=FakeSP(1, 2), rank=1, world_size=2, num_segments=8)

    assert (sp_loss_0 + sp_loss_1) == pytest.approx(ref_loss, rel=1e-5)
    for name, ref_g in ref_grads.items():
        torch.testing.assert_close(sp_grads_0[name] + sp_grads_1[name], ref_g, rtol=1e-5, atol=1e-6)

    # Non-divisible global num_segments under SP fails fast.
    with pytest.raises(ValueError, match="divisible by sequence-parallel"):
        run_once(sp=FakeSP(0, 2), rank=0, world_size=2, num_segments=3)
