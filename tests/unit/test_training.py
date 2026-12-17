"""
Unit tests for AlphaGenome training utilities.

Tests training config, loss, optimizer, scheduler, and metrics.
"""

import pytest
import torch
import torch.nn as nn

from alphagenome_pytorch.training import (
    AlphaGenomeTrainingConfig,
    AlphaGenomeLoss,
    create_optimizer,
    create_scheduler,
)
from alphagenome_pytorch.metrics import (
    pearson_r,
    spearman_r,
    AlphaGenomeMetrics,
)


@pytest.mark.unit
class TestAlphaGenomeTrainingConfig:
    """Tests for AlphaGenomeTrainingConfig."""
    
    def test_default_values(self):
        """Test default config matches paper parameters."""
        config = AlphaGenomeTrainingConfig()
        
        assert config.learning_rate == 0.004
        assert config.weight_decay == 0.4
        assert config.warmup_steps == 5000
        assert config.total_steps == 15000
        assert config.batch_size == 64
        assert config.betas == (0.9, 0.999)
        assert config.eps == 1e-8
    
    def test_custom_values(self):
        """Test custom config values."""
        config = AlphaGenomeTrainingConfig(
            learning_rate=0.001,
            warmup_steps=1000,
        )
        
        assert config.learning_rate == 0.001
        assert config.warmup_steps == 1000


@pytest.mark.unit
class TestAlphaGenomeLoss:
    """Tests for AlphaGenomeLoss."""
    
    def test_initialization(self):
        """Test loss module initializes correctly."""
        loss_fn = AlphaGenomeLoss()

        # 8 count/contact heads + 3 splice heads = 11
        assert len(loss_fn.heads) == 11
        assert 'atac' in loss_fn.heads
        assert 'contact_maps' in loss_fn.heads
        assert 'splice_sites' in loss_fn.heads
        assert 'splice_site_usage' in loss_fn.heads
        assert 'splice_junctions' in loss_fn.heads
    
    def test_custom_heads(self):
        """Test loss with subset of heads."""
        loss_fn = AlphaGenomeLoss(heads=['atac', 'dnase'])
        
        assert len(loss_fn.heads) == 2
        assert 'atac' in loss_fn.heads
        assert 'contact_maps' not in loss_fn.heads
    
    def test_forward_basic(self):
        """Test forward pass computes loss."""
        loss_fn = AlphaGenomeLoss(heads=['atac'], multinomial_resolution=2)

        # Create simple outputs/targets in NLC format (batch=1, seq=4, channels=3)
        outputs = {'atac': torch.rand(1, 4, 3) + 0.1}
        targets = {'atac': torch.rand(1, 4, 3) + 0.1}
        masks = {'atac': torch.ones(1, 1, 3, dtype=torch.bool)}  # (B, 1, C) for NLC
        organism_index = torch.tensor([0])  # Human organism

        result = loss_fn(outputs, targets, organism_index, masks)

        assert 'loss' in result
        assert 'atac_loss' in result
        assert torch.isfinite(result['loss'])
        assert result['loss'].item() >= 0

    def test_forward_multiple_heads(self):
        """Test forward with multiple heads."""
        loss_fn = AlphaGenomeLoss(
            heads=['atac', 'dnase'],
            multinomial_resolution=2,
        )

        # NLC format: (B, S, C) = (1, 4, 3)
        outputs = {
            'atac': torch.rand(1, 4, 3) + 0.1,
            'dnase': torch.rand(1, 4, 3) + 0.1,
        }
        targets = {
            'atac': torch.rand(1, 4, 3) + 0.1,
            'dnase': torch.rand(1, 4, 3) + 0.1,
        }
        organism_index = torch.tensor([0])  # Human organism

        result = loss_fn(outputs, targets, organism_index)

        assert 'loss' in result
        assert 'atac_loss' in result
        assert 'dnase_loss' in result

    @pytest.mark.parametrize("channels_last", [True, False])
    def test_dual_resolution_sums_both_heads_and_pools_raw_targets(self, channels_last):
        """AlphaGenomeLoss sums 1bp + 128bp losses and pools raw 1bp counts before scaling."""
        from alphagenome_pytorch.heads import GenomeTracksHead
        from alphagenome_pytorch.losses import multinomial_loss

        torch.manual_seed(0)
        means = torch.tensor([[0.25, 0.75]])
        head = GenomeTracksHead(4, 2, num_organisms=1, track_means=means, apply_squashing=True)
        model = nn.Module()
        model.heads = nn.ModuleDict({"rna_seq": head})

        raw = torch.rand(1, 2048, 2) + 0.1
        fine = (torch.rand(1, 2048, 2) + 0.1)
        coarse = (torch.rand(1, 16, 2) + 0.1)

        def fmt(t):
            return t if channels_last else t.transpose(1, 2).contiguous()

        fine_in = fmt(fine).requires_grad_(True)
        coarse_in = fmt(coarse).requires_grad_(True)
        org = torch.tensor([0])

        criterion = AlphaGenomeLoss(model=model, heads=["rna_seq"])
        out = criterion(
            {"rna_seq": {1: fine_in, 128: coarse_in}},
            {"rna_seq": fmt(raw)},
            org,
        )
        out["loss"].backward()

        assert fine_in.grad is not None and fine_in.grad.abs().sum() > 0
        assert coarse_in.grad is not None and coarse_in.grad.abs().sum() > 0

        # Compare against manual per-resolution multinomial loss in model space.
        mask = torch.ones(1, 1, 2, dtype=torch.bool)
        tgt_1 = head.scale(raw, org, resolution=1, channels_last=True)
        tgt_128 = head.scale(raw.view(1, 16, 128, 2).sum(dim=2), org, resolution=128, channels_last=True)
        expected = (
            multinomial_loss(y_true=tgt_1, y_pred=fine, mask=mask, resolution=1, positional_weight=5.0)["loss"]
            + multinomial_loss(y_true=tgt_128, y_pred=coarse, mask=mask, resolution=128, positional_weight=5.0)["loss"]
        )
        torch.testing.assert_close(out["loss"], expected, rtol=1e-5, atol=1e-6)

    def test_128bp_pooling_accumulates_in_float32(self):
        """1bp->128bp sum pooling must not overflow float16 targets."""
        from alphagenome_pytorch.heads import GenomeTracksHead

        head = GenomeTracksHead(4, 2, num_organisms=1, track_means=torch.tensor([[1.0, 1.0]]))
        model = nn.Module()
        model.heads = nn.ModuleDict({"atac": head})

        # 600 * 128 = 76800 > float16 max (65504); fp16 accumulation would overflow to inf/NaN.
        raw_fp16 = torch.full((1, 2048, 2), 600.0, dtype=torch.float16)
        raw_fp32 = raw_fp16.float()
        preds = {1: torch.full((1, 2048, 2), 1.0), 128: torch.full((1, 16, 2), 1.0)}
        org = torch.tensor([0])

        criterion = AlphaGenomeLoss(model=model, heads=["atac"])
        loss_fp16 = criterion({"atac": preds}, {"atac": raw_fp16}, org)["loss"]
        loss_fp32 = criterion({"atac": preds}, {"atac": raw_fp32}, org)["loss"]
        assert torch.isfinite(loss_fp16)
        torch.testing.assert_close(loss_fp16, loss_fp32, rtol=1e-5, atol=1e-5)

    def test_explicit_multinomial_resolution_handles_dual_resolution(self):
        """Legacy int multinomial_resolution clamps at coarse heads; dict sets per-res."""
        from alphagenome_pytorch.heads import GenomeTracksHead

        head = GenomeTracksHead(4, 2, num_organisms=1)
        model = nn.Module()
        model.heads = nn.ModuleDict({"atac": head})
        preds = {1: torch.rand(1, 2048, 2) + 0.1, 128: torch.rand(1, 16, 2) + 0.1}
        raw = torch.rand(1, 2048, 2) + 0.1
        org = torch.tensor([0])

        # Legacy int 128 > 16 coarse bins -> clamps coarse head to 1 segment instead of crashing.
        loss_int = AlphaGenomeLoss(model=model, heads=["atac"], multinomial_resolution=128)
        res_int = loss_int({"atac": preds}, {"atac": raw}, org)["loss"]
        assert torch.isfinite(res_int)

        # Dict form selects exact per-resolution segment sizes.
        loss_dict = AlphaGenomeLoss(model=model, heads=["atac"], multinomial_resolution={1: 128, 128: 16})
        res_dict = loss_dict({"atac": preds}, {"atac": raw}, org)["loss"]
        torch.testing.assert_close(res_int, res_dict)

        # Non-dividing value strictly smaller than seq_len still raises.
        loss_bad = AlphaGenomeLoss(model=model, heads=["atac"], multinomial_resolution=3)
        with pytest.raises(ValueError, match="divisible"):
            loss_bad({"atac": preds}, {"atac": raw}, org)

    @pytest.mark.parametrize("bad_segments", [0, -1, True])
    def test_init_rejects_invalid_num_segments(self, bad_segments):
        with pytest.raises(ValueError, match="num_segments"):
            AlphaGenomeLoss(num_segments=bad_segments)

    def test_missing_dict_target_or_prediction_raises_value_error(self):
        preds = {1: torch.rand(1, 256, 2) + 0.1, 128: torch.rand(1, 2, 2) + 0.1}
        org = torch.tensor([0])
        criterion = AlphaGenomeLoss(heads=["atac"])

        with pytest.raises(ValueError, match="Missing target"):
            criterion({"atac": preds}, {"atac": {128: torch.rand(1, 2, 2)}}, org)

        with pytest.raises(ValueError, match="Missing prediction"):
            criterion({"atac": {128: preds[128]}}, {"atac": {1: torch.rand(1, 256, 2)}}, org)

    def test_single_track_ncl_with_explicit_mask(self):
        """1-track NCL tensors with (B, 1, 1) mask should not be misclassified as NLC."""
        from alphagenome_pytorch.heads import GenomeTracksHead

        head = GenomeTracksHead(4, 1, num_organisms=1)
        model = nn.Module()
        model.heads = nn.ModuleDict({"atac": head})
        preds = {1: torch.rand(1, 1, 256) + 0.1, 128: torch.rand(1, 1, 2) + 0.1}
        raw = torch.rand(1, 1, 256) + 0.1
        mask = torch.ones(1, 1, 1, dtype=torch.bool)
        criterion = AlphaGenomeLoss(model=model, heads=["atac"])
        res = criterion({"atac": preds}, {"atac": raw}, torch.tensor([0]), masks={"atac": mask})
        assert torch.isfinite(res["loss"])

    def test_dual_resolution_gene_lfc_applies_only_at_1bp(self):
        """Gene LFC term is added once (1bp only) when both 1bp and 128bp heads are present."""
        from alphagenome_pytorch.heads import GenomeTracksHead

        head = GenomeTracksHead(4, 2, num_organisms=1)
        model = nn.Module()
        model.heads = nn.ModuleDict({"rna_seq": head})
        preds = {1: torch.rand(1, 256, 2) + 0.1, 128: torch.rand(1, 2, 2) + 0.1}
        raw = torch.rand(1, 256, 2) + 0.1
        gene_mask = torch.zeros(1, 256, 2, 1, dtype=torch.bool)
        gene_mask[:, 10:50, 0, 0] = True
        org = torch.tensor([0])

        loss_base = AlphaGenomeLoss(model=model, heads=["rna_seq"])
        loss_gene = AlphaGenomeLoss(
            model=model, heads=["rna_seq"],
            gene_loss_weights={"rna_seq": 0.1},
            track_strands={"rna_seq": "+-"},
        )
        base_val = loss_base({"rna_seq": preds}, {"rna_seq": raw}, org)["loss"]
        with_gene = loss_gene({"rna_seq": preds}, {"rna_seq": raw}, org, gene_mask=gene_mask)["loss"]

        # Compare delta against 1bp-only gene LFC delta.
        base_1 = loss_base({"rna_seq": {1: preds[1]}}, {"rna_seq": {1: raw}}, org)["loss"]
        gene_1 = loss_gene({"rna_seq": {1: preds[1]}}, {"rna_seq": {1: raw}}, org, gene_mask=gene_mask)["loss"]
        torch.testing.assert_close(with_gene - base_val, gene_1 - base_1, rtol=1e-5, atol=1e-6)


@pytest.mark.unit
class TestSpliceLoss:
    """Tests for the splice-head loss branches in `_compute_head_loss`.

    Splice heads emit dicts with string keys ({'logits', ...} /
    {'pred_counts', ...}) rather than the tensor / {int: tensor} layout the
    count heads use. These tests pin that `AlphaGenomeLoss` consumes those
    dicts (regression for the crash where `output.shape` was called on a dict)
    and mirrors the upstream JAX loss math (alphagenome_research heads.py).
    No model is needed: splice branches return before any target scaling.
    """

    def test_splice_sites_runs_on_dict_output(self):
        """splice_sites consumes {'logits': ...} and returns a finite scalar."""
        loss_fn = AlphaGenomeLoss(heads=['splice_sites'])

        # 5 classes: Donor+, Acceptor+, Donor-, Acceptor-, Not-a-site.
        target = torch.zeros(2, 8, 5)
        target[..., 4] = 1.0  # every position labelled "not a splice site"
        target[0, 3] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0])  # one donor+

        outputs = {'splice_sites': {'logits': torch.zeros(2, 8, 5)}}
        result = loss_fn(outputs, {'splice_sites': target}, torch.tensor([0, 0]))

        assert 'splice_sites_loss' in result
        assert torch.isfinite(result['loss'])
        assert result['loss'].item() >= 0

    def test_splice_sites_directional(self):
        """Logits aligned with the one-hot target beat anti-aligned logits."""
        loss_fn = AlphaGenomeLoss(heads=['splice_sites'])
        target = torch.zeros(1, 4, 5)
        target[..., 0] = 1.0  # class 0 everywhere

        good = {'splice_sites': {'logits': (target * 10.0 - 5.0)}}
        bad = {'splice_sites': {'logits': (-target * 10.0)}}
        oi = torch.tensor([0])

        good_loss = loss_fn(good, {'splice_sites': target}, oi)['loss']
        bad_loss = loss_fn(bad, {'splice_sites': target}, oi)['loss']
        assert good_loss < bad_loss

    def test_splice_site_usage_runs_and_directional(self):
        """splice_site_usage consumes {'logits': ...}; aligned logits win."""
        loss_fn = AlphaGenomeLoss(heads=['splice_site_usage'])
        # Usage targets are proportions in [0, 1]; use a 0/1 pattern.
        target = torch.tensor([[[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]])  # (1, 2, 3)

        aligned = (target * 2.0 - 1.0) * 10.0  # +10 where 1, -10 where 0
        good = {'splice_site_usage': {'logits': aligned}}
        bad = {'splice_site_usage': {'logits': -aligned}}
        oi = torch.tensor([0])

        good_res = loss_fn(good, {'splice_site_usage': target}, oi)
        assert torch.isfinite(good_res['loss'])
        assert good_res['loss'].item() >= 0
        bad_loss = loss_fn(bad, {'splice_site_usage': target}, oi)['loss']
        assert good_res['loss'] < bad_loss

    def test_splice_site_usage_respects_passed_mask(self):
        """A mask that excludes every track yields zero loss."""
        loss_fn = AlphaGenomeLoss(heads=['splice_site_usage'])
        target = torch.rand(1, 2, 3)
        outputs = {'splice_site_usage': {'logits': torch.randn(1, 2, 3)}}
        masks = {'splice_site_usage': torch.zeros(1, 2, 3, dtype=torch.bool)}

        result = loss_fn(outputs, {'splice_site_usage': target},
                         torch.tensor([0]), masks)
        # _safe_masked_mean clamps the denominator, so a fully-masked head
        # contributes exactly 0.
        assert result['splice_site_usage_loss'].item() == 0.0

    def test_splice_junctions_runs_on_dict_output(self):
        """splice_junctions consumes {'pred_counts', 'splice_junction_mask'}."""
        loss_fn = AlphaGenomeLoss(heads=['splice_junctions'])

        # Junctions: (B, donors, acceptors, 2 * num_tissues). Keep it small.
        b, p, t2 = 1, 4, 2
        target = torch.rand(b, p, p, t2) * 20.0  # spans the soft-clip threshold
        pred = torch.rand(b, p, p, t2) + 0.1
        mask = torch.zeros(b, p, p, t2, dtype=torch.bool)
        mask[:, :3, :3, :] = True  # a connected block of valid donor/acceptor pairs

        outputs = {'splice_junctions': {
            'pred_counts': pred,
            'splice_junction_mask': mask,
        }}
        result = loss_fn(outputs, {'splice_junctions': target}, torch.tensor([0]))

        assert 'splice_junctions_loss' in result
        assert torch.isfinite(result['loss'])
        assert result['loss'].item() >= 0

    def test_splice_junctions_perfect_prediction_beats_noise(self):
        """Predicting the (soft-clipped) target beats a flat wrong prediction."""
        loss_fn = AlphaGenomeLoss(heads=['splice_junctions'])
        b, p, t2 = 1, 4, 2
        target = torch.rand(b, p, p, t2) * 5.0 + 0.5  # below soft-clip, exact match
        mask = torch.ones(b, p, p, t2, dtype=torch.bool)
        oi = torch.tensor([0])

        good = {'splice_junctions': {
            'pred_counts': target.clone(),
            'splice_junction_mask': mask,
        }}
        bad = {'splice_junctions': {
            'pred_counts': torch.full_like(target, 0.01),
            'splice_junction_mask': mask,
        }}
        good_loss = loss_fn(good, {'splice_junctions': target}, oi)['loss']
        bad_loss = loss_fn(bad, {'splice_junctions': target}, oi)['loss']
        assert good_loss < bad_loss

    def test_all_splice_heads_aggregate(self):
        """All three splice heads run together through forward()."""
        loss_fn = AlphaGenomeLoss(
            heads=['splice_sites', 'splice_site_usage', 'splice_junctions'],
        )
        b, p, t2 = 1, 4, 2
        mask = torch.ones(b, p, p, t2, dtype=torch.bool)
        outputs = {
            'splice_sites': {'logits': torch.randn(1, 8, 5)},
            'splice_site_usage': {'logits': torch.randn(1, 8, 3)},
            'splice_junctions': {
                'pred_counts': torch.rand(b, p, p, t2) + 0.1,
                'splice_junction_mask': mask,
            },
        }
        ss_target = torch.zeros(1, 8, 5)
        ss_target[..., 4] = 1.0
        targets = {
            'splice_sites': ss_target,
            'splice_site_usage': torch.rand(1, 8, 3),
            'splice_junctions': torch.rand(b, p, p, t2) * 20.0,
        }
        result = loss_fn(outputs, targets, torch.tensor([0]))

        for key in ('splice_sites_loss', 'splice_site_usage_loss',
                    'splice_junctions_loss', 'loss'):
            assert key in result
            assert torch.isfinite(result[key])
        expected = (
            result['splice_sites_loss']
            + result['splice_site_usage_loss']
            + 0.2 * result['splice_junctions_loss']
        )
        torch.testing.assert_close(result['loss'], expected)


@pytest.mark.unit
class TestCreateOptimizer:
    """Tests for create_optimizer."""
    
    def test_creates_adamw(self):
        """Test creates AdamW optimizer with correct params."""
        model = nn.Linear(10, 5)
        config = AlphaGenomeTrainingConfig(
            learning_rate=0.001,
            weight_decay=0.1,
        )
        
        optimizer = create_optimizer(model, config)
        
        assert isinstance(optimizer, torch.optim.AdamW)
        assert optimizer.defaults['lr'] == 0.001
        assert optimizer.defaults['weight_decay'] == 0.1
    
    def test_uses_paper_defaults(self):
        """Test uses paper default parameters."""
        model = nn.Linear(10, 5)
        config = AlphaGenomeTrainingConfig()
        
        optimizer = create_optimizer(model, config)
        
        assert optimizer.defaults['lr'] == 0.004
        assert optimizer.defaults['betas'] == (0.9, 0.999)
        assert optimizer.defaults['eps'] == 1e-8
        assert optimizer.defaults['weight_decay'] == 0.4


@pytest.mark.unit
class TestCreateScheduler:
    """Tests for create_scheduler."""
    
    def test_warmup_phase(self):
        """Test linear warmup behavior."""
        model = nn.Linear(10, 5)
        config = AlphaGenomeTrainingConfig(
            learning_rate=0.004,
            warmup_steps=100,
            total_steps=200,
        )
        optimizer = create_optimizer(model, config)
        scheduler = create_scheduler(optimizer, config)
        
        # At step 0
        assert scheduler.get_last_lr()[0] == pytest.approx(0.0, abs=1e-6)
        
        # At step 50 (half warmup)
        for _ in range(50):
            scheduler.step()
        assert scheduler.get_last_lr()[0] == pytest.approx(0.002, rel=0.01)
        
        # At step 100 (end warmup)
        for _ in range(50):
            scheduler.step()
        assert scheduler.get_last_lr()[0] == pytest.approx(0.004, rel=0.01)
    
    def test_cosine_decay(self):
        """Test cosine decay after warmup."""
        model = nn.Linear(10, 5)
        config = AlphaGenomeTrainingConfig(
            learning_rate=0.004,
            warmup_steps=0,  # No warmup
            total_steps=100,
        )
        optimizer = create_optimizer(model, config)
        scheduler = create_scheduler(optimizer, config)
        
        # At step 0 (start of decay)
        assert scheduler.get_last_lr()[0] == pytest.approx(0.004, rel=0.01)
        
        # At step 50 (middle)
        for _ in range(50):
            scheduler.step()
        assert scheduler.get_last_lr()[0] == pytest.approx(0.002, rel=0.1)
        
        # At step 100 (end)
        for _ in range(50):
            scheduler.step()
        assert scheduler.get_last_lr()[0] == pytest.approx(0.0, abs=1e-5)


@pytest.mark.unit
class TestPearsonR:
    """Tests for pearson_r."""
    
    def test_perfect_correlation(self):
        """Test r=1 for identical vectors."""
        x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
        r = pearson_r(x, x)
        assert r.item() == pytest.approx(1.0, rel=1e-5)
    
    def test_negative_correlation(self):
        """Test r=-1 for perfect negative correlation."""
        x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
        y = torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0])
        r = pearson_r(x, y)
        assert r.item() == pytest.approx(-1.0, rel=1e-5)
    
    def test_no_correlation(self):
        """Test r≈0 for uncorrelated random vectors."""
        torch.manual_seed(42)
        x = torch.randn(1000)
        y = torch.randn(1000)
        r = pearson_r(x, y)
        assert abs(r.item()) < 0.1


@pytest.mark.unit
class TestAlphaGenomeMetrics:
    """Tests for AlphaGenomeMetrics."""
    
    def test_computes_pearson_r(self):
        """Test computes Pearson R for each head."""
        metrics = AlphaGenomeMetrics(heads=['atac', 'dnase'])
        
        outputs = {
            'atac': torch.randn(10, 100),
            'dnase': torch.randn(10, 100),
        }
        targets = {
            'atac': outputs['atac'] + 0.1 * torch.randn(10, 100),  # High correlation
            'dnase': torch.randn(10, 100),  # Low correlation
        }
        
        result = metrics(outputs, targets)
        
        assert 'atac_pearson_r' in result
        assert 'dnase_pearson_r' in result
        assert 'avg_pearson_r' in result
        
        # ATAC should have high correlation
        assert result['atac_pearson_r'] > 0.5
    
    def test_handles_dict_outputs(self):
        """Test handles resolution dict outputs."""
        metrics = AlphaGenomeMetrics(heads=['atac'])
        
        outputs = {
            'atac': {1: torch.randn(10, 100), 128: torch.randn(10, 10)},
        }
        targets = {
            'atac': {1: torch.randn(10, 100)},
        }
        
        result = metrics(outputs, targets)
        
        assert 'atac_pearson_r' in result
