"""Regression tests for DeepLIFT model preparation."""
import pytest
import torch

from alphagenome_pytorch import AlphaGenome
from alphagenome_pytorch.extensions.attribution.deeplift import prepare_model_for_deeplift
from alphagenome_pytorch.layers import BilinearOp as LocalBilinearOp

tangermeme_deeplift_module = pytest.importorskip("tangermeme.deep_lift_shap")
TangermemeBilinearOp = getattr(tangermeme_deeplift_module, "BilinearOp", None)
if TangermemeBilinearOp is None:
    pytest.skip("tangermeme>=1.5.0 is required for BilinearOp", allow_module_level=True)

pytestmark = pytest.mark.unit


def test_preparation_replaces_all_bilinear_ops():
    """Check if local BilinearOp modules in AlphaGenome are swapped for tangermeme's."""
    model = AlphaGenome(num_organisms=2).eval()

    old_modules = [
        (name, module.equation, module.training)
        for name, module in model.named_modules()
        if isinstance(module, LocalBilinearOp)
    ]
    assert len(old_modules) > 0

    prepare_model_for_deeplift(model)

    assert not any(isinstance(m, LocalBilinearOp) for m in model.modules())

    new_modules = dict(model.named_modules())
    for name, equation, training in old_modules:
        replacement = new_modules[name]
        assert isinstance(replacement, TangermemeBilinearOp)
        assert replacement.equation == equation
        assert replacement.training == training


def test_preparation_preserves_forward_outputs():
    """Check if replacing local BilinearOp modules preserves end-to-end forward outputs."""
    torch.manual_seed(0)
    model = AlphaGenome(num_organisms=2).eval()
    dna = torch.randn(1, 4096, 4)
    organism = torch.tensor([0])

    with torch.no_grad():
        y_before = model(dna, organism, heads=("atac",), resolutions=(128,))

    prepare_model_for_deeplift(model)

    with torch.no_grad():
        y_after = model(dna, organism, heads=("atac",), resolutions=(128,))

    torch.testing.assert_close(y_after["atac"][128], y_before["atac"][128], rtol=0, atol=0)
