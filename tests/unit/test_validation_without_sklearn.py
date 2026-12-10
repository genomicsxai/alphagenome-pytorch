"""Validation must not need sklearn unless a splice head is fine-tuned.

sklearn computes only the splice auPRC metrics, and no extra installed it
before. Importing it for every run made `agt finetune` crash at the first
validation, after a full epoch, on an install without sklearn.
"""

import sys

import pytest

from alphagenome_pytorch.extensions.finetuning.training import validate_multihead

pytestmark = pytest.mark.unit


class _Stub:
    def eval(self):
        return self


def test_validate_multihead_runs_without_sklearn(monkeypatch):
    # A None entry in sys.modules makes `import sklearn` raise ImportError.
    monkeypatch.setitem(sys.modules, "sklearn", None)
    monkeypatch.setitem(sys.modules, "sklearn.metrics", None)

    validate_multihead(
        model=_Stub(), heads={"atac": _Stub()}, val_loader=[],
        device="cpu", modality_weights={"atac": 1.0},
        resolution_weights={"atac": {1: 1.0, 128: 1.0}},
        positional_weight=1.0, count_weight=1.0, use_amp=False,
        compute_pearson=True,
    )
