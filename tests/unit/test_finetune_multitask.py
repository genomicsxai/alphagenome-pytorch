"""Unit tests for multimodal support in the finetuning entry point."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch

from alphagenome_pytorch.extensions.finetuning import runner as finetune_module
from alphagenome_pytorch.extensions.finetuning.args import parse_args
from alphagenome_pytorch.extensions.finetuning.runner import (
    MultimodalDataset,
    collate_multimodal,
    load_track_metadata_for_finetune,
    unwrap_training_model,
)
from alphagenome_pytorch.extensions.finetuning.training import (
    _compute_multinomial_resolution,
)


def _required_cli_args() -> list[str]:
    """Return the minimal required CLI args for parse_args tests."""
    return [
        "finetune.py",
        "--genome",
        "hg38.fa",
        "--train-bed",
        "train.bed",
        "--val-bed",
        "val.bed",
        "--pretrained-weights",
        "model.pth",
    ]


@pytest.mark.unit
class TestComputeMultinomialResolution:
    """Tests for _compute_multinomial_resolution utility."""

    def test_fixed_8_segments(self):
        assert _compute_multinomial_resolution(256, num_segments=8) == 32
        assert _compute_multinomial_resolution(1024, num_segments=8) == 128
        assert _compute_multinomial_resolution(64, num_segments=8) == 8

    def test_default_follows_alphagenome_research(self):
        # Default: fixed 2**17 bp segments (capped at the sequence length).
        assert _compute_multinomial_resolution(256) == 256
        assert _compute_multinomial_resolution(2**20) == 2**17
        assert _compute_multinomial_resolution(2**13, res=128) == 2**10

    def test_custom_segments(self):
        assert _compute_multinomial_resolution(256, num_segments=4) == 64
        assert _compute_multinomial_resolution(256, num_segments=16) == 16

    def test_min_segment_size(self):
        assert _compute_multinomial_resolution(64, num_segments=8, min_segment_size=16) == 16
        assert _compute_multinomial_resolution(256, num_segments=8, min_segment_size=16) == 32

    def test_small_sequence(self):
        assert _compute_multinomial_resolution(8, num_segments=8) == 1
        assert _compute_multinomial_resolution(4, num_segments=8) == 1


@pytest.mark.unit
class TestParseArgsMultimodal:
    """Tests for multimodal/task-weight parsing in scripts/finetune.py."""

    def test_parse_args_with_two_modalities_and_weights(self, monkeypatch):
        monkeypatch.setattr(
            sys,
            "argv",
            _required_cli_args()
            + [
                "--modality",
                "atac",
                "--bigwig",
                "atac1.bw",
                "atac2.bw",
                "--modality",
                "rna_seq",
                "--bigwig",
                "rna1.bw",
                "--modality-weights",
                "atac:1.0,rna_seq:0.5",
                "--resolutions",
                "1,128",
            ],
        )

        args = parse_args()

        assert args.is_multimodal is True
        assert args.modalities == ["atac", "rna_seq"]
        assert args.modality_to_bigwigs["atac"] == ["atac1.bw", "atac2.bw"]
        assert args.modality_to_bigwigs["rna_seq"] == ["rna1.bw"]
        assert args.global_resolutions == (1, 128)
        assert args.modality_resolutions["atac"] == (1, 128)
        assert args.modality_resolutions["rna_seq"] == (1, 128)
        assert args.modality_weight_dict["atac"] == pytest.approx(1.0)
        assert args.modality_weight_dict["rna_seq"] == pytest.approx(0.5)

    def test_parse_args_missing_modality_weight_defaults_to_one(self, monkeypatch):
        monkeypatch.setattr(
            sys,
            "argv",
            _required_cli_args()
            + [
                "--modality",
                "atac",
                "--bigwig",
                "atac1.bw",
                "--modality",
                "rna_seq",
                "--bigwig",
                "rna1.bw",
                "--modality-weights",
                "atac:2.0",
            ],
        )

        args = parse_args()
        assert args.modality_weight_dict["atac"] == pytest.approx(2.0)
        assert args.modality_weight_dict["rna_seq"] == pytest.approx(1.0)

    def test_parse_args_rejects_mismatched_modality_and_bigwig_groups(self, monkeypatch):
        monkeypatch.setattr(
            sys,
            "argv",
            _required_cli_args()
            + [
                "--modality",
                "atac",
                "--modality",
                "rna_seq",
                "--bigwig",
                "atac1.bw",
            ],
        )

        with pytest.raises(SystemExit):
            parse_args()


@pytest.mark.unit
class TestParseArgsStrandPairs:
    """Tests for --strand-pairs / config strand_pairs parsing."""

    def _stranded_argv(self, *extra: str) -> list[str]:
        return (
            _required_cli_args()
            + [
                "--modality", "atac", "--bigwig", "atac1.bw", "atac2.bw",
                "--modality", "rna_seq", "--bigwig",
                "rp1.bw", "rm1.bw", "rp2.bw", "rm2.bw",
            ]
            + list(extra)
        )

    def test_auto_pairs_consecutive_and_leaves_others_none(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", self._stranded_argv("--strand-pairs", "rna_seq:auto"))
        args = parse_args()
        assert args.modality_strand_pairs["rna_seq"] == [(0, 1), (2, 3)]
        # Unstranded modality is untouched.
        assert args.modality_strand_pairs["atac"] is None

    def test_explicit_string_pairs(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", self._stranded_argv("--strand-pairs", "rna_seq:0,2;1,3"))
        args = parse_args()
        assert args.modality_strand_pairs["rna_seq"] == [(0, 2), (1, 3)]

    def test_no_strand_pairs_all_none(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", self._stranded_argv())
        args = parse_args()
        assert args.modality_strand_pairs["atac"] is None
        assert args.modality_strand_pairs["rna_seq"] is None

    def test_auto_rejects_odd_bigwig_count(self, monkeypatch):
        # atac has 2 bigwigs (even); point auto at a modality with an odd count.
        argv = (
            _required_cli_args()
            + ["--modality", "rna_seq", "--bigwig", "rp1.bw", "rm1.bw", "rp2.bw"]
            + ["--strand-pairs", "rna_seq:auto"]
        )
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit):
            parse_args()

    def test_rejects_unknown_modality(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", self._stranded_argv("--strand-pairs", "cage:auto"))
        with pytest.raises(SystemExit):
            parse_args()

    @pytest.mark.parametrize("spec", ["rna_seq:", "rna_seq:;", "rna_seq: ; "])
    def test_rejects_empty_explicit_spec(self, monkeypatch, spec):
        # A blank explicit spec is almost certainly a typo: reject rather than
        # silently apply no averaging.
        monkeypatch.setattr(sys, "argv", self._stranded_argv("--strand-pairs", spec))
        with pytest.raises(SystemExit):
            parse_args()

    def test_rejects_empty_config_list(self, monkeypatch, tmp_path):
        yaml = pytest.importorskip("yaml")
        config = {
            "modalities": {
                "rna_seq": {"bigwig": ["rp1.bw", "rm1.bw"], "strand_pairs": []},
            }
        }
        config_path = tmp_path / "train.yaml"
        config_path.write_text(yaml.safe_dump(config))
        monkeypatch.setattr(
            sys, "argv", _required_cli_args() + ["--config", str(config_path)]
        )
        with pytest.raises(SystemExit):
            parse_args()

    def test_config_list_of_lists(self, monkeypatch, tmp_path):
        yaml = pytest.importorskip("yaml")
        config = {
            "modalities": {
                "atac": {"bigwig": ["atac1.bw", "atac2.bw"]},
                "rna_seq": {
                    "bigwig": ["rp1.bw", "rm1.bw", "rp2.bw", "rm2.bw"],
                    "strand_pairs": [[0, 1], [2, 3]],
                },
            }
        }
        config_path = tmp_path / "train.yaml"
        config_path.write_text(yaml.safe_dump(config))
        monkeypatch.setattr(
            sys, "argv", _required_cli_args() + ["--config", str(config_path)]
        )
        args = parse_args()
        assert args.modality_strand_pairs["rna_seq"] == [(0, 1), (2, 3)]
        assert args.modality_strand_pairs["atac"] is None

    def test_config_strand_accepts_string_and_list_forms(self, monkeypatch, tmp_path):
        """modalities.<head>.strand may be a compact/separated string or a YAML list."""
        yaml = pytest.importorskip("yaml")

        def _strands_for(strand_spec):
            config = {
                "modalities": {
                    "rna_seq": {
                        "bigwig": ["rp1.bw", "rm1.bw", "rp2.bw", "rm2.bw"],
                        "strand": strand_spec,
                    },
                }
            }
            config_path = tmp_path / "train.yaml"
            config_path.write_text(yaml.safe_dump(config))
            monkeypatch.setattr(
                sys, "argv", _required_cli_args() + ["--config", str(config_path)]
            )
            return parse_args().modality_strands["rna_seq"]

        assert _strands_for("+-+-") == "+-+-"                    # compact string
        assert _strands_for("+,-,+,-") == "+-+-"                 # separated string
        assert _strands_for(["+", "-", "+", "-"]) == "+-+-"      # YAML list

    def test_config_strand_list_wrong_length_rejected(self, monkeypatch, tmp_path):
        yaml = pytest.importorskip("yaml")
        config = {
            "modalities": {
                "rna_seq": {
                    "bigwig": ["rp1.bw", "rm1.bw", "rp2.bw", "rm2.bw"],
                    "strand": ["+", "-"],  # 2 chars, 4 bigwigs
                },
            }
        }
        config_path = tmp_path / "train.yaml"
        config_path.write_text(yaml.safe_dump(config))
        monkeypatch.setattr(
            sys, "argv", _required_cli_args() + ["--config", str(config_path)]
        )
        with pytest.raises(SystemExit):
            parse_args()

    def test_cli_overrides_config_strand_pairs(self, monkeypatch, tmp_path):
        yaml = pytest.importorskip("yaml")
        config = {
            "modalities": {
                "rna_seq": {
                    "bigwig": ["rp1.bw", "rm1.bw", "rp2.bw", "rm2.bw"],
                    "strand_pairs": "auto",
                },
            }
        }
        config_path = tmp_path / "train.yaml"
        config_path.write_text(yaml.safe_dump(config))
        monkeypatch.setattr(
            sys,
            "argv",
            _required_cli_args()
            + ["--config", str(config_path), "--strand-pairs", "rna_seq:0,2;1,3"],
        )
        args = parse_args()
        # CLI explicit pairs win over config 'auto'.
        assert args.modality_strand_pairs["rna_seq"] == [(0, 2), (1, 3)]


@pytest.mark.unit
class TestMultimodalDataset:
    """Tests for MultimodalDataset wrapper."""

    @staticmethod
    def _mock_ds(length, result=None):
        """Stand-in GenomicDataset: no augmentation, get() returns ``result``."""
        ds = MagicMock()
        ds.__len__ = MagicMock(return_value=length)
        ds.augment_rc = False
        ds.augment_shift_bp = 0
        ds.augments = False
        ds.get = MagicMock(return_value=result)
        return ds

    def test_length(self):
        mock_ds1 = self._mock_ds(100, (torch.randn(256, 4), {128: torch.randn(256, 5)}))
        mock_ds2 = self._mock_ds(100, (torch.randn(256, 4), {128: torch.randn(256, 3)}))

        dataset = MultimodalDataset({"atac": mock_ds1, "rna_seq": mock_ds2})
        assert len(dataset) == 100

    def test_length_mismatch_raises(self):
        mock_ds1 = MagicMock()
        mock_ds1.__len__ = MagicMock(return_value=100)

        mock_ds2 = MagicMock()
        mock_ds2.__len__ = MagicMock(return_value=50)

        with pytest.raises(ValueError, match="same length"):
            MultimodalDataset({"atac": mock_ds1, "rna_seq": mock_ds2})

    def test_getitem_returns_all_modalities(self):
        seq = torch.randn(256, 4)
        targets1 = {128: torch.randn(256, 5)}
        targets2 = {128: torch.randn(256, 3)}

        mock_ds1 = self._mock_ds(10, (seq, targets1))
        mock_ds2 = self._mock_ds(10, (seq, targets2))

        dataset = MultimodalDataset({"atac": mock_ds1, "rna_seq": mock_ds2})
        result_seq, result_targets = dataset[0]

        assert torch.equal(result_seq, seq)
        assert "atac" in result_targets
        assert "rna_seq" in result_targets
        assert 128 in result_targets["atac"]
        assert 128 in result_targets["rna_seq"]
        # Each dataset is read exactly once per sample, with the same (null) draw:
        # reading the primary twice is what let sequence and targets diverge.
        mock_ds1.get.assert_called_once_with(0, shift=0, do_rc=False)
        mock_ds2.get.assert_called_once_with(0, shift=0, do_rc=False)


@pytest.mark.unit
class TestCollateMultimodal:
    """Tests for collate_multimodal function."""

    def test_collate_single_modality(self):
        batch = [
            (torch.randn(256, 4), {"atac": {128: torch.randn(256, 5)}}),
            (torch.randn(256, 4), {"atac": {128: torch.randn(256, 5)}}),
        ]

        sequences, modality_targets = collate_multimodal(batch)

        assert sequences.shape == (2, 256, 4)
        assert "atac" in modality_targets
        assert 128 in modality_targets["atac"]
        assert modality_targets["atac"][128].shape == (2, 256, 5)

    def test_collate_multiple_modalities(self):
        batch = [
            (
                torch.randn(256, 4),
                {
                    "atac": {128: torch.randn(256, 5)},
                    "rna_seq": {1: torch.randn(256, 3), 128: torch.randn(256, 3)},
                },
            ),
            (
                torch.randn(256, 4),
                {
                    "atac": {128: torch.randn(256, 5)},
                    "rna_seq": {1: torch.randn(256, 3), 128: torch.randn(256, 3)},
                },
            ),
        ]

        sequences, modality_targets = collate_multimodal(batch)

        assert sequences.shape == (2, 256, 4)
        assert "atac" in modality_targets
        assert "rna_seq" in modality_targets
        assert modality_targets["atac"][128].shape == (2, 256, 5)
        assert modality_targets["rna_seq"][1].shape == (2, 256, 3)
        assert modality_targets["rna_seq"][128].shape == (2, 256, 3)

    def test_collate_preserves_batch_order(self):
        seq1 = torch.ones(256, 4)
        seq2 = torch.zeros(256, 4)
        targets1 = torch.ones(256, 3)
        targets2 = torch.zeros(256, 3)

        batch = [
            (seq1, {"atac": {128: targets1}}),
            (seq2, {"atac": {128: targets2}}),
        ]

        sequences, modality_targets = collate_multimodal(batch)

        assert torch.equal(sequences[0], seq1)
        assert torch.equal(sequences[1], seq2)
        assert torch.equal(modality_targets["atac"][128][0], targets1)
        assert torch.equal(modality_targets["atac"][128][1], targets2)

    def test_collate_preserves_gene_mask(self):
        # Regression guard: the collate historically dropped item[2], silently
        # no-op'ing the gene-LFC training loss. It must now survive collation as
        # extras["gene_mask"], stacked with a leading batch axis.
        gm1 = torch.zeros(256, 2, 4, dtype=torch.bool)
        gm2 = torch.ones(256, 2, 4, dtype=torch.bool)
        batch = [
            (torch.randn(256, 4), {"rna_seq": {1: torch.randn(256, 3)}}, gm1),
            (torch.randn(256, 4), {"rna_seq": {1: torch.randn(256, 3)}}, gm2),
        ]
        sequences, modality_targets, extras = collate_multimodal(batch)
        assert "gene_mask" in extras
        assert extras["gene_mask"].shape == (2, 256, 2, 4)
        assert torch.equal(extras["gene_mask"][0], gm1)
        assert torch.equal(extras["gene_mask"][1], gm2)
        assert "coords" not in extras

    def test_collate_preserves_coords(self):
        batch = [
            (torch.randn(256, 4), {"rna_seq": {1: torch.randn(256, 3)}}, ("chr1", 0, 256)),
            (torch.randn(256, 4), {"rna_seq": {1: torch.randn(256, 3)}}, ("chr2", 5, 261)),
        ]
        sequences, modality_targets, extras = collate_multimodal(batch)
        assert extras["coords"] == [("chr1", 0, 256), ("chr2", 5, 261)]
        assert "gene_mask" not in extras

    def test_collate_preserves_gene_mask_and_coords(self):
        gm = torch.ones(256, 2, 4, dtype=torch.bool)
        batch = [
            (torch.randn(256, 4), {"rna_seq": {1: torch.randn(256, 3)}}, gm, ("chr1", 0, 256)),
        ]
        sequences, modality_targets, extras = collate_multimodal(batch)
        assert extras["gene_mask"].shape == (1, 256, 2, 4)
        assert extras["coords"] == [("chr1", 0, 256)]

    def test_unpack_batch_decodes_collate_contract(self):
        # _unpack_batch is the consumer-side decode of the collate output.
        from alphagenome_pytorch.extensions.finetuning.training import _unpack_batch

        seqs = torch.randn(2, 8, 4)
        targets = {"rna_seq": {1: torch.randn(2, 8, 3)}}
        # 2-tuple (no extras) -> empty extras dict
        s, t, e = _unpack_batch((seqs, targets))
        assert s is seqs and t is targets and e == {}
        # 3-tuple -> extras passed straight through
        extras = {"gene_mask": torch.ones(2, 8, 2, 4), "coords": [("chr1", 0, 8), ("chr2", 5, 13)]}
        s, t, e = _unpack_batch((seqs, targets, extras))
        assert e is extras


@pytest.mark.unit
class TestParseArgsGeneExprEval:
    """Validation of the --gene-expr-eval flag in scripts/finetune.py."""

    def _rna_cli(self, monkeypatch, extra):
        monkeypatch.setattr(
            sys, "argv",
            _required_cli_args()
            + ["--modality", "rna_seq", "--bigwig", "rna1.bw"] + extra,
        )

    def test_happy_path_sets_flags(self, monkeypatch):
        self._rna_cli(monkeypatch, [
            "--gene-expr-eval",
            "--gene-expr-annotation", "gencode.parquet",
            "--track-strands", "+",
        ])
        args = parse_args()
        assert args.gene_expr_eval is True
        assert args.gene_expr_annotation == "gencode.parquet"

    def test_falls_back_to_gtf_annotation(self, monkeypatch):
        self._rna_cli(monkeypatch, [
            "--gene-expr-eval", "--gene-gtf", "genes.gtf", "--track-strands", "+",
        ])
        args = parse_args()  # --gene-gtf satisfies the annotation requirement
        assert args.gene_expr_eval is True

    def test_requires_annotation(self, monkeypatch):
        self._rna_cli(monkeypatch, ["--gene-expr-eval", "--track-strands", "+"])
        with pytest.raises(SystemExit):
            parse_args()

    def test_requires_strands(self, monkeypatch):
        self._rna_cli(monkeypatch, [
            "--gene-expr-eval", "--gene-expr-annotation", "gencode.parquet",
        ])
        with pytest.raises(SystemExit):
            parse_args()

    def test_requires_rna_seq_modality(self, monkeypatch):
        monkeypatch.setattr(
            sys, "argv",
            _required_cli_args()
            + ["--modality", "atac", "--bigwig", "atac1.bw",
               "--gene-expr-eval", "--gene-expr-annotation", "gencode.parquet"],
        )
        with pytest.raises(SystemExit):
            parse_args()

    def test_off_by_default(self, monkeypatch):
        self._rna_cli(monkeypatch, [])
        assert parse_args().gene_expr_eval is False


@pytest.mark.unit
class TestUnwrapTrainingModel:
    """Tests for finetune.py wrapper unwrapping."""

    def test_unwraps_compile_wrapper(self):
        base = torch.nn.Linear(4, 4)

        class FakeCompiled(torch.nn.Module):
            def __init__(self, module):
                super().__init__()
                self._orig_mod = module

        wrapped = FakeCompiled(base)

        assert unwrap_training_model(wrapped) is base

    def test_unwraps_compile_then_ddp(self, monkeypatch):
        base = torch.nn.Linear(4, 4)

        class FakeDDP(torch.nn.Module):
            def __init__(self, module):
                super().__init__()
                self.module = module

        class FakeCompiled(torch.nn.Module):
            def __init__(self, module):
                super().__init__()
                self._orig_mod = module

        monkeypatch.setattr(finetune_module, "DDP", FakeDDP)
        wrapped = FakeCompiled(FakeDDP(base))

        assert unwrap_training_model(wrapped) is base


@pytest.mark.unit
class TestLoadTrackMetadataForFinetune:
    """Tests for --track-metadata loading/validation/embedding."""

    @staticmethod
    def _write_csv(path: Path, lines: list[str]) -> None:
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def test_none_path_returns_unchanged(self):
        names = {"atac": ["a", "b"]}
        out_names, rows = load_track_metadata_for_finetune(None, names, rank=0)
        assert out_names is names
        assert rows is None

    def test_happy_path_overrides_names_and_embeds_rows(self, tmp_path):
        csv = tmp_path / "meta.csv"
        self._write_csv(csv, [
            "organism,output_type,track_name,biosample_name",
            "human,atac,liver,Liver",
            "human,atac,brain,Brain",
        ])
        out_names, rows = load_track_metadata_for_finetune(
            str(csv), {"atac": ["bw0", "bw1"]}, rank=0,
        )
        assert out_names == {"atac": ["liver", "brain"]}
        assert [r["track_name"] for r in rows] == ["liver", "brain"]

    def test_count_mismatch_raises(self, tmp_path):
        csv = tmp_path / "meta.csv"
        self._write_csv(csv, [
            "organism,output_type,track_name",
            "human,atac,liver",
        ])
        with pytest.raises(ValueError, match="Counts must match"):
            load_track_metadata_for_finetune(str(csv), {"atac": ["bw0", "bw1"]}, rank=0)

    def test_mouse_tracks_embed_under_organism_one(self, tmp_path):
        """--organism mouse validates and embeds mouse (organism=1) tracks."""
        csv = tmp_path / "meta.csv"
        self._write_csv(csv, [
            "organism,output_type,track_name",
            "mouse,atac,liver",
            "mouse,atac,brain",
        ])
        out_names, rows = load_track_metadata_for_finetune(
            str(csv), {"atac": ["bw0", "bw1"]}, rank=0, organism="mouse",
        )
        assert out_names == {"atac": ["liver", "brain"]}
        assert all(int(r["organism"]) == 1 for r in rows)

    def test_mouse_tracks_without_organism_flag_raise(self, tmp_path):
        """Mouse-tagged tracks without --organism mouse must raise (the trainer
        would otherwise forward at the human embedding)."""
        csv = tmp_path / "meta.csv"
        self._write_csv(csv, [
            "organism,output_type,track_name",
            "mouse,atac,liver",
            "mouse,atac,brain",
        ])
        with pytest.raises(ValueError, match="trains organism 0"):
            load_track_metadata_for_finetune(str(csv), {"atac": ["bw0", "bw1"]}, rank=0)

    def test_organism_flag_conflicts_with_parquet_raises(self, tmp_path):
        """--organism mouse but human-tagged parquet -> clear error."""
        csv = tmp_path / "meta.csv"
        self._write_csv(csv, [
            "organism,output_type,track_name",
            "human,atac,liver",
            "human,atac,brain",
        ])
        with pytest.raises(ValueError, match="trains organism 1"):
            load_track_metadata_for_finetune(
                str(csv), {"atac": ["bw0", "bw1"]}, rank=0, organism="mouse",
            )

    def test_mixed_organism_not_supported(self, tmp_path):
        """A mixed human+mouse catalog is rejected (single-organism fine-tune)."""
        csv = tmp_path / "meta.csv"
        self._write_csv(csv, [
            "organism,output_type,track_name",
            "human,atac,liver",
            "mouse,atac,m_liver",
        ])
        with pytest.raises(ValueError, match="not supported yet"):
            load_track_metadata_for_finetune(str(csv), {"atac": ["bw0", "bw1"]}, rank=0)

    def test_organism_flag_fills_missing_column(self, tmp_path):
        """--organism mouse fills rows lacking an 'organism' value -> organism 1."""
        csv = tmp_path / "meta.csv"
        self._write_csv(csv, [
            "output_type,track_name",
            "atac,liver",
            "atac,brain",
        ])
        _names, rows = load_track_metadata_for_finetune(
            str(csv), {"atac": ["bw0", "bw1"]}, rank=0, organism="mouse",
        )
        assert all(int(r["organism"]) == 1 for r in rows)


@pytest.mark.unit
class TestCreateDatasetsAugmentation:
    """RC strand pairs reach the train dataset when only track strands are declared."""

    def _args(self, monkeypatch, mock_data_dir, *extra):
        d = mock_data_dir
        monkeypatch.setattr(sys, "argv", [
            "finetune.py",
            "--genome", str(d / "mock_genome.fa"),
            "--train-bed", str(d / "mock_positions.bed"),
            "--val-bed", str(d / "mock_positions.bed"),
            "--pretrained-weights", "model.pth",
            "--modality", "rna_seq",
            "--bigwig", str(d / "mock_rnaseq_track1.bw"), str(d / "mock_rnaseq_track2.bw"),
            "--sequence-length", "131072",
            *extra,
        ])
        return parse_args()

    def test_track_strands_give_rc_pairs(self, monkeypatch, mock_data_dir):
        args = self._args(monkeypatch, mock_data_dir, "--augment-rc", "--track-strands", "+-")
        train, val, _, _ = finetune_module.create_datasets(args, rank=0)
        assert train.datasets["rna_seq"]._rc_perm.tolist() == [1, 0]
        assert not val.datasets["rna_seq"].augments

    def test_unpairable_strands_rejected(self, monkeypatch, mock_data_dir):
        args = self._args(monkeypatch, mock_data_dir, "--augment-rc", "--track-strands", "++")
        with pytest.raises(ValueError, match="cannot derive"):
            finetune_module.create_datasets(args, rank=0)

    def test_unstranded_rc_reverses_only(self, monkeypatch, mock_data_dir):
        args = self._args(monkeypatch, mock_data_dir, "--augment-rc")
        train, _, _, _ = finetune_module.create_datasets(args, rank=0)
        assert train.datasets["rna_seq"]._rc_perm is None

    def test_augmentation_rejected_with_sequence_parallel(self, monkeypatch, mock_data_dir):
        with pytest.raises(SystemExit):
            self._args(monkeypatch, mock_data_dir, "--augment-shift-bp", "100",
                       "--sequence-parallel")


@pytest.mark.unit
@pytest.mark.parametrize("delta", [False, True])
def test_assay_defaults_and_checkpoint_override(tmp_path, delta):
    from alphagenome_pytorch.extensions.finetuning.runner import _restore_default_resolutions

    argv = _required_cli_args()[1:] + [
        "--modality", "atac", "--bigwig", "atac.bw",
        "--modality", "chip_tf", "--bigwig", "tf.bw",
    ]
    args = parse_args(argv)
    assert args.modality_resolutions == {"atac": (1, 128), "chip_tf": (128,)}
    path = tmp_path / "old.delta.pth"
    metadata = {"resolutions": {"atac": (1,), "chip_tf": (128,)}}
    torch.save({"metadata": metadata} if delta else metadata, path)
    _restore_default_resolutions(args, path)
    assert args.modality_resolutions["atac"] == (1,)
    explicit = parse_args(argv + ["--resolutions", "128"])
    _restore_default_resolutions(explicit, path)
    assert explicit.modality_resolutions["atac"] == (128,)


@pytest.mark.unit
def test_restore_default_resolutions_edge_cases(tmp_path):
    import numpy as np
    from alphagenome_pytorch.extensions.finetuning.runner import _restore_default_resolutions

    argv = _required_cli_args()[1:] + [
        "--modality", "atac", "--bigwig", "atac.bw",
        "--modality", "chip_tf", "--bigwig", "tf.bw",
    ]

    # 1. Checkpoint with non-weights-only metadata (e.g. np.float64) still resumes cleanly.
    np_path = tmp_path / "np_meta.pth"
    torch.save({"resolutions": {"atac": (1,)}, "val_loss": np.float64(0.5)}, np_path)
    args = parse_args(argv)
    _restore_default_resolutions(args, np_path)
    assert args.modality_resolutions == {"atac": (1,), "chip_tf": (128,)}

    # 2. Delta checkpoint storing resolutions only in transfer_config.new_heads.
    tc_path = tmp_path / "tc_only.delta.pth"
    torch.save(
        {
            "delta_checkpoint_version": 1,
            "metadata": {"epoch": 1},
            "transfer_config": {"new_heads": {"atac": {"resolutions": [1]}}},
        },
        tc_path,
    )
    args = parse_args(argv)
    _restore_default_resolutions(args, tc_path)
    assert args.modality_resolutions == {"atac": (1,), "chip_tf": (128,)}

    # 3. Legacy non-dict resolutions tuple applies only to the checkpoint's modality.
    legacy_path = tmp_path / "legacy_single.pth"
    torch.save({"modality": "atac", "resolutions": (1,)}, legacy_path)
    args = parse_args(argv)
    _restore_default_resolutions(args, legacy_path)
    assert args.modality_resolutions == {"atac": (1,), "chip_tf": (128,)}


@pytest.mark.unit
def test_resolutions_rejects_yaml_bool(tmp_path):
    pytest.importorskip("yaml")
    cfg = tmp_path / "bad.yaml"
    cfg.write_text("resolutions: true\n")
    with pytest.raises(SystemExit):
        parse_args(
            _required_cli_args()[1:]
            + ["--config", str(cfg), "--modality", "atac", "--bigwig", "a.bw"]
        )


@pytest.mark.unit
def test_splice_resolution_preserved_under_global_override():
    mixed = parse_args(
        _required_cli_args()[1:]
        + [
            "--modality", "atac", "--bigwig", "a.bw",
            "--modality", "splice_site", "--star-junctions", "s.tab",
            "--resolutions", "128",
        ]
    )
    assert mixed.modality_resolutions["atac"] == (128,)
    assert mixed.modality_resolutions["splice_site"] == (1,)


@pytest.mark.unit
@pytest.mark.parametrize("count", [0, -1, 3])
def test_invalid_segment_count(count):
    with pytest.raises(ValueError, match="segments"):
        _compute_multinomial_resolution(131072, num_segments=count)


@pytest.mark.unit
def test_min_segment_size_non_dividing_rounds_up_to_divisor():
    # min_segment_size=15 on 64 bins must round up to 16, not shrink via gcd to 1.
    assert _compute_multinomial_resolution(64, num_segments=8, min_segment_size=15) == 16
