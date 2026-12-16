"""Command-line argument definition for AlphaGenome finetuning.

Split out from the training implementation in
:mod:`alphagenome_pytorch.extensions.finetuning.runner` so the flags can be
declared on a parser without pulling in the training code. ``agt finetune``
registers them on its subparser at parser-build time, while ``runner`` is
imported only once a run actually starts.

Defining the flags here, once, is what keeps ``agt finetune`` and
``python scripts/finetune.py`` accepting an identical set of options.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from alphagenome_pytorch.extensions.finetuning.modalities import MODALITY_CONFIGS

# Splice modalities are handled separately from MODALITY_CONFIGS: they have no
# bigwig files and no fixed resolution/embedding_dim (their heads take
# star-junctions/ssu inputs instead). See create_finetuning_head's assay_type.
SPLICE_MODALITIES = {'splice_site', 'splice_usage', 'splice_junctions'}


DEFAULTS = {
    # Data
    "sequence_length": 1048576,
    "resolutions": None,
    # Model
    "lora_rank": 8,
    "lora_alpha": 16,
    "lora_targets": "q_proj,v_proj",
    "locon_rank": 4,
    "locon_alpha": 1,
    "locon_targets": "",
    # Training
    "epochs": 10,
    "batch_size": 1,
    "gradient_accumulation_steps": 1,
    "lr": 1e-4,
    "weight_decay": 0.0,
    "warmup_steps": 0,
    "lr_schedule": "constant",
    "plateau_factor": 0.5,
    "plateau_patience": 3,
    "plateau_min_lr": 0.0,
    "augment_rc": False,
    "augment_shift_bp": 0,
    "positional_weight": 5.0,
    "count_weight": 1.0,
    "num_workers": 4,
    "max_grad_norm": 1.0,
    "num_segments": None,
    "splice_num_segments": 1,
    "min_segment_size": None,
    # Logging
    "wandb_project": "alphagenome-finetune",
    "log_every": 50,
    "save_every": 1,
    # Output
    "output_dir": "finetuning_output",
}


# =============================================================================
# CLI
# =============================================================================


def _normalize_strand_pairs(
    raw: object,
    n_bigwigs: int,
    modality: str,
    parser: argparse.ArgumentParser,
) -> list[tuple[int, int]] | None:
    """Normalize a strand-pair spec into [(plus_idx, minus_idx), ...].

    Accepts three forms (indices are 0-based into that modality's bigwig list):
      - 'auto'            : pair consecutive bigwigs (0,1),(2,3),... (needs even count)
      - 'p,m;p,m;...'     : CLI string of explicit pairs
      - [[p, m], ...]     : config list-of-lists of explicit pairs

    Index validity (bounds, distinctness, no reuse) is enforced downstream by
    compute_track_means; this only handles syntax and the 'auto' expansion.
    """
    if raw is None:
        return None
    if raw == "auto":
        if n_bigwigs % 2 != 0:
            parser.error(
                f"strand_pairs 'auto' for '{modality}' needs an even number of "
                f"bigwigs; got {n_bigwigs}"
            )
        return [(i, i + 1) for i in range(0, n_bigwigs, 2)]
    if isinstance(raw, str):
        chunks = [c for c in (s.strip() for s in raw.split(";")) if c]
        try:
            pairs = [tuple(int(x) for x in c.split(",")) for c in chunks]
        except ValueError:
            parser.error(
                f"strand_pairs for '{modality}' must be 'plus,minus' pairs; "
                f"got {raw!r}"
            )
    elif isinstance(raw, (list, tuple)):
        try:
            pairs = [tuple(int(x) for x in pair) for pair in raw]
        except (TypeError, ValueError):
            parser.error(
                f"strand_pairs for '{modality}' must be a list of [plus, minus] "
                f"pairs; got {raw!r}"
            )
    else:
        parser.error(f"strand_pairs for '{modality}' has unsupported type: {type(raw)}")
    if not pairs:
        parser.error(
            f"strand_pairs for '{modality}' is empty; specify 'auto' or at least "
            f"one 'plus,minus' pair, or omit it entirely to keep per-track means"
        )
    for pair in pairs:
        if len(pair) != 2:
            parser.error(
                f"strand_pairs for '{modality}' must contain exactly two indices "
                f"per pair; got {pair!r}"
            )
    return pairs


def _parse_cli_strand_pairs(
    spec: str | None,
    modalities: list[str],
    parser: argparse.ArgumentParser,
) -> dict[str, str]:
    """Parse '--strand-pairs' into {modality: raw_pairs_string} (unnormalized)."""
    result: dict[str, str] = {}
    if not spec:
        return result
    for entry in spec.split():
        if ":" not in entry:
            parser.error(f"--strand-pairs entry must be 'modality:pairs'; got {entry!r}")
        modality, pairs_str = entry.split(":", 1)
        modality = modality.strip()
        if modality not in modalities:
            parser.error(f"Unknown modality in --strand-pairs: {modality!r}")
        result[modality] = pairs_str.strip()
    return result


def add_profile_loss_arguments(group) -> None:
    """Shared profile loss options for training and checkpoint evaluation."""
    group.add_argument("--positional-weight", type=float, default=DEFAULTS["positional_weight"])
    group.add_argument("--count-weight", type=float, default=DEFAULTS["count_weight"])
    group.add_argument("--num-segments", type=int, default=DEFAULTS["num_segments"],
                       help="Fixed number of segments for the genome-track multinomial loss. "
                            "Default: unset = alphagenome_research's fixed 2**17 bp segments "
                            "(8 at 1 Mb, 1 at 131 kb).")
    group.add_argument("--min-segment-size", type=int, default=DEFAULTS["min_segment_size"])


def update_global_resolutions(args: argparse.Namespace) -> None:
    """Summarize the effective head resolutions after defaults or resume."""
    args.global_resolutions = tuple(sorted({
        res for values in args.modality_resolutions.values() for res in values
    }))
    args.resolutions = ",".join(map(str, args.global_resolutions))


def add_finetune_arguments(parser: argparse.ArgumentParser) -> None:
    """Add every finetuning flag to *parser*.

    Shared by the standalone parser (:func:`build_parser`) and the
    ``agt finetune`` subparser, so the two never drift apart.
    """
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional YAML config file (CLI flags override config values)",
    )

    # Mode
    parser.add_argument(
        "--mode",
        type=str,
        choices=["linear-probe", "lora", "locon", "lora+locon", "full", "encoder-only"],
        default="linear-probe",
        help=(
            "Training mode: "
            "'linear-probe' (frozen backbone, train heads on full transformer embeddings), "
            "'lora' (LoRA adapters + heads), "
            "'locon' (Locon adapters on convolutional layers + heads), "
            "'lora+locon' (LoRA on transformer targets plus Locon on convolutional targets + heads), "
            "'full' (all parameters), "
            "'encoder-only' (frozen backbone, train heads on raw CNN encoder output at 128bp; "
            "supports short sequences such as MPRA; forces --resolutions 128)"
        ),
    )

    # Data arguments
    data = parser.add_argument_group("Data")
    data.add_argument("--genome", type=str, required=False, help="Reference genome FASTA")
    data.add_argument(
        "--bigwig",
        type=str,
        nargs="+",
        action="append",
        dest="bigwigs",
        help="BigWig signal file(s). Repeat --bigwig for each modality when using multi-modality.",
    )
    data.add_argument("--train-bed", type=str, required=False, help="Training positions BED")
    data.add_argument("--val-bed", type=str, required=False, help="Validation positions BED")
    data.add_argument(
        "--star-junctions",
        type=str,
        nargs="+",
        action="append",
        dest="star_junctions",
        help=(
            "STAR SJ.out.tab file(s) for splice junction targets. "
            "Repeat --star-junctions for each --modality splice group. "
            "The user is responsible for strand-specific ordering."
        ),
    )
    data.add_argument(
        "--ssu",
        type=str,
        nargs="+",
        action="append",
        dest="ssu",
        help=(
            "SSU parquet file(s) for splice site usage targets. "
            "Repeat --ssu for each --modality splice group. "
            "Must match the order of --star-junctions groups."
        ),
    )
    data.add_argument(
        "--gtf",
        type=str,
        default=None,
        dest="gtf",
        help=(
            "GTF or parquet file for canonical splice sites (annotation-only, "
            "zero usage). Distinct from --gene-gtf, which is used for gene-"
            "level loss/eval."
        ),
    )
    data.add_argument(
        "--track-metadata",
        type=str,
        default=None,
        help=(
            "Optional parquet/CSV/TSV with rich track metadata "
            "(ontology_curie, biosample_name, assay_title, ...). "
            "Embedded into checkpoints and exported delta weights so "
            "served models populate /v1/output_metadata without "
            "re-supplying --track-metadata at serve time. The 'output_type' "
            "column must match the head name (= --modality)."
        ),
    )
    data.add_argument(
        "--organism",
        type=str,
        choices=["human", "mouse"],
        default=None,
        help=(
            "Organism for the fine-tuning tracks when they all share one "
            "(human=0, mouse=1). Applied as the default for --track-metadata "
            "rows that lack an 'organism' value. For mixed human+mouse tracks, "
            "omit this and set a per-track 'organism' column in the parquet "
            "instead (it is authoritative). If --organism is given but the "
            "parquet declares a different or mixed set of organisms, "
            "fine-tuning errors out. Defaults to human (organism 0)."
        ),
    )
    data.add_argument("--sequence-length", type=int, default=DEFAULTS["sequence_length"])
    data.add_argument(
        "--resolutions",
        type=str,
        default=DEFAULTS["resolutions"],
        help="Output bins in bp (default: assay-specific, e.g. 1,128 for ATAC or 128 for ChIP)",
    )
    data.add_argument(
        "--cache-genome",
        action="store_true",
        help="Cache genome in memory (~12GB for hg38)",
    )
    data.add_argument(
        "--cache-signals",
        action="store_true",
        help="Cache BigWig signals in memory (parallel init)",
    )
    data.add_argument(
        "--max-io-workers",
        type=int,
        default=16,
        help="Max threads for parallel BigWig I/O (default: 16)",
    )
    data.add_argument(
        "--gene-gtf",
        type=str,
        default=None,
        dest="gene_gtf",
        help=(
            "Path to a Gencode-compatible annotation: a parquet (fast, "
            "recommended) or a GTF/GFF (parsed via pyranges, minutes for hg38). "
            "Required when --gene-loss-weight > 0. The protein_coding gene rows "
            "are used to build per-window gene masks. A parquet with exon rows "
            "also serves --gene-expr-eval, so one file can cover both. "
            "Distinct from --gtf, which is used for splice-site annotation."
        ),
    )
    data.add_argument(
        "--track-strands",
        type=str,
        default=None,
        help=(
            "Per-track strand string for the rna_seq modality, one char per "
            "BigWig in order. Each char must be '+', '-', or '.'. "
            "Compact ('+-+-') or separated ('+,-,+,-' / '+ - + -') forms "
            "are both accepted; commas and whitespace are stripped. "
            "Required when --gene-loss-weight > 0. Can also be supplied via "
            "the YAML config under modalities.<head>.strand."
        ),
    )
    data.add_argument(
        "--strand-pairs",
        type=str,
        default=None,
        help=(
            "Average +/- strand track means so paired strands share a scaling "
            "factor (recommended for stranded RNA-seq/CAGE/PRO-cap). Format: "
            "space-separated 'modality:pairs', where pairs is either 'auto' "
            "(pair consecutive bigwigs: (0,1),(2,3),...) or semicolon-separated "
            "'plus,minus' index pairs. Examples: --strand-pairs 'rna_seq:auto' "
            "or --strand-pairs 'rna_seq:0,1;2,3 cage:0,1'. Indices are 0-based "
            "into that modality's --bigwig list. Overrides per-modality "
            "'strand_pairs' from --config."
        ),
    )

    # Gene LFC loss arguments (Decima-style cross-track loss for RNA-seq).
    gene_lfc = parser.add_argument_group("Gene LFC loss")
    gene_lfc.add_argument(
        "--gene-loss-weight",
        type=float,
        default=0.0,
        help=(
            "Outer weight on the cross-track gene LFC loss for the rna_seq "
            "head (paper value: 0.1). Default 0.0 disables the term entirely "
            "and keeps loss values bit-identical to pre-B3.2 behavior. "
            "When > 0, requires --gtf, rna_seq in --modality, and "
            "--track-strands (or modalities.rna_seq.strand in YAML)."
        ),
    )
    gene_lfc.add_argument(
        "--gene-cross-track-weight",
        type=float,
        default=5.0,
        help=(
            "Inner multinomial weight inside the gene LFC term (paper "
            "default: 5.0). Only used when --gene-loss-weight > 0."
        ),
    )

    # Gene-expression validation metric for the rna_seq head.
    gene_eval = parser.add_argument_group("Gene expression eval")
    gene_eval.add_argument(
        "--gene-expr-eval",
        action="store_true",
        help=(
            "Report gene-expression correlations for the "
            "rna_seq head each validation epoch: log-transformed mean coverage "
            "over annotated exons, strand-matched, keeping genes with >=50%% of "
            "their exons in-window. Emits rna_seq_gene_log_expr_pearson_* keys. "
            "Requires an annotation with exon rows (--gene-expr-annotation or "
            "--gene-gtf) and rna_seq strands (--track-strands / config)."
        ),
    )
    gene_eval.add_argument(
        "--gene-expr-annotation",
        type=str,
        default=None,
        help=(
            "Annotation for --gene-expr-eval: a parquet (fast, recommended) or "
            "GTF/GFF (slow, needs pyranges) that INCLUDES exon rows. If unset, "
            "falls back to --gene-gtf. Unlike --gene-gtf's gene-only table "
            "(gene LFC loss), this needs exon features."
        ),
    )

    # Model arguments
    model = parser.add_argument_group("Model")
    model.add_argument("--pretrained-weights", type=str, required=False, help="Pretrained weights .pth")
    model.add_argument("--init-weights", type=str, default=None,
                       help="Warm-start: load model weights (backbone + heads) from a prior "
                            "finetuned checkpoint at init, WITHOUT restoring optimizer/epoch -- the "
                            "two-phase pattern (probe head -> unfreeze + full FT). Ignored when "
                            "--resume finds a checkpoint (that already carries weights).")
    model.add_argument(
        "--modality",
        type=str,
        action="append",
        dest="modalities",
        help=(
            "Assay modality type. Genomic (bigwig-backed): "
            + ", ".join(sorted(MODALITY_CONFIGS.keys()))
            + ". Splice (star-junctions/ssu-backed): "
            + ", ".join(sorted(SPLICE_MODALITIES))
            + ". Repeat --modality for each --bigwig group in multi-modality mode. "
            "Splice modalities can be comma-separated in one entry (e.g. "
            "'splice_site,splice_usage,splice_junctions') to share one "
            "--star-junctions/--ssu group; they do not require --bigwig."
        ),
    )
    model.add_argument(
        "--modality-weights",
        type=str,
        default=None,
        help="Optional per-modality loss weights, e.g. 'atac:1.0,rna_seq:0.5'",
    )
    model.add_argument(
        "--pretrained-head-samples",
        type=str,
        default=None,
        help=(
            "Initialize head conv weights from specific pretrained output tracks. "
            "Format: 'modality:idx,...' where idx is either a single integer (broadcast "
            "that pretrained track to all output tracks of the new head) or a "
            "'|'-separated list of integers/NAs with one entry per output track "
            "(e.g. 'rna_seq:119,splice_usage:NA|139|NA,splice_junctions:139'). "
            "Use 'NA' to keep random initialization for a specific output track. "
            "For genome-track modalities, append '@resolution' to restrict to a single "
            "resolution head (e.g. 'rna_seq@128:119' loads only the 128bp head, "
            "'rna_seq:119' loads both). "
            "Modalities not listed keep random initialization. "
            "The organism is taken from --organism. For splice_site the index is ignored. "
            "Default: 'splice_site:0' when the splice_site modality is trained (pass "
            "'splice_site:NA' to keep it random), otherwise none."
        ),
    )
    model.add_argument("--lora-rank", type=int, default=DEFAULTS["lora_rank"], help="LoRA rank (0 to disable)")
    model.add_argument("--lora-alpha", type=int, default=DEFAULTS["lora_alpha"], help="LoRA alpha scaling")
    model.add_argument(
        "--lora-targets",
        type=str,
        default=DEFAULTS["lora_targets"],
        help="Comma-separated modules for LoRA",
    )
    model.add_argument("--locon-rank", type=int, default=DEFAULTS["locon_rank"], help="Locon rank (0 to disable)")
    model.add_argument("--locon-alpha", type=int, default=DEFAULTS["locon_alpha"], help="Locon alpha scaling")
    model.add_argument(
        "--locon-targets",
        type=str,
        default=DEFAULTS["locon_targets"],
        help=(
            "Comma-separated modules for Locon (required when Locon is enabled). Examples: "
            "'down_blocks.5' for Locon2, 'down_blocks.4,down_blocks.5' for Locon4."
        ),
    )
    model.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float32"],
        help="Model dtype",
    )
    model.add_argument(
        "--head-init-scheme",
        type=str,
        default="truncated_normal",
        choices=["truncated_normal", "uniform"],
        help="Head weight initialization",
    )
    model.add_argument(
        "--rope-init",
        type=str,
        default="truncated_normal",
        choices=["truncated_normal", "zeros"],
        help=(
            "RoPE parameter initialization for the splice junction head. "
            "'truncated_normal' (default) matches the JAX pretrained weight distribution. "
            "'zeros' replicates the original (buggy) JAX init that blocks gradient flow; "
            "use only for ablation experiments."
        ),
    )
    model.add_argument("--gradient-checkpointing", action="store_true", help="Enable gradient checkpointing")

    # Training arguments
    train = parser.add_argument_group("Training")
    train.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    train.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    train.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=DEFAULTS["gradient_accumulation_steps"],
        help="Accumulate gradients over N batches",
    )
    train.add_argument(
        "--drop-incomplete-accumulation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Drop the final per-rank microbatches when they do not fill one complete "
            "gradient-accumulation window, so every optimizer update uses the "
            "declared effective batch size (default; matches alphagenome_ft). "
            "--no-drop-incomplete-accumulation takes an undersized step instead."
        ),
    )
    train.add_argument("--lr", type=float, default=DEFAULTS["lr"], help="Learning rate")
    train.add_argument("--weight-decay", type=float, default=DEFAULTS["weight_decay"])
    train.add_argument("--warmup-steps", type=int, default=DEFAULTS["warmup_steps"])
    train.add_argument(
        "--lr-schedule",
        type=str,
        default=DEFAULTS["lr_schedule"],
        choices=["cosine", "constant", "plateau"],
    )
    train.add_argument("--plateau-factor", type=float, default=DEFAULTS["plateau_factor"],
                       help="ReduceLROnPlateau LR multiplier on plateau (lr-schedule=plateau)")
    train.add_argument("--plateau-patience", type=int, default=DEFAULTS["plateau_patience"],
                       help="ReduceLROnPlateau: epochs of no val improvement before reducing")
    train.add_argument("--plateau-min-lr", type=float, default=DEFAULTS["plateau_min_lr"],
                       help="ReduceLROnPlateau: lower bound on the learning rate")
    train.add_argument("--augment-rc", action="store_true", default=DEFAULTS["augment_rc"],
                       help="TRAIN-only reverse-complement augmentation (prob 0.5). Sequence is "
                            "reverse-complemented; targets reverse along length and swap +/- "
                            "strand pairs, from --strand-pairs or else derived from the track "
                            "strands (--track-strands / modalities.<head>.strand; i-th '+' pairs "
                            "with i-th '-'). A stranded track left unpaired is an error; "
                            "unstranded tracks reverse only. Val/test are never augmented.")
    train.add_argument("--augment-shift-bp", type=int, default=DEFAULTS["augment_shift_bp"],
                       help="TRAIN-only max random genomic shift in bp (+/-), applied identically to "
                            "all track types. 0 disables. Val/test are never shifted.")
    add_profile_loss_arguments(train)
    train.add_argument("--max-grad-norm", type=float, default=DEFAULTS["max_grad_norm"],
                       help="Clip gradients to this global norm; 0 or negative disables clipping.")
    train.add_argument(
        "--splice-num-segments",
        type=int,
        default=DEFAULTS["splice_num_segments"],
        help=(
            "Number of sequence partitions for the splice_site classification and "
            "splice_usage losses; per-partition losses are summed. Default: 1 (single "
            "global mean, as in alphagenome_research). Independent of --num-segments."
        ),
    )
    train.add_argument(
        "--junction-position-source",
        type=str,
        choices=["annotated", "predicted"],
        default="annotated",
        help=(
            "Source of splice-site positions passed to the junction head. "
            "'annotated' (default): use positions derived from STAR junction files. "
            "'predicted': derive positions from the top-k sites scored by the "
            "splice_site classification head (requires splice_site modality). "
            "See --junction-top-k / --splice-site-threshold for predicted mode and "
            "--max-splice-sites for annotated mode."
        ),
    )
    train.add_argument(
        "--max-splice-sites",
        type=int,
        default=256,
        help=(
            "Annotated mode: maximum number of STAR-derived splice sites per role "
            "(Donor+/-, Acceptor+/-); sizes/truncates the dataset positions and "
            "junction matrix. Default: 256 (matches alphagenome_ft --max-splice-sites)."
        ),
    )
    train.add_argument(
        "--junction-top-k",
        type=int,
        default=512,
        help=(
            "Predicted mode only: number of splice sites per role selected from the "
            "classification head's probabilities. Default: 512, alphagenome_research's "
            "DEFAULT_NUM_SPLICE_SITES."
        ),
    )
    train.add_argument(
        "--splice-site-threshold",
        type=float,
        default=0.1,
        help=(
            "Predicted mode only: drop selected sites whose classification probability "
            "is below this value (padded with -1). Default: 0.1, alphagenome_research's "
            "DEFAULT_SPLICE_SITE_THRESHOLD. 0 disables."
        ),
    )
    train.add_argument(
        "--junction-loss",
        type=str,
        default="normalized",
        choices=["normalized", "sparse"],
        help=(
            "Splice junction head loss (both strands are always normalized jointly). "
            "'normalized' (default) is the alphagenome_research loss: cross-entropy "
            "over eps-smoothed target and prediction ratios plus a Poisson term on "
            "totals, over all valid donor/acceptor pairs. 'sparse' applies the same "
            "loss only to donors/acceptors with at least one observed junction read."
        ),
    )
    train.add_argument("--num-workers", type=int, default=DEFAULTS["num_workers"])
    train.add_argument("--no-amp", action="store_true", help="Disable automatic mixed precision")
    train.add_argument("--track-means-samples", type=int, default=None, help="Samples for track means (default: all)")
    train.add_argument("--profile-batches", type=int, default=0, help="Profile first N batches")
    train.add_argument("--compile", action="store_true", help="Use torch.compile")
    train.add_argument(
        "--seed", type=int, default=1234,
        help="Random seed for init and train-set shuffling (default 1234, as alphagenome_ft; "
             "with matching seed/batch/device count both repos visit windows in the same order)",
    )
    train.add_argument("--eval-train-pearson", action="store_true", help="Run an eval pass on train set each epoch to compute Pearson R")
    train.add_argument("--no-val-pearson", action="store_true", default=False, help="Skip Pearson R computation during validation (faster, lower memory; use --eval-only for full metrics)")
    train.add_argument("--metrics-per-sample", action="store_true", default=False, help="Also write per-biological-sample rows to epoch_log.csv (splice_junctions and splice_usage only)")
    train.add_argument(
        "--min-alpha-juncs",
        type=int,
        default=0,
        help=(
            "Minimum junction read depth (alpha) for a splice site to contribute to the SSU "
            "loss.  Positions with 0 <= alpha < threshold are excluded to avoid training on "
            "low-confidence SSU estimates; background positions (alpha=-1) are kept with "
            "target=0 to anchor the head. 0 includes all positions. Default: 0."
        ),
    )
    train.add_argument("--eval-only", action="store_true", help="Load checkpoint and run validation metrics without training; outputs to eval_only_metrics.json")

    # Distributed/Sequence Parallel arguments
    dist = parser.add_argument_group("Distributed")
    dist.add_argument(
        "--sequence-parallel",
        action="store_true",
        help="Enable sequence parallelism (split sequence across GPUs)",
    )
    dist.add_argument(
        "--overlap-highres",
        type=int,
        default=1024,
        help="Overlap for high-resolution (1bp) sequence splits. Low-resolution overlap is computed as overlap_highres // 128.",
    )

    # Logging arguments
    log = parser.add_argument_group("Logging")
    log.add_argument("--wandb", action="store_true", help="Enable W&B logging")
    log.add_argument("--wandb-project", type=str, default=DEFAULTS["wandb_project"])
    log.add_argument("--wandb-entity", type=str, default=None)
    log.add_argument("--log-every", type=int, default=DEFAULTS["log_every"])

    # Output arguments
    out = parser.add_argument_group("Output")
    out.add_argument("--output-dir", type=str, default=DEFAULTS["output_dir"])
    out.add_argument("--run-name", type=str, default=None)
    out.add_argument("--save-every", type=int, default=DEFAULTS["save_every"])
    out.add_argument("--save-every-steps", type=int, default=None, help="Save preemption checkpoint every N optimizer steps (None = disabled)")
    out.add_argument("--no-save-checkpoints", action="store_true", help="Skip saving model checkpoints (keeps logs/config)")

    # Resume arguments
    resume = parser.add_argument_group("Resume / Checkpointing")
    resume.add_argument(
        "--resume",
        type=str,
        default="auto",
        help=(
            "'auto' (default): resume from the latest checkpoint in "
            "<output-dir>/<run-name> if one exists, else start fresh; 'none': always "
            "start fresh; or an explicit checkpoint path. Matches alphagenome_ft."
        ),
    )
    resume.add_argument(
        "--save-delta",
        action="store_true",
        help="Save delta checkpoints (adapter + head weights only, much smaller) "
             "for both best-model and per-epoch saves, alongside full checkpoints.",
    )
    resume.add_argument(
        "--no-full-checkpoint",
        action="store_true",
        help="Skip writing full checkpoints (best_model.pth, checkpoint_epoch*.pth). "
             "Requires --save-delta so the run still produces loadable checkpoints.",
    )
    resume.add_argument(
        "--export-transfer-config",
        type=str,
        default=None,
        metavar="PATH",
        help="Export TransferConfig to JSON file at end of training. "
             "Useful for loading full checkpoints in predict scripts.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the standalone finetuning parser."""
    parser = argparse.ArgumentParser(
        description="Unified AlphaGenome training script",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_finetune_arguments(parser)
    return parser


def postprocess_args(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    tokens: list[str],
) -> argparse.Namespace:
    """Validate *args*, merge any YAML config, and derive the training fields.

    *tokens* is the raw argument list; it is used to decide which flags were
    passed explicitly, since those take precedence over the YAML config.
    *parser* is used to report errors against the parser the user invoked.
    """
    cli_flags = {
        token.split("=", 1)[0]
        for token in tokens
        if token.startswith("--")
    }

    def _load_yaml_config(path: str) -> dict[str, Any]:
        try:
            import yaml
        except ImportError:
            parser.error("YAML config support requires PyYAML (`pip install pyyaml`).")
        config_path = Path(path)
        if not config_path.exists():
            parser.error(f"Config file not found: {config_path}")
        with config_path.open() as f:
            data = yaml.safe_load(f)
        if data is None:
            return {}
        if not isinstance(data, dict):
            parser.error("YAML config root must be a mapping/dictionary")
        return data

    def _parse_resolutions_value(value: Any, context: str) -> tuple[int, ...]:
        if isinstance(value, bool):
            parser.error(f"Invalid resolutions for {context}: {value!r}")
        if isinstance(value, int):
            parsed = (int(value),)
        elif isinstance(value, str):
            parsed = tuple(int(r.strip()) for r in value.split(",") if r.strip())
        elif isinstance(value, (list, tuple)):
            if any(isinstance(r, bool) for r in value):
                parser.error(f"Invalid resolutions for {context}: {value!r}")
            parsed = tuple(int(r) for r in value)
        else:
            parser.error(f"Invalid resolutions for {context}: {value!r}")
        if not parsed:
            parser.error(f"Empty resolutions for {context}")
        if set(parsed) - {1, 128} or len(set(parsed)) != len(parsed):
            parser.error(f"Expected distinct resolutions from 1 and 128 for {context}")
        return parsed

    def _apply_config_scalar(attr: str, config: dict[str, Any], key: str | None = None) -> None:
        flag = f"--{attr.replace('_', '-')}"
        if flag in cli_flags or f"--no-{flag[2:]}" in cli_flags:
            return
        config_key = key or attr
        if config_key in config and config[config_key] is not None:
            setattr(args, attr, config[config_key])

    def _parse_weight_overrides(raw: Any) -> dict[str, float]:
        if raw is None:
            return {}
        if isinstance(raw, dict):
            return {str(k): float(v) for k, v in raw.items()}
        if isinstance(raw, str):
            out: dict[str, float] = {}
            for item in raw.split(","):
                item = item.strip()
                if not item:
                    continue
                if ":" not in item:
                    parser.error("Weights must be specified as modality:weight pairs")
                mod, weight = item.split(":", 1)
                out[mod.strip()] = float(weight.strip())
            return out
        parser.error("Task weights in config must be a dict or comma-separated string")

    config_data = _load_yaml_config(args.config) if args.config else {}
    args.config_data = config_data
    args.config_path = args.config

    # Scalar config values (CLI wins)
    for attr in (
        "mode",
        "genome",
        "train_bed",
        "val_bed",
        "sequence_length",
        "resolutions",
        "cache_genome",
        "cache_signals",
        "max_io_workers",
        "pretrained_weights",
        "init_weights",
        "lora_rank",
        "lora_alpha",
        "lora_targets",
        "locon_rank",
        "locon_alpha",
        "locon_targets",
        "dtype",
        "head_init_scheme",
        "gradient_checkpointing",
        "epochs",
        "batch_size",
        "gradient_accumulation_steps",
        "drop_incomplete_accumulation",
        "lr",
        "weight_decay",
        "warmup_steps",
        "lr_schedule",
        "plateau_factor",
        "plateau_patience",
        "plateau_min_lr",
        "augment_rc",
        "augment_shift_bp",
        "positional_weight",
        "count_weight",
        "max_grad_norm",
        "num_segments",
        "splice_num_segments",
        "min_segment_size",
        "num_workers",
        "track_means_samples",
        "profile_batches",
        "compile",
        "seed",
        "wandb",
        "wandb_project",
        "wandb_entity",
        "log_every",
        "output_dir",
        "run_name",
        "save_every",
        "resume",
        "save_delta",
        "no_full_checkpoint",
        "no_save_checkpoints",
        "export_transfer_config",
        "modality_weights",
        "track_metadata",
        "gtf",
        "track_strands",
        "gene_loss_weight",
        "gene_cross_track_weight",
        "gene_expr_annotation",
        "organism",
        "sequence_parallel",
        "overlap_highres",
    ):
        _apply_config_scalar(attr, config_data)

    if "--gene-expr-eval" not in cli_flags and "gene_expr_eval" in config_data:
        args.gene_expr_eval = bool(config_data["gene_expr_eval"])

    # Checkpoint-shape validation runs *after* the merge: `save_delta`,
    # `no_full_checkpoint` and `mode` can all arrive from the YAML config, so
    # validating earlier would inspect pre-merge values and let an invalid
    # config through.
    if args.no_full_checkpoint and not args.save_delta:
        parser.error(
            "--no-full-checkpoint requires --save-delta (otherwise the run "
            "would produce no loadable checkpoints)."
        )
    if args.save_delta and args.mode == "full":
        parser.error(
            "--save-delta cannot be used with --mode full: delta checkpoints "
            "only store adapter/head/norm weights, so they would omit all "
            "fine-tuning updates to the trunk."
        )

    # Boolean aliases / migration-friendly keys
    if "--no-amp" not in cli_flags:
        if "use_amp" in config_data:
            args.no_amp = not bool(config_data["use_amp"])
        elif "no_amp" in config_data:
            args.no_amp = bool(config_data["no_amp"])

    if "--cache-genome" not in cli_flags and "--cache-signals" not in cli_flags:
        if bool(config_data.get("no_cache", False)):
            args.cache_genome = False
            args.cache_signals = False

    requested_resolutions = (
        _parse_resolutions_value(args.resolutions, "global resolutions")
        if args.resolutions is not None else None
    )
    if args.num_segments is not None and args.num_segments <= 0:
        parser.error("--num-segments must be positive")
    if args.min_segment_size is not None and args.min_segment_size <= 0:
        parser.error("--min-segment-size must be positive")

    raw_modalities = config_data.get("modalities", {}) or {}
    if not isinstance(raw_modalities, dict):
        parser.error("Config key 'modalities' must be a mapping of modality -> settings")

    modality_specs: dict[str, dict[str, Any]] = {}
    for modality, mod_cfg in raw_modalities.items():
        if modality not in MODALITY_CONFIGS and modality not in SPLICE_MODALITIES:
            parser.error(f"Unknown modality in config: {modality}")
        if not isinstance(mod_cfg, dict):
            parser.error(f"modalities.{modality} must be a mapping")
        spec: dict[str, Any] = {}
        if "bigwig" in mod_cfg and mod_cfg["bigwig"] is not None:
            bigwigs = mod_cfg["bigwig"]
            if isinstance(bigwigs, str):
                bigwigs = [bigwigs]
            if not isinstance(bigwigs, list):
                parser.error(f"modalities.{modality}.bigwig must be a string or list")
            spec["bigwig"] = [str(p) for p in bigwigs]
        if "resolutions" in mod_cfg and mod_cfg["resolutions"] is not None:
            spec["resolutions"] = _parse_resolutions_value(
                mod_cfg["resolutions"], f"modalities.{modality}.resolutions"
            )
        if "task_weight" in mod_cfg and mod_cfg["task_weight"] is not None:
            spec["task_weight"] = float(mod_cfg["task_weight"])
        if "strand" in mod_cfg and mod_cfg["strand"] is not None:
            strand_val = mod_cfg["strand"]
            if isinstance(strand_val, list):
                strand_val = "".join(str(s) for s in strand_val)
            elif not isinstance(strand_val, str):
                parser.error(
                    f"modalities.{modality}.strand must be a string of "
                    f"+/-/. characters or a list, got {type(strand_val).__name__}"
                )
            spec["strand"] = strand_val
        if "strand_pairs" in mod_cfg and mod_cfg["strand_pairs"] is not None:
            spec["strand_pairs"] = mod_cfg["strand_pairs"]
        modality_specs[modality] = spec

    cli_modality_to_bigwigs: dict[str, list[str]] = {}
    if args.bigwigs is not None:
        if args.modalities is None:
            parser.error(
                "--modality is required when --bigwig is provided. "
                f"Pass one of: {sorted(MODALITY_CONFIGS.keys())}."
            )
        # Splice modalities (splice_site, splice_usage, splice_junctions) do not
        # take --bigwig -- they use --star-junctions/--ssu instead. A single
        # --modality entry may bundle several splice sub-modalities via commas
        # (e.g. 'splice_site,splice_usage,splice_junctions') to share one
        # --star-junctions/--ssu group; only genomic (bigwig-backed) entries
        # are counted against --bigwig groups here.
        genomic_modality_count = sum(
            1 for m in args.modalities if not any(s in SPLICE_MODALITIES for s in m.split(","))
        )
        if genomic_modality_count != len(args.bigwigs):
            parser.error(
                f"Number of genomic --modality entries ({genomic_modality_count}) must match "
                f"number of --bigwig groups ({len(args.bigwigs)}). Splice modalities "
                "(splice_site, splice_usage, splice_junctions) do not require --bigwig."
            )
        bigwig_idx = 0
        for modality_entry in args.modalities:
            sub_mods = [m.strip() for m in modality_entry.split(",")]
            is_genomic = not any(m in SPLICE_MODALITIES for m in sub_mods)
            if is_genomic:
                if bigwig_idx >= len(args.bigwigs):
                    parser.error(f"Not enough --bigwig groups for modality {modality_entry}")
                for sub_mod in sub_mods:
                    if sub_mod in cli_modality_to_bigwigs:
                        parser.error(f"Duplicate modality: {sub_mod}")
                    cli_modality_to_bigwigs[sub_mod] = args.bigwigs[bigwig_idx]
                bigwig_idx += 1
    elif args.modalities is not None and "--modality" in cli_flags:
        if any(any(s in SPLICE_MODALITIES for s in m.split(",")) for m in args.modalities):
            pass  # splice-only modalities are allowed without --bigwig
        else:
            parser.error("--modality requires matching --bigwig entries")

    for modality, bigwigs in cli_modality_to_bigwigs.items():
        merged = dict(modality_specs.get(modality, {}))
        merged["bigwig"] = list(bigwigs)
        modality_specs[modality] = merged

    # Preserve original CLI modality entries (which may be comma-separated
    # splice groups); add any config-only (genomic) modalities not on the CLI.
    cli_modalities = list(args.modalities or [])
    config_only_modalities = [
        m for m in modality_specs
        if m not in cli_modality_to_bigwigs
        and m not in {s.strip() for entry in cli_modalities for s in entry.split(",")}
    ]
    cli_modalities.extend(config_only_modalities)

    args.modalities = cli_modalities if cli_modalities else list(modality_specs.keys())
    if not args.modalities:
        parser.error("--bigwig is required (or provide modalities in --config)")

    # Required scalar args after config merge
    for flag, value in (
        ("--genome", args.genome),
        ("--train-bed", args.train_bed),
        ("--val-bed", args.val_bed),
        ("--pretrained-weights", args.pretrained_weights),
    ):
        if not value:
            parser.error(f"{flag} is required (or provide it in --config)")

    cli_strand_pairs = _parse_cli_strand_pairs(args.strand_pairs, args.modalities, parser)

    args.modality_to_bigwigs = {}
    args.modality_resolutions = {}
    args.defaulted_resolutions = []
    args.modality_weight_dict = {}
    args.modality_strands: dict[str, str] = {}
    args.modality_strand_pairs = {}
    args.modality_to_star_junctions: dict[str, list[str]] = {}
    args.modality_to_ssu_files: dict[str, list[str] | None] = {}

    # Expand comma-separated modality entries: "splice_site,splice_junctions"
    # -> ["splice_site", "splice_junctions"]. All sub-modalities from one entry
    # share the same --star-junctions/--ssu group (matched by entry order).
    flat_modalities: list[str] = []
    flat_modality_specs: dict[str, dict[str, Any]] = {}
    junc_group_idx = 0
    for mod_entry in args.modalities:
        sub_mods = [m.strip() for m in mod_entry.split(",")]
        spec = modality_specs.get(mod_entry, {})
        junc_group = None
        ssu_group = None
        if any(m in SPLICE_MODALITIES for m in sub_mods):
            star_junction_groups = args.star_junctions or []
            ssu_groups = args.ssu or []
            if junc_group_idx < len(star_junction_groups):
                junc_group = star_junction_groups[junc_group_idx]
            if junc_group_idx < len(ssu_groups):
                ssu_group = ssu_groups[junc_group_idx]
            junc_group_idx += 1
        for sub_mod in sub_mods:
            flat_modalities.append(sub_mod)
            flat_modality_specs[sub_mod] = {**spec, "junc_group": junc_group, "ssu_group": ssu_group}
    args.modalities = flat_modalities

    splice_requested = [m for m in args.modalities if m in SPLICE_MODALITIES]
    if splice_requested and (args.augment_rc or args.augment_shift_bp):
        parser.error(
            "--augment-rc / --augment-shift-bp are not supported with splice modalities "
            f"({', '.join(splice_requested)}): their targets are not shifted or "
            "reverse-complemented."
        )

    for modality in args.modalities:
        spec = flat_modality_specs.get(modality, modality_specs.get(modality, {}))
        junc_group = spec.get("junc_group")
        ssu_group = spec.get("ssu_group")
        if modality in SPLICE_MODALITIES:
            # Splice modalities require junction files (no BigWig required).
            if junc_group is None:
                parser.error(f"Modality '{modality}' requires --star-junctions files.")
            args.modality_to_star_junctions[modality] = junc_group
            args.modality_to_ssu_files[modality] = ssu_group  # None if not provided
            args.modality_to_bigwigs[modality] = []
        else:
            if "bigwig" not in spec or not spec["bigwig"]:
                parser.error(f"No bigwig files specified for modality '{modality}'")
            args.modality_to_bigwigs[modality] = list(spec["bigwig"])
        if modality in SPLICE_MODALITIES:
            selected = spec.get("resolutions", (1,))
            if args.mode == "encoder-only":
                selected = (128,)
        else:
            defaults = MODALITY_CONFIGS[modality].resolutions
            selected = spec.get("resolutions", requested_resolutions or defaults)
            if args.mode == "encoder-only":
                selected = (128,)
            elif requested_resolutions is None and "resolutions" not in spec:
                args.defaulted_resolutions.append(modality)
        args.modality_resolutions[modality] = selected
        args.modality_weight_dict[modality] = float(spec.get("task_weight", 1.0))
        if modality in SPLICE_MODALITIES:
            # Strand/strand-pairs config only applies to bigwig-backed tracks.
            continue
        if spec.get("strand"):
            # str ('+-+-') or a YAML list (['+','-',...]); normalized below.
            args.modality_strands[modality] = spec["strand"]
        # CLI --strand-pairs overrides per-modality config 'strand_pairs'.
        raw_pairs = cli_strand_pairs.get(modality, spec.get("strand_pairs"))
        args.modality_strand_pairs[modality] = _normalize_strand_pairs(
            raw_pairs, len(args.modality_to_bigwigs[modality]), modality, parser
        )

    update_global_resolutions(args)

    # `--track-strands` CLI flag overrides any YAML strand for rna_seq.
    if args.track_strands:
        if "rna_seq" not in args.modality_to_bigwigs:
            parser.error(
                "--track-strands is only meaningful with --modality rna_seq, "
                f"but modalities are: {sorted(args.modality_to_bigwigs)}"
            )
        args.modality_strands["rna_seq"] = args.track_strands

    # Normalize and validate strand specs. Accept a compact string ('+-+-.-'),
    # a comma/whitespace-separated string ('+,-,+,-,.,-' or '+ - + - . -'), or a
    # YAML list of chars (['+','-','+','-']). After coercing to a bare string,
    # exactly one char per bigwig, each in {+, -, .}.
    def _normalize_strand_string(s: str | Sequence[str]) -> str:
        if not isinstance(s, str):
            s = "".join(str(c) for c in s)
        return "".join(c for c in s if c not in ", \t")

    for modality, strands in list(args.modality_strands.items()):
        strands = _normalize_strand_string(strands)
        args.modality_strands[modality] = strands
        n_bw = len(args.modality_to_bigwigs[modality])
        if len(strands) != n_bw:
            parser.error(
                f"strand string for modality '{modality}' has {len(strands)} "
                f"strand chars but there are {n_bw} bigwigs"
            )
        invalid = sorted({c for c in strands if c not in "+-."})
        if invalid:
            parser.error(
                f"strand string for '{modality}' contains invalid chars "
                f"{invalid}; allowed: '+', '-', '.'"
            )

    # Sequence parallelism shards one sample across ranks, but each rank draws its
    # own augmentation, so the shards would come from different windows / strands.
    if getattr(args, "sequence_parallel", False) and (args.augment_rc or args.augment_shift_bp):
        parser.error(
            "--augment-rc / --augment-shift-bp are not supported with --sequence-parallel: "
            "each rank would draw a different shift/reverse-complement for the same sample"
        )

    # Validate gene-LFC config consistency.
    if args.gene_loss_weight > 0:
        if not args.gene_gtf:
            parser.error("--gene-loss-weight > 0 requires --gene-gtf")
        if "rna_seq" not in args.modality_to_bigwigs:
            parser.error(
                "--gene-loss-weight > 0 requires rna_seq in --modality / config; "
                f"got modalities: {sorted(args.modality_to_bigwigs)}"
            )
        if "rna_seq" not in args.modality_strands:
            parser.error(
                "--gene-loss-weight > 0 requires per-track strand info for "
                "rna_seq. Pass --track-strands or set "
                "modalities.rna_seq.strand in the config."
            )

    # Validate gene-expression-eval config consistency.
    if getattr(args, "gene_expr_eval", False):
        if not (args.gene_expr_annotation or args.gene_gtf):
            parser.error(
                "--gene-expr-eval requires an annotation with exon rows: pass "
                "--gene-expr-annotation (parquet/GTF) or --gene-gtf."
            )
        if "rna_seq" not in args.modality_to_bigwigs:
            parser.error(
                "--gene-expr-eval requires rna_seq in --modality / config; "
                f"got modalities: {sorted(args.modality_to_bigwigs)}"
            )
        if "rna_seq" not in args.modality_strands:
            parser.error(
                "--gene-expr-eval requires per-track strand info for rna_seq "
                "(sense-strand matching). Pass --track-strands or set "
                "modalities.rna_seq.strand in the config."
            )

    if "--modality-weights" not in cli_flags:
        for mod, weight in _parse_weight_overrides(
            config_data.get("modality_weights", config_data.get("task_weights"))
        ).items():
            if mod not in args.modality_to_bigwigs:
                parser.error(f"Unknown modality in config task weights: {mod}")
            args.modality_weight_dict[mod] = weight

    if args.modality_weights:
        for item in args.modality_weights.split(","):
            item = item.strip()
            if not item:
                continue
            if ":" not in item:
                parser.error("Each --modality-weights item must be 'modality:weight'")
            mod, weight = item.split(":", 1)
            mod = mod.strip()
            if mod not in args.modality_to_bigwigs:
                parser.error(f"Unknown modality in --modality-weights: {mod}")
            args.modality_weight_dict[mod] = float(weight.strip())

    # Parse --pretrained-head-samples: comma-separated 'modality:idx' pairs.
    # idx is either a single int (broadcast) or '|'-separated ints (per-track).
    if args.pretrained_head_samples is None and "splice_site" in args.modalities:
        # Default (matches alphagenome_ft): start splice_site from the pretrained
        # 5-class head. Only applied when that head exists, so non-splice runs
        # are unaffected.
        args.pretrained_head_samples = "splice_site:0"
    args.pretrained_head_sample_dict: dict[str, int | list[int | None] | None] = {}
    if args.pretrained_head_samples:
        for item in args.pretrained_head_samples.split(","):
            item = item.strip()
            if not item:
                continue
            if ":" in item:
                modality, idx_str = item.rsplit(":", 1)
            else:
                modality, idx_str = item, "0"
            modality = modality.strip()
            try:
                if "|" in idx_str:
                    def _parse_idx(x):
                        x = x.strip()
                        return None if x.upper() == "NA" else int(x)
                    args.pretrained_head_sample_dict[modality] = [_parse_idx(x) for x in idx_str.split("|")]
                else:
                    args.pretrained_head_sample_dict[modality] = None if idx_str.strip().upper() == "NA" else int(idx_str)
            except ValueError:
                parser.error(
                    f"--pretrained-head-samples: invalid index '{idx_str}' in '{item}', "
                    f"expected integer, 'NA', or '|'-separated integers/NAs."
                )

    args.is_multimodal = len(args.modalities) > 1

    # We need the splice site classification head to derive junction positions.
    if args.junction_position_source == "predicted":
        all_modalities = {m for group in args.modalities for m in group.split(",")}
        if "splice_site" not in all_modalities:
            parser.error(
                "--junction-position-source=predicted requires the 'splice_site' modality "
                "so the classification head is available to score positions."
            )

    return args


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = build_parser()
    args = parser.parse_args(argv)
    tokens = list(argv) if argv is not None else sys.argv[1:]
    return postprocess_args(args, parser, tokens)
