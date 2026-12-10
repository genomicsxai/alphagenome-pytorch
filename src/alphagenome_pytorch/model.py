from __future__ import annotations

from typing import Optional, Tuple, Union
from pathlib import Path
import warnings

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from . import layers, convolutions, attention, embeddings, heads
from .config import DtypePolicy
from .named_outputs import NamedOutputs, TrackMetadataCatalog
from alphagenome_pytorch.utils.splicing import generate_splice_site_positions


# --- Sequence-length constraints (imposed by the encoder/decoder + pair path) ---
# Two geometry constraints stack, and the tighter one binds:
#   1. Encoder/decoder: the encoder halves the sequence 7 times (one initial pool
#      + six DownResBlocks) down to 128 bp trunk bins, and the decoder rebuilds
#      full resolution through U-Net skips. That alone requires a multiple of 128.
#   2. Transformer pair path: SequenceToPairBlock pools the 128 bp trunk by a
#      further factor of 16, and AttentionBiasBlock expands the resulting bias
#      back by 16 (``repeat_interleave``). Those two steps only realign when the
#      trunk length is a multiple of 16 — i.e. the *input* length is a multiple
#      of 128 * 16 = 2048. The pair path runs on every transformer block and its
#      bias is added to the main attention logits, so a length that is a multiple
#      of 128 but NOT of 2048 crashes the forward pass (shape mismatch in the
#      attention bias / value matmul) for *all* outputs, not just contact maps.
# The binding constraint is therefore a multiple of 2048. The model was trained
# on windows up to 1 Mb; longer is untested.
#
# This is the single source of truth for the constraint — the serving layer and
# the predict CLI both call ``validate_sequence_length``, so relaxing or
# tightening the rule (e.g. a new max) is a one-line change here.
SEQUENCE_LENGTH_BIN = 128  # 2**7, from the encoder's seven pooling stages
PAIR_POOL_FACTOR = 16  # extra pooling in SequenceToPairBlock / AttentionBiasBlock
SEQUENCE_LENGTH_MULTIPLE = SEQUENCE_LENGTH_BIN * PAIR_POOL_FACTOR  # 2048
MIN_SEQUENCE_LENGTH = SEQUENCE_LENGTH_MULTIPLE  # one pair bin (16 trunk bins)
MAX_SEQUENCE_LENGTH = 2 ** 20  # 1_048_576 — trained ceiling


def validate_sequence_length(length: int) -> None:
    """Raise ``ValueError`` unless ``length`` is one the model can process.

    Valid lengths are multiples of :data:`SEQUENCE_LENGTH_MULTIPLE` (2048) within
    ``[MIN_SEQUENCE_LENGTH, MAX_SEQUENCE_LENGTH]``. The 2048 bp granularity comes
    from the transformer's pair path, which pools the 128 bp trunk by 16 and
    expands the attention bias back by 16; a length that is a multiple of 128 but
    not of 2048 desynchronises those steps and crashes the forward pass (see the
    module-level note above). At the 2048 bp minimum the contact-map grid is 1x1;
    track outputs are unaffected.
    """
    if (
        length < MIN_SEQUENCE_LENGTH
        or length > MAX_SEQUENCE_LENGTH
        or length % SEQUENCE_LENGTH_MULTIPLE != 0
    ):
        raise ValueError(
            f"Sequence length {length} not supported. Length must be a multiple "
            f"of {SEQUENCE_LENGTH_MULTIPLE} within "
            f"[{MIN_SEQUENCE_LENGTH}, {MAX_SEQUENCE_LENGTH}]."
        )


class SequenceEncoder(nn.Module):
    """Encodes DNA sequence to trunk representation. Outputs NCL format (B, C, S)."""

    def __init__(self):
        super().__init__()
        self.gradient_checkpointing = False
        self.dna_embedder = convolutions.DnaEmbedder()

        self.down_blocks = nn.ModuleList()
        in_channels = 768  # Initial output from embedder

        # 6 blocks: bin sizes 2, 4, 8, 16, 32, 64
        self.bin_sizes = [2, 4, 8, 16, 32, 64]
        for _ in self.bin_sizes:
            self.down_blocks.append(convolutions.DownResBlock(in_channels))
            in_channels += 128

        self.pools = nn.ModuleList(
            [layers.Pool1d(kernel_size=2) for _ in range(len(self.bin_sizes) + 1)]
        )

    def forward(self, x):
        # x input: (B, S, 4) from user - NLC format
        x = x.transpose(1, 2)  # → (B, 4, S) NCL format

        intermediates = {}
        x = self.dna_embedder(x)
        intermediates['bin_size_1'] = x
        x = self.pools[0](x)

        for i, block in enumerate(self.down_blocks):
            if self.gradient_checkpointing and torch.is_grad_enabled():
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
            bin_size = self.bin_sizes[i]
            intermediates[f'bin_size_{bin_size}'] = x
            x = self.pools[i + 1](x)

        # x: (B, 1536, 1024), intermediates: all NCL
        return x, intermediates

class SequenceDecoder(nn.Module):
    """Decodes trunk to full resolution. Operates on NCL format (B, C, S)."""

    def __init__(self):
        super().__init__()
        self.gradient_checkpointing = False

        # bin sizes: 64, 32, 16, 8, 4, 2, 1
        self.bin_sizes = [64, 32, 16, 8, 4, 2, 1]

        # Channel sizes from encoder:
        # 1: 768, 2: 896, 4: 1024, 8: 1152, 16: 1280, 32: 1408, 64: 1536
        self.up_blocks = nn.ModuleList()
        current_channels = 1536

        skip_channels_map = {
            64: 1536, 32: 1408, 16: 1280, 8: 1152, 4: 1024, 2: 896, 1: 768
        }

        for bin_size in self.bin_sizes:
            skip_ch = skip_channels_map[bin_size]
            self.up_blocks.append(convolutions.UpResBlock(
                in_channels=current_channels, skip_channels=skip_ch
            ))
            current_channels = skip_ch

    def forward(self, x, intermediates):
        # x: (B, C, S) - NCL format
        for i, bin_size in enumerate(self.bin_sizes):
            block = self.up_blocks[i]
            skip = intermediates.pop(f'bin_size_{bin_size}')
            if self.gradient_checkpointing and torch.is_grad_enabled():
                x = checkpoint(block, x, skip, use_reentrant=False)
            else:
                x = block(x, skip)
            del skip
        return x  # (B, 768, S) - NCL format

class TransformerTower(nn.Module):
    """Transformer tower. Operates on NLC format (B, S, C) - native for attention."""

    def __init__(self, d_model):
        super().__init__()
        self.gradient_checkpointing = False
        self.blocks = nn.ModuleList()
        # 9 blocks
        for i in range(9):
            is_even = (i % 2 == 0)
            pair_update = attention.PairUpdateBlock(d_model) if is_even else None

            # Layer components
            attn_bias = attention.AttentionBiasBlock(pair_dim=128)
            mha = attention.MHABlock(d_model)
            mlp = attention.MLPBlock(d_model)

            self.blocks.append(nn.ModuleDict({
                'pair_update': pair_update,
                'attn_bias': attn_bias,
                'mha': mha,
                'mlp': mlp
            }))

    def _forward_block(self, block, x, pair_x, compute_dtype):
        if block['pair_update'] is not None:
            pair_x = block['pair_update'](x, pair_x, compute_dtype=compute_dtype)
        mha_bias = block['attn_bias'](pair_x)
        x = x + block['mha'](x, mha_bias, compute_dtype=compute_dtype)
        x = x + block['mlp'](x)
        return x, pair_x

    def forward(self, x, compute_dtype=None):
        # x: (B, S, D)
        pair_x = None

        for block in self.blocks:
            if self.gradient_checkpointing and torch.is_grad_enabled():
                x, pair_x = checkpoint(
                    self._forward_block, block, x, pair_x, compute_dtype,
                    use_reentrant=False,
                )
            else:
                x, pair_x = self._forward_block(block, x, pair_x, compute_dtype)

        return x, pair_x

class AlphaGenome(nn.Module):
    """Main AlphaGenome model for genomic sequence analysis.

    Matches JAX: alphagenome_research.model.model.AlphaGenome

    The model predicts various genomic tracks (ATAC, DNASE, CAGE, etc.) and
    contact maps from DNA sequences.

    Note that by default we include the splicing heads.

    Args:
        num_organisms: Number of organisms (default 2: human, mouse).
        dtype_policy: DtypePolicy controlling precision for params/compute/output.
                      Use DtypePolicy.full_float32() for safe defaults (works everywhere).
                      Use DtypePolicy.mixed_precision() for JAX-matching bfloat16 compute.
                      Defaults to DtypePolicy.full_float32() if not specified.
        track_means_dict: Optional dict mapping head names to track_means tensors.
                          Not needed if loading weights from convert_weights.py, which
                          bundles track_means into the weights file.
        gradient_checkpointing: If True, enable gradient checkpointing in the
                                encoder and decoder to reduce memory usage during
                                training at the cost of additional compute.

    Example:
        from alphagenome_pytorch import AlphaGenome
        from alphagenome_pytorch.config import DtypePolicy

        # Load pretrained model (recommended):
        model = AlphaGenome.from_pretrained('model.pth', device='cuda')

        # Or using load_state_dict directly:
        model = AlphaGenome()
        model.load_state_dict(torch.load('model.pth', weights_only=True))
        model.cuda()

        # JAX-matching mixed precision (bfloat16 compute):
        model = AlphaGenome.from_pretrained(
            'model.pth',
            dtype_policy=DtypePolicy.mixed_precision(),
        )
    """
    def __init__(
        self,
        num_organisms: int = 2,
        dtype_policy: Optional[DtypePolicy] = None,
        track_means_dict: Optional[dict] = None,
        gradient_checkpointing: bool = False,
        rope_init: str = "truncated_normal",
    ):
        """Initialize AlphaGenome model."""
        super().__init__()
        self.num_organisms = num_organisms
        track_means_dict = track_means_dict or {}

        # Set dtype policy (default: full float32, works everywhere)
        self.dtype_policy = dtype_policy if dtype_policy is not None else DtypePolicy.default()

        self.encoder = SequenceEncoder()
        self.encoder.gradient_checkpointing = gradient_checkpointing

        # Architecture dimension constants
        TRUNK_DIM = 1536           # Encoder output / transformer dimension
        EMBEDDING_128BP_DIM = 3072 # 128bp output embedder dimension
        DECODER_DIM = 768          # Decoder output / 1bp embedder input dimension

        self.organism_embed = nn.Embedding(num_organisms, TRUNK_DIM)
        
        self.tower = TransformerTower(d_model=TRUNK_DIM)
        self.tower.gradient_checkpointing = gradient_checkpointing
        self.decoder = SequenceDecoder()
        self.decoder.gradient_checkpointing = gradient_checkpointing

        # Output Embedders - all NCL format
        # Trunk (1536) -> 128bp Embeddings (3072)
        self.embedder_128bp = embeddings.OutputEmbedder(
            in_channels=TRUNK_DIM,
            out_channels=EMBEDDING_128BP_DIM,
            num_organisms=num_organisms,
        )

        # Decoder (768) + Skip (3072) -> 1bp Embeddings (1536)
        self.embedder_1bp = embeddings.OutputEmbedder(
            in_channels=DECODER_DIM,
            out_channels=TRUNK_DIM,
            num_organisms=num_organisms,
        )
        # Skip projection: Conv1d for NCL format
        self.embedder_1bp.project_skip = nn.Conv1d(
            EMBEDDING_128BP_DIM,
            TRUNK_DIM,
            kernel_size=1,
            bias=False,
        )
        
        # Pair Embedder
        self.embedder_pair = embeddings.OutputPair(dim=128, num_organisms=num_organisms)
        
        # Heads
        # We replace placeholders with specific named heads matching JAX reference.
        # Resolutions: Most use [1, 128], some use only [128].
        
        self.heads = nn.ModuleDict()

        # Embedding dimensions per resolution (single source of truth)
        _EMBEDDING_DIMS = {1: TRUNK_DIM, 128: EMBEDDING_128BP_DIM}

        # Helper to simplify head creation
        def add_head(name, num_tracks, resolutions=(1, 128), apply_squashing=False):
            # Get track_means from dict if provided
            track_means = track_means_dict.get(name, None)
            self.heads[name] = heads.GenomeTracksHead(
                in_channels=_EMBEDDING_DIMS,
                num_tracks=num_tracks,
                resolutions=resolutions,
                num_organisms=num_organisms,
                apply_squashing=apply_squashing,
                track_means=track_means,
            )

        # Standard Heads Config (from reference heads.py)
        # apply_squashing is True only for RNA_SEQ
        add_head('atac', 256, [1, 128], apply_squashing=False)
        add_head('dnase', 384, [1, 128], apply_squashing=False)
        add_head('procap', 128, [1, 128], apply_squashing=False)
        add_head('cage', 640, [1, 128], apply_squashing=False)
        add_head('rna_seq', 768, [1, 128], apply_squashing=True)
        add_head('chip_tf', 1664, [128], apply_squashing=False)
        add_head('chip_histone', 1152, [128], apply_squashing=False)

        # Contact Maps Head (from pair embeddings)
        self.contact_maps_head = heads.ContactMapsHead(
            in_features=heads.PAIR_EMBEDDING_DIM,
            num_tracks=heads.CONTACT_MAPS_OUTPUT_TRACKS,
            num_organisms=num_organisms,
        )

        # Splice heads have different structure (Single resolution usually or specific logic)
        # reference: SpliceSitesClassificationHead, SpliceSitesUsageHead, SpliceSitesJunctionHead
        if num_organisms == 1:
            splice_usage_tracks_per_organism = (734,)
            splice_junction_tracks_per_organism = (367,)
        elif num_organisms == 2:
            # Human/mouse defaults matching the current pretrained setup.
            splice_usage_tracks_per_organism = (734, 180)
            splice_junction_tracks_per_organism = (367, 367)
        else:
            warnings.warn(
                "AlphaGenome currently only supports num_organisms in {1, 2}. "
                "For now, splicing heads use hardcoded human/mouse track configs."
            )

        self.splice_sites_classification_head = heads.SpliceSitesClassificationHead(
            in_channels=TRUNK_DIM, num_organisms=num_organisms
        )
        self.splice_sites_usage_head = heads.SpliceSitesUsageHead(
            in_channels=TRUNK_DIM,
            num_output_tracks=max(splice_usage_tracks_per_organism),
            num_organisms=num_organisms,
            num_tracks_per_organism=splice_usage_tracks_per_organism,
        )
        self.splice_sites_junction_head = heads.SpliceSitesJunctionHead(
            in_channels=TRUNK_DIM,
            hidden_dim=DECODER_DIM,
            num_tissues=max(splice_junction_tracks_per_organism),
            num_organisms=num_organisms,
            num_tracks_per_organism=splice_junction_tracks_per_organism,
            rope_init=rope_init,
        )

        self._track_metadata_catalog: TrackMetadataCatalog | None = None

        # Convert model parameters to params_dtype
        # JAX keeps params in float32 even when computing in bfloat16
        if self.dtype_policy.params_dtype != torch.float32:
            self.to(self.dtype_policy.params_dtype)

    @classmethod
    def from_pretrained(
        cls,
        path: Union[str, Path],
        dtype_policy: Optional[DtypePolicy] = None,
        device: Optional[Union[str, torch.device]] = None,
        **kwargs,
    ) -> "AlphaGenome":
        """Load a pretrained AlphaGenome model from a weights file.

        Args:
            path: Path to the weights file (.pth) created by convert_weights.py.
            dtype_policy: DtypePolicy for precision control. Defaults to DtypePolicy.full_float32().
                          Use DtypePolicy.mixed_precision() for JAX-matching bfloat16 compute.
            device: Device to load the model onto ('cuda', 'cpu', etc.). If None, loads to CPU.
            **kwargs: Additional arguments passed to AlphaGenome constructor
                      (e.g., num_organisms, gradient_checkpointing).

        Returns:
            AlphaGenome model with loaded weights.

        Note:
            This method is backward compatible with older weights files that don't
            include track_means buffers. If track_means are missing, a warning is
            issued and default values (zeros) are used. For proper output scaling
            with older weights, load track_means separately using load_track_means().

        Example:
            # Load model to GPU with default settings (float32):
            model = AlphaGenome.from_pretrained('model.pth', device='cuda')

            # Load with JAX-matching mixed precision (bfloat16 compute):
            model = AlphaGenome.from_pretrained(
                'model.pth',
                dtype_policy=DtypePolicy.mixed_precision(),
                device='cuda:0',
            )
        """
        if dtype_policy is None:
            dtype_policy = DtypePolicy.default()

        # Create model and move to target device first for efficient weight loading.
        # This allows loading state_dict directly to the target device, avoiding
        # cross-device transfers during load_state_dict.
        model = cls(dtype_policy=dtype_policy, **kwargs)
        if device:
            model.to(device)

        # Load state dict directly to the device where model lives
        map_location = device if device else 'cpu'
        if Path(path).suffix == '.safetensors':
            from safetensors.torch import load_file
            state_dict = load_file(path, device=str(map_location))
        else:
            state_dict = torch.load(path, map_location=map_location, weights_only=True)

        # Use strict=False to allow loading older weights without track_means,
        # but validate the result to catch other issues
        result = model.load_state_dict(state_dict, strict=False)

        # Check for unexpected keys (always an error - indicates architecture mismatch)
        if result.unexpected_keys:
            raise RuntimeError(
                f"Unexpected keys in state_dict: {result.unexpected_keys}. "
                "This may indicate a version mismatch between the weights file "
                "and the model architecture."
            )

        # Check for missing keys - allow track_means but warn, error on others
        if result.missing_keys:
            track_means_keys = [k for k in result.missing_keys if 'track_means' in k]
            other_missing = [k for k in result.missing_keys if 'track_means' not in k]

            if other_missing:
                raise RuntimeError(
                    f"Missing keys in state_dict: {other_missing}. "
                    "This may indicate a version mismatch between the weights file "
                    "and the model architecture."
                )

            if track_means_keys:
                warnings.warn(
                    f"Weights file is missing track_means buffers ({len(track_means_keys)} keys). "
                    "Using default values (zeros). For proper output scaling, either: "
                    "(1) use a newer weights file with bundled track_means, or "
                    "(2) load track_means separately using model.load_track_means().",
                    UserWarning,
                    stacklevel=2,
                )

        return model

    def set_track_metadata_catalog(self, catalog: TrackMetadataCatalog) -> None:
        """Attach a metadata catalog used by named output views."""
        self._track_metadata_catalog = catalog

    def load_track_metadata(
        self,
        metadata_path: str | Path,
        *,
        default_organism: int = 0,
        default_output_name: str | None = None,
    ) -> TrackMetadataCatalog:
        """Load track metadata (parquet/csv/tsv) and attach it to the model."""
        catalog = TrackMetadataCatalog.from_file(
            metadata_path,
            default_organism=default_organism,
            default_output_name=default_output_name,
        )
        self._track_metadata_catalog = catalog
        return catalog

    def named_outputs(
        self,
        outputs: dict,
        *,
        organism: int | str | torch.Tensor | None = None,
        strict_metadata: bool = False,
        metadata_catalog: TrackMetadataCatalog | None = None,
        channels_last: bool = True,
        include_padding: bool = False,
    ) -> NamedOutputs:
        """Wrap raw model outputs with metadata-aware named views.

        Args:
            outputs: Raw model output dict.
            organism: Organism index or name.
            strict_metadata: If True, raise on missing/mismatched metadata.
            metadata_catalog: Override the model's attached catalog. If
                neither is set, the built-in catalog is loaded and attached.
            channels_last: If True, track axis is last dimension.
            include_padding: If True, keep padding tracks. If False
                (default), padding tracks are stripped.
        """
        catalog = metadata_catalog if metadata_catalog is not None else self._track_metadata_catalog
        if catalog is None:
            # Without a catalog every channel is a "Padding" placeholder, so
            # include_padding=True would give an all-False padding_mask().
            catalog = TrackMetadataCatalog.load_builtin()
            self._track_metadata_catalog = catalog
        return NamedOutputs.from_raw(
            outputs,
            organism=organism,
            catalog=catalog,
            strict_metadata=strict_metadata,
            channels_last=channels_last,
            include_padding=include_padding,
        )

    @classmethod
    def from_delta(
        cls,
        delta_path: Union[str, Path],
        base_path: Union[str, Path],
        dtype_policy: Optional[DtypePolicy] = None,
        device: Optional[Union[str, torch.device]] = None,
        **kwargs,
    ) -> "AlphaGenome":
        """Load a finetuned AlphaGenome model from delta weights and base weights.

        This is the simplest way to load a finetuned model. It reconstructs the
        full model from a small delta weights file (adapters + heads) and the
        base pretrained weights.

        Args:
            delta_path: Path to the delta weights file (.safetensors or .pth)
                created by ``export_delta_weights()``.
            base_path: Path to the base pretrained weights file (.pth or
                .safetensors) created by ``convert_weights.py``.
            dtype_policy: DtypePolicy for precision control. Defaults to
                DtypePolicy.full_float32().
            device: Device to load the model onto ('cuda', 'cpu', etc.).
                If None, loads to CPU.
            **kwargs: Additional arguments passed to AlphaGenome constructor
                (e.g., num_organisms, gradient_checkpointing).

        Returns:
            AlphaGenome model with base weights, adapters, and finetuned heads.

        Example:
            >>> model = AlphaGenome.from_delta(
            ...     'colleague_lora.safetensors',
            ...     'alphagenome_pretrained.pth',
            ...     device='cuda',
            ... )
        """
        from alphagenome_pytorch.extensions.finetuning.checkpointing import (
            _read_delta_export_header,
            finalize_finetuned_organism_context,
            load_delta_weights,
        )
        from alphagenome_pytorch.extensions.finetuning.transfer import (
            load_trunk,
            prepare_for_transfer,
            remove_all_heads,
            transfer_config_from_dict,
        )

        if dtype_policy is None:
            dtype_policy = DtypePolicy.default()

        # 1. Create base model and load pretrained trunk. Note ``cls(**kwargs)`` is
        #    built here (preserving subclass + constructor kwargs like num_organisms),
        #    so from_delta must NOT delegate to the canonical loader — it only shares
        #    the organism-context finalizer below.
        model = cls(dtype_policy=dtype_policy, **kwargs)
        model = load_trunk(model, base_path, exclude_heads=True)
        # ``exclude_heads=True`` means the native heads (atac, dnase, ...) were
        # never populated from the base file — they still hold the constructor's
        # random init. ``prepare_for_transfer`` only drops heads the config names
        # in remove_heads/keep_heads, and configs written by ``agt finetune``
        # leave both empty, so without this the returned model carries
        # randomly-initialised heads beside the fine-tuned one and a full forward
        # yields garbage from every head that was never trained. Matches the
        # canonical loader (``load_finetuned_model``).
        model = remove_all_heads(model)

        # 2. Read the exported header once (config + organism provenance) and set up
        #    adapters/heads.
        header = _read_delta_export_header(delta_path)
        config = transfer_config_from_dict(header["transfer_config"])
        model = prepare_for_transfer(model, config)

        # 3. Load delta weights
        load_delta_weights(model, delta_path)

        # 4. Move to target device
        if device:
            model.to(device)

        # 5. Attach the fine-tune organism context (same helper the canonical loader
        #    uses) so from_delta and load_finetuned_model behave consistently.
        finalize_finetuned_organism_context(
            model,
            {
                "organism": header.get("organism"),
                "organism_indices": header.get("organism_indices"),
                "track_metadata": header.get("track_metadata"),
            },
        )

        return model

    @staticmethod
    def _normalize_organism_index(organism_index, dna_sequence):
        """Coerce ``organism_index`` to a (B,) long tensor on ``dna_sequence``'s device.

        ``organism_index`` may be passed as a Python int for single-organism
        batches, but downstream code (embedding lookups, named-output metadata
        selection, head dispatch) expects a per-batch long tensor. Tensor
        inputs are moved to ``dna_sequence``'s device, cast to ``torch.long``,
        and scalar / ``(1,)`` shapes are broadcast to ``(B,)``.
        """
        batch_size = dna_sequence.shape[0]
        device = dna_sequence.device
        if isinstance(organism_index, int):
            return torch.full((batch_size,), organism_index, dtype=torch.long, device=device)

        organism_index = organism_index.to(device=device, dtype=torch.long)
        if organism_index.ndim == 0:
            organism_index = organism_index.unsqueeze(0)
        if organism_index.shape == (1,):
            organism_index = organism_index.expand(batch_size)
        elif organism_index.shape != (batch_size,):
            raise ValueError(
                f"organism_index has shape {tuple(organism_index.shape)}, expected (), (1,), or ({batch_size},)"
            )
        return organism_index

    def _compute_embeddings_ncl(self, dna_sequence, organism_index, resolutions=None):
        """Internal method to compute embeddings in NCL format.

        Returns:
            Tuple of (embeddings_1bp, embeddings_128bp, embeddings_pair, need_1bp)
            where sequence embeddings are in NCL format (B, C, S).
        """
        # Cast input to compute dtype
        dna_sequence = self.dtype_policy.cast_to_compute(dna_sequence)

        # ===== ENCODER (NCL) =====
        trunk, intermediates = self.encoder(dna_sequence)  # trunk: (B, 1536, 1024)

        # ===== NCL → NLC for Transformer =====
        trunk = trunk.transpose(1, 2)  # → (B, 1024, 1536)

        # Add organism embedding (NLC format)
        org_emb = self.organism_embed(organism_index).unsqueeze(1)  # (B, 1, 1536)
        trunk = trunk + org_emb

        # ===== TRANSFORMER (NLC) =====
        trunk, pair_activations = self.tower(trunk, compute_dtype=self.dtype_policy.compute_dtype)
        # trunk: (B, 1024, 1536) NLC

        # ===== NLC → NCL for Decoder/Embedders =====
        trunk_ncl = trunk.transpose(1, 2)  # → (B, 1536, 1024)

        # Determine which resolutions are needed
        need_1bp = resolutions is None or 1 in resolutions

        # ===== OUTPUT EMBEDDINGS (NCL format) =====
        # 128bp Embeddings - always computed
        embeddings_128bp = self.embedder_128bp(
            trunk_ncl, organism_index, channels_last=False
        )  # (B, 3072, 1024)

        # 1bp Embeddings (from decoder + skip) - skip if not needed
        if need_1bp:
            decoded_x = self.decoder(trunk_ncl, intermediates)  # (B, 768, 131072)
            embeddings_1bp = self.embedder_1bp(
                decoded_x, organism_index, skip_x=embeddings_128bp, channels_last=False
            )  # (B, 1536, 131072)
        else:
            embeddings_1bp = None
            del intermediates  # Free memory from encoder skip connections

        # Pair Embeddings (B, S, S, D) - different format, not NCL
        embeddings_pair = self.embedder_pair(pair_activations, organism_index)

        return embeddings_1bp, embeddings_128bp, embeddings_pair, need_1bp

    def encode(
        self,
        dna_sequence,
        organism_index,
        resolutions=None,
        channels_last=True,
    ):
        """Extract embeddings without running prediction heads.

        This method runs the encoder, transformer, decoder, and output embedders
        to produce embeddings that can be used with custom heads for fine-tuning.

        Args:
            dna_sequence: One-hot encoded DNA sequence (B, S, 4) - NLC input format.
            organism_index: Organism index. Either a (B,) long tensor or an int
                (broadcast to the full batch). 0=human, 1=mouse.
            resolutions: Tuple of resolutions to compute, e.g. (1, 128) or (128,).
                         If None, computes all resolutions. When 1bp is not needed,
                         the expensive decoder is skipped for faster computation.
            channels_last: Output format for sequence embeddings.
                - True (default): NLC format (B, S, C) - user-friendly, matches JAX
                - False: NCL format (B, C, S) - efficient for Conv1d heads

        Returns:
            Dict with keys:
                - 'embeddings_1bp': (B, S, 1536) or (B, 1536, S) at 1bp resolution.
                  Only present if 1 is in resolutions (or resolutions is None).
                - 'embeddings_128bp': (B, S//128, 3072) or (B, 3072, S//128) at 128bp.
                - 'embeddings_pair': (B, S//2048, S//2048, 128) pair embeddings.

        Note:
            Unlike ``predict()`` (wrapped in ``torch.no_grad()``), ``encode()``
            honors the ambient autograd context so gradients can flow into the
            backbone for end-to-end fine-tuning. Wrap the call in
            ``torch.no_grad()`` for pure inference/analysis to avoid retaining
            the activation graph; omit it when you intend to backpropagate.

        Example:
            model = AlphaGenome.from_pretrained('model.pth', device='cuda')
            model.eval()

            # Inference / analysis: no gradients, lower memory
            with torch.no_grad():
                emb = model.encode(dna_seq, organism_idx, resolutions=(128,))

            # Fine-tuning: switch to train mode and omit no_grad so gradients
            # reach the backbone (NCL format for Conv1d heads)
            model.train()
            emb = model.encode(dna_seq, organism_idx, channels_last=False)
            custom_output = my_conv_head(emb['embeddings_128bp'])
        """
        organism_index = self._normalize_organism_index(organism_index, dna_sequence)

        # Derive autocast device_type from the actual tensor device so non-CUDA
        # accelerators (e.g. "mps") are passed through rather than collapsed to "cpu".
        device_type = dna_sequence.device.type
        use_amp = self.dtype_policy.compute_dtype != torch.float32

        with torch.autocast(device_type=device_type, dtype=self.dtype_policy.compute_dtype, enabled=use_amp):
            embeddings_1bp, embeddings_128bp, embeddings_pair, need_1bp = \
                self._compute_embeddings_ncl(dna_sequence, organism_index, resolutions)

        # Build output dict with requested format
        # Use contiguous() after transpose to ensure memory layout is optimal
        # for downstream operations (Conv1d, CUDA kernels, etc.)
        outputs = {}

        if channels_last:
            if need_1bp:
                outputs['embeddings_1bp'] = embeddings_1bp.transpose(1, 2).contiguous()
            outputs['embeddings_128bp'] = embeddings_128bp.transpose(1, 2).contiguous()
        else:
            if need_1bp:
                outputs['embeddings_1bp'] = embeddings_1bp
            outputs['embeddings_128bp'] = embeddings_128bp

        outputs['embeddings_pair'] = embeddings_pair

        return self._cast_outputs(outputs)

    def forward(
        self,
        dna_sequence,
        organism_index,
        *,
        splice_site_positions=None,
        return_embeddings=False,
        return_scaled_predictions=False,
        resolutions=None,
        heads: Optional[Tuple[str, ...]] = None,
        channels_last=True,
        embeddings_only=False,
        encoder_only=False,
    ):
        """Forward pass through the model.

        Args:
            dna_sequence: One-hot encoded DNA sequence (B, S, 4) - NLC input
            organism_index: Organism index per batch (B,). 0=human, 1=mouse.
            splice_site_positions: Optional pre-computed splice site positions
                (B, 4, K). If provided, skips internal Top-K selection.
            return_embeddings: If True, include embeddings in output.
            return_scaled_predictions: If True, return model space (for loss).
                                       If False, return experimental space (for inference).
            resolutions: Tuple of resolutions to compute, e.g. (1, 128) or (128,).
                         If None, computes all resolutions.
            heads: Tuple of head names to compute, e.g. ('atac',) or ('atac', 'dnase').
                   If None, computes all heads. Use this to skip expensive unused heads
                   during inference.
            channels_last: Format for embeddings and head outputs.
                - True (default): NLC format (B, S, C) - user-friendly, matches JAX
                - False: NCL format (B, C, S) - for training efficiency (0 transposes)
            embeddings_only: If True, skip all head computation and only return
                embeddings. Useful for fine-tuning where only a custom head is used.
                Implies return_embeddings=True.
            encoder_only: If True, run only the CNN encoder (skip organism embedding,
                transformer, decoder, and heads). Returns raw encoder output in
                ``{"encoder_output": tensor}`` where tensor has shape (B, S//128, 1536).

        Returns:
            Dict of predictions from each head. Keys are head names
            (atac, dnase, cage, etc.), values are dicts mapping
            resolution (1 or 128) to prediction tensors.
            If return_embeddings is True, also contains 'embeddings_1bp',
            'embeddings_128bp', and 'embeddings_pair'.
            If encoder_only is True, returns ``{"encoder_output": tensor}`` only.

        Raises:
            ValueError: If unknown head names are specified in ``heads``.
        """
        if encoder_only:
            # Return raw CNN encoder output before organism embedding and transformer.
            trunk, _intermediates = self.encoder(dna_sequence)
            outputs = {"encoder_output": trunk}
            return self._cast_outputs(outputs)

        # Validate heads parameter
        if heads is not None:
            # Build set of all valid head names
            valid_heads = set(self.heads.keys())
            if self.contact_maps_head is not None:
                valid_heads.add('contact_maps')
            if self.splice_sites_classification_head is not None:
                valid_heads.add('splice_sites')
            if self.splice_sites_usage_head is not None:
                valid_heads.add('splice_site_usage')
            if self.splice_sites_junction_head is not None:
                valid_heads.add('splice_sites_junction')

            # Check for unknown heads
            unknown_heads = set(heads) - valid_heads
            if unknown_heads:
                raise ValueError(
                    f"Unknown head names: {sorted(unknown_heads)}. "
                    f"Available heads: {sorted(valid_heads)}"
                )
            head_set = set(heads)
        else:
            head_set = None

        # Compute embeddings (NCL format internally)
        embeddings_1bp, embeddings_128bp, embeddings_pair, need_1bp = \
            self._compute_embeddings_ncl(dna_sequence, organism_index, resolutions)

        if need_1bp:
            embeddings_dict = {1: embeddings_1bp, 128: embeddings_128bp}
        else:
            embeddings_dict = {128: embeddings_128bp}

        # ===== HEADS =====
        outputs = {}

        if not embeddings_only:
            for name, head in self.heads.items():
                if head_set is not None and name not in head_set:
                    continue
                outputs[name] = head(
                    embeddings_dict, organism_index,
                    return_scaled=return_scaled_predictions,
                    channels_last=channels_last,
                )

            # Contact Maps
            if self.contact_maps_head is not None:
                if head_set is None or 'contact_maps' in head_set:
                    outputs['contact_maps'] = self.contact_maps_head(
                        embeddings_pair, organism_index, channels_last=channels_last
                    )

            # Splice predictions (require 1bp embeddings)
            need_splice = head_set is None or any(
                k in head_set for k in ('splice_sites', 'splice_site_usage', 'splice_sites_junction')
            )
            if need_1bp and need_splice:
                # Also compute classification when junction needs it for position generation
                classification_output = None
                need_classification = (
                    head_set is None
                    or 'splice_sites' in head_set
                    or (
                        'splice_sites_junction' in head_set
                        and splice_site_positions is None
                    )
                )
                if self.splice_sites_classification_head is not None and need_classification:
                    classification_output = self.splice_sites_classification_head(
                        embeddings_1bp, organism_index, channels_last=channels_last
                    )
                    if head_set is None or 'splice_sites' in head_set:
                        outputs['splice_sites'] = classification_output
                if self.splice_sites_usage_head is not None:
                    if head_set is None or 'splice_site_usage' in head_set:
                        outputs['splice_site_usage'] = self.splice_sites_usage_head(
                            embeddings_1bp, organism_index, channels_last=channels_last
                        )

                if self.splice_sites_junction_head is not None:
                    if head_set is None or 'splice_sites_junction' in head_set:
                        # Use provided positions if given, otherwise generate from classification
                        if splice_site_positions is not None:
                            top_k_positions = splice_site_positions
                        else:
                            if classification_output is None:
                                raise ValueError(
                                    "splice_sites_junction requires either splice_site_positions "
                                    "or an available splice_sites classification head"
                                )
                            # probs: (B, S, 5) NLC - already correct format for generate_splice_site_positions
                            splice_site_probs = classification_output['probs']

                            # If NCL (channels_last=False), transpose back to NLC for generate_splice_site_positions
                            if not channels_last:
                                splice_site_probs = splice_site_probs.transpose(1, 2)

                            top_k_positions = generate_splice_site_positions(
                                ref=splice_site_probs,
                                alt=None,
                                true_splice_sites=None,
                                k=512,
                                pad_to_length=512,
                                threshold=0.1,
                            )
                        # embeddings_1bp is always NCL from _compute_embeddings_ncl, regardless
                        # of the outer channels_last flag — unlike its sibling heads,
                        # SpliceSitesJunctionHead.forward's channels_last also gates an input
                        # transpose, so this must stay hardcoded False to avoid corrupting
                        # already-NCL data.
                        outputs['splice_sites_junction'] = self.splice_sites_junction_head(
                            embeddings_1bp,
                            organism_index,
                            channels_last=False,
                            splice_site_positions=top_k_positions,
                        )

        if return_embeddings or embeddings_only:
            if channels_last:
                if need_1bp:
                    outputs['embeddings_1bp'] = embeddings_1bp.transpose(1, 2).contiguous()
                outputs['embeddings_128bp'] = embeddings_128bp.transpose(1, 2).contiguous()
            else:
                if need_1bp:
                    outputs['embeddings_1bp'] = embeddings_1bp
                outputs['embeddings_128bp'] = embeddings_128bp
            # Pair embeddings have a (B, S, S, D) layout, not NCL, so they are
            # added independently of channels_last (matching encode()).
            outputs['embeddings_pair'] = embeddings_pair

        return self._cast_outputs(outputs)

    def _cast_outputs(self, outputs):
        """Recursively cast floating-point output tensors to output_dtype (integers left unchanged)."""
        if torch.is_tensor(outputs):
            if not outputs.is_floating_point():
                return outputs
            return self.dtype_policy.cast_to_output(outputs)
        if isinstance(outputs, dict):
            return {k: self._cast_outputs(v) for k, v in outputs.items()}
        if isinstance(outputs, (list, tuple)):
            casted = [self._cast_outputs(v) for v in outputs]
            return type(outputs)(casted)
        return outputs

    @staticmethod
    def _upcast_outputs(outputs):
        """Recursively upcast low-precision floating-point tensors to float32.

        Matches JAX's tensor_utils.upcast_floating: only upcasts floating-point
        types smaller than float32 (bfloat16, float16). Leaves int tensors and
        float32+ tensors unchanged.
        """
        if torch.is_tensor(outputs):
            if outputs.is_floating_point() and outputs.dtype in (torch.bfloat16, torch.float16):
                return outputs.float()
            return outputs
        if isinstance(outputs, dict):
            return {k: AlphaGenome._upcast_outputs(v) for k, v in outputs.items()}
        if isinstance(outputs, (list, tuple)):
            upcasted = [AlphaGenome._upcast_outputs(v) for v in outputs]
            return type(outputs)(upcasted)
        return outputs

    @torch.no_grad()
    def predict(
        self,
        dna_sequence: torch.Tensor,
        organism_index: Union[torch.Tensor, int],
        named_outputs: bool = False,
        strict_metadata: bool = False,
        include_padding: bool = False,
        **kwargs,
    ) -> dict | NamedOutputs:
        """Inference-mode forward pass with automatic dtype handling.

        Wraps forward() with:
        - torch.no_grad() for memory efficiency
        - torch.autocast for mixed-precision compute
        - Float32 upcasting of all outputs

        This matches the JAX reference's inference behavior, where outputs are
        upcast to float32 via _upcast_single_batch_predictions before being
        returned to the user.

        Args:
            dna_sequence: One-hot encoded DNA sequence (B, S, 4). Can be any
                float dtype — autocast handles weight/input casting.
            organism_index: Organism index per batch (B,). 0=human, 1=mouse.
            named_outputs: If True, return a ``NamedOutputs`` wrapper instead
                of a raw dict. If no catalog is attached, the built-in
                catalog is loaded and attached.
            strict_metadata: If True, raise when metadata is missing or
                mismatched for named outputs. If False, fallback placeholders
                are used.
            include_padding: If True, keep padding tracks in named outputs.
                If False (default), padding tracks are stripped. Only applies
                when ``named_outputs=True``.
            **kwargs: Additional arguments passed to forward()
                (e.g., return_embeddings, resolutions).

        Returns:
            Dict of predictions with all floating-point tensors in float32, or
            ``NamedOutputs`` when ``named_outputs=True``.
        """
        # Derive autocast device_type from the actual tensor device so non-CUDA
        # accelerators (e.g. "mps") are passed through rather than collapsed to "cpu".
        device_type = dna_sequence.device.type
        use_amp = self.dtype_policy.compute_dtype != torch.float32

        organism_index = self._normalize_organism_index(organism_index, dna_sequence)

        with torch.autocast(device_type=device_type, dtype=self.dtype_policy.compute_dtype, enabled=use_amp):
            outputs = self.forward(dna_sequence, organism_index, **kwargs)

        upcast_outputs = self._upcast_outputs(outputs)
        if named_outputs:
            return self.named_outputs(
                upcast_outputs,
                organism=organism_index,
                strict_metadata=strict_metadata,
                channels_last=kwargs.get("channels_last", True),
                include_padding=include_padding,
            )
        return upcast_outputs
