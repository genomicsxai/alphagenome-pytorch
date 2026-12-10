Command-Line Interface (``agt``)
================================

AlphaGenome PyTorch ships a CLI called ``agt`` — short for
**A**\ lphaGenome **T**\ orch (and three of the four nucleotides).

After installing the package the command is available globally:

.. code-block:: bash

   pip install alphagenome-pytorch
   pip install alphagenome-pytorch[inference]  # + predict
   pip install alphagenome-pytorch[finetuning] # + finetune
   pip install alphagenome-pytorch[scoring]    # + score
   pip install alphagenome-pytorch[serving]    # + serve

Global options
--------------

.. code-block:: text

   agt [--json] <command> [options]

``--json``
   Machine-readable JSON output on stdout for commands that support structured
   output.  Suppresses progress bars and human formatting where implemented.

   Errors produce a JSON object on stderr with a nonzero exit code:

   .. code-block:: json

      {"error": "FileNotFoundError", "message": "No such file: model.pth"}


``agt info``
------------

Inspect the model architecture, available heads, track metadata, and the
contents of a weights file.

Static information (no weights file needed)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   # Overview — heads, track counts per organism, resolutions
   agt info

   # List all heads with track counts
   agt info --heads

Example output:

.. code-block:: text

   Head                   Tracks (human) Tracks (mouse) Dimension Resolutions
   atac                              167             18       256 1bp, 128bp
   dnase                             305             67       384 1bp, 128bp
   procap                             12              0       128 1bp, 128bp
   cage                              546            188       640 1bp, 128bp
   rna_seq                           667            173       768 1bp, 128bp
   chip_tf                          1617            127      1664 128bp
   chip_histone                     1116            183      1152 128bp
   contact_maps                       28              8        28 64x64
   splice_sites                        4              4         5 1bp
   splice_junctions                  367             90       734 pairwise
   splice_site_usage                 734            180       734 1bp

*Tracks* = real (non-padding) tracks per organism.
*Dimension* = tensor channel size (includes padding).

.. code-block:: bash

   # List individual tracks for a head
   agt info --tracks atac
   agt info --tracks atac --organism mouse

   # Search tracks by name or metadata
   agt info --tracks atac --search K562
   agt info --tracks atac --filter "biosample_name=liver"

Example output:

.. code-block:: text

   Head: atac | 167 tracks / 256 dimension (89 padding) | human

     #   Track Name                     Biosample       Ontology
     0   ENCSR637XSC ATAC-seq           K562            EFO:0002067
     1   ENCSR868FGM ATAC-seq           HepG2           EFO:0001187
     ...
   166   UBERON:0015143 ATAC-seq        thymus           UBERON:0015143
         --- 89 padding tracks ---

Weights file inspection
^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   # Inspect a weights file — adds: file size, param count, dtype, format
   agt info model.pth

   # Inspect track_means for a specific head
   agt info model.pth --track-means atac
   agt info model.pth --track-means atac --organism human --top 10

   # Validate a checkpoint — checks all keys present, shapes match
   agt info model.pth --validate

   # Compare two checkpoints
   agt info model.pth --diff other.pth

   # Inspect a delta/finetuned checkpoint
   agt info delta.safetensors

JSON output
^^^^^^^^^^^

.. code-block:: bash

   agt --json info --heads

.. code-block:: json

   {
     "heads": [
       {
         "name": "atac",
         "dimension": 256,
         "tracks": {"human": 167, "mouse": 18},
         "padding": {"human": 89, "mouse": 238},
         "resolutions": ["1bp", "128bp"]
       }
     ]
   }

.. code-block:: bash

   agt --json info model.pth

.. code-block:: json

   {
     "file": "model.pth",
     "format": "pth",
     "file_size_mb": 1247.3,
     "total_parameters": 298542080,
     "dtype": "float32",
     "has_track_means": true,
     "heads": ["atac", "dnase", "procap", "cage", "rna_seq", "chip_tf", "chip_histone"]
   }


``agt predict``
---------------

Run the model and write predictions to disk. Four input modes:

=================== =============================================== ========================
Input mode          What it does                                    Output
=================== =============================================== ========================
``--chromosomes``   Full-chromosome tiling                          BigWig per track
``--locus``         One genomic interval                            BigWig per track
``--bed``           Many genomic regions from a BED file            BigWig per track (merged)
``--sequences``     Raw FASTA sequences (no genomic coordinates)    NPZ per sequence
=================== =============================================== ========================

``--locus``, ``--bed``, and ``--sequences`` are mutually exclusive. When
``--bed`` is given, ``--chromosomes`` can additionally be passed as a
chromosome filter over the BED rows (see below).

In ``--chromosomes`` mode, ``--anndata`` swaps the BigWig output for a
per-gene × per-track count table — see
:ref:`per-gene-anndata` below.

Requires: ``pip install alphagenome-pytorch[inference]``

How size mismatches are handled
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The model expects a fixed input window of ``W`` bp, where ``W`` is set by
``--window-size`` (default: 131 072). When an input region or sequence does
not match ``W``, the CLI dispatches by mode and the ``--tile`` flag:

+------------------------+------------------------------+-------------------------+------------------------------+
| Mode                   | Input < ``W``                | Input == ``W``          | Input > ``W``                |
+========================+==============================+=========================+==============================+
| ``--locus`` / ``--bed``| padded with real reference   | single window           | **cut** to center            |
| (default)              | flanks (with warning)        |                         | (with warning)               |
+------------------------+------------------------------+-------------------------+------------------------------+
| ``--locus`` / ``--bed``| padded with real reference   | single window           | stitched tiles               |
| ``--tile``             | flanks (with warning)        |                         |                              |
+------------------------+------------------------------+-------------------------+------------------------------+
| ``--sequences``        | **error** (cannot fake       | single window           | **error** (pass ``--tile``)  |
| (default)              | reference context)           |                         |                              |
+------------------------+------------------------------+-------------------------+------------------------------+
| ``--sequences``        | **error**                    | single window           | stitched tiles               |
| ``--tile``             |                              |                         |                              |
+------------------------+------------------------------+-------------------------+------------------------------+
| ``--chromosomes``      | n/a                          | n/a                     | stitched tiles (always)      |
+------------------------+------------------------------+-------------------------+------------------------------+

Input validation
""""""""""""""""

Chromosome coordinates must be non-negative and must fit inside the
chromosome. The CLI rejects invalid input up front rather than clamping
silently:

.. code-block:: text

   Error: Invalid locus 'chr1:-100-500': start (-100) must be ≥ 0
   Error: chr1:248000000-250000000: end (250000000) exceeds chromosome length (248956422)

When a short region is padded, the fitted ``W``-bp window is also required
to be in-bounds. If the region sits near a chromosome edge the window is
shifted inward (never clamped to negative coordinates), and a warning
describes the shift.

Per-region logging
""""""""""""""""""

Each processed region prints a one-line status to stdout (suppressed under
``--quiet`` / ``--json``), plus any warning lines to stderr:

.. code-block:: text

   chr2:5000-7000        (2000bp)    → padded
     WARNING: chr2:5000-7000 (2000bp) padded with reference flanks; window shifted to [0, 131072) because region sits near chromosome start.
   chr3:10000000-10002000 (2000bp)   → padded
     WARNING: chr3:10000000-10002000 (2000bp) padded with reference flanks to a 131072bp window [9935464, 10066536); output covers only the region.
   chr4:1000000-2000000  (1000000bp) → tiled (12 tiles)
   chr4:100-131172       (131072bp)  → single
   chr5:50000-1050000    (1000000bp) → cut
     WARNING: chr5:50000-1050000 (1000000bp) center-cut to chr5:484464-615536 (131072bp); pass --tile to predict the full region.

Full chromosomes
^^^^^^^^^^^^^^^^

.. code-block:: bash

   # Predict ATAC for chr1 and chr2
   agt predict \
       --model model.pth --fasta hg38.fa --output predictions/ \
       --head atac --chromosomes chr1,chr2

   # Whole genome, 1bp resolution (slower), torch.compile for speed
   agt predict \
       --model model.pth --fasta hg38.fa --output predictions/ \
       --head atac --chromosomes chr1,chr2,chr3,chr4,chr5,chr6,chr7,chr8,chr9,chr10 \
       --resolution 1 --compile

   # Reduce edge artifacts with overlapping tiles
   agt predict \
       --model model.pth --fasta hg38.fa --output predictions/ \
       --head atac --chromosomes chr1 --crop-bp 32768

Locus (single interval)
^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   # Exactly one window — single forward pass
   agt predict \
       --model model.pth --fasta hg38.fa --output out/ \
       --head atac --locus chr1:10000000-10131072

   # Short locus — padded with real reference flanks
   agt predict \
       --model model.pth --fasta hg38.fa --output out/ \
       --head atac --locus chr1:10000000-10005000

   # Long locus (default) — center-cut to 131 072 bp, warning printed
   agt predict \
       --model model.pth --fasta hg38.fa --output out/ \
       --head atac --locus chr1:10000000-11000000

   # Long locus with --tile — full region predicted via stitched tiles
   agt predict \
       --model model.pth --fasta hg38.fa --output out/ \
       --head atac --locus chr1:10000000-11000000 \
       --tile --crop-bp 16384

Output file name:
``{output}/{head}_{chrom}_{start}_{end}.bw`` (or per-track when multiple tracks).

BED file (many regions)
^^^^^^^^^^^^^^^^^^^^^^^

BED columns: ``chrom``, ``start``, ``end``, optional ``name``. Lines
starting with ``#``, ``track``, or ``browser`` are skipped. Each region is
processed independently with the same size-handling rules as ``--locus``;
all region predictions are merged into a single BigWig per track (gaps
between regions are left as no-data).

.. code-block:: bash

   # Default — short regions padded, exact = single, long = cut (warns)
   agt predict \
       --model model.pth --fasta hg38.fa --output out/ \
       --head atac --bed regions.bed

   # --tile — long regions are stitched instead of cut
   agt predict \
       --model model.pth --fasta hg38.fa --output out/ \
       --head atac --bed regions.bed --tile --crop-bp 16384

   # Filter: predict only the rows on chr1 / chr2
   agt predict \
       --model model.pth --fasta hg38.fa --output out/ \
       --head atac --bed regions.bed --chromosomes chr1,chr2

When ``--chromosomes`` is passed alongside ``--bed`` it acts as a whitelist
filter on the BED rows — useful for re-running a per-chromosome subset
without having to edit the BED. If the filter removes every row the CLI
errors out.

Output file name: ``{output}/{head}.bw`` (or per-track).

Raw FASTA sequences
^^^^^^^^^^^^^^^^^^^

Predict on arbitrary DNA that isn't tied to a reference genome. No
``--fasta`` (reference) is needed — the sequences themselves are the input.
Because there is no genome to fetch flanks from, short sequences are
rejected outright rather than N-padded; pre-pad them yourself if you need
that.

.. code-block:: bash

   # Sequences exactly the window size — one forward pass each
   agt predict \
       --model model.pth --output out/ \
       --head atac --sequences window_sized.fa

   # Longer sequences — tiling must be explicit
   agt predict \
       --model model.pth --output out/ \
       --head atac --sequences long_seqs.fa --tile --crop-bp 16384

Output: one ``{head}_{seq_name}.npz`` file per sequence (with metadata).
In ``--json`` mode, stdout includes an ``output_files`` array listing the
written NPZ files.

Errors you'll see:

.. code-block:: text

   Error: Sequence 'seq2' (5000bp) is shorter than the model window
   (131072bp); not supported for --sequences.

   Error: Sequence 'seq1' (500000bp) is longer than the model window
   (131072bp); pass --tile to enable tiling.

.. _per-gene-anndata:

Per-gene counts (AnnData)
^^^^^^^^^^^^^^^^^^^^^^^^^

In ``--chromosomes`` mode, ``--anndata`` aggregates the tiled signal into a
per-gene × per-track matrix and writes it as ``.h5ad`` instead of BigWigs.
Mostly used with the ``rna_seq`` head to produce a gene expression count table.

.. code-block:: bash

   agt predict \
       --model model.pth --fasta hg38.fa --output out/ \
       --head rna_seq --chromosomes chr20 \
       --resolution 1 --crop-bp 16384 \
       --anndata gene_counts.h5ad \
       --annotation gencode.v46.parquet \
       --aggregate-over exons --aggregate-func sum --gene-strand match

======================== =================================================================
Flag                     Meaning
======================== =================================================================
``--anndata NAME``       Write ``{output}/NAME`` (a ``.h5ad``) instead of BigWigs
``--annotation PATH``    GTF/GFF or parquet annotation (required with ``--anndata``)
``--aggregate-over``     ``exons`` (default) or ``gene-body`` (exons + introns)
``--aggregate-func``     ``sum`` (default) / ``mean`` (per-base) / ``log-mean``
``--gene-strand``        ``all`` (default) or ``match`` (NaN antisense cells)
``--track-strands``      Per-track strands (``+-+-`` or ``+,-,+,-``) when metadata lacks them
``--keep-padding``       Keep placeholder padding tracks (dropped by default)
======================== =================================================================

Requires ``pip install 'alphagenome-pytorch[inference-anndata]'``. Combining
``--anndata`` with ``--locus``, ``--bed``, or ``--sequences`` is an error, and
``--aggregate-over exons`` needs an annotation that actually contains exon rows.

The output has ``X`` of shape ``[n_tracks, n_genes]``, tracks in ``obs`` and
genes in ``var``; transpose for genes as observations. ``obs`` carries the full
track metadata (``track_name``, ``biosample_name``, ``assay_title``, ``strand``,
...), and placeholder padding tracks are dropped unless you pass
``--keep-padding``. For stranded assays pass ``--gene-strand match``, otherwise
each gene is also scored by opposite-strand tracks — antisense signal, not the
gene's own expression.

See :ref:`per-gene-counts` for the aggregation modes, the unit caveat at 128bp,
annotation preparation, and the equivalent Python API.

Common options
^^^^^^^^^^^^^^

======================== =================================================================
Flag                     Meaning
======================== =================================================================
``--head NAME``          Prediction head (``atac``, ``dnase``, ``cage``, …)
``--tracks 0,1,2``       Comma-separated track indices (default: all tracks)
``--track-names``        Comma-separated output track names
``--resolution {1,128}`` Output resolution in bp (128 is faster)
``--crop-bp N``          Per-tile edge crop; use with ``--tile`` to reduce edge artifacts
``--batch-size N``       Inference batch size (default 4)
``--window-size N``      Override model input window (default 131 072)
``--organism {0,1}``     0 = human, 1 = mouse
``--device STR``         PyTorch device (``cuda``, ``cpu``, ``mps``)
``--dtype-policy``       ``full_float32`` (default) or ``mixed_precision``
``--compile``            Wrap model with ``torch.compile``
``--checkpoint SRC``     Finetuned model: a checkpoint file, a bundle directory, or an ``hf://`` URI
``--transfer-config``    TransferConfig JSON for adapter models
``--no-merge-adapters``  Keep LoRA/adapter modules separate from base weights
``--quiet``              Suppress progress bars and per-region status lines
======================== =================================================================

.. _predict-with-a-finetuned-model:

Predicting with a fine-tuned model
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``--model`` is the **base** model; ``--checkpoint`` is the fine-tune layered on
top. Whether you need both depends on what kind of file you were given.

Most shared fine-tunes — delta checkpoints, exported deltas and adapter bundles
— contain only the *difference* from a base model, so they need both:

.. code-block:: bash

   agt predict \
       --model model.pth \
       --checkpoint k562-atac.delta.pth \
       --head atac \
       --locus chr1:1000000-1131072 \
       --fasta hg38.fa \
       --output preds/

A full checkpoint or an exported full model contains everything, so
``--model`` can be omitted:

.. code-block:: bash

   agt predict --checkpoint best_model.pth --head atac ...

Not sure which you have? ``agt info <file>`` reports the kind and whether base
weights are needed. :doc:`finetuning/checkpoints` covers every artifact kind.

**Adapter bundles** are accepted directly, including straight from the Hub:

.. code-block:: bash

   agt predict \
       --model model.pth \
       --checkpoint hf://your-org/k562-atac-lora \
       --head atac --locus chr1:1000000-1131072 \
       --fasta hg38.fa --output preds/

A bundle records the base model it was trained against, so pairing it with the
wrong ``--model`` fails with a hash mismatch rather than silently producing
meaningless predictions. A bare ``.delta.pth`` carries no such guarantee — if it
came from someone else, check which base weights they used.

.. note::

   ``agt score`` does not accept bundle directories or URIs. For variant scoring
   with a fine-tune, point ``--checkpoint`` at the checkpoint file itself
   (``agt adapters pull`` will resolve a published bundle to a local path).

JSON output
^^^^^^^^^^^

For ``--locus`` / ``--bed``:

.. code-block:: json

   {
     "output_files": [
       {
         "path": "out/atac_chr1_10000000_10131072.bw",
         "head": "atac",
         "chromosome": "chr1",
         "start": 10000000,
         "end": 10131072,
         "length_bp": 131072,
         "handling": "single",
         "tile_count": 1,
         "resolution_bp": 128
       }
     ],
     "warnings": []
   }

For ``--bed`` an additional ``regions`` array lists per-region metadata
(``handling``, ``tile_count``, ``warnings``).

For ``--sequences``:

.. code-block:: json

   {
     "output_files": [
       {
         "path": "out/atac_seq1.npz",
         "head": "atac",
         "sequence": "seq1",
         "length_bp": 500000,
         "handling": "tiled",
         "tile_count": 4,
         "resolution_bp": 128
       }
     ],
     "warnings": []
   }


``agt finetune``
----------------

Training and finetuning — supports linear probing, LoRA, full
finetuning, and encoder-only modes.

Requires: ``pip install alphagenome-pytorch[finetuning]``

.. code-block:: bash

   # Linear probing (frozen backbone)
   agt finetune --mode linear-probe \
       --genome hg38.fa \
       --modality atac --bigwig *.bw \
       --train-bed train.bed --val-bed val.bed \
       --pretrained-weights model.pth \
       --resolutions 1

   # LoRA finetuning
   agt finetune --mode lora \
       --lora-rank 8 --lora-alpha 16 \
       --genome hg38.fa \
       --modality atac --bigwig *.bw \
       --train-bed train.bed --val-bed val.bed \
       --pretrained-weights model.pth \
       --resolutions 1

   # Encoder-only (CNN encoder, no transformer)
   agt finetune --mode encoder-only \
       --genome hg38.fa \
       --modality atac --bigwig *.bw \
       --train-bed train.bed --val-bed val.bed \
       --pretrained-weights model.pth \
       --sequence-length 500 --resolutions 128

   # Multi-modality
   agt finetune --mode lora \
       --genome hg38.fa \
       --modality atac --bigwig atac1.bw atac2.bw \
       --modality rna_seq --bigwig rna1.bw rna2.bw \
       --modality-weights atac:1.0,rna_seq:0.5 \
       --train-bed train.bed --val-bed val.bed \
       --pretrained-weights model.pth

``agt finetune`` is the training entry point; ``scripts/finetune.py`` is a thin
shim that calls into it and takes the same arguments. Training progress is
written to the console as it runs.

By default a run writes only full checkpoints (~1GB). Add ``--save-delta`` for a
small, shareable artifact. See :doc:`finetuning/cli` for the full output layout
and :doc:`finetuning/checkpoints` for how to load or publish the result.


``agt score``
-------------

Variant effect prediction — score the impact of genetic variants on
genomic tracks.

Requires: ``pip install alphagenome-pytorch[scoring]``

.. code-block:: bash

   # Score a single variant (format: chr:pos:ref>alt)
   agt score \
       --model model.pth \
       --fasta hg38.fa \
       --variant "chr22:36201698:A>C"

   # Score variants from a VCF
   agt score \
       --model model.pth \
       --fasta hg38.fa \
       --vcf variants.vcf \
       --scorer atac \
       --output scores.tsv

   # Score with the recommended variant scorers (default)
   agt score \
       --model model.pth \
       --fasta hg38.fa \
       --vcf variants.vcf \
       --scorer recommended \
       --output scores.tsv

   # Score gene-centric/polyA scorers with annotations
   agt score \
       --model model.pth \
       --fasta hg38.fa \
       --gtf gencode.v49.parquet \
       --polya gencode.polyas.parquet \
       --variant "chr22:36201698:A>C" \
       --scorer rna_seq,polyadenylation

``--scorer`` accepts comma-separated scorer names: ``atac``, ``dnase``,
``chip_tf``, ``chip_histone``, ``cage``, ``procap``, ``contact_maps``,
``rna_seq``, ``rna_seq_active``, ``splice_sites``, ``splice_site_usage``,
``splice_junctions``, and ``polyadenylation``. The default is
``recommended``.

JSON output:

.. code-block:: json

   {
     "variants": [
       {
         "variant": "chr22:36201698:A>C",
         "interval": "chr22:36136162-36267234",
         "scorer": "CenterMaskScorer(output=atac, width=501, agg=diff_log2_sum)",
         "output_type": "atac",
         "is_signed": true,
         "gene_id": null,
         "gene_name": null,
         "gene_type": null,
         "gene_strand": null,
         "junction_start": null,
         "junction_end": null,
         "scores": [0.42, 0.11]
       }
     ]
   }

TSV output contains one row per scored track with columns:
``variant``, ``interval``, ``scorer``, ``output_type``, ``gene_id``,
``gene_name``, ``track_index``, and ``raw_score``.


``agt convert``
---------------

Convert JAX AlphaGenome checkpoint to PyTorch format.

Requires: ``pip install alphagenome-pytorch[jax]``

.. code-block:: bash

   # Basic conversion
   agt convert --input /path/to/jax/checkpoint --output model.pth

   # Convert to safetensors format
   agt convert --input /path/to/jax/checkpoint --output model.safetensors

JSON output:

.. code-block:: json

   {
     "output": "model.pth",
     "format": "pth",
     "params_mapped": 1847,
     "params_total": 1847,
     "heads": ["atac", "dnase", "procap", "cage", "rna_seq", "chip_tf", "chip_histone"],
     "track_means_included": true
   }


``agt preprocess``
------------------

Data preprocessing utilities.  Each operation is a subcommand.

``bigwig-to-mmap``
^^^^^^^^^^^^^^^^^^

Convert BigWig files to memory-mapped format for fast training.

.. code-block:: bash

   agt preprocess bigwig-to-mmap \
       --input "*.bw" \
       --output training_data/ \
       --genome hg38.fa \
       --resolution 128

JSON output:

.. code-block:: json

   {
     "output_files": [
       {"path": "training_data/sample1.mmap", "tracks": 1, "size_mb": 234.5}
     ],
     "records_processed": 12345
   }

``scale-bigwig``
^^^^^^^^^^^^^^^^

Normalize BigWig signal to a target total (e.g. 100M reads).  Useful for
making tracks comparable before training or visualization.

The ``--target`` flag accepts human-readable suffixes: ``100M``, ``50M``,
``100k``, etc.

.. code-block:: bash

   # Scale a single file to 100M total signal
   agt preprocess scale-bigwig \
       --input sample.bw \
       --output sample_scaled.bw \
       --target 100M

   # Scale multiple files
   agt preprocess scale-bigwig \
       --input "*.bw" \
       --output scaled/ \
       --target 100M

   # Just compute the scale factor without writing output
   agt preprocess scale-bigwig \
       --input sample.bw \
       --target 100M \
       --dry-run

JSON output:

.. code-block:: json

   {
     "files": [
       {
         "input": "sample.bw",
         "output": "scaled/sample.bw",
         "original_total": 287453120.0,
         "target_total": 100000000.0,
         "scale_factor": 0.3479
       }
     ]
   }

``--dry-run`` returns the same JSON but skips writing output files.


``agt serve``
-------------

Serve AlphaGenome predictions/scoring locally over gRPC and/or REST.

Requires: ``pip install alphagenome-pytorch[serving]``

.. code-block:: bash

   # gRPC on 127.0.0.1:50051
   agt serve \
       --weights model.pth \
       --fasta hg38.fa

   # gRPC + REST
   agt serve \
       --weights model.pth \
       --fasta hg38.fa \
       --rest-port 8080

   # Several model versions from one process; each request picks one
   agt serve \
       --weights ALL_FOLDS=model_all_folds.safetensors \
       --weights FOLD_0=model_fold_0.safetensors \
       --weights FOLD_1=model_fold_1.safetensors \
       --fasta hg38.fa \
       --rest-port 8080

Common options:

========================== ==========================================================
Flag                       Meaning
========================== ==========================================================
``--weights [V=]PATH``     PyTorch weights file. Repeat as ``VERSION=PATH`` to serve
                           several model versions (see below).
``--resident N``           With ``VERSION=PATH`` weights: keep at most ``N`` networks
                           loaded (default: all that were asked for).
``--fasta PATH``           Reference FASTA file.
``--gtf PATH``             Optional gene annotations for gene-centric scoring.
``--polya PATH``           Optional polyA annotations.
``--track-metadata PATH``  Optional parquet metadata for output metadata endpoints.
``--host HOST``            Bind host (default: ``127.0.0.1``).
``--grpc-port N``          gRPC port (default: ``50051``).
``--disable-grpc``         Disable gRPC serving.
``--grpc-tls-cert PEM``    Certificate chain. With ``--grpc-tls-key``, gRPC serves TLS.
``--grpc-tls-key PEM``     Private key for ``--grpc-tls-cert``.
``--rest-port N``          Enable REST serving on this port.
``--device STR``           Torch device (default: ``cpu``).
========================== ==========================================================

Serving several model versions:

AlphaGenome 1 has five networks, named as the official client names them:
``ALL_FOLDS`` (the distilled model) and ``FOLD_0`` to ``FOLD_3`` (each trained
with that fold held out). Give each one you want to serve as
``--weights VERSION=PATH``. One process then serves them all, and each request
picks one by ``model_version``.

- The default version is ``ALL_FOLDS`` if served, else the first one given. A
  request without ``model_version`` gets the default.
- The default network loads at startup. Each other network loads the first
  time a request asks for it, then stays loaded. ``--resident N`` keeps at most
  ``N`` loaded and unloads the least recently used one first.
- The networks share the FASTA, track metadata, annotations and scorer
  settings. Each network adds about 1.7 GiB on the device: 450 M parameters,
  held in float32 (the weights files are about half that size).
- The process runs one model call at a time, so a load or an unload never
  overlaps a running pass.
- Version names are case-insensitive. A file whose name looks like
  ``NAME=...`` needs a path prefix, such as ``./NAME=....pth``.
- ``VERSION=PATH`` weights serve base networks only: ``--checkpoint`` and
  ``--adapter-catalog`` still take one plain ``--weights PATH``.
- One labelled network, such as ``--weights FOLD_1=PATH``, declares its
  version. Requests for another version fail.
- With one plain ``--weights PATH`` (also with ``--checkpoint`` or
  ``--adapter-catalog``), the server does not know its version.
  A request that names a ``model_version`` fails (gRPC ``INVALID_ARGUMENT``,
  REST 400). Requests without one work as before.
- Every ``agt serve`` process runs one model call at a time, with any
  ``--weights`` form. The REST and gRPC servers share the lock, so concurrent
  requests wait instead of adding their activations on one GPU. Metadata
  requests do not wait.

See :doc:`/serving/grpc` and :doc:`/serving/rest` for how requests choose a
version.

Serving fine-tuned models and adapter bundles:

.. code-block:: bash

   # Serve a fine-tuned checkpoint, a local bundle directory, or a bundle URI
   agt serve --weights model.pth --fasta hg38.fa \
       --checkpoint runs/wtc11-atac/best.delta.pth

   # Serve many fine-tunes over a shared base from a catalog file
   agt serve --weights model.pth --fasta hg38.fa --rest-port 8080 \
       --adapter-catalog adapters.yaml

``--checkpoint SRC``
    Serve a fine-tuned model on top of ``--weights``. ``SRC`` may be a
    ``.delta.pth`` / ``.safetensors`` file, a local bundle directory, or a
    ``local:`` / ``file://`` / ``hf://`` bundle URI. A served single-organism
    fine-tune (e.g. mouse) defaults to its trained organism when a request
    omits ``organism``.

``--transfer-config PATH``
    TransferConfig JSON for older checkpoints that don't embed one.

``--no-merge-adapters``
    Keep adapter modules separate instead of merging them into the base weights.

``--adapter-catalog PATH``
    Serve multiple fine-tuned models over a shared base from a YAML/JSON
    catalog. Enables the REST ``/v1/models`` endpoints; gRPC then requires the
    ``alphagenome-model-id`` metadata header on every request. Mutually
    exclusive with ``--checkpoint``.

See :doc:`/serving/adapters` for the bundle format, catalog schema, REST/gRPC
behavior, and the full ``agt adapters`` workflow.


``agt adapters``
----------------

Package a fine-tuned **delta** checkpoint (``.delta.pth``) or delta-weights
export (``.safetensors``) into a shareable **adapter bundle** (a delta-weights
export plus an ``alphagenome_adapter.json`` manifest), and inspect, validate,
pull, or publish bundles. A full or merged checkpoint cannot be exported — it
has no separable adapter weights:

.. code-block:: bash

   # Build a bundle from a delta checkpoint
   agt adapters export \
       --checkpoint runs/wtc11-atac/best.delta.pth \
       --base-model your-org/alphagenome \
       --base-model-variant fold_1 \
       --base-weights fold_1.safetensors \
       --id wtc11-atac-lora --organism human --modality atac \
       --out dist/wtc11-atac-lora

   agt adapters inspect  dist/wtc11-atac-lora
   agt adapters validate dist/wtc11-atac-lora --base-weights model.pth
   agt adapters pull     hf://your-org/alphagenome-wtc11-atac-lora
   agt adapters publish  dist/wtc11-atac-lora hf://your-org/alphagenome-wtc11-atac-lora

Bundle management (``export`` / ``inspect`` / ``validate`` and local bundle
operations) works in the base installation. Install ``[hf]`` for ``hf://``
``pull`` / ``publish``, and ``[serving]`` to run ``agt serve``.
``--base-model-variant`` records a readable variant such as ``fold_1`` or
``all_folds``; ``--base-weights`` records the exact base tensor identity.

See :doc:`/serving/adapters` for the bundle layout, manifest schema, URI forms,
and catalog serving.


Dependency Gating
-----------------

Each subcommand checks for its required optional dependencies at runtime
and prints an actionable error message if they are missing:

.. code-block:: text

   $ agt predict --model model.pth --fasta hg38.fa
   Error: 'agt predict' requires additional dependencies.
   Install them with: pip install alphagenome-pytorch[inference]
