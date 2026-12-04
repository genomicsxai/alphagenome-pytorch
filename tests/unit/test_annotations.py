"""Tests for the shared GTF/parquet annotation reader."""

from __future__ import annotations

import gzip

import pandas as pd
import pytest

from alphagenome_pytorch.annotations import (
    GeneAnnotation,
    annotation_format,
    read_annotation,
)
from alphagenome_pytorch.variant_scoring import Interval

pytestmark = pytest.mark.unit

_GTF = (
    "##description: test\n"
    'chr1\tHAVANA\tgene\t101\t200\t.\t+\t.\tgene_id "ENSG1";\n'
    'chr1\tHAVANA\texon\t101\t150\t.\t+\t.\tgene_id "ENSG1";\n'
)


@pytest.mark.parametrize("name, expected", [
    ("gencode.v46.annotation.gtf", "gtf"),
    ("gencode.v46.annotation.gtf.gz", "gtf"),
    ("annotation.txt", "gtf"),
    ("annotation", "gtf"),
    ("annotation.parquet", "parquet"),
    ("annotation.PQ", "parquet"),
])
def test_annotation_format(name, expected):
    assert annotation_format(name) == expected


@pytest.mark.parametrize("name, message", [
    ("annotation.parquet.gz", "compressed parquet"),
    ("annotation.gtf.bgz", "rename it to end in .gz"),
    ("annotation.gtf.bz2", "only .gz compression"),
    ("annotation.gtf.xz", "only .gz compression"),
    ("annotation.gtf.zst", "only .gz compression"),
    ("annotation.gtf.zip", "only .gz compression"),
    ("annotation.gff3", "GFF3"),
    ("annotation.gff.gz", "GFF3"),
])
def test_unreadable_files_are_rejected(name, message):
    with pytest.raises(ValueError, match=message):
        annotation_format(name)


@pytest.mark.parametrize("name", ["mini.gtf", "mini.gtf.gz"])
def test_reads_gtf(tmp_path, name):
    pytest.importorskip("pyranges")
    path = tmp_path / name
    with (gzip.open if name.endswith(".gz") else open)(path, "wt") as fh:
        fh.write(_GTF)

    df = read_annotation(path)
    # GTF is 1-based inclusive; the frame is 0-based half-open.
    assert df[["Feature", "Start", "End"]].values.tolist() == [
        ["gene", 100, 200], ["exon", 100, 150],
    ]


def test_parquet_columns_are_projected(tmp_path):
    pytest.importorskip("pyarrow")
    path = tmp_path / "a.parquet"
    pd.DataFrame({"gene_id": ["ENSG1"], "Start": [0], "extra": [1]}).to_parquet(path)

    df = read_annotation(path, columns=["gene_id", "Start", "missing"])
    assert list(df.columns) == ["gene_id", "Start"]


def test_gene_annotation_reads_gzipped_gtf(tmp_path):
    pytest.importorskip("pyranges")
    path = tmp_path / "mini.gtf.gz"
    with gzip.open(path, "wt") as fh:
        fh.write(_GTF)

    ann = GeneAnnotation(path)
    assert ann.get_genes_in_interval(Interval("chr1", 0, 300)) == ["ENSG1"]
    assert ann._get_exons_for_gene("ENSG1") == [(100, 150)]


def test_gene_annotation_rejects_gzipped_parquet_at_construction(tmp_path):
    with pytest.raises(ValueError, match="compressed parquet"):
        GeneAnnotation(tmp_path / "annotation.parquet.gz")


@pytest.mark.parametrize("cls_name", ["GeneAnnotation", "PolyAAnnotation"])
def test_gtf_without_pyranges_fails_at_construction(tmp_path, monkeypatch, cls_name):
    import sys

    import alphagenome_pytorch.annotations as annotations

    monkeypatch.setitem(sys.modules, "pyranges", None)  # makes the import fail
    with pytest.raises(ImportError, match="pyranges is required"):
        getattr(annotations, cls_name)(tmp_path / "annotation.gtf.gz")


def test_legacy_import_path_still_works():
    from alphagenome_pytorch import annotations
    from alphagenome_pytorch.variant_scoring import annotations as legacy

    for name in ("GeneAnnotation", "GeneInfo", "PolyAAnnotation"):
        assert getattr(legacy, name) is getattr(annotations, name)


def test_partitioned_parquet_directory_reads_all_columns(tmp_path):
    pytest.importorskip("pyarrow")
    path = tmp_path / "a.parquet"
    pd.DataFrame({"gene_id": ["ENSG1", "ENSG2"], "Chromosome": ["chr1", "chr2"]}).to_parquet(
        path, partition_cols=["Chromosome"]
    )

    df = read_annotation(path, columns=["gene_id"])
    assert sorted(df["gene_id"]) == ["ENSG1", "ENSG2"]


def test_load_gene_table_reads_gzipped_gtf(tmp_path):
    pytest.importorskip("pyranges")
    from alphagenome_pytorch.extensions.finetuning.gene_annotation import load_gene_table

    path = tmp_path / "mini.gtf.gz"
    with gzip.open(path, "wt") as fh:
        fh.write(_GTF)

    genes = load_gene_table(str(path), filter_protein_coding=False)
    assert genes[["gene_id", "Start", "End"]].values.tolist() == [["ENSG1", 100, 200]]


def test_polya_annotation_reads_gzipped_gtf(tmp_path):
    pytest.importorskip("pyranges")
    from alphagenome_pytorch.annotations import PolyAAnnotation

    path = tmp_path / "polya.gtf.gz"
    with gzip.open(path, "wt") as fh:
        fh.write('chr1\tHAVANA\tpolyA_site\t151\t152\t.\t+\t.\tgene_id "1";\n')

    df = PolyAAnnotation(path).df
    assert df[["Chromosome", "Start", "End"]].values.tolist() == [["chr1", 150, 152]]
