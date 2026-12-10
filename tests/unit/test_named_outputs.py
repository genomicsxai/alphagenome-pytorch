"""Unit tests for metadata-aware named outputs."""

import pytest
import torch

from alphagenome_pytorch.named_outputs import (
    NamedOutputs,
    TrackMetadata,
    TrackMetadataCatalog,
)


@pytest.mark.unit
def test_named_outputs_where_filters_by_extras():
    """Filter tracks by fields stored in extras (ontology_curie, etc.)."""
    rows = [
        {
            "organism": "human",
            "output_type": "atac",
            "track_name": "liver_track",
            "ontology_curie": "UBERON:0002107",
        },
        {
            "organism": "human",
            "output_type": "atac",
            "track_name": "brain_track",
            "ontology_curie": "UBERON:0000955",
        },
        {
            "organism": "human",
            "output_type": "atac",
            "track_name": "liver_track_2",
            "ontology_curie": "UBERON:0002107",
        },
    ]
    catalog = TrackMetadataCatalog.from_rows(rows)

    outputs = {"atac": {128: torch.randn(2, 8, 3)}}
    named = NamedOutputs.from_raw(outputs, organism=0, catalog=catalog)

    selected = named.atac[128].select(ontology_curie="UBERON:0002107")
    assert selected.tensor.shape[-1] == 2
    assert [track.track_name for track in selected.tracks] == ["liver_track", "liver_track_2"]


@pytest.mark.unit
def test_named_outputs_where_filters_by_core_attribute():
    """Filter tracks by core attributes (track_name, organism)."""
    rows = [
        {"organism": "human", "output_type": "atac", "track_name": "liver"},
        {"organism": "human", "output_type": "atac", "track_name": "brain"},
        {"organism": "human", "output_type": "atac", "track_name": "liver"},
    ]
    catalog = TrackMetadataCatalog.from_rows(rows)

    outputs = {"atac": {128: torch.randn(2, 8, 3)}}
    named = NamedOutputs.from_raw(outputs, organism=0, catalog=catalog)

    selected = named.atac[128].select(track_name="liver")
    assert selected.tensor.shape[-1] == 2


@pytest.mark.unit
def test_named_outputs_where_with_predicate():
    """Filter tracks using a custom predicate function."""
    rows = [
        {"organism": "human", "output_type": "atac", "track_name": "liver_sample_1"},
        {"organism": "human", "output_type": "atac", "track_name": "brain_sample"},
        {"organism": "human", "output_type": "atac", "track_name": "liver_sample_2"},
    ]
    catalog = TrackMetadataCatalog.from_rows(rows)

    outputs = {"atac": {128: torch.randn(2, 8, 3)}}
    named = NamedOutputs.from_raw(outputs, organism=0, catalog=catalog)

    selected = named.atac[128].select(predicate=lambda t: "liver" in t.track_name)
    assert selected.tensor.shape[-1] == 2
    assert all("liver" in t.track_name for t in selected.tracks)


@pytest.mark.unit
def test_named_outputs_where_with_collection():
    """Filter tracks using a collection of values (in-matching)."""
    rows = [
        {"organism": "human", "output_type": "atac", "track_name": "a", "biosample_type": "tissue"},
        {"organism": "human", "output_type": "atac", "track_name": "b", "biosample_type": "cell_line"},
        {"organism": "human", "output_type": "atac", "track_name": "c", "biosample_type": "primary_cell"},
    ]
    catalog = TrackMetadataCatalog.from_rows(rows)

    outputs = {"atac": {128: torch.randn(2, 8, 3)}}
    named = NamedOutputs.from_raw(outputs, organism=0, catalog=catalog)

    selected = named.atac[128].select(biosample_type=["tissue", "primary_cell"])
    assert selected.tensor.shape[-1] == 2
    assert [t.track_name for t in selected.tracks] == ["a", "c"]


@pytest.mark.unit
def test_named_outputs_without_catalog_uses_placeholders():
    """Without a catalog, placeholder tracks are generated and recognized as padding."""
    outputs = {"atac": {128: torch.randn(1, 4, 2)}}
    named = NamedOutputs.from_raw(outputs, organism=0, catalog=None, include_padding=True)

    tracks = named.atac[128].tracks
    assert tracks[0].track_name == "Padding"
    assert tracks[1].track_name == "Padding"
    assert all(t.is_padding for t in tracks)


@pytest.mark.unit
def test_model_named_outputs_loads_catalog_when_keeping_padding():
    """include_padding=True on a model without a catalog uses built-in metadata."""
    from types import SimpleNamespace

    from alphagenome_pytorch.model import AlphaGenome

    model = SimpleNamespace(_track_metadata_catalog=None)
    outputs = {"procap": {128: torch.randn(1, 4, 128)}}
    named = AlphaGenome.named_outputs(model, outputs, organism=0, include_padding=True)

    assert named.procap[128].num_tracks == 128
    assert int(named.procap[128].padding_mask().sum()) == 12
    assert model._track_metadata_catalog is not None


@pytest.mark.unit
def test_no_catalog_without_include_padding_raises():
    """Without a catalog, include_padding=False (default) raises ValueError."""
    outputs = {"atac": {128: torch.randn(1, 4, 2)}}

    with pytest.raises(ValueError, match="requires a metadata catalog"):
        NamedOutputs.from_raw(outputs, organism=0, catalog=None)


@pytest.mark.unit
def test_named_outputs_strict_metadata_requires_catalog_entries():
    """strict_metadata=True raises when catalog has no matching entries."""
    outputs = {"atac": {128: torch.randn(1, 4, 2)}}
    catalog = TrackMetadataCatalog()

    with pytest.raises(KeyError, match="No metadata found"):
        NamedOutputs.from_raw(outputs, organism=0, catalog=catalog, strict_metadata=True)


_EXPECTED_OUTPUTS = {
    "atac", "dnase", "procap", "cage", "rna_seq",
    "chip_tf", "chip_histone", "contact_maps",
    "splice_sites", "splice_site_usage", "splice_junctions",
}

_OLD_OUTPUT_NAMES = {
    "pair_activations", "splice_sites_classification",
    "splice_sites_usage", "splice_sites_junction",
}


@pytest.mark.unit
def test_load_builtin_human():
    """load_builtin('human') loads only human metadata."""
    catalog = TrackMetadataCatalog.load_builtin("human")
    assert 0 in catalog.organisms
    assert 1 not in catalog.organisms

    outputs = set(catalog.outputs(organism=0))
    assert outputs == _EXPECTED_OUTPUTS, f"Unexpected outputs: {outputs ^ _EXPECTED_OUTPUTS}"
    assert not outputs & _OLD_OUTPUT_NAMES, f"Old output names present: {outputs & _OLD_OUTPUT_NAMES}"


@pytest.mark.unit
def test_load_builtin_mouse():
    """load_builtin('mouse') loads only mouse metadata."""
    catalog = TrackMetadataCatalog.load_builtin("mouse")
    assert 1 in catalog.organisms
    assert 0 not in catalog.organisms

    outputs = set(catalog.outputs(organism=1))
    assert outputs == _EXPECTED_OUTPUTS, f"Unexpected outputs: {outputs ^ _EXPECTED_OUTPUTS}"
    assert not outputs & _OLD_OUTPUT_NAMES, f"Old output names present: {outputs & _OLD_OUTPUT_NAMES}"


@pytest.mark.unit
def test_load_builtin_default_loads_both():
    """load_builtin() with no argument loads both human and mouse."""
    catalog = TrackMetadataCatalog.load_builtin()
    assert 0 in catalog.organisms
    assert 1 in catalog.organisms

    for org in (0, 1):
        outputs = set(catalog.outputs(organism=org))
        assert outputs == _EXPECTED_OUTPUTS, f"Organism {org}: unexpected outputs: {outputs ^ _EXPECTED_OUTPUTS}"


@pytest.mark.unit
def test_load_builtin_padding_tracks_are_named_correctly():
    """Padding tracks in built-in metadata use 'Padding' as track_name."""
    catalog = TrackMetadataCatalog.load_builtin()
    for org in catalog.organisms:
        for output_name in catalog.outputs(organism=org):
            for track in catalog.get_tracks(output_name, organism=org):
                if track.is_padding:
                    assert track.track_name.lower() == "padding", (
                        f"Padding track in {output_name} org={org} has "
                        f"track_name='{track.track_name}', expected 'Padding' (case-insensitive)"
                    )


@pytest.mark.unit
def test_catalog_from_csv_loads_contact_maps(tmp_path):
    """Contact maps output name is loaded correctly from CSV."""
    csv_path = tmp_path / "tracks.csv"
    csv_path.write_text(
        "organism,output_type,track_name\n"
        "human,contact_maps,cm_0\n"
        "human,contact_maps,cm_1\n",
        encoding="utf-8",
    )

    catalog = TrackMetadataCatalog.from_file(csv_path)
    tracks = catalog.get_tracks("contact_maps", organism=0, num_tracks=2, strict=True)

    assert len(tracks) == 2
    assert tracks[0].output_name == "contact_maps"
    assert tracks[1].track_name == "cm_1"


@pytest.mark.unit
def test_catalog_to_rows_round_trip():
    """to_rows -> from_rows preserves all metadata fields including extras."""
    rows = [
        {
            "organism": "human",
            "output_type": "atac",
            "track_name": "track_a",
            "ontology_curie": "UBERON:0002107",
            "biosample_name": "K562",
        },
        {
            "organism": "human",
            "output_type": "atac",
            "track_name": "track_b",
            "ontology_curie": "UBERON:0001157",
            "biosample_name": "GM12878",
        },
        {
            "organism": "mouse",
            "output_type": "dnase",
            "track_name": "mouse_track",
            "biosample_name": "ES-Bruce4",
        },
    ]
    catalog = TrackMetadataCatalog.from_rows(rows)
    assert not catalog.is_empty()

    serialized = catalog.to_rows()
    restored = TrackMetadataCatalog.from_rows(serialized)

    for org_idx in (0, 1):
        for output in catalog.outputs(org_idx):
            original = catalog.get_tracks(output, organism=org_idx)
            restored_tracks = restored.get_tracks(output, organism=org_idx)
            assert len(original) == len(restored_tracks)
            for a, b in zip(original, restored_tracks):
                assert a.track_name == b.track_name
                assert a.extras == b.extras


def test_empty_catalog_is_empty_and_to_rows_empty():
    catalog = TrackMetadataCatalog()
    assert catalog.is_empty()
    assert catalog.to_rows() == []


def test_is_empty_true_when_outputs_have_no_tracks():
    """is_empty() is True even when an organism maps to outputs with empty
    track tuples (a present-but-truthy inner dict must not read as non-empty)."""
    catalog = TrackMetadataCatalog({0: {"atac": ()}})
    assert catalog.is_empty()


def test_to_rows_is_json_serializable_with_numpy_values():
    """Numpy/pandas scalars and arrays from parquet must survive to_rows() as
    native Python so the catalog can be json.dumps'd into a checkpoint."""
    np = pytest.importorskip("numpy")
    import json

    rows = [
        {
            "organism": np.int64(0),
            "output_type": "atac",
            "track_name": "t0",
            "n_reads": np.int64(123),
            "quality": np.float64(0.95),
            "flags": np.array([1, 2, 3]),
            "passed": np.bool_(True),
        }
    ]
    catalog = TrackMetadataCatalog.from_rows(rows)

    serialized = catalog.to_rows()
    # Must not raise — this is exactly what export_delta_weights does.
    json.dumps(serialized)

    track = catalog.get_tracks("atac", organism=0)[0]
    assert track.extras["n_reads"] == 123
    assert track.extras["quality"] == pytest.approx(0.95)
    assert track.extras["flags"] == [1, 2, 3]
    assert track.extras["passed"] is True


def test_track_metadata_extras_contain_non_core_fields():
    """Non-core fields are stored in extras dict."""
    rows = [
        {
            "organism": "human",
            "output_type": "atac",
            "track_name": "sample_1",
            "ontology_curie": "UBERON:0002107",
            "biosample_type": "tissue",
            "data_source": "encode",
            "custom_field": "custom_value",
        },
    ]
    catalog = TrackMetadataCatalog.from_rows(rows)
    tracks = catalog.get_tracks("atac", organism=0)

    assert len(tracks) == 1
    track = tracks[0]
    assert track.track_name == "sample_1"
    assert track.extras["ontology_curie"] == "UBERON:0002107"
    assert track.extras["biosample_type"] == "tissue"
    assert track.extras["data_source"] == "encode"
    assert track.extras["custom_field"] == "custom_value"


@pytest.mark.unit
def test_named_outputs_len():
    """NamedOutputs supports len()."""
    outputs = {"atac": {128: torch.randn(1, 4, 2)}, "dnase": {128: torch.randn(1, 4, 3)}}
    named = NamedOutputs.from_raw(outputs, organism=0, catalog=None, include_padding=True)
    assert len(named) == 2


@pytest.mark.unit
def test_named_outputs_dict_interface():
    """NamedOutputs supports dict-like access."""
    outputs = {"atac": {128: torch.randn(1, 4, 2)}}
    named = NamedOutputs.from_raw(outputs, organism=0, catalog=None, include_padding=True)

    assert "atac" in named
    assert list(named.keys()) == ["atac"]
    assert named.heads() == ["atac"]
    assert named.atac[128].num_tracks == 2


@pytest.mark.unit
def test_named_output_head_tracks_shared_across_resolutions():
    """NamedOutputHead exposes shared metadata without choosing resolution."""
    rows = [
        {"organism": "human", "output_type": "atac", "track_name": "liver", "strand": "+"},
        {"organism": "human", "output_type": "atac", "track_name": "brain", "strand": "-"},
    ]
    catalog = TrackMetadataCatalog.from_rows(rows)

    outputs = {"atac": {1: torch.randn(1, 128, 2), 128: torch.randn(1, 1, 2)}}
    named = NamedOutputs.from_raw(outputs, organism=0, catalog=catalog)

    head = named.atac
    assert head.num_tracks == 2
    assert [t.track_name for t in head.tracks] == ["liver", "brain"]


@pytest.mark.unit
def test_named_output_head_select_filters_all_resolutions():
    """NamedOutputHead.select() filters tensors at all resolutions."""
    rows = [
        {"organism": "human", "output_type": "atac", "track_name": "liver", "strand": "+"},
        {"organism": "human", "output_type": "atac", "track_name": "brain", "strand": "-"},
        {"organism": "human", "output_type": "atac", "track_name": "kidney", "strand": "+"},
    ]
    catalog = TrackMetadataCatalog.from_rows(rows)

    outputs = {"atac": {1: torch.randn(1, 128, 3), 128: torch.randn(1, 1, 3)}}
    named = NamedOutputs.from_raw(outputs, organism=0, catalog=catalog)

    filtered = named.atac.select(strand="+")
    assert filtered.num_tracks == 2
    assert filtered[1].tensor.shape[-1] == 2
    assert filtered[128].tensor.shape[-1] == 2
    assert [t.track_name for t in filtered.tracks] == ["liver", "kidney"]


@pytest.mark.unit
def test_named_output_head_select_order_independence():
    """head.select()[res] and head[res].select() give equivalent results."""
    rows = [
        {"organism": "human", "output_type": "atac", "track_name": "a", "strand": "+"},
        {"organism": "human", "output_type": "atac", "track_name": "b", "strand": "-"},
        {"organism": "human", "output_type": "atac", "track_name": "c", "strand": "+"},
    ]
    catalog = TrackMetadataCatalog.from_rows(rows)

    tensor_1bp = torch.randn(1, 128, 3)
    tensor_128bp = torch.randn(1, 1, 3)
    outputs = {"atac": {1: tensor_1bp, 128: tensor_128bp}}
    named = NamedOutputs.from_raw(outputs, organism=0, catalog=catalog)

    # Order 1: select first, then pick resolution
    via_head = named.atac.select(strand="+")[128]
    # Order 2: pick resolution first, then select
    via_tensor = named.atac[128].select(strand="+")

    assert via_head.num_tracks == via_tensor.num_tracks == 2
    assert [t.track_name for t in via_head.tracks] == [t.track_name for t in via_tensor.tracks]
    assert torch.equal(via_head.tensor, via_tensor.tensor)


@pytest.mark.unit
def test_named_output_head_to_dataframe():
    """NamedOutputHead.to_dataframe() returns a DataFrame without choosing resolution."""
    pd = pytest.importorskip("pandas")
    rows = [
        {"organism": "human", "output_type": "atac", "track_name": "liver", "strand": "+"},
        {"organism": "human", "output_type": "atac", "track_name": "brain", "strand": "-"},
    ]
    catalog = TrackMetadataCatalog.from_rows(rows)

    outputs = {"atac": {1: torch.randn(1, 128, 2), 128: torch.randn(1, 1, 2)}}
    named = NamedOutputs.from_raw(outputs, organism=0, catalog=catalog)

    df = named.atac.to_dataframe()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2
    assert list(df["track_name"]) == ["liver", "brain"]


@pytest.mark.unit
def test_named_output_head_indices_and_mask():
    """NamedOutputHead.indices() and .mask() work without choosing resolution."""
    rows = [
        {"organism": "human", "output_type": "atac", "track_name": "a", "strand": "+"},
        {"organism": "human", "output_type": "atac", "track_name": "b", "strand": "-"},
        {"organism": "human", "output_type": "atac", "track_name": "c", "strand": "+"},
    ]
    catalog = TrackMetadataCatalog.from_rows(rows)

    outputs = {"atac": {1: torch.randn(1, 128, 3), 128: torch.randn(1, 1, 3)}}
    named = NamedOutputs.from_raw(outputs, organism=0, catalog=catalog)

    indices = named.atac.indices(strand="+")
    assert indices == [0, 2]

    mask = named.atac.mask(strand="+")
    assert mask.tolist() == [True, False, True]


@pytest.mark.unit
def test_named_output_head_select_allow_empty():
    """NamedOutputHead.select(allow_empty=True) returns empty head."""
    rows = [
        {"organism": "human", "output_type": "atac", "track_name": "a", "strand": "+"},
    ]
    catalog = TrackMetadataCatalog.from_rows(rows)

    outputs = {"atac": {128: torch.randn(1, 1, 1)}}
    named = NamedOutputs.from_raw(outputs, organism=0, catalog=catalog)

    filtered = named.atac.select(strand="-", allow_empty=True)
    assert filtered.num_tracks == 0
    assert filtered[128].tensor.shape[-1] == 0


@pytest.mark.unit
def test_named_outputs_cross_head_select():
    """NamedOutputs.select() filters across all heads and resolutions."""
    rows = [
        {"organism": "human", "output_type": "atac", "track_name": "liver", "ontology_curie": "UBERON:0002107"},
        {"organism": "human", "output_type": "atac", "track_name": "brain", "ontology_curie": "UBERON:0000955"},
        {"organism": "human", "output_type": "dnase", "track_name": "liver_dnase", "ontology_curie": "UBERON:0002107"},
        {"organism": "human", "output_type": "dnase", "track_name": "heart_dnase", "ontology_curie": "UBERON:0000948"},
    ]
    catalog = TrackMetadataCatalog.from_rows(rows)

    outputs = {
        "atac": {128: torch.randn(1, 1, 2)},
        "dnase": {128: torch.randn(1, 1, 2)},
    }
    named = NamedOutputs.from_raw(outputs, organism=0, catalog=catalog)

    result = named.select(ontology_curie="UBERON:0002107")
    # Both heads should have matches
    assert ("atac", 128) in result
    assert ("dnase", 128) in result
    assert result[("atac", 128)].num_tracks == 1
    assert result[("dnase", 128)].num_tracks == 1
    assert result[("atac", 128)].tracks[0].track_name == "liver"
    assert result[("dnase", 128)].tracks[0].track_name == "liver_dnase"


# -----------------------------------------------------------------------------
# TrackMetadata attribute access tests
# -----------------------------------------------------------------------------


@pytest.mark.unit
def test_track_metadata_attribute_access():
    """TrackMetadata allows direct attribute access to extras fields."""
    track = TrackMetadata(
        track_index=0,
        output_name="atac",
        organism=0,
        track_name="liver_sample",
        extras={
            "ontology_curie": "UBERON:0002107",
            "biosample_type": "tissue",
        },
    )

    # Direct attribute access
    assert track.ontology_curie == "UBERON:0002107"
    assert track.biosample_type == "tissue"

    # Core attributes still work
    assert track.track_name == "liver_sample"
    assert track.organism == 0


@pytest.mark.unit
def test_track_metadata_attribute_error_for_missing():
    """TrackMetadata raises AttributeError for missing extras fields."""
    track = TrackMetadata(
        track_index=0,
        output_name="atac",
        organism=0,
        track_name="sample",
        extras={"existing": "value"},
    )

    with pytest.raises(AttributeError, match="no field 'nonexistent'"):
        _ = track.nonexistent


@pytest.mark.unit
def test_track_metadata_get_method():
    """TrackMetadata.get() provides safe access with defaults."""
    track = TrackMetadata(
        track_index=0,
        output_name="atac",
        organism=0,
        track_name="sample",
        extras={"ontology_curie": "UBERON:0002107"},
    )

    # Get existing extras field
    assert track.get("ontology_curie") == "UBERON:0002107"

    # Get core field
    assert track.get("track_name") == "sample"
    assert track.get("organism") == 0

    # Get missing field with default
    assert track.get("missing_field") is None
    assert track.get("missing_field", "fallback") == "fallback"


@pytest.mark.unit
def test_track_metadata_has_method():
    """TrackMetadata.has() checks if field exists and is not None."""
    track = TrackMetadata(
        track_index=0,
        output_name="atac",
        organism=0,
        track_name="sample",
        extras={
            "ontology_curie": "UBERON:0002107",
            "genetically_modified": None,  # Explicitly None
        },
    )

    # Field exists with value
    assert track.has("ontology_curie") is True
    assert track.has("track_name") is True  # Core field

    # Field is None or missing
    assert track.has("genetically_modified") is False  # Explicitly None
    assert track.has("nonexistent") is False  # Missing


@pytest.mark.unit
def test_select_with_none_matches_missing_fields():
    """select(field=None) matches tracks where field is missing or None."""
    rows = [
        {
            "organism": "human",
            "output_type": "chip_tf",
            "track_name": "ctcf_unmodified",
            "transcription_factor": "CTCF",
            # genetically_modified is missing
        },
        {
            "organism": "human",
            "output_type": "chip_tf",
            "track_name": "ctcf_modified",
            "transcription_factor": "CTCF",
            "genetically_modified": "Yes",
        },
        {
            "organism": "human",
            "output_type": "chip_tf",
            "track_name": "foxa1_unmodified",
            "transcription_factor": "FOXA1",
            # genetically_modified is missing
        },
    ]
    catalog = TrackMetadataCatalog.from_rows(rows)

    outputs = {"chip_tf": {128: torch.randn(1, 8, 3)}}
    named = NamedOutputs.from_raw(outputs, organism=0, catalog=catalog)

    # Select where genetically_modified is None (missing)
    unmodified = named.chip_tf[128].select(genetically_modified=None)
    assert unmodified.num_tracks == 2
    assert [t.track_name for t in unmodified.tracks] == ["ctcf_unmodified", "foxa1_unmodified"]


@pytest.mark.unit
def test_select_with_none_combined_with_other_filters():
    """select() can combine field=None with other criteria."""
    rows = [
        {
            "organism": "human",
            "output_type": "chip_tf",
            "track_name": "ctcf_1",
            "transcription_factor": "CTCF",
        },
        {
            "organism": "human",
            "output_type": "chip_tf",
            "track_name": "ctcf_2",
            "transcription_factor": "CTCF",
            "genetically_modified": "Yes",
        },
        {
            "organism": "human",
            "output_type": "chip_tf",
            "track_name": "foxa1_1",
            "transcription_factor": "FOXA1",
        },
    ]
    catalog = TrackMetadataCatalog.from_rows(rows)

    outputs = {"chip_tf": {128: torch.randn(1, 8, 3)}}
    named = NamedOutputs.from_raw(outputs, organism=0, catalog=catalog)

    # CTCF tracks where genetically_modified is None
    selected = named.chip_tf[128].select(
        transcription_factor="CTCF",
        genetically_modified=None,
    )
    assert selected.num_tracks == 1
    assert selected.tracks[0].track_name == "ctcf_1"


# -----------------------------------------------------------------------------
# Padding tests
# -----------------------------------------------------------------------------


def _make_padding_rows():
    """Helper: 3 real ATAC tracks + 2 padding tracks."""
    return [
        {"organism": "human", "output_type": "atac", "track_name": "liver", "ontology_curie": "UBERON:0002107"},
        {"organism": "human", "output_type": "atac", "track_name": "brain", "ontology_curie": "UBERON:0000955"},
        {"organism": "human", "output_type": "atac", "track_name": "heart", "ontology_curie": "UBERON:0000948"},
        {"organism": "human", "output_type": "atac", "track_name": "Padding"},
        {"organism": "human", "output_type": "atac", "track_name": "Padding"},
    ]


@pytest.mark.unit
def test_track_metadata_is_padding():
    """TrackMetadata.is_padding identifies padding tracks."""
    real = TrackMetadata(0, "atac", 0, "liver_sample")
    pad = TrackMetadata(1, "atac", 0, "Padding")
    pad_lower = TrackMetadata(2, "atac", 0, "padding")

    assert real.is_padding is False
    assert pad.is_padding is True
    assert pad_lower.is_padding is True


@pytest.mark.unit
def test_named_track_tensor_strip_padding():
    """NamedTrackTensor.strip_padding() removes padding channels."""
    catalog = TrackMetadataCatalog.from_rows(_make_padding_rows())

    tensor = torch.randn(1, 8, 5)
    outputs = {"atac": {128: tensor}}
    named = NamedOutputs.from_raw(outputs, organism=0, catalog=catalog, include_padding=True)

    stripped = named.atac[128].strip_padding()
    assert stripped.num_tracks == 3
    assert [t.track_name for t in stripped.tracks] == ["liver", "brain", "heart"]
    assert stripped.tensor.shape[-1] == 3
    # Verify tensor values match the first 3 channels
    assert torch.equal(stripped.tensor, tensor[..., :3])


@pytest.mark.unit
def test_named_track_tensor_strip_padding_noop_when_no_padding():
    """strip_padding() returns self when there are no padding tracks."""
    rows = [
        {"organism": "human", "output_type": "atac", "track_name": "liver"},
        {"organism": "human", "output_type": "atac", "track_name": "brain"},
    ]
    catalog = TrackMetadataCatalog.from_rows(rows)

    outputs = {"atac": {128: torch.randn(1, 8, 2)}}
    named = NamedOutputs.from_raw(outputs, organism=0, catalog=catalog, include_padding=True)

    original = named.atac[128]
    stripped = original.strip_padding()
    assert stripped is original  # Same object, not a copy


@pytest.mark.unit
def test_named_track_tensor_padding_mask():
    """padding_mask() returns True for real tracks, False for padding."""
    catalog = TrackMetadataCatalog.from_rows(_make_padding_rows())

    outputs = {"atac": {128: torch.randn(1, 8, 5)}}
    named = NamedOutputs.from_raw(outputs, organism=0, catalog=catalog, include_padding=True)

    mask = named.atac[128].padding_mask()
    assert mask.tolist() == [True, True, True, False, False]
    assert mask.dtype == torch.bool
    torch.testing.assert_close(
        catalog.valid_track_mask("atac", organism="human", num_tracks=5), mask
    )


@pytest.mark.unit
def test_catalog_valid_track_mask_requires_matching_metadata():
    catalog = TrackMetadataCatalog.from_rows(_make_padding_rows())

    with pytest.raises(KeyError, match="No metadata found"):
        catalog.valid_track_mask("atac", organism="mouse", num_tracks=5)
    with pytest.raises(ValueError, match="tensor has 4"):
        catalog.valid_track_mask("atac", organism="human", num_tracks=4)
    with pytest.raises(ValueError, match="Unknown organism"):
        catalog.valid_track_mask("atac", organism="typo", num_tracks=5)


@pytest.mark.unit
def test_named_output_head_strip_padding():
    """NamedOutputHead.strip_padding() strips padding at all resolutions."""
    catalog = TrackMetadataCatalog.from_rows(_make_padding_rows())

    outputs = {"atac": {1: torch.randn(1, 128, 5), 128: torch.randn(1, 1, 5)}}
    named = NamedOutputs.from_raw(outputs, organism=0, catalog=catalog, include_padding=True)

    stripped = named.atac.strip_padding()
    assert stripped.num_tracks == 3
    assert stripped[1].tensor.shape[-1] == 3
    assert stripped[128].tensor.shape[-1] == 3
    assert [t.track_name for t in stripped.tracks] == ["liver", "brain", "heart"]


@pytest.mark.unit
def test_named_output_head_padding_mask():
    """NamedOutputHead.padding_mask() works without choosing resolution."""
    catalog = TrackMetadataCatalog.from_rows(_make_padding_rows())

    outputs = {"atac": {1: torch.randn(1, 128, 5), 128: torch.randn(1, 1, 5)}}
    named = NamedOutputs.from_raw(outputs, organism=0, catalog=catalog, include_padding=True)

    mask = named.atac.padding_mask()
    assert mask.tolist() == [True, True, True, False, False]


@pytest.mark.unit
def test_named_outputs_strip_padding():
    """NamedOutputs.strip_padding() strips padding from all heads."""
    rows = _make_padding_rows() + [
        {"organism": "human", "output_type": "dnase", "track_name": "dnase_liver"},
        {"organism": "human", "output_type": "dnase", "track_name": "Padding"},
    ]
    catalog = TrackMetadataCatalog.from_rows(rows)

    outputs = {
        "atac": {128: torch.randn(1, 1, 5)},
        "dnase": {128: torch.randn(1, 1, 2)},
    }
    named = NamedOutputs.from_raw(outputs, organism=0, catalog=catalog, include_padding=True)

    stripped = named.strip_padding()
    assert stripped.atac[128].num_tracks == 3
    assert stripped.dnase[128].num_tracks == 1
    assert stripped.dnase[128].tracks[0].track_name == "dnase_liver"


@pytest.mark.unit
def test_from_raw_strips_padding_by_default():
    """NamedOutputs.from_raw() strips padding by default (include_padding=False)."""
    catalog = TrackMetadataCatalog.from_rows(_make_padding_rows())

    outputs = {"atac": {128: torch.randn(1, 8, 5)}}
    named = NamedOutputs.from_raw(outputs, organism=0, catalog=catalog)

    # Default: padding stripped
    assert named.atac[128].num_tracks == 3
    assert all(not t.is_padding for t in named.atac[128].tracks)


@pytest.mark.unit
def test_from_raw_include_padding_true_keeps_all_tracks():
    """include_padding=True keeps padding tracks in the result."""
    catalog = TrackMetadataCatalog.from_rows(_make_padding_rows())

    outputs = {"atac": {128: torch.randn(1, 8, 5)}}
    named = NamedOutputs.from_raw(outputs, organism=0, catalog=catalog, include_padding=True)

    assert named.atac[128].num_tracks == 5
    assert sum(t.is_padding for t in named.atac[128].tracks) == 2


@pytest.mark.unit
def test_catalog_padding_when_fewer_tracks_than_tensor():
    """When catalog has fewer tracks than tensor, padding tracks are added and strippable."""
    rows = [
        {"organism": "human", "output_type": "atac", "track_name": "liver"},
        {"organism": "human", "output_type": "atac", "track_name": "brain"},
    ]
    catalog = TrackMetadataCatalog.from_rows(rows)

    # Tensor has 5 tracks but catalog only has 2
    outputs = {"atac": {128: torch.randn(1, 8, 5)}}
    named = NamedOutputs.from_raw(outputs, organism=0, catalog=catalog, include_padding=True)

    assert named.atac[128].num_tracks == 5
    assert sum(t.is_padding for t in named.atac[128].tracks) == 3

    # Stripping removes the 3 padded tracks
    stripped = named.atac[128].strip_padding()
    assert stripped.num_tracks == 2
    assert [t.track_name for t in stripped.tracks] == ["liver", "brain"]


@pytest.mark.unit
def test_strip_padding_preserves_raw_dict():
    """strip_padding() does not modify the raw output dict."""
    catalog = TrackMetadataCatalog.from_rows(_make_padding_rows())

    tensor = torch.randn(1, 8, 5)
    outputs = {"atac": {128: tensor}}
    named = NamedOutputs.from_raw(outputs, organism=0, catalog=catalog)

    # Raw dict still has the original tensor
    assert named.as_dict()["atac"][128].shape[-1] == 5


@pytest.mark.unit
def test_strip_padding_reindexes_tracks():
    """After strip_padding(), track_index values are contiguous from 0."""
    catalog = TrackMetadataCatalog.from_rows(_make_padding_rows())

    outputs = {"atac": {128: torch.randn(1, 8, 5)}}
    named = NamedOutputs.from_raw(outputs, organism=0, catalog=catalog)

    indices = [t.track_index for t in named.atac[128].tracks]
    assert indices == [0, 1, 2]

