"""Tests for serving several base networks from one ``agt serve`` process.

Covers ``--weights VERSION=PATH`` parsing, :class:`ModelVersionPool` (default
version, lazy loading, the resident limit, locking) and per-request routing
by ``model_version`` over gRPC and REST. Networks are fakes; the CLI test
patches out weight loading.
"""

from __future__ import annotations

import argparse
import http.client
import json
import threading
import time
from concurrent import futures
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import grpc
import pytest
import torch
from torch import nn

from alphagenome.models import dna_output
from alphagenome.protos import dna_model_pb2, dna_model_service_pb2, dna_model_service_pb2_grpc

from alphagenome_pytorch.model import AlphaGenome
from alphagenome_pytorch.extensions.serving.adapter import LocalDnaModelAdapter, SEQUENCE_LENGTH_16KB
from alphagenome_pytorch.extensions.serving.grpc_service import LocalDnaModelService
from alphagenome_pytorch.extensions.serving.rest_service import serve_rest
from alphagenome_pytorch.extensions.serving.scorer import VariantScorer
from alphagenome_pytorch.extensions.serving.versions import (
    MODEL_VERSIONS,
    ModelVersionLoadError,
    ModelVersionPool,
    UnknownModelVersionError,
    default_model_version,
    parse_weights,
)

from .serving_fakes import FakeAnndataModule, FakeRuntime, FakeScoringModel


# ---------------------------------------------------------------------------
# --weights parsing
# ---------------------------------------------------------------------------


def test_parse_plain_path_is_single_network():
    assert parse_weights('model.pth') is None
    assert parse_weights(['model.pth']) is None
    # A path whose text before '=' is not a plain name stays a path.
    assert parse_weights(['/data/run=3/model.pth']) is None
    assert parse_weights(['./a=b.pth']) is None


def test_parse_labelled_weights_keeps_order_and_upper_cases():
    parsed = parse_weights(['fold_1=/w/f1.safetensors', 'ALL_FOLDS=/w/all.safetensors'])
    assert parsed == {'FOLD_1': '/w/f1.safetensors', 'ALL_FOLDS': '/w/all.safetensors'}
    assert list(parsed) == ['FOLD_1', 'ALL_FOLDS']
    # The path may itself contain '='.
    assert parse_weights(['FOLD_0=/w/a=b.pth']) == {'FOLD_0': '/w/a=b.pth'}


@pytest.mark.parametrize(
    ('values', 'message'),
    [
        (['FOLD_4=/w/f4.pth'], 'unknown model version'),
        (['FOLD_0=/a.pth', 'fold_0=/b.pth'], 'more than once'),
        (['FOLD_0=/a.pth', '/b.pth'], 'label every --weights'),
        (['/a.pth', '/b.pth'], 'more than one plain'),
        (['FOLD_0='], 'no path'),
        ([], 'required'),
    ],
)
def test_parse_weights_rejects(values, message):
    with pytest.raises(ValueError, match=message):
        parse_weights(values)


def test_default_version_is_all_folds_else_first_given():
    assert default_model_version(['FOLD_2', 'ALL_FOLDS']) == 'ALL_FOLDS'
    assert default_model_version(['FOLD_2', 'FOLD_0']) == 'FOLD_2'


# ---------------------------------------------------------------------------
# ModelVersionPool
# ---------------------------------------------------------------------------


def _fake_adapter(version):
    """An adapter-shaped object whose network is a real (tiny) module."""
    return SimpleNamespace(version=version, runtime=SimpleNamespace(model=nn.Linear(2, 2)))


class _Loader:
    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    def __call__(self, version, path):
        self.calls.append((version, path))
        return _fake_adapter(version)


_WEIGHTS = {v: f'/w/{v.lower()}.safetensors' for v in MODEL_VERSIONS}


def test_pool_loads_only_the_default_at_startup():
    load = _Loader()
    pool = ModelVersionPool(_WEIGHTS, load)
    assert pool.default_version == 'ALL_FOLDS'
    assert load.calls == [('ALL_FOLDS', '/w/all_folds.safetensors')]
    assert pool.resident == ['ALL_FOLDS']


def test_pool_uses_a_preloaded_default_without_loading():
    load = _Loader()
    first = _fake_adapter('ALL_FOLDS')
    pool = ModelVersionPool(_WEIGHTS, load, adapters={'ALL_FOLDS': first})
    assert load.calls == []
    with pool.acquire('ALL_FOLDS') as adapter:
        assert adapter is first


def test_pool_default_without_all_folds_is_first_given():
    load = _Loader()
    pool = ModelVersionPool({'FOLD_2': '/f2', 'FOLD_0': '/f0'}, load)
    assert pool.default_version == 'FOLD_2'
    assert load.calls == [('FOLD_2', '/f2')]


def test_pool_loads_a_version_on_first_use_then_keeps_it():
    load = _Loader()
    pool = ModelVersionPool(_WEIGHTS, load)
    with pool.acquire('FOLD_1') as adapter:
        assert adapter.version == 'FOLD_1'
    with pool.acquire('FOLD_1') as again:
        assert again is adapter
    assert [v for v, _ in load.calls] == ['ALL_FOLDS', 'FOLD_1']
    assert pool.resident == ['ALL_FOLDS', 'FOLD_1']


def test_pool_resolve():
    pool = ModelVersionPool({'ALL_FOLDS': '/a', 'FOLD_1': '/f1'}, _Loader())
    # The official client sends '' when no version is set.
    assert pool.resolve('') == 'ALL_FOLDS'
    assert pool.resolve(None) == 'ALL_FOLDS'
    assert pool.resolve('fold_1') == 'FOLD_1'
    with pytest.raises(UnknownModelVersionError) as exc_info:
        pool.resolve('FOLD_3')
    message = str(exc_info.value)
    assert 'FOLD_3' in message and 'ALL_FOLDS, FOLD_1' in message
    assert isinstance(exc_info.value, ValueError)
    with pytest.raises(UnknownModelVersionError):
        pool.resolve(3)


def test_pool_resident_limit_evicts_least_recently_used():
    load = _Loader()
    pool = ModelVersionPool(_WEIGHTS, load, resident=2)
    with pool.acquire('FOLD_0') as fold_0:
        pass
    # Use ALL_FOLDS again, so FOLD_0 is now the least recently used.
    with pool.acquire('ALL_FOLDS') as all_folds:
        pass
    with pool.acquire('FOLD_1'):
        pass
    assert pool.resident == ['ALL_FOLDS', 'FOLD_1']
    # The evicted network's storage is released even though `fold_0` still
    # refers to the adapter.
    assert fold_0.runtime.model.weight.is_meta
    assert not all_folds.runtime.model.weight.is_meta
    # An evicted version loads again on demand.
    with pool.acquire('FOLD_0') as reloaded:
        assert reloaded is not fold_0
    assert [v for v, _ in load.calls] == ['ALL_FOLDS', 'FOLD_0', 'FOLD_1', 'FOLD_0']
    assert pool.resident == ['FOLD_0', 'FOLD_1']


def test_pool_resident_one_swaps_networks():
    load = _Loader()
    pool = ModelVersionPool({'ALL_FOLDS': '/a', 'FOLD_0': '/f0'}, load, resident=1)
    with pool.acquire('FOLD_0'):
        pass
    assert pool.resident == ['FOLD_0']
    with pool.acquire('ALL_FOLDS'):
        pass
    assert pool.resident == ['ALL_FOLDS']
    assert [v for v, _ in load.calls] == ['ALL_FOLDS', 'FOLD_0', 'ALL_FOLDS']


def test_pool_rejects_bad_arguments():
    with pytest.raises(ValueError):
        ModelVersionPool({}, _Loader())
    with pytest.raises(ValueError):
        ModelVersionPool({'FOLD_9': '/x'}, _Loader())
    with pytest.raises(ValueError):
        ModelVersionPool(_WEIGHTS, _Loader(), resident=0)
    with pytest.raises(ValueError):
        ModelVersionPool({'FOLD_0': '/f0'}, _Loader(), default_version='ALL_FOLDS')


def test_pool_load_never_overlaps_a_running_pass():
    """A request for an unloaded version waits until the running pass ends."""
    events: list[str] = []
    in_pass = threading.Event()
    finish_pass = threading.Event()

    def load(version, path):
        events.append(f'load {version}')
        return _fake_adapter(version)

    pool = ModelVersionPool({'ALL_FOLDS': '/a', 'FOLD_0': '/f0'}, load)
    events.clear()

    def running_pass():
        with pool.acquire('ALL_FOLDS'):
            events.append('pass start')
            in_pass.set()
            finish_pass.wait(timeout=5)
            events.append('pass end')

    def fold_request():
        with pool.acquire('FOLD_0'):
            events.append('fold pass')

    first = threading.Thread(target=running_pass)
    first.start()
    assert in_pass.wait(timeout=5)
    second = threading.Thread(target=fold_request)
    second.start()
    second.join(timeout=0.2)
    assert second.is_alive()  # blocked behind the running pass
    assert events == ['pass start']
    finish_pass.set()
    first.join(timeout=5)
    second.join(timeout=5)
    assert events == ['pass start', 'pass end', 'load FOLD_0', 'fold pass']


def test_pool_metadata_adapter_takes_no_lock():
    metadata_adapter = object()
    pool = ModelVersionPool(
        {'ALL_FOLDS': '/a'}, _Loader(), metadata_adapter=metadata_adapter,
    )
    in_pass = threading.Event()
    finish_pass = threading.Event()

    def running_pass():
        with pool.acquire('ALL_FOLDS'):
            in_pass.set()
            finish_pass.wait(timeout=5)

    thread = threading.Thread(target=running_pass)
    thread.start()
    try:
        assert in_pass.wait(timeout=5)
        assert pool.metadata_adapter() is metadata_adapter
    finally:
        finish_pass.set()
        thread.join(timeout=5)


def test_pool_list_models():
    pool = ModelVersionPool({'FOLD_0': '/f0', 'ALL_FOLDS': '/a'}, _Loader())
    cards = pool.list_models()
    assert [c['id'] for c in cards] == ['FOLD_0', 'ALL_FOLDS']
    assert cards[1] == {
        'id': 'ALL_FOLDS', 'kind': 'base', 'label': 'ALL_FOLDS',
        'model_version': 'ALL_FOLDS', 'default': True, 'resident': True,
    }
    assert cards[0]['default'] is False and cards[0]['resident'] is False


# ---------------------------------------------------------------------------
# Transports
# ---------------------------------------------------------------------------


class _RecordingRuntime(FakeRuntime):
    """A fake runtime that records which version ran each prediction."""

    def __init__(self, version, calls):
        super().__init__()
        self.version = version
        self.calls = calls

    def predict(self, sequence, organism=None, **kwargs):
        self.calls.append(self.version)
        return super().predict(sequence, organism, **kwargs)


def _transport_pool(monkeypatch, versions=('ALL_FOLDS', 'FOLD_0', 'FOLD_1')):
    monkeypatch.setitem(__import__('sys').modules, 'anndata', FakeAnndataModule)
    calls: list[str] = []
    loaded: list[str] = []

    def load(version, path):
        del path
        loaded.append(version)
        runtime = _RecordingRuntime(version, calls)
        return LocalDnaModelAdapter(runtime, scorer=VariantScorer(runtime, FakeScoringModel()))

    pool = ModelVersionPool(
        {v: f'/w/{v}' for v in versions}, load,
        metadata_adapter=LocalDnaModelAdapter(FakeRuntime()),
    )
    return pool, calls, loaded


@pytest.fixture
def grpc_pool(monkeypatch):
    pool, calls, loaded = _transport_pool(monkeypatch)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    dna_model_service_pb2_grpc.add_DnaModelServiceServicer_to_server(
        LocalDnaModelService(pool), server,
    )
    port = server.add_insecure_port('127.0.0.1:0')
    server.start()
    channel = grpc.insecure_channel(f'127.0.0.1:{port}')
    try:
        yield dna_model_service_pb2_grpc.DnaModelServiceStub(channel), calls, loaded
    finally:
        channel.close()
        server.stop(grace=0.0)


def _predict_request(model_version=''):
    return dna_model_service_pb2.PredictSequenceRequest(
        sequence='A' * SEQUENCE_LENGTH_16KB,
        organism=dna_model_pb2.ORGANISM_HOMO_SAPIENS,
        requested_outputs=[dna_output.OutputType.DNASE.to_proto()],
        model_version=model_version,
    )


def _initial_metadata(call):
    return dict(call.initial_metadata())


def test_grpc_routes_by_model_version(grpc_pool):
    stub, calls, loaded = grpc_pool
    call = stub.PredictSequence(iter([_predict_request('FOLD_1')]))
    assert len(list(call)) == 1
    assert calls == ['FOLD_1']
    assert loaded == ['ALL_FOLDS', 'FOLD_1']
    assert _initial_metadata(call)['alphagenome-model-version'] == 'FOLD_1'


def test_grpc_empty_model_version_uses_default(grpc_pool):
    stub, calls, loaded = grpc_pool
    call = stub.PredictSequence(iter([_predict_request('')]))
    list(call)
    assert calls == ['ALL_FOLDS']
    assert loaded == ['ALL_FOLDS']
    assert _initial_metadata(call)['alphagenome-model-version'] == 'ALL_FOLDS'


def test_grpc_unserved_version_is_invalid_argument(grpc_pool):
    stub, calls, loaded = grpc_pool
    with pytest.raises(grpc.RpcError) as exc_info:
        list(stub.PredictSequence(iter([_predict_request('FOLD_3')])))
    assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    details = exc_info.value.details()
    assert 'FOLD_3' in details and 'ALL_FOLDS, FOLD_0, FOLD_1' in details
    assert calls == [] and loaded == ['ALL_FOLDS']


def test_grpc_model_id_is_rejected_in_version_mode(grpc_pool):
    """As in REST, a pool does not silently ignore a catalog model id."""
    stub, calls, loaded = grpc_pool
    with pytest.raises(grpc.RpcError) as exc_info:
        list(stub.PredictSequence(
            iter([_predict_request('FOLD_1')]),
            metadata=(('alphagenome-model-id', 'lora'),),
        ))
    assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert 'model_version' in exc_info.value.details()
    assert calls == [] and loaded == ['ALL_FOLDS']


def test_grpc_metadata_needs_no_network(grpc_pool):
    stub, calls, loaded = grpc_pool
    responses = list(stub.GetMetadata(
        dna_model_service_pb2.MetadataRequest(organism=dna_model_pb2.ORGANISM_HOMO_SAPIENS)
    ))
    assert len(responses) == 1
    assert responses[0].output_metadata
    assert calls == [] and loaded == ['ALL_FOLDS']


@pytest.fixture
def rest_pool(monkeypatch):
    pool, calls, loaded = _transport_pool(monkeypatch)
    server = serve_rest(pool, host='127.0.0.1', port=0, wait=False)
    host, port = server.server_address
    try:
        yield (host, port), calls, loaded
    finally:
        server.shutdown()
        server.server_close()


def _request(address, method, path, body=None):
    conn = http.client.HTTPConnection(*address, timeout=10)
    try:
        payload = json.dumps(body).encode('utf-8') if body is not None else None
        conn.request(method, path, body=payload, headers={'Content-Type': 'application/json'})
        response = conn.getresponse()
        return response.status, json.loads(response.read().decode('utf-8'))
    finally:
        conn.close()


def _predict_body(**extra):
    return {
        'sequence': 'A' * SEQUENCE_LENGTH_16KB,
        'organism': 'HOMO_SAPIENS',
        'requested_outputs': ['DNASE'],
        **extra,
    }


def test_rest_routes_by_model_version(rest_pool):
    address, calls, loaded = rest_pool
    status, payload = _request(
        address, 'POST', '/v1/predict_sequence', _predict_body(model_version='fold_0'),
    )
    assert status == 200
    assert payload['model_version'] == 'FOLD_0'
    assert payload['output']['dnase'] is not None
    assert calls == ['FOLD_0']
    assert loaded == ['ALL_FOLDS', 'FOLD_0']


def test_rest_omitted_model_version_uses_default(rest_pool):
    address, calls, _ = rest_pool
    status, payload = _request(address, 'POST', '/v1/predict_sequence', _predict_body())
    assert status == 200
    assert payload['model_version'] == 'ALL_FOLDS'
    assert calls == ['ALL_FOLDS']


def test_rest_variant_route_routes_by_model_version(rest_pool):
    address, calls, _ = rest_pool
    body = {
        'interval': {'chromosome': 'chr1', 'start': 0, 'end': SEQUENCE_LENGTH_16KB},
        'variant': {
            'chromosome': 'chr1', 'position': 100,
            'reference_bases': 'A', 'alternate_bases': 'C',
        },
        'requested_outputs': ['DNASE'],
        'model_version': 'FOLD_1',
    }
    status, payload = _request(address, 'POST', '/v1/predict_variant', body)
    assert status == 200, payload
    assert payload['model_version'] == 'FOLD_1'


def test_rest_unserved_version_is_400(rest_pool):
    address, calls, loaded = rest_pool
    status, payload = _request(
        address, 'POST', '/v1/predict_sequence', _predict_body(model_version='FOLD_2'),
    )
    assert status == 400
    assert 'FOLD_2' in payload['error']
    assert 'ALL_FOLDS, FOLD_0, FOLD_1' in payload['error']
    assert calls == [] and loaded == ['ALL_FOLDS']


def test_rest_model_id_is_rejected_in_version_mode(rest_pool):
    address, calls, _ = rest_pool
    status, payload = _request(
        address, 'POST', '/v1/predict_sequence', _predict_body(model_id='FOLD_0'),
    )
    assert status == 400
    assert 'model_version' in payload['error']
    status, _ = _request(
        address, 'POST', '/v1/models/FOLD_0/predict_sequence', _predict_body(),
    )
    assert status == 400
    assert calls == []


def test_rest_models_lists_versions(rest_pool):
    address, _, _ = rest_pool
    status, payload = _request(address, 'GET', '/v1/models')
    assert status == 200
    assert payload['default_model_version'] == 'ALL_FOLDS'
    assert [m['model_version'] for m in payload['models']] == ['ALL_FOLDS', 'FOLD_0', 'FOLD_1']
    assert [m['resident'] for m in payload['models']] == [True, False, False]


def test_rest_output_metadata_lists_versions(rest_pool):
    address, calls, loaded = rest_pool
    status, payload = _request(address, 'GET', '/v1/output_metadata?organism=HOMO_SAPIENS')
    assert status == 200
    assert payload['model_versions'] == ['ALL_FOLDS', 'FOLD_0', 'FOLD_1']
    assert payload['default_model_version'] == 'ALL_FOLDS'
    assert payload['model_version'] == 'ALL_FOLDS'
    assert payload['metadata']['outputs']['DNASE']
    status, payload = _request(address, 'GET', '/v1/output_metadata?model_version=FOLD_1')
    assert status == 200 and payload['model_version'] == 'FOLD_1'
    status, payload = _request(address, 'GET', '/v1/output_metadata?model_version=FOLD_3')
    assert status == 400 and 'FOLD_3' in payload['error']
    # Metadata never loads or runs a network.
    assert calls == [] and loaded == ['ALL_FOLDS']


# ---------------------------------------------------------------------------
# CLI construction
# ---------------------------------------------------------------------------


def _version_args(tmp_path, weights, **overrides):
    fasta = tmp_path / 'genome.fa'
    fasta.write_text('>chr1\n' + 'ACGT' * 64 + '\n')
    base = dict(
        checkpoint=None,
        adapter_catalog=None,
        weights=weights,
        fasta=str(fasta),
        gtf=None,
        polya=None,
        device='cpu',
        track_metadata=None,
        log_level='INFO',
        resident=None,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def _stub_model():
    model = torch.nn.Module()
    model.num_organisms = 2
    return model


def _weights_files(tmp_path, versions):
    paths = {}
    for version in versions:
        path = tmp_path / f'{version.lower()}.safetensors'
        path.write_bytes(b'')
        paths[version] = str(path)
    return paths


def test_build_version_pool_shares_everything_but_the_network(tmp_path):
    from alphagenome_pytorch.extensions.serving.cli import (
        _build_version_pool,
        _parse_weights_args,
    )

    files = _weights_files(tmp_path, ['FOLD_1', 'ALL_FOLDS'])
    args = _version_args(tmp_path, [f'FOLD_1={files["FOLD_1"]}', f'ALL_FOLDS={files["ALL_FOLDS"]}'])
    versions = _parse_weights_args(args)
    assert list(versions) == ['FOLD_1', 'ALL_FOLDS']

    loaded: list[str] = []

    def load_base_model(path, device):
        loaded.append(path)
        return _stub_model()

    catalog = MagicMock()
    catalog.organisms = []
    with (
        patch('alphagenome_pytorch.extensions.serving.cli._load_base_model', side_effect=load_base_model),
        patch('alphagenome_pytorch.extensions.serving.cli._load_metadata_catalog', return_value=catalog),
    ):
        pool = _build_version_pool(args, versions)
        # Startup loads the default network only, even though FOLD_1 came first.
        assert pool.default_version == 'ALL_FOLDS'
        assert loaded == [files['ALL_FOLDS']]
        with pool.acquire('ALL_FOLDS') as default:
            pass
        with pool.acquire('FOLD_1') as fold:
            pass
    assert loaded == [files['ALL_FOLDS'], files['FOLD_1']]

    assert isinstance(fold, LocalDnaModelAdapter)
    assert isinstance(fold.scorer, VariantScorer)
    assert fold.runtime.model is not default.runtime.model
    assert fold.scorer.scoring_model.model is fold.runtime.model
    assert fold.scorer.runtime is fold.runtime
    # Shared: FASTA handles, track metadata, annotations, scoring metadata.
    assert fold.runtime.sequence_source is default.runtime.sequence_source
    assert fold.runtime.metadata_catalog is catalog
    assert default.runtime.metadata_catalog is catalog
    scoring, default_scoring = fold.scorer.scoring_model, default.scorer.scoring_model
    assert scoring._fasta_extractor is default_scoring._fasta_extractor
    assert scoring._track_metadata is default_scoring._track_metadata
    # Output metadata comes from a network-free adapter.
    assert pool.metadata_adapter().runtime.model is None
    assert pool.metadata_adapter().runtime.metadata_catalog is catalog


def test_parse_weights_args_single_plain_path_unchanged(tmp_path):
    from alphagenome_pytorch.extensions.serving.cli import _parse_weights_args

    args = _version_args(tmp_path, ['/fake/model.pth'])
    assert _parse_weights_args(args) is None
    assert args.weights == '/fake/model.pth'


@pytest.mark.parametrize(
    ('overrides', 'message'),
    [
        ({'checkpoint': '/c.delta.pth'}, 'base networks only'),
        ({'adapter_catalog': '/cat.yaml'}, 'base networks only'),
        ({'resident': 0}, 'at least 1'),
    ],
)
def test_parse_weights_args_rejects(tmp_path, overrides, message):
    from alphagenome_pytorch.extensions.serving.cli import _parse_weights_args

    files = _weights_files(tmp_path, ['ALL_FOLDS'])
    args = _version_args(tmp_path, [f'ALL_FOLDS={files["ALL_FOLDS"]}'], **overrides)
    with pytest.raises(SystemExit, match=message):
        _parse_weights_args(args)


def test_parse_weights_args_rejects_missing_files_and_stray_resident(tmp_path):
    from alphagenome_pytorch.extensions.serving.cli import _parse_weights_args

    args = _version_args(tmp_path, ['ALL_FOLDS=/nope/all.safetensors'])
    with pytest.raises(SystemExit, match='not found: ALL_FOLDS=/nope'):
        _parse_weights_args(args)
    args = _version_args(tmp_path, ['/fake/model.pth'], resident=2)
    with pytest.raises(SystemExit, match='--resident applies'):
        _parse_weights_args(args)
    args = _version_args(tmp_path, ['FOLD_7=/w.pth'])
    with pytest.raises(SystemExit, match='unknown model version'):
        _parse_weights_args(args)


def test_serve_argparse_accepts_repeated_weights():
    from alphagenome_pytorch.cli.serve import register

    parser = argparse.ArgumentParser()
    register(parser.add_subparsers())
    args = parser.parse_args([
        'serve', '--weights', 'ALL_FOLDS=/a', '--weights', 'FOLD_0=/f0',
        '--fasta', 'hg38.fa', '--resident', '2',
    ])
    assert args.weights == ['ALL_FOLDS=/a', 'FOLD_0=/f0']
    assert args.resident == 2
    args = parser.parse_args(['serve', '--weights', '/m.pth', '--fasta', 'hg38.fa'])
    assert args.weights == ['/m.pth'] and args.resident is None


# ---------------------------------------------------------------------------
# Review follow-ups: lock-free discovery, load failures, unknown routes
# ---------------------------------------------------------------------------


def test_pool_resident_and_list_models_take_no_lock():
    """GET /v1/models must not wait behind a running pass."""
    pool = ModelVersionPool({'ALL_FOLDS': '/a', 'FOLD_0': '/b'}, _Loader())
    in_pass = threading.Event()
    finish_pass = threading.Event()

    def running_pass():
        with pool.acquire('ALL_FOLDS'):
            in_pass.set()
            finish_pass.wait(timeout=5)

    thread = threading.Thread(target=running_pass)
    thread.start()
    try:
        assert in_pass.wait(timeout=5)
        result: list = []
        reader = threading.Thread(target=lambda: result.append(pool.list_models()))
        reader.start()
        reader.join(timeout=2)
        assert not reader.is_alive(), 'list_models waited for the pool lock'
        assert [m['resident'] for m in result[0]] == [True, False]
    finally:
        finish_pass.set()
        thread.join(timeout=5)


def _failing_load(version, path):
    if version == 'FOLD_0':
        raise FileNotFoundError(path)
    return _fake_adapter(version)


def test_pool_load_failure_hides_the_path_and_keeps_serving():
    pool = ModelVersionPool(
        {'ALL_FOLDS': '/a', 'FOLD_0': '/secret/fold_0.safetensors'}, _failing_load,
    )
    with pytest.raises(ModelVersionLoadError) as exc_info:
        with pool.acquire('FOLD_0'):
            pass
    assert 'FOLD_0' in str(exc_info.value)
    assert '/secret' not in str(exc_info.value)
    assert pool.resident == ['ALL_FOLDS']
    with pool.acquire('ALL_FOLDS') as adapter:
        assert adapter.version == 'ALL_FOLDS'


def _failing_transport_pool(monkeypatch):
    monkeypatch.setitem(__import__('sys').modules, 'anndata', FakeAnndataModule)

    def load(version, path):
        if version == 'FOLD_0':
            raise FileNotFoundError(path)
        return LocalDnaModelAdapter(FakeRuntime())

    return ModelVersionPool(
        {'ALL_FOLDS': '/w/a', 'FOLD_0': '/secret/fold_0'}, load,
        metadata_adapter=LocalDnaModelAdapter(FakeRuntime()),
    )


def test_grpc_load_failure_is_internal(monkeypatch):
    pool = _failing_transport_pool(monkeypatch)
    for stub in _start_grpc(pool):
        with pytest.raises(grpc.RpcError) as exc_info:
            list(stub.PredictSequence(iter([_predict_request('FOLD_0')])))
        assert exc_info.value.code() == grpc.StatusCode.INTERNAL
        assert '/secret' not in exc_info.value.details()


def test_rest_load_failure_is_500(monkeypatch):
    pool = _failing_transport_pool(monkeypatch)
    for address in _start_rest(pool):
        status, payload = _request(
            address, 'POST', '/v1/predict_sequence', _predict_body(model_version='FOLD_0'),
        )
        assert status == 500
        assert 'FOLD_0' in payload['error'] and '/secret' not in payload['error']


def test_rest_unknown_route_loads_no_network(rest_pool):
    address, calls, loaded = rest_pool
    status, _ = _request(
        address, 'POST', '/v1/no_such_route', _predict_body(model_version='FOLD_1'),
    )
    assert status == 404
    assert calls == [] and loaded == ['ALL_FOLDS']


# ---------------------------------------------------------------------------
# Servers without a version pool reject an explicit model_version
# ---------------------------------------------------------------------------


def _start_grpc(target):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    dna_model_service_pb2_grpc.add_DnaModelServiceServicer_to_server(
        LocalDnaModelService(target), server,
    )
    port = server.add_insecure_port('127.0.0.1:0')
    server.start()
    channel = grpc.insecure_channel(f'127.0.0.1:{port}')
    try:
        yield dna_model_service_pb2_grpc.DnaModelServiceStub(channel)
    finally:
        channel.close()
        server.stop(grace=0.0)


def _start_rest(target):
    server = serve_rest(target, host='127.0.0.1', port=0, wait=False)
    try:
        yield server.server_address
    finally:
        server.shutdown()
        server.server_close()


def _plain_adapter(monkeypatch):
    monkeypatch.setitem(__import__('sys').modules, 'anndata', FakeAnndataModule)
    runtime = FakeRuntime()
    return LocalDnaModelAdapter(runtime, scorer=VariantScorer(runtime, FakeScoringModel()))


@pytest.mark.parametrize(
    ('requested', 'ok'), [('', True), ('ALL_FOLDS', False), ('FOLD_1', False)],
)
def test_grpc_plain_server_rejects_explicit_version(monkeypatch, requested, ok):
    for stub in _start_grpc(_plain_adapter(monkeypatch)):
        call = stub.PredictSequence(iter([_predict_request(requested)]))
        if ok:
            assert len(list(call)) == 1
            continue
        with pytest.raises(grpc.RpcError) as exc_info:
            list(call)
        assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        assert '--weights VERSION=PATH' in exc_info.value.details()


def test_grpc_plain_server_rejects_version_on_scoring_rpc(monkeypatch):
    from alphagenome.data import genome

    request = dna_model_service_pb2.ScoreVariantRequest(
        interval=genome.Interval('chr1', 0, SEQUENCE_LENGTH_16KB).to_proto(),
        variant=genome.Variant('chr1', 10, 'A', 'C').to_proto(),
        organism=dna_model_pb2.ORGANISM_HOMO_SAPIENS,
        model_version='FOLD_0',
    )
    for stub in _start_grpc(_plain_adapter(monkeypatch)):
        with pytest.raises(grpc.RpcError) as exc_info:
            list(stub.ScoreVariant(iter([request])))
        assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_grpc_catalog_server_rejects_explicit_version(monkeypatch):
    """The check runs before catalog routing, so no adapter is built."""
    from alphagenome_pytorch.extensions.serving.router import (
        ServedModelEntry,
        ServedModelRouter,
    )

    monkeypatch.setitem(__import__('sys').modules, 'anndata', FakeAnndataModule)
    router = ServedModelRouter(
        base_model=nn.Linear(4, 4),
        runtime=FakeRuntime(),
        entries=[ServedModelEntry(
            id='m1', label='M1', kind='adapter', base_model_hash='sha256:demo',
        )],
        adapter_factory=lambda r, e: object(),
    )
    for stub in _start_grpc(router):
        with pytest.raises(grpc.RpcError) as exc_info:
            list(stub.PredictSequence(
                iter([_predict_request('FOLD_1')]),
                metadata=(('alphagenome-model-id', 'm1'),),
            ))
        assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_rest_plain_server_rejects_explicit_version(monkeypatch):
    for address in _start_rest(_plain_adapter(monkeypatch)):
        status, payload = _request(
            address, 'POST', '/v1/predict_sequence', _predict_body(model_version='FOLD_1'),
        )
        assert status == 400 and '--weights VERSION=PATH' in payload['error']

        status, payload = _request(
            address, 'POST', '/v1/predict_sequence', _predict_body(model_version=''),
        )
        assert status == 200 and 'model_version' not in payload

        status, _ = _request(address, 'POST', '/v1/predict_sequence', _predict_body())
        assert status == 200

        status, _ = _request(address, 'GET', '/v1/output_metadata?model_version=FOLD_1')
        assert status == 400
        status, _ = _request(address, 'GET', '/v1/output_metadata')
        assert status == 200


# ---------------------------------------------------------------------------
# Base weights file formats
# ---------------------------------------------------------------------------


class _TinyNetwork(nn.Module):
    """Stand-in for AlphaGenome that uses the real ``from_pretrained``."""

    from_pretrained = classmethod(AlphaGenome.from_pretrained.__func__)

    def __init__(self, dtype_policy=None, num_organisms=2):
        super().__init__()
        self.layer = nn.Linear(2, 2)
        self.register_buffer('track_means', torch.zeros(2))


def _save(state_dict, path):
    if path.suffix == '.safetensors':
        from safetensors.torch import save_file

        save_file(state_dict, str(path))
    else:
        torch.save(state_dict, path)


def _load_tiny(path):
    from alphagenome_pytorch.extensions.serving import cli as serve_cli

    with patch.object(serve_cli, 'AlphaGenome', _TinyNetwork):
        return serve_cli._load_base_model(str(path), 'cpu')


@pytest.mark.parametrize('suffix', ['.safetensors', '.pth'])
def test_load_base_model_reads_safetensors_and_pth(tmp_path, suffix):
    """``--weights VERSION=x.safetensors`` must not depend on torch.load."""
    source = _TinyNetwork()
    source.track_means.fill_(3.0)
    path = tmp_path / f'model{suffix}'
    _save(source.state_dict(), path)

    model = _load_tiny(path)

    assert torch.equal(model.layer.weight, source.layer.weight)
    assert torch.equal(model.track_means, source.track_means)
    assert not model.training


@pytest.mark.parametrize(
    'change, message',
    [
        (lambda sd: sd.pop('layer.weight'), 'Missing keys'),
        (lambda sd: sd.__setitem__('extra.weight', torch.zeros(1)), 'Unexpected keys'),
        # A training checkpoint wraps the weights: nothing matches.
        (lambda sd: (sd.clear(), sd.__setitem__('model_state_dict.x', torch.zeros(1))), 'keys'),
    ],
    ids=['missing', 'unexpected', 'wrapped'],
)
def test_load_base_model_rejects_a_wrong_file(tmp_path, change, message):
    """A partial or wrong file must not serve a mostly random network."""
    state_dict = _TinyNetwork().state_dict()
    change(state_dict)
    path = tmp_path / 'model.pth'
    _save(state_dict, path)

    with pytest.raises(RuntimeError, match=message):
        _load_tiny(path)


def test_load_base_model_allows_missing_track_means(tmp_path):
    """Older weights without track_means load, with a warning."""
    state_dict = _TinyNetwork().state_dict()
    del state_dict['track_means']
    path = tmp_path / 'model.pth'
    _save(state_dict, path)

    with pytest.warns(UserWarning, match='track_means'):
        _load_tiny(path)


# ---------------------------------------------------------------------------
# Every route Coarse calls honours model_version
# ---------------------------------------------------------------------------

_VARIANT = {
    'chromosome': 'chr1', 'position': 100,
    'reference_bases': 'A', 'alternate_bases': 'C',
}
_INTERVAL = {'chromosome': 'chr1', 'start': 0, 'end': SEQUENCE_LENGTH_16KB}

_COARSE_ROUTES = {
    '/v1/predict_sequence': _predict_body(),
    '/v1/predict_interval': {
        'interval': _INTERVAL, 'organism': 'HOMO_SAPIENS', 'requested_outputs': ['DNASE'],
    },
    '/v1/predict_variant': {
        'interval': _INTERVAL, 'variant': _VARIANT,
        'organism': 'HOMO_SAPIENS', 'requested_outputs': ['DNASE'],
    },
    '/v1/score_variant': {
        'interval': _INTERVAL, 'variant': _VARIANT, 'organism': 'HOMO_SAPIENS',
        'variant_scorers': [{
            'type': 'center_mask', 'requested_output': 'DNASE',
            'width': 501, 'aggregation_type': 'DIFF_SUM',
        }],
    },
    '/v1/explain_interval': {
        'interval': _INTERVAL,
        'target_interval': {'chromosome': 'chr1', 'start': 100, 'end': 200},
        'organism': 'HOMO_SAPIENS', 'requested_output': 'dnase', 'resolution': 1,
        'track_indices': [0], 'method': 'input_x_gradient', 'reduction': 'sum',
    },
}


@pytest.mark.parametrize('route', sorted(_COARSE_ROUTES))
def test_rest_every_model_route_honours_model_version(monkeypatch, route):
    """Each route runs on the network that ``model_version`` names."""
    pool, _, loaded = _transport_pool(monkeypatch)
    acquired: list[str] = []
    acquire = pool.acquire

    def spy(version):
        acquired.append(version)
        return acquire(version)

    monkeypatch.setattr(pool, 'acquire', spy)
    for address in _start_rest(pool):
        body = {**_COARSE_ROUTES[route], 'model_version': 'FOLD_1'}
        status, payload = _request(address, 'POST', route, body)
        assert status == 200, payload
        assert payload['model_version'] == 'FOLD_1'
        assert acquired == ['FOLD_1']
        assert loaded == ['ALL_FOLDS', 'FOLD_1']

        status, payload = _request(address, 'POST', route, _COARSE_ROUTES[route])
        assert status == 200, payload
        assert payload['model_version'] == 'ALL_FOLDS'
        assert acquired == ['FOLD_1', 'ALL_FOLDS']


# ---------------------------------------------------------------------------
# Single-network mode: one model call at a time across both transports
# ---------------------------------------------------------------------------


class _CountingLock:
    """An RLock that counts the threads waiting for it."""

    def __init__(self):
        self._lock = threading.RLock()
        self._count_lock = threading.Lock()
        self.waiting = 0

    def __enter__(self):
        with self._count_lock:
            self.waiting += 1
        self._lock.acquire()
        with self._count_lock:
            self.waiting -= 1
        return self

    def __exit__(self, *exc):
        self._lock.release()


class _BlockingRuntime(FakeRuntime):
    """A fake runtime whose passes block until released, counting overlap."""

    def __init__(self):
        super().__init__()
        self.in_pass = threading.Event()
        self.release = threading.Event()
        self._count_lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.passes = 0

    def predict(self, sequence, organism=None, **kwargs):
        with self._count_lock:
            self.active += 1
            self.passes += 1
            self.max_active = max(self.max_active, self.active)
        self.in_pass.set()
        try:
            assert self.release.wait(timeout=10), 'pass was never released'
            return super().predict(sequence, organism, **kwargs)
        finally:
            with self._count_lock:
                self.active -= 1


def _wait_for(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def test_single_network_runs_one_pass_at_a_time(monkeypatch):
    """REST and gRPC share one lock per adapter; metadata does not wait."""
    monkeypatch.setitem(__import__('sys').modules, 'anndata', FakeAnndataModule)
    runtime = _BlockingRuntime()
    adapter = LocalDnaModelAdapter(runtime)
    adapter.model_lock = lock = _CountingLock()
    results: dict[str, object] = {}

    def run(name, fn):
        thread = threading.Thread(target=lambda: results.__setitem__(name, fn()))
        thread.start()
        return thread

    for address in _start_rest(adapter):
        for stub in _start_grpc(adapter):
            first = run('rest_1', lambda: _request(address, 'POST', '/v1/predict_sequence',
                                                   _predict_body())[0])
            assert runtime.in_pass.wait(timeout=10)
            second = run('grpc', lambda: len(list(stub.PredictSequence(
                iter([_predict_request()])))))
            third = run('rest_2', lambda: _request(address, 'POST', '/v1/predict_sequence',
                                                   _predict_body())[0])
            try:
                # Both later requests wait at the lock while the first pass runs.
                assert _wait_for(lambda: lock.waiting == 2), lock.waiting
                assert runtime.passes == 1

                # Metadata answers without the lock, on both transports.
                status, payload = _request(address, 'GET', '/v1/output_metadata')
                assert status == 200 and payload['metadata']
                responses = list(stub.GetMetadata(dna_model_service_pb2.MetadataRequest(
                    organism=dna_model_pb2.ORGANISM_HOMO_SAPIENS)))
                assert responses[0].output_metadata
                assert lock.waiting == 2 and runtime.passes == 1
            finally:
                runtime.release.set()
                for thread in (first, second, third):
                    thread.join(timeout=10)
            assert results == {'rest_1': 200, 'grpc': 1, 'rest_2': 200}
            assert runtime.passes == 3
            assert runtime.max_active == 1
