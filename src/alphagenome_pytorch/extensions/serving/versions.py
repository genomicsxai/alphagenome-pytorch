"""Serve several base AlphaGenome networks from one process.

AlphaGenome 1 ships five networks under the official client's names:
``ALL_FOLDS`` (the distilled model) and ``FOLD_0`` … ``FOLD_3`` (each trained
with that fold held out). ``agt serve --weights VERSION=PATH`` (repeatable)
serves any subset of them. Each request picks one by ``model_version``.

:class:`ModelVersionPool` holds one adapter per loaded version. The adapters
share the FASTA, track metadata, gene annotations and scorer settings; only
the network differs (the loader that the CLI passes in arranges this). The
default version is loaded at startup. Other versions load on first use and
then stay resident, optionally up to a limit with least-recently-used
eviction.

One lock covers loading, eviction and the model call, as in the adapter
catalog router. So a pool runs one model call at a time, and a load or an
eviction never overlaps a running pass.

This module imports no torch at module load, so argument parsing stays light.
"""

from __future__ import annotations

import contextlib
import logging
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

LOGGER = logging.getLogger(__name__)

#: AlphaGenome 1 model versions, as ``alphagenome.models.dna_client.ModelVersion``
#: names them.
MODEL_VERSIONS: tuple[str, ...] = ("ALL_FOLDS", "FOLD_0", "FOLD_1", "FOLD_2", "FOLD_3")

#: The version the official API serves when a request names none.
DEFAULT_MODEL_VERSION = "ALL_FOLDS"

_LABEL = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


class UnknownModelVersionError(ValueError):
    """A request named a model version that this server does not serve.

    A ``ValueError``, so gRPC maps it to ``INVALID_ARGUMENT`` and REST to 400.
    """


class ModelVersionLoadError(RuntimeError):
    """A served model version failed to load on first use.

    The message names the version only. The server log has the cause (and
    the file path, which clients must not see). gRPC maps it to ``INTERNAL``
    and REST to 500.
    """


def reject_undeclared_model_version(requested: Any) -> None:
    """Reject an explicit ``model_version`` on a server without a version pool.

    A server started with one plain ``--weights PATH`` (also with
    ``--checkpoint`` or ``--adapter-catalog``) does not know which version its
    weights are. It accepts ``None`` and ``""`` (the official client's default)
    and rejects any other value, so a client never gets a different network
    than the one it asked for.
    """
    if requested is None or requested == "":
        return
    raise UnknownModelVersionError(
        f"model_version {requested!r} was requested, but this server does not "
        "declare a model version. Send no model_version. (To declare the "
        "version of base weights, start agt serve with --weights VERSION=PATH.)"
    )


def parse_weights(values: str | Sequence[str]) -> dict[str, str] | None:
    """Parse ``--weights`` values.

    Returns ``None`` for one plain ``PATH`` (single-network serving, as
    before). Returns ``{version: path}``, in command-line order, when every
    value is ``VERSION=PATH``. Version names are case-insensitive and are
    returned in upper case.

    A value is ``VERSION=PATH`` when the text before its first ``=`` is a
    plain name (letters, digits, ``_``). Write ``./a=b.pth`` for a file whose
    name has that shape.

    Raises ``ValueError`` for unknown or repeated versions, for a mix of plain
    and labelled values, and for more than one plain path.
    """
    if isinstance(values, str):
        values = [values]
    values = list(values)
    if not values:
        raise ValueError("--weights is required.")

    plain: list[str] = []
    labelled: dict[str, str] = {}
    for value in values:
        label, sep, path = value.partition("=")
        if not sep or not _LABEL.match(label):
            plain.append(value)
            continue
        version = label.upper()
        if version not in MODEL_VERSIONS:
            raise ValueError(
                f"unknown model version {label!r} in --weights {value!r}. "
                f"Model versions: {', '.join(MODEL_VERSIONS)}."
            )
        if version in labelled:
            raise ValueError(f"--weights gives {version} more than once.")
        if not path:
            raise ValueError(f"--weights {value!r} gives no path.")
        labelled[version] = path

    if labelled and plain:
        raise ValueError(
            "label every --weights as VERSION=PATH, or give one plain PATH. "
            f"Unlabelled: {', '.join(plain)}."
        )
    if len(plain) > 1:
        raise ValueError(
            "more than one plain --weights PATH. To serve several networks, "
            "label each one: --weights ALL_FOLDS=PATH --weights FOLD_0=PATH ..."
        )
    return labelled or None


def default_model_version(versions: Sequence[str]) -> str:
    """``ALL_FOLDS`` when served, else the first version given."""
    if not versions:
        raise ValueError("no model versions to choose a default from.")
    return DEFAULT_MODEL_VERSION if DEFAULT_MODEL_VERSION in versions else versions[0]


def _free_network(adapter: Any) -> None:
    """Release the evicted network's tensors, even if a reference survives.

    A finished request can still hold its adapter while it serializes the
    response. Moving the network to the ``meta`` device frees its parameter
    and buffer storage now rather than when the last reference goes. Model
    calls only run inside :meth:`ModelVersionPool.acquire`, so nothing uses
    the evicted network again.
    """
    model = getattr(getattr(adapter, "runtime", None), "model", None)
    to = getattr(model, "to", None)
    if callable(to) and hasattr(model, "parameters"):
        to("meta")


class ModelVersionPool:
    """One adapter per served model version, loaded on demand.

    ``load(version, path)`` builds the adapter for a version. ``adapters``
    gives versions that are already loaded (the CLI passes the default
    version it built at startup). When ``adapters`` does not include the
    default version, the constructor loads it.

    ``resident`` caps how many versions stay loaded. ``None`` keeps every
    version that was asked for. When a load would exceed the cap, the least
    recently used version is evicted first.

    ``metadata_adapter`` answers output-metadata requests. Track metadata is
    the same for every version, so it needs no network and no lock. Without
    it, metadata comes from a loaded version under the lock.
    """

    def __init__(
        self,
        weights: Mapping[str, str],
        load: Callable[[str, str], Any],
        *,
        default_version: str | None = None,
        resident: int | None = None,
        adapters: Mapping[str, Any] | None = None,
        metadata_adapter: Any | None = None,
    ) -> None:
        if not weights:
            raise ValueError("ModelVersionPool needs at least one model version.")
        self._weights: dict[str, str] = dict(weights)
        unknown = [v for v in self._weights if v not in MODEL_VERSIONS]
        if unknown:
            raise ValueError(
                f"unknown model versions {unknown}. Model versions: {', '.join(MODEL_VERSIONS)}."
            )
        self.default_version = default_version or default_model_version(list(self._weights))
        if self.default_version not in self._weights:
            raise ValueError(
                f"default model version {self.default_version!r} is not served."
            )
        if resident is not None and resident < 1:
            raise ValueError("resident must be at least 1.")
        self._limit = resident
        self._load = load
        self._metadata_adapter = metadata_adapter
        self._lock = threading.RLock()
        self._adapters: OrderedDict[str, Any] = OrderedDict()
        # Loaded versions, replaced under the lock. Readers take no lock, so
        # GET /v1/models does not wait behind a running pass or a load.
        self._loaded: frozenset[str] = frozenset()
        for version, adapter in (adapters or {}).items():
            if version not in self._weights:
                raise ValueError(f"preloaded model version {version!r} is not served.")
            self._adapters[version] = adapter
        self._loaded = frozenset(self._adapters)
        if self._limit is not None and len(self._adapters) > self._limit:
            raise ValueError(
                f"{len(self._adapters)} preloaded versions exceed resident={self._limit}."
            )
        if self.default_version not in self._adapters:
            with self._lock:
                self._ensure_locked(self.default_version)

    # ---- public surface --------------------------------------------------

    @property
    def versions(self) -> list[str]:
        """Served versions, in the order given."""
        return list(self._weights)

    @property
    def resident(self) -> list[str]:
        """Versions loaded now, in the order given. Takes no lock."""
        loaded = self._loaded
        return [v for v in self._weights if v in loaded]

    @property
    def limit(self) -> int | None:
        return self._limit

    def path(self, version: str) -> str:
        return self._weights[version]

    def resolve(self, requested: Any) -> str:
        """Map a request's ``model_version`` to a served version.

        ``None`` and ``""`` (what the official client sends when no version
        is set) mean the default version. Names are case-insensitive.
        """
        if requested is None or requested == "":
            return self.default_version
        name = requested.strip().upper() if isinstance(requested, str) else None
        if name not in self._weights:
            raise UnknownModelVersionError(
                f"model_version {requested!r} is not served. Served: "
                f"{', '.join(self._weights)} (default {self.default_version})."
            )
        return name

    @contextlib.contextmanager
    def acquire(self, version: str) -> Iterator[Any]:
        """Hold the pool lock across the load (if needed) and the model call.

        ``version`` must be a served name (see :meth:`resolve`). Keep only
        the model computation inside the ``with`` block; serialize outside.
        Do not use the adapter after the block: a later request may evict it.
        """
        with self._lock:
            yield self._ensure_locked(version)

    def metadata_adapter(self) -> Any:
        """An adapter for output metadata, which is the same for every version."""
        if self._metadata_adapter is not None:
            return self._metadata_adapter
        with self._lock:
            if self._adapters:
                return next(reversed(self._adapters.values()))
            return self._ensure_locked(self.default_version)

    def list_models(self) -> list[dict[str, Any]]:
        """Model cards for REST ``/v1/models``: one per served version."""
        loaded = set(self.resident)
        return [
            {
                "id": version,
                "kind": "base",
                "label": version,
                "model_version": version,
                "default": version == self.default_version,
                "resident": version in loaded,
            }
            for version in self._weights
        ]

    # ---- loading ---------------------------------------------------------

    def _ensure_locked(self, version: str) -> Any:
        if version not in self._weights:
            raise UnknownModelVersionError(
                f"model_version {version!r} is not served. Served: "
                f"{', '.join(self._weights)}."
            )
        adapter = self._adapters.get(version)
        if adapter is not None:
            self._adapters.move_to_end(version)
            return adapter
        if self._limit is not None:
            while len(self._adapters) >= self._limit:
                evicted, old = self._adapters.popitem(last=False)
                LOGGER.info("Evicting model version %s (resident limit %d).", evicted, self._limit)
                self._loaded = frozenset(self._adapters)
                _free_network(old)
                del old
        path = self._weights[version]
        LOGGER.info("Loading model version %s from %s", version, path)
        start = time.perf_counter()
        try:
            adapter = self._load(version, path)
        except Exception as exc:
            LOGGER.exception("Failed to load model version %s from %s", version, path)
            raise ModelVersionLoadError(
                f"model version {version} failed to load; see the server log."
            ) from exc
        self._adapters[version] = adapter
        self._loaded = frozenset(self._adapters)
        LOGGER.info("Loaded model version %s in %.1f s", version, time.perf_counter() - start)
        return adapter
