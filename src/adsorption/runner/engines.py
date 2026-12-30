"""Unified parallel evaluation of a candidate interval via ``arrayff.parallel``.

All persistent pool backends (``multiprocessing``, ``ray``, ``dask``,
``dask-mpi``, and ``mpi``) stream interval tiles through one bounded-memory
``WorkerPoolProtocol`` + :func:`arrayff.parallel.iter_ordered_pool` pipeline,
while ``joblib`` streams through :func:`arrayff.parallel.iter_ordered_joblib`.
Local multiprocessing pools broadcast large substrates via zero-copy
:class:`arrayff.parallel.SharedArrayBundle` without writing any temporary
``.pkl`` files to disk.

Engine selection (:func:`adsorption.runner._run._resolve_engine`) stays in
:mod:`adsorption.runner._run`; the helpers shared with the relaxation module
live in :mod:`adsorption._engines`.
"""

from __future__ import annotations

import copy
import functools
import json
import logging
import math
import shutil
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import arrayff.parallel as aff_parallel
import numpy as np
from ase import Atoms
from ase.db import connect

from adsorption._engines import (
    DEFAULT_THREAD_ENV,
    detect_available_cpus,
    limit_threads,
    start_ray,
)
from adsorption.base import FilterStage, Trial
from adsorption.base.pipeline import (
    AdsorptionConfigurationPipeline,
    Record,
    evaluate_trial,
)
from adsorption.dedup import (
    BASIN_ENERGY_META_KEY,
    BASIN_FINGERPRINT_META_KEY,
    BasinDeduplicator,
    TrialDeduplicator,
)
from adsorption.runner.dedup_global import _GlobalDedup
from adsorption.runner.storage import (
    _accepted_atoms,
    _compact_row,
    _materialize_atoms,
    _open_text,
    _record_payload,
    _Storage,
)

# The logger keeps the name of the original module, so log filters and
# handlers configured for ``adsorption.runner._run`` keep working.
_LOG = logging.getLogger("adsorption.runner._run")

def _parallel_worker_filters(
    filters: Sequence[FilterStage],
) -> tuple[FilterStage, ...]:
    """Return worker-side filters deferring tolerance-based tail dedup.

    When a :class:`BasinDeduplicator` at the tail of the filter chain uses a
    continuous tolerance ball (``local_bliss`` with ``tau_f`` or ``e_tol > 0``
    after a stage that can produce energies), worker-local greedy pruning can
    diverge across chunk boundaries relative to serial execution. Deferring
    such a tail stage to the single-writer driver guarantees exact serial
    parity while keeping associative discrete-hash pruning on workers.
    """
    out = list(filters)
    if out and isinstance(out[-1], BasinDeduplicator):
        from adsorption.filters.geometry import (  # noqa: PLC0415
            GeometryFilter,
        )

        tail = out[-1]
        has_fp_ball = tail.method == "local_bliss" and tail.tau_f is not None
        has_energy_source = any(
            not isinstance(stage, (GeometryFilter, TrialDeduplicator))
            for stage in out[:-1]
        )
        has_energy_ball = tail.e_tol > 0.0 and has_energy_source
        if has_fp_ball or has_energy_ball:
            out[-1] = tail.deferred()
    return tuple(out)


_SHM_SUBSTRATE_THRESHOLD = 32
"""Minimum substrate atom count before attaching POSIX SharedArrayBundle."""


def _split(start: int, stop: int, n_chunks: int) -> list[tuple[int, int]]:
    """Split a one-based index interval into contiguous chunks."""
    total = stop - start + 1
    count = max(1, min(int(n_chunks), total))
    size = int(math.ceil(total / count))
    return [
        (first, min(first + size - 1, stop))
        for first in range(start, stop + 1, size)
    ]


def _has_relaxation(filters: Sequence[FilterStage]) -> bool:
    """Return whether any stage runs an atomic relaxation."""
    return any(hasattr(filt, "max_steps") for filt in filters)


def _plan_ranges(
    first: int,
    last: int,
    workers: int,
    chunk_factor: int,
    filters: Sequence[FilterStage],
    *,
    offsets: Sequence[int] | None = None,
) -> list[tuple[int, int]]:
    """Partition ``[first, last]`` into component-affinity load-balanced tiles.

    When component offsets are provided, chunk boundaries respect component
    transitions so each tile stays within one ``(conformer, site)`` component,
    maximizing per-worker orientation and image-tree cache hits.
    """
    total = int(last) - int(first) + 1
    if workers <= 1 or total <= 1:
        return [(int(first), int(last))]
    base = max(1, int(workers) * max(1, int(chunk_factor)))
    target_size = 32 if _has_relaxation(filters) else 256
    adaptive = int(math.ceil(total / target_size))
    cap = max(base, int(workers) * 64)
    desired_chunks = min(total, max(base, min(adaptive, cap)))

    if offsets is not None and len(offsets) > 1:
        # Build one-based component spans intersecting [first, last].
        spans: list[tuple[int, int]] = []
        n_comp = len(offsets)
        for idx in range(n_comp):
            c_start = int(offsets[idx]) + 1
            c_stop = (
                int(offsets[idx + 1])
                if idx + 1 < n_comp
                else int(last)
            )
            lo = max(int(first), c_start)
            hi = min(int(last), c_stop)
            if lo <= hi:
                spans.append((lo, hi))
        if len(spans) > 1:
            ranges: list[tuple[int, int]] = []
            for lo, hi in spans:
                span_len = hi - lo + 1
                sub_chunks = max(
                    1,
                    int(round(desired_chunks * (span_len / float(total)))),
                )
                ranges.extend(_split(lo, hi, sub_chunks))
            return ranges

    return _split(first, last, desired_chunks)


def _workers(n_jobs: int) -> int:
    """Return the effective worker count for chunk sizing."""
    if n_jobs < 0:
        return max(1, int(detect_available_cpus()) + 1 + n_jobs)
    return max(1, n_jobs)


_THREAD_ENV = DEFAULT_THREAD_ENV


def _init_worker(threads: int) -> None:
    """Limit BLAS and Torch threads of a worker process."""
    limit_threads(threads, _THREAD_ENV)


_PARALLEL_ENGINES = (
    "auto",
    "serial",
    "multiprocessing",
    "joblib",
    "ray",
    "dask",
    "dask-mpi",
    "mpi",
)

_REORDER_FACTOR = 8
"""Reorder-buffer capacity of parallel engines, in worker-count multiples."""


@dataclass(frozen=True)
class _TrialVerdict:
    """One trial evaluated by a filter actor.

    Attributes:
        payload: The JSON-safe record payload of the trial.
        atoms: The accepted structure, or ``None`` when the trial was
            rejected.
    """

    payload: dict[str, Any]
    atoms: Atoms | None = None


@dataclass(frozen=True)
class _StoredRow:
    """One accepted structure destined for the database sidecar.

    ``payload`` is either a compact ``(numbers, positions, cell, pbc)``
    tuple for adsorbate-only rows or a full :class:`ase.Atoms`.
    """

    payload: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | Atoms
    data: dict[str, Any]


@dataclass(frozen=True)
class _IntervalBatch:
    """Compact result of evaluating one candidate interval in a worker."""

    start: int
    stop: int
    total: int
    accepted: int
    first_failed: dict[str, int]
    payloads: list[dict[str, Any]]
    rows: list[_StoredRow]


def _evaluate_interval(
    generator: Any,
    filters: Sequence[FilterStage],
    start: int,
    stop: int,
    storage: _Storage,
    keep_accepted: bool = False,
) -> _IntervalBatch:
    """Evaluate one index interval into compact payloads and stored rows.

    Uses :meth:`AdsorptionConfigurationPipeline.run_screened` so trials
    rejected by the leading geometric screen never allocate :class:`ase.Atoms`
    when ``storage.records`` does not record rejected trials.
    """
    pipeline = AdsorptionConfigurationPipeline(generator, filters)
    total = 0
    accepted = 0
    failures: Counter[str] = Counter()
    payloads: list[dict[str, Any]] = []
    rows: list[_StoredRow] = []
    include_accepted = keep_accepted or storage.wants(None)
    lead_name = type(filters[0]).__name__ if filters else None
    materialize_rejected = (
        True if lead_name is None else storage.wants(lead_name)
    )
    for item in pipeline.run_screened(
        start, stop, materialize_rejected=materialize_rejected
    ):
        total += 1
        if isinstance(item, str):
            failures[item] += 1
            continue
        assert isinstance(item, Record)
        first_failed = item.first_failed
        if first_failed is not None:
            failures[first_failed] += 1
            if storage.wants(first_failed):
                payloads.append(_record_payload(item, filters))
            continue
        accepted += 1
        if include_accepted:
            payloads.append(_record_payload(item, filters))
        compact = _compact_row(item, storage)
        if compact is not None:
            stored_payload, data = compact
            rows.append(_StoredRow(stored_payload, data))
    return _IntervalBatch(
        start=int(start),
        stop=int(stop),
        total=total,
        accepted=accepted,
        first_failed=dict(failures),
        payloads=payloads,
        rows=rows,
    )


def _consume_batch(
    batch: _IntervalBatch,
    *,
    storage: _Storage,
    records_stream: Any,
    database: Any,
    dedup: _GlobalDedup | None,
    totals: dict[str, Any],
) -> None:
    """Apply global deduplication and write one ordered interval batch."""
    totals["total"] += int(batch.total)
    totals["accepted"] += int(batch.accepted)
    totals["first_failed"].update(batch.first_failed)
    skip: set[int] = set()
    for payload in batch.payloads:
        first_failed = payload.get("first_failed")
        if first_failed is None:
            if dedup is not None and dedup.apply(payload):
                totals["accepted"] -= 1
                totals["n_duplicates_global"] += 1
                first_failed = payload.get("first_failed")
                name = str(first_failed)
                totals["first_failed"][name] = (
                    totals["first_failed"].get(name, 0) + 1
                )
                skip.add(int(payload["index"]))
        meta = payload.get("meta")
        if isinstance(meta, dict):
            meta.pop(BASIN_FINGERPRINT_META_KEY, None)
            meta.pop(BASIN_ENERGY_META_KEY, None)
        if records_stream is not None and storage.wants(first_failed):
            records_stream.write(
                json.dumps(payload, ensure_ascii=False) + "\n"
            )
    for row in batch.rows:
        if dedup is not None and int(row.data.get("index", -1)) in skip:
            continue
        database.write(
            _materialize_atoms(row.payload), key_value_pairs=row.data
        )


def _stream_into_sidecars(
    batches: Iterable[_IntervalBatch],
    *,
    records_path: Path,
    accepted_path: Path,
    storage: _Storage,
    dedup: _GlobalDedup | None,
) -> dict[str, Any]:
    """Write ordered interval batches to the JSONL and SQLite sidecars."""
    records_path.unlink(missing_ok=True)
    accepted_path.unlink(missing_ok=True)
    totals: dict[str, Any] = {
        "total": 0,
        "accepted": 0,
        "first_failed": Counter(),
        "n_duplicates_global": 0,
    }
    records_stream = (
        None
        if storage.records == "none"
        else _open_text(records_path, storage.compression)
    )
    try:
        db: Any = connect(str(accepted_path), use_lock_file=False)
        with db as database:
            for batch in batches:
                _consume_batch(
                    batch,
                    storage=storage,
                    records_stream=records_stream,
                    database=database,
                    dedup=dedup,
                    totals=totals,
                )
    finally:
        if records_stream is not None:
            records_stream.close()
    return {
        "total": totals["total"],
        "accepted": totals["accepted"],
        "first_failed": dict(totals["first_failed"]),
        "n_duplicates_global": int(totals["n_duplicates_global"]),
    }


class _FilterActor:
    """Process-B worker: evaluate trials or intervals with private filters.

    The actor owns its own copy of the filters and generator, so a stateful
    filter such as the energetic tier never shares its caches between workers.
    """

    def __init__(
        self,
        filters: Sequence[FilterStage],
        threads: int = 0,
        generator: Any = None,
    ) -> None:
        """Store a private copy of the filter chain and generator.

        Args:
            filters: Process-B tiers, applied in order.
            threads: BLAS and Torch thread budget of this actor; ``0``
                leaves the process defaults untouched.
            generator: Optional process-A generator for interval batches.
        """
        _init_worker(int(threads))
        self._filters: tuple[FilterStage, ...] = tuple(filters)
        self._generator = generator

    def evaluate(self, trial: Trial) -> _TrialVerdict:
        """Evaluate one trial through the filter chain.

        Args:
            trial: The trial generated by process A.

        Returns:
            _TrialVerdict: The record payload and the accepted structure, if
            any.
        """
        record = evaluate_trial(trial, self._filters)
        return _TrialVerdict(
            payload=_record_payload(record, self._filters),
            atoms=_accepted_atoms(record),
        )

    def evaluate_interval(
        self,
        start: int,
        stop: int,
        storage: _Storage,
        keep_accepted: bool = False,
    ) -> _IntervalBatch:
        """Generate and evaluate one candidate interval inside the worker.

        Args:
            start: First one-based candidate index (inclusive).
            stop: Last one-based candidate index (inclusive).
            storage: Storage policy.
            keep_accepted: Keep accepted payloads for driver deduplication.

        Returns:
            _IntervalBatch: Compact payloads, stored rows and counters.
        """
        if self._generator is None:
            raise RuntimeError("Filter actor has no generator attached.")
        return _evaluate_interval(
            self._generator,
            self._filters,
            start,
            stop,
            storage,
            keep_accepted,
        )


class _FilterWorkerFactory:
    """Picklable factory creating persistent :class:`_FilterActor` workers.

    Optionally attaches substrate coordinates and atomic numbers from a POSIX
    :class:`arrayff.parallel.SharedArrayBundle` so local worker processes share
    large substrates with zero pickle duplication.
    """

    def __init__(
        self,
        filters: Sequence[FilterStage],
        threads: int,
        generator: Any,
        *,
        substrate_shm_ref: aff_parallel.SharedArrayRef | None = None,
    ) -> None:
        """Store shared filter chain, thread budget, generator and SHM ref."""
        self._filters = tuple(filters)
        self._threads = int(threads)
        self._generator = generator
        self._substrate_shm_ref = substrate_shm_ref

    def __getstate__(self) -> dict[str, Any]:
        """Strip large substrate coordinate/number arrays when using SHM."""
        state = dict(self.__dict__)
        if (
            self._substrate_shm_ref is not None
            and self._generator is not None
        ):
            sub = getattr(self._generator, "substrate", None)
            if isinstance(sub, Atoms):
                gen_stub = copy.copy(self._generator)
                sub_stub = Atoms.__new__(Atoms)
                sub_stub.__dict__ = dict(sub.__dict__)
                stripped = dict(sub.arrays)
                stripped["positions"] = np.empty((0, 3), dtype=np.float64)
                stripped["numbers"] = np.empty(0, dtype=np.int64)
                sub_stub.arrays = stripped
                gen_stub.substrate = sub_stub
                state["_generator"] = gen_stub
        return state

    def __call__(self, slot: int) -> _FilterActor:
        """Instantiate one persistent worker for ``slot``."""
        del slot
        gen = self._generator
        if self._substrate_shm_ref is not None and gen is not None:
            resolved, _ = aff_parallel.resolve_shared_arrays(
                self._substrate_shm_ref, copy=False, readonly=True
            )
            sub = getattr(gen, "substrate", None)
            if isinstance(sub, Atoms):
                gen = copy.copy(gen)
                sub_view = Atoms.__new__(Atoms)
                sub_view.__dict__ = dict(sub.__dict__)
                arrays = dict(sub.arrays)
                arrays["positions"] = resolved["positions"]
                arrays["numbers"] = resolved["numbers"]
                sub_view.arrays = arrays
                gen.substrate = sub_view
        return _FilterActor(
            self._filters,
            threads=self._threads,
            generator=gen,
        )


def _setup_ray(
    workers: int,
    cpus_per_actor: int,
    address: str | None,
) -> tuple[Any, int, int]:
    """Initialise Ray and size the actor pool (compatibility helper)."""
    import ray  # noqa: PLC0415 - optional dependency # type: ignore

    cpus = max(1, int(cpus_per_actor))
    started_here = not ray.is_initialized()
    try:
        if started_here:
            start_ray(
                ray,
                address,
                max(1, int(workers) * cpus),
                worker_env={name: str(cpus) for name in _THREAD_ENV},
            )
        total = float(ray.cluster_resources().get("CPU", 0.0))
        if total < cpus:
            return ray, 1, max(1, int(total))
        actors = max(1, min(int(workers), int(total // cpus)))
        return ray, actors, cpus
    except Exception:
        if started_here and ray.is_initialized():
            ray.shutdown()
        raise


def _run_pool_stream(
    pool: Any,
    generator: Any,
    filters: Sequence[FilterStage],
    records_path: Path,
    accepted_path: Path,
    *,
    storage: _Storage,
    first: int,
    last: int,
    chunk_factor: int,
) -> tuple[dict[str, Any], int]:
    """Stream interval tiles over an already-opened ``WorkerPoolProtocol``."""
    dedup = _GlobalDedup.from_filters(filters)
    keep_accepted = dedup is not None
    n_workers = max(1, int(pool.size))
    offsets = getattr(generator, "offsets", None)
    ranges = _plan_ranges(
        first, last, n_workers, chunk_factor, filters, offsets=offsets
    )
    window = max(1, min(len(ranges), n_workers * 2))
    buffer_limit = max(64, n_workers * _REORDER_FACTOR)
    stream = aff_parallel.iter_ordered_pool(
        pool,
        "evaluate_interval",
        ranges,
        args_fn=lambda rng: (rng[0], rng[1], storage, keep_accepted),
        inflight_limit=window,
        buffer_limit=buffer_limit,
    )
    summary = _stream_into_sidecars(
        stream,
        records_path=records_path,
        accepted_path=accepted_path,
        storage=storage,
        dedup=dedup,
    )
    return summary, n_workers


def _run_worker_pool(
    engine: str,
    generator: Any,
    filters: Sequence[FilterStage],
    records_path: Path,
    accepted_path: Path,
    *,
    storage: _Storage,
    first: int,
    last: int,
    workers: int,
    threads_per_worker: int,
    chunk_factor: int,
    address: str | None = None,
    scheduler_file: str | None = None,
    interface: str | None = None,
) -> tuple[dict[str, Any], int]:
    """Evaluate an interval via a unified persistent ``arrayff`` worker pool.

    Supports ``"multiprocessing"`` (``LocalWorkerPool`` with zero-copy
    ``SharedArrayBundle`` substrate transport), ``"ray"`` (``RayWorkerPool``),
    ``"dask"`` (``DaskWorkerPool(use_actors=True)``), and ``"dask-mpi"``.
    """
    cpus = max(1, int(threads_per_worker))
    pool_kw: dict[str, Any] = {"worker_threads": cpus}
    if engine == "ray":
        pool_kw["cpus_per_worker"] = cpus
        if address is not None:
            pool_kw["address"] = address
        pool_kw["worker_env"] = {name: str(cpus) for name in _THREAD_ENV}
    elif engine in ("dask", "dask-mpi"):
        pool_kw["use_actors"] = True
        pool_kw["max_inflight_per_worker"] = 2
        if address is not None and engine == "dask":
            pool_kw["address"] = address
        if scheduler_file is not None and engine == "dask":
            pool_kw["scheduler_file"] = scheduler_file
        if interface is not None:
            pool_kw["interface"] = interface
        if engine == "dask-mpi":
            pool_kw["shutdown_mpi_on_exit"] = True

    req_size = None if (engine == "dask-mpi" and workers <= 1) else workers
    worker_filters = _parallel_worker_filters(filters)
    sub = getattr(generator, "substrate", None)
    use_shm = (
        engine == "multiprocessing"
        and isinstance(sub, Atoms)
        and len(sub) >= _SHM_SUBSTRATE_THRESHOLD
    )
    if use_shm:
        assert isinstance(sub, Atoms)
        with aff_parallel.SharedArrayBundle(
            {
                "positions": np.ascontiguousarray(
                    sub.positions, dtype=np.float64
                ),
                "numbers": np.ascontiguousarray(sub.numbers, dtype=np.int64),
            }
        ) as shm_bundle:
            factory = _FilterWorkerFactory(
                worker_filters,
                cpus,
                generator,
                substrate_shm_ref=shm_bundle.ref,
            )
            with aff_parallel.get_worker_pool(
                factory,
                backend=engine,
                size=req_size,
                **pool_kw,
            ) as pool:
                return _run_pool_stream(
                    pool,
                    generator,
                    filters,
                    records_path,
                    accepted_path,
                    storage=storage,
                    first=first,
                    last=last,
                    chunk_factor=chunk_factor,
                )

    factory = _FilterWorkerFactory(worker_filters, cpus, generator)
    with aff_parallel.get_worker_pool(
        factory,
        backend=engine,
        size=req_size,
        **pool_kw,
    ) as pool:
        return _run_pool_stream(
            pool,
            generator,
            filters,
            records_path,
            accepted_path,
            storage=storage,
            first=first,
            last=last,
            chunk_factor=chunk_factor,
        )


def _run_ray(
    generator: Any,
    filters: Sequence[FilterStage],
    records_path: Path,
    accepted_path: Path,
    *,
    storage: _Storage,
    first: int,
    last: int,
    workers: int,
    threads_per_worker: int,
    chunk_factor: int,
    address: str | None,
    allow_fallback: bool,
) -> tuple[dict[str, Any] | None, int]:
    """Evaluate an interval via ``RayWorkerPool`` with auto fallback."""
    try:
        return _run_worker_pool(
            "ray",
            generator,
            filters,
            records_path,
            accepted_path,
            storage=storage,
            first=first,
            last=last,
            workers=workers,
            threads_per_worker=threads_per_worker,
            chunk_factor=chunk_factor,
            address=address,
        )
    except Exception as error:  # noqa: BLE001 - auto fallback needs any failure
        if allow_fallback:
            _LOG.warning("Ray could not run (%s); using joblib.", error)
            return None, 0
        raise


def _run_mpi(
    generator: Any,
    filters: Sequence[FilterStage],
    records_path: Path,
    accepted_path: Path,
    *,
    storage: _Storage,
    first: int,
    last: int,
    workers: int,
    threads_per_worker: int,
    chunk_factor: int,
) -> tuple[dict[str, Any], int]:
    """Evaluate a candidate interval via ``MPIWorkerPoolSession``."""
    cpus = max(1, int(threads_per_worker))
    factory = _FilterWorkerFactory(
        _parallel_worker_filters(filters), cpus, generator
    )
    with aff_parallel.MPIWorkerPoolSession(
        factory,
        size=workers if workers > 1 else None,
        worker_threads=cpus,
    ) as pool:
        if pool is None:
            return {
                "total": 0,
                "accepted": 0,
                "first_failed": {},
                "n_duplicates_global": 0,
            }, 0
        return _run_pool_stream(
            pool,
            generator,
            filters,
            records_path,
            accepted_path,
            storage=storage,
            first=first,
            last=last,
            chunk_factor=chunk_factor,
        )


def _eval_range_task(
    rng: tuple[int, int],
    generator: Any,
    filters: Sequence[FilterStage],
    storage: _Storage,
    keep_accepted: bool,
) -> _IntervalBatch:
    """Picklable top-level interval evaluator for ``iter_ordered_joblib``."""
    return _evaluate_interval(
        generator, filters, rng[0], rng[1], storage, keep_accepted
    )


def _run_chunks(
    generator: Any,
    filters: Sequence[FilterStage],
    records_path: Path,
    accepted_path: Path,
    *,
    storage: _Storage,
    first: int,
    last: int,
    output_dir: Path,
    n_jobs: int,
    backend: str,
    workers: int,
    chunk_factor: int,
    threads_per_worker: int,
    verbose: int,
) -> list[dict[str, Any]]:
    """Evaluate an index interval serially or via ``iter_ordered_joblib``."""
    legacy_chunks = output_dir / ".chunks"
    if legacy_chunks.exists():
        shutil.rmtree(legacy_chunks)

    offsets = getattr(generator, "offsets", None)
    ranges = _plan_ranges(
        first,
        last,
        1 if n_jobs == 1 else workers,
        chunk_factor,
        filters,
        offsets=offsets,
    )
    dedup = _GlobalDedup.from_filters(filters)
    keep_accepted = dedup is not None and n_jobs != 1

    if n_jobs == 1:
        batch = _evaluate_interval(
            generator,
            filters,
            first,
            last,
            storage,
            keep_accepted=False,
        )
        summary = _stream_into_sidecars(
            [batch],
            records_path=records_path,
            accepted_path=accepted_path,
            storage=storage,
            dedup=None,
        )
        return [summary]

    worker_fn = functools.partial(
        _eval_range_task,
        generator=generator,
        filters=_parallel_worker_filters(filters),
        storage=storage,
        keep_accepted=keep_accepted,
    )
    stream = aff_parallel.iter_ordered_joblib(
        worker_fn,
        ranges,
        workers=int(workers),
        backend=backend,
        worker_threads=max(1, int(threads_per_worker)),
        pre_dispatch=2 * max(1, int(workers)),
        batch_size=1,
        buffer_limit=max(64, max(1, int(workers)) * _REORDER_FACTOR),
        verbose=int(verbose),
    )
    summary = _stream_into_sidecars(
        stream,
        records_path=records_path,
        accepted_path=accepted_path,
        storage=storage,
        dedup=dedup if keep_accepted else None,
    )
    return [summary]
