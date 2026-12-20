"""Serial, joblib and Ray evaluation of a candidate interval.

Engine selection (:func:`adsorption.runner._run._resolve_engine`) stays in
:mod:`adsorption.runner._run`; the helpers shared with the relaxation module
live in :mod:`adsorption._engines`. Split out of
:mod:`adsorption.runner._run`, which re-exports every name.
"""

from __future__ import annotations

import json
import logging
import math
import pickle
import shutil
import tempfile
import uuid
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.db import connect
from joblib import Parallel, cpu_count, delayed

from adsorption._engines import (
    DEFAULT_THREAD_ENV,
    limit_threads,
    start_ray,
)
from adsorption.base import FilterStage, Trial
from adsorption.base.pipeline import (
    AdsorptionConfigurationPipeline,
    evaluate_trial,
)
from adsorption.dedup import BASIN_FINGERPRINT_META_KEY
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
) -> list[tuple[int, int]]:
    """Partition ``[first, last]`` into dynamically load-balanced intervals.

    Candidate spaces with ``hemisphere=False`` are heavily skewed (bottom-
    hemisphere directions fail geometry screening immediately while top-
    hemisphere directions pass into deduplication and energetics). Adaptive
    finer tiling keeps all workers saturated behind slow tiles while keeping
    small runs coarse enough to avoid scheduler overhead.
    """
    total = int(last) - int(first) + 1
    if workers <= 1 or total <= 1:
        return [(int(first), int(last))]
    base = max(1, int(workers) * max(1, int(chunk_factor)))
    target_size = 32 if _has_relaxation(filters) else 256
    adaptive = int(math.ceil(total / target_size))
    cap = max(base, int(workers) * 64)
    chunk_count = min(total, max(base, min(adaptive, cap)))
    return _split(first, last, chunk_count)


def _workers(n_jobs: int) -> int:
    """Return the effective worker count for chunk sizing."""
    if n_jobs < 0:
        return max(1, cpu_count() + 1 + n_jobs)
    return max(1, n_jobs)


_THREAD_ENV = DEFAULT_THREAD_ENV

_WORKER_GEN_STATE: tuple[str, Any] | None = None


def _init_worker(threads: int) -> None:
    """Limit BLAS and Torch threads of a worker process."""
    limit_threads(threads, _THREAD_ENV)


def _load_worker_generator(run_id: str, path: str) -> Any:
    """Load and cache the campaign generator once per ``run_id`` in a worker."""
    global _WORKER_GEN_STATE  # noqa: PLW0603 - per-worker process cache
    if _WORKER_GEN_STATE is not None and _WORKER_GEN_STATE[0] == run_id:
        return _WORKER_GEN_STATE[1]
    with open(path, "rb") as stream:
        generator = pickle.load(stream)  # noqa: S301 - internal campaign file
    _WORKER_GEN_STATE = (run_id, generator)
    return generator


_PARALLEL_ENGINES = ("auto", "joblib", "ray")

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

    payload: (
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | Atoms
    )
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

    Only records that reach a sidecar or participate in the driver-side
    global deduplication carry their payload; accepted structures under the
    default adsorbate-only policy are sliced into raw NumPy arrays inside
    the worker without copying or pickling the shared substrate.
    """
    pipeline = AdsorptionConfigurationPipeline(generator, filters)
    total = 0
    accepted = 0
    failures: Counter[str] = Counter()
    payloads: list[dict[str, Any]] = []
    rows: list[_StoredRow] = []
    include_accepted = keep_accepted or storage.wants(None)
    for record in pipeline.run(start, stop):
        total += 1
        first_failed = record.first_failed
        if first_failed is not None:
            failures[first_failed] += 1
            if storage.wants(first_failed):
                payloads.append(_record_payload(record, filters))
            continue
        accepted += 1
        if include_accepted:
            payloads.append(_record_payload(record, filters))
        compact = _compact_row(record, storage)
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


def _run_interval_worker(
    run_id: str,
    generator_path: str,
    filters: Sequence[FilterStage],
    start: int,
    stop: int,
    storage: _Storage,
    keep_accepted: bool = False,
) -> _IntervalBatch:
    """Evaluate one interval in a joblib worker with a cached generator."""
    generator = _load_worker_generator(run_id, generator_path)
    return _evaluate_interval(
        generator, filters, start, stop, storage, keep_accepted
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


class _FilterActor:
    """Process-B actor: evaluate trials with a private filter chain.

    The actor owns its own copy of the filters and generator, so a
    stateful filter such as the energetic tier never shares its caches
    between workers. It receives the
    :class:`~adsorption.base.Trial` objects generated by process A and
    evaluates either one trial (:meth:`evaluate`) or a whole candidate
    interval (:meth:`evaluate_interval`). Ray turns this class into a
    remote actor; the class itself is a plain object so it can be tested
    without Ray.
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
        """Generate and evaluate one candidate interval inside the actor.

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

def _setup_ray(
    workers: int,
    cpus_per_actor: int,
    address: str | None,
) -> tuple[Any, int, int]:
    """Initialise Ray and size the actor pool.

    A local Ray instance is started with exactly as many logical CPUs as the
    configured workers need, so the actor count follows ``parallel.n_jobs``
    and every actor receives ``parallel.threads_per_worker`` CPUs. When an
    existing cluster is reused, the pool is clamped to the CPUs it advertises.
    An existing local instance is reused as-is.

    Args:
        workers: Configured worker count, i.e. the desired actor count.
        cpus_per_actor: CPUs reserved by one actor.
        address: Ray cluster address, or ``None`` for a local instance.

    Returns:
        tuple[Any, int, int]: The imported ``ray`` module, the actor count
        and the CPU reservation per actor.

    Raises:
        Exception: If Ray cannot be initialised.
    """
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
    """Evaluate an index interval with a Ray actor pool of interval tiles.

    Each actor owns its own copy of the filters and generator, generates
    trials locally for an assigned ``[start, stop]`` interval and returns
    only the compact records that reach a sidecar (and, by default, only
    the adsorbate atoms for accepted structures). Driver-side global
    deduplication and sidecar writes run in candidate-index order with a
    bounded number of chunks in flight and buffered.

    Args:
        generator: Process A, shared read-only with every actor.
        filters: Process-B tiers, copied into every actor.
        records_path: Path of the JSONL sidecar to write.
        accepted_path: Path of the accepted-structure database to write.
        storage: Which records and structures reach the sidecars.
        first: First one-based index (inclusive).
        last: Last one-based index (inclusive).
        workers: Configured worker count, i.e. the desired actor count.
        threads_per_worker: BLAS and Torch thread budget and CPU reservation
            of one actor.
        chunk_factor: Interval tiles per actor.
        address: Ray cluster address, or ``None`` for a local instance.
        allow_fallback: Whether an unavailable Ray falls back to joblib.

    Returns:
        tuple[dict[str, Any] | None, int]: The interval statistics and the
        actor count, or ``(None, 0)`` when Ray is unavailable and a fallback
        is allowed.
    """
    try:
        import ray  # noqa: PLC0415 - optional dependency # type: ignore
        from ray.util.actor_pool import ActorPool  # noqa: PLC0415 # type: ignore
    except Exception as error:  # noqa: BLE001 - fallback needs any failure
        if allow_fallback:
            _LOG.warning("Ray is not importable (%s); using joblib.", error)
            return None, 0
        raise

    started_here = not ray.is_initialized()
    try:
        ray, n_actors, cpus = _setup_ray(
            workers, max(1, int(threads_per_worker)), address
        )
    except Exception as error:
        if allow_fallback:
            _LOG.warning("Ray could not start (%s); using joblib.", error)
            return None, 0
        raise

    actor_cls = ray.remote(num_cpus=cpus)(_FilterActor)
    filters_ref = ray.put(tuple(filters))
    generator_ref = ray.put(generator)
    actors: list[Any] = []
    dedup = _GlobalDedup.from_filters(filters)
    keep_accepted = dedup is not None
    ranges = _plan_ranges(first, last, n_actors, chunk_factor, filters)
    n_actors = max(1, min(int(n_actors), len(ranges)))
    ordinal_by_start = {
        int(begin): index for index, (begin, _) in enumerate(ranges)
    }
    window = max(1, min(len(ranges), int(n_actors) * 2))
    buffer_limit = max(64, int(n_actors) * _REORDER_FACTOR)
    totals: dict[str, Any] = {
        "total": 0,
        "accepted": 0,
        "first_failed": Counter(),
        "n_duplicates_global": 0,
    }
    records_path.unlink(missing_ok=True)
    accepted_path.unlink(missing_ok=True)

    def submit(actor: Any, item: tuple[int, int]) -> Any:
        begin, end = item
        return actor.evaluate_interval.remote(
            begin, end, storage, keep_accepted
        )

    try:
        for _ in range(int(n_actors)):
            actors.append(
                actor_cls.remote(
                    filters_ref, int(threads_per_worker), generator_ref
                )
            )
        pool = ActorPool(actors)
        buffer: dict[int, _IntervalBatch] = {}
        next_ordinal = 0
        pending = 0
        exhausted = False
        tasks = iter(ranges)
        records_stream = (
            None
            if storage.records == "none"
            else _open_text(records_path, storage.compression)
        )
        try:
            with connect(str(accepted_path), use_lock_file=False) as database:
                while True:
                    while (
                        not exhausted
                        and pending < window
                        and len(buffer) < buffer_limit
                    ):
                        try:
                            item = next(tasks)
                        except StopIteration:
                            exhausted = True
                            break
                        pool.submit(submit, item)
                        pending += 1
                    if pending == 0:
                        break
                    batch = pool.get_next_unordered()
                    pending -= 1
                    ordinal = ordinal_by_start[int(batch.start)]
                    buffer[ordinal] = batch
                    while next_ordinal in buffer:
                        _consume_batch(
                            buffer.pop(next_ordinal),
                            storage=storage,
                            records_stream=records_stream,
                            database=database,
                            dedup=dedup,
                            totals=totals,
                        )
                        next_ordinal += 1
                for ordinal in sorted(buffer):
                    _consume_batch(
                        buffer.pop(ordinal),
                        storage=storage,
                        records_stream=records_stream,
                        database=database,
                        dedup=dedup,
                        totals=totals,
                    )
        finally:
            if records_stream is not None:
                records_stream.close()
    finally:
        for actor in actors:
            try:
                ray.kill(actor, no_restart=True)
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass
        if started_here and ray.is_initialized():
            try:
                ray.shutdown()
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass

    return {
        "total": totals["total"],
        "accepted": totals["accepted"],
        "first_failed": dict(totals["first_failed"]),
        "n_duplicates_global": int(totals["n_duplicates_global"]),
    }, n_actors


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
    """Evaluate an index interval and stream batches into the sidecars.

    The shared generator is sent to each worker process once through the
    joblib initializer, and interval batches are consumed in candidate
    order as they finish (``return_as="generator"`` with ``batch_size=1``
    and ``pre_dispatch=2*workers``). Global deduplication and sidecar
    writing happen directly on the driver, without intermediate chunk
    files or a second SQLite merge pass.

    Args:
        generator: Process A.
        filters: Process-B tiers.
        records_path: Path of the merged JSONL sidecar.
        accepted_path: Path of the merged accepted-structure database.
        storage: Which records and structures reach the sidecars.
        first: First one-based index (inclusive).
        last: Last one-based index (inclusive).
        output_dir: Campaign output directory.
        n_jobs: Configured joblib worker count.
        backend: joblib backend.
        workers: Effective worker count used for chunk sizing.
        chunk_factor: Chunks per worker.
        threads_per_worker: BLAS and Torch thread budget per worker.
        verbose: joblib verbosity.

    Returns:
        list[dict[str, Any]]: One aggregated stat mapping for the interval.
    """
    legacy_chunks = output_dir / ".chunks"
    if legacy_chunks.exists():
        shutil.rmtree(legacy_chunks)

    ranges = _plan_ranges(
        first,
        last,
        1 if n_jobs == 1 else workers,
        chunk_factor,
        filters,
    )
    ordinal_by_start = {
        int(begin): index for index, (begin, _) in enumerate(ranges)
    }
    dedup = _GlobalDedup.from_filters(filters)
    keep_accepted = dedup is not None and n_jobs != 1
    records_path.unlink(missing_ok=True)
    accepted_path.unlink(missing_ok=True)
    totals: dict[str, Any] = {
        "total": 0,
        "accepted": 0,
        "first_failed": Counter(),
        "n_duplicates_global": 0,
    }

    def consume_stream(batches: Any, *, unordered: bool = False) -> None:
        assert records_stream is not None or storage.records == "none"
        with connect(str(accepted_path), use_lock_file=False) as database:
            if not unordered:
                for batch in batches:
                    _consume_batch(
                        batch,
                        storage=storage,
                        records_stream=records_stream,
                        database=database,
                        dedup=dedup if keep_accepted else None,
                        totals=totals,
                    )
                return
            buffer: dict[int, _IntervalBatch] = {}
            next_ordinal = 0
            for batch in batches:
                ordinal = ordinal_by_start[int(batch.start)]
                buffer[ordinal] = batch
                while next_ordinal in buffer:
                    _consume_batch(
                        buffer.pop(next_ordinal),
                        storage=storage,
                        records_stream=records_stream,
                        database=database,
                        dedup=dedup if keep_accepted else None,
                        totals=totals,
                    )
                    next_ordinal += 1
            for ordinal in sorted(buffer):
                _consume_batch(
                    buffer.pop(ordinal),
                    storage=storage,
                    records_stream=records_stream,
                    database=database,
                    dedup=dedup if keep_accepted else None,
                    totals=totals,
                )

    records_stream = (
        None
        if storage.records == "none"
        else _open_text(records_path, storage.compression)
    )
    gen_file: Path | None = None
    try:
        if n_jobs == 1:
            batch = _evaluate_interval(
                generator,
                filters,
                first,
                last,
                storage,
                keep_accepted=False,
            )
            consume_stream([batch])
        elif backend in {"loky", "multiprocessing"}:
            run_id = uuid.uuid4().hex
            with tempfile.NamedTemporaryFile(
                dir=output_dir,
                prefix=".gen_",
                suffix=".pkl",
                delete=False,
            ) as tmp:
                pickle.dump(generator, tmp, protocol=pickle.HIGHEST_PROTOCOL)
                gen_file = Path(tmp.name)
            iterator = Parallel(
                n_jobs=n_jobs,
                backend=backend,
                verbose=verbose,
                initializer=_init_worker,
                initargs=(threads_per_worker,),
                return_as="generator_unordered",
                pre_dispatch=2 * max(1, int(workers)),
                batch_size=1,
            )(
                delayed(_run_interval_worker)(
                    run_id,
                    str(gen_file),
                    filters,
                    begin,
                    end,
                    storage,
                    keep_accepted,
                )
                for begin, end in ranges
            )
            consume_stream(iterator, unordered=True)
        else:
            iterator = Parallel(
                n_jobs=n_jobs,
                backend=backend,
                verbose=verbose,
                initializer=_init_worker,
                initargs=(threads_per_worker,),
                return_as="generator_unordered",
                pre_dispatch=2 * max(1, int(workers)),
                batch_size=1,
            )(
                delayed(_evaluate_interval)(
                    generator, filters, begin, end, storage, keep_accepted
                )
                for begin, end in ranges
            )
            consume_stream(iterator, unordered=True)
    finally:
        if gen_file is not None:
            gen_file.unlink(missing_ok=True)
        if records_stream is not None:
            records_stream.close()

    return [
        {
            "total": totals["total"],
            "accepted": totals["accepted"],
            "first_failed": dict(totals["first_failed"]),
            "n_duplicates_global": int(totals["n_duplicates_global"]),
        }
    ]
