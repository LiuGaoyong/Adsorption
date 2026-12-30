"""Campaign engine: single YAML in, JSONL sidecar out.

The engine builds process A from a substrate, a site source, an adsorbate
source and a sampling protocol, and process B from the declared filter chain.
The site source is adaptive: ``auto`` selects the unique exposed sites, a
core list is explicit, and a mapping can select the GraphAtoms enumeration.
The adsorbate source is adaptive too: rotatable bonds select an ETKDG
ensemble, otherwise the single adsorbate is used. Candidate intervals are
evaluated in parallel
with :mod:`joblib`, or with :mod:`ray` actors behind a
:class:`ray.util.ActorPool` when Ray is installed. Ray is optional: the
parallel engine defaults to Ray when it can be imported and to joblib
otherwise.

The implementation is split by responsibility into
:mod:`~adsorption.runner.config`, :mod:`~adsorption.runner.build`,
:mod:`~adsorption.runner.storage`, :mod:`~adsorption.runner.dedup_global` and
:mod:`~adsorption.runner.engines`. This module keeps :func:`run_config` and
the engine selection, and re-exports every former name of the module.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from adsorption._engines import ray_available, resolve_engine

# Re-exports: every name of the former single-module runner stays importable
# from here (tests, examples and benchmarks use some of the private ones).
from adsorption.runner.build import (  # noqa: F401
    _LOG,
    _adsorbate_parts,
    _build_adsorbate_source,
    _build_filters,
    _build_generator,
    _build_sampling,
    _build_site_source,
    build_generator,
)
from adsorption.runner.config import (  # noqa: F401
    _ADSORBATE_KEYS,
    RunSummary,
    _instantiate,
    load_config,
)
from adsorption.runner.dedup_global import _GlobalDedup  # noqa: F401
from adsorption.runner.engines import (  # noqa: F401
    _PARALLEL_ENGINES,
    _REORDER_FACTOR,
    _THREAD_ENV,
    _FilterActor,
    _init_worker,
    _run_chunks,
    _run_mpi,
    _run_ray,
    _run_worker_pool,
    _setup_ray,
    _split,
    _TrialVerdict,
    _workers,
)
from adsorption.runner.storage import (  # noqa: F401
    _COMPRESSIONS,
    _RECORD_MODES,
    _STRUCTURE_MODES,
    _SUBSTRATE_MOVED,
    _SUBSTRATE_TOLERANCE,
    _accepted_atoms,
    _adsorbate_only,
    _detail_payload,
    _jsonable,
    _open_text,
    _placement_info,
    _provenance,
    _record_line,
    _record_payload,
    _row_payload,
    _Storage,
    _write_xyz,
)

__all__ = ["RunSummary", "load_config", "run_config"]

def _ray_available() -> bool:
    """Return whether the optional Ray dependency can be imported."""
    return ray_available()

def _resolve_engine(requested: str, n_jobs: int) -> str:
    """Resolve the configured parallel engine.

    Each candidate is evaluated either in the driver process (``"serial"``),
    by joblib worker processes (``"joblib"``) or by Ray filter actors
    (``"ray"``).

    Args:
        requested: ``"auto"``, ``"joblib"`` or ``"ray"``.
        n_jobs: Configured joblib worker count.

    Returns:
        str: The resolved engine.

    Raises:
        ValueError: If the engine name is unknown.
        ImportError: If Ray is requested but not installed.
    """
    return resolve_engine(
        requested,
        n_jobs,
        engines=_PARALLEL_ENGINES,
        unknown_message=(
            "Unknown parallel engine: {requested}; expected one of "
            "{engines}."
        ),
        ray_message=(
            "parallel.engine='ray' requires the optional ray dependency; "
            "install it with `pip install 'adsorption[ray]'`."
        ),
        # Looked up at call time, so a test can patch ``_run._ray_available``.
        is_ray_available=lambda: _ray_available(),
    )

def run_config(
    cfg: str | Path | Mapping[str, Any],
    *,
    n_jobs: int | None = None,
    backend: str | None = None,
    engine: str | None = None,
    output: str | Path | None = None,
    start: int | None = None,
    stop: int | None = None,
    verbose: int = 0,
) -> RunSummary:
    """Run one campaign from a resolved configuration mapping.

    Args:
        cfg: A mapping, or the path of a single YAML file.
        n_jobs: worker and actor count; ``None`` uses ``parallel.n_jobs``.
        backend: joblib backend; ``None`` uses ``parallel.backend``.
        engine: Parallel engine (``"auto"``, ``"joblib"`` or ``"ray"``);
            ``None`` uses ``parallel.engine``.
        output: Output directory; ``None`` uses ``outputs``.
        start: First one-based index; ``None`` uses ``start``.
        stop: Last one-based index; ``None`` uses ``stop`` or the total.
        verbose: joblib verbosity.

    Returns:
        RunSummary: The campaign totals and output paths.

    Raises:
        ValueError: If the interval, the candidate budget or a parallel
            setting is invalid.
        ImportError: If Ray is requested but not installed.
    """
    config = load_config(cfg)
    parallel_cfg = config.get("parallel", {})
    n_jobs = int(parallel_cfg.get("n_jobs", 1) if n_jobs is None else n_jobs)
    backend = str(
        parallel_cfg.get("backend", "loky") if backend is None else backend
    )
    requested_engine = str(
        parallel_cfg.get("engine", "auto") if engine is None else engine
    )
    ray_address = parallel_cfg.get("ray_address")
    cluster_address = parallel_cfg.get("address", ray_address)
    scheduler_file = parallel_cfg.get("scheduler_file")
    interface = parallel_cfg.get("interface")
    if n_jobs == 0:
        raise ValueError("n_jobs must not be zero.")
    workers = _workers(n_jobs)
    chunk_factor = int(parallel_cfg.get("chunk_factor", 4))
    if chunk_factor < 1:
        raise ValueError(
            f"parallel.chunk_factor must be positive, got {chunk_factor}."
        )
    threads_per_worker = int(
        parallel_cfg.get(
            "threads_per_worker",
            1 if workers > 1 else 0,
        )
    )
    if threads_per_worker < 0:
        raise ValueError(
            "parallel.threads_per_worker must be non-negative, got "
            f"{threads_per_worker}."
        )
    selected_engine = _resolve_engine(requested_engine, n_jobs)
    if selected_engine == "dask-mpi":
        import arrayff.parallel as aff_parallel  # noqa: PLC0415

        aff_parallel.bootstrap_dask_mpi(
            worker_threads=max(1, int(threads_per_worker)),
            interface=None if interface is None else str(interface),
        )

    generator, info = _build_generator(config)
    filters = _build_filters(config)
    total_candidates = generator.n_candidates
    budget = config.get("budget", {}).get("max_candidates")
    if budget is not None and total_candidates > int(budget):
        raise ValueError(
            f"{total_candidates} candidates exceed "
            f"budget.max_candidates={budget}."
        )

    first = int(config.get("start", 1) if start is None else start)
    last = int(
        (config.get("stop") or total_candidates) if stop is None else stop
    )
    if first < 1 or last < first or last > total_candidates:
        raise ValueError(
            f"Invalid interval [{first}, {last}] for "
            f"{total_candidates} candidates."
        )

    for sample in generator.iter_component_starts():
        for filt in filters:
            prepare = getattr(filt, "prepare", None)
            if callable(prepare):
                prepare(sample)

    raw_output = (
        output if output is not None else config.get("outputs", "./runs")
    )
    if raw_output is None:
        raise ValueError("outputs must be set in the configuration.")
    storage = _Storage.from_config(config)
    output_dir = Path(raw_output).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    records_name = (
        "records.jsonl.gz" if storage.compression == "gzip" else "records.jsonl"
    )
    records_path = output_dir / records_name
    accepted_path = output_dir / "accepted.db"

    started = time.perf_counter()
    current_engine = selected_engine
    n_actors = 0
    if current_engine == "ray":
        ray_results, n_actors = _run_ray(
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
            address=None if cluster_address is None else str(cluster_address),
            allow_fallback=str(requested_engine).strip().lower() == "auto",
        )
        if ray_results is None:
            current_engine = "joblib"
            n_actors = 0
            results = _run_chunks(
                generator,
                filters,
                records_path,
                accepted_path,
                storage=storage,
                first=first,
                last=last,
                output_dir=output_dir,
                n_jobs=n_jobs,
                backend=backend,
                workers=workers,
                chunk_factor=chunk_factor,
                threads_per_worker=threads_per_worker,
                verbose=verbose,
            )
        else:
            results = [ray_results]
    elif current_engine in ("multiprocessing", "dask", "dask-mpi"):
        eff_pool_workers = (
            0 if (n_jobs < 0 and current_engine == "dask-mpi") else workers
        )
        pool_result, n_actors = _run_worker_pool(
            current_engine,
            generator,
            filters,
            records_path,
            accepted_path,
            storage=storage,
            first=first,
            last=last,
            workers=eff_pool_workers,
            threads_per_worker=threads_per_worker,
            chunk_factor=chunk_factor,
            address=None if cluster_address is None else str(cluster_address),
            scheduler_file=(
                None if scheduler_file is None else str(scheduler_file)
            ),
            interface=None if interface is None else str(interface),
        )
        results = [pool_result]
    elif current_engine == "mpi":
        eff_mpi_workers = 0 if n_jobs < 0 else workers
        mpi_result, n_actors = _run_mpi(
            generator,
            filters,
            records_path,
            accepted_path,
            storage=storage,
            first=first,
            last=last,
            workers=eff_mpi_workers,
            threads_per_worker=threads_per_worker,
            chunk_factor=chunk_factor,
        )
        if n_actors == 0:
            seconds = time.perf_counter() - started
            return RunSummary(
                total=0,
                accepted=0,
                rejected=0,
                first_failed={},
                records_path=records_path,
                accepted_path=accepted_path,
                summary_path=output_dir / "summary.json",
                seconds=seconds,
                signature=dict(generator.signature()),
                n_sites=info["n_sites"],
                n_conformers=info["n_conformers"],
                n_rotatable_bonds=info["n_rotatable_bonds"],
                engine=current_engine,
                n_actors=0,
            )
        results = [mpi_result]
    else:
        eff_n_jobs = 1 if current_engine == "serial" else n_jobs
        eff_workers = 1 if current_engine == "serial" else workers
        results = _run_chunks(
            generator,
            filters,
            records_path,
            accepted_path,
            storage=storage,
            first=first,
            last=last,
            output_dir=output_dir,
            n_jobs=eff_n_jobs,
            backend=backend,
            workers=eff_workers,
            chunk_factor=chunk_factor,
            threads_per_worker=threads_per_worker,
            verbose=verbose,
        )
    seconds = time.perf_counter() - started

    xyz_path: Path | None = None
    if storage.xyz:
        xyz_path = output_dir / "accepted.xyz"
        _write_xyz(
            accepted_path,
            xyz_path,
            generator.substrate,
            _placement_info(generator),
        )

    total = sum(int(result["total"]) for result in results)
    accepted = sum(int(result["accepted"]) for result in results)
    n_duplicates_global = sum(
        int(result.get("n_duplicates_global", 0)) for result in results
    )
    failures: Counter[str] = Counter()
    for result in results:
        failures.update(result["first_failed"])
    summary = {
        "total": total,
        "accepted": accepted,
        "rejected": total - accepted,
        "first_failed": dict(failures),
        "n_duplicates_global": n_duplicates_global,
        "accepted_db": str(accepted_path),
        "accepted_xyz": None if xyz_path is None else str(xyz_path),
        "storage": {
            "records": storage.records,
            "compression": storage.compression,
            "structures": storage.structures,
            "xyz": storage.xyz,
        },
        "start": first,
        "stop": last,
        "n_jobs": n_jobs,
        "engine": current_engine,
        "backend": (
            current_engine
            if current_engine in ("ray", "dask", "dask-mpi", "mpi")
            else backend
        ),
        "n_actors": n_actors,
        "seconds": seconds,
        "n_sites": info["n_sites"],
        "n_conformers": info["n_conformers"],
        "n_rotatable_bonds": info["n_rotatable_bonds"],
        "signature": _jsonable(dict(generator.signature())),
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return RunSummary(
        total=total,
        accepted=accepted,
        rejected=total - accepted,
        first_failed=dict(failures),
        records_path=records_path,
        accepted_path=accepted_path,
        summary_path=summary_path,
        seconds=seconds,
        signature=dict(generator.signature()),
        n_sites=info["n_sites"],
        n_conformers=info["n_conformers"],
        n_rotatable_bonds=info["n_rotatable_bonds"],
        engine=current_engine,
        n_actors=n_actors,
    )
