"""Engine selection and worker set-up shared by the runner and the relaxer.

Thin compatibility facade delegating thread pinning, engine resolution, and
distributed runtime discovery to :mod:`arrayff.parallel`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from arrayff.core.exceptions import MissingBackendError
from arrayff.parallel import (
    DEFAULT_THREAD_ENV,
    apply_thread_budget as _arrayff_apply_thread_budget,
    dask_available as _arrayff_dask_available,
    dask_mpi_available as _arrayff_dask_mpi_available,
    detect_available_cpus,
    ensure_ray_initialized,
    limit_threads as _arrayff_limit_threads,
    mpi_available as _arrayff_mpi_available,
    normalize_backend,
    ray_available as _arrayff_ray_available,
    resolve_engine as _arrayff_resolve_engine,
)

__all__ = [
    "DEFAULT_THREAD_ENV",
    "apply_thread_budget",
    "dask_available",
    "dask_mpi_available",
    "detect_available_cpus",
    "limit_threads",
    "mpi_available",
    "ray_available",
    "resolve_engine",
    "start_ray",
]


def ray_available() -> bool:
    """Return whether the optional Ray dependency can be imported."""
    return _arrayff_ray_available()


def dask_available() -> bool:
    """Return whether optional ``dask.distributed`` can be imported."""
    return _arrayff_dask_available()


def dask_mpi_available() -> bool:
    """Return whether optional ``dask-mpi`` and ``mpi4py`` can be imported."""
    return _arrayff_dask_mpi_available()


def mpi_available() -> bool:
    """Return whether optional ``mpi4py`` can be imported."""
    return _arrayff_mpi_available()


def apply_thread_budget(threads: int | None = None) -> None:
    """Apply a thread budget to already-loaded Torch and BLAS libraries.

    Args:
        threads: The thread budget; defaults to the saved process budget.
    """
    if threads is not None and int(threads) < 1:
        return
    _arrayff_apply_thread_budget(threads)


def limit_threads(
    threads: int,
    env_names: Sequence[str] = DEFAULT_THREAD_ENV,
) -> None:
    """Limit the BLAS and Torch threads of the current process.

    Args:
        threads: The thread budget; below ``1`` leaves the defaults untouched.
        env_names: The environment variables that receive the budget.
    """
    budget = int(threads)
    if budget < 1:
        return
    _arrayff_limit_threads(budget, env_names=env_names, overwrite=True)


def resolve_engine(
    requested: str,
    workers: int,
    *,
    engines: Sequence[str],
    unknown_message: str,
    ray_message: str,
    is_ray_available: Callable[[], bool],
    is_dask_available: Callable[[], bool] | None = None,
    is_dask_mpi_available: Callable[[], bool] | None = None,
    is_mpi_available: Callable[[], bool] | None = None,
) -> str:
    """Resolve a requested parallel engine via :mod:`arrayff.parallel`.

    Args:
        requested: The requested engine name.
        workers: Number of workers or actors.
        engines: The names the caller accepts.
        unknown_message: Error message of an unknown name, formatted with
            ``requested`` (its ``repr``) and ``engines``.
        ray_message: Error message when Ray is requested but missing.
        is_ray_available: Returns whether Ray can be imported.
        is_dask_available: Optional predicate override for Dask.
        is_dask_mpi_available: Optional predicate override for ``dask-mpi``.
        is_mpi_available: Optional predicate override for ``mpi4py``.

    Returns:
        str: Resolved concrete engine name (e.g. ``"serial"``,
        ``"multiprocessing"``, ``"joblib"``, ``"ray"``, ``"dask"``,
        ``"dask-mpi"``, ``"mpi"``).

    Raises:
        ValueError: If the engine name is unknown.
        ImportError: If a requested optional backend is not installed.
    """
    raw = str(requested).strip().lower()
    mode = normalize_backend(raw)
    norm_engines = tuple(normalize_backend(e) for e in engines)
    if raw not in engines and mode not in norm_engines:
        raise ValueError(
            unknown_message.format(requested=repr(requested), engines=engines)
        )
    try:
        return _arrayff_resolve_engine(
            mode,
            int(workers),
            default_backend="joblib",
            engines=norm_engines,
            is_ray_available=is_ray_available,
            is_joblib_available=lambda: True,
            is_dask_available=is_dask_available,
            is_dask_mpi_available=is_dask_mpi_available,
            is_mpi_available=is_mpi_available,
            ray_install_hint="pip install 'adsorption[ray]'",
            dask_install_hint="pip install 'adsorption[dask]'",
            dask_mpi_install_hint="pip install 'adsorption[dask-mpi]'",
            mpi_install_hint="pip install 'adsorption[mpi]'",
            prefer_ray_in_auto=True,
        )
    except MissingBackendError as exc:
        if mode == "ray":
            raise ImportError(ray_message) from exc
        raise ImportError(str(exc)) from exc


def start_ray(
    ray: Any,
    address: str | None,
    num_cpus: int,
    *,
    worker_env: Mapping[str, str] | None = None,
) -> None:
    """Join a Ray cluster or start a local instance via ``arrayff.parallel``.

    Args:
        ray: The imported ``ray`` module (kept for backward signature
            compatibility).
        address: Ray cluster address, or ``None`` for a local instance.
        num_cpus: Logical CPUs of a local instance.
        worker_env: Optional environment variables injected into workers.
    """
    del ray
    cpus = int(num_cpus)
    ensure_ray_initialized(
        address=address,
        num_cpus=cpus if (address is None and cpus >= 1) else None,
        worker_env=worker_env,
        include_dashboard=False,
        disable_uv_runtime_env=True,
        ignore_reinit_error=True,
    )
