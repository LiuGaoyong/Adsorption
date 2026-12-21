"""Engine selection and worker set-up shared by the runner and the relaxer.

Thin compatibility facade delegating thread pinning, engine resolution and
Ray startup to :mod:`arrayff.parallel`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from arrayff.core.exceptions import MissingBackendError
from arrayff.parallel.runtime import (
    ensure_ray_initialized,
    ray_available as _arrayff_ray_available,
    resolve_engine as _arrayff_resolve_engine,
)
from arrayff.parallel.threads import (
    DEFAULT_THREAD_ENV,
    apply_thread_budget as _arrayff_apply_thread_budget,
    limit_threads as _arrayff_limit_threads,
)

__all__ = [
    "DEFAULT_THREAD_ENV",
    "apply_thread_budget",
    "limit_threads",
    "ray_available",
    "resolve_engine",
    "start_ray",
]


def ray_available() -> bool:
    """Return whether the optional Ray dependency can be imported."""
    return _arrayff_ray_available()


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

    Returns:
        str: ``"serial"``, ``"joblib"`` or ``"ray"``.

    Raises:
        ValueError: If the engine name is unknown.
        ImportError: If Ray is requested but not installed.
    """
    mode = str(requested).strip().lower()
    if mode not in engines:
        raise ValueError(
            unknown_message.format(requested=repr(requested), engines=engines)
        )
    try:
        return _arrayff_resolve_engine(
            mode,
            int(workers),
            default_backend="joblib",
            engines=engines,
            is_ray_available=is_ray_available,
            is_joblib_available=lambda: True,
            prefer_ray_in_auto=True,
        )
    except MissingBackendError as exc:
        raise ImportError(ray_message) from exc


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
