"""Engine selection and worker set-up shared by the runner and the relaxer.

The campaign runner (:mod:`adsorption.runner`) and the relaxation module
(:mod:`adsorption.relax`) both choose between a serial loop, joblib workers
and Ray actors, limit the BLAS and Torch threads of a worker, and start a
local Ray instance or join a cluster. The two callers differ in a few
details (accepted engine names, error messages, the thread variables they
set, the CPU count of a local Ray instance); those are parameters here, and
each caller passes its own values.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any

__all__ = [
    "DEFAULT_THREAD_ENV",
    "apply_thread_budget",
    "limit_threads",
    "ray_available",
    "resolve_engine",
    "start_ray",
]

DEFAULT_THREAD_ENV = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
"""Environment variables that bound BLAS/OpenMP/Torch thread pools."""

_THREAD_BUDGET: int = 0


def ray_available() -> bool:
    """Return whether the optional Ray dependency can be imported."""
    return importlib.util.find_spec("ray") is not None


def apply_thread_budget(threads: int | None = None) -> None:
    """Apply a thread budget to already-loaded Torch and BLAS libraries.

    Called both from :func:`limit_threads` and after lazily importing heavy
    backends such as Torch, so a worker never spawns one thread per core.

    Args:
        threads: The thread budget; defaults to the saved process budget.
    """
    budget = _THREAD_BUDGET if threads is None else int(threads)
    if budget < 1:
        return
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            torch.set_num_threads(budget)
        except Exception:  # noqa: BLE001 - backend may not support it
            pass
        try:
            torch.set_num_interop_threads(1)
        except Exception:  # noqa: BLE001 - already set or unsupported
            pass
    try:
        from threadpoolctl import threadpool_limits  # noqa: PLC0415

        threadpool_limits(limits=budget)
    except Exception:  # noqa: BLE001 - threadpoolctl is optional
        pass


def limit_threads(threads: int, env_names: Sequence[str]) -> None:
    """Limit the BLAS and Torch threads of the current process.

    Does not eagerly import Torch: if Torch is not loaded yet, the budget is
    recorded and applied by :func:`apply_thread_budget` when it is imported.
    Already-loaded BLAS pools are updated immediately through
    ``threadpoolctl``.

    Args:
        threads: The thread budget; below ``1`` leaves the defaults untouched.
        env_names: The environment variables that receive the budget.
    """
    global _THREAD_BUDGET  # noqa: PLW0603 - per-process thread budget
    budget = int(threads)
    if budget < 1:
        return
    _THREAD_BUDGET = budget
    for name in env_names:
        os.environ[name] = str(budget)
    apply_thread_budget(budget)


def resolve_engine(
    requested: str,
    workers: int,
    *,
    engines: Sequence[str],
    unknown_message: str,
    ray_message: str,
    is_ray_available: Callable[[], bool],
) -> str:
    """Resolve a requested parallel engine.

    ``"ray"`` needs Ray, whatever the worker count. Otherwise one worker
    (or an explicit ``"serial"``) gives ``"serial"``; ``"auto"`` gives Ray
    when it is installed and joblib when it is not; ``"joblib"`` gives
    joblib.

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
    if mode == "ray":
        if not is_ray_available():
            raise ImportError(ray_message)
        return "ray"
    if mode == "serial" or int(workers) == 1:
        return "serial"
    if mode == "auto":
        return "ray" if is_ray_available() else "joblib"
    return "joblib"


def start_ray(
    ray: Any,
    address: str | None,
    num_cpus: int,
    *,
    worker_env: Mapping[str, str] | None = None,
) -> None:
    """Join a Ray cluster or start a local instance.

    Call this only when Ray is not initialised yet. For a local instance,
    disables Ray's ``uv run`` runtime_env hook unless the caller explicitly
    set ``RAY_ENABLE_UV_RUN_RUNTIME_ENV``; otherwise a driver started with
    ``uv run`` makes Ray rebuild a fresh virtual environment in every worker.

    Args:
        ray: The imported ``ray`` module.
        address: Ray cluster address, or ``None`` for a local instance.
        num_cpus: Logical CPUs of a local instance.
        worker_env: Optional environment variables injected into workers
            before Python imports their numerical libraries.
    """
    env_vars = {
        str(key): str(value) for key, value in (worker_env or {}).items()
    }
    if address:
        runtime_env: dict[str, Any] | None = (
            {"env_vars": env_vars} if env_vars else None
        )
        if runtime_env is not None:
            ray.init(
                address=str(address),
                ignore_reinit_error=True,
                runtime_env=runtime_env,
            )
        else:
            ray.init(address=str(address), ignore_reinit_error=True)
        return

    if "RAY_ENABLE_UV_RUN_RUNTIME_ENV" not in os.environ:
        os.environ["RAY_ENABLE_UV_RUN_RUNTIME_ENV"] = "0"
        try:
            from ray._private import ray_constants  # noqa: PLC0415

            ray_constants.RAY_ENABLE_UV_RUN_RUNTIME_ENV = False
        except Exception:  # noqa: BLE001 - private API may vary by version
            pass

    kwargs: dict[str, Any] = {
        "include_dashboard": False,
        "ignore_reinit_error": True,
    }
    num = int(num_cpus)
    if num >= 1:
        kwargs["num_cpus"] = num
    # For a local Ray instance, workers inherit the driver environment
    # directly; passing ``runtime_env={"env_vars": ...}`` disables Ray's
    # pre-warmed worker pool and routes every actor through runtime_env_agent
    # (adding several seconds per run). Set and restore ``os.environ`` instead.
    previous = {key: os.environ.get(key) for key in env_vars}
    try:
        os.environ.update(env_vars)
        ray.init(**kwargs)
    finally:
        for key, old in previous.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
