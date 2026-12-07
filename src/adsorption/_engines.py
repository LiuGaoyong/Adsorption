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
from collections.abc import Callable, Sequence
from typing import Any

__all__ = [
    "limit_threads",
    "ray_available",
    "resolve_engine",
    "start_ray",
]


def ray_available() -> bool:
    """Return whether the optional Ray dependency can be imported."""
    return importlib.util.find_spec("ray") is not None


def limit_threads(threads: int, env_names: Sequence[str]) -> None:
    """Limit the BLAS and Torch threads of the current process.

    Args:
        threads: The thread budget; below ``1`` leaves the defaults untouched.
        env_names: The environment variables that receive the budget.
    """
    if int(threads) < 1:
        return
    for name in env_names:
        os.environ[name] = str(int(threads))
    try:
        import torch  # noqa: PLC0415 - optional dependency
    except ImportError:
        return
    torch.set_num_threads(int(threads))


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


def start_ray(ray: Any, address: str | None, num_cpus: int) -> None:
    """Join a Ray cluster or start a local instance.

    Call this only when Ray is not initialised yet.

    Args:
        ray: The imported ``ray`` module.
        address: Ray cluster address, or ``None`` for a local instance.
        num_cpus: Logical CPUs of a local instance.
    """
    if address:
        ray.init(address=str(address), ignore_reinit_error=True)
    else:
        ray.init(
            num_cpus=num_cpus,
            ignore_reinit_error=True,
            include_dashboard=False,
        )
