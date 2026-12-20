#!/usr/bin/env python3
"""Run every generated case of one example family in a single process.

The per-case ``adsorption-run`` entry point re-imports the scientific stack for
every case, which dominates small example runs. This driver imports it once,
then calls :func:`run_config` for each generated ``run.yaml``.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from adsorption._engines import DEFAULT_THREAD_ENV, ray_available, start_ray
from adsorption.runner._run import (
    _resolve_engine,
    _workers,
    load_config,
    run_config,
)


def _argument(name: str, default: Any) -> Any:
    value = os.environ.get(name)
    return default if value in (None, "") else value


def _maybe_start_ray(paths: list[Path], n_jobs: int) -> Any | None:
    """Start one shared local Ray instance when the batch uses Ray."""
    if not paths or int(n_jobs) == 1 or not ray_available():
        return None
    try:
        cfg = load_config(paths[0])
        parallel = cfg.get("parallel", {})
        requested = str(parallel.get("engine", "auto"))
        if _resolve_engine(requested, int(n_jobs)) != "ray":
            return None
        import ray  # noqa: PLC0415

        if ray.is_initialized():
            return None
        workers = _workers(int(n_jobs))
        threads = max(1, int(parallel.get("threads_per_worker", 1)))
        address = parallel.get("ray_address")
        start_ray(
            ray,
            None if address is None else str(address),
            max(1, workers * threads),
            worker_env={name: str(threads) for name in DEFAULT_THREAD_ENV},
        )
        return ray
    except Exception:  # noqa: BLE001 - fall back to per-case engine setup
        return None


def main(argv: list[str] | None = None) -> int:
    """Run all cases under one family directory.

    Args:
        argv: Optional argument list, defaults to ``sys.argv[1:]``.

    Returns:
        int: Process exit status.
    """
    start_env = _argument("START", None)
    stop_env = _argument("STOP", None)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", help="Example family directory.")
    parser.add_argument(
        "--start",
        type=int,
        default=None if start_env is None else int(start_env),
    )
    parser.add_argument(
        "--stop",
        type=int,
        default=None if stop_env is None else int(stop_env),
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=int(_argument("N_JOBS", 1)),
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        default=str(_argument("CONTINUE_ON_ERROR", "0")) == "1",
    )
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    paths = sorted(root.glob("*/**/run.yaml"))
    failures: list[str] = []
    shared_ray = _maybe_start_ray(paths, args.n_jobs)
    try:
        for index, path in enumerate(paths, 1):
            case = path.parent
            print(f"[{index}/{len(paths)}] {case}", flush=True)
            try:
                run_config(
                    path,
                    n_jobs=args.n_jobs,
                    start=args.start,
                    stop=args.stop,
                    output=case / "results",
                )
            except Exception as error:  # noqa: BLE001 - batch continues
                failures.append(f"{case}: {type(error).__name__}: {error}")
                print(f"  FAILED: {error}", file=sys.stderr, flush=True)
                if not args.continue_on_error:
                    return 1
    finally:
        if shared_ray is not None and shared_ray.is_initialized():
            shared_ray.shutdown()
    print(
        f"done cases={len(paths)} failures={len(failures)}",
        file=sys.stderr,
        flush=True,
    )
    for failure in failures:
        print(f"FAILED {failure}", file=sys.stderr)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
