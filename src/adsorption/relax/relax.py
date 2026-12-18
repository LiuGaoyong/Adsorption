"""Relax placed adsorption structures with an interatomic potential.

The input is one or several extended-XYZ files as written by
``adsorption-run`` (``accepted.xyz``): every frame is a complete structure,
substrate atoms first, and its ``info`` carries ``n_substrate`` and the
provenance of the placement. The files are self-contained, so this step can
run on another machine than the placement.

For every frame the module relaxes the structure, classifies the result
(:mod:`adsorption.analysis.labels`) and appends

* the relaxed structure to ``relaxed.xyz`` (with ``mlp_energy``, ``label``,
  ``converged`` and the frame number in its ``info``), and
* one JSON line to ``relax.jsonl`` (energies, steps, final force, seconds).

Every frame is written, converged or not, so that the cost of a strategy
includes its unusable relaxations. A run can be split with ``start``/``stop``
and resumed: frames already present in ``relax.jsonl`` are skipped.

With ``lj_prerelax`` every frame is first moved to its nearest minimum of the
universal Lennard-Jones model (substrate fixed, adsorbate rigid) and the
potential starts from there. The option exists to measure what such a
pre-relaxation does; it is off by default.

Frames are relaxed in this process, by joblib workers, or by Ray actors
behind a ``ray.util.ActorPool``. Every actor loads the potential once and
reserves ``cpus_per_actor`` CPUs, which is also its Torch thread budget.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import read, write

from adsorption._engines import (
    DEFAULT_THREAD_ENV,
    limit_threads,
    ray_available,
    resolve_engine,
    start_ray,
)
from adsorption.relax.calculators import build_calculator, calculator_signature
from adsorption.analysis.labels import LabelThresholds, label_structure
from adsorption.analysis.recall import ENERGY_KEY

__all__ = [
    "RelaxSettings",
    "fixed_substrate_indices",
    "lj_prerelax",
    "read_frames",
    "relax_structure",
    "run_relax",
]

ENGINES = ("auto", "serial", "joblib", "ray")
"""Parallel engines of :func:`run_relax`."""

_INFLIGHT_FACTOR = 4
"""Frames in flight per Ray actor."""

_REORDER_FACTOR = 8
"""Minimum reorder-buffer slots per Ray actor for relaxation results."""

_THREAD_ENV = DEFAULT_THREAD_ENV


@dataclass(frozen=True)
class RelaxSettings:
    """How a structure is relaxed.

    Attributes:
        calculator: Calculator name (see :mod:`adsorption.relax.calculators`).
        calculator_options: Options of the calculator.
        fmax: Force criterion in eV/Angstrom.
        max_steps: Step limit of the optimizer.
        optimizer: Name of an optimizer class of :mod:`ase.optimize`.
        free_layers: Number of substrate layers, counted from the top along
            ``z``, that are free to move; the layers below are fixed.
            ``None`` leaves the whole substrate free.
        fix_substrate: Fix every substrate atom; overrides ``free_layers``.
        layer_tolerance: Atoms whose heights differ by at most this many
            Angstrom belong to one layer.
        thresholds: Thresholds of the structure labels.
        lj_prerelax: Whether to relax every frame with the universal
            Lennard-Jones model first and start the potential from that
            Lennard-Jones minimum. During this step the substrate is fixed
            and the adsorbate moves as a rigid body. Off by default: the
            potential then starts from the placement as it was written.
        lj_fmax: Force criterion of the Lennard-Jones step, in eV/Angstrom.
        lj_max_steps: Step limit of the Lennard-Jones step.
        lj_optimizer: Optimizer of the Lennard-Jones step. The default is
            BFGS: on this stiff pairwise model LBFGS overshoots the narrow
            well, bounces off the repulsive wall and leaves most molecules
            several Angstrom above the surface, at a higher energy than
            they started with.
    """

    calculator: str = "nequip"
    calculator_options: Mapping[str, Any] = field(default_factory=dict)
    fmax: float = 0.05
    max_steps: int = 300
    optimizer: str = "LBFGS"
    free_layers: int | None = None
    fix_substrate: bool = False
    layer_tolerance: float = 0.5
    thresholds: LabelThresholds = field(default_factory=LabelThresholds)
    lj_prerelax: bool = False
    lj_fmax: float = 0.05
    lj_max_steps: int = 100
    lj_optimizer: str = "BFGS"

    def __post_init__(self) -> None:
        """Validate the numeric settings."""
        if not np.isfinite(self.fmax) or self.fmax <= 0.0:
            raise ValueError(f"fmax must be positive, got {self.fmax}.")
        if int(self.max_steps) < 0:
            raise ValueError(
                f"max_steps must not be negative: {self.max_steps}."
            )
        if self.free_layers is not None and int(self.free_layers) < 0:
            raise ValueError(
                f"free_layers must not be negative, got {self.free_layers}."
            )
        if not np.isfinite(self.layer_tolerance) or self.layer_tolerance <= 0.0:
            raise ValueError("layer_tolerance must be positive.")
        if not np.isfinite(self.lj_fmax) or self.lj_fmax <= 0.0:
            raise ValueError(f"lj_fmax must be positive, got {self.lj_fmax}.")
        if int(self.lj_max_steps) < 0:
            raise ValueError(
                f"lj_max_steps must not be negative: {self.lj_max_steps}."
            )

    def signature(self) -> dict[str, Any]:
        """Return a JSON-serialisable description of the settings."""
        return {
            "calculator": json.loads(
                calculator_signature(self.calculator, self.calculator_options)
            ),
            "fmax": float(self.fmax),
            "max_steps": int(self.max_steps),
            "optimizer": str(self.optimizer),
            "free_layers": self.free_layers,
            "fix_substrate": bool(self.fix_substrate),
            "layer_tolerance": float(self.layer_tolerance),
            "thresholds": asdict(self.thresholds),
            "lj_prerelax": bool(self.lj_prerelax),
            "lj_fmax": float(self.lj_fmax),
            "lj_max_steps": int(self.lj_max_steps),
            "lj_optimizer": str(self.lj_optimizer),
        }


def fixed_substrate_indices(
    atoms: Atoms,
    n_substrate: int,
    settings: RelaxSettings,
) -> np.ndarray:
    """Return the substrate atoms that stay fixed during the relaxation.

    Layers are groups of substrate atoms along ``z``: the heights are sorted
    and a new layer starts wherever two consecutive heights differ by more
    than ``layer_tolerance``. This is meant for slabs; for a cluster use
    ``fix_substrate`` or leave the substrate free.

    Args:
        atoms: The whole structure, substrate atoms first.
        n_substrate: Number of substrate atoms.
        settings: The relaxation settings.

    Returns:
        np.ndarray: Sorted indices of the fixed atoms.
    """
    n_substrate = int(n_substrate)
    if settings.fix_substrate:
        return np.arange(n_substrate, dtype=int)
    if settings.free_layers is None:
        return np.empty(0, dtype=int)
    heights = np.asarray(atoms.positions[:n_substrate, 2], dtype=float)
    order = np.argsort(heights, kind="stable")
    steps = np.diff(heights[order]) > float(settings.layer_tolerance)
    layer = np.empty(n_substrate, dtype=int)
    layer[order] = np.concatenate(([0], np.cumsum(steps)))
    n_layers = int(layer.max()) + 1
    n_fixed = max(n_layers - int(settings.free_layers), 0)
    return np.flatnonzero(layer < n_fixed)


def _optimizer_class(name: str) -> Any:
    """Return an optimizer class of :mod:`ase.optimize` by name."""
    import ase.optimize  # noqa: PLC0415

    optimizer = getattr(ase.optimize, str(name), None)
    if optimizer is None:
        raise ValueError(f"Unknown ASE optimizer: {name!r}.")
    return optimizer


def _max_force(atoms: Atoms) -> float:
    """Return the largest force norm, constraints applied."""
    forces = np.asarray(atoms.get_forces(), dtype=float)
    return float(np.linalg.norm(forces, axis=1).max()) if len(forces) else 0.0


def _minimize(
    atoms: Atoms,
    calculator: Any,
    settings: RelaxSettings,
) -> dict[str, Any]:
    """Relax ``atoms`` in place and return the bookkeeping of the run."""
    atoms.calc = calculator
    started = time.perf_counter()
    initial = float(atoms.get_potential_energy())
    optimizer = _optimizer_class(settings.optimizer)(atoms, logfile=None)
    optimizer.run(fmax=float(settings.fmax), steps=int(settings.max_steps))
    energy = float(atoms.get_potential_energy())
    force = _max_force(atoms)
    return {
        "energy_initial": initial,
        "energy": energy,
        "n_steps": int(optimizer.nsteps),
        "fmax_final": force,
        "converged": bool(force <= float(settings.fmax)),
        "seconds": time.perf_counter() - started,
    }


_LJ_CALCULATOR: Any = None
_LJ_EVALUATOR: Any = None


def _lj_calculator() -> Any:
    """Return the process-local universal Lennard-Jones calculator."""
    global _LJ_CALCULATOR  # noqa: PLW0603 - one calculator per process
    if _LJ_CALCULATOR is None:
        from arrayff.interfaces.ase import (  # noqa: PLC0415
            ArrayFFCalculator,
        )

        _LJ_CALCULATOR = ArrayFFCalculator("lj")
    return _LJ_CALCULATOR


def _lj_rigid_evaluator() -> Any:
    """Return the process-local rigid-substrate LJ evaluator."""
    global _LJ_EVALUATOR  # noqa: PLW0603 - one evaluator per process
    if _LJ_EVALUATOR is None:
        from adsorption.filters.lennardjones import (  # noqa: PLC0415
            RigidSubstrateLJ,
        )

        _LJ_EVALUATOR = RigidSubstrateLJ()
    return _LJ_EVALUATOR


def lj_prerelax(
    atoms: Atoms,
    n_substrate: int,
    settings: RelaxSettings,
) -> dict[str, Any]:
    """Move the adsorbate to its nearest Lennard-Jones minimum, in place.

    The substrate is fixed and the adsorbate moves as a rigid body (a single
    atom moves freely), so the step changes where the molecule sits and how
    it is turned, never its shape. The model is the universal Lennard-Jones
    model of OpenKIM; it knows no chemistry, which is why the step is an
    option and not the default.

    Args:
        atoms: The placed structure, substrate atoms first. Its positions
            are replaced by the Lennard-Jones minimum.
        n_substrate: Number of substrate atoms.
        settings: The relaxation settings (``lj_fmax``, ``lj_max_steps``).

    Returns:
        dict[str, Any]: ``lj_energy``, ``lj_steps``, ``lj_converged``,
        ``lj_seconds`` and ``lj_shift``, the largest displacement of an
        adsorbate atom in Angstrom.
    """
    from adsorption.filters.lennardjones import (  # noqa: PLC0415
        RigidSubstrateLJCalculator,
    )
    from adsorption.filters.rigid import FixRigidBody  # noqa: PLC0415

    n_substrate = int(n_substrate)
    work = atoms.copy()
    work.info = {}
    constraints: list[Any] = [FixAtoms(indices=np.arange(n_substrate))]
    if len(work) - n_substrate > 1:
        body = np.arange(n_substrate, len(work))
        constraints.append(FixRigidBody(body, work.positions[n_substrate:]))
    work.constraints = constraints
    work.calc = RigidSubstrateLJCalculator(_lj_rigid_evaluator(), n_substrate)
    started = time.perf_counter()
    optimizer = _optimizer_class(settings.lj_optimizer)(work, logfile=None)
    optimizer.run(
        fmax=float(settings.lj_fmax), steps=int(settings.lj_max_steps)
    )
    energy = float(work.get_potential_energy())
    force = _max_force(work)
    shift = work.positions[n_substrate:] - atoms.positions[n_substrate:]
    atoms.positions = work.positions
    return {
        "lj_energy": energy,
        "lj_steps": int(optimizer.nsteps),
        "lj_converged": bool(force <= float(settings.lj_fmax)),
        "lj_seconds": time.perf_counter() - started,
        "lj_shift": float(np.linalg.norm(shift, axis=1).max()),
    }


def relax_structure(
    atoms: Atoms,
    n_substrate: int,
    calculator: Any,
    settings: RelaxSettings,
) -> tuple[Atoms, dict[str, Any]]:
    """Relax one structure and classify the result.

    Args:
        atoms: The placed structure, substrate atoms first. Not modified.
        n_substrate: Number of substrate atoms.
        calculator: An ASE calculator.
        settings: The relaxation settings.

    Returns:
        tuple[Atoms, dict[str, Any]]: The relaxed structure (no calculator
        attached) and its record: energies, steps, final force, convergence,
        seconds and the label quantities, preceded by the ``lj_*`` entries
        of :func:`lj_prerelax` when that step is enabled. The label always
        compares the relaxed structure with the placement as given.
    """
    work = atoms.copy()
    work.info = {}
    prerelax = (
        lj_prerelax(work, n_substrate, settings) if settings.lj_prerelax else {}
    )
    fixed = fixed_substrate_indices(work, n_substrate, settings)
    work.constraints = [FixAtoms(indices=fixed)] if len(fixed) else []
    record = {**prerelax, **_minimize(work, calculator, settings)}
    record["n_fixed"] = int(len(fixed))
    record.update(
        label_structure(atoms, work, int(n_substrate), settings.thresholds)
    )
    work.calc = None
    work.constraints = []
    return work, record


def read_frames(paths: Iterable[str | Path]) -> list[Atoms]:
    """Read every frame of the given extended-XYZ files.

    Args:
        paths: The input files, in order.

    Returns:
        list[Atoms]: The frames. ``info["source"]`` names the file a frame
        came from and ``info["frame"]`` is its position in the concatenated
        input (zero-based).

    Raises:
        FileNotFoundError: If a file does not exist.
        ValueError: If no frame was read.
    """
    frames: list[Atoms] = []
    for path in paths:
        source = Path(path).expanduser()
        if not source.exists():
            raise FileNotFoundError(f"No such input file: {source}")
        for atoms in read(str(source), index=":"):
            atoms.info["source"] = source.name
            atoms.info["frame"] = len(frames)
            atoms.calc = None
            frames.append(atoms)
    if not frames:
        raise ValueError("The input files contain no structure.")
    return frames


def _n_substrate(atoms: Atoms, override: int | None) -> int:
    """Return the substrate size of one frame."""
    value = override if override is not None else atoms.info.get("n_substrate")
    if value is None:
        raise ValueError(
            "A frame carries no 'n_substrate'; pass n_substrate explicitly."
        )
    value = int(value)
    if not 0 < value < len(atoms):
        raise ValueError(
            f"n_substrate must be in (0, {len(atoms)}), got {value}."
        )
    return value


def _jsonable(value: Any) -> Any:
    """Convert NumPy, Path and non-finite values into strict JSON values."""
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value


def _set_threads(threads: int) -> None:
    """Limit the BLAS and Torch threads of this process.

    Args:
        threads: The thread budget; ``0`` leaves the defaults untouched.
    """
    limit_threads(threads, _THREAD_ENV)


def _relax_frame(
    atoms: Atoms,
    n_substrate: int,
    settings: RelaxSettings,
    threads: int,
) -> tuple[Atoms, dict[str, Any]]:
    """Relax one frame inside a worker; failures become a record."""
    _set_threads(threads)
    provenance = {
        key: atoms.info[key]
        for key in ("frame", "source", "index", "site", "conformer")
        if key in atoms.info
    }
    try:
        calculator = build_calculator(
            settings.calculator, settings.calculator_options
        )
        relaxed, record = relax_structure(
            atoms, n_substrate, calculator, settings
        )
    except Exception as error:  # noqa: BLE001 - one frame must not stop a run
        relaxed = atoms.copy()
        relaxed.calc = None
        record = {
            "energy": None,
            "converged": False,
            "label": "failed",
            "error": f"{type(error).__name__}: {error}",
        }
    record = {**provenance, "n_substrate": int(n_substrate), **record}
    info = dict(atoms.info)
    info.update(
        {
            "n_substrate": int(n_substrate),
            "label": record["label"],
            "converged": bool(record["converged"]),
        }
    )
    if record.get("energy") is not None:
        info[ENERGY_KEY] = float(record["energy"])
    relaxed.info = info
    return relaxed, record


def _relax_indexed(
    index: int,
    atoms: Atoms,
    n_substrate: int,
    settings: RelaxSettings,
    threads: int,
) -> tuple[int, Atoms, dict[str, Any]]:
    """Relax one frame and return it with its input index."""
    relaxed, record = _relax_frame(atoms, n_substrate, settings, threads)
    return int(index), relaxed, record


def _relax_reference_job(
    kind: str,
    atoms: Atoms,
    settings: RelaxSettings,
    threads: int = 0,
) -> float:
    """Relax one reference fragment (substrate or molecule) to its energy."""
    _set_threads(int(threads))
    calculator = build_calculator(
        settings.calculator, settings.calculator_options
    )
    work = atoms.copy()
    if kind == "substrate":
        fixed = fixed_substrate_indices(work, len(work), settings)
        work.constraints = [FixAtoms(indices=fixed)] if len(fixed) else []
    else:
        work.constraints = []
    return float(_minimize(work, calculator, settings)["energy"])


class _RelaxActor:
    """One relaxation worker with a private calculator.

    Ray turns this class into a remote actor; the class itself is a plain
    object, so it can be used and tested without Ray. The thread budget is
    set once, when the actor starts, and the calculator is built on the
    first frame and then cached for the life of the actor process.
    """

    def __init__(self, settings: RelaxSettings, threads: int = 0) -> None:
        """Store the settings and limit the threads of the process.

        Args:
            settings: The relaxation settings.
            threads: BLAS and Torch thread budget of this actor; ``0``
                leaves the process defaults untouched.
        """
        _set_threads(int(threads))
        self._settings = settings

    def relax(
        self,
        atoms: Atoms,
        n_substrate: int,
    ) -> tuple[Atoms, dict[str, Any]]:
        """Relax one frame.

        Args:
            atoms: The placed structure.
            n_substrate: Number of substrate atoms.

        Returns:
            tuple[Atoms, dict[str, Any]]: The relaxed structure and its
            record.
        """
        return _relax_frame(atoms, int(n_substrate), self._settings, 0)

    def relax_indexed(
        self,
        index: int,
        atoms: Atoms,
        n_substrate: int,
    ) -> tuple[int, Atoms, dict[str, Any]]:
        """Relax one frame and return it with its position in the input.

        Args:
            index: Position of the frame in the input sequence.
            atoms: The placed structure.
            n_substrate: Number of substrate atoms.

        Returns:
            tuple[int, Atoms, dict[str, Any]]: The index, the relaxed
            structure and its record.
        """
        relaxed, record = self.relax(atoms, n_substrate)
        return int(index), relaxed, record

    def relax_reference(
        self,
        ordinal: int,
        key: Any,
        kind: str,
        atoms: Atoms,
    ) -> tuple[int, Any, float]:
        """Relax one isolated reference fragment inside the actor."""
        return (
            int(ordinal),
            key,
            _relax_reference_job(kind, atoms, self._settings, 0),
        )


def _ray_available() -> bool:
    """Return whether the optional Ray dependency can be imported."""
    return ray_available()


def _resolve_engine(requested: str, workers: int) -> str:
    """Resolve the parallel engine of a run.

    Args:
        requested: ``"auto"``, ``"serial"``, ``"joblib"`` or ``"ray"``.
        workers: Number of workers or actors.

    Returns:
        str: ``"serial"``, ``"joblib"`` or ``"ray"``. ``"auto"`` is serial
        for one worker, otherwise Ray when it is installed and joblib when
        it is not.

    Raises:
        ValueError: If the engine name is unknown.
        ImportError: If Ray is requested but not installed.
    """
    return resolve_engine(
        requested,
        workers,
        engines=ENGINES,
        unknown_message=(
            "Unknown engine: {requested}; expected one of {engines}."
        ),
        ray_message=(
            "engine='ray' needs the optional ray dependency; install it "
            "with `pip install 'adsorption[ray]'`."
        ),
        is_ray_available=lambda: _ray_available(),
    )


def _iter_joblib(
    items: Sequence[tuple[Atoms, int]],
    settings: RelaxSettings,
    workers: int,
    threads: int,
) -> Iterator[tuple[Atoms, dict[str, Any]]]:
    """Yield the results of joblib workers, in input order.

    One persistent ``Parallel`` call runs the whole frame sequence without
    per-batch barriers. Tasks are returned unordered so fast frames keep
    workers busy behind a long tail; results are reordered here so output
    stays in frame order and calculator caching persists in each worker.
    """
    from joblib import Parallel, delayed  # noqa: PLC0415

    count = len(items)
    if count == 0:
        return
    iterator = Parallel(
        n_jobs=int(workers),
        initializer=_set_threads,
        initargs=(int(threads),),
        return_as="generator_unordered",
        pre_dispatch=2 * max(1, int(workers)),
        batch_size=1,
    )(
        delayed(_relax_indexed)(index, atoms, size, settings, threads)
        for index, (atoms, size) in enumerate(items)
    )
    buffer: dict[int, tuple[Atoms, dict[str, Any]]] = {}
    next_index = 0
    for index, relaxed, record in iterator:
        buffer[int(index)] = (relaxed, record)
        while next_index in buffer:
            yield buffer.pop(next_index)
            next_index += 1
    for index in sorted(buffer):
        yield buffer.pop(index)


def _iter_ray(
    items: Sequence[tuple[Atoms, int]],
    settings: RelaxSettings,
    workers: int,
    cpus_per_actor: int,
    address: str | None,
    info: dict[str, Any],
    *,
    gpus_per_actor: float = 0.0,
    reference_jobs: Sequence[tuple[Any, str, Atoms]] = (),
    reference_results: dict[Any, float] | None = None,
) -> Iterator[tuple[Atoms, dict[str, Any]]]:
    """Yield the results of a Ray actor pool, in input order.

    A local Ray instance is started with ``workers * cpus_per_actor`` CPUs,
    so the pool has exactly ``workers`` actors. When an existing cluster is
    used (``address``, or Ray already initialised), the pool is clamped to
    the CPUs the cluster advertises. Every actor reserves ``cpus_per_actor``
    CPUs (and ``gpus_per_actor`` GPUs when positive) and uses as many Torch
    threads.

    Results are taken from the pool as they complete and put back in input
    order here. The number of frames in flight is bounded by
    ``_INFLIGHT_FACTOR`` times the actor count; the reorder buffer has its
    own independent, larger limit so a single slow frame does not stall the
    other actors.

    Args:
        items: ``(structure, n_substrate)`` pairs.
        settings: The relaxation settings.
        workers: Desired number of actors.
        cpus_per_actor: CPUs reserved by one actor.
        address: Ray cluster address, or ``None`` for a local instance.
        info: Filled with the realised ``n_actors``, ``cpus_per_actor`` and
            ``gpus_per_actor``.
        gpus_per_actor: GPUs reserved by one actor.
        reference_jobs: Optional ``(key, kind, atoms)`` reference fragments
            relaxed on the same actors before the frames.
        reference_results: Receives ``{key: energy}`` for each reference job.

    Yields:
        tuple[Atoms, dict[str, Any]]: The relaxed structure and its record.
    """
    import ray  # noqa: PLC0415 - optional dependency
    from ray.util import ActorPool  # noqa: PLC0415

    cpus = max(1, int(cpus_per_actor))
    gpus = max(0.0, float(gpus_per_actor))
    started_here = not ray.is_initialized()
    actors: list[Any] = []
    try:
        if started_here:
            start_ray(
                ray,
                address,
                max(1, int(workers)) * cpus,
                worker_env={name: str(cpus) for name in _THREAD_ENV},
            )
        total = int(ray.cluster_resources().get("CPU", 0.0))
        if total < cpus:
            cpus = max(1, total)
        n_frames = len(items) if items else max(1, len(reference_jobs))
        count = max(1, min(int(workers), total // cpus, n_frames))
        info.update(
            {
                "n_actors": count,
                "cpus_per_actor": cpus,
                "gpus_per_actor": gpus if gpus > 0.0 else None,
            }
        )
        if gpus > 0.0:
            remote = ray.remote(num_cpus=cpus, num_gpus=gpus)(_RelaxActor)
        else:
            remote = ray.remote(num_cpus=cpus)(_RelaxActor)
        actors = [remote.remote(settings, cpus) for _ in range(count)]
        pool = ActorPool(actors)
        window = _INFLIGHT_FACTOR * count
        if reference_jobs and reference_results is not None:
            ref_queue = iter(enumerate(reference_jobs))
            ref_pending = 0
            ref_exhausted = False
            ref_total = len(reference_jobs)
            ref_received = 0

            def submit_reference(actor: Any, item: Any) -> Any:
                ordinal, (key, kind, atoms) = item
                return actor.relax_reference.remote(
                    ordinal, key, kind, atoms
                )

            while ref_received < ref_total:
                while not ref_exhausted and ref_pending < window:
                    try:
                        item = next(ref_queue)
                    except StopIteration:
                        ref_exhausted = True
                        break
                    pool.submit(submit_reference, item)
                    ref_pending += 1
                _, key, energy = pool.get_next_unordered()
                ref_pending -= 1
                ref_received += 1
                reference_results[key] = float(energy)
        buffer_limit = max(512, _REORDER_FACTOR * count)
        queue = iter(enumerate(items))
        buffer: dict[int, tuple[Atoms, dict[str, Any]]] = {}
        pending = 0
        next_index = 0
        exhausted = False
        while True:
            while (
                not exhausted
                and pending < window
                and len(buffer) < buffer_limit
            ):
                try:
                    index, (atoms, size) = next(queue)
                except StopIteration:
                    exhausted = True
                    break
                pool.submit(
                    lambda actor, item: actor.relax_indexed.remote(*item),
                    (index, atoms, size),
                )
                pending += 1
            if pending == 0:
                break
            index, relaxed, record = pool.get_next_unordered()
            pending -= 1
            buffer[index] = (relaxed, record)
            while next_index in buffer:
                yield buffer.pop(next_index)
                next_index += 1
        for index in sorted(buffer):
            yield buffer.pop(index)
    finally:
        for actor in actors:
            ray.kill(actor)
        if started_here and ray.is_initialized():
            ray.shutdown()


def _fragment_key(atoms: Atoms) -> str:
    """Return a digest of one fragment (numbers, positions, cell)."""
    digest = hashlib.sha1()
    digest.update(np.asarray(atoms.numbers, dtype=np.int64).tobytes())
    digest.update(np.round(atoms.positions, 6).astype(np.float64).tobytes())
    digest.update(np.round(atoms.cell.array, 6).astype(np.float64).tobytes())
    return digest.hexdigest()[:16]


def _reference_plan(
    frames: Sequence[Atoms],
    n_substrate: int | None,
) -> tuple[dict[str, Atoms], dict[tuple[str, str], Atoms]]:
    """Collect the unique substrate and conformer reference structures."""
    substrates: dict[str, Atoms] = {}
    conformers: dict[tuple[str, str], Atoms] = {}
    for atoms in frames:
        size = _n_substrate(atoms, n_substrate)
        substrate = atoms[:size]
        sub_key = _fragment_key(substrate)
        if sub_key not in substrates:
            substrates[sub_key] = substrate
        molecule = atoms[size:]
        # The conformer index restarts with every placement campaign, so it
        # only identifies a molecule together with its composition.
        conf_key = (
            molecule.get_chemical_formula(),
            str(atoms.info.get("conformer", 0)),
        )
        if conf_key not in conformers:
            conformers[conf_key] = molecule
    return substrates, conformers


def _assemble_references(
    substrates: Mapping[str, float],
    conformers: Mapping[tuple[str, str], float],
) -> dict[str, Any]:
    """Assemble the reference-energy mapping of one run."""
    lowest: dict[str, float] = {}
    for (formula, _), energy in conformers.items():
        lowest[formula] = min(energy, lowest.get(formula, energy))
    single = len(lowest) == 1
    return {
        "substrate": dict(substrates),
        "adsorbate": {
            (conformer if single else f"{formula}:{conformer}"): energy
            for (formula, conformer), energy in conformers.items()
        },
        "adsorbate_min": min(lowest.values()) if single else None,
        "adsorbate_min_by_formula": lowest,
    }


def reference_energies(
    frames: Sequence[Atoms],
    settings: RelaxSettings,
    n_substrate: int | None = None,
) -> dict[str, Any]:
    """Relax the clean substrate and the isolated adsorbate conformers.

    The substrate is relaxed with the same constraints as the adsorption
    structures. Every distinct conformer (``info["conformer"]``) of every
    adsorbate (by chemical formula) is relaxed alone in the cell of the
    structure, without constraints; the adsorption energy of a flexible
    molecule is referenced to the lowest of its conformers.

    Args:
        frames: The placed structures.
        settings: The relaxation settings.
        n_substrate: Substrate size, when the frames do not carry it.

    Returns:
        dict[str, Any]: ``substrate`` (energy by substrate digest),
        ``adsorbate`` (energy by conformer; by ``formula:conformer`` when
        the frames hold several adsorbates), ``adsorbate_min_by_formula``
        (the lowest conformer energy of every adsorbate) and
        ``adsorbate_min`` (that energy when the frames hold one adsorbate,
        otherwise ``None``).
    """
    substrates, conformers = _reference_plan(frames, n_substrate)
    sub_energies = {
        key: _relax_reference_job("substrate", atoms, settings, 0)
        for key, atoms in substrates.items()
    }
    conf_energies = {
        key: _relax_reference_job("molecule", atoms, settings, 0)
        for key, atoms in conformers.items()
    }
    return _assemble_references(sub_energies, conf_energies)


def _reference_jobs(
    substrates: Mapping[str, Atoms],
    conformers: Mapping[tuple[str, str], Atoms],
) -> list[tuple[Any, str, Atoms]]:
    """List ``(unique_key, kind, atoms)`` jobs for reference relaxation."""
    jobs: list[tuple[Any, str, Atoms]] = [
        (("substrate", key), "substrate", atoms)
        for key, atoms in substrates.items()
    ]
    jobs.extend(
        (("adsorbate", key), "molecule", atoms)
        for key, atoms in conformers.items()
    )
    return jobs


def _resolve_references(
    reference_results: Mapping[Any, float],
    plan: tuple[dict[str, Atoms], dict[tuple[str, str], Atoms]],
) -> dict[str, Any]:
    """Assemble reference energies from keyed parallel results."""
    substrates, conformers = plan
    sub_energies = {
        key: float(reference_results[("substrate", key)])
        for key in substrates
    }
    conf_energies = {
        key: float(reference_results[("adsorbate", key)])
        for key in conformers
    }
    return _assemble_references(sub_energies, conf_energies)


def _parallel_references_joblib(
    jobs: Sequence[tuple[Any, str, Atoms]],
    settings: RelaxSettings,
    workers: int,
    threads: int,
) -> dict[Any, float]:
    """Relax reference fragments with joblib workers."""
    from joblib import Parallel, delayed  # noqa: PLC0415

    if not jobs:
        return {}
    energies = Parallel(
        n_jobs=int(workers),
        initializer=_set_threads,
        initargs=(int(threads),),
        batch_size=1,
    )(
        delayed(_relax_reference_job)(kind, atoms, settings, threads)
        for _, kind, atoms in jobs
    )
    return {
        key: float(energy)
        for (key, _, _), energy in zip(jobs, energies, strict=True)
    }


def _done_frames(path: Path) -> set[int]:
    """Return the frame numbers already present in ``relax.jsonl``."""
    done: set[int] = set()
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if line:
                done.add(int(json.loads(line)["frame"]))
    return done


def run_relax(
    inputs: Iterable[str | Path],
    out: str | Path,
    settings: RelaxSettings | None = None,
    *,
    start: int | None = None,
    stop: int | None = None,
    n_jobs: int = 1,
    threads_per_worker: int = 0,
    engine: str = "auto",
    cpus_per_actor: int | None = None,
    gpus_per_actor: float = 0.0,
    ray_address: str | None = None,
    resume: bool = True,
    n_substrate: int | None = None,
    reference: bool = False,
) -> dict[str, Any]:
    """Relax the frames of the input files and write the results.

    Args:
        inputs: Extended-XYZ files of placed structures.
        out: Output directory.
        settings: The relaxation settings.
        start: First frame (zero-based, inclusive); the beginning when
            ``None``.
        stop: Last frame (exclusive); the end when ``None``.
        n_jobs: Number of joblib workers or Ray actors; ``1`` runs in this
            process unless ``engine="ray"``.
        threads_per_worker: Torch threads per joblib worker; ``0`` keeps the
            default in a serial run and uses one thread per worker otherwise.
        engine: ``"auto"``, ``"serial"``, ``"joblib"`` or ``"ray"``.
            ``"auto"`` is serial for one job, otherwise Ray when it is
            installed and joblib when it is not.
        cpus_per_actor: CPUs reserved by every Ray actor, which is also its
            Torch thread budget. Defaults to ``threads_per_worker``, or one.
        gpus_per_actor: GPUs reserved by every Ray actor (default ``0``).
        ray_address: Address of a running Ray cluster; ``None`` starts a
            local instance with ``n_jobs * cpus_per_actor`` CPUs.
        resume: Skip the frames already recorded in ``relax.jsonl``; when
            false the previous outputs are overwritten.
        n_substrate: Substrate size, when the frames do not carry it.
        reference: Also relax the clean substrate and the isolated adsorbate
            and write ``references.json``.

    Returns:
        dict[str, Any]: The run summary, also written to
        ``relax_summary.json``.

    Raises:
        ValueError: If the frame interval is empty or out of range, or the
            engine is unknown.
        ImportError: If Ray is requested but not installed.
    """
    settings = RelaxSettings() if settings is None else settings
    inputs = [Path(path) for path in inputs]
    frames = read_frames(inputs)
    first = 0 if start is None else int(start)
    last = len(frames) if stop is None else int(stop)
    if not 0 <= first < last <= len(frames):
        raise ValueError(
            f"Invalid frame interval [{first}, {last}) for {len(frames)} "
            "frames."
        )
    gpus = float(gpus_per_actor)
    if not np.isfinite(gpus) or gpus < 0.0:
        raise ValueError(f"gpus_per_actor must be non-negative, got {gpus}.")
    out_dir = Path(out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    records_path = out_dir / "relax.jsonl"
    structures_path = out_dir / "relaxed.xyz"
    if not resume:
        records_path.unlink(missing_ok=True)
        structures_path.unlink(missing_ok=True)
    done = _done_frames(records_path)
    todo = [index for index in range(first, last) if index not in done]
    sizes = {index: _n_substrate(frames[index], n_substrate) for index in todo}

    workers = max(int(n_jobs), 1)
    resolved = _resolve_engine(engine, workers)
    threads = int(threads_per_worker) or (1 if resolved != "serial" else 0)
    cpus = int(cpus_per_actor) if cpus_per_actor else max(threads, 1)

    reference_plan: (
        tuple[dict[str, Atoms], dict[tuple[str, str], Atoms]] | None
    ) = None
    reference_jobs: list[tuple[Any, str, Atoms]] = []
    ray_reference_results: dict[Any, float] = {}
    if reference:
        reference_plan = _reference_plan(
            [frames[index] for index in range(first, last)],
            n_substrate,
        )
        sub_atoms, conf_atoms = reference_plan
        if resolved == "serial":
            _set_threads(0)
            references = _assemble_references(
                {
                    key: _relax_reference_job("substrate", atoms, settings, 0)
                    for key, atoms in sub_atoms.items()
                },
                {
                    key: _relax_reference_job("molecule", atoms, settings, 0)
                    for key, atoms in conf_atoms.items()
                },
            )
            (out_dir / "references.json").write_text(
                json.dumps(references, indent=2) + "\n", encoding="utf-8"
            )
        elif resolved == "joblib":
            jobs = _reference_jobs(sub_atoms, conf_atoms)
            ref_map = _parallel_references_joblib(
                jobs, settings, workers, threads
            )
            (out_dir / "references.json").write_text(
                json.dumps(
                    _resolve_references(ref_map, reference_plan),
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        else:
            reference_jobs = _reference_jobs(sub_atoms, conf_atoms)

    items = [(frames[index], sizes[index]) for index in todo]
    pool_info: dict[str, Any] = {
        "n_actors": 0,
        "cpus_per_actor": None,
        "gpus_per_actor": None,
    }
    if resolved == "ray" and (items or reference_jobs):
        results: Iterable[tuple[Atoms, dict[str, Any]]] = _iter_ray(
            items,
            settings,
            workers,
            cpus,
            ray_address,
            pool_info,
            gpus_per_actor=gpus,
            reference_jobs=reference_jobs,
            reference_results=ray_reference_results,
        )
    elif not items:
        results = ()
    elif resolved == "joblib":
        results = _iter_joblib(items, settings, workers, threads)
    else:
        results = (
            _relax_frame(atoms, size, settings, threads)
            for atoms, size in items
        )
    started = time.perf_counter()
    counts: dict[str, int] = {}
    n_unconverged = 0
    with (
        records_path.open("a", encoding="utf-8") as stream,
        structures_path.open("a", encoding="utf-8") as xyz_stream,
    ):
        # Results arrive in frame order and are written one by one, so an
        # interrupted run keeps everything that finished.
        for relaxed, record in results:
            write(xyz_stream, relaxed, format="extxyz", append=True)
            xyz_stream.flush()
            stream.write(json.dumps(_jsonable(record)) + "\n")
            stream.flush()
            counts[record["label"]] = counts.get(record["label"], 0) + 1
            n_unconverged += int(not record["converged"])
    if reference and resolved == "ray" and reference_plan is not None:
        references = _resolve_references(
            ray_reference_results, reference_plan
        )
        (out_dir / "references.json").write_text(
            json.dumps(references, indent=2) + "\n", encoding="utf-8"
        )
    summary = {
        "inputs": [str(path) for path in inputs],
        "n_frames": len(frames),
        "start": first,
        "stop": last,
        "n_relaxed": len(todo),
        "n_skipped": (last - first) - len(todo),
        "labels": counts,
        "n_unconverged": n_unconverged,
        "seconds": time.perf_counter() - started,
        "n_jobs": workers,
        "engine": resolved,
        "n_actors": pool_info["n_actors"],
        "cpus_per_actor": pool_info["cpus_per_actor"],
        "gpus_per_actor": pool_info["gpus_per_actor"],
        "settings": settings.signature(),
        "records": str(records_path),
        "structures": str(structures_path),
    }
    (out_dir / "relax_summary.json").write_text(
        json.dumps(_jsonable(summary), indent=2) + "\n", encoding="utf-8"
    )
    return summary
