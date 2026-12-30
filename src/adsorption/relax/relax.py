"""Relax placed adsorption structures with an interatomic potential.

The input is one or several extended-XYZ files as written by
``adsorption-run`` (``accepted.xyz``): every frame is a complete structure,
substrate atoms first, and its ``info`` carries ``n_substrate`` and the
provenance of the placement. The files are self-contained, so this step can
run on another machine than the placement.

For every frame the module relaxes the structure via
:func:`arrayff.optimize.call_optimization` (``record_trajectory=False``),
classifies the result (:mod:`adsorption.analysis.labels`) and appends

* one JSON line to ``relax.jsonl`` (written first for crash-safe resume), and
* the relaxed structure to ``relaxed.xyz`` (with ``mlp_energy``, ``label``,
  ``converged`` and the frame number in its ``info``).

Parallel execution converges on :mod:`arrayff.parallel`: persistent pools
(``multiprocessing``, ``ray``, ``dask`` with ``use_actors=True``,
``dask-mpi``, and ``mpi`` via :class:`~arrayff.parallel.MPIWorkerPoolSession`)
stream through :func:`~arrayff.parallel.iter_ordered_pool`, while ``joblib``
streams through :func:`~arrayff.parallel.iter_ordered_joblib`.
"""

from __future__ import annotations

import functools
import hashlib
import io
import json
import os
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import arrayff.parallel as aff_parallel
import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from ase.data import covalent_radii
from ase.io import read, write

from adsorption._engines import (
    DEFAULT_THREAD_ENV,
    detect_available_cpus,
    limit_threads,
    ray_available,
    resolve_engine,
)
from adsorption._json import (
    coerce_adsorbate_groups,
    encode_adsorbate_groups,
    to_jsonable,
)
from adsorption.analysis.labels import LabelThresholds, label_structure
from adsorption.analysis.recall import ENERGY_KEY
from adsorption.geometry.mic import displacements_mic, is_periodic, unwrap_mst
from adsorption.relax.calculators import build_calculator, calculator_signature

__all__ = [
    "ENGINES",
    "RelaxSettings",
    "fixed_substrate_indices",
    "lj_prerelax",
    "read_frames",
    "reference_energies",
    "relax_structure",
    "run_relax",
]

ENGINES = (
    "auto",
    "serial",
    "multiprocessing",
    "joblib",
    "ray",
    "dask",
    "dask-mpi",
    "mpi",
)
"""Parallel engines of :func:`run_relax`."""

_INFLIGHT_FACTOR = 4
"""Frames in flight per persistent worker."""

_REORDER_FACTOR = 8
"""Minimum reorder-buffer slots per worker for relaxation results."""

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
            Lennard-Jones model first (substrate fixed, adsorbate rigid).
        lj_fmax: Force criterion of the Lennard-Jones step, in eV/Angstrom.
        lj_max_steps: Step limit of the Lennard-Jones step.
        lj_optimizer: Optimizer of the Lennard-Jones step (default ``BFGS``).
        desorb_early_stop: Abort optimization early when the adsorbate
            drifts beyond ``2 * thresholds.desorb_scale`` covalent-radius sums
            from the substrate (off by default).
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
    desorb_early_stop: bool = False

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
        sig: dict[str, Any] = {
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
        if self.desorb_early_stop:
            sig["desorb_early_stop"] = True
        return sig


def fixed_substrate_indices(
    atoms: Atoms,
    n_substrate: int,
    settings: RelaxSettings,
) -> np.ndarray:
    """Return the substrate atoms that stay fixed during the relaxation.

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


def _min_contact_ratio(atoms: Atoms, n_substrate: int) -> float:
    """Return minimum adsorbate-substrate distance / covalent-radii sum."""
    sub_pos = np.asarray(atoms.positions[:n_substrate], dtype=float)
    ads_pos = np.asarray(atoms.positions[n_substrate:], dtype=float)
    diff = sub_pos[None, :, :] - ads_pos[:, None, :]
    cell = np.asarray(atoms.cell.array, dtype=float)
    pbc = np.asarray(atoms.pbc, dtype=bool)
    if is_periodic(cell, pbc):
        diff = displacements_mic(diff, cell, pbc)
    dists = np.linalg.norm(diff, axis=-1)
    rad = covalent_radii[atoms.numbers]
    reach = rad[n_substrate:, None] + rad[None, :n_substrate]
    return float((dists / reach).min())


def _minimize(
    atoms: Atoms,
    calculator: Any,
    settings: RelaxSettings,
    *,
    n_substrate: int | None = None,
) -> dict[str, Any]:
    """Relax ``atoms`` in place via ``arrayff.optimize.call_optimization``."""
    atoms.calc = calculator
    started = time.perf_counter()
    initial = float(atoms.get_potential_energy())

    if (
        settings.desorb_early_stop
        and n_substrate is not None
        and 0 < int(n_substrate) < len(atoms)
        and int(settings.max_steps) > 0
    ):
        opt_cls = _optimizer_class(settings.optimizer)
        opt = opt_cls(atoms, logfile=None)
        desorb_cut = 2.0 * float(settings.thresholds.desorb_scale)
        converged = False
        for converged in opt.irun(
            fmax=float(settings.fmax), steps=int(settings.max_steps)
        ):
            if converged:
                break
            if opt.nsteps >= 5 and opt.nsteps % 5 == 0:
                if _min_contact_ratio(atoms, int(n_substrate)) > desorb_cut:
                    break
        energy = float(atoms.get_potential_energy())
        force = _max_force(atoms)
        return {
            "energy_initial": initial,
            "energy": energy,
            "n_steps": int(opt.nsteps),
            "fmax_final": force,
            "converged": bool(force <= float(settings.fmax)),
            "seconds": time.perf_counter() - started,
        }

    from arrayff.optimize import (  # noqa: PLC0415
        OptimizationResult as _OptimizationResult,
        call_optimization as _arrayff_call_optimization,
    )

    has_nsteps = "nsteps" in getattr(
        _OptimizationResult, "__dataclass_fields__", {}
    ) or hasattr(_OptimizationResult, "nsteps")
    res = _arrayff_call_optimization(
        atoms,
        calculator,
        method=str(settings.optimizer),
        max_steps=int(settings.max_steps),
        fmax=float(settings.fmax),
        logfile=None,
        record_trajectory=not has_nsteps,
    )
    energy = float(atoms.get_potential_energy())
    force = _max_force(atoms)
    n_steps = (
        int(getattr(res, "nsteps"))
        if has_nsteps
        else max(len(res.lst) - 1, 0)
    )
    return {
        "energy_initial": initial,
        "energy": energy,
        "n_steps": n_steps,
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
    *,
    adsorbate_groups: Sequence[Sequence[int]] | str | np.ndarray | None = None,
) -> dict[str, Any]:
    """Move the adsorbate to its nearest Lennard-Jones minimum, in place.

    MIC-unwraps each adsorbate group via a minimum spanning tree before
    applying one :class:`FixRigidBody` per group so molecules straddling a
    periodic boundary preserve their exact internal geometry without welding
    independent co-adsorbates into one rigid unit.

    Args:
        atoms: The placed structure, substrate atoms first. Its positions
            are replaced by the Lennard-Jones minimum.
        n_substrate: Number of substrate atoms.
        settings: The relaxation settings (``lj_fmax``, ``lj_max_steps``).
        adsorbate_groups: Optional explicit atom-index groups for multiple
            co-adsorbed molecules (sequence, ndarray, or JSON string).

    Returns:
        dict[str, Any]: ``lj_energy``, ``lj_steps``, ``lj_converged``,
        ``lj_seconds`` and ``lj_shift``.
    """
    from adsorption.filters.lennardjones import (  # noqa: PLC0415
        RigidSubstrateAdsorbateCalculator,
    )
    from adsorption.filters.rigid import FixRigidBody  # noqa: PLC0415

    n_substrate = int(n_substrate)
    evaluator = _lj_rigid_evaluator()
    block = evaluator.block_for(atoms, n_substrate)
    cell = np.asarray(atoms.cell.array, dtype=float)
    pbc = np.asarray(atoms.pbc, dtype=bool)
    raw_ads_pos = np.asarray(atoms.positions[n_substrate:], dtype=float).copy()
    parsed_groups = coerce_adsorbate_groups(adsorbate_groups)
    local_groups: list[np.ndarray] = []
    if parsed_groups is not None and len(parsed_groups) > 0:
        for grp in parsed_groups:
            loc = np.asarray(
                [int(i) - n_substrate for i in grp if int(i) >= n_substrate],
                dtype=int,
            )
            if loc.size > 0:
                local_groups.append(loc)
    if local_groups:
        for loc in local_groups:
            if loc.size > 1 and is_periodic(cell, pbc):
                raw_ads_pos[loc] = unwrap_mst(raw_ads_pos[loc], cell, pbc)
    elif len(raw_ads_pos) > 1 and is_periodic(cell, pbc):
        raw_ads_pos = unwrap_mst(raw_ads_pos, cell, pbc)
    ads = Atoms(
        numbers=atoms.numbers[n_substrate:],
        positions=raw_ads_pos,
    )
    if local_groups:
        ads.constraints = [
            FixRigidBody(loc, ads.positions[loc])
            for loc in local_groups
            if len(loc) > 1
        ]
    elif len(ads) > 1:
        body = np.arange(len(ads))
        ads.constraints = [FixRigidBody(body, ads.positions)]
    calc = RigidSubstrateAdsorbateCalculator(evaluator, block)
    from arrayff.optimize import (  # noqa: PLC0415
        OptimizationResult as _OptimizationResult,
        call_optimization as _arrayff_call_optimization,
    )

    has_nsteps = "nsteps" in getattr(
        _OptimizationResult, "__dataclass_fields__", {}
    ) or hasattr(_OptimizationResult, "nsteps")
    started = time.perf_counter()
    res = _arrayff_call_optimization(
        ads,
        calc,
        method=str(settings.lj_optimizer),
        max_steps=int(settings.lj_max_steps),
        fmax=float(settings.lj_fmax),
        logfile=None,
        record_trajectory=not has_nsteps,
    )
    energy = float(ads.get_potential_energy())
    force = _max_force(ads)
    shift = ads.positions - raw_ads_pos
    atoms.positions[n_substrate:] = ads.positions
    lj_steps = (
        int(getattr(res, "nsteps"))
        if has_nsteps
        else max(len(res.lst) - 1, 0)
    )
    return {
        "lj_energy": energy,
        "lj_steps": lj_steps,
        "lj_converged": bool(
            np.isfinite(energy) and force <= float(settings.lj_fmax)
        ),
        "lj_seconds": time.perf_counter() - started,
        "lj_shift": float(np.linalg.norm(shift, axis=1).max()),
    }


def relax_structure(
    atoms: Atoms,
    n_substrate: int,
    calculator: Any,
    settings: RelaxSettings,
    *,
    n_clean_substrate: int | None = None,
    adsorbate_groups: Sequence[Sequence[int]] | None = None,
) -> tuple[Atoms, dict[str, Any]]:
    """Relax one structure and classify the result.

    Args:
        atoms: The placed structure, substrate atoms first. Not modified.
        n_substrate: Number of substrate atoms.
        calculator: An ASE calculator.
        settings: The relaxation settings.
        n_clean_substrate: Optional clean-substrate atom count for
            co-adsorption labeling (defaults to ``n_substrate``).
        adsorbate_groups: Optional explicit co-adsorbate index groups for
            per-molecule rigid LJ prerelaxation and co-adsorption labeling.

    Returns:
        tuple[Atoms, dict[str, Any]]: The relaxed structure (no calculator
        attached) and its record.
    """
    work = atoms.copy()
    work.info = {}
    eff_clean = (
        int(n_substrate)
        if n_clean_substrate is None
        else int(n_clean_substrate)
    )
    eff_groups = coerce_adsorbate_groups(
        adsorbate_groups
        if adsorbate_groups is not None
        else atoms.info.get("adsorbate_groups")
    )
    prerelax = (
        lj_prerelax(
            work,
            n_substrate,
            settings,
            adsorbate_groups=eff_groups,
        )
        if settings.lj_prerelax
        else {}
    )
    fixed = fixed_substrate_indices(work, n_substrate, settings)
    work.constraints = [FixAtoms(indices=fixed)] if len(fixed) else []
    record = {
        **prerelax,
        **_minimize(work, calculator, settings, n_substrate=int(n_substrate)),
    }
    record["n_fixed"] = int(len(fixed))
    record.update(
        label_structure(
            atoms,
            work,
            int(n_substrate),
            settings.thresholds,
            n_clean_substrate=eff_clean,
            adsorbate_groups=eff_groups,
        )
    )
    work.calc = None
    work.constraints = []
    return work, record


def read_frames(paths: Iterable[str | Path]) -> list[Atoms]:
    """Read every frame of the given extended-XYZ files.

    Args:
        paths: The input files, in order.

    Returns:
        list[Atoms]: The frames with ``info["source"]`` and ``info["frame"]``.

    Raises:
        FileNotFoundError: If a file does not exist.
        ValueError: If no frame was read.
    """
    frames: list[Atoms] = []
    for path in paths:
        source = Path(path).expanduser()
        if not source.exists():
            raise FileNotFoundError(f"No such input file: {source}")
        loaded = read(str(source), index=":")
        items_list = [loaded] if isinstance(loaded, Atoms) else list(loaded)
        for atoms in items_list:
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
    return to_jsonable(value)


def _set_threads(threads: int) -> None:
    """Limit the BLAS and Torch threads of this process."""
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
        raw_clean = atoms.info.get("n_clean_substrate")
        n_clean = (
            int(raw_clean)
            if isinstance(raw_clean, (int, np.integer))
            and 0 < int(raw_clean) <= int(n_substrate)
            else None
        )
        groups = coerce_adsorbate_groups(atoms.info.get("adsorbate_groups"))
        relaxed, record = relax_structure(
            atoms,
            n_substrate,
            calculator,
            settings,
            n_clean_substrate=n_clean,
            adsorbate_groups=groups,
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
    if (
        "adsorbate_groups" in info
        and info["adsorbate_groups"] is not None
    ):
        info["adsorbate_groups"] = encode_adsorbate_groups(
            info["adsorbate_groups"]
        )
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


def _relax_joblib_item(
    item: tuple[int, Atoms, int],
    settings: RelaxSettings,
) -> tuple[Atoms, dict[str, Any]]:
    """Picklable top-level frame relaxer for ``iter_ordered_joblib``."""
    _, atoms, size = item
    return _relax_frame(atoms, size, settings, 0)


def _relax_ref_joblib_item(
    item: tuple[Any, str, Atoms],
    settings: RelaxSettings,
) -> tuple[Any, float]:
    """Picklable top-level reference relaxer for ``iter_ordered_joblib``."""
    key, kind, atoms = item
    return key, _relax_reference_job(kind, atoms, settings, 0)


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
        # Isolated gas-phase reference must never see periodic self-images
        # from a small substrate supercell; use Prim MST for chains > L/2.
        if len(work) > 1 and is_periodic(work.cell.array, work.pbc):
            work.positions = unwrap_mst(
                work.positions, work.cell.array, work.pbc
            )
        work.pbc = False
        work.set_cell(np.zeros((3, 3), dtype=float))
        work.constraints = []
    return float(_minimize(work, calculator, settings)["energy"])


class _RelaxActor:
    """One relaxation worker with a private calculator."""

    def __init__(self, settings: RelaxSettings, threads: int = 0) -> None:
        """Store the settings and limit the threads of the process."""
        _set_threads(int(threads))
        self._settings = settings

    def relax(
        self,
        atoms: Atoms,
        n_substrate: int,
    ) -> tuple[Atoms, dict[str, Any]]:
        """Relax one frame."""
        return _relax_frame(atoms, int(n_substrate), self._settings, 0)

    def relax_indexed(
        self,
        index: int,
        atoms: Atoms,
        n_substrate: int,
    ) -> tuple[int, Atoms, dict[str, Any]]:
        """Relax one frame and return it with its position in the input."""
        relaxed, record = self.relax(atoms, n_substrate)
        return int(index), relaxed, record

    def relax_reference(
        self,
        ordinal: int,
        key: Any,
        kind: str,
        atoms: Atoms,
    ) -> tuple[int, Any, float]:
        """Relax one isolated reference fragment inside the worker."""
        return (
            int(ordinal),
            key,
            _relax_reference_job(kind, atoms, self._settings, 0),
        )


class _RelaxWorkerFactory:
    """Picklable factory creating persistent :class:`_RelaxActor` workers."""

    def __init__(self, settings: RelaxSettings, threads: int) -> None:
        """Store relaxation settings and thread budget."""
        self._settings = settings
        self._threads = int(threads)

    def __call__(self, slot: int) -> _RelaxActor:
        """Instantiate one persistent relaxation worker for ``slot``."""
        del slot
        return _RelaxActor(self._settings, threads=self._threads)


def _ray_available() -> bool:
    """Return whether the optional Ray dependency can be imported."""
    return ray_available()


def _resolve_engine(requested: str, workers: int) -> str:
    """Resolve the parallel engine of a run."""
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
    """Yield relaxed frames from joblib workers in input order."""
    if not items:
        return
    indexed = [(idx, atoms, size) for idx, (atoms, size) in enumerate(items)]
    worker_fn = functools.partial(_relax_joblib_item, settings=settings)
    yield from aff_parallel.iter_ordered_joblib(
        worker_fn,
        indexed,
        workers=int(workers),
        worker_threads=max(1, int(threads)),
        pre_dispatch=2 * max(1, int(workers)),
        batch_size=1,
        buffer_limit=max(512, _REORDER_FACTOR * max(1, int(workers))),
    )


def _stream_relax_pool(
    pool: Any,
    items: Sequence[tuple[Atoms, int]],
    cpus: int,
    gpus: float,
    info: dict[str, Any],
    *,
    reference_jobs: Sequence[tuple[Any, str, Atoms]] = (),
    reference_results: dict[Any, float] | None = None,
) -> Iterator[tuple[Atoms, dict[str, Any]]]:
    """Run reference jobs and frames on an open ``WorkerPoolProtocol``."""
    count = max(1, int(pool.size))
    info.update(
        {
            "n_actors": count,
            "cpus_per_actor": cpus,
            "gpus_per_actor": gpus if gpus > 0.0 else None,
        }
    )
    window = max(1, _INFLIGHT_FACTOR * count)
    buffer_limit = max(512, _REORDER_FACTOR * count)
    if reference_jobs and reference_results is not None:
        ref_items = [
            (ordinal, key, kind, atoms)
            for ordinal, (key, kind, atoms) in enumerate(reference_jobs)
        ]
        for _, key, energy in aff_parallel.iter_ordered_pool(
            pool,
            "relax_reference",
            ref_items,
            args_fn=lambda row: row,
            inflight_limit=window,
            buffer_limit=buffer_limit,
        ):
            reference_results[key] = float(energy)
    frame_items = [
        (idx, atoms, size) for idx, (atoms, size) in enumerate(items)
    ]
    for _, relaxed, record in aff_parallel.iter_ordered_pool(
        pool,
        "relax_indexed",
        frame_items,
        args_fn=lambda row: row,
        inflight_limit=window,
        buffer_limit=buffer_limit,
    ):
        yield relaxed, record


def _iter_worker_pool(
    engine: str,
    items: Sequence[tuple[Atoms, int]],
    settings: RelaxSettings,
    workers: int,
    cpus_per_worker: int,
    info: dict[str, Any],
    *,
    gpus_per_worker: float = 0.0,
    address: str | None = None,
    scheduler_file: str | None = None,
    interface: str | None = None,
    reference_jobs: Sequence[tuple[Any, str, Atoms]] = (),
    reference_results: dict[Any, float] | None = None,
) -> Iterator[tuple[Atoms, dict[str, Any]]]:
    """Yield relaxed frames from a persistent ``arrayff`` worker pool.

    Supports ``"multiprocessing"``, ``"ray"``, ``"dask"`` (with
    ``use_actors=True``), and ``"dask-mpi"`` on one unified pool contract.
    """
    cpus = max(1, int(cpus_per_worker))
    gpus = max(0.0, float(gpus_per_worker))
    factory = _RelaxWorkerFactory(settings, cpus)
    pool_kw: dict[str, Any] = {"worker_threads": cpus}
    if engine == "ray":
        pool_kw["cpus_per_worker"] = cpus
        if gpus > 0.0:
            pool_kw["gpus_per_worker"] = gpus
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

    n_frames = len(items) if items else max(1, len(reference_jobs))
    req_size = (
        None
        if (engine == "dask-mpi" and workers <= 1)
        else max(1, min(int(workers), n_frames))
    )
    with aff_parallel.get_worker_pool(
        factory,
        backend=engine,
        size=req_size,
        **pool_kw,
    ) as pool:
        yield from _stream_relax_pool(
            pool,
            items,
            cpus,
            gpus,
            info,
            reference_jobs=reference_jobs,
            reference_results=reference_results,
        )


def _iter_mpi(
    items: Sequence[tuple[Atoms, int]],
    settings: RelaxSettings,
    workers: int,
    cpus_per_worker: int,
    info: dict[str, Any],
    *,
    reference_jobs: Sequence[tuple[Any, str, Atoms]] = (),
    reference_results: dict[Any, float] | None = None,
) -> Iterator[tuple[Atoms, dict[str, Any]]]:
    """Yield relaxed frames from ``MPIWorkerPoolSession`` in frame order."""
    cpus = max(1, int(cpus_per_worker))
    factory = _RelaxWorkerFactory(settings, cpus)
    with aff_parallel.MPIWorkerPoolSession(
        factory,
        size=workers if workers > 1 else None,
        worker_threads=cpus,
    ) as pool:
        if pool is None:
            return
        yield from _stream_relax_pool(
            pool,
            items,
            cpus,
            0.0,
            info,
            reference_jobs=reference_jobs,
            reference_results=reference_results,
        )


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
        raw_clean = atoms.info.get("n_clean_substrate")
        clean_size = (
            int(raw_clean)
            if isinstance(raw_clean, (int, np.integer))
            and not isinstance(raw_clean, bool)
            and 0 < int(raw_clean) <= size
            else size
        )
        substrate = atoms[:clean_size].copy()
        sub_key = _fragment_key(substrate)
        if sub_key not in substrates:
            substrates[sub_key] = substrate
        groups = coerce_adsorbate_groups(atoms.info.get("adsorbate_groups"))
        non_empty = [grp for grp in groups if len(grp) > 0] if groups else []
        if len(non_empty) >= 2:
            for grp in non_empty:
                mol_g = atoms[list(grp)].copy()
                conf_key = (
                    mol_g.get_chemical_formula(),
                    f"frag-{_fragment_key(mol_g)[:8]}",
                )
                if conf_key not in conformers:
                    conformers[conf_key] = mol_g
        else:
            molecule = atoms[size:].copy()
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
    """Relax the clean substrate and isolated adsorbate conformers."""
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
    """Relax reference fragments with ``iter_ordered_joblib``."""
    if not jobs:
        return {}
    worker_fn = functools.partial(_relax_ref_joblib_item, settings=settings)
    out: dict[Any, float] = {}
    for key, energy in aff_parallel.iter_ordered_joblib(
        worker_fn,
        jobs,
        workers=int(workers),
        worker_threads=max(1, int(threads)),
        batch_size=1,
    ):
        out[key] = float(energy)
    return out


def _done_frames(path: Path) -> set[int]:
    """Return completed frame numbers in ``relax.jsonl``, healing torn tail."""
    done: set[int] = set()
    if not path.exists():
        return done
    raw_lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    valid_lines: list[str] = []
    truncated = False
    for idx, raw in enumerate(raw_lines):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            rec = json.loads(stripped)
            done.add(int(rec["frame"]))
            if not raw.endswith("\n"):
                truncated = True
            valid_lines.append(raw if raw.endswith("\n") else raw + "\n")
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            if idx == len(raw_lines) - 1:
                truncated = True
                break
            raise
    if truncated:
        tmp = path.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(valid_lines), encoding="utf-8")
        os.replace(tmp, path)
    return done


def _read_extxyz_recoverable(path: Path) -> tuple[list[Atoms], bool]:
    """Read valid extxyz frames up to a crash-truncated trailing frame."""
    try:
        loaded = read(str(path), index=":")
        return (
            [loaded] if isinstance(loaded, Atoms) else list(loaded)
        ), False
    except Exception:  # noqa: BLE001 - inspect whether corruption is at tail
        pass
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines(
        keepends=True
    )
    recovered: list[Atoms] = []
    cursor = 0
    total = len(lines)
    corrupt_tail = False
    while cursor < total:
        while cursor < total and not lines[cursor].strip():
            cursor += 1
        if cursor >= total:
            break
        try:
            n_atoms = int(lines[cursor].strip())
        except ValueError as err:
            has_later_frame = any(
                lines[k].strip().isdigit() for k in range(cursor + 1, total)
            )
            if has_later_frame:
                raise ValueError(
                    f"Corrupt extxyz frame at line {cursor + 1} before end "
                    f"of file in {path}."
                ) from err
            corrupt_tail = True
            break
        block_end = cursor + 2 + n_atoms
        if n_atoms < 1 or block_end > total:
            if n_atoms < 1 and any(
                line.strip() for line in lines[cursor + 1 :]
            ):
                raise ValueError(
                    f"Corrupt extxyz atom count at line {cursor + 1} before "
                    f"end of file in {path}."
                )
            corrupt_tail = True
            break
        block_text = "".join(lines[cursor:block_end])
        try:
            frame = read(io.StringIO(block_text), format="extxyz")
        except Exception as err:  # noqa: BLE001 - fail if before EOF
            if any(line.strip() for line in lines[block_end:]):
                raise ValueError(
                    f"Corrupt extxyz frame at line {cursor + 1} before end "
                    f"of file in {path}: {err}"
                ) from err
            corrupt_tail = True
            break
        if isinstance(frame, Atoms):
            recovered.append(frame)
        cursor = block_end
    return recovered, corrupt_tail


def _reconcile_resume_xyz(
    structures_path: Path,
    done: set[int],
) -> None:
    """Deduplicate and salvage ``relaxed.xyz`` on resume after a crash."""
    if not structures_path.exists() or structures_path.stat().st_size == 0:
        return
    existing, was_corrupt = _read_extxyz_recoverable(structures_path)
    seen: set[int] = set()
    clean: list[Atoms] = []
    needs_rewrite = was_corrupt
    for frame in existing:
        f_id = frame.info.get("frame")
        if f_id is None:
            clean.append(frame)
            continue
        fid = int(f_id)
        if fid not in done or fid in seen:
            needs_rewrite = True
            continue
        seen.add(fid)
        clean.append(frame)
    if needs_rewrite:
        tmp = structures_path.with_suffix(".xyz.tmp")
        if clean:
            write(str(tmp), clean, format="extxyz")
        else:
            tmp.write_text("", encoding="utf-8")
        os.replace(tmp, structures_path)


def _mpi_bcast_work_flag(local_flag: bool) -> bool:
    """Broadcast whether MPI ranks have pending frames or references."""
    try:
        from mpi4py import MPI  # type: ignore[import-not-found] # noqa: PLC0415

        comm = MPI.COMM_WORLD
        if int(comm.Get_size()) > 1:
            return bool(comm.bcast(bool(local_flag), root=0))
    except Exception:  # noqa: BLE001 - single-rank or unit test without MPI
        pass
    return bool(local_flag)


def _load_seed_positions(seed_from: str | Path) -> dict[int, np.ndarray]:
    """Load previously relaxed positions indexed by frame number."""
    source = Path(seed_from).expanduser()
    if source.is_dir():
        source = source / "relaxed.xyz"
    if not source.exists():
        raise FileNotFoundError(f"Seed structures not found at {source}")
    loaded = read(str(source), index=":")
    frames = [loaded] if isinstance(loaded, Atoms) else list(loaded)
    seeded: dict[int, np.ndarray] = {}
    for pos_idx, frame in enumerate(frames):
        fid = int(frame.info.get("frame", pos_idx))
        seeded[fid] = np.asarray(frame.positions, dtype=float).copy()
    return seeded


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
    cluster_address: str | None = None,
    scheduler_file: str | None = None,
    interface: str | None = None,
    resume: bool = True,
    n_substrate: int | None = None,
    reference: bool = False,
    flush_every: int = 16,
    seed_from: str | Path | None = None,
) -> dict[str, Any]:
    """Relax the frames of the input files and write the results.

    Args:
        inputs: Extended-XYZ files of placed structures.
        out: Output directory.
        settings: The relaxation settings.
        start: First frame (zero-based, inclusive); the beginning when
            ``None``.
        stop: Last frame (exclusive); the end when ``None``.
        n_jobs: Number of workers or actors; ``1`` stays in-process unless
            a distributed engine is selected.
        threads_per_worker: Torch/BLAS threads per worker.
        engine: Parallel engine name (see :data:`ENGINES`).
        cpus_per_actor: CPUs reserved by each persistent worker.
        gpus_per_actor: GPUs reserved by each Ray actor (default ``0``).
        ray_address: Address of a running Ray cluster.
        cluster_address: Generic cluster address for Ray or Dask.
        scheduler_file: Path to a Dask scheduler JSON file.
        interface: Network interface name for Dask or ``dask-mpi``.
        resume: Skip frames already recorded in ``relax.jsonl``.
        n_substrate: Substrate size, when the frames do not carry it.
        reference: Also relax the clean substrate and isolated adsorbate.
        flush_every: Flush ``relax.jsonl`` and ``relaxed.xyz`` every N frames
            (default ``16``; always flushed at completion).
        seed_from: Optional path to a prior ``relaxed.xyz`` or run directory
            whose relaxed coordinates initialize matching frames.

    Returns:
        dict[str, Any]: The run summary, also written to
        ``relax_summary.json``.
    """
    settings = RelaxSettings() if settings is None else settings
    if int(flush_every) < 1:
        raise ValueError(f"flush_every must be positive, got {flush_every}.")
    workers = (
        max(1, int(detect_available_cpus()))
        if int(n_jobs) < 0
        else max(int(n_jobs), 1)
    )
    resolved = _resolve_engine(engine, workers)
    threads = int(threads_per_worker) or (1 if resolved != "serial" else 0)
    cpus = int(cpus_per_actor) if cpus_per_actor else max(threads, 1)
    if resolved == "dask-mpi":
        aff_parallel.bootstrap_dask_mpi(
            worker_threads=cpus,
            interface=interface,
        )

    inputs = [Path(path) for path in inputs]
    frames = read_frames(inputs)

    first = 0 if start is None else int(start)
    last = len(frames) if stop is None else int(stop)
    if not 0 <= first < last <= len(frames):
        raise ValueError(
            f"Invalid frame interval [{first}, {last}) for {len(frames)} "
            "frames."
        )
    # Build clean reference fragments BEFORE seed_from mutates frame coords.
    reference_plan: (
        tuple[dict[str, Atoms], dict[tuple[str, str], Atoms]] | None
    ) = None
    if reference:
        reference_plan = _reference_plan(
            [frames[index] for index in range(first, last)],
            n_substrate,
        )
    if seed_from is not None:
        seeded = _load_seed_positions(seed_from)
        for idx, frame in enumerate(frames):
            pos = seeded.get(idx)
            if pos is not None and pos.shape == frame.positions.shape:
                frame.set_positions(pos)

    gpus = float(gpus_per_actor)
    if not np.isfinite(gpus) or gpus < 0.0:
        raise ValueError(f"gpus_per_actor must be non-negative, got {gpus}.")
    out_dir = Path(out).expanduser()
    records_path = out_dir / "relax.jsonl"
    structures_path = out_dir / "relaxed.xyz"
    is_writer = (
        bool(aff_parallel.is_mpi_driver()) if resolved == "mpi" else True
    )
    if is_writer:
        out_dir.mkdir(parents=True, exist_ok=True)
        if not resume:
            records_path.unlink(missing_ok=True)
            structures_path.unlink(missing_ok=True)
    done = _done_frames(records_path) if is_writer else set()
    if is_writer and resume and done:
        _reconcile_resume_xyz(structures_path, done)
    todo = [index for index in range(first, last) if index not in done]
    sizes = {index: _n_substrate(frames[index], n_substrate) for index in todo}

    reference_jobs: list[tuple[Any, str, Atoms]] = []
    pool_reference_results: dict[Any, float] = {}
    if reference and reference_plan is not None:
        sub_atoms, conf_atoms = reference_plan
        if resolved == "serial":
            _set_threads(threads)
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
    eff_address = (
        cluster_address if cluster_address is not None else ray_address
    )
    pooled_engines = ("ray", "multiprocessing", "dask", "dask-mpi", "mpi")
    if resolved in ("ray", "multiprocessing", "dask", "dask-mpi") and (
        items or reference_jobs
    ):
        eff_pool_workers = (
            0 if (n_jobs < 0 and resolved == "dask-mpi") else workers
        )
        results: Iterable[tuple[Atoms, dict[str, Any]]] = _iter_worker_pool(
            resolved,
            items,
            settings,
            eff_pool_workers,
            cpus,
            pool_info,
            gpus_per_worker=gpus,
            address=eff_address,
            scheduler_file=scheduler_file,
            interface=interface,
            reference_jobs=reference_jobs,
            reference_results=pool_reference_results,
        )
    elif resolved == "mpi":
        has_work = _mpi_bcast_work_flag(bool(items or reference_jobs))
        if has_work:
            eff_mpi_workers = 0 if n_jobs < 0 else workers
            results = _iter_mpi(
                items,
                settings,
                eff_mpi_workers,
                cpus,
                pool_info,
                reference_jobs=reference_jobs,
                reference_results=pool_reference_results,
            )
        else:
            results = ()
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
    if resolved == "mpi" and not is_writer:
        for _ in results:
            pass
        return {
            "inputs": [str(path) for path in inputs],
            "n_frames": len(frames),
            "start": first,
            "stop": last,
            "n_relaxed": 0,
            "n_skipped": 0,
            "labels": {},
            "n_unconverged": 0,
            "seconds": time.perf_counter() - started,
            "n_jobs": workers,
            "engine": resolved,
            "n_actors": 0,
            "cpus_per_actor": pool_info["cpus_per_actor"],
            "gpus_per_actor": pool_info["gpus_per_actor"],
            "settings": settings.signature(),
            "records": str(records_path),
            "structures": str(structures_path),
        }
    flush_step = max(1, int(flush_every))
    with (
        records_path.open("a", encoding="utf-8") as stream,
        structures_path.open("a", encoding="utf-8") as xyz_stream,
    ):
        written = 0
        for relaxed, record in results:
            stream.write(json.dumps(_jsonable(record)) + "\n")
            write(xyz_stream, relaxed, format="extxyz", append=True)
            written += 1
            if written % flush_step == 0:
                stream.flush()
                xyz_stream.flush()
            counts[record["label"]] = counts.get(record["label"], 0) + 1
            n_unconverged += int(not record["converged"])
        stream.flush()
        xyz_stream.flush()
    if (
        reference
        and resolved in pooled_engines
        and reference_plan is not None
        and pool_reference_results
    ):
        references = _resolve_references(
            pool_reference_results, reference_plan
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
