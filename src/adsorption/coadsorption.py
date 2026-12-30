"""Sequential finite-coverage and co-adsorption configuration runner.

Builds multi-adsorbate coverages step by step on a clean substrate:

1. Enumerate symmetry-broken vacant sites on each parent configuration using
   :class:`~adsorption.geometry.GraphAtomsSites` with exact BLISS orbit
   reduction (``exclude_adsorbate_atoms=True, respect_tags=True``).
2. Place the next adsorbate species with the three-role
   :class:`~adsorption.generate.AdsorptionConfigurationGenerator`
   (preserving ``n_clean_substrate`` and ``adsorbate_groups``).
3. Screen candidates through the zero-Atoms batch
   :class:`~adsorption.filters.GeometryFilter`, optional
   :class:`~adsorption.filters.AdsorbateStrainFilter`, and exchange-symmetric
   deduplication (:class:`~adsorption.dedup.TrialDeduplicator` /
   :class:`~adsorption.dedup.BasinDeduplicator`).
4. Relax surviving placements with the configured calculator, classify them
   with two-level motif + basin clustering
   (``distinguish_inter_adsorbate_hbond=True``), prune to the top ``beam_width``
   parents within ``energy_window``, and compute Boltzmann thermodynamics.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Literal

import arrayff.parallel as aff_parallel
import numpy as np
from ase import Atoms

from adsorption._bliss import supports_local_key_option
from adsorption._engines import detect_available_cpus
from adsorption._json import encode_adsorbate_groups
from adsorption.analysis.basins import classify_motifs_and_basins
from adsorption.analysis.ensemble import (
    BoltzmannEnsembleResult,
    boltzmann_ensemble,
)
from adsorption.base import FilterStage
from adsorption.base.pipeline import AdsorptionConfigurationPipeline
from adsorption.dedup import BasinDeduplicator, TrialDeduplicator
from adsorption.filters.geometry import GeometryFilter
from adsorption.filters.strain import AdsorbateStrainFilter
from adsorption.generate.adsorbate import AdsorbateSource, SingleAdsorbate
from adsorption.generate.generator import AdsorptionConfigurationGenerator
from adsorption.generate.sampling import Sampling
from adsorption.geometry.mic import displacements_mic, is_periodic
from adsorption.geometry.site_sources import (
    GraphAtomsSites,
    SiteSelection,
    WardSiteSelection,
)
from adsorption.relax.calculators import build_calculator
from adsorption.relax.relax import ENGINES, RelaxSettings, relax_structure

__all__ = [
    "CoadsorptionCandidate",
    "CoadsorptionResult",
    "CoadsorptionStageResult",
    "SequentialAdsorptionRunner",
]

_LOG = logging.getLogger(__name__)


class _CoadsRelaxWorker:
    """Persistent worker holding one calculator across stage relaxations."""

    def __init__(
        self,
        settings: RelaxSettings,
        n_clean_substrate: int,
    ) -> None:
        self._settings = settings
        self._n_clean = int(n_clean_substrate)
        self._calc: Any = None

    def relax_one(
        self,
        atoms: Atoms,
        groups: tuple[tuple[int, ...], ...],
    ) -> tuple[Atoms, dict[str, Any]]:
        """Relax one candidate structure with the worker's calculator."""
        if self._calc is None:
            self._calc = build_calculator(
                self._settings.calculator,
                self._settings.calculator_options,
            )
        return relax_structure(
            atoms,
            self._n_clean,
            self._calc,
            self._settings,
            n_clean_substrate=self._n_clean,
            adsorbate_groups=groups,
        )


class _CoadsRelaxFactory:
    """Picklable factory creating :class:`_CoadsRelaxWorker` instances."""

    def __init__(
        self,
        settings: RelaxSettings,
        n_clean_substrate: int,
    ) -> None:
        self._settings = settings
        self._n_clean = int(n_clean_substrate)

    def __call__(self, slot: int) -> _CoadsRelaxWorker:
        """Instantiate one worker for ``slot``."""
        del slot
        return _CoadsRelaxWorker(self._settings, self._n_clean)


def _coads_relax_joblib(
    job: tuple[Atoms, tuple[tuple[int, ...], ...]],
    settings: RelaxSettings,
    n_clean_substrate: int,
) -> tuple[Atoms, dict[str, Any]]:
    """Top-level picklable helper for joblib candidate relaxation."""
    atoms, groups = job
    calc = build_calculator(settings.calculator, settings.calculator_options)
    return relax_structure(
        atoms,
        int(n_clean_substrate),
        calc,
        settings,
        n_clean_substrate=int(n_clean_substrate),
        adsorbate_groups=groups,
    )


@dataclass(frozen=True)
class CoadsorptionCandidate:
    """One relaxed configuration retained at a coverage stage."""

    atoms: Atoms
    energy: float
    motif_key: str
    basin_id: int
    label: str
    converged: bool
    n_clean_substrate: int
    adsorbate_groups: tuple[tuple[int, ...], ...]
    multiplicity: int = 1
    strain_energy: float | None = None


@dataclass(frozen=True)
class CoadsorptionStageResult:
    """Summary of one sequential addition stage ``k``."""

    stage: int
    n_parents: int
    n_candidates_generated: int
    n_candidates_screened: int
    n_relaxed: int
    n_unique_motifs: int
    n_unique_basins: int
    retained: tuple[CoadsorptionCandidate, ...]
    ensemble: BoltzmannEnsembleResult | None = None


@dataclass(frozen=True)
class CoadsorptionResult:
    """Full output of a multi-stage sequential co-adsorption campaign."""

    clean_substrate: Atoms
    stages: tuple[CoadsorptionStageResult, ...] = field(default_factory=tuple)

    @property
    def final_stage(self) -> CoadsorptionStageResult:
        """Return the last completed coverage stage."""
        return self.stages[-1]

    @property
    def final_structures(self) -> list[Atoms]:
        """Return the retained relaxed structures of the final stage."""
        return [cand.atoms for cand in self.stages[-1].retained]


class SequentialAdsorptionRunner:
    """Beam-pruned sequential multi-adsorbate placement and relaxation.

    Supports both homogeneous high-coverage buildup (e.g. ``[co, co, co]``)
    and heterogeneous co-adsorption (e.g. ``[hcooh, h2o]``) on periodic slabs
    or nanoparticles.
    """

    def __init__(
        self,
        clean_substrate: Atoms,
        *,
        sampling: Sampling | None = None,
        relax_settings: RelaxSettings | None = None,
        calculator: Any | None = None,
        max_ncore: int = 3,
        site_selection: SiteSelection | WardSiteSelection | None = None,
        geometry_scale: float = 1.0,
        max_strain: float | None = 1.0,
        strain_model: Literal["power_repulsion", "mie"] = "power_repulsion",
        dedup_cutoff: float = 5.0,
        beam_width: int = 8,
        energy_window: float = 0.5,
        max_relax_per_parent: int | None = 32,
        tau_f: float = 0.08,
        tau_e: float = 0.02,
        temperature: float = 300.0,
        drop_desorbed: bool = True,
        distinguish_inter_adsorbate_hbond: bool | None = None,
        pre_relax_dedup: bool = True,
        n_jobs: int = 1,
        engine: str = "auto",
    ) -> None:
        """Configure the sequential co-adsorption campaign.

        Args:
            clean_substrate: Clean bare substrate structure.
            sampling: Placement sampling protocol applied at every stage.
            relax_settings: Relaxation settings (used if ``calculator`` is
                provided or built from ``relax_settings``).
            calculator: Optional prebuilt ASE calculator (overrides
                ``relax_settings.calculator``).
            max_ncore: Largest site core size for BLISS vacant-site discovery.
            site_selection: Optional cap or Ward clustering selector on sites.
            geometry_scale: Pairwise steric floor scale for
                :class:`GeometryFilter`.
            max_strain: Optional lateral adsorbate strain ceiling in eV
                (``None`` disables :class:`AdsorbateStrainFilter`).
            strain_model: ``"power_repulsion"`` or ``"mie"``.
            dedup_cutoff: Bond-list canonical key cutoff in Angstrom.
            beam_width: Maximum distinct relaxed basins kept per stage as
                parents for the next coverage stage.
            energy_window: Energy window above the stage minimum (eV) within
                which basins are eligible for beam retention.
            max_relax_per_parent: Optional cap on screened placements relaxed
                per parent (sorted by lowest strain / best slack).
            tau_f: Intra-motif basin fingerprint tolerance in Angstrom.
            tau_e: Intra-motif basin energy tolerance in eV.
            temperature: Temperature in K for Boltzmann ensemble reporting.
            drop_desorbed: Exclude desorbed structures from retained parents.
            distinguish_inter_adsorbate_hbond: Separate inter-adsorbate from
                adsorbate-substrate hydrogen bonds in motif classification.
                Defaults to ``True`` when supported by the installed
                ``graphatoms`` version and ``False`` otherwise.
            pre_relax_dedup: Apply a ``local_bliss``
                :class:`~adsorption.dedup.BasinDeduplicator` before relaxation
                on stages ``>= 2`` to avoid relaxing duplicate local binding
                motifs. Defaults to ``True``.
            n_jobs: Worker count for parallel stage candidate relaxation
                (``1`` runs serially; ``-1`` uses all detected CPUs).
            engine: Parallel backend (``"auto"``, ``"serial"``,
                ``"multiprocessing"``, ``"joblib"``, ``"ray"``, ``"dask"``,
                ``"dask-mpi"``, or ``"mpi"``).
        """
        if not isinstance(clean_substrate, Atoms) or len(clean_substrate) == 0:
            raise ValueError("clean_substrate must be a non-empty ase.Atoms.")
        if int(beam_width) < 1:
            raise ValueError(f"beam_width must be positive, got {beam_width}.")
        if not np.isfinite(energy_window) or float(energy_window) < 0.0:
            raise ValueError("energy_window must be non-negative.")
        if int(n_jobs) == 0:
            raise ValueError("n_jobs must be non-zero.")
        if str(engine) not in ENGINES:
            raise ValueError(
                f"Unknown engine {engine!r}; expected one of {ENGINES}."
            )

        self.clean_substrate = clean_substrate.copy()
        self.clean_substrate.calc = None
        self.n_clean_substrate = len(self.clean_substrate)
        self.sampling = (
            sampling
            if sampling is not None
            else Sampling(
                n_oa=12,
                n_rot=12,
                n_d=4,
                hemisphere=True,
                include_normal=True,
            )
        )
        self.relax_settings = (
            relax_settings
            if relax_settings is not None
            else RelaxSettings(
                calculator="emt",
                fmax=0.05,
                max_steps=100,
                fix_substrate=True,
            )
        )
        self._calculator = calculator
        self.max_ncore = int(max_ncore)
        self.site_selection = (
            site_selection if site_selection is not None else SiteSelection()
        )
        self.geometry_scale = float(geometry_scale)
        self.max_strain = None if max_strain is None else float(max_strain)
        self.strain_model: Literal["power_repulsion", "mie"] = strain_model
        self.dedup_cutoff = float(dedup_cutoff)
        self.beam_width = int(beam_width)
        self.energy_window = float(energy_window)
        self.max_relax_per_parent = (
            None if max_relax_per_parent is None else int(max_relax_per_parent)
        )
        self.tau_f = float(tau_f)
        self.tau_e = float(tau_e)
        self.temperature = float(temperature)
        self.drop_desorbed = bool(drop_desorbed)
        self.pre_relax_dedup = bool(pre_relax_dedup)
        if distinguish_inter_adsorbate_hbond is None:
            self.distinguish_inter_adsorbate_hbond = supports_local_key_option(
                "distinguish_inter_adsorbate_hbond"
            )
        else:
            self.distinguish_inter_adsorbate_hbond = bool(
                distinguish_inter_adsorbate_hbond
            )
        self.n_jobs = int(n_jobs)
        self.engine = str(engine)
        self._clean_sym_ops: Any = None

    def _compute_clean_symmetry_ops(self) -> tuple[str, Any]:
        """Compute active-surface 3D rigid symmetry group ``G_top^3D``."""
        sub = self.clean_substrate
        cell = np.asarray(sub.cell.array, dtype=float)
        pbc = np.asarray(sub.pbc, dtype=bool)
        if is_periodic(cell, pbc):
            try:
                import spglib  # noqa: PLC0415

                work = sub.copy()
                if abs(float(np.linalg.det(cell))) < 1e-12:
                    from adsorption.geometry.mic import (  # noqa: PLC0415
                        _completed_cell,
                    )

                    w_cell = _completed_cell(cell, pbc)
                    work.set_cell(w_cell, scale_atoms=False)
                else:
                    w_cell = cell
                inv_cell = np.linalg.inv(w_cell)
                frac = np.asarray(work.positions, dtype=float) @ inv_cell
                spg_cell: Any = (
                    w_cell.tolist(),
                    (frac % 1.0).tolist(),
                    np.asarray(work.numbers, dtype=int).tolist(),
                )
                sym = spglib.get_symmetry(spg_cell, symprec=1e-2)
                if sym is not None:
                    rots = np.asarray(sym["rotations"], dtype=float)
                    trans = np.asarray(sym["translations"], dtype=float)
                    keep_ops: list[tuple[np.ndarray, np.ndarray]] = []
                    col2 = inv_cell[:, 2]
                    h2 = 1.0 / max(float(np.linalg.norm(col2)), 1e-12)
                    f2_mod = np.sort(frac[:, 2] % 1.0)
                    gaps = np.empty(len(f2_mod), dtype=float)
                    if len(f2_mod) > 1:
                        gaps[:-1] = np.diff(f2_mod)
                    gaps[-1] = 1.0 - float(f2_mod[-1]) + float(f2_mod[0])
                    best_i = int(np.argmax(gaps))
                    gap_ang = float(gaps[best_i]) * h2
                    is_slab_z = (not bool(pbc[2])) or (
                        bool(pbc[0]) and bool(pbc[1]) and gap_ang > 4.0
                    )
                    if is_slab_z:
                        # Keep only operations preserving the active top face.
                        vac_mid = (
                            float(f2_mod[best_i]) + 0.5 * float(gaps[best_i])
                        ) % 1.0
                        f2_cont = ((frac[:, 2] - vac_mid) % 1.0) + vac_mid - 1.0
                        prelim_top = (
                            float(np.max(f2_cont)) - f2_cont
                        ) * h2 <= 0.5
                        k_ref = int(
                            np.round(
                                np.mean(
                                    frac[prelim_top, 2] - f2_cont[prelim_top]
                                )
                            )
                        )
                        f2_unwrapped = f2_cont + k_ref
                        f2_top = float(np.max(f2_unwrapped))
                        top_mask = (f2_top - f2_unwrapped) * h2 <= 0.5
                        top_frac = frac[top_mask].copy()
                        top_frac[:, 2] = f2_unwrapped[top_mask]
                        for rot, tr in zip(rots, trans, strict=True):
                            if float(rot[2, 2]) < 0.5:
                                continue
                            mapped_f = top_frac @ rot.T + tr[None, :]
                            df2 = mapped_f[:, 2] - f2_top
                            k_shift = float(np.round(np.mean(df2)))
                            if float(np.max(np.abs(df2 - k_shift))) * h2 < 0.45:
                                tr_adj = tr.copy()
                                tr_adj[2] -= k_shift
                                keep_ops.append((rot, tr_adj))
                        match_pbc = np.array(
                            [bool(pbc[0]), bool(pbc[1]), False], dtype=bool
                        )
                    else:
                        keep_ops = list(zip(rots, trans, strict=True))
                        match_pbc = pbc
                    if keep_ops:
                        return (
                            "periodic",
                            (w_cell, inv_cell, match_pbc, keep_ops),
                        )
            except (
                ImportError,
                RuntimeError,
                ValueError,
                TypeError,
            ) as err:
                _LOG.warning(
                    "Periodic symmetry detection failed (%s); falling "
                    "back to orbit multiplicity 1.",
                    err,
                )
            return "identity", None

        # Non-periodic substrate: 3D point group about center of mass.
        try:
            from pymatgen.core import Molecule  # noqa: PLC0415
            from pymatgen.symmetry.analyzer import (  # noqa: PLC0415
                PointGroupAnalyzer,
            )

            com = np.asarray(sub.get_center_of_mass(), dtype=float)
            mol = Molecule(
                list(sub.get_chemical_symbols()),
                np.asarray(sub.positions, dtype=float) - com[None, :],
            )
            pga = PointGroupAnalyzer(mol, tolerance=0.2)
            ops = [
                np.asarray(op.rotation_matrix, dtype=float)
                for op in pga.get_symmetry_operations()
            ]
            if ops:
                return "point", (com, ops)
        except (
            ImportError,
            RuntimeError,
            ValueError,
            TypeError,
        ) as err:
            _LOG.warning(
                "Point-group symmetry detection failed (%s); falling "
                "back to orbit multiplicity 1.",
                err,
            )
        return "identity", None

    def _exact_orbit_multiplicity(
        self,
        atoms: Atoms,
        *,
        tol: float = 0.25,
    ) -> int:
        """Return exact 3D rigid orbit size ``|G_top^3D| / |Stab(C)|``."""
        if self._clean_sym_ops is None:
            self._clean_sym_ops = self._compute_clean_symmetry_ops()
        kind, payload = self._clean_sym_ops
        if kind == "identity" or payload is None:
            return 1
        ads_pos = np.asarray(
            atoms.positions[self.n_clean_substrate :], dtype=float
        )
        ads_nums = np.asarray(
            atoms.numbers[self.n_clean_substrate :], dtype=int
        )
        if len(ads_pos) == 0:
            return 1
        # Subtract rigid substrate drift (e.g. from unfixed relaxation) so
        # adsorbate positions stay registered to the clean-slab symmetry frame.
        sub_now = np.asarray(
            atoms.positions[: self.n_clean_substrate], dtype=float
        )
        sub_ref = np.asarray(self.clean_substrate.positions, dtype=float)
        if sub_now.shape == sub_ref.shape and len(sub_ref) > 0:
            delta_sub = sub_now - sub_ref
            cell_raw = np.asarray(self.clean_substrate.cell.array, dtype=float)
            pbc_raw = np.asarray(self.clean_substrate.pbc, dtype=bool)
            if is_periodic(cell_raw, pbc_raw):
                delta_sub = displacements_mic(delta_sub, cell_raw, pbc_raw)
            ads_pos = ads_pos - delta_sub.mean(axis=0)[None, :]
        from scipy.optimize import linear_sum_assignment  # noqa: PLC0415

        elem_groups = {
            int(z): np.flatnonzero(ads_nums == z)
            for z in np.unique(ads_nums).tolist()
        }

        def _matches(
            mapped: np.ndarray,
            cell: np.ndarray | None,
            pbc: np.ndarray | None,
        ) -> bool:
            for idx in elem_groups.values():
                p_ref = ads_pos[idx]
                p_map = mapped[idx]
                diff = p_ref[:, None, :] - p_map[None, :, :]
                if cell is not None and pbc is not None:
                    diff = displacements_mic(diff, cell, pbc)
                dmat = np.linalg.norm(diff, axis=-1)
                if len(idx) == 1:
                    if float(dmat[0, 0]) > tol:
                        return False
                    continue
                if float(np.max(np.min(dmat, axis=1))) > tol:
                    return False
                row_i, col_i = linear_sum_assignment(dmat)
                if float(np.max(dmat[row_i, col_i])) > tol:
                    return False
            return True

        stab = 0
        if kind == "periodic":
            w_cell, inv_cell, pbc, ops = payload
            n_ops = len(ops)
            ads_frac = ads_pos @ inv_cell
            for rot, tr in ops:
                mapped_pos = (ads_frac @ rot.T + tr[None, :]) @ w_cell
                if _matches(mapped_pos, w_cell, pbc):
                    stab += 1
        else:
            com, ops = payload
            n_ops = len(ops)
            rel = ads_pos - com[None, :]
            for rot in ops:
                mapped_pos = rel @ rot.T + com[None, :]
                if _matches(mapped_pos, None, None):
                    stab += 1

        stab = max(1, stab)
        if n_ops % stab == 0:
            return int(n_ops // stab)
        _LOG.warning(
            "Stabilizer count %d does not divide symmetry order %d; "
            "returning orbit multiplicity 1 instead of snapping.",
            stab,
            n_ops,
        )
        return 1

    def _get_calculator(self) -> Any:
        if self._calculator is not None:
            return self._calculator
        return build_calculator(
            self.relax_settings.calculator,
            self.relax_settings.calculator_options,
        )

    def _effective_workers(self) -> int:
        if self.n_jobs < 0:
            return max(1, int(detect_available_cpus()) + 1 + self.n_jobs)
        return max(1, self.n_jobs)

    def _relax_batch(
        self,
        jobs: list[tuple[Atoms, tuple[tuple[int, ...], ...]]],
        serial_calc: Any | None,
        *,
        mpi_pool: Any | None = None,
    ) -> tuple[list[tuple[Atoms, dict[str, Any]]], Any | None]:
        """Relax a stage's candidate batch serially or across workers."""
        if not jobs:
            return [], serial_calc
        if mpi_pool is not None:
            out = list(
                aff_parallel.iter_ordered_pool(
                    mpi_pool,
                    "relax_one",
                    jobs,
                    args_fn=lambda item: (item[0], item[1]),
                )
            )
            return out, serial_calc
        workers = self._effective_workers()
        use_parallel = (
            self._calculator is None
            and self.engine != "serial"
            and workers > 1
            and len(jobs) > 1
        )
        if not use_parallel:
            if serial_calc is None:
                serial_calc = self._get_calculator()
            out = [
                relax_structure(
                    atoms,
                    self.n_clean_substrate,
                    serial_calc,
                    self.relax_settings,
                    n_clean_substrate=self.n_clean_substrate,
                    adsorbate_groups=groups,
                )
                for atoms, groups in jobs
            ]
            return out, serial_calc

        backend = (
            "multiprocessing" if self.engine == "auto" else self.engine
        )
        n_proc = min(workers, len(jobs))
        if backend in ("multiprocessing", "ray", "dask", "dask-mpi"):
            factory = _CoadsRelaxFactory(
                self.relax_settings, self.n_clean_substrate
            )
            pool_kw: dict[str, Any] = {"worker_threads": 1}
            if backend in ("dask", "dask-mpi"):
                pool_kw["use_actors"] = True
            with aff_parallel.get_worker_pool(
                factory,
                backend=backend,
                size=n_proc,
                **pool_kw,
            ) as pool:
                out = list(
                    aff_parallel.iter_ordered_pool(
                        pool,
                        "relax_one",
                        jobs,
                        args_fn=lambda item: (item[0], item[1]),
                    )
                )
            return out, serial_calc

        out = list(
            aff_parallel.parallel_map(
                partial(
                    _coads_relax_joblib,
                    settings=self.relax_settings,
                    n_clean_substrate=self.n_clean_substrate,
                ),
                jobs,
                backend=backend,
                n_jobs=n_proc,
            )
        )
        return out, serial_calc

    def _make_site_source(
        self,
        parent: Atoms,
        has_preadsorbate: bool,
    ) -> GraphAtomsSites:
        if has_preadsorbate:
            ads_flags = tuple(
                idx >= self.n_clean_substrate for idx in range(len(parent))
            )
        else:
            ads_flags = None
        return GraphAtomsSites(
            max_ncore=self.max_ncore,
            unique=True,
            selection=self.site_selection,
            reduce_method="bliss",
            exclude_adsorbate_atoms=has_preadsorbate,
            respect_tags=has_preadsorbate,
            is_adsorbate=ads_flags,
        )

    def run(
        self,
        adsorbates: Sequence[Atoms | AdsorbateSource],
    ) -> CoadsorptionResult:
        """Run sequential placement and relaxation for ``adsorbates``.

        Args:
            adsorbates: Ordered sequence of adsorbates (``ase.Atoms`` or
                :class:`AdsorbateSource`) to add one by one.

        Returns:
            CoadsorptionResult: Per-stage results and final retained structures.

        Raises:
            ValueError: If ``adsorbates`` is empty.
        """
        if not adsorbates:
            raise ValueError("adsorbates must be a non-empty sequence.")

        calc: Any | None = self._calculator
        use_mpi_session = (
            self._calculator is None
            and self.engine == "mpi"
            and self._effective_workers() > 1
        )
        session_cm = (
            aff_parallel.MPIWorkerPoolSession(
                _CoadsRelaxFactory(
                    self.relax_settings, self.n_clean_substrate
                ),
                size=self._effective_workers(),
                worker_threads=1,
            )
            if use_mpi_session
            else nullcontext(None)
        )

        # Keep one MPI session open across all stages so non-root worker ranks
        # serve tasks for the full run and exit cleanly without stage mismatch.
        with session_cm as mpi_pool:
            if use_mpi_session and mpi_pool is None:
                return CoadsorptionResult(
                    clean_substrate=self.clean_substrate.copy(),
                    stages=(),
                )
            return self._run_stages(adsorbates, calc, mpi_pool=mpi_pool)

    def _run_stages(
        self,
        adsorbates: Sequence[Atoms | AdsorbateSource],
        calc: Any | None,
        *,
        mpi_pool: Any | None = None,
    ) -> CoadsorptionResult:
        """Execute sequential coverage stages on the driver rank."""
        # Initial parent is the clean bare slab with no adsorbate groups.
        parents: list[tuple[Atoms, tuple[tuple[int, ...], ...], int]] = [
            (self.clean_substrate.copy(), (), 1)
        ]
        stages: list[CoadsorptionStageResult] = []

        for stage_idx, raw_ads in enumerate(adsorbates, start=1):
            ads_source: AdsorbateSource = (
                raw_ads
                if isinstance(raw_ads, AdsorbateSource)
                else SingleAdsorbate(raw_ads)
            )
            has_pre = stage_idx > 1
            n_generated = 0
            n_screened = 0
            relaxed_frames: list[Atoms] = []
            relaxed_energies: list[float] = []
            relaxed_labels: list[str] = []
            relaxed_conv: list[bool] = []
            relaxed_groups: list[tuple[tuple[int, ...], ...]] = []
            relaxed_strains: list[float | None] = []
            stage_jobs: list[tuple[Atoms, tuple[tuple[int, ...], ...]]] = []
            stage_strains: list[float | None] = []

            # Global exchange-symmetry trial deduplicator across all parents
            # in this stage so equivalent permutations of identical adsorbates
            # are relaxed at most once.
            stage_dedup = TrialDeduplicator(cutoff=self.dedup_cutoff)
            pre_dedup = (
                BasinDeduplicator(
                    method="local_bliss",
                    reference_substrate=self.clean_substrate,
                    distinguish_inter_adsorbate_hbond=(
                        self.distinguish_inter_adsorbate_hbond
                    ),
                    tau_f=None,
                    e_tol=0.0,
                )
                if has_pre and self.pre_relax_dedup
                else None
            )

            for parent_atoms, parent_groups, parent_mult in parents:
                site_src = self._make_site_source(parent_atoms, has_pre)
                try:
                    gen = AdsorptionConfigurationGenerator(
                        parent_atoms,
                        site_src,
                        ads_source,
                        sampling=self.sampling,
                        n_clean_substrate=self.n_clean_substrate,
                        adsorbate_groups=parent_groups,
                    )
                except ValueError:
                    continue
                n_generated += gen.n_candidates

                filters: list[FilterStage] = [
                    GeometryFilter(scale=self.geometry_scale)
                ]
                if self.max_strain is not None:
                    filters.append(
                        AdsorbateStrainFilter(
                            max_strain=self.max_strain,
                            model=self.strain_model,
                        )
                    )
                filters.append(stage_dedup)
                if pre_dedup is not None:
                    filters.append(pre_dedup)

                pipeline = AdsorptionConfigurationPipeline(gen, filters)
                survivors = list(pipeline.accepted())
                n_screened += len(survivors)

                if (
                    self.max_relax_per_parent is not None
                    and len(survivors) > self.max_relax_per_parent
                ):
                    # Ascending GeometryFilter slack prefers tight, valid
                    # surface-contact placements over detached poses (inf).
                    survivors.sort(
                        key=lambda rec: (
                            float(
                                rec.trial.meta.get("adsorbate_strain", 0.0)
                            ),
                            float(
                                rec.verdicts[0].value
                                if rec.verdicts
                                and rec.verdicts[0].value is not None
                                else float("inf")
                            ),
                        )
                    )
                    survivors = survivors[: self.max_relax_per_parent]

                for rec in survivors:
                    trial = rec.trial
                    stage_jobs.append((trial.atoms, trial.adsorbate_groups))
                    strain_v = trial.meta.get("adsorbate_strain")
                    stage_strains.append(
                        None if strain_v is None else float(strain_v)
                    )

            batch_results, calc = self._relax_batch(
                stage_jobs, calc, mpi_pool=mpi_pool
            )
            for (_, groups), (relaxed, r_info), strain_v in zip(
                stage_jobs, batch_results, stage_strains, strict=True
            ):
                lbl = str(r_info.get("label", "unknown"))
                if self.drop_desorbed and lbl == "desorbed":
                    continue
                energy = float(r_info["energy"])
                relaxed.info["n_substrate"] = self.n_clean_substrate
                relaxed.info["n_clean_substrate"] = self.n_clean_substrate
                relaxed.info["adsorbate_groups"] = encode_adsorbate_groups(
                    groups
                )
                relaxed.info["mlp_energy"] = energy
                relaxed.info["label"] = lbl
                relaxed.info["converged"] = bool(r_info["converged"])
                relaxed_frames.append(relaxed)
                relaxed_energies.append(energy)
                relaxed_labels.append(lbl)
                relaxed_conv.append(bool(r_info["converged"]))
                relaxed_groups.append(groups)
                relaxed_strains.append(strain_v)

            if not relaxed_frames:
                stages.append(
                    CoadsorptionStageResult(
                        stage=stage_idx,
                        n_parents=len(parents),
                        n_candidates_generated=n_generated,
                        n_candidates_screened=n_screened,
                        n_relaxed=0,
                        n_unique_motifs=0,
                        n_unique_basins=0,
                        retained=(),
                        ensemble=None,
                    )
                )
                break

            motif_keys, motif_ids, basin_ids = classify_motifs_and_basins(
                relaxed_frames,
                relaxed_energies,
                self.n_clean_substrate,
                reference_substrate=self.clean_substrate,
                distinguish_inter_adsorbate_hbond=(
                    self.distinguish_inter_adsorbate_hbond
                ),
                tau_f=self.tau_f,
                tau_e=self.tau_e,
                linkage="medoid",
            )
            # Evaluate orbit multiplicity once per basin representative.
            e_arr = np.asarray(relaxed_energies, dtype=float)
            e_min = float(e_arr.min())
            n_basins = int(basin_ids.max()) + 1
            n_motifs = int(motif_ids.max()) + 1
            relaxed_mults = [1] * len(relaxed_frames)
            best_per_basin: list[int] = []
            for bid in range(n_basins):
                members = np.flatnonzero(basin_ids == bid)
                best = int(members[int(np.argmin(e_arr[members]))])
                best_per_basin.append(best)
                relaxed_mults[best] = self._exact_orbit_multiplicity(
                    relaxed_frames[best]
                )
            ens = boltzmann_ensemble(
                relaxed_energies,
                temperature=self.temperature,
                multiplicities=relaxed_mults,
                basin_ids=basin_ids,
            )

            # Pick lowest-energy representative per unique basin.
            basin_reps: list[CoadsorptionCandidate] = []
            for bid, best in enumerate(best_per_basin):
                e_val = float(e_arr[best])
                if e_val - e_min > self.energy_window and len(basin_reps) >= 1:
                    continue
                basin_reps.append(
                    CoadsorptionCandidate(
                        atoms=relaxed_frames[best],
                        energy=e_val,
                        motif_key=motif_keys[best],
                        basin_id=bid,
                        label=relaxed_labels[best],
                        converged=relaxed_conv[best],
                        n_clean_substrate=self.n_clean_substrate,
                        adsorbate_groups=relaxed_groups[best],
                        multiplicity=relaxed_mults[best],
                        strain_energy=relaxed_strains[best],
                    )
                )
            basin_reps.sort(key=lambda c: c.energy)
            kept = tuple(basin_reps[: self.beam_width])
            stages.append(
                CoadsorptionStageResult(
                    stage=stage_idx,
                    n_parents=len(parents),
                    n_candidates_generated=n_generated,
                    n_candidates_screened=n_screened,
                    n_relaxed=len(relaxed_frames),
                    n_unique_motifs=n_motifs,
                    n_unique_basins=n_basins,
                    retained=kept,
                    ensemble=ens,
                )
            )
            parents = [
                (cand.atoms, cand.adsorbate_groups, cand.multiplicity)
                for cand in kept
            ]

        return CoadsorptionResult(
            clean_substrate=self.clean_substrate,
            stages=tuple(stages),
        )
