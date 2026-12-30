"""Grand-canonical Monte Carlo pose-proposal bridge to ``ArrayFF.mc``.

Connects Adsorption's cached vacant-site geometry with
:class:`arrayff.mc.MoleculeInsertDeleteMove` via exact forward/reverse
proposal log-densities ``(proposal_sampler, reverse_log_q)`` so GCMC moves
sample chemically plausible adsorption pockets while preserving exact
Metropolis-Hastings detailed balance.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from scipy.special import ndtr, ndtri

from adsorption.geometry.contact import contact_distance
from adsorption.geometry.mic import (
    _completed_cell,
    displacements_mic,
    is_periodic,
    unwrap_mst,
    wrap_positions_periodic,
)
from adsorption.geometry.quaternion import apply_quaternion
from adsorption.geometry.site_sources import GraphAtomsSites, SiteSource

__all__ = ["AdsorptionPoseProposal"]

_SITE_CACHE_LIMIT = 8


def _periodic_shifts(
    cell: np.ndarray,
    axes: np.ndarray,
    sigma: float,
) -> np.ndarray:
    """Return lattice shift vectors covering >= 6 sigma on periodic axes."""
    if not np.any(axes) or not is_periodic(cell, axes):
        return np.zeros((1, 3), dtype=float)
    work_cell = _completed_cell(cell, axes)
    inv_t = np.linalg.inv(work_cell).T
    ranges: list[range] = []
    for ax in range(3):
        if bool(axes[ax]):
            h_ax = 1.0 / max(float(np.linalg.norm(inv_t[ax])), 1e-12)
            n_rep = max(1, int(math.ceil(6.0 * sigma / h_ax)))
            ranges.append(range(-n_rep, n_rep + 1))
        else:
            ranges.append(range(0, 1))
    grid = np.array(
        [[i, j, k] for i in ranges[0] for j in ranges[1] for k in ranges[2]],
        dtype=float,
    )
    return grid @ work_cell


class AdsorptionPoseProposal:
    """Site-aware molecular insertion/deletion proposal for ``ArrayFF.mc``.

    Draws insertion poses from an exact full-support mixture:

    * with probability ``1 - uniform_weight``, selects a sterically vacant
      cached adsorption-site center and draws translational offsets from an
      isotropic Gaussian (periodically summed along periodic axes and
      exact-truncated along ``z_bounds`` when specified), paired with an
      independent Haar-uniform ``SO(3)`` molecular orientation;
    * with probability ``uniform_weight`` (or ``1.0`` whenever all surface
      sites are occupied), draws uniformly across the exchange box with a
      Haar-uniform orientation so ``propose`` never returns ``None`` and
      detailed balance holds everywhere.

    Attributes:
        template: Rigid gas-phase adsorbate template.
        n_clean_substrate: Leading clean-substrate atom count.
        site_source: Site source discovering all surface sites
            (``unique=False`` required for detailed balance).
        sigma_pos: Positional Gaussian jitter width in Angstrom.
        n_azimuth: Retained for compatibility.
        clash_scale: Covalent-radii clearance scale against pre-adsorbates.
        height_scale: Bond-height multiplier for site center placement.
        z_bounds: Optional ``(z_lo, z_hi)`` exchange slab window in Angstrom.
        uniform_weight: Mixing weight of the uniform exchange-box component.
    """

    def __init__(
        self,
        template: Atoms,
        *,
        n_clean_substrate: int,
        site_source: SiteSource | None = None,
        sigma_pos: float = 0.25,
        n_azimuth: int | None = None,
        clash_scale: float = 0.70,
        height_scale: float = 1.0,
        max_poses_per_site: int | None = None,
        z_bounds: tuple[float, float] | None = None,
        uniform_weight: float = 0.05,
    ) -> None:
        """Initialize the GCMC pose proposal.

        Args:
            template: Gas-phase adsorbate molecule template.
            n_clean_substrate: Number of leading substrate atoms.
            site_source: Optional non-reduced site source (defaults to
                ``GraphAtomsSites(max_ncore=3, unique=False)``). Must not set
                ``unique=True``.
            sigma_pos: Isotropic Gaussian translational bandwidth (Angstrom)
                around each site center (strictly positive).
            n_azimuth: Deprecated unused parameter (emits
                ``DeprecationWarning`` when passed).
            clash_scale: Steric clearance threshold against pre-adsorbates.
            height_scale: Contact-height multiplier for site centers.
            max_poses_per_site: Deprecated unused parameter (emits
                ``DeprecationWarning`` when passed).
            z_bounds: Optional ``(z_lo, z_hi)`` slab window in Angstrom.
            uniform_weight: Mixing weight in ``(0, 1]`` for the uniform
                exchange-box component guaranteeing full support.

        Raises:
            ValueError: If parameters are invalid or ``site_source`` uses
                symmetry reduction (``unique=True``).
        """
        if not isinstance(template, Atoms) or len(template) == 0:
            raise ValueError("template must be a non-empty ase.Atoms.")
        if int(n_clean_substrate) < 1:
            raise ValueError("n_clean_substrate must be positive.")
        if not np.isfinite(sigma_pos) or float(sigma_pos) <= 0.0:
            raise ValueError(f"sigma_pos must be positive, got {sigma_pos!r}.")
        if (
            not np.isfinite(uniform_weight)
            or not 0.0 < float(uniform_weight) <= 1.0
        ):
            raise ValueError(
                "uniform_weight must lie in (0, 1], "
                f"got {uniform_weight!r}."
            )
        if (
            site_source is not None
            and getattr(site_source, "unique", None) is True
        ):
            raise ValueError(
                "AdsorptionPoseProposal requires a non-symmetry-reduced "
                "site_source (unique=False) to preserve detailed balance."
            )
        norm_zb: tuple[float, float] | None = None
        if z_bounds is not None:
            z_lo, z_hi = float(z_bounds[0]), float(z_bounds[1])
            if not (np.isfinite(z_lo) and np.isfinite(z_hi) and z_lo < z_hi):
                raise ValueError(
                    f"z_bounds must be finite (z_lo, z_hi) with z_lo < z_hi, "
                    f"got {z_bounds!r}."
                )
            norm_zb = (z_lo, z_hi)

        if n_azimuth is not None:
            warnings.warn(
                "AdsorptionPoseProposal(n_azimuth=...) is deprecated and "
                "ignored; orientations are drawn Haar-uniformly on SO(3).",
                DeprecationWarning,
                stacklevel=2,
            )
        if max_poses_per_site is not None:
            warnings.warn(
                "AdsorptionPoseProposal(max_poses_per_site=...) is deprecated "
                "and ignored; one center is kept per vacant site.",
                DeprecationWarning,
                stacklevel=2,
            )
        self.template = template.copy()
        self.template.calc = None
        self.n_clean_substrate = int(n_clean_substrate)
        self.site_source = site_source
        self.sigma_pos = float(sigma_pos)
        self.n_azimuth = 4 if n_azimuth is None else max(1, int(n_azimuth))
        self.clash_scale = float(clash_scale)
        self.height_scale = float(height_scale)
        self.max_poses_per_site = (
            8 if max_poses_per_site is None else max(1, int(max_poses_per_site))
        )
        self.z_bounds = norm_zb
        self.uniform_weight = float(uniform_weight)

        masses = np.asarray(self.template.get_masses(), dtype=float)
        total_m = float(np.sum(masses))
        if not np.isfinite(total_m) or total_m <= 0.0:
            masses = np.ones(len(self.template), dtype=float)
            total_m = float(len(self.template))
        self._mass_weights = masses / total_m
        self._template_com = np.einsum(
            "ij,i->j",
            np.asarray(self.template.positions, dtype=float),
            self._mass_weights,
        )
        self._template_rel = (
            np.asarray(self.template.positions, dtype=float)
            - self._template_com[None, :]
        )
        ads_nums = np.asarray(self.template.numbers, dtype=int)
        heavy = ads_nums[ads_nums > 1]
        ref_nums = heavy if heavy.size else ads_nums
        self._min_ads_cov = float(np.min(covalent_radii[ref_nums]))
        self._site_cache: dict[tuple[bytes, ...], np.ndarray] = {}
        self._shift_cache: dict[tuple[bytes, ...], np.ndarray] = {}

    def _validate_cell(
        self, atoms: Atoms
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Return ``(cell, pbc, box_volume)`` and reject degenerate boxes."""
        cell = np.asarray(atoms.cell.array, dtype=float)
        pbc = np.asarray(atoms.pbc, dtype=bool)
        if self.z_bounds is not None:
            if (
                abs(float(cell[0, 2])) > 1e-8
                or abs(float(cell[1, 2])) > 1e-8
            ):
                raise ValueError(
                    "z_bounds requires lattice vectors a, b in the xy plane."
                )
            area_xy = abs(float(np.linalg.det(cell[:2, :2])))
            if not np.isfinite(area_xy) or area_xy <= 1e-12:
                raise ValueError(
                    "AdsorptionPoseProposal requires non-degenerate xy cell "
                    "vectors when z_bounds is set."
                )
            z_lo, z_hi = self.z_bounds
            return cell, pbc, area_xy * (z_hi - z_lo)
        vol = abs(float(np.linalg.det(cell)))
        if not np.isfinite(vol) or vol <= 1e-12:
            raise ValueError(
                "AdsorptionPoseProposal requires a non-zero cell volume "
                "(or explicit z_bounds on a 2D slab)."
            )
        return cell, pbc, vol

    def _clean_site_centers(self, atoms: Atoms) -> np.ndarray:
        """Return cached ``(S, 3)`` site centers for the clean substrate."""
        n_clean = self.n_clean_substrate
        if len(atoms) < n_clean:
            raise ValueError(
                f"atoms has {len(atoms)} atoms, fewer than "
                f"n_clean_substrate={n_clean}."
            )
        sub_pos = np.ascontiguousarray(
            atoms.positions[:n_clean], dtype=np.float64
        )
        sub_nums = np.ascontiguousarray(
            atoms.numbers[:n_clean], dtype=np.int64
        )
        cell = np.ascontiguousarray(atoms.cell.array, dtype=np.float64)
        pbc = np.ascontiguousarray(atoms.pbc, dtype=bool)
        key = (
            sub_pos.tobytes(),
            sub_nums.tobytes(),
            cell.tobytes(),
            pbc.tobytes(),
        )
        cached = self._site_cache.get(key)
        if cached is not None:
            return cached

        sub = atoms[:n_clean].copy()
        sub.calc = None
        if self.z_bounds is not None and not is_periodic(cell, pbc):
            sub.pbc = (bool(pbc[0]), bool(pbc[1]), False)
        src = self.site_source
        if src is None:
            src = GraphAtomsSites(
                max_ncore=3,
                unique=False,
                reduce_method="bliss",
            )
        resolved = src.resolve(sub)
        centers: list[np.ndarray] = []
        for spec in resolved.specs:
            geom = spec.geometry
            try:
                normal = np.asarray(geom.normal, dtype=float)
            except ValueError:
                normal = np.array([0.0, 0.0, 1.0], dtype=float)
            d_k = max(
                contact_distance(
                    geom,
                    self.template.numbers,
                    scale=self.height_scale,
                ),
                1.0,
            )
            centers.append(np.asarray(geom.center, dtype=float) + d_k * normal)
        arr = (
            np.vstack(centers)
            if centers
            else np.empty((0, 3), dtype=float)
        )
        if len(arr) > 0:
            wrap_axes = pbc.copy()
            if self.z_bounds is not None:
                wrap_axes[2] = False
            if is_periodic(cell, wrap_axes):
                work_cell = _completed_cell(cell, wrap_axes)
                arr = wrap_positions_periodic(
                    arr, work_cell, np.linalg.inv(work_cell), wrap_axes
                )
        if len(self._site_cache) >= _SITE_CACHE_LIMIT:
            self._site_cache.clear()
        self._site_cache[key] = arr
        return arr

    def _active_centers(
        self, atoms: Atoms
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Return vacant site centers and optional z-truncation norms."""
        centers = self._clean_site_centers(atoms)
        if len(centers) == 0:
            return centers, None
        keep = np.ones(len(centers), dtype=bool)
        z_norms: np.ndarray | None = None
        if self.z_bounds is not None:
            z_lo, z_hi = self.z_bounds
            a = (z_lo - centers[:, 2]) / self.sigma_pos
            b = (z_hi - centers[:, 2]) / self.sigma_pos
            # Use the upper-tail complement when a > 0 so sites far below z_lo
            # avoid catastrophic cancellation in ndtr(b) - ndtr(a).
            z_norms = np.where(
                a > 0.0,
                ndtr(-a) - ndtr(-b),
                ndtr(b) - ndtr(a),
            )
            z_norms = np.asarray(z_norms, dtype=float)
            keep &= z_norms > 1e-12
        if len(atoms) > self.n_clean_substrate and np.any(keep):
            pre_pos = np.asarray(
                atoms.positions[self.n_clean_substrate :], dtype=float
            )
            pre_nums = np.asarray(
                atoms.numbers[self.n_clean_substrate :], dtype=int
            )
            r_block = self.clash_scale * (
                self._min_ads_cov + covalent_radii[pre_nums]
            )
            cand = centers[keep]
            diff = cand[:, None, :] - pre_pos[None, :, :]
            cell = np.asarray(atoms.cell.array, dtype=float)
            pbc = np.asarray(atoms.pbc, dtype=bool)
            eff_pbc = (
                np.array([bool(pbc[0]), bool(pbc[1]), False], dtype=bool)
                if self.z_bounds is not None and not is_periodic(cell, pbc)
                else pbc
            )
            if is_periodic(cell, eff_pbc):
                diff = displacements_mic(diff, cell, eff_pbc)
            dists = np.linalg.norm(diff, axis=-1)
            vacant = ~np.any(dists < r_block[None, :], axis=1)
            keep_idx = np.flatnonzero(keep)
            keep[keep_idx[~vacant]] = False
        active = centers[keep]
        if z_norms is not None:
            z_norms = z_norms[keep]
        return active, z_norms

    def _shifts(self, cell: np.ndarray, axes: np.ndarray) -> np.ndarray:
        """Return cached periodic shifts for Gaussian image summation."""
        key = (
            np.ascontiguousarray(cell, dtype=np.float64).tobytes(),
            np.ascontiguousarray(axes, dtype=bool).tobytes(),
        )
        cached = self._shift_cache.get(key)
        if cached is None:
            if len(self._shift_cache) >= _SITE_CACHE_LIMIT:
                self._shift_cache.clear()
            cached = _periodic_shifts(cell, axes, self.sigma_pos)
            self._shift_cache[key] = cached
        return cached

    def _mixture_log_density(
        self,
        com: np.ndarray,
        centers: np.ndarray,
        z_norms: np.ndarray | None,
        cell: np.ndarray,
        pbc: np.ndarray,
        box_vol: float,
    ) -> float:
        """Evaluate exact log proposal density ``log q(com)``."""
        k_sites = len(centers)
        w_uni = 1.0 if k_sites == 0 else self.uniform_weight
        sig2 = self.sigma_pos * self.sigma_pos

        if self.z_bounds is not None:
            z_lo, z_hi = self.z_bounds
            if not (z_lo <= float(com[2]) <= z_hi):
                return -math.inf
            xy_axes = np.array([bool(pbc[0]), bool(pbc[1]), False], dtype=bool)
            in_box = True
            if not np.all(xy_axes[:2]):
                c2 = cell[:2, :2]
                frac2 = np.asarray(com[:2], dtype=float) @ np.linalg.inv(c2)
                for ax in range(2):
                    if not xy_axes[ax] and not (0.0 <= frac2[ax] <= 1.0):
                        in_box = False
            terms: list[float] = []
            if in_box:
                terms.append(math.log(w_uni) - math.log(box_vol))
            if k_sites > 0 and w_uni < 1.0:
                assert z_norms is not None
                if is_periodic(cell, xy_axes):
                    work_c = _completed_cell(cell, xy_axes)
                    com_w = wrap_positions_periodic(
                        com[None, :], work_c, np.linalg.inv(work_c), xy_axes
                    )[0]
                else:
                    work_c = cell
                    com_w = com
                shifts = self._shifts(work_c, xy_axes)
                d_xy = (
                    com_w[None, None, :2]
                    - centers[:, None, :2]
                    - shifts[None, :, :2]
                )
                r2_xy = np.sum(d_xy * d_xy, axis=-1)
                exp_xy = -0.5 * r2_xy / sig2
                dz = com_w[2] - centers[:, 2]
                log_z = (
                    -0.5 * math.log(2.0 * math.pi * sig2)
                    - 0.5 * (dz * dz) / sig2
                    - np.log(z_norms)
                )
                log_xy_norm = -math.log(2.0 * math.pi * sig2)
                total_exp = exp_xy + (log_xy_norm + log_z)[:, None]
                m_exp = float(np.max(total_exp))
                log_g = (
                    math.log(1.0 - w_uni)
                    - math.log(float(k_sites))
                    + m_exp
                    + math.log(float(np.sum(np.exp(total_exp - m_exp))))
                )
                terms.append(log_g)
            if not terms:
                return -math.inf
            m_t = max(terms)
            return m_t + math.log(sum(math.exp(t - m_t) for t in terms))

        inv_cell = np.linalg.inv(cell)
        frac = np.asarray(com, dtype=float) @ inv_cell
        in_box = True
        for ax in range(3):
            if not bool(pbc[ax]) and not (0.0 <= frac[ax] <= 1.0):
                in_box = False
        terms = []
        if in_box:
            terms.append(math.log(w_uni) - math.log(box_vol))
        if k_sites > 0 and w_uni < 1.0:
            com_w = (
                wrap_positions_periodic(com[None, :], cell, inv_cell, pbc)[0]
                if np.any(pbc)
                else com
            )
            shifts = self._shifts(cell, pbc)
            diff = (
                com_w[None, None, :]
                - centers[:, None, :]
                - shifts[None, :, :]
            )
            r2 = np.sum(diff * diff, axis=-1)
            exponents = -0.5 * r2 / sig2
            m_exp = float(np.max(exponents))
            log_g = (
                math.log(1.0 - w_uni)
                - math.log(float(k_sites))
                - 1.5 * math.log(2.0 * math.pi * sig2)
                + m_exp
                + math.log(float(np.sum(np.exp(exponents - m_exp))))
            )
            terms.append(log_g)
        if not terms:
            return -math.inf
        m_t = max(terms)
        return m_t + math.log(sum(math.exp(t - m_t) for t in terms))

    def _sample_orientation(self, rng: np.random.Generator) -> np.ndarray:
        """Return template coordinates rotated by a Haar-uniform SO(3) draw."""
        if len(self.template) <= 1:
            return self._template_rel.copy()
        q = rng.normal(0.0, 1.0, size=4)
        norm = float(np.linalg.norm(q))
        while norm <= 1e-12:
            q = rng.normal(0.0, 1.0, size=4)
            norm = float(np.linalg.norm(q))
        q = q / norm
        return apply_quaternion(q, self._template_rel)

    def propose(
        self,
        atoms: Atoms,
        rng: np.random.Generator,
    ) -> tuple[Atoms, float]:
        """Sample an adsorbate pose and return ``(mol, log_q)``."""
        cell, pbc, box_vol = self._validate_cell(atoms)
        centers, z_norms = self._active_centers(atoms)
        k_sites = len(centers)
        w_uni = 1.0 if k_sites == 0 else self.uniform_weight
        draw_uni = k_sites == 0 or float(rng.random()) < w_uni

        if self.z_bounds is not None:
            z_lo, z_hi = self.z_bounds
            xy_axes = np.array([bool(pbc[0]), bool(pbc[1]), False], dtype=bool)
            if draw_uni:
                s0, s1 = rng.random(2)
                z_val = float(rng.uniform(z_lo, z_hi))
                com = s0 * cell[0] + s1 * cell[1] + np.array([0.0, 0.0, z_val])
            else:
                assert z_norms is not None
                pick = int(rng.integers(0, k_sites))
                c_k = centers[pick]
                xy = c_k[:2] + rng.normal(0.0, self.sigma_pos, size=2)
                a = (z_lo - c_k[2]) / self.sigma_pos
                b = (z_hi - c_k[2]) / self.sigma_pos
                u = float(rng.random())
                if a > 0.0:
                    q_a = float(ndtr(-a))
                    q_b = float(ndtr(-b))
                    q_draw = min(
                        max(q_a - u * (q_a - q_b), 1e-300),
                        1.0 - 1e-16,
                    )
                    raw_z = c_k[2] - self.sigma_pos * float(ndtri(q_draw))
                else:
                    pa = float(ndtr(a))
                    pb = float(ndtr(b))
                    p_draw = min(max(pa + u * (pb - pa), 1e-15), 1.0 - 1e-15)
                    raw_z = c_k[2] + self.sigma_pos * float(ndtri(p_draw))
                z_val = float(np.clip(raw_z, z_lo, z_hi))
                com = np.array([xy[0], xy[1], z_val], dtype=float)
                if is_periodic(cell, xy_axes):
                    work_c = _completed_cell(cell, xy_axes)
                    com = wrap_positions_periodic(
                        com[None, :], work_c, np.linalg.inv(work_c), xy_axes
                    )[0]
        else:
            if draw_uni:
                frac = rng.random(3)
                com = frac @ cell
            else:
                pick = int(rng.integers(0, k_sites))
                com = centers[pick] + rng.normal(0.0, self.sigma_pos, size=3)
                if np.any(pbc):
                    com = wrap_positions_periodic(
                        com[None, :], cell, np.linalg.inv(cell), pbc
                    )[0]

        rel_rot = self._sample_orientation(rng)
        mol = self.template.copy()
        mol.set_positions(com[None, :] + rel_rot)
        log_q = self._mixture_log_density(
            com, centers, z_norms, cell, pbc, box_vol
        )
        return mol, float(log_q)

    def reverse_log_q(
        self,
        atoms_without_mol: Atoms,
        removed_mol: Atoms,
    ) -> float:
        """Return exact reverse proposal log-density ``log q(removed_mol)``."""
        cell, pbc, box_vol = self._validate_cell(atoms_without_mol)
        centers, z_norms = self._active_centers(atoms_without_mol)
        eff_pbc = (
            np.array([bool(pbc[0]), bool(pbc[1]), False], dtype=bool)
            if self.z_bounds is not None and not is_periodic(cell, pbc)
            else pbc
        )
        unwrapped = unwrap_mst(
            np.asarray(removed_mol.positions, dtype=float), cell, eff_pbc
        )
        mol_com = np.einsum("ij,i->j", unwrapped, self._mass_weights)
        if self.z_bounds is not None:
            xy_axes = np.array([bool(pbc[0]), bool(pbc[1]), False], dtype=bool)
            if is_periodic(cell, xy_axes):
                work_c = _completed_cell(cell, xy_axes)
                mol_com = wrap_positions_periodic(
                    mol_com[None, :], work_c, np.linalg.inv(work_c), xy_axes
                )[0]
        elif np.any(pbc):
            mol_com = wrap_positions_periodic(
                mol_com[None, :], cell, np.linalg.inv(cell), pbc
            )[0]
        return float(
            self._mixture_log_density(
                mol_com, centers, z_norms, cell, pbc, box_vol
            )
        )

    def _with_z_bounds(
        self, z_bounds: tuple[float, float] | None
    ) -> AdsorptionPoseProposal:
        """Return self or a cache-sharing copy bound to ``z_bounds``."""
        if z_bounds is None or z_bounds == self.z_bounds:
            return self
        clone = AdsorptionPoseProposal(
            self.template,
            n_clean_substrate=self.n_clean_substrate,
            site_source=self.site_source,
            sigma_pos=self.sigma_pos,
            n_azimuth=self.n_azimuth,
            clash_scale=self.clash_scale,
            height_scale=self.height_scale,
            max_poses_per_site=self.max_poses_per_site,
            z_bounds=z_bounds,
            uniform_weight=self.uniform_weight,
        )
        clone._shift_cache = self._shift_cache
        return clone

    def as_move(
        self,
        *,
        chemical_potential: float | None = None,
        de_broglie: float | None = None,
        z_bounds: tuple[float, float] | None = None,
        min_n: int = 0,
        max_n: int | None = None,
        weight: float = 1.0,
    ) -> Any:
        """Return an ``arrayff.mc.MoleculeInsertDeleteMove`` wired to self."""
        import arrayff.mc as aff_mc  # noqa: PLC0415

        move_cls = getattr(aff_mc, "MoleculeInsertDeleteMove", None)
        if move_cls is None:
            raise ImportError(
                "AdsorptionPoseProposal.as_move() requires arrayff>=0.4.2 "
                "(arrayff.mc.MoleculeInsertDeleteMove is unavailable)."
            )
        eff_zb = self.z_bounds if z_bounds is None else z_bounds
        bound = self._with_z_bounds(eff_zb)
        return move_cls(
            self.template,
            chemical_potential=chemical_potential,
            de_broglie=de_broglie,
            z_bounds=eff_zb,
            min_n=min_n,
            max_n=max_n,
            proposal_sampler=bound.propose,
            reverse_log_q=bound.reverse_log_q,
            weight=weight,
        )
