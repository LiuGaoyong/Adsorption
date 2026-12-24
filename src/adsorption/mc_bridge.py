"""Grand-canonical Monte Carlo pose-proposal bridge to ``ArrayFF.mc``.

Connects Adsorption's site-aware geometric pose generator
(:func:`adsorption.geometry.generate_adsorption_poses`) with
:class:`arrayff.mc.MoleculeInsertDeleteMove` via exact forward/reverse
proposal log-densities ``(proposal_sampler, reverse_log_q)`` so GCMC moves
sample chemically plausible adsorption pockets while preserving detailed
balance.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from ase import Atoms

from adsorption.geometry.mic import displacements_mic, is_periodic
from adsorption.geometry.poses import generate_adsorption_poses
from adsorption.geometry.site_sources import GraphAtomsSites, SiteSource

__all__ = ["AdsorptionPoseProposal"]


class AdsorptionPoseProposal:
    """Site-aware molecular insertion/deletion proposal for ``ArrayFF.mc``.

    Draws insertion poses from a Gaussian mixture centered on the collision-free
    adsorption poses enumerated over vacant surface sites (or a uniform
    fallback shell when all sites are sterically blocked), and evaluates the
    exact matching reverse proposal log-density ``log q(pose)`` for deletion
    moves so Metropolis-Hastings detailed balance holds rigorously.

    Attributes:
        template: Rigid gas-phase adsorbate template.
        n_clean_substrate: Leading clean-substrate atom count.
        site_source: Site source discovering vacant surface sites.
        sigma_pos: Positional Gaussian jitter width in Angstrom.
        n_azimuth: Azimuthal samples per site anchor.
        clash_scale: Covalent-radii clash threshold for site pose filtering.
        height_scale: Bond-height multiplier for site pose generation.
    """

    def __init__(
        self,
        template: Atoms,
        *,
        n_clean_substrate: int,
        site_source: SiteSource | None = None,
        sigma_pos: float = 0.25,
        n_azimuth: int = 4,
        clash_scale: float = 0.70,
        height_scale: float = 1.0,
        max_poses_per_site: int = 8,
    ) -> None:
        """Initialize the GCMC pose proposal.

        Args:
            template: Gas-phase adsorbate molecule template.
            n_clean_substrate: Number of leading substrate atoms.
            site_source: Optional site source (defaults to
                ``GraphAtomsSites(max_ncore=3, unique=False,
                exclude_adsorbate_atoms=True)``).
            sigma_pos: Isotropic Gaussian translational bandwidth (Angstrom)
                around each discrete site pose (strictly positive).
            n_azimuth: Azimuthal rotations per site anchor.
            clash_scale: Steric-clash filter scale.
            height_scale: Bond-height scale factor.
            max_poses_per_site: Maximum poses retained per site.

        Raises:
            ValueError: If parameters are out of range.
        """
        if not isinstance(template, Atoms) or len(template) == 0:
            raise ValueError("template must be a non-empty ase.Atoms.")
        if int(n_clean_substrate) < 1:
            raise ValueError("n_clean_substrate must be positive.")
        if not np.isfinite(sigma_pos) or float(sigma_pos) <= 0.0:
            raise ValueError(f"sigma_pos must be positive, got {sigma_pos!r}.")
        self.template = template.copy()
        self.template.calc = None
        self.n_clean_substrate = int(n_clean_substrate)
        self.site_source = site_source
        self.sigma_pos = float(sigma_pos)
        self.n_azimuth = max(1, int(n_azimuth))
        self.clash_scale = float(clash_scale)
        self.height_scale = float(height_scale)
        self.max_poses_per_site = max(1, int(max_poses_per_site))
        self._gas_cache: Any = None

    def _gas(self) -> Any:
        if self._gas_cache is None:
            from graphatoms import Gas  # noqa: PLC0415

            self._gas_cache = Gas.from_ase(self.template)
        return self._gas_cache

    def _enumerate_poses(self, atoms: Atoms) -> np.ndarray:
        """Return ``(K, n_ads, 3)`` candidate poses for the current surface."""
        from graphatoms import System  # noqa: PLC0415
        from graphatoms.geometry.neighbors import (  # noqa: PLC0415
            SpatialNeighborIndex,
        )

        n_tot = len(atoms)
        has_pre = n_tot > self.n_clean_substrate
        ads_mask = np.zeros(n_tot, dtype=bool)
        if has_pre:
            ads_mask[self.n_clean_substrate :] = True

        src = self.site_source
        if src is None:
            src = GraphAtomsSites(
                max_ncore=3,
                unique=False,
                reduce_method="bliss",
                exclude_adsorbate_atoms=has_pre,
                respect_tags=has_pre,
                is_adsorbate=tuple(bool(x) for x in ads_mask)
                if has_pre
                else None,
            )
        resolved = src.resolve(atoms)
        sys_g = System.from_ase(
            atoms,
            is_adsorbate=ads_mask if has_pre else None,
            parse_atoms_is_outer_or_not=True,
        )
        sidx = SpatialNeighborIndex.from_sysgraph(sys_g, max_cutoff=6.0)
        gas = self._gas()

        pose_blocks: list[np.ndarray] = []
        for spec in resolved.specs:
            poses = generate_adsorption_poses(
                sys_g,
                spec.geometry.core_indices,
                gas,
                max_poses=self.max_poses_per_site,
                spatial_index=sidx,
                height_scale=self.height_scale,
                clash_scale=self.clash_scale,
                n_azimuth=self.n_azimuth,
            )
            if poses.shape[0] > 0:
                pose_blocks.append(poses)
        if not pose_blocks:
            return np.empty((0, len(self.template), 3), dtype=float)
        return np.concatenate(pose_blocks, axis=0)

    def _mixture_log_density(
        self,
        com: np.ndarray,
        pose_coms: np.ndarray,
        atoms: Atoms,
    ) -> float:
        """Evaluate ``log q(com)`` of the isotropic Gaussian mixture."""
        k = len(pose_coms)
        diff = pose_coms - com[None, :]
        cell = np.asarray(atoms.cell.array, dtype=float)
        pbc = np.asarray(atoms.pbc, dtype=bool)
        if is_periodic(cell, pbc):
            diff = displacements_mic(diff, cell, pbc)
        r2 = np.sum(diff * diff, axis=1)
        sig2 = self.sigma_pos * self.sigma_pos
        log_norm = -1.5 * math.log(2.0 * math.pi * sig2) - math.log(float(k))
        exponents = -0.5 * r2 / sig2
        m_exp = float(np.max(exponents))
        log_sum = m_exp + math.log(
            float(np.sum(np.exp(exponents - m_exp)))
        )
        return log_norm + log_sum

    def propose(
        self,
        atoms: Atoms,
        rng: np.random.Generator,
    ) -> tuple[Atoms, float] | None:
        """Sample an adsorbate pose and return ``(mol, log_q)``."""
        poses = self._enumerate_poses(atoms)
        if poses.shape[0] == 0:
            return None
        pick = int(rng.integers(0, poses.shape[0]))
        jitter = rng.normal(0.0, self.sigma_pos, size=3)
        chosen = poses[pick] + jitter[None, :]
        mol = self.template.copy()
        mol.set_positions(chosen)

        masses = np.asarray(self.template.get_masses(), dtype=float)
        masses = masses / float(np.sum(masses))
        pose_coms = np.einsum("kij,i->kj", poses, masses)
        mol_com = np.einsum("ij,i->j", chosen, masses)
        log_q = self._mixture_log_density(mol_com, pose_coms, atoms)
        return mol, float(log_q)

    def reverse_log_q(
        self,
        atoms_without_mol: Atoms,
        removed_mol: Atoms,
    ) -> float:
        """Return reverse proposal log-density ``log q(removed_mol)``."""
        poses = self._enumerate_poses(atoms_without_mol)
        if poses.shape[0] == 0:
            return -1e6
        masses = np.asarray(self.template.get_masses(), dtype=float)
        masses = masses / float(np.sum(masses))
        pose_coms = np.einsum("kij,i->kj", poses, masses)
        mol_com = np.asarray(removed_mol.get_center_of_mass(), dtype=float)
        return float(
            self._mixture_log_density(mol_com, pose_coms, atoms_without_mol)
        )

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
        return move_cls(
            self.template,
            chemical_potential=chemical_potential,
            de_broglie=de_broglie,
            z_bounds=z_bounds,
            min_n=min_n,
            max_n=max_n,
            proposal_sampler=self.propose,
            reverse_log_q=self.reverse_log_q,
            weight=weight,
        )
