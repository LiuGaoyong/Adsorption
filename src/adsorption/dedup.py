"""Trial deduplication, kept apart from the geometric and energetic filters.

Two deduplicators are pipeline *stages*, not filters: they have no physical
criterion, they only remember structures that already passed the stages
before them.

:class:`TrialDeduplicator` keys the *placed* structure. Place it after the
cheap screens and before the expensive relaxation tier, so a repeated
placement costs at most one relaxation::

    geometry -> LJ screen -> deduplicator -> LJ relaxation

:class:`BasinDeduplicator` keys the *relaxed* structure that a relaxation tier
stored in ``trial.meta["relaxed"]`` and compares the relaxed energies, so
several starting points that converged to one minimum collapse to a single
record. Place it after the relaxation tier whose basins it should merge::

    geometry -> LJ screen -> LJ relaxation -> basin deduplicator

Both stages are stateful, so every joblib worker or Ray actor of the campaign
runner only sees the trials of its own chunk. The runner therefore performs a
second, global pass in the driver process: an accepted trial records its key
in ``trial.meta`` (``"canonical_key"`` or ``"basin_key"``), and the driver
rejects a key it has already written, whatever worker produced it. Used
directly in a pipeline, a stage deduplicates every trial it evaluates.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping
from typing import Any, Literal

import numpy as np
from ase import Atoms

from adsorption._bliss import (
    BondRule,
    call_local_adsorption_key,
    fast_bliss_key,
)
from adsorption.base import Trial, Verdict, canonical_key

__all__ = [
    "BASIN_FINGERPRINT_META_KEY",
    "BasinDeduplicator",
    "TrialDeduplicator",
    "bliss_key",
    "local_bliss_key",
]

BASIN_FINGERPRINT_META_KEY = "basin_fingerprint"
"""Transient metadata key carrying a local-BLISS continuous fingerprint."""

_REF_CACHE: dict[tuple[Any, ...], Any] = {}
_REF_CACHE_LIMIT = 16


def _normalize_pair_overrides(
    pair_overrides: Mapping[tuple[int, int], float] | None,
) -> tuple[tuple[tuple[int, int], float], ...] | None:
    """Return a hashable canonical tuple for optional pair overrides."""
    if not pair_overrides:
        return None
    return tuple(
        sorted(
            ((min(int(a), int(b)), max(int(a), int(b))), float(cut))
            for (a, b), cut in pair_overrides.items()
        )
    )


def _cached_reference(
    substrate: Any,
    rule: BondRule,
    pair_overrides: Mapping[tuple[int, int], float] | None = None,
) -> Any:
    """Return a cached :class:`graphatoms.SubstrateReference` for a slab."""
    if substrate is None:
        return None
    from graphatoms import SubstrateReference  # noqa: PLC0415

    if isinstance(substrate, SubstrateReference):
        return substrate
    if not isinstance(substrate, Atoms):
        raise TypeError(
            "reference_substrate must be an ASE Atoms or SubstrateReference, "
            f"got {type(substrate)}."
        )
    ov_key = _normalize_pair_overrides(pair_overrides)
    key = (
        np.ascontiguousarray(substrate.positions, dtype=float).tobytes(),
        np.asarray(substrate.numbers, dtype=np.int64).tobytes(),
        np.ascontiguousarray(substrate.cell.array, dtype=float).tobytes(),
        np.asarray(substrate.pbc, dtype=bool).tobytes(),
        rule.method,
        rule.plus_factor,
        rule.multiply_factor,
        id(rule.strategy),
        ov_key,
    )
    ref = _REF_CACHE.get(key)
    if ref is None:
        if len(_REF_CACHE) >= _REF_CACHE_LIMIT:
            _REF_CACHE.clear()
        ref = SubstrateReference.from_substrate(
            substrate,
            parse_bonds=rule.to_parse_bonds(),
            pair_overrides=pair_overrides,
        )
        _REF_CACHE[key] = ref
    return ref


def local_bliss_key(
    atoms: Atoms,
    *,
    n_substrate: int | None = None,
    reference_substrate: Any = None,
    substrate_color: Literal["wl", "cn", "element"] = "wl",
    include_hbonds: bool = True,
    hbond_min_angle: float | None = None,
    distinguish_inter_adsorbate_hbond: bool = False,
    detect_reconstruction: bool = False,
    reconstruction_disp_threshold: float = 0.5,
    substrate_bonds: Literal["reference", "actual"] = "reference",
    substrate_topology: Literal["none", "binding", "shell"] = "none",
    method: Literal["bliss", "nauty", "wl"] = "bliss",
    pair_overrides: Mapping[tuple[int, int], float] | None = None,
    bonds: BondRule | Mapping[str, Any] | None = None,
) -> str:
    """Return the local bipartite-cut BLISS motif key of an adsorbate complex.

    Substrate-substrate covalent bonds are removed before canonical labelling so
    bulk/slab bond-perception jitter near a distance threshold cannot flip the
    key, while directly contacted substrate atoms retain their clean-substrate
    environment colors (3-hop Weisfeiler-Lehman rank and clean coordination by
    default). Optional typed hydrogen-bond virtual vertices distinguish
    H-bonded versus non-H-bonded adsorption motifs, and opt-in
    ``distinguish_inter_adsorbate_hbond`` separates adsorbate-adsorbate
    H-bonds from adsorbate-substrate H-bonds in co-adsorption complexes.

    Args:
        atoms: Full relaxed or placed complex.
        n_substrate: Number of leading substrate atoms. Defaults to
            ``atoms.info["n_clean_substrate"]``, ``atoms.info["n_substrate"]``,
            or ``len(reference_substrate)``.
        reference_substrate: Optional clean reference substrate (:class:`Atoms`
            or ``graphatoms.SubstrateReference``) whose bond topology defines
            immutable substrate environment colors.
        substrate_color: Resolution of substrate vertex colors: ``"wl"``
            (3-hop WL rank + clean CN + Z), ``"cn"`` (clean CN + Z), or
            ``"element"`` (Z only).
        include_hbonds: Insert virtual hydrogen-bond vertices for
            non-covalent ``H...X`` contacts (``X in {N, O, F}``) in
            ``[1.25, 2.20]`` Angstrom.
        hbond_min_angle: Optional minimum ``D-H...A`` angle in degrees for
            hydrogen bonds.
        distinguish_inter_adsorbate_hbond: Use distinct virtual vertex colors
            for adsorbate-adsorbate vs adsorbate-substrate H-bonds.
        detect_reconstruction: Detect substrate reconstruction against
            ``reference_substrate`` when computing the motif.
        reconstruction_disp_threshold: Displacement threshold (Angstrom) for
            reconstruction detection.
        substrate_bonds: ``"reference"`` or ``"actual"`` substrate topology.
        substrate_topology: Substrate edge inclusion mode (``"none"``,
            ``"binding"``, or ``"shell"``).
        method: ``"bliss"`` (default), ``"nauty"``, or ``"wl"``.
        pair_overrides: Optional element-pair covalent cutoff overrides.
        bonds: Bond perception rule, as graphatoms' ``parse_bonds``.

    Returns:
        str: The 32-character canonical motif key.

    Raises:
        ValueError: If ``n_substrate`` cannot be determined or is out of range.
    """
    rule = BondRule.from_config(bonds)
    ref = _cached_reference(
        reference_substrate, rule, pair_overrides=pair_overrides
    )
    resolved_n = n_substrate
    if resolved_n is None:
        info_n = atoms.info.get(
            "n_clean_substrate", atoms.info.get("n_substrate")
        )
        if isinstance(info_n, (int, np.integer)):
            resolved_n = int(info_n)
        elif ref is not None:
            resolved_n = int(len(ref.numbers))
    if resolved_n is None or not 0 < int(resolved_n) < len(atoms):
        raise ValueError(
            "n_substrate must be provided in (0, len(atoms)), got "
            f"{resolved_n!r} for len(atoms)={len(atoms)}."
        )
    return call_local_adsorption_key(
        atoms,
        is_adsorbate=int(resolved_n),
        reference=ref,
        substrate_color=substrate_color,
        include_hbonds=include_hbonds,
        hbond_min_angle=hbond_min_angle,
        distinguish_inter_adsorbate_hbond=distinguish_inter_adsorbate_hbond,
        detect_reconstruction=detect_reconstruction,
        reconstruction_disp_threshold=reconstruction_disp_threshold,
        substrate_bonds=substrate_bonds,
        substrate_topology=substrate_topology,
        pair_overrides=pair_overrides,
        method=method,
        parse_bonds=rule.to_parse_bonds(),
    )


def bliss_key(
    atoms: Atoms,
    *,
    resolution: float = 0.1,
    n_substrate: int | None = None,
    bonds: BondRule | Mapping[str, Any] | None = None,
    distance_mode: Literal["star", "edge"] = "star",
    method: Literal["bliss", "bliss_sparse", "nauty"] = "bliss",
) -> str:
    """Return the graphatoms bliss key decorated with the bond lengths.

    The chemical-bond graph is perceived by graphatoms, labelled canonically
    with bliss (igraph) over the atomic-number and coordination colours, and
    hashed together with the per-atom multiset of bond lengths rounded to
    ``round(-log10(resolution))`` decimals.

    Args:
        atoms: The structure.
        resolution: Bond-length resolution in Angstrom; only its decimal
            order is used (``0.1`` -> 1 decimal, ``0.01`` -> 2 decimals).
        n_substrate: Number of leading substrate atoms. Pass it only when
            the substrate is the same rigid block in many structures (placed
            trials); its bonds are then cached. The key does not change.
        bonds: How bonds are perceived, as graphatoms' ``parse_bonds``.
        distance_mode: ``"star"`` (default) or ``"edge"``.
        method: ``"bliss"`` (default), ``"bliss_sparse"``, or ``"nauty"``.

    Returns:
        str: The key.
    """
    if not np.isfinite(resolution) or resolution <= 0.0:
        raise ValueError(f"resolution must be positive, got {resolution}.")
    digits = max(0, int(round(-np.log10(resolution))))
    return fast_bliss_key(
        atoms,
        digits,
        n_substrate=n_substrate,
        bonds=bonds,
        distance_mode=distance_mode,
        method=method,
    )


class TrialDeduplicator:
    """Reject a trial whose structure was already seen by this stage.

    The stage keeps the :meth:`Trial.get_canonical_key` of every trial that
    reaches it — a hash of the value-sorted bond list — and rejects a repeated
    structure with the reason ``"duplicate"``. Two placements with the same
    atoms at the same distances therefore collapse to one, whatever their
    index, site, conformer, rotation grid point or atom order.

    Attributes:
        cutoff: Neighbor cutoff in Angstrom of the canonical key.
        n_duplicates: Number of trials rejected as duplicates so far.
    """

    meta_key = "canonical_key"
    """Metadata key under which the stage records the key of a survivor."""

    def __init__(
        self,
        cutoff: float = 5.0,
        key: Callable[[Trial], str] | None = None,
    ) -> None:
        """Store the key parameters and an empty key set.

        Args:
            cutoff: Neighbor cutoff in Angstrom used by
                :meth:`Trial.get_canonical_key`. It must stay below half the
                smallest cell edge of a periodic trial, otherwise a periodic
                image of a pair enters the bond list as a second bond.
            key: Optional custom key function; defaults to
                :meth:`Trial.get_canonical_key`.

        Raises:
            ValueError: If the cutoff is not a positive finite number.
        """
        if not np.isfinite(cutoff) or cutoff <= 0.0:
            raise ValueError(f"cutoff must be positive, got {cutoff}.")
        self.cutoff = float(cutoff)
        self.key = key
        self._seen: set[str] = set()
        self.n_duplicates = 0

    def deferred(self) -> BasinDeduplicator:
        """Return a shallow copy that computes keys without local pruning.

        Used by parallel workers so a tail deduplicator runs authoritatively
        in the single-writer driver process, guaranteeing serial parity.
        """
        import copy  # noqa: PLC0415

        clone = copy.copy(self)
        clone._defer_dedup = True
        return clone

    @property
    def n_seen(self) -> int:
        """Return the number of unique structures seen so far."""
        return len(self._seen)

    def canonical_key(self, trial: Trial) -> str:
        """Return the deduplication key of one trial.

        A filter upstream may already have stored the key in ``trial.meta``
        (see ``AdsorptionConfigurationFilterABC.record_key``); it is reused
        when its cutoff matches this stage's, which saves the bond-list walk.

        Args:
            trial: The trial to key.

        Returns:
            str: The custom key, the recorded key, or the bond-list hash.
        """
        if self.key is not None:
            return str(self.key(trial))
        recorded = trial.meta.get("canonical_key")
        stored_cutoff = trial.meta.get("canonical_key_cutoff")
        if recorded is not None and stored_cutoff == self.cutoff:
            return str(recorded)
        return trial.get_canonical_key(cutoff=self.cutoff)

    def evaluate(self, trial: Trial) -> Verdict:
        """Accept a new structure and reject a repeated one.

        The key of an accepted trial is stored in ``trial.meta`` under
        ``"canonical_key"`` (and its cutoff under ``"canonical_key_cutoff"``)
        when the metadata is writable, so a consumer that merges the output
        of several workers can deduplicate globally without recomputing it.

        Args:
            trial: The trial to judge.

        Returns:
            Verdict: Accepted with the reason ``"unique"`` for a structure
            seen for the first time, rejected with ``"duplicate"`` otherwise.
        """
        key = self.canonical_key(trial)
        if key in self._seen:
            self.n_duplicates += 1
            return Verdict(False, None, "duplicate", None)
        self._seen.add(key)
        if isinstance(trial.meta, MutableMapping):
            trial.meta["canonical_key"] = key
            trial.meta["canonical_key_cutoff"] = self.cutoff
        return Verdict(True, None, "unique", None)

    def accepts(self, trial: Trial) -> bool:
        """Return whether the trial is a new structure.

        Args:
            trial: The trial to judge.

        Returns:
            bool: True when the structure had not been seen before.
        """
        return bool(self.evaluate(trial).accepted)

    def reset(self) -> None:
        """Forget every key seen so far."""
        self._seen.clear()
        self.n_duplicates = 0

    def signature(self) -> Mapping[str, Any]:
        """Return the parameters that identify this stage.

        Returns:
            Mapping[str, Any]: A JSON-serialisable description.
        """
        return {"kind": "deduplicator", "cutoff": self.cutoff}


class BasinDeduplicator:
    """Reject a trial whose relaxed structure repeats an earlier basin.

    The stage reads the relaxed structure and energy that the preceding
    relaxation tier stored in ``trial.meta["relaxed"]`` (see
    :mod:`adsorption.filters.relaxation`). Two trials are the same basin when
    their coarse bond-list hashes agree — the same atoms at the same
    distances to within ``resolution`` — and their relaxed energies differ by
    at most ``e_tol``. The energy test guards against the finite resolution
    of the hash: two structures that fall into one distance bin but sit in
    different minima keep both records.

    A trial that carries no relaxed structure (no relaxation tier ran before
    the stage) is keyed on its placed structure instead, so the stage never
    silently passes everything.

    Attributes:
        cutoff: Neighbor cutoff in Angstrom of the bond list.
        resolution: Distance bin width in Angstrom of the bond list.
        e_tol: Energy tolerance in eV between members of one basin.
        n_duplicates: Number of trials rejected as duplicates so far.
    """

    meta_key = "basin_key"
    """Metadata key under which the stage records the key of a survivor."""

    def __init__(
        self,
        cutoff: float = 5.0,
        resolution: float = 0.1,
        e_tol: float = 0.01,
        method: Literal["bondlist", "bliss", "local_bliss"] = "bondlist",
        bonds: BondRule | Mapping[str, Any] | None = None,
        *,
        reference_substrate: Any = None,
        substrate_color: Literal["wl", "cn", "element"] = "wl",
        include_hbonds: bool = True,
        hbond_min_angle: float | None = None,
        distinguish_inter_adsorbate_hbond: bool = False,
        detect_reconstruction: bool = False,
        substrate_bonds: Literal["reference", "actual"] = "reference",
        substrate_topology: Literal["none", "binding", "shell"] = "none",
        distance_mode: Literal["star", "edge"] = "star",
        bliss_method: Literal["bliss", "bliss_sparse", "nauty"] = "bliss",
        local_method: Literal["bliss", "nauty", "wl"] = "bliss",
        pair_overrides: Mapping[tuple[int, int], float] | None = None,
        tau_f: float | None = 0.08,
    ) -> None:
        """Store the key parameters and an empty basin table.

        Args:
            cutoff: Neighbor cutoff in Angstrom.
            resolution: Distance bin width in Angstrom of the coarse key.
            e_tol: Energy tolerance in eV; two keys that agree but whose
                energies differ by more are kept as distinct basins.
            method: ``"bondlist"`` hashes every pair within ``cutoff``
                (:func:`adsorption.base.canonical_key`). ``"bliss"`` uses the
                graphatoms canonical labelling of the full chemical-bond graph
                plus its rounded bond-length signature. ``"local_bliss"`` uses
                the two-level local bipartite-cut motif key
                (:func:`local_bliss_key`) together with an optional continuous
                intra-motif distance-fingerprint tolerance ``tau_f``.
            bonds: Bond perception of ``"bliss"`` or ``"local_bliss"``, as
                graphatoms' ``parse_bonds`` (see :func:`bliss_key`);
                ``None`` is the raw covalent-radius rule.
            reference_substrate: Clean reference substrate for
                ``method="local_bliss"``.
            substrate_color: Substrate coloring resolution for
                ``method="local_bliss"`` (``"wl"``, ``"cn"``, or ``"element"``).
            include_hbonds: Whether ``method="local_bliss"`` inserts virtual
                hydrogen-bond vertices.
            hbond_min_angle: Optional minimum ``D-H...A`` angle in degrees for
                hydrogen bonds when ``method="local_bliss"``.
            distinguish_inter_adsorbate_hbond: Distinguish inter-adsorbate from
                adsorbate-substrate hydrogen bonds in ``method="local_bliss"``.
            detect_reconstruction: Detect substrate reconstruction against
                ``reference_substrate`` when ``method="local_bliss"``.
            substrate_bonds: ``"reference"`` or ``"actual"`` substrate topology
                for ``method="local_bliss"``.
            substrate_topology: Substrate edge inclusion mode (``"none"``,
                ``"binding"``, or ``"shell"``) for ``method="local_bliss"``.
            distance_mode: ``"star"`` (default) or ``"edge"`` distance mode for
                ``method="bliss"``.
            bliss_method: ``"bliss"``, ``"bliss_sparse"``, or ``"nauty"``
                backend for ``method="bliss"``.
            local_method: ``"bliss"``, ``"nauty"``, or ``"wl"`` backend for
                ``method="local_bliss"``.
            pair_overrides: Optional element-pair covalent cutoff overrides
                for ``method="local_bliss"``.
            tau_f: Intra-motif continuous local distance-fingerprint tolerance
                in Angstrom for ``method="local_bliss"``; pass ``None`` to
                deduplicate by ``(motif_key, energy)`` alone.

        Raises:
            ValueError: If a parameter is invalid, ``method`` is unknown, or
                ``bonds`` is given with ``method="bondlist"``.
        """
        if method not in ("bondlist", "bliss", "local_bliss"):
            raise ValueError(
                "method must be 'bondlist', 'bliss', or 'local_bliss', "
                f"got {method!r}."
            )
        if bonds is not None and method == "bondlist":
            raise ValueError(
                "bonds only applies to method='bliss' or 'local_bliss'."
            )
        if substrate_color not in ("wl", "cn", "element"):
            raise ValueError(
                "substrate_color must be 'wl', 'cn', or 'element', "
                f"got {substrate_color!r}."
            )
        if tau_f is not None and (not np.isfinite(tau_f) or tau_f < 0.0):
            raise ValueError(
                f"tau_f must be non-negative or None, got {tau_f}."
            )
        self.method = method
        self.bonds = BondRule.from_config(bonds)
        if not np.isfinite(cutoff) or cutoff <= 0.0:
            raise ValueError(f"cutoff must be positive, got {cutoff}.")
        if not np.isfinite(resolution) or resolution <= 0.0:
            raise ValueError(f"resolution must be positive, got {resolution}.")
        if not np.isfinite(e_tol) or e_tol < 0.0:
            raise ValueError(f"e_tol must be non-negative, got {e_tol}.")
        self.cutoff = float(cutoff)
        self.resolution = float(resolution)
        self.e_tol = float(e_tol)
        self.hbond_min_angle = (
            None if hbond_min_angle is None else float(hbond_min_angle)
        )
        self.pair_overrides = (
            None
            if pair_overrides is None
            else {
                (min(int(a), int(b)), max(int(a), int(b))): float(cut)
                for (a, b), cut in pair_overrides.items()
            }
        )
        if method == "local_bliss" and reference_substrate is not None:
            self.reference_substrate = _cached_reference(
                reference_substrate,
                self.bonds,
                pair_overrides=self.pair_overrides,
            )
        else:
            self.reference_substrate = reference_substrate
        self.substrate_color: Literal["wl", "cn", "element"] = substrate_color
        self.include_hbonds = bool(include_hbonds)
        self.distinguish_inter_adsorbate_hbond = bool(
            distinguish_inter_adsorbate_hbond
        )
        self.detect_reconstruction = bool(detect_reconstruction)
        self.substrate_bonds: Literal["reference", "actual"] = substrate_bonds
        if substrate_topology not in ("none", "binding", "shell"):
            raise ValueError(
                "substrate_topology must be 'none', 'binding', or 'shell', "
                f"got {substrate_topology!r}."
            )
        self.substrate_topology: Literal["none", "binding", "shell"] = (
            substrate_topology
        )
        self.distance_mode: Literal["star", "edge"] = distance_mode
        self.bliss_method: Literal["bliss", "bliss_sparse", "nauty"] = (
            bliss_method
        )
        self.local_method: Literal["bliss", "nauty", "wl"] = local_method
        self.tau_f = None if tau_f is None else float(tau_f)
        self._basins: dict[str, list[float]] = {}
        self._fingerprints: dict[str, list[np.ndarray | None]] = {}
        self.n_duplicates = 0
        self._defer_dedup = False

    def deferred(self) -> BasinDeduplicator:
        """Return a shallow copy that computes keys without local pruning.

        Used by parallel workers so a tail deduplicator runs authoritatively
        in the single-writer driver process, guaranteeing serial parity.
        """
        import copy  # noqa: PLC0415

        clone = copy.copy(self)
        clone._defer_dedup = True
        return clone

    @property
    def n_seen(self) -> int:
        """Return the number of distinct basins seen so far."""
        return sum(len(energies) for energies in self._basins.values())

    @staticmethod
    def relaxed_structure(trial: Trial) -> tuple[Atoms, float | None]:
        """Return the relaxed structure of a trial and its energy.

        Args:
            trial: The trial.

        Returns:
            tuple[Atoms, float | None]: The relaxed structure (the placed one
            when no relaxation tier ran) and the relaxed energy, or ``None``
            when none is recorded.
        """
        atoms = trial.atoms.copy()
        relaxed = trial.meta.get("relaxed")
        if not isinstance(relaxed, Mapping):
            return atoms, None
        positions = np.asarray(relaxed.get("positions"), dtype=float)
        if positions.shape == atoms.positions.shape:
            atoms.set_positions(positions)
        energy = relaxed.get("energy")
        return atoms, (None if energy is None else float(energy))

    def basin_key(self, trial: Trial) -> str:
        """Return the coarse key of the relaxed structure."""
        atoms, _ = self.relaxed_structure(trial)
        return self._key(atoms, trial)

    def _resolve_n_substrate(self, atoms: Atoms, trial: Trial) -> int | None:
        """Resolve ``n_substrate`` from trial metadata, atoms.info, or ref."""
        n_clean = trial.meta.get("n_clean_substrate")
        if isinstance(n_clean, (int, np.integer)):
            return int(n_clean)
        n_sub = trial.meta.get("n_substrate")
        if isinstance(n_sub, (int, np.integer)):
            return int(n_sub)
        info_n = atoms.info.get(
            "n_clean_substrate", atoms.info.get("n_substrate")
        )
        if isinstance(info_n, (int, np.integer)):
            return int(info_n)
        if isinstance(self.reference_substrate, Atoms):
            return len(self.reference_substrate)
        ref = self.reference_substrate
        if ref is not None and hasattr(ref, "numbers"):
            return len(ref.numbers)
        return None

    def _key(self, atoms: Atoms, trial: Trial) -> str:
        """Return the key of one structure under the configured method."""
        if self.method == "local_bliss":
            return local_bliss_key(
                atoms,
                n_substrate=self._resolve_n_substrate(atoms, trial),
                reference_substrate=self.reference_substrate,
                substrate_color=self.substrate_color,
                include_hbonds=self.include_hbonds,
                hbond_min_angle=self.hbond_min_angle,
                distinguish_inter_adsorbate_hbond=(
                    self.distinguish_inter_adsorbate_hbond
                ),
                detect_reconstruction=self.detect_reconstruction,
                substrate_bonds=self.substrate_bonds,
                substrate_topology=self.substrate_topology,
                method=self.local_method,
                pair_overrides=self.pair_overrides,
                bonds=self.bonds,
            )
        if self.method == "bliss":
            # The substrate cache is keyed on the exact substrate bytes, so a
            # relaxed (moved) substrate simply misses it.
            n_substrate = trial.meta.get(
                "n_clean_substrate", trial.meta.get("n_substrate")
            )
            if not isinstance(n_substrate, int):
                n_substrate = None
            return bliss_key(
                atoms,
                resolution=self.resolution,
                n_substrate=n_substrate,
                bonds=self.bonds,
                distance_mode=self.distance_mode,
                method=self.bliss_method,
            )
        n_substrate = trial.meta.get("n_substrate")
        if isinstance(n_substrate, (int, np.integer)) and not isinstance(
            n_substrate, bool
        ):
            resolved_n = int(n_substrate)
        else:
            resolved_n = None
        return canonical_key(
            atoms,
            cutoff=self.cutoff,
            resolution=self.resolution,
            n_substrate=resolved_n,
        )

    def is_duplicate(
        self,
        key: str,
        energy: float | None,
        fingerprint_vec: np.ndarray | None = None,
    ) -> bool:
        """Return whether ``(key, energy, fingerprint_vec)`` repeats a basin.

        The basin is registered when it is new. Without an energy the key
        (and optional continuous fingerprint tolerance ``tau_f``) decides.

        Args:
            key: The coarse or motif hash.
            energy: The relaxed energy in eV, or ``None``.
            fingerprint_vec: Optional continuous distance fingerprint used when
                ``method="local_bliss"`` and ``tau_f is not None``.

        Returns:
            bool: True when the basin was already registered.
        """
        energies = self._basins.setdefault(key, [])
        fps = self._fingerprints.setdefault(key, [])
        use_fp = (
            self.method == "local_bliss"
            and self.tau_f is not None
            and fingerprint_vec is not None
        )
        if energy is None:
            for seen_fp in fps:
                if not use_fp or seen_fp is None:
                    return True
                assert self.tau_f is not None
                if float(np.max(np.abs(seen_fp - fingerprint_vec))) <= (
                    self.tau_f
                ):
                    return True
            energies.append(float("nan"))
            fps.append(
                None if fingerprint_vec is None else fingerprint_vec.copy()
            )
            return False
        for seen_e, seen_fp in zip(energies, fps, strict=True):
            e_match = np.isnan(seen_e) or abs(seen_e - energy) <= self.e_tol
            if not e_match:
                continue
            if not use_fp or seen_fp is None:
                return True
            assert self.tau_f is not None
            if float(np.max(np.abs(seen_fp - fingerprint_vec))) <= self.tau_f:
                return True
        energies.append(float(energy))
        fps.append(None if fingerprint_vec is None else fingerprint_vec.copy())
        return False

    def evaluate(self, trial: Trial) -> Verdict:
        """Accept a new basin and reject a repeated one.

        The key and energy of an accepted trial are stored in ``trial.meta``
        under ``"basin_key"`` and ``"relaxed_energy"`` when the metadata is
        writable, so the campaign runner can repeat the test across workers.

        Args:
            trial: The trial to judge.

        Returns:
            Verdict: Accepted with the reason ``"unique"`` for a new basin,
            rejected with ``"duplicate"`` otherwise; ``value`` is the relaxed
            energy when one is recorded.
        """
        atoms, energy = self.relaxed_structure(trial)
        key = self._key(atoms, trial)
        fp: np.ndarray | None = None
        if self.method == "local_bliss" and self.tau_f is not None:
            from adsorption.analysis.basins import fingerprint  # noqa: PLC0415

            n_sub = self._resolve_n_substrate(atoms, trial)
            if n_sub is not None and 0 < n_sub < len(atoms):
                fp = fingerprint(atoms, n_sub)
        if (
            not getattr(self, "_defer_dedup", False)
            and self.is_duplicate(key, energy, fingerprint_vec=fp)
        ):
            self.n_duplicates += 1
            return Verdict(False, energy, "duplicate", None)
        if isinstance(trial.meta, MutableMapping):
            trial.meta["basin_key"] = key
            if self.method == "local_bliss":
                trial.meta["motif_key"] = key
                if fp is not None:
                    trial.meta[BASIN_FINGERPRINT_META_KEY] = fp.tolist()
            if energy is not None:
                trial.meta["relaxed_energy"] = float(energy)
                trial.meta["basin_energy"] = float(energy)
        return Verdict(True, energy, "unique", None)

    def accepts(self, trial: Trial) -> bool:
        """Return whether the trial is a new basin.

        Args:
            trial: The trial to judge.

        Returns:
            bool: True when the basin had not been seen before.
        """
        return bool(self.evaluate(trial).accepted)

    def reset(self) -> None:
        """Forget every basin seen so far."""
        self._basins.clear()
        self._fingerprints.clear()
        self.n_duplicates = 0

    def signature(self) -> Mapping[str, Any]:
        """Return the parameters that identify this stage.

        Returns:
            Mapping[str, Any]: A JSON-serialisable description.
        """
        extra: dict[str, Any] = {}
        if self.method == "bliss":
            extra["bonds"] = dict(self.bonds.config)
        elif self.method == "local_bliss":
            extra["bonds"] = dict(self.bonds.config)
            extra["substrate_color"] = self.substrate_color
            extra["include_hbonds"] = self.include_hbonds
            extra["tau_f"] = self.tau_f
            if self.hbond_min_angle is not None:
                extra["hbond_min_angle"] = self.hbond_min_angle
            if self.substrate_topology != "none":
                extra["substrate_topology"] = self.substrate_topology
            if self.pair_overrides:
                extra["pair_overrides"] = {
                    f"{a},{b}": cut
                    for (a, b), cut in self.pair_overrides.items()
                }
        return {
            "kind": "basin_deduplicator",
            "cutoff": self.cutoff,
            "resolution": self.resolution,
            "e_tol": self.e_tol,
            "method": self.method,
            **extra,
        }
