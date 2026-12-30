"""Driver-side deduplication across joblib chunks and Ray actors.

Split out of :mod:`adsorption.runner._run`, which re-exports every name.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np

from adsorption.base import FilterStage
from adsorption.dedup import (
    BASIN_ENERGY_META_KEY,
    BASIN_FINGERPRINT_META_KEY,
    BasinDeduplicator,
    TrialDeduplicator,
)

class _GlobalDedup:
    """Driver-side deduplication across workers and actors.

    A :class:`~adsorption.dedup.TrialDeduplicator` or
    :class:`~adsorption.dedup.BasinDeduplicator` in the filter chain only sees
    the trials of its own joblib chunk or Ray actor. This helper repeats the
    test in the driver: it consumes the record payloads in candidate-index
    order and turns an accepted trial whose key (``meta["canonical_key"]`` or
    ``meta["basin_key"]``) was already written into a ``"duplicate"``
    rejection attributed to the first deduplicating stage that matches. The
    basin stage also applies its energy tolerance to ``meta["relaxed_energy"]``.

    Attributes:
        stages: The deduplicating stages of the chain, in chain order.
        n_duplicates: Number of accepted payloads rejected by this pass.
    """

    def __init__(self, stages: Sequence[Any]) -> None:
        """Store the stages and an empty key table per stage."""
        self.stages = tuple(stages)
        self.n_duplicates = 0
        self.n_by_stage: Counter[str] = Counter()
        self._seen: list[dict[str, list[float]]] = [{} for _ in self.stages]
        self._fingerprints: list[dict[str, list[np.ndarray | None]]] = [
            {} for _ in self.stages
        ]

    @property
    def stage_name(self) -> str:
        """Return the class name of the first deduplicating stage."""
        return type(self.stages[0]).__name__

    @classmethod
    def from_filters(
        cls,
        filters: Sequence[FilterStage],
    ) -> _GlobalDedup | None:
        """Return a global pass when the chain holds a deduplicating stage."""
        # A chain may hold several stages that write the same metadata key
        # (a basin deduplicator after each relaxation tier). The key that
        # survives in the record is the one of the last such stage, so the
        # global pass repeats that stage, with its tolerance.
        latest: dict[str, Any] = {}
        for filt in filters:
            if isinstance(filt, (TrialDeduplicator, BasinDeduplicator)):
                latest[filt.meta_key] = filt
        stages = list(latest.values())
        return cls(stages) if stages else None

    def _repeats(
        self,
        position: int,
        key: str,
        energy: float | None,
        fingerprint: np.ndarray | None = None,
    ) -> bool:
        """Register ``(key, energy, fingerprint)`` for one stage."""
        stage = self.stages[position]
        energies = self._seen[position].setdefault(key, [])
        if not isinstance(stage, BasinDeduplicator):
            if energies:
                return True
            energies.append(float("nan"))
            return False
        fps = self._fingerprints[position].setdefault(key, [])
        use_fp = (
            stage.method == "local_bliss"
            and stage.tau_f is not None
            and fingerprint is not None
        )
        if energy is None:
            for seen_fp in fps:
                if not use_fp or seen_fp is None:
                    return True
                assert stage.tau_f is not None
                if float(np.max(np.abs(seen_fp - fingerprint))) <= stage.tau_f:
                    return True
            energies.append(float("nan"))
            fps.append(None if fingerprint is None else fingerprint.copy())
            return False
        for index, seen in enumerate(energies):
            if not (math.isnan(seen) or abs(seen - energy) <= stage.e_tol):
                continue
            seen_fp = fps[index] if index < len(fps) else None
            if not use_fp or seen_fp is None:
                return True
            assert stage.tau_f is not None
            if float(np.max(np.abs(seen_fp - fingerprint))) <= stage.tau_f:
                return True
        energies.append(float(energy))
        fps.append(None if fingerprint is None else fingerprint.copy())
        return False

    def apply(self, payload: dict[str, Any]) -> bool:
        """Register one record payload and rewrite it when it is a duplicate.

        Args:
            payload: A JSONL record payload, mutated in place.

        Returns:
            bool: True when the payload was turned into a duplicate.
        """
        if payload.get("first_failed") is not None:
            return False
        meta = payload.get("meta", {})
        energy = meta.get(BASIN_ENERGY_META_KEY, meta.get("relaxed_energy"))
        energy = None if energy is None else float(energy)
        raw_fp = meta.get(BASIN_FINGERPRINT_META_KEY)
        fingerprint = (
            None
            if raw_fp is None
            else np.asarray(raw_fp, dtype=float)
        )
        for position, stage in enumerate(self.stages):
            key = meta.get(stage.meta_key)
            if key is None:
                continue
            if not self._repeats(position, str(key), energy, fingerprint):
                continue
            self.n_duplicates += 1
            name = type(stage).__name__
            self.n_by_stage[name] += 1
            payload["first_failed"] = name
            for verdict in reversed(payload.get("verdicts", [])):
                if verdict.get("filter") == name:
                    verdict["accepted"] = False
                    verdict["reason"] = "duplicate"
                    break
            return True
        return False
