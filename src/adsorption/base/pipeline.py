"""Compose process A and process B: generate, filter, record.

The pipeline evaluates the filters in the declared order and stops at the
first rejection. It records every verdict it saw, so the sidecar can attribute
a rejection to the tier that produced it.
"""

from __future__ import annotations

from bisect import bisect_right
import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from adsorption.base._base import (
    AdsorptionConfigurationGeneratorABC,
    FilterStage,
    Trial,
    Verdict,
)

__all__ = ["AdsorptionConfigurationPipeline", "Record", "evaluate_trial"]

_BATCH_SCREEN_SIZE = 512
"""Candidates screened per vectorized GeometryFilter KD-tree batch."""

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Record:
    """One trial with the verdicts it received.

    Attributes:
        trial: The generated trial.
        verdicts: The verdicts of the filters that were evaluated, in order.
        first_failed: Name of the first rejecting filter, or ``None``.
        result: The payload of the last verdict, e.g. an ``EvalResult``.
    """

    trial: Trial
    verdicts: tuple[Verdict, ...] = field(default_factory=tuple)
    first_failed: str | None = None
    result: Any | None = None


_REPORTED_EXCEPTIONS: set[tuple[str, str]] = set()


def _report_exception(
    filt: FilterStage,
    trial: Trial,
    error: Exception,
) -> None:
    """Log one filter exception, once per filter and exception type.

    A campaign can evaluate hundreds of millions of trials, and a relaxation
    that blows up on a few of them is expected (a very short anchor distance
    can push a Lennard-Jones step to non-finite coordinates). The first
    occurrence of every ``(filter, exception type)`` pair keeps its traceback
    so the failure stays diagnosable; later ones are logged at debug level so
    they cannot swamp the logs of a long run.

    Args:
        filt: The filter that raised.
        trial: The trial being evaluated.
        error: The exception that escaped the filter.
    """
    key = (type(filt).__name__, type(error).__name__)
    if key in _REPORTED_EXCEPTIONS:
        _LOG.debug(
            "Filter %s raised %s on candidate %s.",
            key[0],
            key[1],
            trial.index,
        )
        return
    _REPORTED_EXCEPTIONS.add(key)
    _LOG.warning(
        "Filter %s raised %s on candidate %s; the trial is rejected and the "
        "campaign continues (further %s/%s errors are logged at debug).",
        key[0],
        key[1],
        trial.index,
        key[0],
        key[1],
        exc_info=True,
    )


def evaluate_trial(
    trial: Trial,
    filters: Sequence[FilterStage],
) -> Record:
    """Evaluate one trial through an ordered filter chain.

    The chain stops at the first rejection, so a record never carries a
    verdict from a filter that did not run. This is the single-trial kernel
    shared by the in-process pipeline and by the filter actors of the runner.

    Args:
        trial: The generated trial.
        filters: Process B tiers, applied in order.

    Returns:
        Record: The trial with the verdicts that were evaluated.
    """
    verdicts: list[Verdict] = []
    first_failed: str | None = None
    for filt in filters:
        try:
            verdict = filt.evaluate(trial)
        except Exception as error:  # noqa: BLE001 - one bad trial must not
            # abort a campaign: a crashed relaxation (e.g. non-finite
            # coordinates from a very short anchor distance) is a rejection,
            # not a reason to stop the remaining candidates.
            _report_exception(filt, trial, error)
            verdict = Verdict(
                False,
                None,
                f"exception:{type(error).__name__}",
                None,
            )
        verdicts.append(verdict)
        if not verdict.accepted:
            first_failed = type(filt).__name__
            break
    return Record(
        trial=trial,
        verdicts=tuple(verdicts),
        first_failed=first_failed,
        result=verdicts[-1].detail if verdicts else None,
    )


class AdsorptionConfigurationPipeline:
    """Run a generator through an ordered filter chain.

    Attributes:
        generator: Process A.
        filters: Process B tiers, applied in order.
    """

    def __init__(
        self,
        generator: AdsorptionConfigurationGeneratorABC,
        filters: Sequence[FilterStage],
    ) -> None:
        """Store the generator and the filter chain.

        Args:
            generator: Process A.
            filters: Process B tiers; may be empty.
        """
        self.generator = generator
        self.filters = tuple(filters)

    def _can_batch_geometry(self) -> bool:
        """Return whether the leading stage supports zero-Atoms batching."""
        if not self.filters:
            return False
        lead = self.filters[0]
        if not callable(getattr(lead, "evaluate_positions_batch", None)):
            return False
        if not bool(getattr(self.generator, "_supports_batch_coords", False)):
            return False
        return (
            callable(getattr(self.generator, "_batch_coordinates", None))
            and callable(
                getattr(self.generator, "_build_from_positions", None)
            )
            and hasattr(self.generator, "_components")
            and hasattr(self.generator, "_offsets")
            and hasattr(self.generator, "substrate")
        )

    def _finish_after_first(
        self,
        trial: Trial,
        first_verdict: Verdict,
    ) -> Record:
        """Run stages ``filters[1:]`` on a trial that passed stage 0."""
        verdicts: list[Verdict] = [first_verdict]
        first_failed: str | None = None
        for filt in self.filters[1:]:
            try:
                verdict = filt.evaluate(trial)
            except Exception as error:  # noqa: BLE001 - isolate bad trial
                _report_exception(filt, trial, error)
                verdict = Verdict(
                    False,
                    None,
                    f"exception:{type(error).__name__}",
                    None,
                )
            verdicts.append(verdict)
            if not verdict.accepted:
                first_failed = type(filt).__name__
                break
        return Record(
            trial=trial,
            verdicts=tuple(verdicts),
            first_failed=first_failed,
            result=verdicts[-1].detail if verdicts else None,
        )

    def run_screened(
        self,
        start: int = 1,
        stop: int | None = None,
        *,
        materialize_rejected: bool = True,
        batch_size: int = _BATCH_SCREEN_SIZE,
    ) -> Iterator[Record | str]:
        """Yield records using the zero-Atoms batch geometric fast path.

        When the first filter implements ``evaluate_positions_batch`` (such as
        :class:`~adsorption.filters.GeometryFilter`) and the generator supports
        vectorized coordinate slices, all trials in each chunk are screened in
        a single KD-tree call without constructing :class:`ase.Atoms`.

        When ``materialize_rejected=False``, candidates rejected by the leading
        geometric stage yield only the rejecting filter name (``str``) without
        allocating ``Atoms`` or ``Trial`` objects at all.

        Args:
            start: First one-based index (inclusive).
            stop: Last one-based index (inclusive); the end when ``None``.
            materialize_rejected: Construct full :class:`Record` objects for
                leading-stage rejections when ``True``.
            batch_size: Candidates evaluated per vectorized batch.

        Yields:
            Record | str: Full :class:`Record`, or rejecting stage name when
            ``materialize_rejected=False``.
        """
        if not self._can_batch_geometry():
            for trial in self.generator.generate(start, stop):
                yield evaluate_trial(trial, self.filters)
            return

        gen: Any = self.generator
        lead: Any = self.filters[0]
        lead_name = type(lead).__name__
        record_key = bool(getattr(lead, "record_key", False))
        total = int(gen.n_candidates)
        first = int(start)
        last = total if stop is None else int(stop)
        if first < 1 or last > total:
            raise IndexError(
                f"interval must be in [1, {total}], got [{first}, {last}]."
            )
        if first > last:
            raise ValueError(f"start must not exceed stop, got {start}>{stop}.")

        sub = gen.substrate
        sub_pos = np.asarray(sub.positions, dtype=float)
        sub_nums = np.asarray(sub.numbers, dtype=int)
        cell = np.asarray(sub.cell.array, dtype=float)
        pbc = np.asarray(sub.pbc, dtype=bool)
        offsets = gen._offsets
        components = gen._components
        step = max(1, int(batch_size))

        position = bisect_right(offsets, first - 1) - 1
        cursor = first
        while cursor <= last:
            component = components[position]
            offset = int(offsets[position])
            comp_first = cursor - offset
            comp_last = min(int(component.n_candidates), last - offset)
            ads_nums = np.asarray(
                component.adsorbate.rigid.atoms.numbers, dtype=int
            )
            is_adaptive = bool(component.adsorbate.adaptive)
            for chunk_lo in range(comp_first, comp_last + 1, step):
                chunk_hi = min(chunk_lo + step - 1, comp_last)
                (
                    ads_pos_batch,
                    i_arr,
                    j_arr,
                    k_arr,
                    dist_arr,
                    d_lo_arr,
                    blocked_arr,
                    d_hi_arr,
                ) = gen._batch_coordinates(position, chunk_lo, chunk_hi)
                try:
                    verdicts = lead.evaluate_positions_batch(
                        sub_pos,
                        sub_nums,
                        cell,
                        pbc,
                        ads_pos_batch,
                        ads_nums,
                        blocked=blocked_arr if is_adaptive else None,
                    )
                except Exception:  # noqa: BLE001 - preserve exact per-trial errors
                    for local in range(chunk_lo, chunk_hi + 1):
                        trial = gen.trial(offset + local)
                        yield evaluate_trial(trial, self.filters)
                    continue

                for idx_loc, verdict0 in enumerate(verdicts):
                    if not verdict0.accepted:
                        if not materialize_rejected:
                            yield lead_name
                            continue
                        adaptive_meta: dict[str, Any] | None = None
                        if is_adaptive:
                            assert d_lo_arr is not None
                            assert blocked_arr is not None
                            assert d_hi_arr is not None
                            adaptive_meta = {
                                "d_mode": "adaptive",
                                "d_lo": float(d_lo_arr[idx_loc]),
                                "d_hi": float(d_hi_arr[idx_loc]),
                                "blocked": bool(blocked_arr[idx_loc]),
                            }
                        trial = gen._build_from_positions(
                            position,
                            int(i_arr[idx_loc]),
                            int(j_arr[idx_loc]),
                            int(k_arr[idx_loc]),
                            offset + chunk_lo + idx_loc,
                            ads_pos_batch[idx_loc],
                            float(dist_arr[idx_loc]),
                            adaptive_meta,
                        )
                        yield Record(
                            trial=trial,
                            verdicts=(verdict0,),
                            first_failed=lead_name,
                            result=verdict0.detail,
                        )
                        continue

                    adaptive_meta = None
                    if is_adaptive:
                        assert d_lo_arr is not None
                        assert blocked_arr is not None
                        assert d_hi_arr is not None
                        adaptive_meta = {
                            "d_mode": "adaptive",
                            "d_lo": float(d_lo_arr[idx_loc]),
                            "d_hi": float(d_hi_arr[idx_loc]),
                            "blocked": bool(blocked_arr[idx_loc]),
                        }
                    trial = gen._build_from_positions(
                        position,
                        int(i_arr[idx_loc]),
                        int(j_arr[idx_loc]),
                        int(k_arr[idx_loc]),
                        offset + chunk_lo + idx_loc,
                        ads_pos_batch[idx_loc],
                        float(dist_arr[idx_loc]),
                        adaptive_meta,
                    )
                    if record_key:
                        lead.record_canonical_key(trial)
                    yield self._finish_after_first(trial, verdict0)

            position += 1
            if position >= len(components):
                break
            cursor = int(offsets[position]) + 1

    def run(
        self,
        start: int = 1,
        stop: int | None = None,
    ) -> Iterator[Record]:
        """Yield the records of an index interval.

        Args:
            start: First one-based index (inclusive).
            stop: Last one-based index (inclusive); the end when ``None``.

        Yields:
            Record: One record per trial, in index order.
        """
        for item in self.run_screened(
            start, stop, materialize_rejected=True
        ):
            assert isinstance(item, Record)
            yield item

    def accepted(
        self,
        start: int = 1,
        stop: int | None = None,
    ) -> Iterator[Record]:
        """Yield only the records that survive every filter.

        Args:
            start: First one-based index (inclusive).
            stop: Last one-based index (inclusive); the end when ``None``.

        Yields:
            Record: The surviving records, in index order.
        """
        for item in self.run_screened(
            start, stop, materialize_rejected=False
        ):
            if isinstance(item, Record) and item.first_failed is None:
                yield item
