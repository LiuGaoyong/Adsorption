"""The campaign sidecars: storage policy, JSONL records and structures.

Split out of :mod:`adsorption.runner._run`, which re-exports every name.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.db import connect
from ase.io import write

from adsorption._json import to_jsonable
from adsorption.base import FilterStage, Trial
from adsorption.base.pipeline import Record

_RELAXED_META_KEY = "relaxed"
"""Metadata key of relaxed structures (mirrors ``RELAXED_META_KEY``)."""

_RECORD_MODES = ("all", "accepted", "none")
_COMPRESSIONS = ("none", "gzip")
_STRUCTURE_MODES = ("full", "adsorbate")


@dataclass(frozen=True)
class _Storage:
    """How the campaign writes its two sidecars.

    Attributes:
        records: Which trials reach ``records.jsonl``: every candidate
            (``"all"``), only the accepted ones (``"accepted"``, the default),
            or none (``"none"``).
        compression: ``"none"`` or ``"gzip"`` for the record stream.
        structures: ``"full"`` stores the whole accepted structure in the
            database, ``"adsorbate"`` (the default) stores only the adsorbate
            atoms and keeps the substrate size in the row data, which is what
            makes the database small: the substrate is identical for every
            row of a campaign. A structure whose substrate was moved by a
            relaxation tier (``fix_substrate=False``) is always stored
            whole, since its substrate is no longer the shared one.
        xyz: Also write the accepted structures as ``accepted.xyz``, one
            complete extended-XYZ frame per structure. The file is
            self-contained (it does not need the database or the
            configuration), which makes it the hand-over to the relaxation
            module ``adsorption-relax``.
    """

    records: str = "accepted"
    compression: str = "none"
    structures: str = "adsorbate"
    xyz: bool = False

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> _Storage:
        """Read and validate the ``storage`` node.

        Args:
            cfg: The campaign configuration.

        Returns:
            _Storage: The resolved policy.

        Raises:
            TypeError: If the node is not a mapping.
            ValueError: If a mode is unknown.
        """
        node = cfg.get("storage") or {}
        if not isinstance(node, Mapping):
            raise TypeError(f"storage must be a mapping, got {type(node)}.")
        records = str(node.get("records", "accepted")).strip().lower()
        compression = str(node.get("compression", "none")).strip().lower()
        structures = str(node.get("structures", "adsorbate")).strip().lower()
        for name, value, allowed in (
            ("storage.records", records, _RECORD_MODES),
            ("storage.compression", compression, _COMPRESSIONS),
            ("storage.structures", structures, _STRUCTURE_MODES),
        ):
            if value not in allowed:
                raise ValueError(
                    f"Unknown {name}: {value!r}; expected one of {allowed}."
                )
        xyz = bool(node.get("xyz", False))
        return cls(records, compression, structures, xyz)

    def wants(self, first_failed: str | None) -> bool:
        """Return whether a record reaches the JSONL sidecar.

        Args:
            first_failed: The rejecting stage of the record, or ``None``.

        Returns:
            bool: True when the record is written.
        """
        if self.records == "all":
            return True
        if self.records == "accepted":
            return first_failed is None
        return False


def _open_text(path: Path, compression: str):
    """Open a text stream, optionally gzip-compressed."""
    if compression == "gzip":
        return gzip.open(path, "wt", encoding="utf-8")
    return path.open("w", encoding="utf-8")

def _jsonable(value: Any) -> Any:
    """Convert NumPy and non-finite values into JSON-safe objects."""
    return to_jsonable(value)


def _detail_payload(detail: Any) -> Any:
    """Return a compact JSON-safe verdict detail."""
    if detail is None:
        return None
    if isinstance(detail, (Mapping, list, tuple)):
        return _jsonable(detail)
    payload: dict[str, Any] = {"type": type(detail).__name__}
    converged = getattr(detail, "converged", None)
    if converged is not None:
        payload["converged"] = bool(converged)
    return payload


def _record_line(record: Record, filters: Sequence[FilterStage]) -> str:
    """Return the JSONL line of one record."""
    payload = _record_payload(record, filters)
    return json.dumps(payload, ensure_ascii=False) + "\n"


def _record_payload(
    record: Record,
    filters: Sequence[FilterStage],
) -> dict[str, Any]:
    """Return the JSONL payload of one pipeline record."""
    meta = {
        key: value
        for key, value in record.trial.meta.items()
        if key != _RELAXED_META_KEY
    }
    return {
        "index": int(record.trial.index),
        "meta": _jsonable(meta),
        "first_failed": record.first_failed,
        "verdicts": [
            {
                "filter": type(filt).__name__,
                "accepted": bool(verdict.accepted),
                "value": _jsonable(verdict.value),
                "reason": verdict.reason,
                "detail": _detail_payload(verdict.detail),
            }
            for filt, verdict in zip(filters, record.verdicts)
        ],
    }


def _accepted_atoms(record: Record) -> Atoms | None:
    """Return the accepted structure of one record, or ``None``.

    Args:
        record: The evaluated record.

    Returns:
        Atoms | None: A copy of the accepted trial, or ``None`` when the
        record was rejected.
    """
    if record.first_failed is not None:
        return None
    atoms = record.trial.atoms.copy()
    atoms.calc = None
    meta = record.trial.meta
    relaxed = meta.get(_RELAXED_META_KEY)
    moved = False
    if isinstance(relaxed, Mapping):
        # The last relaxation tier left its relaxed structure; persist that
        # rather than the placed starting point.
        positions = np.asarray(relaxed.get("positions"), dtype=float)
        if positions.shape == atoms.positions.shape:
            n_substrate = int(record.trial.natoms_substrate)
            shift = positions[:n_substrate] - atoms.positions[:n_substrate]
            moved = bool(np.abs(shift).max() > _SUBSTRATE_TOLERANCE)
            atoms.set_positions(positions)
    atoms.info = _provenance(meta, record.trial.index)
    if moved:
        atoms.info[_SUBSTRATE_MOVED] = True
    return atoms


_SUBSTRATE_MOVED = "substrate_moved"
"""``info`` flag of an accepted structure whose substrate was relaxed."""

_SUBSTRATE_TOLERANCE = 1e-8
"""Substrate displacement, in Angstrom, above which it counts as moved."""


def _adsorbate_only(atoms: Atoms, storage: _Storage) -> bool:
    """Return whether only the adsorbate atoms of a structure are stored.

    The ``"adsorbate"`` policy relies on the substrate being identical for
    every row. A relaxation tier that frees the substrate breaks that, so
    such a structure is stored whole whatever the policy says; dropping its
    substrate would pair the relaxed adsorbate with the unrelaxed surface.
    """
    return storage.structures == "adsorbate" and not atoms.info.get(
        _SUBSTRATE_MOVED, False
    )


def _provenance(meta: Mapping[str, Any], index: int) -> dict[str, Any]:
    """Return the row data that identifies one accepted structure."""
    data: dict[str, Any] = {
        "index": int(index),
        "site": int(meta.get("site", 0)),
        "conformer": int(meta.get("conformer", 0)),
        "i": int(meta.get("i", 0)),
        "j": int(meta.get("j", 0)),
        "k": int(meta.get("k", 0)),
        "distance": float(meta.get("distance", 0.0)),
    }
    if "draw" in meta:
        # Independent random placement: the draw replaces the grid indices.
        data["draw"] = int(meta["draw"])
    energy = meta.get("relaxed_energy")
    if energy is not None:
        data["relaxed_energy"] = float(energy)
    if "n_clean_substrate" in meta and meta["n_clean_substrate"] is not None:
        data["n_clean_substrate"] = int(meta["n_clean_substrate"])
    if "adsorbate_groups" in meta and meta["adsorbate_groups"] is not None:
        groups = [
            [int(i) for i in grp] for grp in meta["adsorbate_groups"]
        ]
        data["adsorbate_groups_json"] = json.dumps(
            groups, separators=(",", ":")
        )
    return data


def _compact_row(
    record: Record,
    storage: _Storage,
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | Atoms,
    dict[str, Any],
] | None:
    """Return a compact accepted-structure payload without copying the slab.

    When ``storage.structures == "adsorbate"`` and the substrate stayed
    fixed, returns ``((numbers, positions, cell, pbc), data)`` for the
    adsorbate atoms only, skipping both the full-slab ``Atoms.copy()`` and
    ASE object pickling across worker processes. When the full structure is
    required, returns ``(atoms, data)``.
    """
    if record.first_failed is not None:
        return None
    trial = record.trial
    meta = trial.meta
    atoms = trial.atoms
    n_substrate = int(trial.natoms_substrate)
    n_adsorbate = int(trial.natoms_adsorbate)
    relaxed = meta.get(_RELAXED_META_KEY)
    positions: np.ndarray | None = None
    moved = False
    if isinstance(relaxed, Mapping):
        raw_pos = np.asarray(relaxed.get("positions"), dtype=float)
        if raw_pos.shape == atoms.positions.shape:
            positions = raw_pos
            if n_substrate > 0:
                shift = raw_pos[:n_substrate] - atoms.positions[:n_substrate]
                moved = bool(np.abs(shift).max() > _SUBSTRATE_TOLERANCE)
    data = _provenance(meta, trial.index)
    data["n_substrate"] = n_substrate
    if storage.structures == "adsorbate" and not moved:
        data["natoms_adsorbate"] = n_adsorbate
        ads_pos = (
            np.array(positions[-n_adsorbate:], dtype=float, copy=True)
            if positions is not None
            else np.array(
                atoms.positions[-n_adsorbate:], dtype=float, copy=True
            )
        )
        ads_num = np.array(
            atoms.numbers[-n_adsorbate:], dtype=np.int64, copy=True
        )
        cell = np.array(atoms.cell.array, dtype=float, copy=True)
        pbc = np.array(atoms.pbc, dtype=bool, copy=True)
        return (ads_num, ads_pos, cell, pbc), data
    stored = atoms.copy()
    stored.calc = None
    if positions is not None:
        stored.set_positions(positions)
    stored.info = {}
    return stored, data


def _materialize_atoms(
    payload: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | Atoms,
) -> Atoms:
    """Turn a compact tuple or ``Atoms`` into an :class:`ase.Atoms`."""
    if isinstance(payload, Atoms):
        return payload
    numbers, positions, cell, pbc = payload
    return Atoms(numbers=numbers, positions=positions, cell=cell, pbc=pbc)


def _row_payload(
    atoms: Atoms,
    trial: Trial,
    storage: _Storage,
) -> tuple[Atoms, dict[str, Any]]:
    """Return the atoms and the data row that the database stores.

    Args:
        atoms: The accepted structure.
        trial: The trial it came from.
        storage: The structure policy.

    Returns:
        tuple[Atoms, dict[str, Any]]: The atoms to store (the adsorbate only
        when the policy says so) and the row data.
    """
    data = _provenance(trial.meta, trial.index)
    n_substrate = int(trial.natoms_substrate)
    data["n_substrate"] = n_substrate
    if not _adsorbate_only(atoms, storage):
        stored = atoms.copy()
        stored.info = {}
        return stored, data
    n_adsorbate = int(trial.natoms_adsorbate)
    data["natoms_adsorbate"] = n_adsorbate
    stored = atoms[-n_adsorbate:]
    stored.info = {}
    return stored, data


def _placement_info(generator: Any) -> dict[str, Any]:
    """Return the campaign-level entries of every extended-XYZ frame.

    ``sampling`` is ``"product"`` (with the name of the direction ``grid``)
    or ``"random"`` (with the ``seed``).
    """
    from adsorption.generate import (  # noqa: PLC0415
        RandomConfigurationGenerator,
    )

    if isinstance(generator, RandomConfigurationGenerator):
        return {"sampling": "random", "seed": int(generator.seed)}
    grid = str(generator.sampling.signature().get("grid", ""))
    return {"sampling": "product", "grid": grid}


def _row_to_xyz_frame(
    row: Any,
    substrate: Atoms,
    n_substrate: int,
    extra: Mapping[str, Any],
) -> Atoms:
    """Reconstruct one complete extended-XYZ frame from a database row."""
    stored = row.toatoms()
    data = dict(row.key_value_pairs)
    if "natoms_adsorbate" in data:
        atoms = substrate.copy()
        atoms.extend(stored)
    else:
        atoms = stored
    atoms.calc = None
    atoms.constraints = []
    info = {
        key: value
        for key, value in data.items()
        if key
        not in {
            "natoms_adsorbate",
            "relaxed_energy",
            "adsorbate_groups_json",
        }
    }
    info["n_substrate"] = int(data.get("n_substrate", n_substrate))
    if "adsorbate_groups_json" in data:
        info["adsorbate_groups"] = str(data["adsorbate_groups_json"])
    if "relaxed_energy" in data:
        info["lj_energy"] = float(data["relaxed_energy"])
    info.update(extra)
    atoms.info = info
    return atoms


def _write_xyz(
    database: Path,
    path: Path,
    substrate: Atoms,
    extra: Mapping[str, Any],
) -> int:
    """Stream accepted structures as complete extended-XYZ frames.

    Every frame holds the substrate atoms first and the adsorbate after
    them. Frames are streamed one at a time in candidate-index order so
    peak memory stays O(1) even for tens of thousands of accepted structures.

    Args:
        database: The merged accepted-structure database.
        path: The extended-XYZ file to write.
        substrate: The substrate of the campaign.
        extra: Campaign-level entries added to every frame.

    Returns:
        int: The number of frames written.
    """
    path.unlink(missing_ok=True)
    n_substrate = len(substrate)
    if not (database.exists() and database.stat().st_size > 0):
        path.touch()
        return 0
    order: list[tuple[int, int]] = []
    already_ordered = True
    last_index: int | None = None
    with connect(str(database), use_lock_file=False) as source:  # type: ignore[attr-defined]
        for row in source.select(columns=["id", "key_value_pairs"]):  # type: ignore[arg-type]
            idx = int(row.key_value_pairs.get("index", 0))
            if last_index is not None and idx < last_index:
                already_ordered = False
            last_index = idx
            order.append((idx, int(row.id)))
        if not order:
            path.touch()
            return 0
        with path.open("w", encoding="utf-8") as stream:
            if already_ordered:
                for row in source.select():
                    frame = _row_to_xyz_frame(
                        row, substrate, n_substrate, extra
                    )
                    write(stream, frame, format="extxyz")
            else:
                order.sort(key=lambda item: item[0])
                for _, row_id in order:
                    row = source.get(id=row_id)
                    frame = _row_to_xyz_frame(
                        row, substrate, n_substrate, extra
                    )
                    write(stream, frame, format="extxyz")
    return len(order)
