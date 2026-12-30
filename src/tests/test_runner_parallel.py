# ruff: noqa D103 D101 E501
"""Tests of the parallel runner engines and the filter actors."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.db import connect

from adsorption.base import (
    AdsorptionConfigurationFilterABC,
    Trial,
    Verdict,
)
from adsorption.base.pipeline import AdsorptionConfigurationPipeline
from adsorption.runner import _run
from adsorption.runner._run import (
    _FilterActor,
    _ray_available,
    _resolve_engine,
    run_config,
)


from helpers import CountingGenerator

class _Even(AdsorptionConfigurationFilterABC):
    """Accept even candidate indices."""

    def _evaluate(self, trial: Trial) -> Verdict:
        return Verdict(trial.index % 2 == 0, float(trial.index), "even")


class _AboveTwo(AdsorptionConfigurationFilterABC):
    """Accept candidates with an index above two."""

    def _evaluate(self, trial: Trial) -> Verdict:
        return Verdict(trial.index > 2, float(trial.index), "gt2")


def test_filter_actor_matches_the_pipeline() -> None:
    filters = [_Even(), _AboveTwo()]
    actor = _FilterActor(filters)
    pipeline = AdsorptionConfigurationPipeline(
        CountingGenerator(5),
        filters,
    )
    for record, trial in zip(pipeline.run(), CountingGenerator(5)):
        result = actor.evaluate(trial)
        assert result.payload["index"] == record.trial.index
        assert result.payload["first_failed"] == record.first_failed
        assert len(result.payload["verdicts"]) == len(record.verdicts)
        if record.first_failed is None:
            assert isinstance(result.atoms, Atoms)
            assert result.atoms.info["index"] == record.trial.index
        else:
            assert result.atoms is None


def test_resolve_engine_follows_availability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_run, "_ray_available", lambda: False)
    assert _resolve_engine("auto", 2) == "joblib"
    assert _resolve_engine("auto", 1) == "serial"
    assert _resolve_engine("joblib", 1) == "serial"
    monkeypatch.setattr(_run, "_ray_available", lambda: True)
    assert _resolve_engine("auto", 2) == "ray"
    assert _resolve_engine("ray", 2) == "ray"


def test_resolve_engine_requires_ray(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_run, "_ray_available", lambda: False)
    with pytest.raises(ImportError):
        _resolve_engine("ray", 2)


def test_resolve_engine_rejects_unknown_names() -> None:
    with pytest.raises(ValueError):
        _resolve_engine("unknown_engine", 2)


def test_multiprocessing_worker_pool_matches_serial(tmp_path: Path) -> None:
    cfg = _config()
    serial = run_config(cfg, output=tmp_path / "serial", n_jobs=1)
    mp_res = run_config(
        cfg,
        output=tmp_path / "mp",
        n_jobs=2,
        engine="multiprocessing",
    )
    assert mp_res.engine == "multiprocessing"
    assert mp_res.n_actors == 2
    assert mp_res.total == serial.total == 4
    assert mp_res.accepted == serial.accepted == 4
    assert (tmp_path / "serial" / "records.jsonl").read_bytes() == (
        tmp_path / "mp" / "records.jsonl"
    ).read_bytes()
    assert _db_rows(tmp_path / "serial" / "accepted.db") == _db_rows(
        tmp_path / "mp" / "accepted.db"
    )


def _config(parallel: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "substrate": {
            "_target_": "ase.build.fcc111",
            "symbol": "Cu",
            "size": [2, 2, 2],
            "vacuum": 8.0,
            "orthogonal": True,
            "periodic": True,
        },
        "adsorbate": {
            "_target_": "ase.build.molecule",
            "name": "CO",
            "conformers": "none",
        },
        "sites": [[4], [5]],
        "protocol": {
            "n_oa": 2,
            "n_rot": 1,
            "n_d": 1,
            "d_min": 2.0,
            "d_max": 2.0,
        },
        "filters": [],
        "budget": {"max_candidates": 100},
        "parallel": {"n_jobs": 2, "backend": "loky", **(parallel or {})},
    }


def _db_rows(path: Path) -> list[tuple[Any, ...]]:
    """Return a comparable snapshot of an accepted-structure database."""
    with connect(str(path)) as db:
        return [
            (
                int(row.key_value_pairs["index"]),
                row.toatoms().numbers.tobytes(),
                np.round(row.toatoms().positions, 6).tobytes(),
                sorted(row.key_value_pairs.items()),
            )
            for row in db.select()
        ]


def test_joblib_matches_serial(tmp_path: Path) -> None:
    cfg = _config()
    serial = run_config(cfg, output=tmp_path / "serial", n_jobs=1)
    parallel = run_config(
        cfg,
        output=tmp_path / "parallel",
        n_jobs=2,
        engine="joblib",
    )
    assert serial.engine == "serial"
    assert parallel.engine == "joblib"
    assert parallel.n_actors == 0
    assert serial.total == parallel.total == 4
    assert serial.accepted == parallel.accepted == 4
    assert (tmp_path / "serial" / "records.jsonl").read_bytes() == (
        tmp_path / "parallel" / "records.jsonl"
    ).read_bytes()
    assert _db_rows(tmp_path / "serial" / "accepted.db") == _db_rows(
        tmp_path / "parallel" / "accepted.db"
    )


@pytest.mark.filterwarnings("ignore")
def test_ray_matches_serial(tmp_path: Path) -> None:
    if not _ray_available():
        pytest.skip("ray is not installed")
    cfg = _config()
    serial = run_config(cfg, output=tmp_path / "serial", n_jobs=1)
    parallel = run_config(
        cfg,
        output=tmp_path / "ray",
        n_jobs=2,
        engine="ray",
    )
    assert parallel.engine == "ray"
    assert parallel.n_actors == 2
    assert parallel.total == serial.total == 4
    assert parallel.accepted == serial.accepted == 4
    assert (tmp_path / "serial" / "records.jsonl").read_bytes() == (
        tmp_path / "ray" / "records.jsonl"
    ).read_bytes()
    assert _db_rows(tmp_path / "serial" / "accepted.db") == _db_rows(
        tmp_path / "ray" / "accepted.db"
    )


def _dedup_config() -> dict[str, Any]:
    """A single O atom sampled on SO(3): every orientation is the same
    structure, so each ``(direction, distance)`` pair has ``n_rot - 1``
    duplicates that straddle chunk and actor boundaries."""
    cfg = _config({"chunk_factor": 4})
    cfg["adsorbate"] = {
        "_target_": "ase.Atoms",
        "symbols": "O",
        "conformers": "none",
    }
    cfg["sites"] = [[4]]
    cfg["protocol"] = {
        "n_oa": 8,
        "n_rot": 4,
        "n_d": 2,
        "d_min": 2.0,
        "d_max": 3.0,
        "orientation_kind": "so3",
    }
    cfg["filters"] = [
        {"_target_": "adsorption.dedup.TrialDeduplicator", "cutoff": 4.0}
    ]
    return cfg


def _assert_global_dedup(
    tmp_path: Path,
    serial,
    parallel,
    name: str,
    *,
    crosses_workers: bool = True,
) -> None:
    """Compare a parallel deduplicated run with the serial one.

    ``crosses_workers`` states that duplicates are known to straddle the
    workers, so the driver pass must have rejected some. That holds for
    joblib, whose chunks are fixed index intervals. A Ray pool hands every
    trial to whichever actor is free, so the split depends on timing: with
    two equally fast actors the trials alternate, every duplicate group
    (stride ``n_d = 2``) stays inside one actor and the driver pass has
    nothing left to reject. The outputs are the same either way.
    """
    assert serial.total == parallel.total == 64
    assert serial.accepted == parallel.accepted == 16
    assert parallel.first_failed["TrialDeduplicator"] == 48
    assert (tmp_path / "serial" / "records.jsonl").read_bytes() == (
        tmp_path / name / "records.jsonl"
    ).read_bytes()
    assert _db_rows(tmp_path / "serial" / "accepted.db") == _db_rows(
        tmp_path / name / "accepted.db"
    )
    summary = json.loads((tmp_path / name / "summary.json").read_text())
    if crosses_workers:
        assert summary["n_duplicates_global"] > 0
    else:
        assert 0 <= summary["n_duplicates_global"] <= 48


def test_joblib_deduplicates_across_chunks(tmp_path: Path) -> None:
    cfg = _dedup_config()
    serial = run_config(cfg, output=tmp_path / "serial", n_jobs=1)
    parallel = run_config(
        cfg, output=tmp_path / "joblib", n_jobs=4, engine="joblib"
    )
    _assert_global_dedup(tmp_path, serial, parallel, "joblib")


@pytest.mark.filterwarnings("ignore")
def test_ray_deduplicates_across_actors(tmp_path: Path) -> None:
    if not _ray_available():
        pytest.skip("ray is not installed")
    cfg = _dedup_config()
    serial = run_config(cfg, output=tmp_path / "serial", n_jobs=1)
    parallel = run_config(
        cfg, output=tmp_path / "ray", n_jobs=2, engine="ray"
    )
    _assert_global_dedup(
        tmp_path, serial, parallel, "ray", crosses_workers=False
    )


@pytest.mark.parametrize("split", ["alternate", "pairs"])
def test_driver_pass_deduplicates_any_actor_split(split: str) -> None:
    """The driver pass gives the serial result however actors share trials.

    This is the deterministic counterpart of the Ray test: two filter actors
    receive the trials in a fixed pattern. ``alternate`` keeps every
    duplicate group inside one actor (nothing is left for the driver);
    ``pairs`` splits every group over both actors (the driver must reject).
    """
    cfg = _dedup_config()
    generator, _ = _run._build_generator(cfg)
    actors = [
        _FilterActor(_run._build_filters(cfg)),
        _FilterActor(_run._build_filters(cfg)),
    ]
    dedup = _run._GlobalDedup.from_filters(_run._build_filters(cfg))
    assert dedup is not None
    accepted = 0
    for trial in generator.generate():
        position = int(trial.index) - 1
        owner = position % 2 if split == "alternate" else (position // 2) % 2
        payload = actors[owner].evaluate(trial).payload
        dedup.apply(payload)
        accepted += payload["first_failed"] is None
    assert accepted == 16
    if split == "alternate":
        assert dedup.n_duplicates == 0
    else:
        assert dedup.n_duplicates > 0


def test_relaxed_substrate_is_stored_whole(tmp_path: Path) -> None:
    """The adsorbate-only policy must not drop a relaxed substrate."""
    from ase.io import read

    cfg = _config()
    cfg["sites"] = [[4]]
    cfg["protocol"] = {"n_oa": 4, "n_rot": 1, "n_d": 2, "d_max": 3.0}
    cfg["filters"] = [
        {
            "_target_": "adsorption.filters.LennardJonesEnergyFilter",
            "e_cut": 1.0e6,
            "max_steps": 5,
            "fmax": 0.05,
            "fix_substrate": False,
            "fix_adsorbate_bonds": False,
            "reject_on_unconverged": False,
        }
    ]
    frames = {}
    for mode in ("full", "adsorbate"):
        cfg["storage"] = {"structures": mode, "xyz": True}
        summary = run_config(cfg, output=tmp_path / mode, n_jobs=1)
        assert summary.accepted > 0
        frames[mode] = read(str(tmp_path / mode / "accepted.xyz"), index=":")
    generator, _ = _run._build_generator(cfg)
    n_substrate = len(generator.substrate)
    moved = False
    for whole, stored in zip(frames["full"], frames["adsorbate"]):
        assert np.allclose(whole.positions, stored.positions, atol=1e-6)
        shift = whole.positions[:n_substrate] - generator.substrate.positions
        moved = moved or bool(np.abs(shift).max() > 1e-3)
    assert moved


def test_build_cases_renders_from_the_manifest_alone(tmp_path: Path) -> None:
    """A fresh clone has no case directory; the manifest must be enough."""
    import importlib.util

    import yaml

    script = Path(__file__).resolve().parents[2] / "examples" / "build_cases.py"
    if not script.exists():
        pytest.skip("the examples are not part of this checkout")
    spec = importlib.util.spec_from_file_location("build_cases", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    manifest = {
        "layout": "multi",
        "adsorbates": {"CO": "[C-]#[O+]", "H2O": "O"},
        "systems": {
            "A": {"substrate": "structures/a.xyz", "sites": "auto"},
            "B": {
                "substrate": "structures/b.xyz",
                "sites": "auto",
                "adsorbates": ["CO"],
            },
        },
    }
    (tmp_path / "manifest.yaml").write_text(yaml.safe_dump(manifest))
    (tmp_path / "template.yaml").write_text(yaml.safe_dump({"start": 1}))
    arguments = [
        str(tmp_path / "manifest.yaml"),
        str(tmp_path / "template.yaml"),
    ]
    assert module.main([*arguments, "--check"]) == 1
    assert not (tmp_path / "A").exists()
    assert module.main(arguments) == 0
    rendered = sorted(
        str(path.relative_to(tmp_path)) for path in tmp_path.rglob("run.yaml")
    )
    assert rendered == ["A/CO/run.yaml", "A/H2O/run.yaml", "B/CO/run.yaml"]
    assert module.main([*arguments, "--check"]) == 0


def test_storage_policy_accepted_only_and_adsorbate(tmp_path: Path) -> None:
    """The record and structure policies shrink both sidecars."""
    cfg = _config()
    cfg["filters"] = [{"_target_": "helpers.EvenFilter"}]
    cfg["storage"] = {
        "records": "accepted",
        "compression": "gzip",
        "structures": "adsorbate",
    }
    summary = run_config(cfg, output=tmp_path / "out", n_jobs=1)
    assert summary.accepted == 2
    assert (tmp_path / "out" / "records.jsonl.gz").exists()
    assert not (tmp_path / "out" / "records.jsonl").exists()
    import gzip

    with gzip.open(tmp_path / "out" / "records.jsonl.gz", "rt") as stream:
        assert len(stream.readlines()) == 2
    with connect(str(tmp_path / "out" / "accepted.db")) as db:
        rows = list(db.select())
        assert len(rows) == 2
        first = rows[0].toatoms()
        assert len(first) == 2  # the CO adsorbate only
        assert rows[0].key_value_pairs["n_substrate"] == 8
        assert "index" in rows[0].key_value_pairs


def test_global_dedup_local_bliss_respects_tau_f() -> None:
    """The parallel basin pass honors local-BLISS fingerprint tolerance."""
    from adsorption.dedup import BASIN_FINGERPRINT_META_KEY, BasinDeduplicator

    stage = BasinDeduplicator(
        method="local_bliss", e_tol=0.05, tau_f=0.1
    )
    dedup = _run._GlobalDedup([stage])
    assert dedup is not None

    def payload(index: int, fp: list[float]) -> dict[str, Any]:
        return {
            "index": index,
            "meta": {
                "basin_key": "motif",
                "motif_key": "motif",
                "relaxed_energy": -1.0,
                BASIN_FINGERPRINT_META_KEY: fp,
            },
            "first_failed": None,
            "verdicts": [
                {
                    "filter": "BasinDeduplicator",
                    "accepted": True,
                    "value": -1.0,
                    "reason": "unique",
                    "detail": None,
                }
            ],
        }

    assert dedup.apply(payload(1, [0.0, 0.0])) is False
    # Same key and energy, fingerprint within tau_f -> duplicate.
    assert dedup.apply(payload(2, [0.05, 0.05])) is True
    # Same key and energy, fingerprint outside tau_f -> distinct basin.
    assert dedup.apply(payload(3, [0.30, 0.0])) is False
    assert dedup.apply(payload(4, [0.35, 0.05])) is True
    assert dedup.n_duplicates == 2


def test_interval_batch_strips_transient_fingerprint(tmp_path: Path) -> None:
    """Worker payloads keep the fingerprint for dedup but drop it on write."""
    import io

    from adsorption.dedup import BASIN_FINGERPRINT_META_KEY
    from adsorption.runner.engines import _IntervalBatch, _consume_batch
    from adsorption.runner.storage import _Storage

    class _Db:
        def __init__(self) -> None:
            self.rows: list[dict[str, Any]] = []

        def write(self, atoms: Atoms, key_value_pairs: dict[str, Any]) -> None:
            self.rows.append(key_value_pairs)

    payload = {
        "index": 7,
        "meta": {
            "basin_key": "k",
            BASIN_FINGERPRINT_META_KEY: [0.1, 0.2],
        },
        "first_failed": None,
        "verdicts": [],
    }
    batch = _IntervalBatch(
        start=7,
        stop=7,
        total=1,
        accepted=1,
        first_failed={},
        payloads=[payload],
        rows=[],
    )
    stream = io.StringIO()
    database = _Db()
    totals: dict[str, Any] = {
        "total": 0,
        "accepted": 0,
        "first_failed": Counter(),
        "n_duplicates_global": 0,
    }
    _consume_batch(
        batch,
        storage=_Storage(),
        records_stream=stream,
        database=database,
        dedup=None,
        totals=totals,
    )
    written = json.loads(stream.getvalue())
    assert BASIN_FINGERPRINT_META_KEY not in written["meta"]


def test_cold_import_does_not_load_heavy_packages() -> None:
    """Importing worker entry points must not eagerly load heavy packages."""
    import subprocess
    import sys

    code = (
        "import sys, adsorption, adsorption.runner.engines, "
        "adsorption.relax.relax, graphatoms; "
        "heavy = [m for m in ('pymatgen', 'rdkit', 'torch', 'matplotlib') "
        "if m in sys.modules]; "
        "assert not heavy, f'unexpected eager imports: {heavy}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_loky_consecutive_runs_isolate_generators_and_stream_xyz(
    tmp_path: Path,
) -> None:
    """Consecutive loky runs reuse workers without generator crosstalk."""
    from ase.build import fcc111, molecule
    from ase.db import connect
    from ase.io import read as ase_read
    from ase.io import write as ase_write

    slab = fcc111("Cu", (2, 2, 2), vacuum=8.0, orthogonal=True)
    slab.info.clear()
    sub_p = tmp_path / "sub.xyz"
    co_p = tmp_path / "co.xyz"
    h2o_p = tmp_path / "h2o.xyz"
    ase_write(str(sub_p), slab)
    ase_write(str(co_p), molecule("CO"))
    ase_write(str(h2o_p), molecule("H2O"))

    base = {
        "substrate": {"_target_": "ase.io.read", "filename": str(sub_p)},
        "sites": {"cores": [[4]]},
        "protocol": {
            "n_oa": 6,
            "n_rot": 2,
            "n_d": 1,
            "d_min": 2.0,
            "d_max": 2.0,
        },
        "filters": [
            {"_target_": "adsorption.filters.GeometryFilter", "scale": 0.5}
        ],
        "storage": {
            "records": "accepted",
            "structures": "adsorbate",
            "xyz": True,
        },
        "parallel": {
            "engine": "joblib",
            "backend": "loky",
            "n_jobs": 2,
            "chunk_factor": 2,
        },
    }
    s1 = run_config(
        {
            **base,
            "adsorbate": {"_target_": "ase.io.read", "filename": str(co_p)},
            "outputs": str(tmp_path / "run_co"),
        }
    )
    s2 = run_config(
        {
            **base,
            "adsorbate": {"_target_": "ase.io.read", "filename": str(h2o_p)},
            "outputs": str(tmp_path / "run_h2o"),
        }
    )
    with connect(str(s1.accepted_path), use_lock_file=False) as db1:
        f1 = {row.formula for row in db1.select()}
    with connect(str(s2.accepted_path), use_lock_file=False) as db2:
        f2 = {row.formula for row in db2.select()}
    assert f1 == {"CO"}
    assert f2 == {"H2O"}
    xyz_frames = ase_read(str(tmp_path / "run_h2o" / "accepted.xyz"), index=":")
    assert len(xyz_frames) == s2.accepted
    indices = [int(frame.info["index"]) for frame in xyz_frames]
    assert indices == sorted(indices)


@pytest.mark.parametrize("engine", ["dask", "dask-mpi"])
def test_dask_and_dask_mpi_worker_pool_match_serial_mocked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    engine: str,
) -> None:
    """Mocked dask / dask-mpi routing uses get_worker_pool and matches serial."""
    import arrayff.parallel as aff_par
    from arrayff.parallel import SerialWorkerPool
    import arrayff.parallel.registry as reg

    captured: list[tuple[str, dict[str, Any]]] = []

    def fake_get_worker_pool(
        worker_factory: Any,
        *,
        backend: str = "auto",
        size: int | None = None,
        **kwargs: Any,
    ) -> SerialWorkerPool:
        del size
        captured.append((backend, dict(kwargs)))
        return SerialWorkerPool(worker_factory)

    monkeypatch.setattr(reg, "dask_available", lambda: True)
    monkeypatch.setattr(reg, "dask_mpi_available", lambda: True)
    monkeypatch.setattr(aff_par, "get_worker_pool", fake_get_worker_pool)

    cfg = _dedup_config()
    cfg["parallel"].update(
        {
            "address": "tcp://127.0.0.1:8786",
            "interface": "eth0",
        }
    )
    serial = run_config(cfg, output=tmp_path / "serial", n_jobs=1)
    par = run_config(
        cfg,
        output=tmp_path / engine.replace("-", "_"),
        n_jobs=2,
        engine=engine,
    )
    assert captured and captured[0][0] == engine
    assert captured[0][1]["interface"] == "eth0"
    assert captured[0][1]["use_actors"] is True
    if engine == "dask":
        assert captured[0][1]["address"] == "tcp://127.0.0.1:8786"
    else:
        assert captured[0][1]["shutdown_mpi_on_exit"] is True
    assert par.engine == engine
    assert par.total == serial.total == 64
    assert par.accepted == serial.accepted == 16
    assert (tmp_path / "serial" / "records.jsonl").read_bytes() == (
        tmp_path / engine.replace("-", "_") / "records.jsonl"
    ).read_bytes()


def test_mpi_runner_matches_serial_mocked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mocked MPI SPMD runner uses MPIWorkerPoolSession and matches serial."""
    import contextlib
    import arrayff.parallel as aff_par
    from arrayff.parallel import SerialWorkerPool
    import arrayff.parallel.registry as reg

    @contextlib.contextmanager
    def fake_mpi_pool_session(worker_factory: Any, **kwargs: Any):
        del kwargs
        with SerialWorkerPool(worker_factory) as pool:
            yield pool

    monkeypatch.setattr(reg, "mpi_available", lambda: True)
    monkeypatch.setattr(
        aff_par, "MPIWorkerPoolSession", fake_mpi_pool_session
    )

    cfg = _dedup_config()
    serial = run_config(cfg, output=tmp_path / "serial", n_jobs=1)
    par = run_config(cfg, output=tmp_path / "mpi", n_jobs=2, engine="mpi")
    assert par.engine == "mpi"
    assert par.total == serial.total == 64
    assert par.accepted == serial.accepted == 16
    assert (tmp_path / "serial" / "records.jsonl").read_bytes() == (
        tmp_path / "mpi" / "records.jsonl"
    ).read_bytes()


def test_runner_serial_engine_forces_single_job(tmp_path: Path) -> None:
    """Explicit parallel.engine='serial' overrides n_jobs=-1 cleanly."""
    cfg: dict[str, Any] = {
        "substrate": {
            "_target_": "ase.build.fcc111",
            "symbol": "Cu",
            "size": [2, 2, 3],
            "vacuum": 8.0,
        },
        "adsorbate": {"_target_": "ase.build.molecule", "name": "CO"},
        "sites": {
            "_target_": "adsorption.geometry.ExplicitSites",
            "cores": [[11]],
        },
        "protocol": {"n_oa": 4, "n_rot": 2, "n_d": 2, "hemisphere": True},
        "filters": [{"_target_": "adsorption.filters.GeometryFilter"}],
        "parallel": {"engine": "serial", "n_jobs": -1},
        "storage": {"records": "accepted", "xyz": True},
        "outputs": str(tmp_path / "run_out"),
    }
    summary = run_config(cfg)
    assert summary.engine == "serial"
    assert summary.total == 8


def test_worker_factory_shm_strips_substrate_arrays() -> None:
    """POSIX SharedArrayBundle strips substrate positions and numbers."""
    import pickle

    import arrayff.parallel as aff_parallel
    from ase.build import fcc111, molecule

    from adsorption import AdsorptionConfigurationGenerator, GeometryFilter
    from adsorption.runner.engines import _FilterWorkerFactory

    big_slab = fcc111("Cu", size=(8, 8, 6), vacuum=8.0)
    gen = AdsorptionConfigurationGenerator(
        big_slab,
        [len(big_slab) - 1],
        molecule("CO"),
        n_oa=2,
        n_rot=1,
        n_d=1,
    )
    gf = GeometryFilter()
    raw_bytes = len(pickle.dumps(_FilterWorkerFactory((gf,), 1, gen)))
    array_bytes = big_slab.positions.nbytes + big_slab.numbers.nbytes
    with aff_parallel.SharedArrayBundle(
        {
            "positions": np.ascontiguousarray(
                big_slab.positions, dtype=np.float64
            ),
            "numbers": np.ascontiguousarray(big_slab.numbers, dtype=np.int64),
        }
    ) as bundle:
        factory = _FilterWorkerFactory(
            (gf,), 1, gen, substrate_shm_ref=bundle.ref
        )
        blob = pickle.dumps(factory)
        assert raw_bytes - len(blob) > array_bytes // 2
        restored = pickle.loads(blob)
        actor = restored(0)
        assert actor._generator is not None
        assert len(actor._generator.substrate) == len(big_slab)
        assert np.array_equal(
            actor._generator.substrate.positions, big_slab.positions
        )
        assert not actor._generator.substrate.positions.flags.writeable


def test_parallel_tail_basin_dedup_matches_serial(tmp_path: Path) -> None:
    """Tail BasinDeduplicator under joblib matches serial and strips meta."""
    for label, dedup_cfg in (
        (
            "bondlist",
            {
                "_target_": "adsorption.dedup.BasinDeduplicator",
                "method": "bondlist",
                "cutoff": 5.0,
                "resolution": 0.05,
            },
        ),
        (
            "local_bliss",
            {
                "_target_": "adsorption.dedup.BasinDeduplicator",
                "method": "local_bliss",
                "tau_f": 0.25,
            },
        ),
    ):
        cfg_base: dict[str, Any] = {
            "substrate": {
                "_target_": "ase.build.fcc111",
                "symbol": "Cu",
                "size": [2, 2, 3],
                "vacuum": 8.0,
            },
            "adsorbate": {"_target_": "ase.build.molecule", "name": "CO"},
            "sites": "auto",
            "protocol": {"n_oa": 4, "n_rot": 2, "n_d": 2, "hemisphere": True},
            "filters": [
                {"_target_": "adsorption.filters.GeometryFilter"},
                dedup_cfg,
            ],
            "storage": {"records": "accepted", "xyz": False},
        }
        ser_dir = tmp_path / label / "ser"
        par_dir = tmp_path / label / "par"
        s_res = run_config(
            {
                **cfg_base,
                "parallel": {"engine": "serial", "n_jobs": 1},
                "outputs": str(ser_dir),
            }
        )
        p_res = run_config(
            {
                **cfg_base,
                "parallel": {"engine": "joblib", "n_jobs": 2},
                "outputs": str(par_dir),
            }
        )
        assert s_res.total == p_res.total
        assert s_res.accepted == p_res.accepted
        s_rows = [
            json.loads(line)
            for line in (ser_dir / "records.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        p_rows = [
            json.loads(line)
            for line in (par_dir / "records.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        assert [row["index"] for row in p_rows] == [
            row["index"] for row in s_rows
        ]
        for row in p_rows:
            assert "basin_energy" not in row["meta"]
            assert "basin_fingerprint" not in row["meta"]
