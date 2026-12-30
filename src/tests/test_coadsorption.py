"""Tests for :class:`adsorption.coadsorption.SequentialAdsorptionRunner`."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111, molecule
from ase.calculators.emt import EMT
from ase.io import read, write

import adsorption.coadsorption as coads_mod
from adsorption import (
    AdsorptionConfigurationPipeline,
    GeometryFilter,
    Sampling,
    SequentialAdsorptionRunner,
    local_bliss_key,
)
from adsorption.base import Trial
from adsorption.generate.adsorbate import SingleAdsorbate
from adsorption.generate.generator import AdsorptionConfigurationGenerator
from adsorption.relax.relax import RelaxSettings


def _cu111(
    size: tuple[int, int, int] = (2, 2, 3), vacuum: float = 8.0
) -> Atoms:
    slab = fcc111("Cu", size=size, vacuum=vacuum)
    slab.pbc = (True, True, False)
    return slab


def test_exact_orbit_multiplicity_and_rigid_drift_invariance() -> None:
    """Rigid slab drift preserves exact 3D orbit multiplicity."""
    slab = _cu111((2, 2, 3), vacuum=8.0)
    runner = SequentialAdsorptionRunner(slab, calculator=EMT())
    z_top = float(np.max(slab.positions[:, 2]))
    top_xy = slab.positions[len(slab) - 1, :2]
    co_top = slab.copy() + Atoms(
        "CO",
        positions=[
            [top_xy[0], top_xy[1], z_top + 1.9],
            [top_xy[0], top_xy[1], z_top + 3.05],
        ],
    )
    assert runner._exact_orbit_multiplicity(co_top) == 4

    drifted = co_top.copy()
    drifted.positions += np.array([0.4, -0.3, 0.25])
    assert runner._exact_orbit_multiplicity(drifted) == 4

    slab_ttt = slab.copy()
    slab_ttt.pbc = (True, True, True)
    co_ttt = co_top.copy()
    co_ttt.pbc = (True, True, True)
    assert (
        SequentialAdsorptionRunner(
            slab_ttt, calculator=EMT()
        )._exact_orbit_multiplicity(co_ttt)
        == 4
    )

    slab_cross = slab.copy()
    slab_cross.positions[:, 2] -= z_top - 0.3
    co_cross = co_top.copy()
    co_cross.positions[:, 2] -= z_top - 0.3
    assert (
        SequentialAdsorptionRunner(
            slab_cross, calculator=EMT()
        )._exact_orbit_multiplicity(co_cross)
        == 4
    )

    k_default = local_bliss_key(
        co_top, n_substrate=len(slab), reference_substrate=slab
    )
    k_none = local_bliss_key(
        co_top,
        n_substrate=len(slab),
        reference_substrate=slab,
        substrate_topology="none",
    )
    assert k_default == k_none
    k_binding = local_bliss_key(
        co_top,
        n_substrate=len(slab),
        reference_substrate=slab,
        substrate_topology="binding",
    )
    assert isinstance(k_binding, str) and len(k_binding) > 0


def test_beam_truncation_prefers_smaller_geometry_slack() -> None:
    """Ascending +slack sort keeps tight surface contacts over detached ones."""
    slab = _cu111((2, 2, 2), vacuum=8.0)
    co = Atoms("CO", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.15]])
    # With cutoff = 1.05 * max_floor (~1.95 A), d=1.75 yields a finite
    # positive slack whereas d >= 2.0 yields slack=inf.
    samp = Sampling(
        n_oa=1,
        n_rot=1,
        n_d=4,
        d_min=1.75,
        d_max=2.5,
        hemisphere=True,
        include_normal=True,
    )
    runner = SequentialAdsorptionRunner(
        slab,
        sampling=samp,
        calculator=EMT(),
        relax_settings=RelaxSettings(
            calculator="emt", fmax=0.5, max_steps=0, fix_substrate=True
        ),
        max_ncore=1,
        max_strain=None,
        max_relax_per_parent=1,
        beam_width=1,
        drop_desorbed=False,
    )
    # Inspect the exact survivor list the runner ranks.
    site_src = runner._make_site_source(slab, False)
    gen = AdsorptionConfigurationGenerator(
        slab, site_src, SingleAdsorbate(co), sampling=samp
    )
    survivors = list(
        AdsorptionConfigurationPipeline(gen, [GeometryFilter()]).accepted()
    )
    assert len(survivors) >= 2
    min_slack_rec = min(survivors, key=lambda r: float(r.verdicts[0].value))
    max_slack_rec = max(survivors, key=lambda r: float(r.verdicts[0].value))
    assert float(min_slack_rec.verdicts[0].value) < float(
        max_slack_rec.verdicts[0].value
    )

    res = runner.run([co])
    assert res.final_stage.n_relaxed == 1
    chosen = res.final_stage.retained[0].atoms
    np.testing.assert_allclose(
        chosen.positions, min_slack_rec.trial.atoms.positions, atol=1e-6
    )


def test_pre_relax_dedup_option_controls_stage_two_count() -> None:
    """pre_relax_dedup=True enables stage >= 2 local_bliss pre-pruning."""
    slab = _cu111((2, 2, 2), vacuum=8.0)
    co = Atoms("CO", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.15]])
    samp = Sampling(n_oa=3, n_rot=2, n_d=2, hemisphere=True)
    rset = RelaxSettings(
        calculator="emt", fmax=0.3, max_steps=2, fix_substrate=True
    )
    runner_on = SequentialAdsorptionRunner(
        slab,
        sampling=samp,
        calculator=EMT(),
        relax_settings=rset,
        max_ncore=2,
        max_relax_per_parent=None,
        beam_width=1,
        pre_relax_dedup=True,
        drop_desorbed=False,
    )
    runner_off = SequentialAdsorptionRunner(
        slab,
        sampling=samp,
        calculator=EMT(),
        relax_settings=rset,
        max_ncore=2,
        max_relax_per_parent=None,
        beam_width=1,
        pre_relax_dedup=False,
        drop_desorbed=False,
    )
    res_on = runner_on.run([co, co])
    res_off = runner_off.run([co, co])
    assert res_on.final_stage.n_candidates_screened <= (
        res_off.final_stage.n_candidates_screened
    )
    assert res_on.final_stage.n_relaxed <= res_off.final_stage.n_relaxed


def test_parallel_relaxation_parity_runs_worker_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Parallel coadsorption invokes the worker pool and matches serial."""
    slab = _cu111((2, 2, 2), vacuum=8.0)
    co = molecule("CO")
    samp = Sampling(n_oa=4, n_rot=3, n_d=2, hemisphere=True)
    rset = RelaxSettings(
        calculator="emt", fmax=0.2, max_steps=3, fix_substrate=True
    )
    runner_s = SequentialAdsorptionRunner(
        slab,
        sampling=samp,
        relax_settings=rset,
        max_ncore=2,
        max_relax_per_parent=6,
        beam_width=2,
        drop_desorbed=False,
        n_jobs=1,
        engine="serial",
    )
    runner_p = SequentialAdsorptionRunner(
        slab,
        sampling=samp,
        relax_settings=rset,
        max_ncore=2,
        max_relax_per_parent=6,
        beam_width=2,
        drop_desorbed=False,
        n_jobs=2,
        engine="multiprocessing",
    )

    pool_calls = 0
    orig_get_pool = coads_mod.aff_parallel.get_worker_pool

    def _spy_pool(*args: Any, **kwargs: Any) -> Any:
        nonlocal pool_calls
        pool_calls += 1
        return orig_get_pool(*args, **kwargs)

    monkeypatch.setattr(coads_mod.aff_parallel, "get_worker_pool", _spy_pool)
    res_s = runner_s.run([co])
    res_p = runner_p.run([co])
    assert res_p.final_stage.n_relaxed >= 2
    assert pool_calls >= 1
    assert res_s.final_stage.n_relaxed == res_p.final_stage.n_relaxed
    assert len(res_s.final_stage.retained) == len(res_p.final_stage.retained)
    for cs, cp in zip(
        res_s.final_stage.retained, res_p.final_stage.retained, strict=True
    ):
        assert cs.energy == pytest.approx(cp.energy, abs=1e-6)


def test_mpi_worker_rank_returns_empty_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-root MPI ranks receiving pool=None exit cleanly without zip error."""
    slab = _cu111((2, 2, 2), vacuum=8.0)

    @contextmanager
    def _worker_session(*_args: Any, **_kwargs: Any) -> Any:
        yield None

    monkeypatch.setattr(
        coads_mod.aff_parallel, "MPIWorkerPoolSession", _worker_session
    )
    runner = SequentialAdsorptionRunner(
        slab,
        relax_settings=RelaxSettings(calculator="emt", max_steps=1),
        n_jobs=2,
        engine="mpi",
    )
    result = runner.run([molecule("CO"), molecule("CO")])
    assert result.stages == ()
    assert len(result.clean_substrate) == len(slab)


def test_coadsorption_extxyz_roundtrip_encodes_ragged_groups(
    tmp_path: Path,
) -> None:
    """Relaxed ragged co-adsorbate groups round-trip safely through extxyz."""
    slab = _cu111((2, 2, 2), vacuum=8.0)
    co = molecule("CO")
    h2o = molecule("H2O")
    samp = Sampling(
        n_oa=4, n_rot=2, n_d=2, hemisphere=True, include_normal=True
    )
    rset = RelaxSettings(
        calculator="emt", fmax=0.5, max_steps=1, fix_substrate=True
    )
    runner = SequentialAdsorptionRunner(
        slab,
        sampling=samp,
        calculator=EMT(),
        relax_settings=rset,
        max_ncore=1,
        max_relax_per_parent=1,
        beam_width=1,
        drop_desorbed=False,
    )
    res = runner.run([co, h2o])
    assert res.final_stage.n_relaxed >= 1
    cand = res.final_stage.retained[0].atoms
    raw_groups = cand.info["adsorbate_groups"]
    assert isinstance(raw_groups, str)
    assert [len(g) for g in json.loads(raw_groups)] == [2, 3]
    out = tmp_path / "coads.xyz"
    write(str(out), [cand], format="extxyz")
    loaded = read(str(out), index=0)
    assert isinstance(loaded.info["adsorbate_groups"], str)
    assert json.loads(loaded.info["adsorbate_groups"]) == json.loads(
        raw_groups
    )


def test_trial_adsorbate_groups_parses_json_string() -> None:
    """Trial.adsorbate_groups decodes JSON strings stored in meta."""
    slab = _cu111((2, 2, 2), vacuum=8.0)
    n_sub = len(slab)
    atoms = slab.copy() + molecule("CO") + molecule("H2O")
    trial = Trial(
        atoms=atoms,
        index=1,
        n_total=1,
        meta={
            "n_substrate": n_sub,
            "n_clean_substrate": n_sub,
            "adsorbate_groups": "[[8,9],[10,11,12]]",
        },
    )
    assert trial.adsorbate_groups == ((8, 9), (10, 11, 12))
