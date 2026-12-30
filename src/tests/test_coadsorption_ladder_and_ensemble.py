"""Tests for basin analysis, batch screening, ladders, co-adsorption, and MC."""

from __future__ import annotations

import importlib
import warnings
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111, molecule
from ase.calculators.emt import EMT
from ase.io import write

from adsorption import (
    AdsorbateStrainFilter,
    AdsorptionConfigurationGenerator,
    AdsorptionConfigurationPipeline,
    AdsorptionPoseProposal,
    GeometryFilter,
    GraphAtomsSites,
    LADDER_RUNGS,
    LennardJonesEnergyFilter,
    Sampling,
    SequentialAdsorptionRunner,
    Trial,
    TrialDeduplicator,
    WardSiteSelection,
    Record,
    bliss_key,
    boltzmann_ensemble,
    coverage_radius_to_grid,
    ensemble_from_structures,
    ladder_rung,
    local_bliss_key,
    sampling_from_ladder,
)
from adsorption.analysis.basins import cluster_minima, fingerprint
from adsorption.analysis.criteria import adsorbate_azimuth, adsorbate_tilt
from adsorption.analysis.labels import LabelThresholds, label_structure
from adsorption.analysis.recall import analyse_runs
from adsorption.geometry.site_sources import ExplicitSites
from adsorption.relax.relax import (
    RelaxSettings,
    _reconcile_resume_xyz,
    lj_prerelax,
    relax_structure,
)
from adsorption.runner.engines import (
    _Storage,
    _run_chunks,
    _run_worker_pool,
)


def _cu111_slab() -> Atoms:
    slab = fcc111("Cu", size=(2, 2, 3), vacuum=8.0)
    slab.pbc = (True, True, False)
    return slab


def _co_molecule() -> Atoms:
    return Atoms("CO", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.15]])


# ---------------------------------------------------------------------------
# Geometry, basin clustering, labeling, relaxation, and recall
# ---------------------------------------------------------------------------


def test_deprecated_geometry_aliases_removed() -> None:
    """Legacy geometry aliases rotation/rotations/sites must not exist."""
    for mod in (
        "adsorption.geometry.rotation",
        "adsorption.geometry.rotations",
        "adsorption.geometry.sites",
    ):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(mod)


def test_criteria_mic_unwraps_cell_straddling_adsorbate() -> None:
    """Azimuth and tilt must be invariant when an adsorbate wraps across PBC."""
    slab = _cu111_slab()
    cell = slab.cell.array
    z_top = float(np.max(slab.positions[:, 2])) + 2.0

    # Bent OCO-like triatomic heavy adsorbate straddling the x periodic face.
    p_c = np.array([0.2, 1.2, z_top])
    p_o1 = p_c + np.array([1.0, 0.2, 0.4])
    p_o2 = p_c + np.array([-0.5, 0.9, 0.6])
    intact = slab.copy() + Atoms("CO2", positions=[p_c, p_o1, p_o2])

    wrapped = intact.copy()
    wrapped.positions[-2] += cell[0]  # shift O1 by +a1 lattice vector
    wrapped.positions[-1] -= cell[1]  # shift O2 by -a2 lattice vector

    az_intact = adsorbate_azimuth(intact, len(slab))
    az_wrapped = adsorbate_azimuth(wrapped, len(slab))
    tilt_intact = adsorbate_tilt(intact, len(slab))
    tilt_wrapped = adsorbate_tilt(wrapped, len(slab))

    assert az_intact is not None and az_wrapped is not None
    assert abs(az_intact - az_wrapped) < 1e-6
    assert abs(tilt_intact - tilt_wrapped) < 1e-6


def test_basins_medoid_and_complete_prevent_chaining() -> None:
    """Medoid/complete linkage must split a linear chain that single merges."""
    slab = _cu111_slab()
    n_sub = len(slab)
    z_top = float(np.max(slab.positions[:, 2])) + 2.0

    frames: list[Atoms] = []
    energies: list[float] = []
    for k in range(6):
        s = slab.copy() + Atoms(
            "CO",
            positions=[
                [1.0 + 0.05 * k, 1.0, z_top],
                [1.0 + 0.05 * k, 1.0, z_top + 1.15],
            ],
        )
        frames.append(s)
        energies.append(-10.0 + 0.005 * k)

    fps = [fingerprint(f, n_sub, r_cut=4.5) for f in frames]
    single_ids = cluster_minima(
        fps, energies, tau_f=0.06, tau_e=0.1, linkage="single"
    )
    medoid_ids = cluster_minima(
        fps, energies, tau_f=0.06, tau_e=0.1, linkage="medoid"
    )
    complete_ids = cluster_minima(
        fps, energies, tau_f=0.06, tau_e=0.1, linkage="complete"
    )

    assert len(set(single_ids)) == 1
    assert len(set(medoid_ids)) >= 2
    assert len(set(complete_ids)) >= 2


def test_fingerprint_include_substrate_shell_detects_reconstruction() -> None:
    """Substrate-shell fingerprint distinguishes displaced top-layer atoms."""
    slab = _cu111_slab()
    n_sub = len(slab)
    z_top = float(np.max(slab.positions[:, 2])) + 2.0
    base = slab.copy() + Atoms(
        "CO", positions=[[0.5, 0.5, z_top], [0.5, 0.5, z_top + 1.15]]
    )
    reconstructed = base.copy()
    # Displace a surface atom far from the adsorbate slightly in-plane
    top_z = float(np.max(slab.positions[:, 2]))
    top_idx = [
        i for i in range(n_sub) if abs(slab.positions[i, 2] - top_z) < 0.2
    ]
    reconstructed.positions[top_idx[-1]] += np.array([0.45, 0.0, 0.0])

    fp_ads_a = fingerprint(
        base, n_sub, r_cut=3.0, include_substrate_shell=False
    )
    fp_ads_b = fingerprint(
        reconstructed, n_sub, r_cut=3.0, include_substrate_shell=False
    )
    fp_shell_a = fingerprint(
        base, n_sub, r_cut=4.5, include_substrate_shell=True
    )
    fp_shell_b = fingerprint(
        reconstructed, n_sub, r_cut=4.5, include_substrate_shell=True
    )
    assert fp_shell_a.shape[0] > fp_ads_a.shape[0]
    assert np.max(np.abs(fp_shell_a - fp_shell_b)) > 0.05
    # Verify non-shell fingerprint remained valid
    assert fp_ads_a.shape == fp_ads_b.shape


def test_labels_three_role_multi_adsorbate() -> None:
    """label_structure must respect n_clean_substrate and adsorbate_groups."""
    slab = _cu111_slab()
    n_sub = len(slab)
    z_top = float(np.max(slab.positions[:, 2])) + 2.0
    two_co = (
        slab.copy()
        + Atoms("CO", positions=[[0.0, 0.0, z_top], [0.0, 0.0, z_top + 1.15]])
        + Atoms("CO", positions=[[2.5, 2.2, z_top], [2.5, 2.2, z_top + 1.15]])
    )
    groups = ((n_sub, n_sub + 1), (n_sub + 2, n_sub + 3))
    res = label_structure(
        two_co,
        two_co.copy(),
        n_sub,
        n_clean_substrate=n_sub,
        adsorbate_groups=groups,
        thresholds=LabelThresholds(),
    )
    assert res["label"] == "intact"


def test_lj_prerelax_unwraps_pbc_wrapped_adsorbate() -> None:
    """lj_prerelax must preserve bond lengths when an adsorbate crosses PBC."""
    slab = _cu111_slab()
    cell = slab.cell.array
    z_top = float(np.max(slab.positions[:, 2])) + 2.2
    co = Atoms(
        "CO",
        positions=[[0.1, 0.5, z_top], [0.1 + 1.15, 0.5, z_top]],
    )
    wrapped = slab.copy() + co
    wrapped.positions[-1] += cell[0]

    settings = RelaxSettings(lj_max_steps=10)
    info = lj_prerelax(wrapped, len(slab), settings)
    assert "lj_energy" in info
    dist_mic = float(wrapped.get_distance(-2, -1, mic=True))
    assert abs(dist_mic - 1.15) < 0.05


def test_reconcile_resume_xyz_deduplicates_frames(tmp_path: Path) -> None:
    """_reconcile_resume_xyz removes duplicate frame entries."""
    xyz = tmp_path / "relaxed.xyz"
    a0 = _co_molecule()
    a0.info["frame"] = 0
    a1 = _co_molecule()
    a1.info["frame"] = 1
    write(str(xyz), [a0, a1, a0], format="extxyz")

    _reconcile_resume_xyz(xyz, {0, 1})
    from ase.io import read

    kept = list(read(str(xyz), index=":"))
    assert [int(f.info["frame"]) for f in kept] == [0, 1]


def test_relax_desorb_early_stop() -> None:
    """desorb_early_stop aborts optimization of a far-away adsorbate."""
    slab = _cu111_slab()
    z_top = float(np.max(slab.positions[:, 2])) + 7.5
    far = slab.copy() + Atoms(
        "CO", positions=[[0.5, 0.5, z_top], [0.5, 0.5, z_top + 1.15]]
    )
    settings = RelaxSettings(
        calculator="emt",
        fmax=0.001,
        max_steps=50,
        fix_substrate=True,
        desorb_early_stop=True,
    )
    _, rec = relax_structure(far, len(slab), EMT(), settings)
    assert rec["n_steps"] <= 10


def test_recall_metrics_include_chao1_bc_good_turing_and_boltzmann() -> None:
    """analyse_runs exposes chao1_bc, unseen_mass_ub, and boltzmann_recall."""
    slab = _cu111_slab()
    n_sub = len(slab)
    z_top = float(np.max(slab.positions[:, 2])) + 1.9

    frames = []
    for i, (x, e) in enumerate([(0.0, -1.0), (0.01, -0.995), (2.2, -0.5)]):
        s = slab.copy() + Atoms(
            "CO", positions=[[x, 0.5, z_top], [x, 0.5, z_top + 1.15]]
        )
        s.info.clear()
        s.info.update(
            {
                "trial_index": i,
                "n_substrate": n_sub,
                "label": "intact",
                "converged": True,
                "mlp_energy": e,
                "energy": e,
                "e_ads": e,
            }
        )
        frames.append(s)

    report = analyse_runs(
        {"armA/L1@0": frames},
        clustering="two_level",
        reference_substrate=slab,
    )
    assert "chao1_bc" in report["reference"]
    assert "unseen_mass_ub" in report["reference"]
    assert len(report["runs"]) == 1
    assert 0.0 <= report["runs"][0]["boltzmann_recall"] <= 1.0
    assert "boltzmann_recall_median" in report["arms"]["armA"]["rungs"]["L1"]


# ---------------------------------------------------------------------------
# Zero-Atoms batch screening and multiprocessing pool
# ---------------------------------------------------------------------------


def test_zero_atoms_batch_screen_matches_single_trial() -> None:
    """Batch zero-Atoms GeometryFilter must match single-trial evaluation."""
    slab = _cu111_slab()
    co = _co_molecule()
    sites = GraphAtomsSites(max_ncore=2, unique=True)
    sampling = Sampling(n_oa=6, n_rot=4, n_d=3, hemisphere=True)
    gen = AdsorptionConfigurationGenerator(slab, sites, co, sampling=sampling)
    geom = GeometryFilter(scale=1.0)
    pipe = AdsorptionConfigurationPipeline(gen, [geom])

    single_records = list(pipe.run())
    batch_records = list(pipe.run_screened(materialize_rejected=False))

    single_acc = [r for r in single_records if r.first_failed is None]
    batch_acc = [
        r
        for r in batch_records
        if isinstance(r, Record) and r.first_failed is None
    ]
    assert len(single_acc) == len(batch_acc)
    assert [r.trial.index for r in single_acc] == [
        r.trial.index for r in batch_acc
    ]
    for s_rec, b_rec in zip(single_acc, batch_acc, strict=True):
        np.testing.assert_allclose(
            s_rec.trial.atoms.positions,
            b_rec.trial.atoms.positions,
            atol=1e-12,
        )


def test_multiprocessing_shared_pool_matches_serial(tmp_path: Path) -> None:
    """SharedArrayBundle multiprocessing pool matches serial pipeline output."""
    slab = _cu111_slab()
    co = _co_molecule()
    sites = GraphAtomsSites(max_ncore=2, unique=True)
    sampling = Sampling(n_oa=6, n_rot=4, n_d=3, hemisphere=True)
    gen = AdsorptionConfigurationGenerator(slab, sites, co, sampling=sampling)
    stages = [GeometryFilter(scale=1.0)]
    storage = _Storage(records="accepted", compression="none", xyz=False)

    s_dir = tmp_path / "serial"
    m_dir = tmp_path / "mp"
    s_dir.mkdir()
    m_dir.mkdir()

    serial_summary = _run_chunks(
        gen,
        stages,
        s_dir / "records.jsonl",
        s_dir / "accepted.db",
        storage=storage,
        first=1,
        last=len(gen),
        output_dir=s_dir,
        n_jobs=1,
        backend="loky",
        workers=1,
        chunk_factor=2,
        threads_per_worker=1,
        verbose=0,
    )[0]
    mp_summary, n_workers = _run_worker_pool(
        "multiprocessing",
        gen,
        stages,
        m_dir / "records.jsonl",
        m_dir / "accepted.db",
        storage=storage,
        first=1,
        last=len(gen),
        workers=2,
        threads_per_worker=1,
        chunk_factor=2,
    )
    assert n_workers == 2
    assert serial_summary["accepted"] == mp_summary["accepted"]
    assert serial_summary["total"] == mp_summary["total"]
    assert (s_dir / "records.jsonl").read_text() == (
        m_dir / "records.jsonl"
    ).read_text()


# ---------------------------------------------------------------------------
# Ladder, Ward selection, ensemble, rotamers, strain, co-adsorption, MC bridge
# ---------------------------------------------------------------------------


def test_covering_radius_ladder_and_bijective_d_step() -> None:
    """L1-L5 ladder matches exact covering radii and stays bijective."""
    import adsorption

    assert isinstance(adsorption.__version__, str)
    assert len(adsorption.__version__) > 0

    expected = {
        "L1": (7, 71, 58.6),
        "L2": (12, 141, 45.1),
        "L3": (25, 438, 31.3),
        "L4": (50, 1116, 22.2),
        "L5": (100, 3200, 15.6),
    }
    levels = ("L1", "L2", "L3", "L4", "L5")
    for lvl in levels:
        rung = ladder_rung(lvl)
        assert (rung.n_oa, rung.n_rot, rung.theta_cov_deg) == expected[lvl]
    thetas = [ladder_rung(lvl).theta_cov_deg for lvl in levels]
    n_oas = [ladder_rung(lvl).n_oa for lvl in levels]
    n_rots = [ladder_rung(lvl).n_rot for lvl in levels]
    assert thetas == sorted(thetas, reverse=True)
    assert n_oas == sorted(n_oas)
    assert n_rots == sorted(n_rots)
    assert len(LADDER_RUNGS) == 5

    custom = coverage_radius_to_grid(25.0)
    assert custom.n_oa >= 4 and custom.n_rot >= 4 and custom.d_step > 0.0

    s_lad = sampling_from_ladder("L1")
    assert s_lad.d_step == pytest.approx(LADDER_RUNGS["L1"].d_step)
    s_alt = Sampling.from_ladder("L2")
    assert s_alt.n_oa == LADDER_RUNGS["L2"].n_oa

    slab = _cu111_slab()
    co = _co_molecule()
    sites = GraphAtomsSites(max_ncore=1, unique=True)
    gen = AdsorptionConfigurationGenerator(
        slab, sites, co, sampling=Sampling(n_oa=4, n_rot=2, d_step=0.4)
    )
    assert len(gen) > 0
    for idx in (0, len(gen) // 2, len(gen) - 1):
        t = gen[idx]
        assert t.index == idx + 1


def test_ward_site_selection_preserves_multiplicity_and_elements() -> None:
    """WardSiteSelection preserves element groups and sums multiplicities."""
    alloy = _cu111_slab()
    alloy.symbols[8] = "Au"
    alloy.symbols[9] = "Au"
    src = GraphAtomsSites(
        max_ncore=1,
        unique=False,
        selection=WardSiteSelection(n_clusters=1, element_aware=True),
    )
    resolved = src.resolve(alloy)
    assert len(resolved.specs) == 2
    elems = {
        tuple(int(z) for z in spec.geometry.core_numbers)
        for spec in resolved.specs
    }
    assert (29,) in elems and (79,) in elems
    raw = GraphAtomsSites(max_ncore=1, unique=False).resolve(alloy)
    total_mult = sum(spec.multiplicity for spec in resolved.specs)
    assert total_mult == sum(spec.multiplicity for spec in raw.specs)


def test_boltzmann_ensemble_thermodynamics() -> None:
    """boltzmann_ensemble computes multiplicity-weighted and unique stats."""
    energies = np.array([-1.0, -0.95, -0.80])
    mults = np.array([2.0, 4.0, 1.0])
    res = boltzmann_ensemble(energies, multiplicities=mults, temperature=300.0)

    assert np.isclose(np.sum(res.weights), 1.0)
    assert np.isclose(np.sum(res.weights_unique), 1.0)
    assert res.f_conf <= res.f_conf_unique <= res.e_min
    assert res.free_energy_shift <= 0.0
    assert res.n_eff >= 1.0
    assert res.s_conf >= 0.0
    assert res.to_dict()["n_basins"] == 3

    slab = _cu111_slab()
    n_sub = len(slab)
    z_top = float(np.max(slab.positions[:, 2])) + 2.0
    s1 = slab.copy() + Atoms(
        "CO", positions=[[0.0, 0.0, z_top], [0.0, 0.0, z_top + 1.15]]
    )
    s2 = slab.copy() + Atoms(
        "CO", positions=[[2.0, 1.5, z_top], [2.0, 1.5, z_top + 1.15]]
    )
    motif_keys, motif_ids, basin_ids, ens = ensemble_from_structures(
        [s1, s2], [-50.0, -49.8], n_sub, temperature=300.0
    )
    assert ens.e_min == pytest.approx(-50.0)
    assert len(basin_ids) == 2
    assert len(motif_keys) == 2 and len(motif_ids) == 2


def test_rotamer_ensemble_auto_dihedrals_and_clash_filter() -> None:
    """RotamerEnsemble(dihedrals='auto', filter_clashes=True) detects rotors."""
    pytest.importorskip("rdkit")
    from adsorption.generate.adsorbate import RotamerEnsemble

    ethanol = molecule("CH3CH2OH")
    ens = RotamerEnsemble(
        ethanol,
        dihedrals="auto",
        filter_clashes=True,
    )
    confs = ens.resolve()
    assert len(confs) >= 1
    assert all(len(c.atoms) == len(ethanol) for c in confs)


def test_adsorbate_strain_filter_power_and_mie() -> None:
    """AdsorbateStrainFilter rejects crowded co-adsorbates and passes sparse."""
    slab = _cu111_slab()
    n_sub = len(slab)
    z_top = float(np.max(slab.positions[:, 2])) + 2.0

    crowded = (
        slab.copy()
        + Atoms("CO", positions=[[0.0, 0.0, z_top], [0.0, 0.0, z_top + 1.15]])
        + Atoms("CO", positions=[[1.1, 0.0, z_top], [1.1, 0.0, z_top + 1.15]])
    )
    sparse = (
        slab.copy()
        + Atoms("CO", positions=[[0.0, 0.0, z_top], [0.0, 0.0, z_top + 1.15]])
        + Atoms("CO", positions=[[3.2, 2.2, z_top], [3.2, 2.2, z_top + 1.15]])
    )
    groups = ((n_sub, n_sub + 1), (n_sub + 2, n_sub + 3))
    t_crowded = Trial(
        index=1,
        n_total=2,
        atoms=crowded,
        meta={
            "n_substrate": n_sub,
            "n_clean_substrate": n_sub,
            "adsorbate_groups": groups,
        },
    )
    t_sparse = Trial(
        index=2,
        n_total=2,
        atoms=sparse,
        meta={
            "n_substrate": n_sub,
            "n_clean_substrate": n_sub,
            "adsorbate_groups": groups,
        },
    )

    for model in ("power_repulsion", "mie"):
        flt = AdsorbateStrainFilter(max_strain=0.2, model=model)
        v_crowded = flt.evaluate(t_crowded)
        v_sparse = flt.evaluate(t_sparse)
        assert v_crowded.accepted is False
        assert v_sparse.accepted is True
        assert v_crowded.value is not None and v_sparse.value is not None
        assert v_crowded.value > v_sparse.value


def test_sequential_adsorption_runner_two_co_and_coadsorption() -> None:
    """SequentialAdsorptionRunner executes 2-stage homogeneous & hetero runs."""
    slab = _cu111_slab()
    co = _co_molecule()
    o_atom = Atoms("O", positions=[[0.0, 0.0, 0.0]])
    runner = SequentialAdsorptionRunner(
        slab,
        sampling=Sampling(n_oa=4, n_rot=2, n_d=2, hemisphere=True),
        relax_settings=RelaxSettings(
            calculator="emt", fmax=0.15, max_steps=15, fix_substrate=True
        ),
        calculator=EMT(),
        max_ncore=2,
        max_strain=2.0,
        beam_width=2,
        max_relax_per_parent=3,
    )

    res_homo = runner.run([co, co])
    assert len(res_homo.stages) == 2
    assert len(res_homo.final_stage.retained) >= 1
    top = res_homo.final_stage.retained[0]
    assert top.n_clean_substrate == len(slab)
    assert len(top.adsorbate_groups) == 2
    assert res_homo.final_stage.ensemble is not None

    res_hetero = runner.run([co, o_atom])
    assert len(res_hetero.stages) == 2
    assert len(res_hetero.final_structures) >= 1


def test_mc_bridge_pose_proposal_with_arrayff_grand_canonical() -> None:
    """AdsorptionPoseProposal plugs directly into arrayff.mc.GrandCanonical."""
    import arrayff.mc as aff_mc
    from arrayff.mc import GrandCanonical

    slab = _cu111_slab()
    co = _co_molecule()
    proposal = AdsorptionPoseProposal(
        co,
        n_clean_substrate=len(slab),
        site_source=ExplicitSites([[len(slab) - 1]]),
        sigma_pos=0.2,
        n_azimuth=2,
        max_poses_per_site=4,
    )
    rng = np.random.default_rng(42)
    sampled = proposal.propose(slab, rng)
    assert sampled is not None
    mol, log_q = sampled
    assert len(mol) == 2
    assert np.isfinite(log_q)
    rev_log_q = proposal.reverse_log_q(slab, mol)
    assert abs(log_q - rev_log_q) < 1e-10

    if getattr(aff_mc, "MoleculeInsertDeleteMove", None) is None:
        with pytest.raises(ImportError, match="arrayff>=0.4.2"):
            proposal.as_move(chemical_potential=-0.5, min_n=0, max_n=2)
        return

    move = proposal.as_move(chemical_potential=-0.5, min_n=0, max_n=2)
    sampler = GrandCanonical(
        slab.copy(),
        EMT(),
        300.0,
        -0.5,
        elements=("C", "O"),
        moves=[move],
        rng=np.random.default_rng(7),
    )
    sampler.run(steps=6)
    assert len(sampler.atoms) >= len(slab)


def test_zero_upstream_deprecation_warnings() -> None:
    """Core Adsorption workflows must emit zero upstream DeprecationWarnings."""
    slab = _cu111_slab()
    co = _co_molecule()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        sites = GraphAtomsSites(max_ncore=2, unique=True)
        sampling = Sampling.from_ladder("L1")
        gen = AdsorptionConfigurationGenerator(
            slab, sites, co, sampling=sampling
        )
        pipe = AdsorptionConfigurationPipeline(
            gen,
            [
                GeometryFilter(scale=1.0),
                LennardJonesEnergyFilter(e_cut=50.0),
                AdsorbateStrainFilter(max_strain=5.0),
            ],
        )
        dedup = TrialDeduplicator(cutoff=4.5)
        for rec in pipe.run_screened(materialize_rejected=False):
            if isinstance(rec, Record) and rec.first_failed is None:
                dedup.evaluate(rec.trial)
                _ = bliss_key(
                    rec.trial.atoms, n_substrate=rec.trial.natoms_substrate
                )
                _ = local_bliss_key(
                    rec.trial.atoms, n_substrate=rec.trial.natoms_substrate
                )
                break

    upstream_deprecations = [
        w
        for w in caught
        if issubclass(w.category, DeprecationWarning)
        and any(
            pkg in str(w.filename) or pkg in str(w.message).lower()
            for pkg in ("arrayff", "graphatoms", "adsorption")
        )
    ]
    assert upstream_deprecations == []
