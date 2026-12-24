# 构型生成与几何（`generate` / `geometry`）

## 构型生成器与采样协议（`adsorption.generate`）

::: adsorption.generate
    options:
      members:
        - AdsorptionConfigurationGenerator
        - RandomConfigurationGenerator
        - Sampling
        - BoundAdsorbate
        - build_orientation
        - detect_shape
        - SiteFrame
        - compute_site_frame
        - generate_adsorption_poses

## 吸附质源与构象系综（`adsorption.generate.adsorbate`）

::: adsorption.generate.adsorbate
    options:
      members:
        - RigidAdsorbate
        - AdsorbateSource
        - SingleAdsorbate
        - ExplicitEnsemble
        - ETKDGEnsemble
        - RotamerEnsemble
        - prune_by_energy
        - deduplicate_rigids

## 等角覆盖半径阶梯（`adsorption.generate.ladder`）

::: adsorption.generate.ladder
    options:
      members:
        - LADDER_RUNGS
        - LadderRung
        - ladder_rung
        - coverage_radius_to_grid
        - sampling_from_ladder

## 位点源、网格与接触距离（`adsorption.geometry`）

::: adsorption.geometry
    options:
      members:
        - AutoSites
        - ExplicitSites
        - TopLayerSites
        - GraphAtomsSites
        - PymatgenSites
        - AcatSites
        - WardSiteSelection
        - SiteSpec
        - ResolvedSites
        - SiteGeometry
        - build_site
        - FibonacciGrid
        - SuperFibonacciSO3
        - adaptive_contact
        - adaptive_bounds
        - pair_floor
        - displacements_mic
