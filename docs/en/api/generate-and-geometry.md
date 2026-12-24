# Generation & Geometry (`generate` / `geometry`)

## Generators & Sampling (`adsorption.generate`)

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

## Adsorbate Sources & Conformers (`adsorption.generate.adsorbate`)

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

## Covering-Radius Ladder (`adsorption.generate.ladder`)

::: adsorption.generate.ladder
    options:
      members:
        - LADDER_RUNGS
        - LadderRung
        - ladder_rung
        - coverage_radius_to_grid
        - sampling_from_ladder

## Site Sources, Grids & Contacts (`adsorption.geometry`)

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
