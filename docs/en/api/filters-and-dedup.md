# Pipeline, Filters & Deduplication

## Base Types & Canonical Key (`adsorption.base`)

::: adsorption.base
    options:
      members:
        - Trial
        - Verdict
        - AdsorptionConfigurationGeneratorABC
        - AdsorptionConfigurationFilterABC
        - FilterStage
        - canonical_key

## Evaluation Pipeline (`adsorption.base.pipeline`)

::: adsorption.base.pipeline
    options:
      members:
        - AdsorptionConfigurationPipeline
        - Record
        - evaluate_trial

## Screening & Strain Filters (`adsorption.filters`)

::: adsorption.filters
    options:
      members:
        - GeometryFilter
        - AdsorbateStrainFilter
        - LennardJonesScreenFilter
        - LennardJonesEnergyFilter
        - EnergyFilter
        - OptimizedEnergyFilter

## Deduplication Stages (`adsorption.dedup`)

::: adsorption.dedup
    options:
      members:
        - TrialDeduplicator
        - BasinDeduplicator
        - bliss_key
        - local_bliss_key
