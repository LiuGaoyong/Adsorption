# Co-Adsorption, Analysis, Relaxation & GCMC

## Sequential Co-Adsorption (`adsorption.coadsorption`)

::: adsorption.coadsorption
    options:
      members:
        - SequentialAdsorptionRunner
        - CoadsorptionCandidate
        - CoadsorptionStageResult
        - CoadsorptionResult

## Conformational Ensembles (`adsorption.analysis.ensemble`)

::: adsorption.analysis.ensemble
    options:
      members:
        - BoltzmannEnsembleResult
        - boltzmann_ensemble
        - ensemble_from_structures

## Basins, Labels & Recall (`adsorption.analysis`)

::: adsorption.analysis.basins
    options:
      members:
        - fingerprint
        - cluster_minima
        - classify_motifs_and_basins

::: adsorption.analysis.labels
    options:
      members:
        - LabelThresholds
        - adsorbate_bonds
        - label_structure

::: adsorption.analysis.recall
    options:
      members:
        - load_run
        - analyse_runs
        - write_report

## Batch Relaxation & Runner (`adsorption.relax.relax` / `adsorption.runner`)

::: adsorption.relax.relax
    options:
      members:
        - ENGINES
        - RelaxSettings
        - lj_prerelax
        - relax_structure
        - run_relax

::: adsorption.runner
    options:
      members:
        - RunSummary
        - build_generator
        - load_config
        - run
        - run_config

## GCMC Bridge (`adsorption.mc_bridge`)

::: adsorption.mc_bridge
    options:
      members:
        - AdsorptionPoseProposal
