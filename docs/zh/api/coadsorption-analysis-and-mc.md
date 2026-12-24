# 共吸附、分析、弛豫与 GCMC

## 顺序共吸附运行器（`adsorption.coadsorption`）

::: adsorption.coadsorption
    options:
      members:
        - SequentialAdsorptionRunner
        - CoadsorptionCandidate
        - CoadsorptionStageResult
        - CoadsorptionResult

## 构象系综热力学（`adsorption.analysis.ensemble`）

::: adsorption.analysis.ensemble
    options:
      members:
        - BoltzmannEnsembleResult
        - boltzmann_ensemble
        - ensemble_from_structures

## 势阱聚类、标注与召回率（`adsorption.analysis`）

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

## 批量弛豫与任务运行器（`adsorption.relax.relax` / `adsorption.runner`）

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

## GCMC 桥接器（`adsorption.mc_bridge`）

::: adsorption.mc_bridge
    options:
      members:
        - AdsorptionPoseProposal
