# 流水线、筛选与去重

## 基础类型与规范键（`adsorption.base`）

::: adsorption.base
    options:
      members:
        - Trial
        - Verdict
        - AdsorptionConfigurationGeneratorABC
        - AdsorptionConfigurationFilterABC
        - FilterStage
        - canonical_key

## 评估流水线（`adsorption.base.pipeline`）

::: adsorption.base.pipeline
    options:
      members:
        - AdsorptionConfigurationPipeline
        - Record
        - evaluate_trial

## 几何、应变与能量筛选器（`adsorption.filters`）

::: adsorption.filters
    options:
      members:
        - GeometryFilter
        - AdsorbateStrainFilter
        - LennardJonesScreenFilter
        - LennardJonesEnergyFilter
        - EnergyFilter
        - OptimizedEnergyFilter

## 交换对称去重（`adsorption.dedup`）

::: adsorption.dedup
    options:
      members:
        - TrialDeduplicator
        - BasinDeduplicator
        - bliss_key
        - local_bliss_key
