# 快速上手

本节演示 `adsorption` 的双阶段核心 Python 接口：**Process A**（确定性候选构型枚举）与 **Process B**（几何、应变、能量筛选与对称去重）。

## 单一位点确定性枚举

```python
from ase import Atoms
from ase.build import fcc111

from adsorption import (
    AdsorptionConfigurationGenerator,
    AdsorptionConfigurationPipeline,
    GeometryFilter,
)

slab = fcc111("Cu", size=(3, 4, 3), vacuum=10.0, orthogonal=True)
oxygen = Atoms("O")

generator = AdsorptionConfigurationGenerator(
    slab,
    0,          # 吸附中心：原子索引 0
    oxygen,     # 吸附质
    n_oa=50,    # 球面 Fibonacci 逼近方向数
    n_rot=1,    # 单原子无转动自由度
    n_d=6,      # 径向锚定距离数
    d_min=2.0,
    d_max=3.0,
)
filt = GeometryFilter(sigma={29: 2.338, 8: 3.0})
pipeline = AdsorptionConfigurationPipeline(generator, [filt])

for record in pipeline.accepted():
    print(record.trial.index, record.trial.meta["distance"])
```

## 多位点分子枚举与 `L1`–`L5` 采样阶梯

针对周期表面或纳米团簇上的多原子吸附质，推荐将 `GraphAtomsSites`（精确 BLISS 对称约化）、`Sampling.from_ladder`、`GeometryFilter`、`TrialDeduplicator` 与 `LennardJonesScreenFilter` 组合为一条完整流水线：

```python
from ase.build import fcc111, molecule

from adsorption import (
    AdsorptionConfigurationGenerator,
    AdsorptionConfigurationPipeline,
    GeometryFilter,
    LennardJonesScreenFilter,
    Sampling,
    TrialDeduplicator,
)
from adsorption.geometry import GraphAtomsSites

slab = fcc111("Cu", size=(4, 4, 3), vacuum=10.0, orthogonal=True)
co = molecule("CO")

generator = AdsorptionConfigurationGenerator(
    slab,
    GraphAtomsSites(max_ncore=3, reduce_method="bliss"),
    co,
    sampling=Sampling.from_ladder("L2"),
)

pipeline = AdsorptionConfigurationPipeline(
    generator,
    [
        GeometryFilter(),
        TrialDeduplicator(method="local_bliss"),
        LennardJonesScreenFilter(),
    ],
)

accepted = list(pipeline.accepted())
print(f"从 {len(generator)} 个候选中保留了 {len(accepted)} 个唯一构型")
```

## 确定性采样与随机基线对比

`RandomConfigurationGenerator` 保持完全一致的参数接口并额外接收 `seed`。每个候选的半球逼近方向、Haar 随机 $SO(3)$ 旋转与锚定距离均为 `(seed, index)` 的纯函数，因此可复现且支持按索引分段并行，便于在同等候选预算下对比确定性网格与随机采样的势阱召回率：

```python
from adsorption.generate import RandomConfigurationGenerator

rng_gen = RandomConfigurationGenerator(
    slab,
    GraphAtomsSites(max_ncore=3, reduce_method="bliss"),
    co,
    sampling=Sampling.from_ladder("L2"),
    seed=42,
)
```

继续阅读：

- 通过命令行运行 Hydra 任务：[命令行与任务运行器](cli.md)
- 深入了解位点源、`RotamerEnsemble` 与 `L1`–`L5` 阶梯：[位点、取向与采样阶梯](../user-guide/generation-and-sites.md)
