# 顺序共吸附、系综热力学与 GCMC

在真实催化工作覆盖度下，吸附质之间的横向相互作用及旁观共吸附物种会打破表面对称性、改变优势吸附位点，并使多个热力学竞争势阱同时占据显著布居。`adsorption 0.4.1` 提供三项紧密衔接的能力来系统刻画有限覆盖度表面。

## 顺序多分子与共吸附（`SequentialAdsorptionRunner`）

`SequentialAdsorptionRunner` 通过束搜索（beam-pruned）逐级累加构建同组分高覆盖度（如 `[CO, CO, CO]`）或异组分共吸附（如 `[HCOOH, H2O]`）构型库：

1. **对称破缺空位识别**：针对第 $k - 1$ 阶段保留的每个父构型，调用 `GraphAtomsSites(exclude_adsorbate_atoms=True, respect_tags=True, reduce_method="bliss")`，精确区分受已有吸附质诱导产生对称破缺的空位。
2. **三角色候选生成**：在放置第 $k$ 个物种时显式追踪 `n_clean_substrate` 与 `adsorbate_groups`，确保同种吸附质在去重时保持严格交换对称性。
3. **零 `Atoms` 筛选与弛豫**：串联 `GeometryFilter`、可选 `AdsorbateStrainFilter`、去重阶段以及任意 ASE/MLIP 计算器弛豫。
4. **两级基元 + 势阱剪枝**：通过 `classify_motifs_and_basins(distinguish_inter_adsorbate_hbond=True)` 合并等价势阱，保留能量窗口 `energy_window` 内的前 `beam_width` 个父结构，并输出逐阶段的 Boltzmann 系综热力学统计。

```python
from ase.build import fcc111, molecule
from ase.calculators.emt import EMT

from adsorption.coadsorption import SequentialAdsorptionRunner
from adsorption.generate import Sampling
from adsorption.relax.relax import RelaxSettings

slab = fcc111("Cu", size=(3, 3, 3), vacuum=10.0, orthogonal=True)
runner = SequentialAdsorptionRunner(
    slab,
    sampling=Sampling.from_ladder("L1"),
    calculator=EMT(),
    beam_width=4,
    energy_window=0.5,
    temperature=500.0,
    relax_settings=RelaxSettings(fmax=0.05, max_steps=80, fix_substrate=True),
)
result = runner.run([molecule("CO"), molecule("CO")])
print(result.final_stage.n_unique_basins, result.final_stage.ensemble.f_conf)
```

## Boltzmann 构象系综热力学

相比仅依赖 $0\,\text{K}$ 全局能量最低点 $E_0$，`adsorption.analysis.ensemble`（`boltzmann_ensemble` 与 `ensemble_from_structures`）基于全部已发现势阱 $\{E_i\}$ 及其轨道/对称简并度 $\{g_i\}$ 计算有限温度配分统计量：

$$
F_{\mathrm{conf}}(T) = E_0 - k_B T \ln \left( \sum_{i} g_i \exp\!\left( -\frac{E_i - E_0}{k_B T} \right) \right)
$$

$$
p_i = \frac{g_i e^{-(E_i - E_0)/(k_B T)}}{\sum_j g_j e^{-(E_j - E_0)/(k_B T)}}, \qquad
S_{\mathrm{conf}}(T) = \frac{\langle E \rangle - F_{\mathrm{conf}}(T)}{T}, \qquad
n_{\mathrm{eff}}(T) = \exp\!\left(\frac{S_{\mathrm{conf}}(T)}{k_B}\right)
$$

`BoltzmannEnsembleResult` 同时输出**简并度加权**结果（`f_conf`、`s_conf`、
`n_eff` —— 含势阱轨道简并度 `g_i` 的有效微观态数目）、势阱级 Shannon 有效态数
（`n_eff_basins` $= \exp(-\sum_i p_i \ln p_i)$）以及**去简并下界**（$g_i = 1$：
`f_conf_unique`、`s_conf_unique`、`n_eff_unique`），方便定量评估覆盖度与温度上升时
构象熵对吸附自由能的修正。

## 位点感知 GCMC 桥接（`AdsorptionPoseProposal`）

`adsorption.mc_bridge.AdsorptionPoseProposal` 将洁净基底位点中心（来自任意未作
对称约化的位点源，`unique=False`）与 `arrayff.mc.MoleculeInsertDeleteMove`
衔接：

- **插入提议（`proposal_sampler`）**：以空位洁净基底位点中心为均值，从周期各向
  同性高斯混合分布（带宽 $\sigma_{\mathrm{pos}}$，指定 `z_bounds` 时按截断正态处理）
  与均匀底分布（权重 `uniform_weight`，默认 `0.05`）混合采样质心，并在 $SO(3)$
  上按 Haar 均匀分布抽取分子取向；若全部位点空间饱和，则平滑退化为均匀分布采样。
- **删除逆概率（`reverse_log_q`）**：基于同一混合分布（配合 MST 周期展开与上尾
  截断正态高精度计算）精确评估逆提议对数密度 $\log q(\mathbf{R})$，保证巨正则
  蒙特卡洛（GCMC）覆盖度平衡过程严格满足 Metropolis–Hastings 细致平衡条件。
