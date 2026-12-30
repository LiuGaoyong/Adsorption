# 位点、取向与采样阶梯

Process A 将确定性吸附候选构型构造为五个物理维度的笛卡尔积：**吸附位点**、**吸附质构象**、$S^2$ 上的**逼近方向**、$SO(3)$ 上的**分子取向**以及**径向锚定距离** $d$。

## 位点源（`SiteSource`）

所有位点源均实现 `adsorption.geometry` 中的 `SiteSource` 接口，返回包含位点核原子索引（`core`）、外法向量与局部坐标系 `SiteFrame` 的 `ResolvedSites`：

| 位点源 | 功能与适用场景 |
| --- | --- |
| `GraphAtomsSites` | 调用 `graphatoms.system.adsorption` 枚举至 `max_ncore` 的表层顶位、桥位与穴位，并通过精确 BLISS（`reduce_method="bliss"`）或 WL 轨道完成对称约化。支持 `exclude_adsorbate_atoms=True` 与 `respect_tags=True`，准确识别共吸附引起的表面对称性破缺位点。 |
| `AutoSites` | 面向平板与纳米团簇的默认便捷源，自动提取对称不等价的暴露位点。 |
| `TopLayerSites` | 保留全部表层暴露原子，不做对称约化。 |
| `ExplicitSites` | 直接接收用户指定的核原子索引（如 `[0]` 或 `[[0], [0, 1], [0, 1, 2]]`）。 |
| `PymatgenSites` | 基于 `pymatgen.analysis.adsorption.AdsorbateSiteFinder` 的可选适配器（`adsorption[pymatgen]`）。 |
| `AcatSites` | 基于 `acat` 的可选适配器（`adsorption[acat]`）。 |
| `WardSiteSelection` | 基于局部环境描述符的层次 Ward 聚类，用于从无序或非晶纳米颗粒表面筛选代表性位点。 |

## 取向网格与分子形状自动识别

`build_orientation("auto", adsorbate, n=n_rot)` 通过 `detect_shape` 分析分子转动惯量张量，自动选取最小非冗余转动流形：

- **单原子**（`"atom"`）：单位恒等旋转（`n_rot = 1`）。
- **线性分子**（`"linear"`）：单位球面 $S^2$（如 `ShortestArcSet`），消除绕分子轴的冗余自旋。
- **平面或三维多原子分子**（`"nonlinear"`）：在完整 $SO(3)$ 流形上使用 **Super-Fibonacci 四元数序列**（`SuperFibonacciSO3`），实现近最优球面分散度并避免欧拉角极点聚集。

逼近方向 $\widehat{OA}$ 采用**球面 Fibonacci 网格**（`FibonacciGrid`）；默认开启 `hemisphere=True`，仅枚举指向表层外法向一侧的方向。

## 等角覆盖半径采样阶梯（`L1`–`L5`）

为避免分别手动调参 `n_oa`、`n_rot` 与 `d_step`，`adsorption 0.4` 提供五档按凸包精确等角覆盖半径 $\theta_{\mathrm{cov}}$ 配对的标准阶梯（`LADDER_RUNGS` / `Sampling.from_ladder`，$S^2$ 球面 Fibonacci 方向与 $\mathrm{SO}(3)$ Super-Fibonacci 旋转的覆盖半径误差不超过 $0.2^\circ$），并保留 `coverage_radius_to_grid` 用于任意自定义角度的解析反演：

| 阶梯 | `n_oa` | `n_rot` | $\theta_{\mathrm{cov}}$ (°) | `d_step` (Å) |
| --- | ---: | ---: | ---: | ---: |
| `L1` | 7 | 71 | 58.6 | 0.50 |
| `L2` | 12 | 141 | 45.1 | 0.35 |
| `L3` | 25 | 438 | 31.3 | 0.25 |
| `L4` | 50 | 1116 | 22.2 | 0.20 |
| `L5` | 100 | 3200 | 15.6 | 0.15 |

对于 `coverage_radius_to_grid` 中的自定义目标角度：

- 在 $S^2$ 上，半径为 $\theta$ 的球冠面积为 $2\pi(1 - \cos\theta)$，由此确定 $N_{OA}(\theta)$；
- 在 $SO(3)$ 上（半角坐标 $r = \theta/2$ 下 $\mathbb{R}P^3$ 总体积为 $\pi^2$），单位 $S^3$ 精确测地球体积 $2\pi\left(r - \frac{1}{2}\sin(2r)\right)$（小角极限趋近 $\frac{4}{3}\pi r^3$）确定 $N_{\mathrm{rot}}(\theta)$；
- 径向步长 `d_step` 随 $\theta_{\mathrm{cov}}$ 线性缩放（$20^\circ$ 对应 $0.25\,\text{\AA}$）。

```python
from adsorption.generate import Sampling, ladder_rung, coverage_radius_to_grid

rung = ladder_rung("L3")
print(rung.theta_cov_deg, rung.n_oa, rung.n_rot, rung.d_step)

sampling = Sampling.from_ladder("L3", hemisphere=True)
custom_rung = coverage_radius_to_grid(18.0)
```

## 柔性吸附质：`RotamerEnsemble` 与 `ETKDGEnsemble`

含可旋转键的柔性吸附质通过刚性构象系综（`AdsorbateSource`）表达：

- `SingleAdsorbate`：单一刚性构象；
- `ExplicitEnsemble`：用户显式传入一组 ASE `Atoms` 构象；
- `ETKDGEnsemble`：基于 RDKit ETKDGv3 的构象生成与 RMSD 去重；
- `RotamerEnsemble`：杂化感知的系统二面角旋转异构体枚举（`dihedrals="auto"` 通过 RDKit 自动识别 $sp^3$–$sp^3$、$sp^3$–$sp^2$ 与共轭扭转角），结合分子内碰撞过滤、能量剪枝（`prune_by_energy`）与对称去重（`deduplicate_rigids`）。

## 自适应锚定距离下界

当 `d_min=None`（默认）时，`adaptive_bounds` / `adaptive_contact` 依据与 `GeometryFilter` 同源的 KIM Lennard-Jones $\sigma$ 半径自动计算位点核原子与吸附质间的硬球接触距离，避免候选构型一开始就嵌入排斥核内部，同时以上界 `d_max` 限定最大锚定距离。
