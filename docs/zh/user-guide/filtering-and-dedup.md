# 批量筛选、应变过滤与去重

Process B 通过 `AdsorptionConfigurationPipeline` 依次执行各筛选与去重阶段，并在首个拒绝阶段立即短路返回，确保高开销的能量计算仅作用于几何合理且拓扑唯一的候选结构。

```text
Trial ─► GeometryFilter（批量） ─► TrialDeduplicator ─► AdsorbateStrainFilter
      ─► LennardJonesScreenFilter ─► LennardJonesEnergyFilter ─► BasinDeduplicator
```

## 零 `Atoms` 批量几何筛选

`GeometryFilter` 为每个底物构建缓存的周期镜像空间树（`PeriodicImageTree`，底层委托 `arrayff.neighbors` / SciPy cKDTree），剔除任意吸附质–底物原子对间距低于 `pair_floor`（基于 Lennard-Jones $\sigma$ 或共价半径）的重叠构型。

在 `adsorption 0.4` 中，`GeometryFilter.evaluate_batch` 直接在 `(N, n_ads, 3)` 坐标数组上完成批量向量化评估，彻底消除逐条候选构造 ASE `Atoms` 的分配开销，将单候选几何筛选延迟降至数十微秒级。

## 吸附质应变过滤与 Lennard-Jones 能量分级

- **`AdsorbateStrainFilter`**：调用 `ArrayFF` 势函数评估分子内畸变能（相对气相参考构象），在进入昂贵弛豫前拦截严重扭曲的吸附构型。
- **`LennardJonesScreenFilter`**：基于 `ArrayFF`（`PowerRepulsion` / `Mie` / `LJ`）的刚性底物单点 Lennard-Jones 上界筛选。
- **`LennardJonesEnergyFilter`**：基于 `ArrayFF` `BatchedLBFGS` / `BatchedBFGS` 的固定底物刚体吸附质预弛豫，将弛豫后的结构与能量写入 `trial.meta["relaxed"]` 与 `trial.meta["relaxed_energy"]`，供下游阶段通过 `start_from="previous"` 接续。
- **`EnergyFilter` / `OptimizedEnergyFilter`**：计算器无关的抽象基类，支持接入任意自定义 ASE 或 `ArrayFF` 势函数。

## 交换对称去重（`adsorption.dedup`）

`adsorption.dedup` 提供两类流水线去重阶段，用于合并平移、点群对称及同种原子置换等价的吸附构型：

| 去重阶段 | 作用时机 | 支持的去重方法 |
| --- | --- | --- |
| `TrialDeduplicator` | 放置或几何筛选之后 | `bondlist`（默认）、`bliss`、`local_bliss` |
| `BasinDeduplicator` | 弛豫阶段之后（如 `LennardJonesEnergyFilter`） | 距离/键图指纹 + 能量容差 |

### 三种规范键模式

1. **`bondlist`（`canonical_key`）**：基于底物缓存行的排序键长列表哈希（`_fastkey.py`），对原子编号顺序不敏感，吞吐最高，适合前端粗筛。
2. **`bliss`（`bliss_key`）**：调用 `graphatoms.rigid_substrate_bliss_key` 计算精确规范图同构键，并在二次命中时缓存 `SubstrateReference`，保证同底物上的重复查询维持亚毫秒级延迟。
3. **`local_bliss`（`local_bliss_key`）**：调用 `graphatoms.local_adsorption_key` 计算局域吸附基元 BLISS 键，支持 `substrate_topology="binding"` / `"shell"` 与 `distance_mode="edge"`，非常适合大超胞及多分子共吸附体系。

!!! info "工作进程数无关的确定性结果"
    在并行运行（`adsorption-run`）时，工作进程先执行本地去重以压缩跨进程通信量，再由单写者驱动进程严格按照候选索引顺序全局重放 `TrialDeduplicator` 与 `BasinDeduplicator`。因此，最终保留的结构集合与 `records.jsonl` 与 `parallel.n_jobs` 及并行引擎选择完全无关（逐位一致）。
