# API 总览

`adsorption` 的公共 API 按双阶段架构划分为模块化子包，覆盖构型生成、几何、筛选与去重、顺序共吸附、系综与召回分析、批量弛豫及 GCMC 桥接：

| 参考页面 | 涵盖模块 |
| --- | --- |
| [构型生成与几何（generate / geometry）](generate-and-geometry.md) | `adsorption.generate`、`adsorption.generate.adsorbate`、`adsorption.generate.ladder`、`adsorption.geometry` |
| [流水线、筛选与去重（base / filters / dedup）](filters-and-dedup.md) | `adsorption.base`、`adsorption.base.pipeline`、`adsorption.filters`、`adsorption.dedup` |
| [共吸附、分析、弛豫与 GCMC](coadsorption-analysis-and-mc.md) | `adsorption.coadsorption`、`adsorption.analysis.*`、`adsorption.relax.relax`、`adsorption.runner`、`adsorption.mc_bridge` |

顶层包 `adsorption` 采用惰性导出机制，仅在访问具体符号时加载对应子模块，冷启动约 `5 ms`，不会主动引入 `torch`、`ray` 或 `pymatgen`。
