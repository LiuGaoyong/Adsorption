# 示例总览

`Adsorption` 仓库的 `examples/` 目录内置四组可复现的基准算例库与文献 DFT 对照工作流：

<div class="grid cards" markdown>

-   :material-atom:{ .lg .middle } **`examples/0-SingleSite/`**

    ---

    96 组单一位点基准组合，覆盖多种底物核与典型吸附质，由统一的清单与模板渲染生成。

-   :material-grid:{ .lg .middle } **`examples/1-MultiSite/`**

    ---

    6 个多位点周期表面与纳米团簇体系，演示对称约化位点枚举与全局去重流程。

-   :material-molecule:{ .lg .middle } **`examples/2-FlexibleAdsorbate/`**

    ---

    柔性烃类吸附案例（正己烷与 1,5-己二烯），展示旋转异构体 / ETKDG 构象系综与应变筛选。

-   :material-flask-outline:{ .lg .middle } **`examples/dft-ref-case/`**

    ---

    7 项公开发表的 DFT 吸附文献基准，在等候选预算下对比确定性网格与随机采样，并提供势阱容差标定与召回分析。

</div>

详细渲染规则、密度档位覆写、`BATCH_DRIVER=1` 批运行与集群配置请见[案例库与 DFT 基准工作流](workflows.md)。
