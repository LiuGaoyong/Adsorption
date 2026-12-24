# 命令行与任务运行器

`adsorption` 在 `pyproject.toml` 中注册了三个命令行入口：

| 命令 | 入口模块 | 核心用途 |
| --- | --- | --- |
| `adsorption-run` | `adsorption.runner:run` | Hydra 驱动的吸附构型生成、批量筛选与全局去重 |
| `adsorption-relax` | `adsorption.relax.cli:main` | 批量机器学习势/ASE 弛豫（`run`）与文献基准势阱召回分析（`recall`） |
| `adsorption-light` | `adsorption.analysis.light:main` | 免能量评估的几何覆盖度与筛选统计诊断 |

## 运行吸附筛选任务（`adsorption-run`）

`adsorption-run` 读取单一 Hydra YAML 配置（默认打包为 `src/adsorption/runner/run.yaml`），统一声明底物、吸附质、位点源、采样协议、筛选链、存储选项、候选预算与并行引擎：

```bash
adsorption-run                                      # 使用默认打包配置
adsorption-run parallel.n_jobs=4 outputs=./runs/cu  # Hydra 命令行覆写参数
adsorption-run start=1 stop=500 storage.xyz=true    # 分段运行并导出 accepted.xyz
```

输出目录 `outputs` 下的核心文件：

- `records.jsonl`：逐条记录候选的判定结果（默认仅保留通过项，可通过 `storage.records` 调整）；无论选用何种并行后端，均严格按 1-based 候选索引保序落盘。
- `accepted.db`：ASE SQLite 数据库，默认仅保存吸附质原子与底物元信息以实现 `O(1)` 流式低内存读写。
- `accepted.xyz`：启用 `storage.xyz=true` 时导出的自包含扩展 XYZ 文件，帧头记录 `n_substrate`、候选索引、位点与构象编号，可直接拷贝至 GPU/HPC 节点用于后续弛豫。
- `summary.json`：任务汇总统计、各阶段通过计数、解析后的并行引擎与工作进程数。

!!! warning "候选预算保护"
    当枚举的候选总数超过 `budget.max_candidates` 时，`adsorption-run` 会拒绝启动，防止过密网格造成意外的笛卡尔积组合爆炸。

## 批量弛豫与召回率分析（`adsorption-relax`）

将 `accepted.xyz` 直接输入 `adsorption-relax run` 进行批量结构优化（可在独立的机器学习势或 GPU 环境中运行）：

```bash
adsorption-relax run runs/cu/accepted.xyz \
    --out runs/cu/relaxed \
    --calculator nequip --model-path model.nequip.pth \
    --free-layers 2 --engine ray --n-jobs 16 --cpus-per-actor 4
```

常用参数说明：

- `--start` / `--stop`：拆分大规模轨迹并基于已有 `relax.jsonl` 自动断点续算。
- `--lj-prerelax`：调用机器学习势前先执行快速的刚体通用 Lennard-Jones 预弛豫，记录 `lj_energy`、`lj_steps`、`lj_converged` 与 `lj_shift`，降低初始极端受力引发外推发散的风险。
- `--calculator module:factory`：动态加载任意自定义 ASE 计算器工厂函数。

使用 `adsorption-relax recall` 跨多个任务汇总势阱聚类结果并评估对文献参考构型的召回率：

```bash
adsorption-relax recall \
    --run deterministic/L3=runs/cu/relaxed \
    --references reference.yaml \
    --out runs/cu/analysis
```

## 几何诊断工具（`adsorption-light`）

无需能量计算器即可统计角覆盖度、锚定距离分布及各筛选阶段的拒绝比例：

```bash
adsorption-light runs/cu/records.jsonl --out runs/cu/light_report
```
