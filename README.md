# HDBSCAN Factor Clustering

简体中文 | [English](README.en.md)

`skill-hdbscan-factor-clustering` 是一个独立的 QuantSkills Community Project，用于执行 `HDBSCAN Factor Clustering` 方法，并按冻结的时间边界输出可审计的研究结果。

## 适用边界

- 适用于：使用本仓库声明的 `HDBSCAN Factor Clustering` 方法处理本地因子面板。
- 方法专属的排除条件和失败规则见 `SKILL.md`。
- Valid 和 OOS/holdout 不得违反 `SKILL.md` 中的冻结与防泄漏规则。

## 方法原理

HDBSCAN 是密度聚类方法，不要求预先指定簇数，并允许将无法稳定归入任何高密度区域的因子标记为噪声。本实现先把训练期 IC、layer spread 和可选分层曲线拼接为因子特征矩阵，执行按特征标准化、最多 96 个 PCA 成分降维及逐因子行归一化，再在该嵌入上运行 sklearn HDBSCAN。

聚类固定使用 `cluster_selection_method=eom`、`allow_single_cluster=False`、`n_jobs=1` 和 `copy=True`。噪声因子保留为簇 `-1`，写入审计结果，但不产生代表因子；若全部因子均为噪声，程序保留审计文件并拒绝生成空的标准因子集。

## 训练期预处理与代表因子

1. 输入至少包含 `date`、`factor`、`ic`、`layer_spread`，可附加 `layer_N` 列。
2. 所有标准化、方向统一、中位数填补和 PCA 仅使用声明的 Train 区间。
3. `min_cluster_size` 控制最小簇规模；`min_samples` 控制密度判断的保守程度。
4. 每个非噪声簇按 `0.80 × 稳健质量 + 0.20 × 嵌入中心性` 选择真实代表因子。
5. 每个因子的 membership probability、噪声状态和簇分配均写入输出。

## 关键参数

| 参数 | 含义 |
|---|---|
| `--min-cluster-size` | 最小簇规模，必须介于 2 和可用因子数之间 |
| `--min-samples` | 核心点密度阈值；越大通常产生更多噪声 |
| `--random-state` | Train-only PCA 的随机种子与审计字段 |
| `--manifest` | 可选冻结候选因子清单 |
| `--impute-missing` | 显式允许训练期中位数填补 |

## 主要输出

| 文件 | 内容 |
|---|---|
| `ranked_factor_set.json` | 非噪声簇代表组成的标准因子集 |
| `cluster_assignments.csv` | 簇标签、噪声标记、membership probability 与代表标记 |
| `train_embedding.npy` | Train-only 标准化 PCA 嵌入 |
| `method_metadata.json` | HDBSCAN 参数、噪声策略和曲线审计 |
| `audit_receipt.json` | 输入输出哈希、因子数、离群数量和时间边界 |

## 适用场景与限制

- 适合簇数未知、密度不均且需要显式识别离群因子的因子池。
- 参数对结果影响明显；较大的 `min_samples` 可能使大量因子成为噪声。
- 小样本或弱结构数据可能全部成为噪声，此时方法会失败关闭。
- PCA 嵌入会压缩原始曲线信息，结果依赖预处理和样本区间。
- HDBSCAN 识别的是样本内密度结构，不保证 OOS 稳定性或投资收益。

## 研究披露

- 数据来源：仅使用公开数据、用户提供的本地数据或用户有权使用的材料，并记录数据血缘。
- 假设：明确时间语义、股票池、因子方向、缺失值和标签可用性。
- 参数：保存阈值、随机种子、时间切分、预处理和方法设置。
- 限制：披露样本依赖、不稳定性、近似计算、数据缺失和未覆盖的市场环境。
- 风险边界：所有产物仅用于量化研究与教育。

## 当前状态

- Catalog: `02.factor-selection`
- Workflow: `factor-screening`
- Validation: `runnable`
- License: `GPL-3.0-only`

当前仓库包含经过 smoke 测试的 Python CLI、独立依赖、合成示例和 pytest 测试。

## 可运行实现

```bash
python -m pip install -r requirements.txt
python scripts/run_hdbscan.py \
  --curves /path/to/train_curves.csv \
  --min-cluster-size 5 \
  --min-samples 5 \
  --output-dir /path/to/output \
  --train-start 2020-01-01 \
  --train-end 2023-12-31
python -m pytest -q
```

核心结构化输出为 `ranked_factor_set.json`，其 Profile 为 `ranked-factor-set` 1.0.0；其余文件用于方法审计与复现。

## 入口

- `SKILL.md`：权威 Skill 指令和 QuantSkills frontmatter。
- `references/protocol.md`：时间边界、输入审计和输出验收。
- `references/source_boundary.md`：数据、许可证、隐私和研究风险边界。

## 声明

本项目仅用于量化研究与教育，不构成投资建议、收益保证或生产上线批准。
