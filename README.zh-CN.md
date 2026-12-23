# AI Leaderboard — 方法论、公开得分数据与算法

本仓库开源 [AI Leaderboard](https://aileaderboard.io) 排行榜所使用的数据来源说明、纯得分数据集及独立可复现的 **`AIL-BT v2.0`** 排序算法实现。

[English README](README.md) · [完整数学与算法规范 (METHODOLOGY.md)](METHODOLOGY.md)

## 仓库定位与范围

本仓库**仅**用于排行榜的数据来源披露、算法透明化与第三方独立复现：

- **包含内容：**
  - 公开评测基准的客观得分（`data/scores.json` 与 `data/scores.csv`）及可追溯的原始出处链接（`sourceUrl`）。
  - 运行排序算法所必需的最小模型/基准结构化元信息（标识符、厂商名称、生命周期/开放类型、单位、指标方向、评测族归属与领域隶属权重）。
  - 零外部依赖的 TypeScript **`AIL-BT v2.0`** 独立求解器（`algorithm/`）。
  - 评测方法论与数学公式规范（`METHODOLOGY.md`）。
- **不包含内容：**
  - 模型简介、基准描述文字、编辑分析正文（HTML）、定价说明或任何站内文案。
  - 厂商介绍、图标/图片资源、SEO 文本以及热度/流量遥测数据。

## 当前数据快照

来自 `data/metadata.json`（算法版本 `AIL-BT v2.0`）：

| 指标 | 数量 |
| --- | ---: |
| 含 ≥ 1 条得分的模型数 | 626 |
| 被引用的评测基准数 | 402 |
| 参与求解的原子基准数（≥ 4 模型且未剔除） | 283 |
| 剔除的基准数（复合指数 / 非能力效率指标等） | 41 |
| 稀疏基准数（< 4 模型，保留用于审计） | 78 |
| 去重后的 `(模型, 基准)` 得分记录数 | 15,410 |
| 实际参评 `AIL-BT v2.0` 的模型数 | 594 |
| 评测族（Family）总数 | 191 |
| 求解器使用的有效实测记录数 | 14,576 |
| 满足严格 6/6 核心域覆盖的在役模型数 | 180 |
| 满足 ≥ 5/6 核心域覆盖的模型数 | 325 |
| 满足 ≥ 4/6 核心域覆盖的模型数 | 378 |

## 目录结构

```text
.
├── README.md                  # 英文说明与快速上手
├── README.zh-CN.md            # 中文说明与快速上手
├── METHODOLOGY.md             # AIL-BT v2.0 完整数学与算法规范
├── package.json               # 零依赖 Node.js 脚本（compute / test）
├── tsconfig.json              # 严格 TypeScript 配置（可擦除语法）
├── algorithm/
│   ├── types.ts               # 数据集与输出类型定义
│   ├── domains.ts             # 11 大领域定义、跨界归属权重、评测族规则与剔除列表
│   ├── ail-bt.ts              # AIL-BT v2.0 求解器、Laplace 置信区间与偏好校准
│   ├── index.ts               # 统一导出入口
│   ├── compute.ts             # 零依赖命令行复现工具
│   └── ail-bt.test.ts         # 单元测试与数据集完整性/复现验证
└── data/
    ├── models.json            # 最小模型结构化元数据
    ├── benchmarks.json        # 最小基准结构化与领域归属元数据
    ├── scores.json            # 去重后的纯得分记录与 sourceUrl
    ├── scores.csv             # scores.json 的 CSV 镜像
    └── metadata.json          # Schema 版本、导出时间与统计汇总
```

## 数据来源声明

本站不开展闭源私有的暗箱评测，也未宣称对所有模型进行了独立重跑。所有导出得分均收集并整理自以下两类公开渠道：

1. **第三方独立评测机构与公开榜单**：全球公开的独立评测榜单、学术基准排行榜、开放评测社区及开源仓库公布的测试结果与基准元信息。
2. **模型厂商官方公开披露**：官方发布公告、技术报告、学术论文、System Card、Model Card 以及 Hugging Face / GitHub 官方仓库披露的数据。

凡已收录公开来源链接的记录，均保留在以下字段中以供核查：
- `data/scores.json` / `data/scores.csv` 中的 `sourceUrl`
- `data/benchmarks.json` 中的 `paperUrl` 与 `leaderboardUrl`

> **去重与勘误说明**：同一 `(modelSlug, benchmarkSlug)` 组合按 `metricDirection`（`higher` 取最高、`lower` 取最低）保留最优公开成绩。如发现数据过期或有误，欢迎携带原始来源链接联系 [contact@aileaderboard.io](mailto:contact@aileaderboard.io) 提交勘误。

## 数据格式

### `data/models.json`
仅包含 `slug`、`name`、`providerSlug`、`providerName`、`lifecycleStatus`（`active` / `preview` / `retired` / `deprecated`）、`accessType`（`open-weights` / `restricted-weights` / `open-pending` / `api-only`）以及可选的 `releaseDate`（`YYYY-MM-DD`）。

### `data/benchmarks.json`
仅包含 `slug`、`shortName`、`family`、`category`、`subcategory`、`metricUnit`、`metricDirection`、`benchmarkStatus`（`frontier` / `saturated` / `niche`）、`domains`、`excluded`，以及可选的 `paperUrl`、`leaderboardUrl`。

### `data/scores.json` 与 `data/scores.csv`
- JSON 字段：`modelSlug`、`benchmarkSlug`、`score`、可选 `sourceUrl`。
- CSV 列名：`model_slug,benchmark_slug,score,source_url`。

## 零依赖本地复现

需要 **Node.js ≥ 22.18.0**（使用原生 TypeScript 执行与 `node:test`，无需安装任何 npm 依赖）。

```bash
# 计算并输出严格 6/6 核心域覆盖的 AIL 综合榜（Top 20 在役模型）
node algorithm/compute.ts

# 输出指定细分领域榜（如 coding、agentic、reasoning、math、science 等）
node algorithm/compute.ts --domain coding --top 15

# 放宽核心域覆盖门槛或包含退役模型
node algorithm/compute.ts --min-domains 5 --top 30 --include-retired

# 导出完整计算快照（含 11 个领域、基准审计与稀疏矩阵）
node algorithm/compute.ts --out snapshot.json

# 运行单元测试及数据集完整性/复现测试
node --test algorithm/ail-bt.test.ts
```

也可通过 npm 脚本运行：`npm run compute` 与 `npm test`。

## 核心算法概览（`AIL-BT v2.0`）

1. **异构量纲标准化与单调饱和压缩**：翻转越低越优指标，无界量纲用 IQR-Logistic 映射，饱和基准采用严格单调对数凹压缩（`k = 6.0`），并按 Top-15 头部离散度自适应标定软胜率温度。
2. **平局感知成对 Bradley-Terry 图**：仅在两模型共同参评的原子基准上建边，缺测不补零、不插补，高分饱和区自动衰减平局质量。
3. **模型-评测族几何平均预算分摊**：按模型在各评测族的参评次数做 `1 / sqrt(c_a · c_b)` 分摊，杜绝同源变体挤压独立基准与跨版本预算泄漏。
4. **双阶段求解与局部邻域核 Fisher 归一化**：基于 Pass 1 有效邻域对手度与局部核归一化边权，并融合全量与 Top-20 前沿子集 Spearman 相关度（`0.4 · ρ_all + 0.6 · ρ_top20`）在 Pass 2 重新求解。
5. **Laplace 置信区间与动态门槛**：经精确 Hessian 求逆与零空间投影输出 95% 置信区间（±CI）；评测族 ≥ 18 的大域默认要求 ≥ 3 族、小域 ≥ 2 族。
6. **领域标准分加权与偏好校准**：对六大核心域标准分 `z` 加权后再经 Sigmoid 映射至 `0–100`；支持基于伴随方程隐式微分与 KL 正则 L-BFGS 的个性化偏好校准。

### 默认六大核心领域权重

| 核心领域 | Slug | 默认权重 |
| --- | --- | ---: |
| 代码与软件工程 | `coding` | 25% |
| 智能体工作 | `agentic` | 25% |
| 通用推理 | `reasoning` | 20% |
| 数学推理 | `math` | 10% |
| 通识与事实知识 | `knowledge` | 10% |
| 科学与实验计算 | `science` | 10% |

五个扩展/专项领域（`multimodal`、`long-context`、`writing`、`professional`、`cybersecurity`）独立拟合排名，不计入通用综合指数。

完整公式与超参数说明见 [METHODOLOGY.md](METHODOLOGY.md)。

## 开源协议

本仓库采用双协议分目录授权（总览见 [LICENSE](LICENSE)）：

- **算法代码（`algorithm/`）：** **[GNU General Public License v3.0（GPL-3.0-only）](https://www.gnu.org/licenses/gpl-3.0.html)**，完整法律文本见 [LICENSE-CODE](LICENSE-CODE)。
- **数据与文档（`data/`、`README.md`、`README.zh-CN.md`、`METHODOLOGY.md`）：** **[知识共享署名-相同方式共享 4.0 国际许可协议（CC BY-SA 4.0）](https://creativecommons.org/licenses/by-sa/4.0/deed.zh)**，完整法律文本见 [LICENSE-DATA](LICENSE-DATA)。

核心条款说明：
- **协议兼容性**：Creative Commons 官方认定 **GPL-3.0** 与 **CC BY-SA 4.0** **单向兼容**（CC BY-SA 4.0 的改编作品可采用 GPL-3.0 发布，反之不行）。
- **署名（Attribution）**：复用、引用或重新分发本仓库的方法论、代码或数据集汇编时，请注明来源为 [AI Leaderboard](https://aileaderboard.io)。
- **相同方式共享 / 传染性开源（ShareAlike / Copyleft）**：对外公开分发的算法代码修改版须继续采用 GPL-3.0 开源；改编后的数据集汇编与文档须采用 CC BY-SA 4.0 或兼容协议发布。
- **第三方声明**：各评测基准名称、模型名称及原始公开评测结果归各自作者、模型厂商及评测机构所有。

