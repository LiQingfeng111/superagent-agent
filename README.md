# SuperAgent

一个自动做机器学习算法发现的 agent。给定表格、文本或图像数据，它自己读数据、提方法族、
写代码、在沙箱里跑、看分数、改进方案，直到用满预算，最后冻结一个最优候选。

算法主体来自 **MLEvolve**（Du et al., *A Self-Evolving Framework for Automated Machine
Learning Algorithm Discovery*, [arXiv:2606.06473](https://arxiv.org/abs/2606.06473)，
上游 [InternScience/MLEvolve](https://github.com/InternScience/MLEvolve)，
base commit `f4a37b9`）。本仓库在其上做了若干有实测依据的修改，
逐项对照见 **[docs/changes-vs-paper.md](docs/changes-vs-paper.md)**。

---

## 它做什么

```
读数据与 schema
      │
      ▼
模型自己提出 3–6 个方法族 ──► 并行分支各占一族，保证起点不同
      │
      ▼
┌───────────────── Progressive MCGS 搜索 ─────────────────┐
│  选节点（UCT + 分段探索衰减 + 时间感知切换）              │
│      ↓                                                  │
│  生成代码（stepwise 三阶段 / diff 增量补丁）              │
│      ↓                                                  │
│  代码审查（可执行性检查）                                 │
│      ↓  execute_immediately=False，立即返回               │
│  独立执行池 → bubblewrap 沙箱训练 → supervisor 独立评分    │
│      ↓                                                  │
│  回传、写入实验记忆、更新搜索树                            │
│      ↓                                                  │
│  分支停滞 3 次 → 跨分支融合                               │
│  全局停滞 6 步 → 多分支聚合                               │
│  时间或预算到 90% → 立即强制融合                          │
└─────────────────────────────────────────────────────────┘
      │
      ▼
按验证分数冻结 → 在无标签测试集上预测
```

---

## 保留的论文机制

全部保留，没有做消融或关闭：

- **Progressive MCGS/UCT** 搜索图，分段探索衰减
- **时间感知的 explore-exploit 切换**（窗口 50%–70% 之后转为利用）
- **两种代码生成**：stepwise 三阶段流水线、diff SEARCH/REPLACE 增量补丁
- **Intra-branch Evolution**（分支内轨迹演化）
- **Cross-branch Fusion**（跨分支融合）
- **Multi-branch Aggregation**（根节点聚合）
- **Global Memory**（BM25 + FAISS 混合检索自己的搜索历史）
- **停滞检测**、并行分支、Top-K 节点选择

---

## 相对论文的修改（摘要）

每一项都在 `docs/changes-vs-paper.md` 写了触发原因和实测数据。摘几条：

| 改动 | 为什么 |
|---|---|
| **冷启动方法族**（新增） | 并行分支从同一起点出发，67% 的候选架构完全相同 |
| **重写融合/聚合触发** | 上游绝对小时窗口在 8h 运行里 6.7h 才触发，3 个融合节点全部 failed |
| **生成与执行分离** | `step()` 默认内联执行，3 个 worker 被长训练钉死，supervisor 空等 101 分钟、零调用 |
| **候选可读本地预训练权重** | 候选自己写的编码器因断网失败，还用零向量顶替把失败藏起来 |
| **剥离 Markdown 围栏** | `extract_code` 回退路径把 ` ```python ` 当代码，8 个候选废在 line 1 |
| **候选提示词方法学** | 编码缓存写盘 vs 内存、schema 列类型、API 签名核对等，均有实测支撑 |
| **可信评分** | metric 一律来自 supervisor 独立评测，不采信模型自报 |

**已移除**：外部网络检索组件（搜 GitHub 找参考实现）。命中率虽高，但 8 条结果里
5 条是 ★0 的不相关仓库，且无候选代码引用。
上游的 Global Memory 检索是另一回事，一直在跑。

---

## 快速开始

### 环境

```bash
python3.12 -m venv .venv
. .venv/bin/activate
pip install -e .
pip install -r requirements.txt
```

需要 `bubblewrap`（沙箱）和 `prlimit`：

```bash
sudo apt install bubblewrap util-linux
```

### API

```bash
export SUPERAGENT_API_KEY="<your key>"
export SUPERAGENT_BASE_URL="https://<your gateway>/v1"
```

密钥只走环境变量，不写入任何参数、日志或候选代码。

### 预训练权重（**强烈建议放**）

沙箱**只读**挂载本地 HuggingFace 缓存到 `/hf-cache`。缓存里有什么，候选才能用什么；
**缓存为空时提示词会明确告诉候选「不要加载任何预训练模型」**，它会退回纯词法特征
（TF-IDF、字符串统计）。文本和图像任务上这要掉一大截分。

**这不是可选项。** 同一批文本对数据上的实测：

| 候选用的方案 | 验证准确率 |
|---|---|
| 冻结 bge 编码器 + 分类头 | **0.7309 / 0.7149 / 0.6819** |
| 不用编码器（纯词法特征） | **0.6553 / 0.6191** |

**差 7.6 个百分点。** 不放权重跑出来接近 0.59 是正常的——不是 agent 坏了，
是它没有可用的工具。纯表格任务不用编码器，不受影响。

#### 怎么准备

跑之前先下载，任选一种：

```bash
# 方式一：huggingface-cli
pip install -U "huggingface_hub[cli]"
huggingface-cli download BAAI/bge-base-en-v1.5
huggingface-cli download google/siglip-base-patch16-224
huggingface-cli download facebook/dinov2-large

# 方式二：Python
python - <<'PY'
from huggingface_hub import snapshot_download
for repo in ("BAAI/bge-base-en-v1.5",
             "google/siglip-base-patch16-224",
             "facebook/dinov2-large"):
    print(repo, snapshot_download(repo))
PY
```

默认落在 `~/.cache/huggingface`，`_pretrained_cache()` 会自动找到它。
放在别处则指定：

```bash
export DSH_HF_CACHE=/path/to/huggingface
```

#### 确认挂载成功

跑之前看一眼提示词里会列出的清单：

```bash
python - <<'PY'
from superagent.mlevolve_adapter import CourseIntegration
print(CourseIntegration({"modality": "x"}, None, {})._pretrained_inventory())
PY
```

有输出说明挂载生效，形如
`BAAI/bge-base-en-v1.5 [text, 768-d, 438MB weights]; ...`。
输出 `None mounted. Do NOT attempt to load any pretrained model` 就是没找到缓存。

#### 该下哪几个

按任务形态选，不必全下：

| 数据形态 | 下这个 |
|---|---|
| 纯表格（数值/类别列） | **一个都不用** |
| 文本、文本对 | `BAAI/bge-base-en-v1.5`（438 MB） |
| 图像 | `google/siglip-base-patch16-224`（813 MB）或 `facebook/dinov2-large`（1218 MB） |

清单是运行时扫描缓存目录生成的，不是硬编码——换一批权重，提示词自动跟着变。

### 任务格式

任务用一个 YAML 描述数据位置、列定义和指标。`configs/tasks/` 有三个可运行示例，
分别对应三种数据形态：`tabular-example.yaml`、`text-pair-example.yaml`、
`image-example.yaml`。

```yaml
name: tabular-example
format: csv              # csv | image_csv | categorical_npy
modality: tabular        # tabular | text_pair | image

feature_columns:         # 模型看到的全部列，不能包含 label_column
  - feature_0
  - feature_1
label_column: label

train_features: train.csv    # 相对 --data-root，必须是其子路径
train_labels: train.csv
val_features: val.csv
val_labels: val.csv
test_features: test.csv      # 搜索期间不打开
test_labels: test.csv

description: |
  Binary classification. ... The metric is accuracy.
```

| 字段 | 说明 |
|---|---|
| `format` | `csv`（每 split 一个 CSV）、`image_csv`（含图片路径列）、`categorical_npy`（特征和标签分开的 npy） |
| `modality` | 声明输入类型。候选提示词据此判断要不要编码器 |
| `image_columns` | 仅 `image_csv` 需要：指出哪些列是文件路径，supervisor 会把图片复制进 run 目录并改写成沙箱相对路径 |
| `description` | 给候选模型的自由文本。描述任务和指标，**不要写解法** |

**数据隔离是强制的**：所有路径必须落在 `--data-root` 内（`load_split` 会检查
`is_relative_to`），否则直接报错。搜索期间只读 train 和 val，
`test_*` 到冻结后才打开；验证标签写入 `run/private/validation_labels.npy`，
不进入候选可见目录。

三个示例都可用合成数据直接跑通数据准备（`prepare_development`），
输出 schema、features.csv、labels.csv 和隔离的验证标签。

### 跑一次

```bash
superagent run \
  --task configs/tasks/<task>.yaml \
  --data-root /path/to/data \
  --run-dir runs/<run-name> \
  --runtime configs/runtime.yaml \
  --policy configs/model_policy.json
```

任务 YAML 格式见 `configs/tasks/`，包含数据格式、modality、列定义和评测指标。

### 测试

```bash
python -m unittest discover -s tests -v
```

78 项离线测试，覆盖沙箱挂载与断网、预算账本、可信评分、冷启动方法族、
融合/聚合触发、调度器行为、diff 补丁守卫、候选提示词内容。
**单元测试证明工程正确性，不证明模型效果。**

---

## 配置

`configs/runtime.yaml` 是唯一入口。

| 键 | 含义 |
|---|---|
| `steps` | 搜索步数上限 |
| `time_limit_seconds` | 搜索时间窗口 |
| `candidate_timeout_seconds` | 单个候选的训练时限 |
| `candidate_memory_mb` | 单候选地址空间上限（`prlimit --as`） |
| `candidate_cpus` | 单候选 CPU 亲和度 |
| `request_timeout_seconds` | 单次模型请求超时 |
| `max_output_tokens` | 单次输出上限 |
| `max_calls` | 派发次数上限 |
| `budget_rmb` | 任务总预算 |
| `network_retry_*` | 有界网络重试与冷却 |

算法侧旋钮在 `third_party/MLEvolve/config/config.yaml`，其中与本仓库修改相关的：

| 键 | 含义 |
|---|---|
| `fusion_force_fraction` | 时间或预算消耗到此比例时**无条件**触发融合/聚合（默认 0.90） |
| `fusion_start_fraction` / `fusion_end_fraction` | 按窗口比例开融合窗口，替代上游绝对小时数 |
| `fusion_min_time_hours` / `fusion_max_time_hours` | 上游绝对小时窗口，设为负数即回到原行为 |
| `max_fusion_drafts` | 融合草稿数上限 |
| `branch_stagnation_threshold` | 分支连续几次未刷新自身最佳算停滞（默认 3） |
| `topk_stagnation_threshold` | 全局连续几步无改进算停滞（默认 6） |
| `parallel_search_num` | 同时探索的分支数（**搜索宽度语义，未被修改**） |

**注意**：`candidate_memory_mb` 限制的是单进程地址空间，**不是所有进程的总内存**。
并行候选多时总占用会超卖，可能触发 `bad_alloc`。这个上限是我们自己设的
`prlimit --as`，不是操作系统限制，可以调到物理内存为止。

**注意**：`parallel_search_num` 与执行并发是两个轴。执行池由
`max_executors` 控制（默认 1，串行），不会因为调大 `parallel_search_num` 而变宽。

---

## 目录结构

```
src/superagent/          课程无关的交付层：编排、沙箱、计费、契约、可信评分
  orchestrator.py          运行编排、预算控制、冻结选优、最终评测
  runner.py                bubblewrap 沙箱（断网、最小挂载、只读权重）
  llm_gateway.py           统一 API 网关、计费、有界重试
  budget.py                调用与费用账本
  contracts.py             提交格式契约 + 候选方法学约束
  mlevolve_adapter.py      数据格式与上游接口的适配

third_party/MLEvolve/    上游算法 + 本地修改（见 LOCAL_CHANGES.md）
  engine/                    搜索图、UCT 选择、调度、触发条件
  agents/                    草稿/改进/调试/融合/聚合/记忆/冷启动方法族
  config/                    算法超参数

configs/                 运行配置、任务格式、模型策略
tests/                   离线测试
docs/                    设计文档（changes-vs-paper.md 是改动对照）
```

---

## 候选系统提示词

候选代码模型每次生成都会收到两段固定文本。它们不是可选的风格建议，而是**契约**：
第一段定义提交格式，第二段定义方法学。全文在 `src/superagent/contracts.py`
（`CANDIDATE_CONTRACT`、`MODELLING_DISCIPLINE`），这里给出实际内容。

### 第一段：提交契约

```
COURSE CONTRACT OVERRIDES ANY KAGGLE OR UPSTREAM INSTRUCTIONS:
The FINAL assembled solution.py must implement argparse subcommands:
  python solution.py train --data /data --model /model
  python solution.py predict --data /data --model /model --output /output/predictions.csv
Train input: /data/features.csv, /data/labels.csv (one column 'label'), /data/schema.json.
Predict input: /data/features.csv, /data/schema.json; NO labels. Never use validation
or test labels for training or preprocessing. Training gets ONLY training rows.
Save ALL learned preprocessing, model, and label mapping under --model. Prediction
runs in a NEW PROCESS with --model read-only and must load, not refit, the pipeline.
features.csv has no target and row order is authoritative. Output exactly columns
row_id,prediction; row_id is 0..N-1 in input order; prediction is an ORIGINAL label.
Use the installed packages reported by the host environment and the standard library.
Execution resources/packages are described by the host environment, not a course
prohibition on GPU/deep learning. No internet or pip installs in candidate sandboxes.
For images, features contains sandbox-relative image paths.
Use schema modality/feature names and training data, not a dataset name lookup.
The supervisor computes accuracy independently on held-out predictions and provides
aggregate feedback. Internal holdout/CV on TRAINING rows is allowed, but do not
invent supervisor validation scores or use held-out validation labels.
Do NOT create Kaggle submissions, read ./input, or access unknown files.
The final script needs both subcommands protected by if __name__ == '__main__'.
Persist a complete usable model within the host's configured resource limits.
During staged generation, output only the requested module; during diff generation
or code review, use the requested SEARCH/REPLACE format. This contract constrains
the final assembled script, not the intermediate agent response format.
```

关键约束：**训练只拿训练行**、**预测在独立进程里 load 而不是 refit**、
**row_id 顺序就是输入顺序**、**不许编造验证分数**。

### 第二段：方法学（五条）

**(A) 预训练权重的用法。** 权重只读挂在 `/hf-cache`，无网络。
按数据形态分三种情况：

| 数据形态 | 该怎么做 |
|---|---|
| 全部数值/类别列 | **不要加载编码器**——没有非结构化输入可读，直接用列建模 |
| 文本列 | 句编码器把每条字符串转成一个向量；**文本对任务用两向量之差**通常比单个向量信息量大 |
| 图像路径列 | 图像编码器把每个文件转成一个向量；两类骨干可选用，按标签定义和真实样本挑选 |

编码器是**冻结的输入→向量转换器，不是模型的一部分**：不放进优化器、不微调。
必须用模型自带的 processor（`AutoImageProcessor.from_pretrained` 或 tokenizer）并持久化，
手写 resize/normalize/颜色顺序会静默劣化特征。

**编码一次、写盘、且写在折外层**——三条按重要性排序：

1. **在划分 CV 之前把整个训练集编码一次，向量写入 `--model`。内存 dict 不够**：
   每折重建 featuriser 的 CV 循环会每折付一次全价。实测：只在内存缓存的候选
   耗尽整个 3600 秒上限且无分；同任务用磁盘缓存 33–49 分钟完成并得分。
2. 用**规范化文本的哈希**做 key，不是行号，重复输入零成本、predict 能复用 train。
3. **先算再动手**：整个训练集一次前向 ÷ 单条吞吐 = 触及全量样本的下限。
   逼近上限时**减少折数**——编码器买精度，折数只稳定估计。**保留编码器，削减评估开销。**

还有两条：**信 schema 的列名，别自己重推类型**（实测一个候选读对了两个文本列，
却用自己的检测器判定为空，8 秒即报错）；**可选组件失败先查自己的 API 调用**
（实测某候选的神经集成成员因 `binary_cross_entropy_with_logits(label_smoothing=...)`
——该调用不接受此参数——而报废，最后用了较弱的单模型）。

**(B) 容量与数据匹配。** 从零学习的稠密模型要求
`可训练参数 ≤ 训练总 token 数 / 20`，在选宽度深度**之前**算出来并写进计划。
稀疏模型改判判据：每权重平均非零激活 ≥ 5。**优先复用预训练容量，而非在小语料上从零学。**

**(C) 认真搜每个超参。** 一维网格至少 7 点覆盖真实范围，找到最优后再在其附近
搜一次更细的网格。正则强度、学习率、dropout、混合权重都不能只留一个未测值，
也不能假设默认值可迁移。

**(D) 集成必须与最佳单成员比较。** 混合权重用折外（OOF）拟合，不硬编码比例。
只组合质量相近、误差相关性低的成员——弱成员拉低投票，相关成员毫无增量。
报告集成分数时必须并列最佳单成员，**赢不了就丢掉集成**。

**(E) 放弃没在进展的方向。** 某条路线几次尝试后落后当前最优约 2 个点以上，
就停止投入，把预算移给仍在改进的方向。不要给平台期继续调参，
也不要把最后一段预算花在已经停滞的方法上。

---

## 预训练模型

沙箱**只读**挂载宿主 HuggingFace 缓存到 `/hf-cache`，候选全程断网
（`HF_HOME=/hf-cache`、`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`）。
**只有该目录里已存在的权重能被加载**，其他 hub id 会在重试中烧掉整个时间预算。

本仓库测试时缓存里放的是三个模型：

| 模型 | 输入 | 维度 | 权重 | 用途 |
|---|---|---|---|---|
| `BAAI/bge-base-en-v1.5` | text | 768-d | 438 MB | 句编码器。文本分类、文本对比较 |
| `google/siglip-base-patch16-224` | image pixels | — | 813 MB | 对比式图文骨干。语义匹配 |
| `facebook/dinov2-large` | image pixels | 1024-d | 1218 MB | 自监督视觉骨干。细粒度视觉细节 |

**这三个不是必需的，也不是内置的。** agent 不会自己下载——缓存里有什么它才能用什么。
不提供缓存也能跑：候选会退回到不用编码器的方案，纯表格任务不受影响，
文本/图像任务效果会明显变差。

**模型清单是运行时扫描生成的，不是硬编码的。** `CourseIntegration._pretrained_inventory()`
读取缓存目录的 `preprocessor_config.json` 和 `config.json` 判定每个模型的输入类型
（text / image pixels）、嵌入维度和权重体积，再拼进候选提示词。没有权重的模型会被跳过
（只有 config 和 `.incomplete` blob 的目录不列出）。

因此换一批权重，提示词会自动跟着变——这也是为什么提示词里不写死任何模型名，
只写"这份清单里有什么"。

### 实测速度（CPU，2 线程）

| 操作 | 耗时 |
|---|---|
| bge-base 编码文本 | ≈ 13.6 ms/条（18,482 行 ≈ 251 秒） |
| siglip-base 编码图像 | ≈ 252 ms/张 |
| 微调编码器 | ≈ 4.7 s/step，≈ 713 s/折 ——**预算内不可行**，所以提示词要求冻结 |

---

## 沙箱与安全边界

候选代码在 `bubblewrap` 里跑：

- `--unshare-all` 断开网络
- 训练只挂载训练集，预测只挂载无标签特征
- `prlimit --as` 限制地址空间，`--cpu` 限制 CPU 秒，`--fsize` 限制产出体积
- 预训练权重目录**只读**挂载
- 候选对挂载内容无写权限

**边界说明**：supervisor 不是操作系统层完全数据隔离；地址空间上限也不等于 cgroup 总内存限制。

---

## 引用

```bibtex
@article{du2026mlevolve,
  title   = {MLEvolve: A Self-Evolving Framework for Automated Machine Learning Algorithm Discovery},
  author  = {Du et al.},
  journal = {arXiv preprint arXiv:2606.06473},
  year    = {2026}
}
```

上游版权归 MLEvolve Team, Shanghai Artificial Intelligence Laboratory，
Apache License 2.0，见 `third_party/MLEvolve/LICENSE`。
本仓库的修改同样遵循该许可，修改声明见 `third_party/MLEvolve/LOCAL_CHANGES.md`。
