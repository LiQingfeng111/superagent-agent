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

### 预训练权重（可选）

候选可以读本地 HuggingFace 缓存，沙箱**只读**挂载到 `/hf-cache`。
不放也能量：候选会退回到不用编码器的方案，只是文本/图像任务效果会差。

```bash
export DSH_HF_CACHE="$HOME/.cache/huggingface"   # 默认就是这个
```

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

**注意**：`candidate_memory_mb` 限制的是单进程地址空间，**不是所有进程的总内存**。
并行候选多时总占用会超卖，可能触发 `bad_alloc`。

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
