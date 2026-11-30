# 相对原论文的改动

本仓库基于 MLEvolve（Du et al., *MLEvolve: A Self-Evolving Framework for Automated
Machine Learning Algorithm Discovery*, [arXiv:2606.06473](https://arxiv.org/abs/2606.06473)，
上游 <https://github.com/InternScience/MLEvolve>，base commit `f4a37b9`）修改而来。

上游算法的**全部机制都保留**：Progressive MCGS/UCT、分段探索衰减、时间感知的
explore-exploit 切换、stepwise 与 diff 两种代码生成、Intra-branch Evolution、
Cross-branch Fusion、Multi-branch Aggregation、Global Memory（BM25 + FAISS）、
停滞检测、并行分支、Top-K 选择。下面的改动是在此之上做的补充或修正，每一项都写了
触发原因和实测依据。

---

## 一、新增：冷启动方法族（`agents/coldstart_families.py`）

**问题**：并行分支从同一起点出发，容易收敛到同一类方案。实测早期运行里 67% 的候选
架构完全相同（`dim=64, n_layers=1, n_heads=4, dropout=0.2`），搜索实际只探索了一个方向。

**做法**：冷启动时由模型自己提出 3–6 个方法族（每个带 `name`、`search_terms`、
`why`），并行分支通过占用表各取一族，保证互不重复；模型给不出可用方案时回落到通用池
（`MAX_FAMILIES=6`、`MIN_FAMILIES=3`）。

**实测**：headlines 任务上提出 `Frozen encoder pair cross-attention` /
`Two-tower embedding difference` / `Latent quality Bradley-Terry ranking`，
coupon 任务上提出 `Gradient boosted decision trees` /
`Categorical embedding factorization machine` /
`Discrete Bayesian network classifier` 并分配到不同分支。

**为什么不是知识库注入**：族由模型自己产生，不含任何预置的领域方案；教师裁决
（2026-11-19）禁止加载知识库，`engine/coldstart/*.json` 保持上游原样未改。

---

## 二、修改：融合/聚合的触发条件（`engine/conditions.py`）

**问题**：上游用绝对小时数 `fusion_min_time_hours: 6` / `fusion_max_time_hours: 10`。
在 8 小时窗口下，融合直到 6.7 小时才触发，融合草稿还没跑完就撞上 `time_limit`。
实测那次运行里 **3 个融合/聚合节点全部 failed，一个分数都没跑出来**，
最终成绩完全来自单分支。

**做法**（三层，任一满足即放行）：

1. **时间或预算达到 90% 立即触发**（`fusion_force_fraction: 0.90`）——
   不再等停滞条件，保证终局融合还有时间执行。
2. **按窗口比例触发**（`fusion_start_fraction: 0.40` / `fusion_end_fraction: 0.75`），
   替代绝对小时数，这样换成 24 小时窗口时自动等比缩放。
3. **保留上游绝对小时窗口**（把两个键设为负数即回到原行为）。

**另外**：把 fusion 和 aggregation 的判据**分开**了。上游两者共用
`should_trigger_branch_fusion()`，无法表达"分支级停滞"与"全局停滞"的区别；
新增 `should_trigger_aggregation()`，用全局停滞判定。

**触发次数上限**：上游 `max_fusion_drafts: 2`。90% 强制触发如果被这个上限挡住，
就会在最需要融合的最后阶段失效，因此提高到 100（保留有限值，
防止异常循环）。

**实测**：构造 agent 状态直接调用判定函数，21.6h/24h（=90%）时 fusion 与
aggregation 均返回 True；budget=0.90 时同样触发；分支撑滞 3 次触发 fusion；
全局停滞 6 步触发 aggregation；健康分支不误触发。

---

## 三、新增：候选可读取本地预训练权重（`src/superagent/runner.py`）

**问题**：历史候选曾自己写过句编码器（`EncoderHeadlineFeaturizer` +
`all-MiniLM-L6-v2`），但沙箱既禁网又不挂载权重缓存，`train.log` 里是
`[Errno -3] Temporary failure in name resolution` 重试 5 次后耗尽 600 秒超时。
更糟的是失败路径用 `except` 后输出**全零向量**继续跑，产出一个看似合理的分数把失败藏起来。

**做法**：bubblewrap 沙箱**只读**挂载宿主 HF 缓存到 `/hf-cache`，设
`HF_HOME=/hf-cache`、`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`；
`--unshare-all` 不变，候选仍完全断网、对挂载内容无写权限。缓存目录不存在时
该挂载自动跳过，沙箱行为与之前一致（`DSH_HF_CACHE` 可指定其他路径）。

**配套资源调整**：候选阶段 600 秒/4096 MB → 2700 秒/6144 MB。
实测加载 110M 编码器需 ≥5120 MB 地址空间（4096 MB 时
`unable to mmap ... Cannot allocate memory`），一次性编码 18,482 行约 251 秒，
而逐折重编码约 1255 秒（原 600 秒必然 SIGXCPU）。

**为什么编码器不算"加载知识库"**：编码器是输入→向量的工具（同类于 tokenizer），
全程冻结、不参与训练、不产生文本推理。教师裁决限制的是预置的方案知识，
不是运行时工具。

---

## 四、新增：候选提示词中的方法学约束（`src/superagent/contracts.py`）

给候选代码模型的系统提示词里加入五条通用方法学，全部是环境事实或可迁移的实践，
**不含任何数据集名称、具体分数或指定方案**：

- **(A) 预训练权重的用法**：可用模型清单由运行时扫描缓存目录生成（含输入类型、
  维度、权重体积）；明确"编码器必须冻结、只编码一次并缓存、失败要大声报错而
  不是用零向量顶替"；按数据形态分流——纯表格不需要编码器、文本用句编码器、
  图像用视觉骨干且必须用模型自带 processor。
- **(B) 容量与数据匹配**：从零学习的稠密模型要求
  `可训练参数 ≤ 训练总 token 数 / 20`；稀疏模型改判"每权重平均非零激活 ≥ 5"。
- **(C) 超参搜索**：一维网格至少 7 点，找到最优后在其附近再搜一次更细的网格。
- **(D) 集体验证**：混合权重用折外（OOF）拟合，且必须与最佳单成员比较，
  赢不了就丢掉集成。
- **(E) 放弃停滞方向**：落后当前最好约 2 个点以上就停止投入。

**实测效果**：headlines（文本）的 26/30 候选加载了 bge 并冻结、缓存；
coupon（纯表格）的候选**全部没有**加载编码器——按数据形态选择生效。
另一份实测显示同一批文本数据上，自训 token embedding + transformer 得 0.6193，
而冻结预训练编码器 + 线性分类器得 0.7436。

---

## 四点五、修改：生成与执行分离（`engine/scheduler.py`）

**问题**：`agent.step()` 默认 `execute_immediately=True`，会在**同一个 worker 线程里**
写完代码就直接调 `exec_callback()` 送沙箱执行（`agent_search.py` 第 233 行）。
调度器只有 `parallel_search_num` 个 worker，所以一旦候选训练要跑几小时，
**三个 worker 全被钉住**，后面生成的节点无人接手。

**实测**：一次 24 小时运行里，supervisor 日志停在
`Node ... passed code review without changes` 共 **101 分钟**，
主进程 CPU 降到 **0.8%**，期间零模型调用、花费完全不变，
但 5 个沙箱进程仍在满负荷跑（最久 3 小时）。
杀掉两个超 2.5 小时的沙箱后，**任务立刻恢复**（花费 7.67→9.17 元，候选 18→20）。

**做法**（三件事，缺一不可）：

1. **`step()` 一律用 `execute_immediately=False` 调用** —— 生成完立即返回，
   节点带 `pending_execution` 标记。这是上游本来就支持的路径，
   初始草稿阶段一直在用，只是没用在后续节点上。
2. **执行放进独立的池**（`max_executors`，默认 **1**）——
   `execute_deferred_node()` 只在这个池里跑。默认 1 而不等于
   `parallel_search_num`：后者是「同时探索几条分支」的语义（保持不动），
   执行是另一个轴，串行可以让碰共享状态（搜索树、记忆、账本）的线程数
   维持在上游水平而不再翻倍。
3. **配额拆成两个口径**：
   - **搜索宽度**只看生成 future 数，不能被排队中的执行挤占；
   - **总预算**必须是「已完成 + 在途生成 + 在途执行」，
     否则生成远快于训练会让树超发（实测 steps=6 曾产出 11 个候选）。

`completed` 仍以 `len(agent.journal) - 1` 为唯一来源（上游语义），
因为节点只会在执行完成时入 journal 一次。

**为什么不改大 `parallel_search_num`**：那是搜索宽度语义（同时探索几条分支），
不是并发度。为绕开阻塞而调大它，会改变论文定义的算法行为。
分离池只改调度实现，不动搜索语义。

**验证**：新增 4 项测试锁定行为——`step()` 不得内联执行、
执行池并发恒为 1、沙箱忙时生成仍在推进、`steps=N` 恰好产出 N 个候选。

---

## 五、修改：diff 补丁回归守卫（`agents/coder/diff_coder/apply.py`）

**问题**：`SEARCH/REPLACE` 补丁部分应用时会留下冲突标记，直接污染代码。
实测 coupon 运行里 **22% 的候选因此报废**（16/72）。

**做法**：`code_is_usable()` 只在"补丁把原本可解析的代码变成不可解析"时拒绝并
回退，不因为出现冲突标记就拒绝（标记仅作诊断）。这样既挡住代码损坏，
又不误杀合法修改。

---

## 六、修改：可信评分接入（`agents/result_parse_agent.py`）

上游从模型自述里取 metric。课程要求由监督器独立计算准确率，因此：

- metric 一律来自 supervisor 的独立评测，不采用 LLM 自报分数。
- metric schema 类型修正为 `["number", "null"]`，与自身描述"无指标时返回 null"
  一致。修正前实测出现 39 次解析失败与节点误标 buggy。

---

## 七、新增：课程交付层（`src/superagent/`）

上游是完整的 Kaggle 风格 agent，课程要求的是可提交的分类系统。外层只做 I/O 与
交付，不替换任何上游搜索/解析方法：

| 模块 | 作用 |
|---|---|
| `orchestrator.py` | 运行编排、预算控制、冻结选优、最终评测 |
| `runner.py` | bubblewrap 沙箱（禁网、最小挂载、只读权重、训练/无标签预测分离） |
| `llm_gateway.py` | 统一 API 网关、计费、有界网络重试 |
| `budget.py` | 调用与费用账本，每次派发单独预留 |
| `contracts.py` | 提交格式契约 + 方法学约束（见第四节） |
| `mlevolve_adapter.py` | 课程数据格式与上游接口的适配 |

**沙箱要点**：训练候选只挂载训练集，预测候选只挂载无标签特征；`bwrap --unshare-all`
断开网络；地址空间用 `prlimit --as` 限制；候选无写权限。监督器不是 OS 层完全隔离，
地址空间限制也不等于 cgroup 总内存限制。

---

## 八、被移除的东西（如实记录）

**网络检索组件**（曾存在于本仓库，现已删除）：会向 GitHub 搜索方法的参考实现。
删除原因：命中率虽高（3/3），但 8 条结果里 **5 条是 ★0 的不相关仓库**，
且没有任何候选代码引用过检索结果。

注意区分：**上游的 Global Memory 检索保留且一直在跑**——它检索的是 agent
**自己的搜索历史**（plan/code/metric/成功失败标记），用 BM25 + FAISS 混合。
这两者完全不同，删除的只是我们自己加的外部网络检索。

---

## 九、相对论文仍然存在的差距

- **硬件**：上游在 MLE-bench 上用 12 小时预算取得 65.3% 奖牌率，硬件未明确说明；
  本仓库的候选阶段是 **纯 CPU、2 线程、6144 MB 地址空间**。文本编码一次约 3 分钟，
  图像编码每张约 250 毫秒，比 GPU 环境慢一到两个数量级。
- **LLM**：课程限定 Qwen/DeepSeek（2026-10-21 前发布），本仓库用
  DeepSeek-V4.1-Flash；上游评测用 Gemini-3.1-Pro。
- **不是严格复现**：上述改动均为课程适配与实测修正，不应据此声称复现论文成绩。

---

## 十、验证

93 项离线测试覆盖：沙箱挂载与断网、预算账本与未知用量、可信评分不采信自报、
冷启动方法族提出与去重分配、融合/聚合触发条件、diff 补丁守卫、候选提示词内容。

```
cd <repo> && /opt/superagent-env/bin/python -m unittest discover -s tests
```
