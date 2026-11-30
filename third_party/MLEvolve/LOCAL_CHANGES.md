# Local Modifications / 本地修改声明

本目录基于以下上游代码修改，非未经修改的上游发布版：

- Repository: https://github.com/InternScience/MLEvolve
- Base commit: `f4a37b96c948bfed6564e62f3229e0b38e908d33`
- Copyright 2026 MLEvolve Team, Shanghai Artificial Intelligence Laboratory
- License: Apache License 2.0，完整原文见 `LICENSE`，原有声明保持不变。
- Paper: Du et al., *MLEvolve: A Self-Evolving Framework for Automated Machine
  Learning Algorithm Discovery*, arXiv:2606.06473 (2026)。

**完整的改动说明、触发原因和实测依据见 `docs/changes-vs-paper.md`。**
本文件只列出被修改的文件清单。

## 已修改的上游文件

| 文件 | 修改内容 |
|---|---|
| `engine/conditions.py` | 融合/聚合触发条件重写：新增 90% 时间或预算强制触发、按窗口比例触发（替代绝对小时数）；把 aggregation 判据从 fusion 中分离为独立函数 `should_trigger_aggregation()`；保留上游绝对小时窗口（负数即回到原行为） |
| `engine/agent_search.py` | 显式 integration 接口、课程数据概况与执行回调、记忆初始化失败明确报错 |
| `engine/execution.py` | 接入可信执行结果，允许合法的零 accuracy 结果 |
| `llm/__init__.py` | 显式 transport 接入统一 API/计费网关，传播受控停止信号 |
| `agents/coldstart_families.py` | **新增**：冷启动时由模型提出 3–6 个方法族，并行分支去重分配（`MAX_FAMILIES=6`、`MIN_FAMILIES=3`），避免所有分支从同一方案起步 |
| `engine/scheduler.py` | 生成与执行分离：`step()` 一律以 `execute_immediately=False` 调用，沙箱执行移入独立单线程池；搜索宽度只看生成、总预算含在途执行（实测原先会让 supervisor 空等 101 分钟、零调用，且 steps=6 超发到 11 个候选） |
| `agents/draft_agent.py` | 为草稿生成路径传递课程环境与实现协议；按 `coldstart_families` 给并行草稿分配互不相同的方法族 |
| `agents/debug_agent.py` | 为调试路径传递课程环境与实现协议 |
| `agents/improve_agent.py` | 为改进路径传递课程环境与实现协议 |
| `agents/code_review_agent.py` | 课程审查协议与 diff 响应集成 |
| `agents/coder/base_coder.py` | 课程实现说明传递 |
| `agents/coder/stepwise_coder.py` | 分阶段生成/合并路径传递课程实现说明 |
| `agents/coder/diff_coder/apply.py` | 补丁应用回归守卫 `code_is_usable()`：只在补丁把原本可解析的代码变成不可解析时拒绝并回退（实测 coupon 22% 候选因冲突标记泄漏报废）。冲突标记仅用于诊断 |
| `agents/result_parse_agent.py` | 接入 supervisor 独立评分，不采用 LLM 自报分数；metric schema 修正为 `["number", "null"]`（修正前实测 39 次解析失败） |
| `agents/prompts/environment.py` | 描述实际 CPU、沙箱和可用资源 |
| `agents/prompts/impl_guideline.py` | train/predict、持久化、数据及时间约束 |
| `agents/prompts/shared.py` | 输出、数据泄漏和可用资源提示与环境对齐 |
| `agents/prompts/validation_template_prompts.py` | 代码审查提示；新增 P0.3 可执行性检查（设计提案/伪代码/桩实现必须 needs_revision=True） |
| `config/config.yaml` | 融合/聚合触发旋钮：`fusion_start_fraction`、`fusion_end_fraction`、`fusion_force_fraction`、`fusion_min_budget_fraction`、`fusion_final_slice_fraction`；`max_fusion_drafts` 提到 100 |
| `engine/coldstart/*.json` | **保持上游原样，未做任何修改**。2026-11-19 教师裁决：模型不得加载知识库，此前新增的 `course_*` 映射与三类指引已全部撤回 |

## 新增文件

- `engine/scheduler.py`：从上游 `run.py` 抽取两阶段调度，供课程入口调用；
  保留顺序草稿、并行执行与续搜、journal 计步及排空逻辑。
- `agents/coldstart_families.py`：冷启动方法族提出与分配。
- 本文件：来源、许可证与修改声明。

## 已移除

- 曾存在于本仓库的**外部网络检索**组件（向 GitHub 搜索方法参考实现）已删除。
  理由见 `docs/changes-vs-paper.md` 第八节：8 条结果里 5 条是 ★0 的不相关仓库，
  且无候选代码引用。
- **上游的 Global Memory 检索保留**并一直在运行，它检索 agent 自己的搜索历史
  （BM25 + FAISS），与上述外部检索是两回事。

## 论文机制核对

Progressive MCGS/UCT、分段探索衰减、时间感知 explore-exploit 切换、stepwise 与
diff 两种代码生成、Intra-branch Evolution、Cross-branch Fusion、Multi-branch
Aggregation、Global Memory、停滞检测、并行分支、Top-K 选择——
**全部保留，未做任何消融或关闭**。

原算法默认配置、节点选择、回传及停滞触发阈值继续由上游代码控制。必要差异包括
课程数据协议、API、结构化输出兼容、CPU 沙箱、可信评分与交付；不能据此宣称严格
论文复现。详见根 README 与 `docs/changes-vs-paper.md`。
