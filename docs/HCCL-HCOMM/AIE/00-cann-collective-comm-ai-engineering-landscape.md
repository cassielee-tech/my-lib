# 现状调研｜CANN 集合通信的 AI 工程化版图

> 所属专栏：[AIE｜AI Engineering](index.md)

这份调研回答一个具体问题：**在 CANN 的 AI Engineering 体系里，集合通信（HCCL）这一块已经建成了什么，还缺什么。**

结论先放这里：HCCL 不缺编排层，缺的是支撑层。官方插件、四个 Agent、七态状态机、无卡仿真验证链都已就位；但没有通信题、没有通信知识卡、没有性能优化闭环——也就是说，**能力已经有了，度量还没有**。

调研范围是 `gitcode.com/cann` 全量 101 个仓的清单，加上 `cannbot` / `cannbot-skills` / `cann-bench` / `cannbot-knowledge` / `cannbot-sentry` 五个仓的 README、目录与关键文件，以及本地 `hccl` / `hcomm` 工作副本（HEAD 2026-12-15）。

## 一、版图：六个仓，一套分层

CANNBot 不是单个工具，而是一个按职责切开的仓群。官方定位是"CANN 社区的 Infra 智能体层"，用 Agent 完成 AscendC / PyPTO / TileLang / Triton 的算子开发、模型迁移与推理优化，并向图模式、Runtime 延伸。

| 仓库 | 层 | 职责 | 与 HCCL 的关系 |
| --- | --- | --- | --- |
| `cannbot` | 应用 | 工作流编排与场景插件，用户入口，npm 分发 | 承载唯一的通信插件 `hccl-op-generator` |
| `cannbot-skills` | 能力 | 可复用 Agent Skills，遵循 agentskills.io 开放标准 | `communication/` 下 **9 个 HCCL Skill** |
| `cannbot-knowledge` | 知识 | OKF v0.2 知识卡、来源治理、检索 | ❌ 无 communication 类目 |
| `cann-bench` | 评测 | AI 生成 CANN 代码能力的量化评测平台 | ❌ 60 题中 0 道通信题 |
| `cannbot-sentry` | 观测 | insight / cpx / sift：观测、抓包、审计、评测 | ⚠️ 通用能力，未见 HCCL 专用视图 |
| `cannbot-dsl` | 示例 | CANNBot-DSL 复杂算子示例集 | — |

再往外一层是领域插件。官方 `plugins-official/` 下现有 11 个，按领域分布得很不均匀：

| 领域 | 插件数 | 插件 |
| --- | :---: | --- |
| 算子 | 5 | `ops-direct-invoke`、`ops-direct-invoke-flash`、`ops-registry-invoke`、`ops-perf-optimize`、`catlass-op-generator` |
| DSL | 3 | `triton-op-generator`、`pypto-op-orchestrator`、`tilelang-op-orchestrator` |
| 模型推理 | 1 | `model-infer-optimize` |
| 图编译 | 1 | `torch-compile` |
| 通信 | 1 | `hccl-op-generator` |

社区插件里还有一个相邻的 `shmem-ops-generator`，做 Ascend SHMEM 通信与通算融合算子的开发、正确性验证与性能评测。

::: tip 一句话判断
算子域之所以强，不是因为它的 Agent 更聪明，而是因为背后有 60 道题的评测、成体系的知识卡、和一套带防退化的性能闭环。HCCL 现在只有 Agent，没有这三样。
:::

## 二、仓库侧：hccl / hcomm 已经是"AI 原生仓"

这一层容易被忽略，但它决定了 Agent 能不能安全地改代码。

`hccl` 与 `hcomm` 两个仓根目录都放了 `AGENTS.md`，定位是"AI Agent 治理主入口，面向各类支持 AGENTS.md 标准的 AI 编程工具"。写法是渐进式披露：只给硬约束和入口，细节链到 `docs/zh/architecture/architecture-brief.md`。

核心是一张"架构约束（硬性，不可违反）"表，把工程规则翻译成了 Agent 的行为禁令：

| 约束 | 翻译给 Agent 的动作 |
| --- | --- |
| 分层依赖方向 | HCCL 不得被 HCOMM 反向依赖；不得要求 HCOMM 反向 include HCCL 头 |
| 控制面 / 数据面分离 | 算子层不得引入对 HCOMM 控制面内部实现的耦合 |
| HCCL 与 HCOMM 解耦 | 不得 include HCOMM 私有头；跨仓调用走 `hcomm_dlsym` 符号表 + `dlsym` |
| 新算子落标准结构 | 官方落 `src/ops/<op>/`，社区试验落 `experimental/ops/`，禁止散落 |

hcomm 侧还多一层：`legacy/` 仅历史兼容，明令"禁止在 `src/legacy/` 新增功能/算子/接口"，并给出了 L2-comm / L2-res / L3-prim / L3-res / CCU 五层对外 API 的头文件归属。

这类规则对人是常识，对 Agent 是必须写死的护栏。**写下与没写下，差别很大。**

另外两件事值得记一笔：仓里带了贡献流程 Skill（`.agents/skills/hcomm-contribute/`、`hcomm-review/`），把"从拿代码到 PR 合入"整条链路做成了技能；`AGENTS.local.md` 被 gitignore，个人临时偏好有地方放，不会污染公共规则。

## 三、插件侧：hccl-op-generator

这是 CANN 在集合通信领域 AI 工程化的主体。

### 3.1 版本与引擎覆盖

| 版本 | 引擎 | 说明 |
| --- | --- | --- |
| 1.2.13 | AICPU | 四 Agent 状态机；描述里写明"CCU/AIV/HostDPU 待完善" |
| **1.3.0** | AICPU + **CCU** | 新增 `hccl-ccu-best-practice` 与 `ccu-multi-agent-workflow.md`；AIV / HostDPU 仍在路由阶段阻塞 |

引擎路由是硬判定，不是软提示：需求里出现 `CCU`、`CcuSched`、`CCU_MS`、`ccu_kernel`、`ccu::` 任一关键词才走 CCU 工作流；显式 AIV / HostDPU 需求必须阻塞并标明能力缺口，不能默认落到 AICPU；两个引擎关键词冲突时先问人。`workflow_policy.py route` 会二次复核，返回非零、`ASK_ENGINE` 或 `BLOCK` 时不得继续。

### 3.2 四个角色，职责不重叠

| Agent | 拥有的东西 | 明确不做的 |
| --- | --- | --- |
| `hccl-architect` | 需求、设计、Dataflow Spec、测试计划 | 不碰生产源码 |
| `hccl-developer` | 生产源码、CMake、开发日志 | 不拥有基线、安装、最终验收 |
| `hccl-reviewer` | 独立检视结论 | 不修改源码、不运行共享验证 |
| `hccl-verifier` | 基线、构建、安装、双轨测试、estimate 估算 | 不修改生产源码或测试期望 |

编排器 HCCLBot 自己也受约束："即使修复只有一行，也必须交给对应 Agent"，"不通过改写 Agent 报告制造 PASS"。这条对多 Agent 系统很关键——很多编排器最后都退化成"一个 Agent 假装四个"。

### 3.3 状态机：七态推进，靠门禁而不是靠自觉

```mermaid
flowchart LR
  E[ENV_READY<br/>HCCLBot] --> D[DESIGN_READY<br/>Architect]
  D --> B[BASELINE_READY<br/>Verifier]
  B --> I[IMPLEMENTED<br/>Developer]
  I --> R[REVIEW_PASS<br/>Reviewer]
  R --> T[TEST_PASS<br/>Verifier]
  T --> C[COMPLETE<br/>HCCLBot]
  I -.修复.-> I
  R -.REPAIR.-> I
  T -.SOURCE 失败.-> I
  T -.ENVIRONMENT 失败.-> X[BLOCKED]
```

每个目标状态入场前都要跑**自动产物门禁**，不是检查文件在不在，而是读产物内容和身份字段。

三个机制值得单独说，它们决定了这套流程是不是"看起来严格"：

**源码身份失效。** 生产源码、CMake 或生成输入一变，之前的 `REVIEW_PASS` 和 `TEST_PASS` 立刻作废，Reviewer 复审、Verifier 按影响重建重验。文件在不在不算数，`source_identity` 对不对才算数。

**修复链逐项消费。** 进入 `REPAIR` / `REDESIGN` 后，只有 `pending_roles` 首项可被调用，链条清空才能恢复 `pending_action=NONE`。Review 与 Test 共用 `repair_round`，合计上限 3 轮，到顶必须 `BLOCKED`，且"相同条件没有新证据时不得循环重试到 PASS"。

**估算入完成门禁。** 1.3.0 起，候选测试必须执行 estimate，`TEST_PASS` 会校验估算状态、源码身份、算法命中、固定参数、有限正数耗时、真实退出码和证据文件哈希。缺估算的旧报告直接过不了门禁。

工程化程度也不低：`workflows/` 下有 5 个 pytest（策略、产物校验、端到端、兼容性、技能边界），策略校验器 `workflow_policy.py` 把状态、角色、结果、失败分类、修复上限都做成了常量，`route` / `transition` / `recovery` 三个子命令各管一段。

## 四、技能侧：九个 Skill，厚度很不均

官方 `cannbot-skills/communication/`。

| Skill | 正文行数 | 形态 |
| --- | ---: | --- |
| `hccl-aicpu-best-practice` | 262 | 13 份 references + 静态筛查器 + evals |
| `hccl-test-tool-hvm` | 136 | 4 个 Python 模块 + 5 份 references |
| `hccl-env-check` | 79 | 只读检查 |
| `hccl-env-setup` | 79 | clone / 安装 / 生成环境文件 |
| `hccl-ccu-best-practice` | 59 | 1.3.0 新增 |
| `hccl-aicpu-debug` | 20 | 方法论 + 跳转 |
| `hccl-aicpu-design` | 17 | 方法论 + 跳转 |
| `hccl-aicpu-perf-optimize` | 17 | 方法论 + 跳转 |
| `hccl-aicpu-whitebox-design` | 16 | 方法论 + 跳转 |

Skill 正文只写"必须知道的"，细节放 references——这个设计方向是对的。但落到执行上，9 个里有 4 个已经薄到只剩一句方法论。

### 厚的那一侧：真的能干活

`hccl-aicpu-best-practice` 是整套东西的核心，讲清楚了一个容易被误解的概念——**HCCL 里的 template ≠ C++ 模板**。它是分层架构最底层的执行编排单元，负责"这一轮数据，谁往谁发、走哪条 channel、跑在哪个 thread、什么时候同步"。配套 13 份 references（架构、API、资源模型、线程同步模式、算子契约、历史案例、构建验证）加一个 `review/scripts/review_template.py` 静态筛查器。

`hccl-test-tool-hvm` 同样扎实：4 个 Python 模块（plan / parameters / evidence / repair）+ 5 份 references，把 HCCL-VM 的环境就绪检查、覆盖计划校验、用例执行、证据固化、基线比较、定点补测和性能估算串成一条链。AICPU 侧 5 个 Skill 带 `evals/`，说明做过效果验证。

### 薄的那一侧：只剩方法论

`hccl-aicpu-design`、`hccl-aicpu-debug`、`hccl-aicpu-perf-optimize`、`hccl-aicpu-whitebox-design` 四个，正文只够说清"输入是什么、不许干什么、去看哪份 reference"。

这本身不算错，但它们指向的 references 并不都在同一目录下：有些链到 `hccl-aicpu-best-practice/references/`，有些用绝对 gitcode 链接。Agent 执行时要多跳一次才拿到上下文，对弱模型不友好。

尤其 `hccl-aicpu-perf-optimize`：它明确"提供实验设计与证据判读，不预设性能测试工具、阈值或带宽目标"，"不把 HCCL-VM Checker 或未标定成本系数当作性能收益"。这个克制是诚实的，代价是——**它不能做优化，只能做测量规范。**

## 五、验证侧：HCCL-VM 是这套体系的地基

没有卡也能跑，这是 HCCL AI 工程化能成立的前提。别的领域没有这么奢侈的东西。

HCCL-VM 在 `hcomm/test/hccl_vm`，定位是"无真实昇腾硬件条件下，实现 HCCL 集合通信算子的开发和功能验证"。

| 运行模式 | 行为 |
| --- | --- |
| `normal` | 真实多卡通信，结果正确性无损 |
| `check-only` | 只做校验，大块内存复用共享池，压低内存占用 |
| `estimate` | 跳过真实通信阻塞，快速产出任务清单与耗时估算 |

另有 level 1（北向劫持）与 level 2（南向劫持，默认）两档模拟等级，规格约束 Ascend950，运行 AICPU 需要 QEMU 用户态模拟 aarch64，估算插件依赖 simpy。

性能估算的默认组网是 **mock-comm 112**（112 个 rank）。用户指定组网时继承其需求，estimate 结果写进既有的 `TEST_REPORT.md`，原始证据另行归档。

::: warning 必须先说清楚的边界
估算成功只表示拿到可信的仿真结果，**不设性能收益阈值**。流程能告诉你"这个算法在这个组网下预计耗时 X"，不能告诉你"它比基线好，值得合入"。

后者正是 `ops-perf-optimize` 在做的事，HCCL 这边还没有。
:::

## 六、横向对比：差在哪

| 维度 | 算子域（ops-*） | HCCL |
| --- | --- | --- |
| 编排 | 五阶段工作流 | 七态四 Agent 状态机（更严） |
| 知识卡 | `knowledge/ops/` 成体系 | 无 communication 类目 |
| 评测 | cann-bench 60 题、5 级难度 | 0 题 |
| 性能闭环 | 基线 → 诊断 → 实施 → 泛化 → 防退化 | 只有 estimate 估算，无阈值 |
| 引擎覆盖 | AscendC 全量 | AICPU 成熟 / CCU 刚落地 / AIV、HostDPU 阻塞 |
| 观测 | 通用 sentry | 通用 sentry |

## 七、差距清单

按"对'提高表现'这个目标的直接影响"排序，不是按工作量排。

### G1｜没有通信题，就没有"表现"可言 · P0

cann-bench Season2 共 60 道题，分 5 个难度等级，从 Exp/SwiGLU 到 KimiDeltaAttention、TensorProgramVm，全部是 AscendC 算子。**通信类任务为 0。**

现在无法回答"cannbot 在集合通信领域做到了什么水平"，也无法量化任何改进。

**动作**：基于 cann-bench 的三层框架（数据层 / 评测层 / 应用层），先做 10–20 道 AICPU 通信任务的最小题集。

### G2｜知识库没有 communication 类目 · P0

`cannbot-knowledge` 的 `knowledge/` 下只有 `common`、`contrib`、`graph`、`model`、`ops`、`runtime`、`tools` 七个类目。HCCL 仓的社区文档自己写得很直白：

> HCCL 知识卡片尚未上库，当前仅有通用术语表。

**动作**：新建 `knowledge/communication/`，把 13 份 references 里可复用的结论反向沉淀成带来源的知识卡。

### G3｜性能只有估算，没有优化闭环 · P1

`hccl-aicpu-perf-optimize` 只做实验设计与证据判读，不提供工具、阈值或带宽目标；estimate 明确不设收益阈值。

对比 `ops-perf-optimize` 的五阶段（基线评估 → 前处理 → 诊断分析 → 实施验证 → 后处理），带精度门禁、泛化调优和逐 case 防退化。**这是能力代差，不是细节差异。**

**动作**：把五阶段骨架移植到 HCCL，测量源换成 HCCL-VM estimate + 真机 `hccl_test` 双轨。

### G4｜算子覆盖与 `src/ops` 实际目录对不上 · P1

插件声明支持 8 类：AllReduce / AllGather / ReduceScatter / Broadcast / Reduce / AlltoAll / Scatter / Barrier。

但仓里实际有 `all_gather_v`、`reduce_scatter_v`、`all_to_all_v`、`batch_send_recv`、`send`、`recv`。V 变体、点对点、批量收发都不在支持矩阵里，用户提出这类需求时会被静默地当作不支持。

**动作**：先补支持矩阵与路由判定的显式拒绝，再逐个纳入；V 变体的语义差异正好是知识卡的好素材。

### G5｜引擎覆盖仍有 2/4 是空的 · P1

AICPU 成熟、CCU 刚在 1.3.0 落地（`hccl-ccu-best-practice` 正文 59 行），AIV / AIVector 与 HostDPU / DPU 在路由阶段直接阻塞。

而 `src/ops/op_common/algorithm/template/` 下 `aicpu`、`aiv`、`ccu`、`dpu`、`wrapper`、`registry` 六种引擎目录都在。

**动作**：CCU 先补 evals 和实测案例；AIV 的阻塞理由要写进文档，避免用户反复撞墙。

### G6｜技能正文过薄，跨目录跳转多 · P2

四个 Skill 正文 16–20 行，references 分散在多个 Skill 目录，部分用绝对 URL 引用。对强模型是渐进式披露，对弱模型是上下文断层。

**动作**：统一 `references/` 的相对路径约定，给薄 Skill 补一份"最小执行清单"。

### G7｜跨任务没有回归基线库 · P2

每次任务的证据归档到"本轮任务专属外部证据目录"，基线在任务内比较。没有跨任务的累积基线，就没有"这个改动让整体变好还是变坏"的判断依据。

**动作**：把 `BASELINE_REPORT` 汇总成仓库级基线快照，纳入 CI。

### G8｜客户端与环境绑定偏窄 · P2

`init.sh` 以 OpenCode 为主、仅支持项目级安装；`plugin.json` 里有 claude / codex 的 manifest，但快速上手指南只写了 OpenCode 路径。运行还依赖 QEMU ≥ 10.2.4、MPI、可选 MariaDB。

**动作**：补 Claude Code / Codex 的等价快速上手与验证记录，降低他人复现门槛。

## 八、如果接下来由你来做

顺序有讲究：先能量化，再谈提升；先补知识，再谈能力。每一阶段都能独立交付、独立验收。

### 第 1 步｜建尺子：hccl-bench 最小题集

借 cann-bench 的三层框架和 5 级难度体系，先做 10–20 道 AICPU 通信任务，覆盖 AllReduce / AllGather / ReduceScatter 各一种拓扑变体，加 1 道 V 变体作对照。指标沿用它的编译正确性 / 功能精度 / 性能优化性三维加权。

- 产出：可跑通的题集 + 一份 agent 基线成绩单
- 价值：从这里开始，"提高表现"才有数字

### 第 2 步｜补知识：communication 知识卡

新建 `knowledge/communication/`，从 `hccl-aicpu-best-practice` 的 13 份 references 反推：template 语义、五参数、线程同步模式、资源模型、选路契约、常见故障。每张卡必须带来源（固定版本源码或官方文档），走 knowledge-lint。

- 产出：20–30 张可检索知识卡
- 价值：把最强的那个 Skill 从"一份长文档"变成"可被任意 Agent 复用的知识底座"

### 第 3 步｜闭环性能：把五阶段移植过来

照 `ops-perf-optimize` 的骨架（基线评估 / 前处理 / 诊断 / 实施验证 / 后处理）重写 `hccl-aicpu-perf-optimize`，测量源换成 HCCL-VM estimate 与真机 `hccl_test` 双轨，补上精度门禁与逐 case 防退化。

这一步会让 estimate 从"完成门禁的一个字段"变成"优化循环的输入"。

- 产出：带阈值的性能 PASS 判据
- 价值：从"能写对"走到"能写快"，这是通信算子最有说服力的产出

### 第 4 步｜扩覆盖：引擎、算子、客户端

按收益排：V 变体与 send/recv 纳入支持矩阵 → CCU 补 evals 与案例 → AIV 拆掉阻塞 → HostDPU 立项评估。同时补 Claude Code / Codex 的等价上手路径。

- 价值：覆盖率上去之后，评分才不会被"不支持"稀释

::: tip 建议盯的四个数
任务首次通过率（不经过 repair）、平均 repair 轮数、estimate 与真机实测的偏差率、单任务 token 与墙钟成本。前三个衡量能力，第四个衡量它值不值得推广。
:::

::: warning 不要做的事
再加第五个 Agent、把状态机改得更复杂、或者用更强的模型掩盖流程漏洞。

现有流程的严谨度已经足够，瓶颈在知识和度量，不在编排。
:::

## 九、调研方法与边界

这份报告里的事实分三类，读的时候请区别对待：

| 类型 | 来源 | 可靠性 |
| --- | --- | --- |
| 版本、目录、字段 | GitCode API / raw 拉取 / 本地工作副本 | 可复现 |
| 流程语义 | `AGENTS.md`、workflow 文档、`workflow_policy.py` 常量 | 文档声明，未跑通全流程 |
| 成熟度判断 | 结构、行数、是否有 evals | 推断 |

需要说明的两点：

1. 没有逐份读 13 个 references 的正文。对 Skill 内容质量的判断依据是结构和行数，不是逐字审读。
2. `cannbot-sentry` 只看了 README。"无 HCCL 专用视图"是据此推断，需要的话可以再核。

另外，全流程没有在真实 NPU 集群上跑过。状态机、门禁、估算的实际拦截效果，需要一次端到端任务才能确认。

## 相关链接

- [网页版调研报告（单页 HTML）](../../public/files/hccl-aie/cann-collective-comm-ai-engineering-status.html) · 含状态机图与覆盖率图示，适合投屏分享
- [cannbot](https://gitcode.com/cann/cannbot) · 应用仓与插件清单
- [cannbot-skills](https://gitcode.com/cann/cannbot-skills) · 技能仓
- [cannbot-knowledge](https://gitcode.com/cann/cannbot-knowledge) · 知识库
- [cann-bench](https://gitcode.com/cann/cann-bench) · 评测平台
- [cannbot-sentry](https://gitcode.com/cann/cannbot-sentry) · 观测与审计
- [hccl](https://gitcode.com/cann/hccl) · 集合通信库
- [hcomm](https://gitcode.com/cann/hcomm) · 通信基础库（含 HCCL-VM）

---

[← 返回 AIE 导览](index.md) · [进入 1｜HCCL 技能包 →](01-hccl-skills-quickstart.md) · [返回 HCCL & HCOMM →](../index.md)
