# 并行策略

> 返回：[AI基础](../index.md) · [首页](../../index.md)

**模块目标**。从张量如何切分出发，推导下一步需要的数据布局。DP 需要合并梯度，TP 要组合局部结果，PP 在相邻阶段间传递激活与梯度，CP 需要交换 K/V，EP 要分发 Token。

**时间紧？** 先看 [⚡ 并行策略速通](00-quickstart.md)（9 章）。

::: warning 分段读法
先读第 1、3 章，第 2 章选修。接着读 [集合通信五章](../../collective-comm/01-collective-semantics-and-cost-model.md)。能手推四卡 Ring 后，回到 [第 4 章](04-distributed-basics.md)，读到第 9 章再进入 [昇腾平台](../../ascend-ecosystem/platform/00-intro-to-ascend-and-cann.md)。
:::

## 章节（第 1-9 章）

模型视角速览（第 1-3 章）：

| 章 | 主题 | 学完能够回答的问题 | 状态 |
| ---: | --- | --- | --- |
| 1 | [MoE、Router 与 Expert Parallel](01-moe-expert-parallel.md) | Router/Top-k 怎样工作？Token 的 AlltoAll 分发为什么失衡？ | ✅ |
| 2 | [现代模型的效率设计：GQA、量化与长上下文](02-efficiency-design.md)【选修】 | MQA/GQA、量化、长上下文各自省什么？ | ✅ |
| 3 | [综合实战：拆解一个现代 LLM](03-llm-system-analysis.md) | 读配置估参数量/显存/FLOPs，模型切分与性能模型怎样建立？ | ✅ |

系统视角深化（第 4-9 章，建议先读《集合通信》）：

| 章 | 主题 | 学完能够回答的问题 | 状态 |
| ---: | --- | --- | --- |
| 4 | [分布式基础：Rank、通信域与拓扑](04-distributed-basics.md) | Process、Device、Rank、World Size、Process Group 分别是什么？ | ✅ |
| 5 | [数据并行与 DDP](05-data-parallel-and-ddp.md) | 梯度为什么需要 AllReduce？Bucket 和通信计算重叠怎样工作？ | ✅ |
| 6 | [Tensor Parallel](06-tensor-parallel.md) | Column/Row Parallel 怎样切矩阵？为什么产生 AllGather、AllReduce 或 ReduceScatter？ | ✅ |
| 7 | [Pipeline Parallel](07-pipeline-parallel.md) | Stage、Micro-batch、1F1B 和 Bubble 分别是什么？ | ✅ |
| 8 | [Context Parallel（序列并行）](08-context-parallel.md) | 长序列怎样切到多卡？Attention 为什么需要交换 K/V？ | ✅ |
| 9 | [ZeRO、FSDP 与混合并行](09-zero-fsdp-and-hybrid-parallel.md) | 参数、梯度、优化器状态怎样分片？DP/TP/PP/CP/EP 怎样组合？ | ✅ |

- 第 1-3 章是模型侧的并行速览；第 4-9 章是系统侧深化，按上面的分段读法在《集合通信》之后继续；
- 与《集合通信》的衔接：第 6 章 TP 推导出 AG/RS，第 9 章 FSDP 推导出 RS——它们是集合通信的“需求侧”；原语与算法的完整推导见 [集合通信](/collective-comm/)。

**验收**：为 DP、TP、PP、CP、EP 各画一张张量分布图；计算每种并行的单次通信量，说明通信发生在前向还是反向；为给定模型/集群选一套并行组合并说明理由。

---

[← 返回《训练与推理系统》](../training-inference/) · [进入《集合通信》 →](/collective-comm/) · [读完集合通信后回到第 4 章 →](04-distributed-basics.md)
