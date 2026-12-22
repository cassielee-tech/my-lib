# 并行策略

> 返回：[AI基础](../index.md) · [首页](../../index.md)

**模块目标**：回答“模型为什么要通信”。每一种并行策略都从张量如何切分出发推导通信原语，而不是背结论：DP 为什么是 AllReduce，TP 为什么产生 AllGather/ReduceScatter，PP 为什么是点对点，CP/EP 又为什么是 AlltoAll。

**时间紧？** 先看 [⚡ 并行策略速通](00-quickstart-part2.md)（9 章）。

## 章节（第 1-9 章）

模型视角速览（第 1-3 章）：

| 章 | 主题 | 学完能够回答的问题 | 状态 |
| ---: | --- | --- | --- |
| 1 | [MoE 与 Expert Parallel](01-moe-expert-parallel.md) | Router/Top-k 怎样工作？Token 的 AlltoAll 分发为什么失衡？ | ✅ |
| 2 | [效率设计](02-efficiency-design.md)【选修】 | MQA/GQA、量化、长上下文各自省什么？ | ✅ |
| 3 | [系统分析](03-llm-system-analysis.md) | 读配置估参数量/显存/FLOPs，模型切分与性能模型怎样建立？ | ✅ |

系统视角深化（第 4-9 章）：

| 章 | 主题 | 学完能够回答的问题 | 状态 |
| ---: | --- | --- | --- |
| 4 | [分布式基础：Rank、通信域与拓扑](04-distributed-basics.md) | Process、Device、Rank、World Size、Process Group 分别是什么？ | ✅ |
| 5 | [数据并行与 DDP](05-data-parallel-and-ddp.md) | 梯度为什么需要 AllReduce？Bucket 和通信计算重叠怎样工作？ | ✅ |
| 6 | [Tensor Parallel](06-tensor-parallel.md) | Column/Row Parallel 怎样切矩阵？为什么产生 AllGather、AllReduce 或 ReduceScatter？ | ✅ |
| 7 | [Pipeline Parallel](07-pipeline-parallel.md) | Stage、Micro-batch、1F1B 和 Bubble 分别是什么？ | ✅ |
| 8 | [Sequence/Context Parallel](08-context-parallel.md) | 长序列怎样切到多卡？Attention 为什么需要交换 K/V？ | ✅ |
| 9 | [ZeRO、FSDP 与混合并行](09-zero-fsdp-and-hybrid-parallel.md) | 参数、梯度、优化器状态怎样分片？DP/TP/PP/CP/EP 怎样组合？ | ✅ |

- 第 1-3 章是模型侧的并行速览；第 4-9 章是系统侧深化；
- 与《集合通信》的衔接：第 6 章 TP 推导出 AG/RS，第 9 章 FSDP 推导出 RS——它们正是集合通信的“需求方”。

**验收**：为 DP、TP、PP、CP、EP 各画一张张量分布图；计算每种并行的单次通信量，说明通信发生在前向还是反向；为给定模型/集群选一套并行组合并说明理由。

---

[← 返回《单卡执行系统》](../single-card/) · [进入《集合通信》 →](/collective-comm/)
