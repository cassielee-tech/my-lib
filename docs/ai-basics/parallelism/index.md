# 并行策略

> 返回：[AI基础学习](../index.md) · [首页](../../index.md)

把同一个模型切到多张卡上，先写清每张卡持有什么，再看下一步需要哪些值。梯度求和、拼接特征、传递激活和重排 Token 对应不同的通信。

[查看并行策略速通版](00-quickstart.md) · 先读 [1](01-moe-expert-parallel.md) → [3](03-llm-system-analysis.md)，再学[集合通信](../../collective-comm/01-collective-semantics-and-cost-model.md)。手推四卡 Ring 后，从[第 4 章](04-distributed-basics.md)继续。

## 章节 {#章节-第-1-9-章}

**先看模型怎样切分**

| 章 | 主题 | 从这个问题入手 | 路线 |
| ---: | --- | --- | --- |
| 1 | [MoE、Router 与 Expert Parallel](01-moe-expert-parallel.md) | 一个 Token 会被发往几张卡？ | 主线 |
| 2 | [现代模型的效率设计：GQA、量化与长上下文](02-efficiency-design.md) | 把 KV 头从 32 个减到 8 个，省了什么？ | 选修 |
| 3 | [综合实战：拆解一个现代 LLM](03-llm-system-analysis.md) | 拿到模型配置，先算哪几项？ | 主线 |

**读完[集合通信](../../collective-comm/)后，回到分布式执行**

| 章 | 主题 | 从这个问题入手 | 路线 |
| ---: | --- | --- | --- |
| 4 | [分布式基础：Rank、通信域与拓扑](04-distributed-basics.md) | 同一张卡，为什么有多个 Rank 编号？ | 主线 |
| 5 | [数据并行与 DDP](05-data-parallel-and-ddp.md) | 通信耗时相同，为什么一步训练会更慢？ | 主线 |
| 6 | [Tensor Parallel](06-tensor-parallel.md) | 两张卡各算出一块结果，拼接还是求和？ | 主线 |
| 7 | [Pipeline Parallel](07-pipeline-parallel.md) | 流水线空闲时间从哪里来？ | 主线 |
| 8 | [Context Parallel（序列并行）](08-context-parallel.md) | 每张卡只存半段序列，注意力如何看到前文？ | 主线 |
| 9 | [ZeRO、FSDP 与混合并行](09-zero-fsdp-and-hybrid-parallel.md) | 梯度分片后，一整步的通信也减半吗？ | 主线 |

**检查切分方案**　挑一层线性层，画出各卡在切分前后持有的张量。如果两张卡贡献的是同一批输出位置的部分和，先判断是否需要完整结果，再从[集合通信](/collective-comm/)中选原语。

---

[← 训练与推理系统](../training-inference/) · [复习集合通信](/collective-comm/) · [下一阶段 · 昇腾平台 →](../../ascend-ecosystem/platform/00-intro-to-ascend-and-cann.md)
