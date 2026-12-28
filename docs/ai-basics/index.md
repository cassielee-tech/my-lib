# AI 基础

[学习路线与进度](../learning-path.md#course) · [从第一课开始](model-overview/01-from-model-to-collective-comm.md)

先跟着一份梯度走。它和哪个参数形状相同？在设备上占多少字节？什么时候可以交给通信流？等这些问题都有了答案，再研究不同切分方式需要哪些通信。

## 第一遍读哪些章

| 阶段 | 主线章节 | 读完试着做一件事 |
| --- | --- | --- |
| 1 · [模型全景](model-overview/) | [第 1～5 章](model-overview/01-from-model-to-collective-comm.md) | 画一个 Decoder Block，标出一个权重和对应的梯度。 |
| 2 · [单卡执行系统](single-card/) | [1](single-card/01-overview-and-performance-analysis.md) → [3](single-card/03-memory-hierarchy-and-data-movement.md) → [5](single-card/05-flops-bandwidth-and-roofline.md) → [7](single-card/07-stream-event-and-async-execution.md) | 标出梯度写完、通信开始和结果可用的先后关系。 |
| 3 · [训练与推理系统](training-inference/) | [1](training-inference/01-training-loop.md) → [2](training-inference/02-training-memory-and-compute-optimization.md) | 分开计算训练状态的显存占用和梯度同步的数据量。 |
| 4 · [并行策略 · 模型切分](parallelism/) | [1](parallelism/01-moe-expert-parallel.md) → [3](parallelism/03-llm-system-analysis.md) | 比较分发 Token 和同步梯度，各自需要哪些卡拿到什么数据？ |

## 接下来先学集合通信

从 [集合通信第 1 章](../collective-comm/01-collective-semantics-and-cost-model.md) 读到第 5 章。先弄清原语会改变什么，再推导算法要花多少时间。读完后回到 [并行策略第 4 章](parallelism/04-distributed-basics.md)，一路读到第 9 章，最后进入 [昇腾平台](../ascend-ecosystem/platform/)。

选修可以按问题回补。想知道长序列如何影响模型，读 [RoPE](model-overview/06-rope-and-long-context.md) 和 [GQA](parallelism/02-efficiency-design.md)。关心推理服务的显存和吞吐，从 [KV Cache](training-inference/03-inference-and-kv-cache.md) 开始。
