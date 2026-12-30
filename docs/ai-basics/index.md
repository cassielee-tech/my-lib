<script setup>
import CourseProgress from '../.vitepress/theme/CourseProgress.vue'
</script>

# AI基础学习

[学习路线与进度](#course) · [完整学习路线与自检](../learning-path.md) · [从第一课开始](model-overview/01-from-model-to-collective-comm.md)

四张卡各自算出一份 `[2048, 4096]` 的 BF16 梯度。它在显存里占 **16 MiB**，用四卡单环 AllReduce 同步时，每卡却要发送 **24 MiB**。从第一个张量到最后一轮通信，下面的课程会一步步推导这两个数字，并解释哪些传输会让训练等待。

**速通版**　[模型全景](model-overview/00-quickstart.md) → [单卡执行](single-card/00-quickstart.md) → [训练与推理](training-inference/00-quickstart.md) → [模型切分](parallelism/00-quickstart.md) → [集合通信](../collective-comm/00-quickstart.md) → [分布式训练](parallelism/00-quickstart.md#第-4-章-分布式基础-rank、通信域与拓扑)

**按问题复习**　[梯度形状](model-overview/02-tensors-computation-graph-and-backprop.md) · [设备依赖](single-card/07-stream-event-and-async-execution.md) · [显存占用](training-inference/02-training-memory-and-compute-optimization.md) · [四卡 Ring 推导](../collective-comm/02-ring-allreduce-derivation.md) · [梯度分桶](parallelism/05-data-parallel-and-ddp.md)

## 第一遍读哪些章

| 阶段 | 主线章节 | 读完试着做一件事 |
| --- | --- | --- |
| 1 · [模型全景](model-overview/) | [第 1～5 章](model-overview/01-from-model-to-collective-comm.md) | 画一个 Decoder Block，标出一个权重和对应的梯度。 |
| 2 · [单卡执行系统](single-card/) | [1](single-card/01-overview-and-performance-analysis.md) → [3](single-card/03-memory-hierarchy-and-data-movement.md) → [5](single-card/05-flops-bandwidth-and-roofline.md) → [7](single-card/07-stream-event-and-async-execution.md) | 标出梯度写完、通信开始和结果可用的先后关系。 |
| 3 · [训练与推理系统](training-inference/) | [1](training-inference/01-training-loop.md) → [2](training-inference/02-training-memory-and-compute-optimization.md) | 分开计算训练状态的显存占用和梯度同步的数据量。 |
| 4 · [并行策略 · 模型切分](parallelism/) | [1](parallelism/01-moe-expert-parallel.md) → [3](parallelism/03-llm-system-analysis.md) | 比较分发 Token 和同步梯度，各自需要哪些卡拿到什么数据？ |
| 5 · [集合通信](../collective-comm/) | [第 1～5 章](../collective-comm/01-collective-semantics-and-cost-model.md) | 画出四张卡执行 Ring AllReduce 时每一轮的收发。 |
| 6 · [并行策略 · 分布式训练](parallelism/) | [第 4～9 章](parallelism/04-distributed-basics.md) | 给 Rank 分组，标出哪些通信可以和计算重叠。 |

## 并行策略为什么分两次读 {#接下来先学集合通信}

先从 MoE 和模型配置找出哪些张量需要跨卡交换，再学集合通信，算清不同原语的收发量。回到 [并行策略第 4 章](parallelism/04-distributed-basics.md) 后，重点看哪些 Rank 组成一组、谁要等待谁。读完混合并行，就可以进入[昇腾平台](../ascend-ecosystem/platform/)。

选修可以按问题回补。想知道长序列如何影响模型，读 [RoPE](model-overview/06-rope-and-long-context.md) 和 [GQA](parallelism/02-efficiency-design.md)。关心推理服务的显存和吞吐，从 [KV Cache](training-inference/03-inference-and-kv-cache.md) 开始。

## 学习路线与进度 {#course}

<CourseProgress />
