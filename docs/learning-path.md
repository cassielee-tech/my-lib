<script setup>
import CourseProgress from './.vitepress/theme/CourseProgress.vue'
</script>

# 学习路线｜跟着一次梯度同步读懂 HCCL

四张卡各训练一份相同的模型，输入的样本却不同。**怎样让四份模型更新后仍然一致？为什么通信耗时没变，训练却慢了？** 从这两个问题出发，沿着一个梯度张量，追到 HCCL 选算法、执行通信和定位性能问题的代码。

## 从哪里开始

- **第一次接触大模型**，从 [模型全景第 1 章](ai-basics/model-overview/01-from-model-to-collective-comm.md) 开始。认识梯度、Rank 和 AllReduce 后，再跟着页底的「下一篇」走。
- **能讲清反向传播和梯度同步**，从 [集合通信第 1 章](collective-comm/01-collective-semantics-and-cost-model.md) 开始。遇到异步执行问题，回看 [Stream 与 Event](ai-basics/single-card/07-stream-event-and-async-execution.md)。
- **已经会算 Ring 的通信量**，从 [PyTorch 到 HCCL](ascend-ecosystem/platform/02-from-pytorch-to-hccl.md) 追一次调用。先读内置算子可以走下面的[源码短路线](#source)。
- **想先试一道题**，打开 [四卡 AllReduce 为什么变慢了？](reviews/allreduce-workshop.md)。题里给出了时间线，不需要 NPU。遇到卡点再回对应章节。

## 九阶段主线 {#course}

《并行策略》分两次读。第一次看第 1、3 章，弄清切分后要交换什么。中间读完《集合通信》五章，再从第 4 章回来，研究这些通信发生在哪些卡之间、能否和计算重叠。页底翻页会自动跨专栏，选修和速通版留在侧栏。

<CourseProgress />

**怎么安排时间**　只有 15 分钟时，选一节课中的一个小节，合上正文写出输入、输出和等待对象。能连续学一小时，可以读完一章并做练习。源码阶段建议把阅读和在本地仓库中找证据分开安排。

## 做完这四次自检

每次只给自己一张白纸。写完再展开答案，答不出的地方就是下一次精读的起点。

**阶段 1～4 · 数据在哪里，有多少？** 四个 Rank 各有一份形状为 `[2048, 4096]` 的 BF16 参数梯度。四份梯度同一位置的值为 1、3、5、7。假设各卡样本数相等、各自取平均损失，要让每张卡拿到全局平均梯度，该传什么？

::: details 核对形状、字节和数值
每卡有 8,388,608 个元素，每个 2 字节，共 16 MiB。四卡分别保留完整副本。按位置求和得到 16，再除以 4 得到 4。各卡都需要这份结果，适合用 AllReduce 求和再缩放。模型的权重和优化器状态不用随这次梯度同步一起传。

回看 [梯度的形状](ai-basics/model-overview/02-tensors-computation-graph-and-backprop.md#_02-4-梯度-shape-与集合通信) · [训练显存账本](ai-basics/training-inference/02-training-memory-and-compute-optimization.md)
:::

**阶段 5～6 · 谁在等谁？** 用 Ring 同步上面的 16 MiB。每卡发多少？如果通信用了 1.1 ms，其中 0.9 ms 与反向计算重叠，更新前还要等多久？

::: details 核对轮次和等待时间
每块 4 MiB，ReduceScatter 和 AllGather 各 3 轮。每卡共发送 24 MiB，同时接收 24 MiB。假定其余依赖都已满足，更新再等 0.2 ms。估算全双工传输时间时使用单向发送量和匹配的单向带宽。

回看 [四卡逐轮推导](collective-comm/02-ring-allreduce-derivation.md#_02-2-第一阶段-reducescatter-轮转) · [DDP 的通信重叠](ai-basics/parallelism/05-data-parallel-and-ddp.md#_05-4-通信计算重叠-把等待藏起来)
:::

**阶段 7～8 · 在哪里找证据？** 只看到 `HcclAllReduce` 返回成功，能否断定设备执行完毕，而且用的是 Ring？

::: details 核对两类证据
调用成功只能说明接口返回了成功状态。完成时间要看设备上的任务和同步点。具体算法要结合运行版本、入口分支、是否复用了执行计划以及实际执行记录来确认。手算 Ring 提供了一个比较基准。

回看 [Runtime 异步执行](ascend-ecosystem/platform/01-runtime-and-task-execution.md) · [AllReduce 入口分流](HCCL-HCOMM/source-study/06-allreduce-call-chain-walkthrough.md) · [执行器与模板](HCCL-HCOMM/source-study/07-executor-template.md)
:::

**阶段 9 · 怎样验证推断？** 完成 [结课实战](reviews/allreduce-workshop.md)，写下一条有数字支撑的结论、一项还缺的证据和一个对照实验。再对照 [真实建链问题的验证过程](reviews/02-issue-fixes/01-uboe-ub-rtp-port-injection-in-practice.md)，看基线组怎样帮你排除误判。

## 源码短路线 {#source}

第一次只追踪一次内置 AllReduce，按下面的顺序打开五个单元。完整课程按单元编号展开，包含建域、资源、引擎与自定义算子。

| 精读单元 | 读完写下什么 |
| --- | --- |
| [0 · 双仓全景](HCCL-HCOMM/source-study/00-two-repos-overview-and-call-chain.md) | 在哪一个仓找算子，在哪一个仓找通信资源？ |
| [1 · API 分层](HCCL-HCOMM/source-study/01-software-architecture-and-six-api-families.md) | 调用方需要传入哪些参数，谁负责建域？ |
| [6 · AllReduce 入口](HCCL-HCOMM/source-study/06-allreduce-call-chain-walkthrough.md) | 哪些分支会绕过常规选路？ |
| [5 · selector](HCCL-HCOMM/source-study/05-algorithms-and-selector.md) | 哪些条件影响候选算法，选出的名字交给谁？ |
| [7 · executor 与 template](HCCL-HCOMM/source-study/07-executor-template.md) | 在注册处找出一个执行器和它依赖的模板。 |

## 需要时再补

- **选修** · [RoPE](ai-basics/model-overview/06-rope-and-long-context.md)、[单卡执行细节](ai-basics/single-card/)、[推理与后训练](ai-basics/training-inference/)、[GQA 与量化](ai-basics/parallelism/02-efficiency-design.md)。
- **速通** · [模型全景](ai-basics/model-overview/00-quickstart.md) · [单卡执行](ai-basics/single-card/00-quickstart.md) · [训练与推理](ai-basics/training-inference/00-quickstart.md) · [并行策略](ai-basics/parallelism/00-quickstart.md) · [集合通信](collective-comm/00-quickstart.md)。
- **查资料** · [产品规格](ascend-ecosystem/ascend-product-overview.md) · [组网](ascend-ecosystem/ascend-network-mental-model.md) · [HCCL 参考手册](HCCL-HCOMM/reference/)。
- **接需求** · [AI 辅助开发](HCCL-HCOMM/AIE/) · [实验与复盘模板](reviews/00-templates/experiment-case-and-script-guide.md) · [真实需求](reviews/01-requirements/)。
