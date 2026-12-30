---
prev:
  text: 模型全景 · 速通版
  link: "/ai-basics/model-overview/00-quickstart"
next:
  text: 训练与推理系统 · 速通版
  link: "/ai-basics/training-inference/00-quickstart"
---

# 单卡执行系统 · 速通版

[AI基础学习](../) · [单卡执行系统目录](index.md)

把本次要一起同步的梯度放进同一块缓冲区，就得到一桶梯度。假设这一桶占 **16 MiB**。碰到训练变慢，先在设备时间线上标出三个时刻，看看梯度何时写完、通信何时结束、优化器何时开始更新。

**主线**　[找空档](#第-1-章-ai-infra-全景与性能分析方法) → [数读写](#第-3-章-存储层次与数据搬运) → [估耗时下界](#第-5-章-flops、带宽、算术强度与-roofline) → [检查依赖](#第-7-章-stream、event-与异步执行)。偶数章选修，可按现象查阅，也可以对照[加速卡规格](mainstream-ai-accelerators.md)。

## 章节目录

| 章 | 按问题速查 | 精读正文 |
| ---: | --- | --- |
| 1 | [一行代码执行慢，时间花在哪？](#第-1-章-ai-infra-全景与性能分析方法) | [性能分析](01-overview-and-performance-analysis.md) |
| 2 | [有很多核，为什么仍然跑不满？](#第-2-章-gpu-npu-执行模型与计算单元) | [GPU 与 NPU（选修）](02-gpu-and-npu-execution-model.md) |
| 3 | [同一块数据要从 HBM 读几次？](#第-3-章-存储层次与数据搬运) | [存储层次](03-memory-hierarchy-and-data-movement.md) |
| 4 | [一个 Tile 多大才合适？](#第-4-章-kernel、tiling-与流水线) | [Tiling（选修）](04-kernel-tiling-and-pipeline.md) |
| 5 | [算力翻倍，向量加法能快多少？](#第-5-章-flops、带宽、算术强度与-roofline) | [Roofline](05-flops-bandwidth-and-roofline.md) |
| 6 | [编译开销要运行多少次才能摊平？](#第-6-章-eager、计算图与图编译) | [图编译（选修）](06-eager-graph-and-graph-compilation.md) |
| 7 | [什么时候可以安全读一桶梯度？](#第-7-章-stream、event-与异步执行) | [Stream 与 Event](07-stream-event-and-async-execution.md) |
| 8 | [少用一半字节，为什么未必更快？](#第-8-章-数据类型、布局与算子融合) | [精度、布局与融合（选修）](08-data-types-layout-and-fusion.md) |

## 1 · 性能分析｜两项耗时加起来，为什么还漏了 2 ms {#第-1-章-ai-infra-全景与性能分析方法}

主机（CPU 端）把任务提交给设备。设备可能还在跑上一项任务，也可能在等待输入。要解释一次调用的耗时，先在同一段时间里对齐主机提交、设备执行和结果使用的位置。

| 时间段 | 0～4 ms | 4～6 ms | 6～8 ms | 8～10 ms |
| --- | --- | --- | --- | --- |
| 矩阵乘法 | 执行 | **执行** | — | — |
| 另一算子 | — | **执行** | 执行 | — |

两个算子分别执行 6 ms 和 4 ms，重叠 2 ms，合起来覆盖 `6 + 4 − 2 = 8 ms`。余下 2 ms 只说明**这两项工作没有覆盖该区间**。检查其他流有没有任务、下一项何时提交、在等什么事件，才能解释空档。

::: details 自测｜矩阵乘法缩到 5 ms，另一个算子仍在第 4～8 ms 执行，最后完成时间提前多少？
没有提前。两项工作仍在第 8 ms 全部结束。要缩短整步，先找出决定最后完成时间的那条依赖链，也就是关键路径。

**回看正文**　[01-1 分层与执行对象](01-overview-and-performance-analysis.md#_01-1-ai-infra-分层与执行对象) · [01-2 指标与时间线](01-overview-and-performance-analysis.md#_01-2-性能指标与时间线) · [01-3 三类瓶颈](01-overview-and-performance-analysis.md#_01-3-计算、访存与通信瓶颈) · [01-4 数量级与算术强度](01-overview-and-performance-analysis.md#_01-4-数量级、算术强度与峰值) · [01-5 分析流程与误区](01-overview-and-performance-analysis.md#_01-5-性能分析流程与常见误区) · [本章总结](01-overview-and-performance-analysis.md#本章总结)
:::

## 2 · GPU 与 NPU（选修）｜第 33 个任务 {#第-2-章-gpu-npu-执行模型与计算单元}

把 33 个等长任务交给 32 个计算单元，每个单元同时只能跑一个任务。第一轮 32 个单元全忙，第二轮只有 1 个在忙。两轮共有 64 个任务位置，用了 33 个，平均利用率约 **52%**。

这只是调度示例。看真实设备时，先查任务能否分给足够多的核，再看核内在做什么。GPU 上可检查同一线程组的分支与访存，昇腾 NPU 上可分别看矩阵计算、向量计算和搬运单元的忙闲。

::: details 自测｜同样的 32 个单元，把任务从 33 个增加到 64 个，耗时会变成两倍吗？
在这个等长、无资源争用的模型里，仍然只需两轮。新增任务占用了第二轮原先空着的 31 个位置。真实设备还要检查共享带宽是否够用。

**回看正文**　[02-1 CPU、GPU 与 NPU](02-gpu-and-npu-execution-model.md#_02-1-三种执行哲学-cpu、gpu-与-npu) · [02-2 SM、Warp 与 SIMT](02-gpu-and-npu-execution-model.md#_02-2-gpu-内部-sm、warp-与-simt) · [02-3 达芬奇架构与计算单元](02-gpu-and-npu-execution-model.md#_02-3-npu-内部-达芬奇架构与计算单元) · [02-4 从执行模型到利用率](02-gpu-and-npu-execution-model.md#_02-4-从执行模型到利用率) · [本章总结](02-gpu-and-npu-execution-model.md#本章总结)
:::

## 3 · 存储层次｜把每一次读写都列出来 {#第-3-章-存储层次与数据搬运}

HBM 是设备上的大容量高带宽显存。片上缓存和缓冲区更小，适合暂存即将复用的数据。假设 `X`、`T`、`Y` 各占 16 MiB，要算 `T = f(X)`，再算 `Y = g(T)`。两步都逐元素执行，忽略其他输入。

| 执行方式 | 从 HBM 读 | 向 HBM 写 | 总流量 |
| --- | --- | --- | ---: |
| 中间结果写回显存 | X、T | T、Y | 64 MiB |
| 逐块连续计算，T 留在片上 | X | Y | 32 MiB |

节省的 32 MiB 来自少写一次 T、少读一次 T。**张量大小只算一份，流量要按穿过指定存储层的次数算。** 如果缓存命中，实际 HBM 流量还会改变。

::: details 自测｜另一条分支也需要读 T，必须把 T 写回显存。当前两步还能省多少？
若第二步仍能直接使用片上的 T，当前两步共读 X、写 T、写 Y，合计 48 MiB，省下一次 16 MiB 的读取。另一条分支的读要另计。

**回看正文**　[03-1 存储金字塔](03-memory-hierarchy-and-data-movement.md#_03-1-存储金字塔-容量、延迟与带宽) · [03-2 HBM、Cache、Buffer 与寄存器](03-memory-hierarchy-and-data-movement.md#_03-2-认识每一层-hbm、cache、buffer-与寄存器) · [03-3 数据搬运的代价](03-memory-hierarchy-and-data-movement.md#_03-3-数据搬运的代价-为什么数据比计算贵) · [03-4 局部性、复用与 Layout](03-memory-hierarchy-and-data-movement.md#_03-4-局部性、复用与-layout) · [本章总结](03-memory-hierarchy-and-data-movement.md#本章总结)
:::

## 4 · Tiling（选修）｜最后一块到底有多长 {#第-4-章-kernel、tiling-与流水线}

设备上执行的计算程序叫 Kernel。片上空间有限，Kernel 常把输入切成小块（Tile），逐块搬入、计算、写回。1000 个元素按每块 128 个切分，共需 8 块。按零起点编号，第 7 块从 `7 × 128 = 896` 开始，只剩 104 个元素。

先用 `min(块长, 总长 − 起点)` 确认有效范围，再检查输入、输出和临时空间能否同时放下。双缓冲用两组空间交替工作，让下一块的搬入和当前块的计算重叠，代价是要给两组数据留位置。

::: details 自测｜把块长增到 256，尾块仍是 104 个元素吗？
共有 4 块，最后一块从 768 开始，有效长度为 232。块变大还可能减少可并发的任务数，需结合第 2 章的例子判断。

**回看正文**　[04-1 Kernel 的解剖](04-kernel-tiling-and-pipeline.md#_04-1-kernel-的解剖-入口、索引与启动开销) · [04-2 Tiling 切分策略](04-kernel-tiling-and-pipeline.md#_04-2-tiling-把大算子切成块) · [04-3 流水线与 Double Buffer](04-kernel-tiling-and-pipeline.md#_04-3-流水线与-double-buffer) · [04-4 最小算子走读](04-kernel-tiling-and-pipeline.md#_04-4-最小算子走读与调优检查单) · [本章总结](04-kernel-tiling-and-pipeline.md#本章总结)
:::

## 5 · Roofline｜算力翻倍，向量加法能快多少 {#第-5-章-flops、带宽、算术强度与-roofline}

做一次 BF16 向量加法 `C = A + B`。假设两次读和一次写都经过 HBM，每个元素搬 6 字节，做 1 次浮点加法。每字节只做 `1/6` 次浮点运算，这个比值叫**算术强度**。

以 100 万个元素为例，假设可用峰值算力为 10 TFLOP/s，带宽为 1 TB/s，均按十进制计。

| 限制 | 理想耗时 |
| --- | ---: |
| 计算 | 100 万次 ÷ 每秒 10 万亿次 = 0.1 μs |
| 搬运 | 600 万字节 ÷ 每秒 1 万亿字节 = 6 μs |

即使完全重叠，两项也都要完成。耗时下界取较大者 **6 μs**。算力翻倍只会把第一项降到 0.05 μs。此时值得先查有无多余读写，以及实测带宽离峰值多远。

::: details 自测｜实测用了 30 μs，能断定是 HBM 带宽不足吗？
还不能。按这份流量估算，有效带宽是 200 GB/s。先核对计时是否包含排队或同步，再用设备计数器检查实际流量、访问模式和并行度。

**回看正文**　[05-1 算子的三本账](05-flops-bandwidth-and-roofline.md#_05-1-算子的三本账-flops、bytes-与-ai) · [05-2 Roofline 模型](05-flops-bandwidth-and-roofline.md#_05-2-roofline-模型-一条线看清瓶颈) · [05-3 Roofline 案例分析](05-flops-bandwidth-and-roofline.md#_05-3-用-roofline-分析真实算子) · [05-4 从判断到行动](05-flops-bandwidth-and-roofline.md#_05-4-从判断到行动-优化路线图) · [本章总结](05-flops-bandwidth-and-roofline.md#本章总结)
:::

## 6 · 图编译（选修）｜第几次开始省时间 {#第-6-章-eager、计算图与图编译}

Eager 模式逐个执行算子。图编译先分析一段运算依赖，有机会把多个算子合并，减少下发和中间读写。先把首次编译耗时单列出来，再用相同输入比较稳定执行时间。

假设 Eager 每次 10 ms，图编译一次花 120 ms，此后每次执行 6 ms。运行 `n` 次，两者总耗时分别为 `10n` 和 `120 + 6n` 毫秒。**第 30 次打平，第 31 次才开始节省时间。**

::: details 自测｜一共运行 40 次，两种形状各触发一次 120 ms 的编译，哪种更省时？
Eager 共 400 ms，编译方案共 `240 + 40 × 6 = 480 ms`。比较前要查清哪些输入能复用同一张图。

**回看正文**　[06-1 Eager 执行](06-eager-graph-and-graph-compilation.md#_06-1-eager-执行-一行代码的即时旅程) · [06-2 计算图](06-eager-graph-and-graph-compilation.md#_06-2-计算图-动态图与静态图) · [06-3 图编译](06-eager-graph-and-graph-compilation.md#_06-3-图编译-从-trace-到优化执行) · [06-4 图模式的边界](06-eager-graph-and-graph-compilation.md#_06-4-图模式的边界-代价与选择) · [本章总结](06-eager-graph-and-graph-compilation.md#本章总结)
:::

## 7 · Stream 与 Event｜谁能读这桶梯度 {#第-7-章-stream、event-与异步执行}

Stream 是有序的设备任务队列。两条流之间如果有数据依赖，可以用 Event 标出一个完成点，让另一条流等到这个点再继续。

| 阶段 | 计算流 | 通信流 |
| --- | --- | --- |
| 梯度就绪 | 写完梯度，记录 ready | 等待 ready |
| 并行执行 | 继续计算其他层的梯度 | 执行 AllReduce，记录 done |
| 使用结果 | 等待 done，再更新参数 | 可继续处理其他桶 |

第一道依赖防止通信读到没写完的梯度，第二道防止优化器读到未完成的规约结果。**主机提交完通信任务时，设备可能还没开始传输。** 在等待期间，还要保证缓冲区不会被提前覆盖或回收。

::: details 自测｜通信需要 1.1 ms，同时还有 0.9 ms 的独立计算。把等待放到哪里能少等？
把对 done 的等待放在首次使用通信结果之前。若两者同时开始且互不拖慢，做完独立计算只剩 0.2 ms 要等。若一开始就阻塞计算流，1.1 ms 会全部暴露。

**回看正文**　[07-1 异步执行](07-stream-event-and-async-execution.md#_07-1-异步执行-host-跑得比-device-快) · [07-2 Stream](07-stream-event-and-async-execution.md#_07-2-stream-任务的单行道) · [07-3 Event 与同步](07-stream-event-and-async-execution.md#_07-3-依赖与同步-event、wait-与-barrier) · [07-4 重叠的艺术](07-stream-event-and-async-execution.md#_07-4-重叠的艺术-让设备闲不下来) · [本章总结](07-stream-event-and-async-execution.md#本章总结)
:::

**继续主线**　[训练与推理系统 · 速通版](../training-inference/00-quickstart.md) 会把这桶梯度放回一次参数更新中。

## 8 · 精度、布局与融合（选修）｜少存一半能省多少流量 {#第-8-章-数据类型、布局与算子融合}

在工地上，建材规格影响一车能装多少，堆放顺序影响卸货后要不要重新搬一遍。张量也有这两个问题。

- **精度**　`[2048, 4096]` 用 FP32 占 32 MiB，换成 BF16 占 16 MiB。BF16 的指数范围接近 FP32，尾数更短。FP16 同样占 2 字节，尾数比 BF16 长，范围更窄。
- **布局**　有些转置只改形状和步长。若下游要求连续存储，实际重排一次 BF16 张量就要读写各 16 MiB。
- **融合**　如果下游能直接按原布局分块读入并完成计算，就可能省去这 32 MiB 的重排流量。还需检查片上空间和数值误差。

::: details 自测｜只把 FP16 换成 BF16，能减少这次重排的字节数吗？
不能。元素个数和每元素字节数都没变。要减少这笔流量，应查清哪些算子要求特定布局，是否能省掉一次物理重排。

**回看正文**　[08-1 数据类型三角](08-data-types-layout-and-fusion.md#_08-1-数据类型-范围、精度与位宽的三角) · [08-2 混合精度实践](08-data-types-layout-and-fusion.md#_08-2-混合精度实践-哪里该用什么精度) · [08-3 Layout](08-data-types-layout-and-fusion.md#_08-3-layout-张量在内存里的摆法) · [08-4 融合](08-data-types-layout-and-fusion.md#_08-4-融合-三类手艺与收益边界) · [本章总结](08-data-types-layout-and-fusion.md#本章总结)
:::
