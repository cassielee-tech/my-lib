# 单卡执行系统

> 返回：[AI基础学习](../index.md) · [首页](../../index.md)

拿到一张设备时间线，先找下一步在等谁。再结合算子做了多少次计算、搬了多少字节，判断该查算力、带宽还是调度。

[查看单卡执行系统速通版](00-quickstart.md) · 主线依次读 [1](01-overview-and-performance-analysis.md) → [3](03-memory-hierarchy-and-data-movement.md) → [5](05-flops-bandwidth-and-roofline.md) → [7](07-stream-event-and-async-execution.md)。

## 章节 {#章节-第-1-8-章-专题}

| 章 | 主题 | 从这个问题入手 | 路线 |
| ---: | --- | --- | --- |
| 1 | [AI Infra 全景与性能分析方法](01-overview-and-performance-analysis.md) | 一行代码执行慢，时间花在哪？ | 主线 |
| 2 | [GPU/NPU 执行模型与计算单元](02-gpu-and-npu-execution-model.md) | 有很多核，为什么仍然跑不满？ | 选修 |
| 3 | [存储层次与数据搬运](03-memory-hierarchy-and-data-movement.md) | 同一块数据要从 HBM 读几次？ | 主线 |
| 4 | [Kernel、Tiling 与流水线](04-kernel-tiling-and-pipeline.md) | 一个 Tile 多大才合适？ | 选修 |
| 5 | [FLOPs、带宽、算术强度与 Roofline](05-flops-bandwidth-and-roofline.md) | 算力翻倍，向量加法能快多少？ | 主线 |
| 6 | [Eager、计算图与图编译](06-eager-graph-and-graph-compilation.md) | 编译开销要运行多少次才能摊平？ | 选修 |
| 7 | [Stream、Event 与异步执行](07-stream-event-and-async-execution.md) | 什么时候可以安全读一桶梯度？ | 主线 |
| 8 | [数据类型、布局与算子融合](08-data-types-layout-and-fusion.md) | 少用一半字节，为什么未必更快？ | 选修 |

**选修专题**　[2026 主流 AI 加速卡全景](mainstream-ai-accelerators.md)汇总不同设备的计算精度、显存、带宽与互联，适合在分析硬件瓶颈时对照。

**读时间线时**　先用 [Roofline](05-flops-bandwidth-and-roofline.md) 估一个算子的耗时下界，再看 [Stream 与 Event](07-stream-event-and-async-execution.md)。若实际时间远高于下界，区分设备执行、排队和同步等待。

---

[← 返回《模型全景》](../model-overview/) · [进入《训练与推理系统》 →](../training-inference/)
