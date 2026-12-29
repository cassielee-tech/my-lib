# 训练与推理系统

> 返回：[AI基础学习](../index.md) · [首页](../../index.md)

训练时，沿着一次参数更新追踪梯度和优化器状态。推理时，沿着一条请求从输入到输出，观察 KV Cache 怎样增长、调度怎样影响等待。

[查看训练与推理系统速通版](00-quickstart.md) · 训练主线读 [1](01-training-loop.md) → [2](02-training-memory-and-compute-optimization.md)。推理服务读 [3](03-inference-and-kv-cache.md) → [5](05-inference-engine-and-kv-cache.md) → [6](06-pd-scheduling-and-inference-metrics.md)。

## 章节 {#章节-第-1-6-章}

| 章 | 主题 | 从这个问题入手 | 路线 |
| ---: | --- | --- | --- |
| 1 | [大模型训练循环](01-training-loop.md) | 反向传播四次，参数更新几次？ | 主线 |
| 2 | [训练显存与计算优化](02-training-memory-and-compute-optimization.md) | 显存里存了多少，这一步又要同步多少？ | 主线 |
| 3 | [自回归推理与 KV Cache](03-inference-and-kv-cache.md) | 每多生成一个 Token，要多存多少 KV？ | 选修 |
| 4 | [预训练、SFT、LoRA 与偏好对齐](04-post-training-and-alignment.md) | 只更新一小部分权重，可以省掉什么？ | 选修 |
| 5 | [推理引擎与 KV Cache 管理](05-inference-engine-and-kv-cache.md) | 总共还有空闲显存，为什么新请求仍要等？ | 选修 |
| 6 | [Prefill/Decode 调度与推理指标](06-pd-scheduling-and-inference-metrics.md) | 首字出来得快，后续输出为什么还会卡？ | 选修 |

**分开算两笔数据**　训练时，分别列出常驻状态、峰值激活和本次同步的梯度。推理时，先算[单条请求的 KV Cache](03-inference-and-kv-cache.md)，再看[分页和前缀共享](05-inference-engine-and-kv-cache.md)怎样影响可接入的请求数。

---

[← 返回《单卡执行系统》](../single-card/) · [进入《并行策略》 →](../parallelism/)
