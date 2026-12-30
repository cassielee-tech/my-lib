---
prev:
  text: 单卡执行系统 · 速通版
  link: "/ai-basics/single-card/00-quickstart"
next:
  text: 并行策略 · 速通版
  link: "/ai-basics/parallelism/00-quickstart"
---

# 训练与推理系统 · 速通版

[AI基础学习](../) · [训练与推理系统目录](index.md)

训练时要为更新参数保存梯度和历史状态，推理时要为每条请求保留上下文。算显存之前，先选定要跟踪的对象。

- **一次参数更新**　[数微批次](#第-1-章-大模型训练循环) → [算训练显存](#第-2-章-训练显存与计算优化)。想知道冻结权重能省什么，再读[后训练](#第-4-章-预训练、sft、lora-与偏好对齐)。
- **一条推理请求**　[算 KV Cache](#第-3-章-自回归推理与-kv-cache) → [看分页](#第-5-章-推理引擎与-kv-cache-管理) → [定位输出停顿](#第-6-章-prefill-decode-调度与推理指标)。

## 章节目录

| 章 | 按问题速查 | 精读正文 |
| ---: | --- | --- |
| 1 | [反向传播四次，参数更新几次？](#第-1-章-大模型训练循环) | [训练循环](01-training-loop.md) |
| 2 | [显存里存了多少，这一步又要同步多少？](#第-2-章-训练显存与计算优化) | [训练显存](02-training-memory-and-compute-optimization.md) |
| 3 | [每多生成一个 Token，要多存多少 KV？](#第-3-章-自回归推理与-kv-cache) | [自回归推理](03-inference-and-kv-cache.md) |
| 4 | [只更新一小部分权重，可以省掉什么？](#第-4-章-预训练、sft、lora-与偏好对齐) | [后训练](04-post-training-and-alignment.md) |
| 5 | [总共还有空闲显存，为什么新请求仍要等？](#第-5-章-推理引擎与-kv-cache-管理) | [KV 分页](05-inference-engine-and-kv-cache.md) |
| 6 | [首字出来得快，后续输出为什么还会卡？](#第-6-章-prefill-decode-调度与推理指标) | [推理调度](06-pd-scheduling-and-inference-metrics.md) |

## 1 · 训练循环｜四次反向，一次更新 {#第-1-章-大模型训练循环}

四张卡做数据并行，每张卡每次只放得下 2 个样本。想让一次更新用到 32 个样本，可以连续处理 4 个微批次，期间保持权重不变。

![每个微批次的平均损失除以 4，梯度逐次累加，最后统一更新](../../public/images/llm/gradient-accumulation.svg)

1. 开始前清掉上一步的梯度。每个微批次做前向，算出平均损失。这里各批样本等权，样本数相同，把损失除以 4 再反向。
2. 前三次只在本卡累积梯度。使用 PyTorch 的分布式数据并行（DDP）时，可用 `no_sync()` 包住这三次的前向和反向，最后一次恢复同步，得到跨卡平均梯度。
3. 需要裁剪时，先得到完整、已还原尺度的梯度再裁剪。优化器用它更新一次参数，整个过程覆盖 `4 × 2 × 4 = 32` 个样本。

::: details 自测｜第四次反向才同步，说明整个模型只调用一次 AllReduce 吗？
只同步一轮，一轮里可能有多个 AllReduce。DDP 会把梯度分桶，各桶按约定顺序发起通信。若不延迟同步，每次反向都可能触发一轮。

**回看正文**　[01-1 一次训练 Step 与梯度](01-training-loop.md#_01-1-一次训练-step-与梯度) · [01-2 梯度累积与 AdamW 状态](01-training-loop.md#_01-2-梯度累积与-adamw-状态) · [01-3 学习率、混合精度与梯度裁剪](01-training-loop.md#_01-3-学习率、混合精度与梯度裁剪) · [01-4 训练显存与梯度通信](01-training-loop.md#_01-4-训练显存与梯度通信) · [本章总结](01-training-loop.md#本章总结)
:::

## 2 · 训练显存｜96、128 和 16 MiB 各指什么 {#第-2-章-训练显存与计算优化}

取一个 `[2048, 4096]` 的权重。每个元素用 2 字节时整张矩阵占 16 MiB，用 4 字节时占 32 MiB。看一次 AdamW 更新前，同时存在的几份数据。

| 用途 | 存储格式 | 每卡占用 |
| --- | --- | ---: |
| 前向用的权重 | BF16 | 16 MiB |
| 反向得到的梯度 | BF16 | 16 MiB |
| 梯度的一阶、二阶矩估计 | 两份 FP32 | 64 MiB |
| 额外的主权重（可选） | FP32 | 32 MiB |

前三项共 **96 MiB**。若优化器另存 FP32 主权重，合计 **128 MiB**，即每参数 16 字节。两种配置下，只要同步的都是这份 BF16 梯度，AllReduce 输入就都是 **16 MiB**。

峰值还要计入前向留给反向的中间结果（激活）和临时缓冲。若缩小微批次后峰值明显下降，可尝试梯度累积或激活重计算。后者只保留部分中间结果，反向时重算其余部分。若模型状态本身就放不下，再考虑分片或移到主机内存。

::: details 自测｜只把梯度存储和同步都换成 FP32，同时保留主权重，两个数字如何变化？
梯度由 16 MiB 增至 32 MiB，四项状态变为 144 MiB，AllReduce 的输入变为 32 MiB。实际链路发送量还要看通信算法。

**回看正文**　[02-1 显存账本](02-training-memory-and-compute-optimization.md#_02-1-训练显存账本-四个大件) · [02-2 Activation Checkpointing](02-training-memory-and-compute-optimization.md#_02-2-activation-checkpointing-用时间换显存) · [02-3 累积与 Offload](02-training-memory-and-compute-optimization.md#_02-3-梯度累积与-offload-腾挪空间) · [02-4 组合规划](02-training-memory-and-compute-optimization.md#_02-4-组合拳-显存规划工作流) · [本章总结](02-training-memory-and-compute-optimization.md#本章总结)
:::

**继续训练主线**　[并行策略 · 速通版](../parallelism/00-quickstart.md) 会比较同步梯度和分发 Token 的区别。下面四章按需选读。

## 3 · 自回归推理｜每个 Token 增加 128 KiB {#第-3-章-自回归推理与-kv-cache}

输入一段提示词，模型先并行处理已有 Token（Prefill），保存每层的键和值（K、V），用最后一个位置的分数选出首个输出 Token。随后每轮把新 Token 送回模型（Decode），用它的 Q 查询历史 K、V，再预测下一个 Token，直到遇到结束标记或长度上限。

**每个已缓存位置的大小**等于 `2 × 层数 × KV 头数 × 每头维度 × 每元素字节数`。最前面的 2 表示 K 和 V 各一份。

```text
32 层、8 个 KV 头、每头 128 维、BF16
每个位置    2 × 32 × 8 × 128 × 2 = 131072 字节 = 128 KiB
4096 个位置 4096 × 128 KiB = 512 MiB
```

这里计算一条序列、全层未分片的有效数据。复用历史 K、V 省去了重算，完整注意力仍需读取历史内容，上下文越长，每轮要读的数据越多。

::: details 自测｜同时服务 8 条各缓存 4096 个位置的请求，共需多少 KV？
不共享前缀、不计分页和管理开销，共 `8 × 512 MiB = 4 GiB`。同一模型的权重可以由八条请求共用。

**回看正文**　[03-1 生成循环、Prefill 与 Decode](03-inference-and-kv-cache.md#_03-1-生成循环、prefill-与-decode) · [03-2 KV Cache 保存什么、占多少显存](03-inference-and-kv-cache.md#_03-2-kv-cache-保存什么、占多少显存) · [03-3 采样与停止条件](03-inference-and-kv-cache.md#_03-3-采样与停止条件) · [03-4 推理指标、服务与通信](03-inference-and-kv-cache.md#_03-4-推理指标、服务与通信) · [本章总结](03-inference-and-kv-cache.md#本章总结)
:::

## 4 · 后训练｜LoRA 省下哪些状态 {#第-4-章-预训练、sft、lora-与偏好对齐}

预训练让模型学习预测下一个 Token。监督微调（SFT）用示范回答训练模型按要求作答。偏好对齐再利用人对不同回答的比较，例如用奖励模型指导强化学习，或用 DPO 直接学习偏好对。**训练目标和允许更新的参数范围可以分别选择。**

以 SFT 为例。一个 `4096 × 4096` 的矩阵有 16,777,216 个权重。低秩适配（LoRA）冻结原矩阵，给它加一条可训练分支 `X → 8 维 → 4096 维`。两个小矩阵只有 `4096 × 8 + 8 × 4096 = 65,536` 个参数，恰好是原来的 **1/256**。

::: details 自测｜用 LoRA 后，这层的训练显存也会缩到 1/256 吗？
冻结权重通常无需保存参数梯度和优化器状态，但前向仍要读取原矩阵，还要保留反向所需的激活。QLoRA 进一步量化冻结的基础权重，可以继续减少这部分占用。

**回看正文**　[04-1 预训练、继续预训练与 SFT](04-post-training-and-alignment.md#_04-1-预训练、继续预训练与-sft) · [04-2 Full Fine-Tuning、LoRA 与 QLoRA](04-post-training-and-alignment.md#_04-2-full-fine-tuning、lora-与-qlora) · [04-3 RLHF 与 DPO](04-post-training-and-alignment.md#_04-3-rlhf-与-dpo) · [04-4 数据质量、显存与通信](04-post-training-and-alignment.md#_04-4-数据质量、显存与通信) · [本章总结](04-post-training-and-alignment.md#本章总结)
:::

## 5 · KV 分页｜空了 16 个位置，为什么接不了新请求 {#第-5-章-推理引擎与-kv-cache-管理}

沿用每个位置 128 KiB 的例子。假设每页容纳 16 个位置，按所有层合计，每页对应 2 MiB。两条请求分别缓存了 17 和 31 个位置。

| 请求 | 首页 | 第二页 | 尾页空位 |
| --- | ---: | ---: | ---: |
| A | 16 | 1 | 15 |
| B | 16 | 15 | 1 |

合计只用了 48 个位置，却分配了 4 页。若按整页分配且不同请求独占尾页，空着的 16 个位置只能供原请求继续增长。**新请求要看空闲页数。**

连续批处理允许每轮重新选择请求，完成的请求可以释放页面，新请求随即补入。相同前缀还可复用已算好的 KV 页，前提是模型、Token 和位置等条件匹配。

::: details 自测｜A 再缓存 15 个位置，B 再缓存 2 个，各需要几张新页？
A 正好填满尾页，无需新页。B 的第一个位置填满尾页，第二个位置需要分配一张新页。调度器还得给正在生成的请求预留增长空间。

**回看正文**　[05-1 训练到服务](05-inference-engine-and-kv-cache.md#_05-1-从训练循环到推理服务) · [05-2 连续批处理](05-inference-engine-and-kv-cache.md#_05-2-continuous-batching-迭代级调度) · [05-3 分页](05-inference-engine-and-kv-cache.md#_05-3-paged-attention-kv-cache-分页) · [05-4 前缀与多卡](05-inference-engine-and-kv-cache.md#_05-4-prefix-cache-与多卡推理) · [本章总结](05-inference-engine-and-kv-cache.md#本章总结)
:::

## 6 · 推理调度｜平均每步 20 ms，哪里还会卡 {#第-6-章-prefill-decode-调度与推理指标}

请求在 0 ms 发出，第 120 ms 收到第一个 Token，第 320 ms 收到第 11 个。沿时间线把首个 Token 前后的等待分开。

![从请求到达到首个 Token 的等待，以及相邻输出之间的间隔](../../public/images/llm/inference-latency-metrics.svg)

- **首 Token 延迟（TTFT）** 为 120 ms。先查排队、提示词处理和首次采样。
- **平均输出间隔（TPOT）** 为 `(320 − 120) ÷ (11 − 1) = 20 ms`。11 个 Token 之间只有 10 个间隔。
- **相邻 Token 间隔（ITL）** 要逐个看。即使 9 次只等 10 ms，另一次等了 110 ms，平均值仍是 20 ms。

::: details 自测｜只有长提示词进入时，正在输出的请求才停顿，先查什么？
对齐长 Prefill 的执行区间和 Decode 的调度空档。可以把长输入分块，让 Decode 在块间推进，再比较首 Token 延迟、长尾间隔和总吞吐。若分离两类设备，还要计入 KV 的传输时间。

**回看正文**　[06-1 指标与负载](06-pd-scheduling-and-inference-metrics.md#_06-1-三指标与两种负载) · [06-2 干扰与切块](06-pd-scheduling-and-inference-metrics.md#_06-2-混跑干扰与-chunked-prefill) · [06-3 PD 分离](06-pd-scheduling-and-inference-metrics.md#_06-3-pd-分离-分而治之) · [06-4 推理中的通信](06-pd-scheduling-and-inference-metrics.md#_06-4-推理通信的账本与专栏收官) · [本章总结](06-pd-scheduling-and-inference-metrics.md#本章总结)
:::
