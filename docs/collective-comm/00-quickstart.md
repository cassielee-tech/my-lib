---
prev:
  text: 并行策略 · 速通版
  link: "/ai-basics/parallelism/00-quickstart"
next:
  text: 并行策略 · 第 4 章
  link: "/ai-basics/parallelism/00-quickstart#第-4-章-分布式基础-rank、通信域与拓扑"
---

# 集合通信 · 速通版

[AI基础学习](../ai-basics/) · [集合通信目录](index.md)

四张卡各有 **16 MiB** 梯度，四卡单环 AllReduce 每卡要发 **24 MiB**。如果更新只多等了 **0.2 ms**，能用这段等待时间反推链路带宽吗？

先[写输出](#第-1-章-collective-语义与通信代价模型)，再[跟一块数据走六轮](#第-2-章-ring-allreduce-完整推导)，最后[找更新在等谁](#第-5-章-拓扑、分层通信与通信计算重叠)。想边算边看，可以打开[集合通信原语实验室](../public/tools/collective-primitives-lab.html#allreduce)，选择 4 个 Rank、Ring 和 SUM。

## 章节目录

| 章 | 按问题速查 | 精读正文 |
| ---: | --- | --- |
| 1 | [同样四份输入，谁需要拿到结果？](#第-1-章-collective-语义与通信代价模型) | [通信语义](01-collective-semantics-and-cost-model.md) |
| 2 | [输入只有 16 MiB，为什么每卡要发 24 MiB？](#第-2-章-ring-allreduce-完整推导) | [Ring AllReduce](02-ring-allreduce-derivation.md) |
| 3 | [轮次少的算法一定更快吗？](#第-3-章-tree、recursive-doubling-与算法选择) | [算法选择](03-tree-rd-and-algorithm-selection.md) |
| 4 | [拼接、求和、重排分别用哪个原语？](#第-4-章-allgather、reducescatter-与-alltoall) | [三种原语](04-gather-scatter-alltoall.md) |
| 5 | [带宽没变，为什么训练仍会变慢？](#第-5-章-拓扑、分层通信与通信计算重叠) | [拓扑与重叠](05-topology-hierarchy-and-overlap.md) |

## 1 · 通信语义｜先画出每张卡的输出 {#第-1-章-collective-语义与通信代价模型}

每个参与进程在组内有一个编号，叫 Rank。假设 Rank 0 到 3 各有一个数，依次为 1、3、5、7。把多份数据按相同位置合并叫**规约**，这里用求和演示。

| 目标 | 选择 | 操作完成后 |
| --- | --- | --- |
| 只给 Rank 0 总和 | Reduce | Rank 0 得到 16 |
| 每人都要总和 | AllReduce | 每人得到 16 |
| 每人都要四个原数 | AllGather | 每人得到 `[1, 3, 5, 7]` |
| 把 Rank 0 的值发给所有人 | Broadcast | 每人得到 1 |

数据并行下，等量样本的本地平均梯度做 AllReduce 求和，再除以 4，每人得到 4。**AllReduce 规定结果，Ring 和 Tree 决定怎样传。**

::: details 自测｜如果每张卡只负责更新自己那部分参数，还需要拿到全部梯度吗？
若后续只读本地分片，可以用 ReduceScatter。把每张卡的梯度向量按相同边界切开，逐位置求和，每个 Rank 只保留自己负责的一段。

**回看正文**　[01-1 Rank 与通信组](01-collective-semantics-and-cost-model.md#_01-1-通信的坐标系-rank、通信域与消息) · [01-2 语义卡片](01-collective-semantics-and-cost-model.md#_01-2-六个核心原语的语义卡片) · [01-3 α-β-γ](01-collective-semantics-and-cost-model.md#_01-3-代价模型-α、β、γ-与三本账) · [01-4 选型](01-collective-semantics-and-cost-model.md#_01-4-从语义到选型) · [本章总结](01-collective-semantics-and-cost-model.md#本章总结)
:::

## 2 · Ring AllReduce｜跟着 A 块走六轮 {#第-2-章-ring-allreduce-完整推导}

把每张卡的 16 MiB 等分成 A、B、C、D，每块 4 MiB。沿 `0 → 1 → 2 → 3 → 0` 传递。约定求和结束时 Rank 0 负责 A，Rank 1 负责 B，依次类推。

**从梯度就绪到开始更新，要等多久？** 先沿上半图看计算和通信如何并行，再沿下半图追踪一轮内的四条链路和同一块数据的六次传递。

![四卡 Ring AllReduce 的串行与并行。计算和通信同时开始，规约后再分发，更新要等两路都完成。](../public/images/ai-infra/ring-allreduce-flow.svg)

[放大看整体流程](../public/images/ai-infra/ring-allreduce-flow.svg)

- **同一轮内并行。** 第一轮，四张卡同时向下一张卡发送不同的块。四条链路同时工作，这轮共用 0.20 ms。
- **同一块逐跳传递。** 前三轮做 ReduceScatter，接收方加上本地贡献。后三轮做 AllGather，把完整的和传给其他卡。按图中不跨轮重叠的简化模型，通信用时为 `0.60 + 0.50 = 1.10 ms`。
- **两路汇合后更新。** 同步这桶梯度时，其他层的反向计算还要跑 0.90 ms。两路同时开始，更新要等较晚完成的一路，因此从梯度就绪到可更新共 **1.10 ms**，其中只有最后 **0.20 ms** 在单独等通信。

图中耗时为教学示例。若两路起点不同，就要比较[各自的结束时刻](#第-5-章-拓扑、分层通信与通信计算重叠)。

::: details 展开六轮明细，核对每张卡收发的块和每轮耗时
先盯住 A 块里的一个数。它在四卡上的初值为 1、3、5、7。为了让结果停在 Rank 0，第一跳从 Rank 1 出发。表中最后一列同时记录 Rank 0 参与的其他块。

| 轮次 | A 走哪一跳 | 接收方怎样处理 A | Rank 0 发 / 收 |
| --- | --- | --- | --- |
| 1 | 1 → 2 | 3 + 5 = 8 | D / C |
| 2 | 2 → 3 | 8 + 7 = 15 | C / B |
| 3 | 3 → 0 | 15 + 1 = 16 | B / A |
| 4 | 0 → 1 | 保存 16 | A / D |
| 5 | 1 → 2 | 保存 16 | D / C |
| 6 | 2 → 3 | 保存 16 | C / B |

![四卡 Ring AllReduce 六轮时间线，规约 0.60 ms、分发 0.50 ms，前五轮与反向计算重叠，更新只多等 0.20 ms](../public/images/ai-infra/ring-allreduce-timeline.svg)

[放大看六轮收发](../public/images/ai-infra/ring-allreduce-timeline.svg)
:::

**每卡发送量**为 `(3 + 3) × 4 MiB = 24 MiB`，接收量也为 24 MiB。按全双工、收发可并行的模型估时，用单向发送量搭配单向带宽。四卡总发送量是 96 MiB。

::: details 自测｜换成 8 张卡，每卡仍输入 16 MiB，单环每卡发多少？
每块 2 MiB，规约和分发各 7 轮，每卡发送 `14 × 2 = 28 MiB`。一般地，N 卡、每卡输入 S，每卡发送 `2 × (N − 1) × S / N`。回到[逐轮推导](02-ring-allreduce-derivation.md)，可核对每个 Rank 的发送顺序。

**回看正文**　[02-1 为什么是环](02-ring-allreduce-derivation.md#_02-1-为什么是环-拓扑的自然性) · [02-2 RS 轮转](02-ring-allreduce-derivation.md#_02-2-第一阶段-reducescatter-轮转) · [02-3 AG 轮转](02-ring-allreduce-derivation.md#_02-3-第二阶段-allgather-轮转) · [02-4 账本与变体](02-ring-allreduce-derivation.md#_02-4-ring-的账本与变体) · [本章总结](02-ring-allreduce-derivation.md#本章总结)
:::

## 3 · 算法选择｜少四轮和少发 8 MiB，哪个更值 {#第-3-章-tree、recursive-doubling-与算法选择}

用一个简化模型比较四卡 AllReduce。每轮有固定启动时间 `α`，传输时间按发送字节数除以有效带宽 `B` 估算。先假设带宽相同，忽略本地规约、争用和流水化。

| 实现 | 怎样交换 | 轮数 | 每卡发送 |
| --- | --- | ---: | ---: |
| 朴素递归倍增 | 先两两交换整份，再跨对交换部分和 | 2 | 32 MiB |
| 单环 | 每轮与邻居交换一块 | 6 | 24 MiB |

递归倍增省下 `4α`，代价是多发 8 MiB。若传这 8 MiB 花的时间超过 `4α`，单环在此模型里更快。**消息越小，启动开销越值得关注。**

树形算法还可以沿树向上汇总，再向下分发。树高影响依赖层数，父节点要服务几个子节点、它们是否共用链路，也会影响实际耗时。

::: details 自测｜假设每轮启动 5 μs，多发的 8 MiB 要花 30 μs，哪种更快？
少四轮省 20 μs，多发数据花 30 μs，因此单环快 10 μs。若实测相反，先核对两种算法的有效带宽和链路映射，再看规约与传输能否重叠。

**回看正文**　[03-1 递归倍增](03-tree-rd-and-algorithm-selection.md#_03-1-recursive-doubling-距离翻倍的会师) · [03-2 Tree](03-tree-rd-and-algorithm-selection.md#_03-2-tree-上行归约、下行广播) · [03-3 选型地图](03-tree-rd-and-algorithm-selection.md#_03-3-选型地图-大小消息的分界线) · [03-4 工程视角](03-tree-rd-and-algorithm-selection.md#_03-4-工程视角-selector-与代价模型) · [本章总结](03-tree-rd-and-algorithm-selection.md#本章总结)
:::

## 4 · 三种原语｜同样四个数，怎样分给两张卡 {#第-4-章-allgather、reducescatter-与-alltoall}

令 Rank 0 输入 `[1, 2]`，Rank 1 输入 `[10, 20]`。每行都从这两份原始输入重新开始。

| 原语 | Rank 0 输出 | Rank 1 输出 |
| --- | --- | --- |
| AllGather | `[1, 2, 10, 20]` | `[1, 2, 10, 20]` |
| ReduceScatter（SUM） | `[11]` | `[22]` |
| AlltoAll | `[1, 10]` | `[2, 20]` |

看数字 10 去了哪里。AllGather 让两卡都保留它。ReduceScatter 把它和 1 加成 11。AlltoAll 按目的地分发，每份输入的第一项给 Rank 0，第二项给 Rank 1。

在 MoE 里，路由器决定每个 Token 去哪个专家。若不同目的地的数量不等，可以按实际数量交换或填充到统一大小。最忙的目的地可能让其他卡等待。

::: details 自测｜把表中 ReduceScatter 的输出再做一次 AllGather，得到什么？
两张卡都得到 `[11, 22]`，与直接做求和 AllReduce 的目标一致。第二步要拼接已经求好和的分片，不能把它们再加一遍。

**回看正文**　[04-1 AllGather](04-gather-scatter-alltoall.md#_04-1-allgather-从分片到完整) · [04-2 ReduceScatter](04-gather-scatter-alltoall.md#_04-2-reducescatter-规约后分着拿) · [04-3 AlltoAll](04-gather-scatter-alltoall.md#_04-3-alltoall-定向重分发) · [04-4 MoE 失衡](04-gather-scatter-alltoall.md#_04-4-moe-的-alltoall-为什么难) · [本章总结](04-gather-scatter-alltoall.md#本章总结)
:::

## 5 · 拓扑与重叠｜通信 1.1 ms，更新只等 0.2 ms {#第-5-章-拓扑、分层通信与通信计算重叠}

先检查数据走哪条链路。假设两台机器分别有 Rank 0、1 和 Rank 2、3。环 `0 → 1 → 2 → 3 → 0` 有两条跨机边，换成 `0 → 2 → 1 → 3 → 0` 则四条边都跨机。若共用网卡，物理带宽没变，每条边能分到的带宽可能下降。分层算法可以先在机内合并，再跨机交换，最后在机内分发。

再看通信发生在什么时候。假设反向计算在 2.9 ms 结束，更新只等它和这一桶梯度，通信耗时固定为 1.1 ms。

| 场景 | 通信开始 | 通信结束 | 计算结束后还等多久 |
| --- | ---: | ---: | ---: |
| 早启动 | 2.0 ms | 3.1 ms | 0.2 ms |
| 晚启动 | 2.6 ms | 3.7 ms | 0.8 ms |

**等待时间 = max(0, 通信结束时刻 − 其他依赖就绪时刻)**。晚启动让更新推迟了 0.6 ms。开头的 0.2 ms 只计入没被覆盖的部分。用 24 MiB 除以 0.2 ms 会高估传输速率。

::: details 自测｜用 24 MiB 除以 1.1 ms，就能得到物理链路的峰值带宽吗？
得到的是这次操作按每卡发送量折算的平均速率，约 21.3 GiB/s。它还包含启动、规约和等待的影响。要判断链路是否跑满，需要核对实际算法、通道、拓扑和端口计数器。

**回看正文**　[05-1 拓扑地图](05-topology-hierarchy-and-overlap.md#_05-1-拓扑-通信的物理地图) · [05-2 分层算法](05-topology-hierarchy-and-overlap.md#_05-2-分层算法-先内后外) · [05-3 Chunk/Channel](05-topology-hierarchy-and-overlap.md#_05-3-chunk-与-channel-拆小、铺满) · [05-4 重叠实践](05-topology-hierarchy-and-overlap.md#_05-4-通信计算重叠-从公式到实践) · [本章总结](05-topology-hierarchy-and-overlap.md#本章总结)
:::

**回到并行策略**　从[第 4 章 · Rank 与通信组](../ai-basics/parallelism/00-quickstart.md#第-4-章-分布式基础-rank、通信域与拓扑)继续，看看哪几张卡在同步，谁决定这桶梯度最早能发出去的时间。
