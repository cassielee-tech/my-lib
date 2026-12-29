# 集合通信

> 返回：[AI基础学习](../ai-basics/) · [首页](../index.md)

四张卡同步一桶 16 MiB 的梯度。先写出每张卡应该得到什么，再把数据切成块，跟踪每一轮收发。最后把算法放回真实链路和计算时间线，找出训练仍在等待的部分。

[查看集合通信速通版](00-quickstart.md) · 从[第 1 章](01-collective-semantics-and-cost-model.md)开始。也可以打开[集合通信原语实验室](../public/tools/collective-primitives-lab.html)，选 4 个 Rank，逐步查看每一轮的读写。

![模型计算与分布式通信在 CANN 中的概念路径](../public/images/cann/cann-learning-map.svg)

## 章节 {#章节-第-1-5-章-岗位核心}

| 章 | 主题 | 从这个问题入手 | 路线 |
| ---: | --- | --- | --- |
| 1 | [Collective 语义与代价模型](01-collective-semantics-and-cost-model.md) | 同样四份输入，谁需要拿到结果？ | 主线 |
| 2 | [Ring AllReduce 完整推导](02-ring-allreduce-derivation.md) | 输入只有 16 MiB，为什么每卡要发 24 MiB？ | 主线 |
| 3 | [Tree、Recursive Doubling 与算法选择](03-tree-rd-and-algorithm-selection.md) | 轮次少的算法一定更快吗？ | 主线 |
| 4 | [AllGather、ReduceScatter 与 AlltoAll](04-gather-scatter-alltoall.md) | 拼接、求和、重排分别用哪个原语？ | 主线 |
| 5 | [拓扑、分层通信与通信计算重叠](05-topology-hierarchy-and-overlap.md) | 带宽没变，为什么训练仍会变慢？ | 主线 |

**对照实现**　手推一次四卡 Ring，核对六轮收发，再看 [HCCL 的算法选择](/HCCL-HCOMM/source-study/05-algorithms-and-selector.md)。固定消息大小，更换通信组和拓扑，想一想哪条链路可能改变选型。

---

**主线下一步** · 回到 [并行策略第 4 章](../ai-basics/parallelism/04-distributed-basics.md)，把算法放进 DP、TP、PP、CP 和 ZeRO/FSDP 的时间线。熟悉并行分组的读者可直接去 [昇腾平台](../ascend-ecosystem/platform/)。

[查看完整学习路线 →](/learning-path) · [返回首页 →](../index.md)
