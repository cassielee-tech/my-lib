# 集合通信

> 返回：[首页](../index.md)

**专栏定位**：从 Collective 语义进入算法、代价模型与工程优化——手推算法、算清账本、看懂选型，是读 HCCL 源码前的全部理论准备。目标岗位是 CANN 的 HCCL 集合通信算子开发。

**时间紧？** 先看 [⚡ 集合通信速通](00-quickstart.md)：5 章各压成约 5 分钟的主干。

![模型计算与分布式通信在 CANN 中的概念路径](../public/images/cann/cann-learning-map.svg)

## 章节（第 1-5 章，岗位核心）

| 章 | 主题 | 学完能够回答的问题 | 状态 |
| ---: | --- | --- | --- |
| 1 | [Collective 语义与代价模型](01-collective-semantics-and-cost-model.md) | 六大原语的输入输出是什么？α-β-γ 账本怎么算？ | ✅ |
| 2 | [Ring AllReduce 完整推导](02-ring-allreduce-derivation.md) | Ring 为什么等于 RS 加 AG？每轮发送哪一块数据？ | ✅ |
| 3 | [Tree、Recursive Doubling 与算法选择](03-tree-rd-and-algorithm-selection.md) | 小消息和大消息为什么选不同算法？分界线在哪？ | ✅ |
| 4 | [AllGather、ReduceScatter 与 AlltoAll](04-gather-scatter-alltoall.md) | 数据布局怎样变化？MoE AlltoAll 为什么容易失衡？ | ✅ |
| 5 | [拓扑、分层通信与通信计算重叠](05-topology-hierarchy-and-overlap.md) | 机内和机间链路怎样组合？Chunk、Channel、重叠各解决什么？ | ✅ |

- 学习顺序即章号顺序：语义账本（1）→ 算法（2/3）→ 原语场景（4）→ 拓扑与兑现（5）；
- **第 2 章务必手推**：4 rank 的 RS+AG 两阶段模拟是本篇的验收硬指标；
- 每读一章，对照 [HCCL 源码 5（算法与 selector）](/HCCL-HCOMM/source-study/05-algorithms-and-selector.md) 的实现视角看一遍——理论/实现双轨并进。

**验收**：手工模拟 4~8 个 rank 的 Ring AllReduce（每轮谁发哪块）；用 α-β-γ 模型按消息大小与 rank 数比较算法，算出分界点；解释机内/机间分层通信为什么快；说出 chunk/channel/重叠各自解决什么、代价是什么。

---

**下一步**：把通用算法落到平台上——进入 [昇腾生态｜昇腾平台](/ascend-ecosystem/platform/)，或直接进入 [HCCL & HCOMM](/HCCL-HCOMM/) 读源码与查手册。

[查看完整学习路线 →](/learning-path) · [返回首页 →](../index.md)
