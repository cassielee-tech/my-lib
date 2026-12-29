# 昇腾生态

> 返回：[首页](../index.md)

从昇腾芯片架构、CANN 软件栈和 Runtime 执行模型入手，沿着一次 PyTorch 调用读到 HCCL 和 HCOMM 源码。查具体设备或网络时，可以直接看产品全景、组网形态和组网心智模型。

## 课程｜昇腾平台（第 0、1、2 章）

| 章 | 主题 | 学完能够回答的问题 |
| ---: | --- | --- |
| 0 | [认识昇腾与 CANN](platform/00-intro-to-ascend-and-cann.md) | NPU/达芬奇架构是什么？CANN 软件栈怎样分层？ |
| 1 | [Runtime 与任务执行](platform/01-runtime-and-task-execution.md) | Host/Device 怎样分工？Stream/Event 与 aclnn 两段式如何运转？ |
| 2 | [从 PyTorch 走向 HCCL](platform/02-from-pytorch-to-hccl.md) | `torch.distributed` 怎样一路走到 HCCL 引擎？ |

[进入课程导读 →](platform/)

## 参考资料

| 资料 | 回答的问题 | 入口 |
| --- | --- | --- |
| 产品全景 | 现在有哪些昇腾处理器、加速卡、服务器和超节点？各自算什么、放多少、怎么连？ | [进入](ascend-product-overview.md) |
| 组网形态 | 单机、RoCE 集群和 UB 超节点分别怎么连接？ | [查看组网](../HCCL-HCOMM/reference/topology/) · [组网实验室](../public/tools/ascend-network-lab.html) |
| 组网心智模型 | 卡、服务器、超节点、轨怎么套？HCCS、灵衢、RoCE 是什么线？Mesh、Clos、Np、对称、GCD 怎么读？ | [进入](ascend-network-mental-model.md) |
| CANN Learning Hub | CANN 组件与 CUDA 生态如何对照？ | [进入](platform/cann-learning-hub.md) |

## HCCL源码学习 {#hccl-与-hcomm-源码学习}

从[双仓概览](../HCCL-HCOMM/)了解 HCCL 和 HCOMM 的分工，再跟着一次 AllReduce 读代码。

- [双仓源码学习](../HCCL-HCOMM/source-study/) · 跟踪算子入口、算法选择与任务执行。
- [HCCL 参考手册](../HCCL-HCOMM/reference/) · 查算子、算法、通信引擎和排障方法。
- [AIE｜AI 辅助开发](../HCCL-HCOMM/AIE/) · 查看工程化调研和技能包使用指南。

**主线顺序** · 在 [集合通信](/collective-comm/) 之后，先用 [并行策略第 4～9 章](../ai-basics/parallelism/04-distributed-basics.md) 练习给 Rank 分组，再读昇腾平台第 0～2 章。能追踪一次 AllReduce 后，进入 [HCCL源码学习](/HCCL-HCOMM/source-study/)。产品全景和组网图留到需要时再查。

---

[← 上一阶段 · 并行策略](/ai-basics/parallelism/09-zero-fsdp-and-hybrid-parallel.md) · [进入《昇腾平台》 →](platform/) · [进入 HCCL & HCOMM →](/HCCL-HCOMM/) · [学习路线 →](/learning-path)
