# 昇腾生态

> 返回：[首页](../index.md)

昇腾生态把通用的模型、执行与集合通信知识落到昇腾平台上：芯片架构、CANN 软件栈、Runtime 执行模型，以及 PyTorch 到 HCCL 的调用链。专栏分“课程”与“参考资料”两层——课程按顺序学，参考资料按需查。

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
| 组网心智模型 | 卡、服务器、超节点、轨怎么套？HCCS、灵衢、RoCE 是什么线？Mesh、Clos、Np、对称、GCD 怎么读？ | [进入](ascend-network-mental-model.md) |
| CANN Learning Hub | CANN 组件与 CUDA 生态如何对照？ | [进入](platform/cann-learning-hub.md) |

**相关模块**：

- [集合通信](/collective-comm/)：进入昇腾平台前的算法与代价模型准备；
- [HCCL & HCOMM](/HCCL-HCOMM/)：平台之下的双仓源码课程与 HCCL 参考手册。

**建议顺序**：先完成 [集合通信](/collective-comm/) 的 5 章，再读昇腾平台的 0、1、2 章，最后进入 [HCCL 与 HCOMM 源码学习](/HCCL-HCOMM/source-study/)。产品全景与组网心智模型不要求按顺序通读——组网心智模型建议在集合通信第 5 章或源码单元 2 之前查阅。

---

[← 返回《集合通信》](/collective-comm/) · [进入《昇腾平台》 →](platform/) · [进入 HCCL & HCOMM →](/HCCL-HCOMM/) · [学习路线 →](/learning-path)
