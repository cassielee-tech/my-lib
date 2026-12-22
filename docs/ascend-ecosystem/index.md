# 昇腾生态

> 返回：[首页](../index.md)

昇腾生态把通用的模型、执行与集合通信知识落到昇腾平台上：芯片架构、CANN 软件栈、Runtime 执行模型，以及 PyTorch 到 HCCL 的调用链。

| 模块 | 回答的问题 | 入口 |
| --- | --- | --- |
| 产品全景 | 现在有哪些昇腾处理器、加速卡、服务器和超节点？各自算什么、放多少、怎么连？ | [进入](ascend-product-overview.md) |
| 组网心智模型 | 卡、服务器、超节点、轨怎么套？HCCS、灵衢、RoCE 是什么线？Mesh、Clos、Np、对称、GCD 怎么读？ | [进入](ascend-network-mental-model.md) |
| 昇腾平台 | NPU/达芬奇架构是什么？CANN 软件栈怎样分层？Runtime 与 HCCL 怎样被框架调用？ | [进入](platform/) |

**相关模块**：

- [集合通信](/collective-comm/)：进入昇腾平台前的算法与代价模型准备；
- [HCCL & HCOMM](/HCCL-HCOMM/)：平台之下的双仓源码课程与 HCCL 参考手册。

**建议顺序**：先完成 [集合通信](/collective-comm/) 的 5 章，再读昇腾平台的 0-2 章，最后进入 [HCCL 与 HCOMM 源码学习](/HCCL-HCOMM/source-study/)。
