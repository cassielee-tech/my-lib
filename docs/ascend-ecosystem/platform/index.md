# 昇腾平台

> 返回：[昇腾生态](../index.md) · [首页](../../index.md)

**模块目标**：把通用知识落到昇腾平台与 HCCL 源码上——平台机制、调用链追踪、算法实现三步走。平台地基从芯片架构到软件栈、Runtime 执行模型，再到框架调用链。

## 章节（第 0、1、2 章）

| 章 | 主题 | 学完能够回答的问题 | 状态 |
| ---: | --- | --- | --- |
| 0 | [认识昇腾与 CANN](00-intro-to-ascend-and-cann.md) | NPU/达芬奇架构、CANN 软件栈、版本与环境链？ | ✅ |
| 1 | [Runtime 与任务执行](01-runtime-and-task-execution.md) | Host/Device 分工、内存搬运、Stream/Event、aclnn 两段式与双时间线？ | ✅ |
| 2 | [从 PyTorch 走向 HCCL](02-from-pytorch-to-hccl.md) | torch_npu 三件注册、ProcessGroup 门面、Stream 缝合与 AllReduce 六站旅程？ | ✅ 平台收官 |

工具与参考：

- [昇腾产品全景](../ascend-product-overview.md)：处理器、加速卡、服务器、超节点与开发套件的官方规格总表；
- [昇腾组网心智模型](../ascend-network-mental-model.md)：卡、服务器、超节点、轨与 L0-L3 网络层的心智模型，读源码拓扑前的参考；
- [CANN Learning Hub 笔记](cann-learning-hub.md)：CANN 组件与 CUDA 生态对照表；
- [CANN 常用命令速查](/tools/cann-commands.md)：环境、版本、NPU 状态、日志、Profiling 与分布式排障。

**验收**：能画出从 PyTorch 的 `torch.distributed` 到 HCCL 引擎的完整调用链；能解释 Host/Device 分工、Stream/Event 同步与 aclnn 两段式；能说出 NPU ID、Chip ID 与逻辑 ID 的映射关系。

::: warning 版本提醒
CANN 的组件、接口和源码结构会随版本变化。学概念可用最新资料；运行代码和读源码，必须以工作环境中的 **驱动、固件、CANN 与框架插件版本** 为准。
:::

---

[← 上一阶段 · 并行策略](/ai-basics/parallelism/09-zero-fsdp-and-hybrid-parallel.md) · [进入 HCCL & HCOMM 源码学习 →](/HCCL-HCOMM/source-study/)
