# 模型全景

> 返回：[AI基础学习](../index.md) · [首页](../../index.md)

从一条文本出发，跟踪它怎样变成 Token、经过 Attention 和 MLP，再由损失反推到权重梯度。每经过一层，记下张量的形状和每一维的含义。

[查看模型全景速通版](00-quickstart.md) · [第 1 章](01-from-model-to-collective-comm.md) 到 [第 5 章](05-full-decoder-block.md) 是主线。位置编码和长上下文可单独查阅。

## 章节 {#章节-第-1-6-章}

| 章 | 主题 | 从这个问题入手 | 路线 |
| ---: | --- | --- | --- |
| 1 | [全景：从大模型到集合通信](01-from-model-to-collective-comm.md) | 四张卡为什么要同步梯度？ | 主线 |
| 2 | [张量、矩阵乘法、计算图与反向传播](02-tensors-computation-graph-and-backprop.md) | 梯度的形状由谁决定？ | 主线 |
| 3 | [Tokenization、Embedding 与语言模型目标](03-model-input.md) | 一个句子会产生几次预测？ | 主线 |
| 4 | [Self-Attention、QKV 与多头注意力](04-self-attention.md) | 一个位置能读到哪些信息？ | 主线 |
| 5 | [RMSNorm、SwiGLU 与完整 Decoder Block](05-full-decoder-block.md) | 一个 Block 里哪些维度会变？ | 主线 |
| 6 | [RoPE、位置编码与长上下文](06-rope-and-long-context.md) | 位置变了，形状为何没变？ | 选修 |

**串起来想**　一个权重的梯度由哪些样本共同决定？沿着[张量与反向传播](02-tensors-computation-graph-and-backprop.md)、[注意力](04-self-attention.md)和 [Decoder Block](05-full-decoder-block.md)画出数据流，标出跨卡切分后需要交换的部分。

## 参考资料

- [【闪客】一小时从函数到 Transformer](https://www.bilibili.com/video/BV1NCgVzoEG9/)
- [Hugging Face LLM Course](https://huggingface.co/learn/llm-course/chapter1/1)
- [PyTorch Tutorials](https://docs.pytorch.org/tutorials/)

---

[返回 AI基础学习](../index.md) · [进入《单卡执行系统》 →](../single-card/)
