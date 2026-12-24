# 学习路线｜从 AI 基础到 HCCL 源码

> 返回：[首页](index.md)

**目标岗位**：CANN 的 HCCL 集合通信算子开发。  
**三条主线问题**：数据在哪里？数据有多少？谁在等待？  
**内容分工**：课程负责“从零建立心智模型”，参考手册负责“查深查全”，实战复盘负责“看真实案例怎么走完”。

## 一张图看全站

```mermaid
flowchart TB
  subgraph AI["AI基础（按顺序）"]
    M["模型全景<br/>6 章"] --> S["单卡执行系统<br/>8 章 + 专题"]
    S --> T["训练与推理系统<br/>6 章"]
    T --> P1["并行策略 第 1-3 章<br/>模型视角速览"]
  end
  P1 --> C["集合通信<br/>5 章 · 岗位核心"]
  C --> P2["并行策略 第 4-9 章<br/>系统视角深化"]
  P2 --> A["昇腾生态｜昇腾平台<br/>第 0、1、2 章"]
  A --> H["HCCL & HCOMM 源码学习<br/>12 单元 + 总结"]
  H <--> R["HCCL 参考手册<br/>80 篇 · 按需检索"]
  H --> E["实战复盘<br/>需求迭代 / 问题修复 / 研讨笔记"]
  R --> E
  A -.按需查.-> AR["产品全景 · 组网心智模型"]
```

> 并行策略必须**分段读**：第 1-3 章在 AI基础 阶段读，读完集合通信再回来读第 4-9 章。第 4-9 章会反复用到 Ring/AG/RS、AlltoAll、拓扑与重叠。

## 阶段总表

| 阶段 | 课程 / 模块 | 章节 | 前置 | 学完能够 | 建议投入 |
| --- | --- | --- | --- | --- | --- |
| 1 | [模型全景](ai-basics/model-overview/) | 6 章 | 无 | 解释模型在算什么、并行从哪里来、为什么必然产生通信 | 约 1 周 |
| 2 | [单卡执行系统](ai-basics/single-card/) | 8 章 + 专题 | 模型全景 | 用执行模型、存储层次、Roofline 判断瓶颈，解释 Stream/Event | 约 1 周 |
| 3 | [训练与推理系统](ai-basics/training-inference/) | 6 章（主线 1-2） | 单卡执行系统 | 算清训练显存账本，说清梯度通信与推理 KV Cache | 约 1 周 |
| 4 | [并行策略](ai-basics/parallelism/) 第 1-3 章 | 3 章 | 模型全景、训练与推理 | 估算参数量/显存/FLOPs，理解 MoE、量化与长上下文 | 约 3 天 |
| 5 | [集合通信](collective-comm/) | 5 章 | AI基础 | 手推 Ring/Tree、算 α-β-γ 账本、解释拓扑分层与重叠 | 约 1 周 |
| 6 | [并行策略](ai-basics/parallelism/) 第 4-9 章 | 6 章 | 集合通信 | 为 DP/TP/PP/CP/EP 画张量分布、算通信量、选并行组合 | 约 1 周 |
| 7 | [昇腾生态｜昇腾平台](ascend-ecosystem/platform/) | 第 0、1、2 章 | 集合通信 | 画出 PyTorch → Runtime → HCCL 的完整调用链 | 约 3 天 |
| 8 | [HCCL & HCOMM 源码学习](HCCL-HCOMM/source-study/) | 12 单元 + 总结 | 集合通信、昇腾平台 | 走读内置算子调用链，按七步流程写出第一个自定义算子 | 约 2 周 |
| 9 | [实战复盘](reviews/) | 按需 | 源码学习 | 跟完一次真实需求从 Issue 到合入的全链路 | 持续 |

参考资料不占主线顺序：[昇腾产品全景](ascend-ecosystem/ascend-product-overview.md)、[昇腾组网心智模型](ascend-ecosystem/ascend-network-mental-model.md)、[HCCL 参考手册](HCCL-HCOMM/reference/)、[AIE](HCCL-HCOMM/AIE/) 按需查阅。

## 按背景选起点

- **完全零基础**：从阶段 1 开始，按上表顺序推进；每门课先看 ⚡ 速通版，再回补正文。
- **有分布式/训练经验**：模型全景只读第 1、2 章 → 单卡执行系统第 7 章 → 训练与推理系统第 1、2 章 → 直接进集合通信 → 并行策略第 4-9 章 → 昇腾平台 → 源码学习。
- **时间紧（1-2 天）**：每门课的 ⚡ 速通版 → [集合通信速通](collective-comm/00-quickstart.md) → 源码学习最小闭环 `单元 0 → 1 → 6 → 5 → 7`。
- **只想查资料**：直接进 [参考手册](HCCL-HCOMM/reference/) 或 [实战复盘](reviews/)。

## 三类内容怎么配合

| 内容类型 | 回答的问题 | 入口 |
| --- | --- | --- |
| **课程** | 从零建立心智模型 | AI基础 · 集合通信 · 昇腾生态 · HCCL & HCOMM |
| **参考手册** | 这个算子/错误码/组网/产品怎么查 | [HCCL 参考手册](HCCL-HCOMM/reference/) · [昇腾产品全景](ascend-ecosystem/ascend-product-overview.md) · [组网心智模型](ascend-ecosystem/ascend-network-mental-model.md) |
| **实战复盘** | 真实需求怎么从 Issue 走到合入 | [实战复盘](reviews/) |
| **方法专栏** | 用 AI 放大交付能力 | [AIE](HCCL-HCOMM/AIE/) |

课程核心章节末尾的「深度参考」指向手册，手册每篇开头的「前置阅读」指回课程；复盘里的案例又反向引用课程与手册。

## 里程碑验收

- [ ] **阶段 1-3 完成**：能画“模型代码 → 框架 → HCCL → 硬件”分层图，算清 7.5B 模型的训练显存账本；
- [ ] **阶段 4-6 完成**：能手推 4~8 rank 的 Ring AllReduce，并用 α-β-γ 模型比较算法分界点；
- [ ] **阶段 7 完成**：能画出从 `torch.distributed` 到 HCCL 引擎的完整调用链；
- [ ] **阶段 8 完成**：能走读 AllReduce 调用链，并说清自定义算子七步流程；
- [ ] **阶段 9 完成**：能复述一次真实需求从 Issue 到合入的完整链路。

---

[进入《模型全景》 →](ai-basics/model-overview/) · [直接进入《集合通信》 →](collective-comm/) · [返回首页 →](index.md)
