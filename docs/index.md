---
layout: home

hero:
  name: "Cassie’s Stack"
  tagline: "AI Infra·昇腾·集合通信领域的系统学习文档"
  actions:
    - theme: brand
      text: 开始第一课
      link: /ai-basics/model-overview/01-from-model-to-collective-comm.md
    - theme: alt
      text: 直达 HCCL & HCOMM
      link: /HCCL-HCOMM/source-study/
    - theme: alt
      text: 学习路线
      link: /learning-path
    - theme: alt
      text: Now · 近期动态
      link: /personal/now


features:
  - icon: 🧠
    title: AI基础
    details: 模型全景、单卡执行系统、训练与推理系统、并行策略——从"模型在算什么"到"并行为什么产生通信"。
    link: /ai-basics/
    linkText: 进入分类
  - icon: 📡
    title: 集合通信
    details: 六大原语、Ring/Tree 推导、α-β-γ 代价模型、拓扑分层与通信计算重叠，岗位核心理论。
    link: /collective-comm/
    linkText: 进入专栏
  - icon: ⚙️
    title: 昇腾生态
    details: NPU/达芬奇架构、CANN 软件栈、Runtime 执行模型，以及 PyTorch 到 HCCL 的调用链。
    link: /ascend-ecosystem/
    linkText: 进入分类
  - icon: 📚
    title: HCCL & HCOMM
    details: 双仓源码 12 单元精读 + 80 篇 HCCL 参考手册 + AIE 专栏；从读懂内置算子，到写出自定义通信算子，再到用 AI 放大开发流程。
    link: /HCCL-HCOMM/
    linkText: 进入分类
  - icon: 🧪
    title: 实战复盘
    details: 真实需求从 Issue 到合入的完整复盘——问题定位、方案演进、分层验证与检视闭环。
    link: /reviews/
    linkText: 进入专栏
  - icon: 🛠️
    title: 工具与效率
    details: 开发工具、系统快捷键与日常效率工作流。
    link: /tools/
    linkText: 查看目录
  - icon: ✍️
    title: 个人杂谈
    details: 学习复盘、生活观察、AI Agent 观察与实践，以及一些不设边界的思考。
    link: /personal/
    linkText: 查看目录
---


::: tip 一句话说清集合通信
集合通信是让多张卡/多个节点按统一语义交换与归约数据的通信原语，用来支撑并行训练与推理中的梯度同步、参数聚合、Token 分发等跨卡协作；目标是让通信不成为算力扩展的瓶颈，把多张卡连成一台高效的“虚拟大机器”。
:::

## 这个博客有什么：四类内容

| 内容类型 | 回答的问题 | 怎么用 | 入口 |
| --- | --- | --- | --- |
| **课程** | 从零建立心智模型 | 按顺序学，每章有类比与直觉铺垫 | 顶栏 AI基础 / 集合通信 / 昇腾生态 / HCCL & HCOMM |
| **参考手册** | "这个算子/错误码/组网/产品怎么查" | 按需检索，80 篇 HCCL 知识库 + 昇腾产品/组网参考 | HCCL & HCOMM → 参考手册；昇腾生态 → 产品全景 / 组网心智模型 |
| **实战复盘** | 真实需求怎么从 Issue 走到合入 | 读方法论与踩坑记录，复盘文旁就是全套需求交付物 | 顶栏「实战复盘」 |
| **杂项** | 工具速查、个人思考 | 随手翻 | 工具与效率 / 个人杂谈 |

课程教"理解"，手册管"检索"，复盘看"案例"——三类内容互相链接：课程核心章节末尾的「深度参考」指向手册，手册每篇开头的「前置阅读」指回课程。另设 [AIE 方法专栏](/HCCL-HCOMM/AIE/)，讨论 AI 在 HCCL 开发流程中的位置与证据链。

## 专栏总览

> 目标岗位：**CANN 的 HCCL 集合通信算子开发**。学习路径按四个分类组织：先用 AI基础 建立模型与系统直觉，再进入集合通信掌握算法与代价模型，然后落到昇腾平台，最后在 HCCL & HCOMM 读源码、查手册，用实战复盘闭环。

| 分类 | 模块 | 结构 | 直达第一课 |
| --- | --- | --- | --- |
| [AI基础](ai-basics/index.md) | 模型全景 | 第 1-6 章 | [第 1 章｜从模型到集合通信](ai-basics/model-overview/01-from-model-to-collective-comm.md) |
| AI基础 | 单卡执行系统 | 第 1-8 章 + 专题 | [第 1 章｜全景与性能分析](ai-basics/single-card/01-overview-and-performance-analysis.md) |
| AI基础 | 训练与推理系统 | 第 1-6 章 | [第 1 章｜训练循环](ai-basics/training-inference/01-training-loop.md) |
| AI基础 | 并行策略 | 第 1-9 章 | [第 1 章｜MoE 与 Expert Parallel](ai-basics/parallelism/01-moe-expert-parallel.md) |
| [集合通信](collective-comm/index.md) | 集合通信 | 第 1-5 章，岗位核心 | [第 1 章｜Collective 语义与代价模型](collective-comm/01-collective-semantics-and-cost-model.md) |
| [昇腾生态](ascend-ecosystem/index.md) | 昇腾平台 | 第 0、1、2 章 | [第 0 章｜认识昇腾与 CANN](ascend-ecosystem/platform/00-intro-to-ascend-and-cann.md) |
| 昇腾生态 | 产品全景（参考） | 2026-12 · 22 个产品/套件 | [进入](ascend-ecosystem/ascend-product-overview.md) |
| 昇腾生态 | 组网心智模型（参考） | 一张图 + 五个维度 | [进入](ascend-ecosystem/ascend-network-mental-model.md) |
| [HCCL & HCOMM](HCCL-HCOMM/index.md) | HCCL 与 HCOMM 源码学习 | 12 单元 + 总结 | [课程导学](HCCL-HCOMM/source-study/index.md) |
| HCCL & HCOMM | HCCL 参考手册 | 80 篇、12 个知识域 | [手册导读](HCCL-HCOMM/reference/index.md) |
| HCCL & HCOMM | AIE｜AI Engineering | 方法 + 流程 + 证据链 | [专栏导览](HCCL-HCOMM/AIE/index.md) |
| [实战复盘](reviews/index.md) | 四子专栏 | 模板与方法论 + 需求迭代 + 问题修复 + 研讨笔记 | [UBOE/UB_RTP 建链端口注入](reviews/02-issue-fixes/01-uboe-ub-rtp-port-injection-in-practice.md) |

## 学习路线

完整阶段、前置关系、按背景选起点与里程碑验收见 **[学习路线](learning-path.md)**。

```text
AI基础
  模型全景 → 单卡执行系统 → 训练与推理系统 → 并行策略（第 1-3 章）
    ↓
集合通信
  Collective 语义 → Ring/Tree 算法 → 拓扑、分层与重叠
    ↓
并行策略（第 4-9 章：分布式基础 → DP/TP/PP/CP → ZeRO/FSDP）
    ↓
昇腾生态
  昇腾平台机制 → Runtime 执行模型 → PyTorch 到 HCCL
    ↓
HCCL & HCOMM
  源码学习（12 单元） ↔ 参考手册（按需检索）
  AIE（方法层：规格、检视与证据链）
    ↓
实战复盘
  真实需求从 Issue 到合入
```

三条问题贯穿全部课程：

1. **数据在哪里？** 当前张量位于 Host、HBM、片上存储还是其他 Rank？
2. **数据有多少？** Shape、数据类型和切分方式决定多少字节需要计算或搬运。
3. **谁在等待？** 计算、访存和通信之间是否存在严格依赖，能否流水或重叠？
