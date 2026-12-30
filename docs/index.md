---
layout: home

hero:
  name: "Cassie’s Stack"
  tagline: "AI Infra · CANN · HCCL · AIE · Eassys"
  actions:
    - theme: brand
      text: 学习路线与进度
      link: /learning-path
    - theme: alt
      text: 直达 HCCL 源码学习
      link: /HCCL-HCOMM/source-study/
    - theme: alt
      text: Now · 近期动态
      link: /personal/now

features:
  - icon: 🧠
    title: AI基础学习
    details: 从模型结构和单卡执行，读到训练与推理、并行策略和集合通信。
    link: /ai-basics/
    linkText: 查看专题与学习路线
  - icon: ⚙️
    title: 昇腾生态
    details: 了解昇腾平台、产品和组网，沿着一次 AllReduce 读懂 HCCL 与 HCOMM 源码。
    link: /ascend-ecosystem/
    linkText: 查看平台与源码
  - icon: 📚
    title: 工作总结
    details: 回顾需求迭代、问题修复和技术研讨，记录从定位问题到验证方案的过程。
    link: /reviews/
    linkText: 阅读工作总结
  - icon: 🛠️
    title: 工具与效率
    details: 演示集合通信原语，查看昇腾组网，估算 AllGather 选路代价，随手查找命令和快捷键。
    link: /tools/
    linkText: 打开工具目录
---

## 从一次梯度同步开始

四张卡从相同的模型出发，各自处理一批样本。第一步反向传播结束，四张卡算出的梯度就不同了。要让模型继续保持一致，各卡需要拿到同一份平均梯度。**谁来求和？每张卡要发多少数据？更新参数前要等多久？**

这就是集合通信的一种用途。主线课程沿着这三个问题，从一个张量的形状和大小，讲到 HCCL 怎样选算法、调度通信，最后用一份时间线定位训练变慢的原因。

| 你现在想做什么 | 从这里开始 |
| --- | --- |
| 第一次学 AI Infra，想知道训练为什么需要通信 | [模型全景 · 从大模型到集合通信](ai-basics/model-overview/01-from-model-to-collective-comm.md) |
| 已经会训练，想手推四卡的六轮收发 | [集合通信 · Ring AllReduce](collective-comm/02-ring-allreduce-derivation.md) · [交互实验室](./public/tools/collective-primitives-lab.html#allreduce) |
| 正在读 HCCL，想追踪一次真实调用 | [昇腾平台 · 从 PyTorch 到 HCCL](ascend-ecosystem/platform/02-from-pytorch-to-hccl.md) · [五个源码单元](learning-path.md#source) |
| 想先检验自己能否定位性能问题 | [结课实战 · 四卡 AllReduce 为什么变慢了？](reviews/allreduce-workshop.md) |

**[打开九阶段学习路线 →](learning-path.md#course)**　查看每一阶段的目标，勾选已读章节，或从上次未完成的地方继续。

## 按专题阅读

- **[AI基础学习](ai-basics/)** · [学习路线与进度](ai-basics/index.md#course) / [模型全景](ai-basics/model-overview/) / [单卡执行系统](ai-basics/single-card/) / [训练与推理系统](ai-basics/training-inference/) / [并行策略](ai-basics/parallelism/)
  - [集合通信](collective-comm/) · [原语与代价模型](collective-comm/01-collective-semantics-and-cost-model.md) / [算法选择](collective-comm/03-tree-rd-and-algorithm-selection.md) / [拓扑与重叠](collective-comm/05-topology-hierarchy-and-overlap.md)
- **[昇腾生态](ascend-ecosystem/)** · [昇腾平台](ascend-ecosystem/platform/) / [产品全景](ascend-ecosystem/ascend-product-overview.md) / [组网形态](HCCL-HCOMM/reference/topology/) / [组网心智模型](ascend-ecosystem/ascend-network-mental-model.md)
  - [HCCL & HCOMM](HCCL-HCOMM/) · [双仓源码课程](HCCL-HCOMM/source-study/) / [参考手册](HCCL-HCOMM/reference/) / [AI 辅助开发](HCCL-HCOMM/AIE/)
- **[工作总结](reviews/)** · [需求迭代](reviews/01-requirements/) / [问题修复](reviews/02-issue-fixes/) / [AllGather 算法选择研讨](reviews/03-research-notes/allgather-selector-strategy/)
- **[工具与效率](tools/)** · [集合通信原语实验室](./public/tools/collective-primitives-lab.html) / [昇腾组网实验室](./public/tools/ascend-network-lab.html) / [AllGather 选路代价计算器](./public/tools/allgather-cost-calculator.html)
- **[个人杂谈](personal/)** · [近期动态](personal/now.md)
