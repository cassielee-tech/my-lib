---
layout: home

hero:
  name: "Cassie’s Stack"
  tagline: "HCCL 算子开发主线 · 从四卡训练到通信源码与性能排查"
  actions:
    - theme: brand
      text: 学习路线与进度
      link: /learning-path
    - theme: alt
      text: 开始第一课
      link: /ai-basics/model-overview/01-from-model-to-collective-comm.md
    - theme: alt
      text: 直达 HCCL & HCOMM
      link: /HCCL-HCOMM/source-study/
    - theme: alt
      text: Now · 近期动态
      link: /personal/now

features:
  - icon: 🧠
    title: AI 基础
    details: 训练怎样产生梯度？沿着张量的形状、存储和切分找到通信需求。
    link: /ai-basics/
    linkText: 看模型与执行
  - icon: 📡
    title: 集合通信
    details: 四张卡怎样得到相同的结果？手推 Ring，算清每轮发送量和等待时间。
    link: /collective-comm/
    linkText: 推演通信算法
  - icon: ⚙️
    title: 昇腾平台
    details: 一次 PyTorch 调用怎样变成设备任务？跟踪计算流和通信流的依赖。
    link: /ascend-ecosystem/
    linkText: 追踪平台调用
  - icon: 📚
    title: HCCL & HCOMM
    details: 算法在哪里选，任务在哪里执行？读双仓源码，动手做算子和性能分析。
    link: /HCCL-HCOMM/
    linkText: 进入源码与实战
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

- **[AI 基础](ai-basics/)** · [模型全景](ai-basics/model-overview/) / [单卡执行](ai-basics/single-card/) / [训练与推理](ai-basics/training-inference/) / [并行策略](ai-basics/parallelism/)
- **[集合通信](collective-comm/)** · [原语与代价模型](collective-comm/01-collective-semantics-and-cost-model.md) / [算法选择](collective-comm/03-tree-rd-and-algorithm-selection.md) / [拓扑与重叠](collective-comm/05-topology-hierarchy-and-overlap.md)
- **[昇腾生态](ascend-ecosystem/)** · [昇腾平台](ascend-ecosystem/platform/) / [产品全景](ascend-ecosystem/ascend-product-overview.md) / [组网心智模型](ascend-ecosystem/ascend-network-mental-model.md)
- **[HCCL & HCOMM](HCCL-HCOMM/)** · [双仓源码课程](HCCL-HCOMM/source-study/) / [参考手册](HCCL-HCOMM/reference/) / [AI 辅助开发](HCCL-HCOMM/AIE/)
- **[实战复盘](reviews/)** · [需求迭代](reviews/01-requirements/) / [问题修复](reviews/02-issue-fixes/) / [AllGather 算法选择研讨](reviews/03-research-notes/allgather-selector-strategy/)

[工具与效率](tools/) · [个人杂谈](personal/) · [近期动态](personal/now.md)
