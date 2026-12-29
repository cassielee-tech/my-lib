# HCCL & HCOMM

> 返回：[昇腾生态](../ascend-ecosystem/) · [首页](../index.md)

围绕 [hccl](https://gitcode.com/cann/hccl) 与 [hcomm](https://gitcode.com/cann/hcomm) 两个开源仓，把“读懂内置算子”和“写出扩展算子”放在同一条主线上。

| 模块 | 定位 | 入口 |
| --- | --- | --- |
| HCCL源码学习 | 12 个单元 + 总结，从双仓全景、底座、算子层到扩展实战，逐段精读源码 | [课程导学](source-study/) |
| HCCL 参考手册 | 80 篇、12 个知识域的检索层：算子、算法、组网、传输、引擎、排障与性能 | [进入手册](reference/) |
| AIE｜AI Engineering | 把 AI 放进 HCCL 开发流程：规格、设计、实现、独立检视与证据链 | [进入专栏](AIE/) |

**三者分工**：

- **源码学习**负责“从零建立心智模型”，按学习坡度组织，每单元有结论卡片、逐段拆解与自检；
- **参考手册**负责“查深查全”，按知识域组织，每篇保留事实基线（代码 commit / 文档路径），适合按需检索；
- **AIE**负责“用 AI 放大交付能力”，讨论 Agent 在规格、实现、检视、验证各环节的位置与边界，核心是流程与证据，不是提示词。

**建议顺序**：先完成 [集合通信](/collective-comm/) 的算法与代价模型，再读 [昇腾平台](/ascend-ecosystem/platform/) 的第 0、1、2 章；进入源码学习前，建议先浏览 [昇腾组网心智模型](/ascend-ecosystem/ascend-network-mental-model)，读单元 2/5 时会更顺。读源码时把 [参考手册](reference/) 当字典用。AIE 不要求先修，建议在第一次独立负责一个算子改动时再读。

真实需求的完整生命周期复盘见 [工作总结](/reviews/)——Issue → 定位 → 方案 → 验证 → 检视 → 合入。

---

[进入源码学习 →](source-study/) · [进入参考手册 →](reference/) · [进入 AIE →](AIE/) · [学习路线 →](/learning-path) · [返回首页 →](../index.md)
