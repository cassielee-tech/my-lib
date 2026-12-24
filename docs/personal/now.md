---
title: Now · 我在做什么
---

# Now · 我在做什么

> 更新于 2026 年 12 月。这个页面是我的"门面"——记录当前聚焦的事，方便朋友和未来的自己对上频道。目标每季度更新一次。

## 🎯 职业主线

- **目标岗位**：CANN 的 HCCL 集合通信算子开发；
- **当前阶段**：四分类课程主线（AI基础 → 集合通信 → 昇腾生态 → HCCL & HCOMM）已完成，实战复盘持续产出——26RP4 两个需求的全链路交付物、问题修复 4 篇、专题研讨与方法论沉淀；26RP4/03（AllToAllVC 图模式 / 对称内存 / AICPU Task Cache）预调研进行中；
- **近期聚焦**：把对称内存（零拷贝）一条线打穿——costmodel 适配验证、15P/16P 真机复现、收尾混协议死锁定位；
- **近期产出**：
  - [UBOE/UB_RTP 建链端口注入：从 Issue 到合入](/reviews/02-issue-fixes/01-uboe-ub-rtp-port-injection-in-practice.md)
  - [Reduce 64bit/特殊规约分级算法](/reviews/01-requirements/26RP4/01-reduce-64bit-grading/)
  - [AllGatherV/Reduce 零拷贝（对称内存）：从门禁到数据面](/reviews/01-requirements/26RP4/02-allgatherv-reduce-zero-copy/)
  - [AICPU 对称内存 costmodel 适配：savedB 与零拷贝验证](</reviews/02-issue-fixes/03-aicpu-symmetric-memory-costmodel/aicpu-symmetric-memory-costmodel-analysis.md>)
  - [从 Reduce 讲起：一次「root 单独切读」把 8 卡环读死了](/reviews/02-issue-fixes/04-reduce-symmetric-memory-zero-copy-protocol-mismatch.md)
  - [AIE｜AI Engineering 专栏](/HCCL-HCOMM/AIE/) · [昇腾组网心智模型](/ascend-ecosystem/ascend-network-mental-model.md)
- **方法论与研讨**：[qrun 真机实验方法论](/reviews/00-templates/qrun-on-device-experiment-methodology.md) · [AllGather Selector 研究合集](/reviews/03-research-notes/allgather-selector-strategy/) · [A5 AllGather 算子流程](/reviews/03-research-notes/allgather-selector-strategy/a5-operator-flow-ownership-and-call-path.md)

## 📚 在读

- 读书笔记集中在[个人杂谈](./)——方法论与心力类书籍为主，每本都配"工作中怎么用"的落点。

## 🛠️ 在用

- **工具链**：Obsidian 管理源笔记 + VitePress 发布这个站点；AI 侧重度使用 Claude Code / opencode；
- **速查习惯**：用得顺手的命令和快捷键当天进[工具与效率](/tools/)，不靠记忆靠检索。

## 这个站点

- 内容地图见[首页](/)，完整学习顺序见[学习路线](/learning-path.md)；
- 想聊集合通信 / 昇腾 / 知识管理，欢迎在 [GitHub](https://github.com/cassielee-tech) 找我。
