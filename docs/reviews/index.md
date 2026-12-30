# 工作总结

> 返回：[首页](../index.md)

**专栏目标**：把课程里的概念、源码与真实需求对上——每篇复盘一个真实需求或 Issue/PR，讲清"问题怎么暴露、根因怎么定位、方案怎么演进、验证怎么做、检视怎么闭环"，沉淀可复用的工程方法。

专栏分五个子栏目，分别是**模板与方法论**（怎么写文档、怎么做实验）、**需求迭代**（立项需求的全链路交付物）、**问题修复**（Issue 驱动的修复实战）、**研讨笔记**（专题研讨的过程记录）和[**个人探索**](04-personal-explorations/index.md)（学习和工作中遇到的问题与推演）。

## 先练一次性能排查

[四卡 AllReduce 为什么变慢了？](allreduce-workshop.md) 是主线课程的结课练习。根据两组模拟时间线，区分通信本身变慢和通信启动较晚，再参照真实建链问题设计对照实验。下方各专栏收录实际项目材料。

## 模板与方法论

| 材料 | 说明 |
| --- | --- |
| [复盘写作模板](00-templates/review-writing-template.md) | 复盘手记骨架与完稿自检清单——写新的一篇从这里开始 |
| [SRS/SD 文档模板](00-templates/01-srs-sd-template.md) | 需求/设计文档模板（评审 / STC / 代码评审 / 用例模板 xlsx 同目录） |
| [需求实验方法论参考](00-templates/requirement-experiment-methodology.md) | 远程仿真实验全链路经验（环境 / 工具 / 观测先行 / 实验设计 / 踩坑） |
| [实验用例设计与脚本写法经验参考](00-templates/experiment-case-and-script-guide.md) | UT / ST / 真机三层用例设计与脚本写法经验 |
| [qrun 真机实验方法论](00-templates/qrun-on-device-experiment-methodology.md) | qrun 真机调度平台：环境勘察、单机 8P / 双机 16P、签名、脚本范式与踩坑 |

## 需求迭代

按迭代组织的需求交付物。复盘是"讲给同行听的故事"，交付物是"当时的原始工程记录"——同一个需求的两面，同居一个目录：复盘文（`index.md`）旁边就是它的前置知识、SE 设计、SRS/SD 全文、STC 用例台账与评审记录。迭代说明与需求总览见 [需求迭代总览](01-requirements/index.md)。

### 26RP4/01｜Reduce-64bit 与特殊规约分级算法（[复盘文](01-requirements/26RP4/01-reduce-64bit-grading/index.md)）

需求 AR20260930049502（hccl 仓 `feature/reduce-64bit-prod-2level-hier`，PR #3755 已合入）。读完带走：Reduce 语义与 RS+AG 分级账本、selector/attrs/cost 选路链、64bit/PROD 执行分流 + 死锁排除法、计价同口径教训。

交付物（同目录）：[02-前置知识](01-requirements/26RP4/01-reduce-64bit-grading/02-prerequisites.md) · [03-SE设计](01-requirements/26RP4/01-reduce-64bit-grading/03-se-design.md) · [04-SRS_SD](01-requirements/26RP4/01-reduce-64bit-grading/04-SRS_SD.md) · [08-问题对齐](01-requirements/26RP4/01-reduce-64bit-grading/08-issue-alignment-dpu-reduce-non-root-output-buffer.md) · [09-经验总结](01-requirements/26RP4/01-reduce-64bit-grading/09-lessons-learned.md) · [脚本说明](01-requirements/26RP4/01-reduce-64bit-grading/scripts/README.md)，另有 STC / SRS_SD 评审 / PR3755 代码评审三份 xlsx 台账与 `scripts/` 一键脚本。

### 26RP4/02｜AllGatherV 与 Reduce 零拷贝模式（[复盘文](01-requirements/26RP4/02-allgatherv-reduce-zero-copy/index.md)）

需求 AR20261029516478（hccl 仓 `feature/zero-copy-agv-reduce`）。读完带走：对称内存窗口与注册契约、五步接入链路与四层门禁、数据面四环节可替换性判定 + 三则排障、六条工程教训。

交付物（同目录）：[01-预调研](01-requirements/26RP4/02-allgatherv-reduce-zero-copy/01-preliminary-research.md) · [02-前置知识](01-requirements/26RP4/02-allgatherv-reduce-zero-copy/02-prerequisites.md) · [03-SE设计](01-requirements/26RP4/02-allgatherv-reduce-zero-copy/03-se-design.md) · [04-SRS_SD](01-requirements/26RP4/02-allgatherv-reduce-zero-copy/04-SRS_SD.md) · [09-经验总结](01-requirements/26RP4/02-allgatherv-reduce-zero-copy/09-lessons-learned.md)，另有评审/代码评审 xlsx 台账与 [脚本说明](01-requirements/26RP4/02-allgatherv-reduce-zero-copy/scripts/README.md)（`run_agv_reduce_npu_test.sh` 真机一键脚本等）。

实验报告：[AGV + AIV 对称内存真机复现（12-07）](01-requirements/26RP4/02-allgatherv-reduce-zero-copy/reports/exp-report-agv-aiv-on-device-repro_20261207.md) · [Reduce 15P 对称内存真机复现（12-07）](01-requirements/26RP4/02-allgatherv-reduce-zero-copy/reports/exp-report-reduce-symmetric-memory-15p-on-device-repro_20261207.md) · [Reduce 16P root=7 对称内存复现（12-07）](01-requirements/26RP4/02-allgatherv-reduce-zero-copy/reports/exp-report-reduce16p-root7-symmetric-memory-repro_20261207.md) · [Reduce 16P root=7 enable 日志验证（12-09）](01-requirements/26RP4/02-allgatherv-reduce-zero-copy/reports/exp-report-reduce16p-root7-enable-log-verify_20261209.md)

## 问题修复

Issue 驱动的修复实战——从问题暴露、根因定位到合入的完整链路（[问题修复总览](02-issue-fixes/index.md)）：

| 篇 | 主题 | 读完能够带走 |
| ---: | --- | --- |
| 1 | [UBOE/UB_RTP 建链端口注入：从 Issue 到合入](02-issue-fixes/01-uboe-ub-rtp-port-injection-in-practice.md) | channel 建链知识链路（RA socket 模型 / 状态机 / hccpTag wire 契约）+ 影响面矩阵、分层验证、检视闭环方法论 |
| 2 | [HCCL aclgraph 模式零拷贝方案](02-issue-fixes/02-hccl-aclgraph-zero-copy/)（进行中） | SE 设计：aclgraph 图模式下的零拷贝接入方案 |
| 3 | [AICPU 对称内存 costmodel 适配：savedB 与零拷贝验证](02-issue-fixes/03-aicpu-symmetric-memory-costmodel/)（含 [验证报告](02-issue-fixes/03-aicpu-symmetric-memory-costmodel/verification-report.md)、[Checker 复现结论](02-issue-fixes/03-aicpu-symmetric-memory-costmodel/00031-checker-repro-conclusion-20261210.md) 与 [各算子开启条件](02-issue-fixes/03-aicpu-symmetric-memory-costmodel/per-operator-symmetric-memory-conditions.md)） | 对称内存门禁与 cost model 的 savedB 扣减、CheckerL2/真机验证与遗留风险 |
| 4 | [从 Reduce 讲起：一次「root 单独切读」把 8 卡环读死了](02-issue-fixes/04-reduce-symmetric-memory-zero-copy-protocol-mismatch.md) | Reduce → RS/AG → 框内 NHR 环 → 读/写协议 → 混协议死锁的完整科普；含 2/3 级同构、两种现象与修复方向 |

## 研讨笔记

专题研讨的过程记录——代价模型推导、决策树、corner case 扫描。

### AllGather Selector 算法选择策略研究

| 材料 | 说明 |
| --- | --- |
| [AllGather 选算法：从阈值树到代价模型](03-research-notes/allgather-selector-strategy/index.md) | 合集版：决策树、代价模型、util 阶梯、7 组 corner case、10 分钟分享稿、16 张图与交互式计算器 |
| [A5（950/960）AllGather 算子流程：归属与调用路径](03-research-notes/allgather-selector-strategy/a5-operator-flow-ownership-and-call-path.md) | A5 AllGather 在 hccl/hcomm 两仓的入口、分流与算法归属，结论均附 file:line 代码证据 |
| [AllGather 分级通信：机型与算法适配](03-research-notes/allgather-selector-strategy/allgather-hierarchical-comm-machine-and-algorithm-adaptation.md) | 各代机型的分级拓扑、算法白名单与适配结论 |
| [tuner 与 costmodel：为什么必须用代价模型选算法](03-research-notes/allgather-selector-strategy/tuner-and-costmodel.md) | 组合空间爆炸下的选路成本，以及 tuner / costmodel 的分工与边界 |

## 个人探索

| 篇 | 主题 | 核心问题 |
| ---: | --- | --- |
| 1 | [通信比计算短，就不再是瓶颈了吗？](04-personal-explorations/01-communication-computation-overlap.md) | 通信启动时刻、串行依赖和资源竞争怎样影响训练总耗时？ |

## 阅读提示

- **先读课程再读复盘**：各篇都以[HCCL源码学习](/HCCL-HCOMM/source-study/index.md)的分层、注册与建链流程为底，跨不过去时先补[单元 1](/HCCL-HCOMM/source-study/01-software-architecture-and-six-api-families.md)、[单元 2](/HCCL-HCOMM/source-study/02-control-plane-life-of-comm-domain.md)；
- **按"结论 → 全景 → 细节"读**：每篇开头都有先记住的结论清单，赶时间只读结论 + 方法论清单；
- **复盘与交付物对照读**：复盘讲脉络，交付物（同目录）是当时的第一手记录——决策记录、风险表、用例台账都在里面；
- **方法论可平移**：影响面矩阵、参考实现三问、wire 契约意识、对照实验、rebase 三同步、"计价必须与执行分流同口径"，换一个需求照样能用。
- **排障方法论**：三阶段定界、EI 错误码全表与八类排障决策树见[深度参考·排障手册](/HCCL-HCOMM/reference/troubleshooting/)——复盘记录真实案例，手册回答"这类问题按什么流程查"。

## 交付物命名约定

- **需求迭代**：外层按迭代组织（当前 `26RP4/`）；需求目录 `NN-需求简称`，`NN` 按立项顺序编号。
- **需求文档**：类型编号固定——`01-预调研`、`02-前置知识`、`03-SE设计`、`04-SRS_SD`、`05-STC`、`06-SRS_SD评审`、`07-代码评审`、`08-问题对齐`、`09-经验总结`；某需求没有的类型直接缺号，不为连续而重排。
- **问题修复**：`NN-主题`，按修复顺序编号。
- **模板**：`NN-模板名` 只表示模板清单顺序，与需求文档的类型号无关。

## 验收清单

- [ ] 能复述一次真实需求从 Issue 到合入的完整链路（定位 → 方案 → 验证 → 检视 → rebase → 合入）；
- [ ] 能画出 UBOE 建链路径，并说清"为什么只有一条路径命中写死端口"；
- [ ] 能说明 UT、上板对照实验、存量冒烟各自负责验证什么；
- [ ] 能解释 64bit/PROD 为什么只能走 AICPU 标量规约，以及分级算法为什么在框间只运部分和；
- [ ] 能说出 cost 三轮迭代各自的错误类型，以及"零计价的慢路径"为何最危险。

---

[返回首页 →](../index.md) · [进入《HCCL源码学习》 →](/HCCL-HCOMM/source-study/index.md)
