# CassieLee 的知识库

一个基于 VitePress 搭建的个人知识博客。
核心内容是 **HCCL 开发主线**——面向 CANN 集合通信算子开发岗位的四分类知识体系，以及日常需求中的交付产物。

**在线阅读**：[cassielee-tech.github.io/my-lib](https://cassielee-tech.github.io/my-lib/)

**从哪开始**　[学习路线](docs/learning-path.md) · [第一课](docs/ai-basics/model-overview/01-from-model-to-collective-comm.md) · [四卡 AllReduce 结课实战](docs/reviews/allreduce-workshop.md)

主线跟踪四卡训练中的一个 16 MiB 梯度桶。按「模型全景 → 单卡执行 → 训练系统 → 并行策略第 1、3 章 → 集合通信 → 并行策略第 4～9 章 → 昇腾平台 → 双仓源码 → 结课实战」阅读。网站的学习路线和正文页底都能勾选完成状态，进度保存在当前浏览器。

## 仓库结构

```text
my-lib/
├── docs/
│   ├── index.md / learning-path.md  # 首页导览 / 学习路线（阶段与前置）
│   ├── ai-basics/                   # AI 基础：4 个模块
│   │   ├── model-overview/          #   ├ 模型全景
│   │   ├── single-card/             #   ├ 单卡执行系统
│   │   ├── training-inference/      #   ├ 训练与推理系统
│   │   └── parallelism/             #   └ 并行策略
│   ├── collective-comm/             # 集合通信（岗位核心）
│   ├── ascend-ecosystem/            # 昇腾生态
│   │   ├── ascend-product-overview.md # ├ 2026 产品全景（处理器/卡/服务器/超节点）
│   │   ├── ascend-network-mental-model.md # ├ 组网心智模型（参考）
│   │   └── platform/                #   └ 昇腾平台（课程）
│   ├── HCCL-HCOMM/                  # HCCL & HCOMM
│   │   ├── source-study/            #   ├ 双仓源码课程
│   │   ├── reference/               #   ├ HCCL 参考手册
│   │   └── AIE/                     #   └ AI Engineering 专栏（AI 辅助 HCCL 开发）
│   ├── reviews/                     # 工作总结（四个子专栏）
│   │   ├── 00-templates/            #   ├ 模板与方法论
│   │   ├── 01-requirements/26RP4/   #   ├ 需求迭代（需求交付物，按迭代组织）
│   │   ├── 02-issue-fixes/          #   ├ 问题修复（Issue → 合入）
│   │   └── 03-research-notes/       #   └ 研讨笔记（专题研究）
│   ├── backend-notes/               # 后端知识（已归档，不再更新）
│   ├── tools/                       # 工具与效率
│   ├── personal/                    # 个人杂谈（含 now.md 当前动态）
│   └── public/                      # 站点静态资源（图片等）
├── .github/workflows/               # GitHub Pages 自动部署
├── docs/.vitepress/config.ts        # VitePress 配置（导航与侧栏）
├── docs/.vitepress/course.ts        # 课程顺序、阶段目标与选修标记
└── package.json                     # VitePress 站点工程
```

## 内容导览

博客分四类内容：**课程**（按顺序学）、**参考手册**（按需查）、**工作总结**（真实案例）、**杂项**；另设 **AIE 方法专栏**（AI 辅助 HCCL 开发的流程与证据链）。

| 内容类型 | 回答的问题 | 入口 |
| --- | --- | --- |
| **课程** | 从零建立心智模型 | [AI基础学习](docs/ai-basics/index.md) · [集合通信](docs/collective-comm/index.md) · [昇腾生态](docs/ascend-ecosystem/index.md) · [HCCL & HCOMM](docs/HCCL-HCOMM/index.md) |
| **参考手册** | 这个算子/错误码/组网/产品怎么查 | [HCCL 参考手册](docs/HCCL-HCOMM/reference/index.md) · [昇腾产品全景](docs/ascend-ecosystem/ascend-product-overview.md) · [组网心智模型](docs/ascend-ecosystem/ascend-network-mental-model.md) |
| **工作总结** | 真实需求怎么从 Issue 走到合入 | [工作总结](docs/reviews/index.md)（含需求交付物与研讨） |
| **杂项** | 工具速查、个人思考 | [工具与效率](docs/tools/index.md) · [个人杂谈](docs/personal/index.md) |

---

## AI基础学习与昇腾生态

| 分类 | 模块 | 类型 | 链接 |
| --- | --- | --- | --- |
| AI基础学习 | 学习路线与进度 | 导览 | [学习路线](docs/learning-path.md) |
| AI基础学习 | 模型全景 | 课程 | [进入模块](docs/ai-basics/model-overview/index.md) |
| AI基础学习 | 单卡执行系统 | 课程 | [进入模块](docs/ai-basics/single-card/index.md) |
| AI基础学习 | 训练与推理系统 | 课程 | [进入模块](docs/ai-basics/training-inference/index.md) |
| AI基础学习 | 并行策略 | 课程 | [进入模块](docs/ai-basics/parallelism/index.md) |
| AI基础学习 | 集合通信（岗位核心） | 课程 | [进入专栏](docs/collective-comm/index.md) |
| 昇腾生态 | 昇腾平台 | 课程 | [进入模块](docs/ascend-ecosystem/platform/index.md) |
| 昇腾生态 | 产品全景（2026-12） | 参考 | [进入页面](docs/ascend-ecosystem/ascend-product-overview.md) |
| 昇腾生态 | 组网形态 | 参考 | [进入页面](docs/HCCL-HCOMM/reference/topology/index.md) |
| 昇腾生态 | 组网心智模型 | 参考 | [进入页面](docs/ascend-ecosystem/ascend-network-mental-model.md) |
| 昇腾生态 | HCCL源码学习 | 课程 | [课程导学](docs/HCCL-HCOMM/source-study/index.md) |
| 昇腾生态 | HCCL 参考手册 | 参考 | [手册导读](docs/HCCL-HCOMM/reference/index.md) |
| 昇腾生态 | AIE｜AI Engineering | 方法 | [专栏导览](docs/HCCL-HCOMM/AIE/index.md) |

## 产品全景｜昇腾当前产品（2026-12）

[昇腾产品全景](docs/ascend-ecosystem/ascend-product-overview.md) 汇总官网当前目录中的 **22 个硬件产品/套件**，给出官方算力、HBM 容量/带宽、互联、功耗与选型口径：

| 层级 | 代表产品 |
| --- | --- |
| 处理器 | Ascend 950PR / 950DT |
| 加速卡 / 模块 | Atlas 350 / 150、300I A2、300I Duo、300I Pro、300V / 300V Pro、200I A2 |
| 服务器 | Atlas 650E、800I A3 Server、800T A2、800I A2、800I A2 2UP、800（3000）、500 Pro |
| 超节点 | Atlas 950 SuperPoD、900 A3 SuperPoD、850E、800 A3 |
| 开发套件 | Atlas 200I DK A2 |

## 参考手册｜HCCL 知识库（80 篇）

[总导读](docs/HCCL-HCOMM/reference/index.md)，12 大类按需检索：

[总览](docs/HCCL-HCOMM/reference/overview/hccl-overview.md) · [算子参考](docs/HCCL-HCOMM/reference/operators/index.md) · [算法参考](docs/HCCL-HCOMM/reference/algorithms/index.md) · [组网形态](docs/HCCL-HCOMM/reference/topology/index.md) · [协议与传输](docs/HCCL-HCOMM/reference/protocols/index.md) · [通信域](docs/HCCL-HCOMM/reference/comm-domain/index.md) · [通信引擎](docs/HCCL-HCOMM/reference/engines/index.md) · [执行模式](docs/HCCL-HCOMM/reference/execution-modes/index.md) · [排障手册](docs/HCCL-HCOMM/reference/troubleshooting/index.md) · [性能分析](docs/HCCL-HCOMM/reference/performance/index.md) · [运行与约束](docs/HCCL-HCOMM/reference/runtime-constraints/index.md) · [扩展机制](docs/HCCL-HCOMM/reference/extensions/index.md)

## 工作总结｜四个子专栏

[专栏目录](docs/reviews/index.md)——**模板与方法论**（怎么写、怎么做实验）、**需求迭代**（立项需求全链路交付物）、**问题修复**（Issue 驱动的修复实战）、**研讨笔记**（专题研讨过程记录）。

### 模板与方法论（`docs/reviews/00-templates/`）

| 材料 | 说明 |
| --- | --- |
| [复盘写作模板](docs/reviews/00-templates/review-writing-template.md) | 复盘手记骨架与完稿自检清单 |
| [SRS/SD 文档模板](docs/reviews/00-templates/01-srs-sd-template.md) | 文档模板（评审 / STC / 代码评审 / 用例模板 xlsx 同目录） |
| [需求实验方法论参考](docs/reviews/00-templates/requirement-experiment-methodology.md) | 远程仿真实验全链路经验（环境/工具/观测/实验设计/踩坑） |
| [实验用例设计与脚本写法经验参考](docs/reviews/00-templates/experiment-case-and-script-guide.md) | UT / ST / 真机三层用例设计与脚本写法经验 |
| [qrun 真机实验方法论](docs/reviews/00-templates/qrun-on-device-experiment-methodology.md) | qrun 真机调度平台：环境勘察、单机 8P / 双机 16P、签名、脚本范式与踩坑 |

### 需求迭代（`docs/reviews/01-requirements/`）

按迭代组织的需求全链路交付物——复盘文即目录首页，与前置知识、SE 设计、SRS/SD、STC 台账、评审记录、实验报告与脚本同居一个需求目录。迭代说明与需求总览见 [需求迭代总览](docs/reviews/01-requirements/index.md)。

| 需求 | 链接 |
| --- | --- |
| 26RP4/01｜Reduce-64bit 与特殊规约分级算法（AR20260930049502，PR #3755 已合入） | [需求目录](docs/reviews/01-requirements/26RP4/01-reduce-64bit-grading/) |
| 26RP4/02｜AllGatherV 与 Reduce 零拷贝模式（AR20261029516478，含 15P/16P 对称内存真机复现实验报告与排障脚本） | [需求目录](docs/reviews/01-requirements/26RP4/02-allgatherv-reduce-zero-copy/) |

### 问题修复（`docs/reviews/02-issue-fixes/`）

[问题修复总览](docs/reviews/02-issue-fixes/index.md)

| 篇 | 主题 |
| ---: | --- |
| 1 | [UBOE/UB_RTP 建链端口注入：从 Issue 到合入](docs/reviews/02-issue-fixes/01-uboe-ub-rtp-port-injection-in-practice.md) |
| 2 | [HCCL aclgraph 模式零拷贝方案](docs/reviews/02-issue-fixes/02-hccl-aclgraph-zero-copy/)（进行中，SE 设计） |
| 3 | [AICPU 对称内存 costmodel 适配：savedB 与零拷贝验证](docs/reviews/02-issue-fixes/03-aicpu-symmetric-memory-costmodel/)（含 [验证报告](docs/reviews/02-issue-fixes/03-aicpu-symmetric-memory-costmodel/verification-report.md)、checker 复现结论与各算子开启条件） |
| 4 | [从 Reduce 讲起：一次「root 单独切读」把 8 卡环读死了](docs/reviews/02-issue-fixes/04-reduce-symmetric-memory-zero-copy-protocol-mismatch.md) |

### 研讨笔记｜AllGather Selector 算法选择策略研究（`docs/reviews/03-research-notes/`）

| 材料 | 说明 |
| --- | --- |
| [AllGather 选算法：从阈值树到代价模型](docs/reviews/03-research-notes/allgather-selector-strategy/index.md) | 合集版：决策树、代价模型、util 阶梯、7 组 corner case、10 分钟分享稿、16 张图、交互式计算器与 PDF |
| [A5（950/960）AllGather 算子流程：归属与调用路径](docs/reviews/03-research-notes/allgather-selector-strategy/a5-operator-flow-ownership-and-call-path.md) | A5 AllGather 在 hccl/hcomm 两仓的入口、分流与算法归属，结论均附 file:line 代码证据 |
| [AllGather 分级通信：机型与算法适配](docs/reviews/03-research-notes/allgather-selector-strategy/allgather-hierarchical-comm-machine-and-algorithm-adaptation.md) | 各代机型的分级拓扑、算法白名单与适配结论 |
| [tuner 与 costmodel：为什么必须用代价模型选算法](docs/reviews/03-research-notes/allgather-selector-strategy/tuner-and-costmodel.md) | 组合空间爆炸下的选路成本，以及 tuner / costmodel 的分工与边界 |

## 杂项

- **交互工具** · [集合通信原语实验室](docs/public/tools/collective-primitives-lab.html) · [昇腾组网实验室](docs/public/tools/ascend-network-lab.html) · [AllGather 选路代价计算器](docs/public/tools/allgather-cost-calculator.html)
- **[工具与效率](docs/tools/index.md)**：[VS Code + SSH + Jupyter](docs/tools/vscode-remote-ssh-jupyter.md) · [Linux 服务器常用命令速查](docs/tools/linux-server-commands.md) · [CANN 常用命令速查](docs/tools/cann-commands.md) · [Git 实用速查](docs/tools/git-cheatsheet.md) · [VS Code 快捷键速查](docs/tools/vscode-shortcuts.md) · [opencode 使用教程](docs/tools/opencode-guide.md) · [Ghostty 快捷键速查](docs/tools/ghostty-shortcuts.md) · [macOS 快捷键速查](docs/tools/macos-shortcuts.md) · [Vim 常用按键与技巧](docs/tools/vim-keys-and-tips.md)
- **[个人杂谈](docs/personal/index.md)**（含 [Now｜我在做什么](docs/personal/now.md)）
- **[后端知识（已归档）](docs/backend-notes/index.md)**：已停止更新，入口从顶栏与首页移出

## 交付物命名约定

- **需求迭代**：外层按迭代组织（当前 `26RP4/`）；需求目录 `NN-需求简称`，`NN` 按立项顺序编号。
- **需求文档**：类型编号固定——`01-预调研`、`02-前置知识`、`03-SE设计`、`04-SRS_SD`、`05-STC`、`06-SRS_SD评审`、`07-代码评审`、`08-问题对齐`、`09-经验总结`；某需求没有的类型直接缺号，不为连续而重排。
- **问题修复**：`NN-主题`，按修复顺序编号。
- **模板**：`NN-模板名` 只表示模板清单顺序，与需求文档的类型号无关。

> 本仓同时推送 [GitHub](https://github.com/cassielee-tech/my-lib) 与 [GitCode](https://gitcode.com/cassielee-tech/my-lib)。

## 本地运行

```bash
npm install
npm run docs:dev
```

构建静态站点：

```bash
npm run docs:build
```

## License

MIT
