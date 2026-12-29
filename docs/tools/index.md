---
next:
  text: VS Code + SSH + Jupyter
  link: /tools/vscode-remote-ssh-jupyter
---

# 工具与效率

> 返回：[首页](../index.md)

::: tip 使用原则
把快捷键文章当外部记忆，不用背诵。只在某个重复动作持续打断工作时，搜索并练习一个对应快捷键。
:::

这里整理开发工具、操作系统与日常工作流中值得反复查阅的内容。

## 开发工作流

- [VS Code + Remote SSH + Jupyter：远程做大模型实验](vscode-remote-ssh-jupyter.md)：远程环境、Kernel、GPU/NPU、SSH 隧道与故障排查
- [Linux 服务器常用命令速查](linux-server-commands.md)：系统体检、进程与服务、网络排查、文本处理与"现象 → 命令链"场景小抄
- [CANN 常用命令速查](cann-commands.md)：CANN 环境、版本、NPU 状态、PyTorch、日志、Profiling 与分布式排障
- [Git 实用速查](git-cheatsheet.md)：每日循环、撤销与找回、分支合并变基、远程协作与急救清单
- [opencode 使用教程](opencode-guide.md)：会话管理、Plan/Build 工作流、AGENTS.md 项目规则与自定义命令

## 交互工具

- [集合通信原语实验室](../public/tools/collective-primitives-lab.html)：Broadcast / Reduce / AllReduce / AllGather / ReduceScatter / AlltoAll / 变长家族 / AlltoAllW / Send-Recv / BatchSendRecv / Barrier 分步演示，逐步看数据行为与读写账本（可离线打开）
- [昇腾组网实验室](../public/tools/ascend-network-lab.html) · 交互查看卡、服务器和超节点之间的连线、链路带宽与通信算法。
- [AllGather 选路代价计算器](../public/tools/allgather-cost-calculator.html)：按 rankSize / 拓扑 / 数据量估算 HCCL AllGather 候选算法代价

## 快捷键速查

- [VS Code 快捷键速查](vscode-shortcuts.md)：按使用频率排列的编辑、导航、搜索与终端快捷键
- [Ghostty 快捷键速查](ghostty-shortcuts.md)：窗口、标签页、分屏、字体、配置与 Shell 行编辑
- [macOS 快捷键速查](macos-shortcuts.md)：应用窗口、文本编辑、Finder、截图与系统控制
- [Vim 常用按键与技巧](vim-keys-and-tips.md)：模式思维、移动与编辑组合、搜索替换、宏与寄存器

快捷键可能受软件版本、键盘布局和个人配置影响。文章会尽量区分系统默认值、应用默认值和建议自定义项。


## 相关文档

- [🚀 现代化终端配置指南](https://gist.github.com/lltx/a61f98fdb761c9af7c5fd6cbfe963842)
