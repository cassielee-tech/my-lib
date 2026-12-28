# 第 1 章｜Collective 语义与通信代价模型

> 本课目标：建立通信的坐标系（Rank、通信域、消息）；逐个吃透六个核心原语的输入输出与语义恒等式；掌握 α-β-γ 代价模型，能对任何一次通信算三本账；能按消息大小、rank 数、拓扑初步选择原语与算法。

## 本章导学

::: tip 本课只记住 3 件事
1. 集合通信原语只问三件事：**输入是什么、输出是什么、谁在结束时拿到什么**——语义先于算法。
2. 一条黄金恒等式：**AllReduce = Reduce + Broadcast = ReduceScatter + AllGather**——后面所有算法推导都从它出发。
3. 每次通信都有三本账：**T ≈ α×轮次 + β×字节 + γ×计算**——小消息被 α 主导，大消息被 β 主导，这决定了后面的算法选型。
:::

## 本章单元

- **01-1（约 15 分钟）**：[通信的坐标系：Rank、通信域与消息](#_01-1-通信的坐标系-rank、通信域与消息)
- **01-2（约 15 分钟）**：[六个核心原语的语义卡片](#_01-2-六个核心原语的语义卡片)
- **01-3（约 15 分钟）**：[代价模型：α、β、γ 与三本账](#_01-3-代价模型-α、β、γ-与三本账)
- **01-4（约 15 分钟）**：[从语义到选型](#_01-4-从语义到选型)

- **本章总结**：[练习与串联](#本章总结)

## 这一课在整条路线中的位置

《并行策略》讲"为什么通信"（并行策略的张量切分），本课起是**《集合通信》的地基**：先统一语言（原语语义），再统一算账方式（代价模型）。第 2-5 章的所有算法推导、选型与分层优化，都建立在本章两张表（语义卡片 + α-β-γ）之上；HCCL 源码 5 的算法视角也以这里的概念为准。

## 01-1｜通信的坐标系：Rank、通信域与消息

::: info 本单元目标
围绕 **通信的三个坐标** 建立一条可以复述的因果链。读完后，尝试不看正文用一句话解释它。
:::

谈原语之前，先把坐标系立起来——三个词定义了所有集合通信的舞台。

### 2. Rank：参与者及其编号

**Rank 是参与一次通信任务的最小逻辑单位**（通常一个进程管一张卡，rank = 进程编号，从 0 起）。配套两个量：

- **World Size**：通信组里 rank 的总数 N；
- **通信域（Communicator）**：一组成员的集合。一个任务可以建多个域（如 TP 组、DP 组各一个），一个 rank 可以同时属于多个域——**同一条物理链路上跑着多个逻辑通信组**，这是后面理解拓扑与并发的钥匙。

::: warning Rank ≠ 设备
rank 是逻辑编号，卡数、芯片、容器都可能让"第几个 rank"和"第几张物理卡"错位（NPU ID/Chip ID/逻辑 ID 三层，见 [CANN 常用命令](/tools/cann-commands.md)）。谈拓扑时必须把 rank 映射回物理位置——第 5 章的主题。
:::

#### 2.1 消息：通信的货物

一次通信由**消息**描述：字节大小、数据类型、以及**每个 rank 拿哪一块**（布局）。集合通信的语义差异，本质上就是"出发时各 rank 持有什么、结束时各 rank 持有什么"这两张快照的差别。

#### 2.2 三类通信方式

| 方式 | 谁参与 | 例子 | 特点 |
| --- | --- | --- | --- |
| 单播 P2P | 两个 rank | Send / Recv | 最灵活，要自己管同步 |
| 集合 Collective | 整组 rank | AllReduce 等 | 语义固定，库可全局优化 |
| 集合的积木 | —— | Broadcast / Reduce | 既是原语又是更复杂原语的部件 |

《模型全景》第 1 章说过"并行策略把计算切开、集合通信把数据连起来"——本章给这句话装上发动机。

## 01-2｜六个核心原语的语义卡片

::: info 本单元目标
围绕 **六大原语的输入输出与恒等式** 建立一条可以复述的因果链。读完后，尝试不看正文用一句话解释它。
:::

设 N 个 rank，每人持有向量的一份（长度 S 字节，或切好的 N 块）。六张卡片只回答：**开始时谁有什么、结束时谁有什么**。

#### 3.1 六张语义卡片

| 原语 | 开始 | 结束 | 谁拿到结果 | 典型用途 |
| --- | --- | --- | --- | --- |
| **Broadcast** | rank 0 有 X | 全员有 X | 全员 | 参数同步、下发指令 |
| **Reduce** | 全员各有 Xᵢ | 归约结果（ΣXᵢ）在 root | 仅 root | 收集汇总到主节点 |
| **AllReduce** | 全员各有 Xᵢ | 全员有 ΣXᵢ | **全员** | DDP 梯度同步 |
| **AllGather** | rank i 只有第 i 块 | 全员有完整拼接结果 | 全员 | TP 拼激活、FSDP 收参数 |
| **ReduceScatter** | 全员各有完整 Xᵢ | rank i 有 ΣX 的第 i 块 | **各拿一块** | FSDP 分发梯度、TP 反向 |
| **AlltoAll** | rank i 持有发往各家的块 | 各家收到定向投递的块 | 定向交换 | MoE 的 Dispatch/Combine |

形状视角（把通信看成张量变形）：

```text
Broadcast:   [S]@root        → [S]@all
AllReduce:   [S]@each        → [S]@all（数值=归约）
AllGather:   [S/N]@each      → [S]@all（拼接）
ReduceScatter: [S]@each      → [S/N]@each（归约+切分）
AlltoAll:    [N 块]@each     → [N 块]@each（按目标重排，总量不变）
```

**全景图：从 6 个核心原语到 HCCL 的 15 个算子。** 真实通信库在这 6 个核心原语之上，还有变长版本（V 类：AllGatherV / ReduceScatterV / AlltoAllV / AlltoAllVC，数据量由 counts/displs 显式描述）、点对点 Send/Recv 与 Barrier 同步等，共 15 个原语——它们的数据流都可以归并为 9 类原型面板：

![HCCL 通信算子数据流语义图：9 类数据流原型覆盖 15 个原语](../public/images/cann/hccl/hccl-ops-dataflow.svg)

> 图注：AllGatherV / ReduceScatterV / AlltoAllV / AlltoAllVC 复用对应基础面板，差异在数据量描述；BatchSendRecv 复用 Send/Recv 面板。第 4 章的 AlltoAll 语义、以及[实战复盘](/reviews/)里的 AllGatherV 零拷贝改造，都建立在这张图的语义之上。

#### 3.2 一条黄金恒等式

**AllReduce 有两种等价分解**：

```text
AllReduce = Reduce           + Broadcast     （先汇总到 root，再广播）
AllReduce = ReduceScatter    + AllGather     （先分头规约，再拼完整）
```

第二种是重点：它把"人人要全量"拆成两段**每人只保留 1/N 归约结果的中间态**——Ring 算法（第 2 章）正是它的直接实现。记住这张拆解图，后面还会比较直接交换部分和的算法。

#### 4. 语义之间的对偶

- **AllGather ↔ ReduceScatter** 互为对偶：一个"拼"、一个"归约后切"；
- **AllReduce** 是"Reduce 的全员版"，也是"RS + AG 的组合体"；
- **AlltoAll 最特殊**：不是"拼/切"，是**定向重分发**——出发前就要知道每块发谁（MoE 的路由结果），这也是它容易失衡的根源（第 4 章）。

## 01-3｜代价模型：α、β、γ 与三本账

::: info 本单元目标
围绕 **α-β-γ 代价模型** 建立一条可以复述的因果链。读完后，尝试不看正文用一句话解释它。
:::

语义回答"传什么"，代价模型回答"多久"。它与 [HCCL 源码 5](/HCCL-HCOMM/source-study/05-algorithms-and-selector.md) 的代价模型是同一套思想。

### 5. 一条公式三本账

$$
T \approx \alpha R + \beta V + \gamma C, \qquad \beta = 1/BW_{\mathrm{eff}}
$$

| 项 | 怎么算 | 单位 |
| --- | --- | --- |
| 启动 $\alpha R$ | 每轮固定开销 × 通信轮数 | 秒/轮 × 轮 |
| 传输 $\beta V$ | 每字节传输时间 × 关键路径传输字节数 | 秒/字节 × 字节 |
| 计算 $\gamma C$ | 每元素归约开销 × 参与本地归约的元素数 | 秒/元素 × 元素 |

先用三项相加估算串行开销。$\beta V$ 就是 $V / BW_{\mathrm{eff}}$，带宽只除一次。若传输和本地计算重叠，需要结合时间线扣掉重叠部分。

#### 5.1 两个直觉例子

- **1 KB 的 AllReduce**：字节搬运只要约 1µs，但一次启动就要几十 µs——**α 碾压 β**，选算法要看谁轮次少；
- **1 GB 的 AllReduce**：搬运要几百 ms，α 忽略不计——**β 碾压 α**，选算法要看谁让每条链路走得最满。

**这就是"小消息和大消息选不同算法"的全部原理**（第 3 章展开）。

#### 6. 给每个原语记账

先约定 S 的含义。对 AllReduce 和 ReduceScatter，S 是每卡完整输入大小。对 AllGather，S 是拼完后每卡的输出大小。令每份等分块为 S/N，表中按跨 Rank 的有效载荷计数，不算本地拷贝和协议头。

| 原语与假设 | 每 Rank 发送 | 每 Rank 接收 |
| --- | --- | --- |
| Broadcast，root 直接发给其他卡 | root 发 (N−1)S，其余 0 | root 为 0，其余各 S |
| Reduce，其他卡直接发给 root | root 为 0，其余各 S | root 收 (N−1)S，其余 0 |
| Ring AllReduce | 2S(N−1)/N | 2S(N−1)/N |
| Ring AllGather | S(N−1)/N | S(N−1)/N |
| Ring ReduceScatter | S(N−1)/N | S(N−1)/N |
| 等分 AlltoAll，每卡输入 S，保留本地一块 | S(N−1)/N | S(N−1)/N |

Broadcast 和 Reduce 在这里采用最简单的直接收发。换成树形转发，中间节点的收发量也会变化。**原语规定结果，算法决定传多少、谁来传。**

::: details 主线练习 · 四卡同步 16 MiB，每卡会发送 16 MiB 吗？
按 Ring 表格计算，每卡发送 2 × 16 × 3/4 = **24 MiB**，同时接收 24 MiB。下一章将逐轮验证。若全双工链路能并行收发，使用单向带宽估算传输时长时取 24 MiB。
:::

::: tip 与《单卡执行系统》第 5 章 Roofline 的关系
Roofline 是"单算子三本账"（FLOPs/Bytes/峰值），本模型是"通信三本账"（轮次/字节/带宽）。两者在"通信计算重叠"时合流（第 5 章）：总时间 = max(计算, 通信) 的区间才谈得上被隐藏。
:::

## 01-4｜从语义到选型

::: info 本单元目标
围绕 **原语选型的三个维度** 建立一条可以复述的因果链。读完后，尝试不看正文用一句话解释它。
:::

语义卡片 + 代价账本到手，可以做第一次选型了——注意区分两层：**选原语**（语义层，不能错）和**选算法**（实现层，第 2-3 章的主题）。

#### 7.1 第一层：选原语（由数据需求决定）

从并行策略的**数据需求**倒推原语（《并行策略》第 4-9 章会逐章展开）：

| 需求 | 原语 | 场景 |
| --- | --- | --- |
| 每人都要同一份归约结果 | AllReduce | DP 梯度同步 |
| 只要 root 要结果 | Reduce | 收集日志、指标 |
| 每人要完整拼接 | AllGather | TP 前拼激活、FSDP 收参数 |
| 归约后各拿一块 | ReduceScatter | FSDP 梯度、TP 反向 |
| 按目标定向重分发 | AlltoAll | MoE Dispatch/Combine |
| 只发一份给全员 | Broadcast | 参数初始化、指令 |

::: warning 常见误用：用错原语
- 用 **AllGather + 本地相加** 实现 AllReduce：若每卡输入均为 S，Ring AllGather 每卡要接收 (N−1)S，是 Ring AllReduce 接收量的 N/2 倍；
- 用 **AllReduce 实现 Reduce**：白白让所有 rank 等待并接收不需要的数据；
- 该 **ReduceScatter** 的地方用 AllReduce：多付一倍带宽，还给下游留了切分成本。

原语错一级，性能差几倍——**语义层的错误无法靠算法层弥补**。
:::

#### 8. 第二层：选算法的三个维度（预告）

同一原语有多种算法实现（Ring/Tree/RD……），选型看三个维度：

1. **消息大小**：小消息 α 主导（选轮次少的），大消息 β 主导（选链路满载的）；
2. **rank 数 N**：轮次项随 N 增长的速度不同（Ring 是 O(N)，Tree/RD 是 O(log N)）；
3. **拓扑**：机内/机间带宽差一个量级，非对称拓扑改变一切（第 5 章）。

这三张牌怎么打，正是第 2-3 章的全部内容；而通信库把这套决策自动化，就是 HCCL 里 **selector** 模块的工作（[HCCL 源码 5](/HCCL-HCOMM/source-study/05-algorithms-and-selector.md)）。

本章收束：**语义卡片是词汇，α-β-γ 是语法**——下一章用它们完整推导第一个算法：Ring AllReduce。

## 本章总结

> 返回：[模块目录](index.md)

### 把本章串成一条主线

请先合上各单元正文，沿"坐标系 → 语义卡片 → 代价账本 → 选型"复述整章；遇到断点时，再回到对应单元查阅。

```text
坐标系（01-1）：Rank × 通信域 × 消息
        ↓
六大原语（01-2）：开始谁有什么 → 结束谁有什么
   黄金恒等式：AllReduce = Reduce+Broadcast = ReduceScatter+AllGather
        ↓
代价模型（01-3）：T ≈ α×轮次 + β×字节 + γ×计算
   小消息 α 主导 · 大消息 β 主导 · AllReduce 的账 ≈ 2 倍
        ↓
选型两层（01-4）：选原语（语义，不能错）→ 选算法（大小×N×拓扑）
        ↓
第 2 章：Ring——恒等式 RS+AG 的经典实现
```

### 9. 动手练习

#### 练习 1：画语义快照

对 AllGather、ReduceScatter、AlltoAll 各画"开始/结束"两张快照图（4 个 rank，每人 4 块数据），标出每个 rank 手里的块。

#### 练习 2：算一次账

8 个 rank 做 1 GB 的 AllReduce，有效带宽 25 GB/s，每轮 α = 20 µs。某算法需要 2×(N−1)=14 轮、每 rank 经手 2·S·(N−1)/N 字节。分别计算 β 项与 α 项，判断谁主导。

#### 练习 3：抓误用

某代码用 AllGather 收集所有 rank 的梯度后各自本地求和。对照账本计算它比 AllReduce 多传多少字节（N=8），并说出正确原语。

### 11. 本课小结

- 坐标系：Rank × 通信域 × 消息，语义=两张快照的差别；
- 黄金恒等式：AllReduce = RS + AG，一切高效算法的出发点；
- AlltoAll 是定向重分发，与其他原语本质不同；
- 三本账：轮次 × α、字节 × β、计算 × γ；小消息与大消息是两个世界；
- 选型两层：原语由数据需求决定（错了无法补救），算法由大小×N×拓扑决定。

### 参考资料

- [NCCL 官方文档：Collective Operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/ops.html)
- [HCCL 源码 5：集合通信算法与代价模型](/HCCL-HCOMM/source-study/05-algorithms-and-selector.md)
- [《模型全景》第 1 章：并行为什么产生通信](/ai-basics/model-overview/01-from-model-to-collective-comm.md#_01-2-并行策略为什么产生通信)
- [PyTorch Distributed Overview](https://docs.pytorch.org/tutorials/beginner/dist_overview.html)

下一课完整推导第一个算法：**Ring AllReduce**——恒等式 RS+AG 的经典实现，每轮谁发哪一块，账本为什么漂亮。

---


## 深度参考

- [算子与算法总览](/HCCL-HCOMM/reference/overview/operators-and-algorithms-overview.md)：HCCL 全部算子 × 算法层的三维组合与选择机制（950 与 A2/A3/910 差异）；
- [算子参考](/HCCL-HCOMM/reference/operators/)：13 个算子逐一解析——语义、约束、分级编排与 selector 实测算法名。
