# 从 Reduce 讲起：一次「root 单独切读」把 8 卡环读死了

> 所属课程：[HCCL 与 HCOMM 源码学习](/HCCL-HCOMM/source-study/index.md) · 问题修复篇（缺陷科普）
>
> 面向不熟悉集合通信的读者：不需要先懂 HCCL，只要知道「多张卡一起算一个结果」就能读完。

::: info 本篇目标
讲清一个真实缺陷：**Reduce 的对称内存零拷贝收尾阶段，root 卡单独从「写模式」切成「读模式」，和同框邻居互相等待对方不会发出的信号，8 卡环上形成死锁。** 读完后你能回答五个问题：

1. Reduce 到底在算什么？为什么最后一步是 AllGather？
2. 框内 8 卡 NHR 环是怎么一步步传数据的？
3. 「写模式」和「读模式」的通知为什么要命地相反？
4. 为什么只有 `-m 1` + `parallel{nhr,nhr}` 会中招，而 MeshNHR 不会？
5. 修复之后，为什么成本模型里的「零拷贝省掉的拷贝」也要跟着打折？
:::

## 先记住 3 个结论

1. **Reduce 的最后一步是「框内 AllGather」**；当选到 `parallel{nhr,nhr}` 时，这个框内 AG 走的是同机 8 卡 NHR 环，最后一跳是 root 和 rank1、rank7 交换。
2. **收尾时 root 单独切成了「读模式」**（末步直接读对端数据、落到用户输出），同框其余 rank 仍是「写模式」（往对端写）。两种模式下 ACK / 数据信号通知用的通道**正好相反**。
3. 于是 **root 在等邻居永远不会发出的信号，邻居也在等 root 不会发出的信号**，环上互相等待 → 死锁。这个缺陷由 11 月合入的零拷贝特性 !4005 引入，master 与 9.3.0 都带；**与组网级数无关**，只取决于「框内 AG 是不是 NHR 模板」。

---

## 1. Reduce 是什么：8 张卡一起「求和」

先忘掉通信。假设 8 张卡各有一份同样形状的数组：

- 卡 0 有 `x0`，卡 1 有 `x1`，……，卡 7 有 `x7`；
- 我们想要逐元素相加：`s = x0 + x1 + … + x7`；
- **只有 root（比如卡 0）需要拿到 `s`**，其余卡不需要结果。

```mermaid
flowchart LR
    subgraph IN["每张卡各有一份数组（形状相同）"]
        direction TB
        A0["卡0：x0"]
        A1["卡1：x1"]
        A2["卡2：x2"]
        A3["……"]
        A7["卡7：x7"]
    end
    IN --> OP["逐元素相加 +"]
    OP --> OUT["root（卡0）得到 s = x0+x1+…+x7<br/>其余卡不需要结果"]
```

最笨的做法：7 张卡都把自己的数组发给卡 0，卡 0 加 7 次。这样卡 0 的网卡要收 7 份数据，网络压力全压在一个点上。

高效的做法是把「求和」拆成两步：**先分散着算，再聚合回来**。

## 2. 两步走：ReduceScatter + AllGather

把数据按位置切成若干片（可以理解为把长数组切成几段）。每片先做 **ReduceScatter（RS）**：每张卡只负责一小段的求和；所有段都算完后，再做 **AllGather（AG）**：把各卡手里的段拼回完整结果。

在多机多卡场景里，这两个动作还会分成「框内」和「框间」：

- **框内**：同一台服务器里的 8 张卡，链路快；
- **框间**：跨服务器的卡，链路慢。

HCCL 的并行 Reduce 算法（`AicpuReduceParallelNHRNHR`）会把数据切成两片，每一片都走「框内 RS → 框间 RS → 框间 AG → 框内 AG」，最后落到 root 的用户输出。

```mermaid
flowchart LR
    IN["输入<br/>切成 2 片"] --> RS_IN["框内 ReduceScatter<br/>（同机 8 卡）"]
    RS_IN --> RS_OUT["框间 ReduceScatter<br/>（跨服务器）"]
    RS_OUT --> AG_OUT["框间 AllGather<br/>（跨服务器）"]
    AG_OUT --> AG_IN["框内 AllGather<br/>（同机 8 卡）"]
    AG_IN --> OUT["root 用户输出"]
```

> 注意最后一步：**框内 AllGather**。本次缺陷就发生在这里。

## 3. 框内 AllGather：8 卡 NHR 环怎么走

`parallel{nhr,nhr}` 的意思是：框内用 NHR、框间也用 NHR。先只看框内的 8 张卡。

NHR 的传法像「按距离翻倍的两两交换」：

- 第 1 步：距离 4 的两张卡交换（0↔4、1↔5、2↔6、3↔7）；
- 第 2 步：距离 2 的两张卡交换（0↔2、1↔3、4↔6、5↔7）；
- 第 3 步：距离 1 的两张卡交换（0↔1、2↔3、4↔5、6↔7）。

3 步之后，每张卡都拿到了全部 8 份数据。下图标出 rank0 在每一步的对端：

```mermaid
flowchart LR
    R0["rank0<br/>（root）"]
    R1["rank1"]
    R2["rank2"]
    R3["rank3"]
    R4["rank4"]
    R5["rank5"]
    R6["rank6"]
    R7["rank7"]

    R0 <-->|"第1步：距离4"| R4
    R1 <-->|"第1步：距离4"| R5
    R2 <-->|"第1步：距离4"| R6
    R3 <-->|"第1步：距离4"| R7

    R0 <-->|"第2步：距离2"| R2
    R1 <-->|"第2步：距离2"| R3
    R4 <-->|"第2步：距离2"| R6
    R5 <-->|"第2步：距离2"| R7

    R0 <-->|"第3步：距离1"| R1
    R2 <-->|"第3步：距离1"| R3
    R4 <-->|"第3步：距离1"| R5
    R6 <-->|"第3步：距离1"| R7
```

**最后一跳（第 3 步，距离 1）** 对 rank0 来说，对端是 rank1 和 rank7。记住这两个编号，后面死锁就发生在这条边上。

## 4. 零拷贝：让数据少搬一次

普通路径下，对端不会直接写我的用户输出，而是先写进一块中间缓存（CCL），我再把缓存拷到用户输出。最后这次拷贝叫 **LocalCopy**。

```mermaid
flowchart LR
    subgraph NORMAL["普通路径"]
        N1["对端写数据"] --> N2["我的 CCL 中间缓存"]
        N2 --> N3["LocalCopy"]
        N3 --> N4["我的用户输出"]
    end
```

对称内存（`-m 1` 开启）提供了一块双方都能按固定地址访问的窗口。零拷贝利用它，让对端**直接写我的用户输出**，省掉 LocalCopy：

```mermaid
flowchart LR
    subgraph ZERO["零拷贝路径"]
        Z1["对端直接写/我直接读"] --> Z2["我的用户输出"]
    end
```

在 Reduce 的收尾阶段，root 还可以更进一步：**最后一跳不写中转缓存，而是直接从对端读数据、直接落到自己的用户输出**。这就是「root 单独切读模式」的由来——设计初衷是省掉一次拷贝。

## 5. 关键分歧：写模式 vs 读模式

数据搬得动，靠的是「通知」：一方说「我准备好了 / 数据到了」，另一方等这个信号。

- **写模式（write）**：我把数据推到你那边，然后通知你「数据到了」。
- **读模式（read）**：我主动去你那边拿，拿完通知你「我取走了」。

两种模式下，ACK（缓冲区可用）和数据信号（DATA）用哪个通道记录、哪个通道等待，**正好相反**：

| 动作 | 写模式（`SendRecvBatchWrite`） | 读模式（`SendRecvBatchRead`） |
| --- | --- | --- |
| ACK 记录 | `recvChannel` | `sendChannel` |
| ACK 等待 | `sendChannel` | `recvChannel` |
| DATA 记录 | `sendChannel` | `recvChannel` |
| DATA 等待 | `recvChannel` | `sendChannel` |

> 表里的「记录 / 等待」来自代码：写模式在 `alg_data_trans_wrapper.cc` 的 `DoSendRecvBatchTx`，读模式在 `DoSendRecvBatchRx`。channel 的「记录」是发到对端，channel 的「等待」是等本地对象。

用两条时序图直观看一下（以「A 要和 B 交换一跳数据」为例）：

```mermaid
sequenceDiagram
    autonumber
    participant A as 卡 A（写）
    participant B as 卡 B（写）
    Note over A,B: 写模式：双方都按“recv 记 ACK、send 记 DATA”的规则
    A->>B: 在 recv 通道记录 ACK（我的缓冲区可用）
    B->>A: 在 recv 通道记录 ACK
    A->>B: 在 send 通道写数据，并记录 DATA
    B->>A: 在 send 通道写数据，并记录 DATA
    Note over A,B: 同一套规则，记录和等待落在同一对通道上 → 能配上
```

```mermaid
sequenceDiagram
    autonumber
    participant A as 卡 A（读）
    participant B as 卡 B（写）
    Note over A,B: 混协议：A 用读规则，B 用写规则
    A->>B: 在 send 通道记录 ACK
    B->>A: 在 recv 通道记录 ACK
    A->>B: 在 recv 通道记录 DATA（我取完了）
    B->>A: 在 send 通道记录 DATA（我写完了）
    Note over A,B: 两边的“记录”和“等待”落在相反通道 → 配不上
```

## 6. 缺陷：混用两种模式，环上互等

正常设计里，同一条链路上的所有卡应该用同一种模式。但 Reduce 收尾时：

- **root 单独切成了读模式**（末步直接读对端、落到用户输出）；
- **同框其余 rank 仍是写模式**（往对端写）。

于是最后一跳里，root 和邻居的「记录」与「等待」全部错位。关键在于：**channel 是方向性的，「记录」会发到对端、落到对端的另一个 channel 对象上**。

- root 读模式在 `sendChannel` 等 DATA；邻居写模式把 DATA 记在自己的 `sendChannel`，经网络落到 root 的 `recvChannel` —— root 等的 `sendChannel` 收不到。
- 邻居写模式在 `sendChannel` 等 ACK；root 读模式把 ACK 记在自己的 `sendChannel`，经网络落到邻居的 `recvChannel` —— 邻居等的 `sendChannel` 收不到。

双方都在等对方**另一个通道**上的信号，谁也等不到谁。

```mermaid
flowchart LR
    subgraph ROOT["rank0（root，读模式）"]
        RW["在 send 通道等 DATA<br/>（信号却落到 recv 通道）"]
        RA["在 send 通道记 ACK"]
    end
    subgraph PEER["rank1 / rank7（邻居，写模式）"]
        PW["在 send 通道记 DATA<br/>（落到 root 的 recv 通道）"]
        PA["在 send 通道等 ACK<br/>（信号却落到 recv 通道）"]
    end
    RW -.->|"等不到：DATA 落到 recv 通道"| PW
    PA -.->|"等不到：ACK 落到 recv 通道"| RA

    classDef bad fill:#ffe3e3,stroke:#d33,stroke-width:2px;
    class RW,PA bad;
```

对 rank0 来说，最后一跳有两个邻居（rank1 和 rank7），于是形成「root 等两边、两边等 root」的环：

```mermaid
flowchart LR
    R0["rank0（root）<br/>等 rank1 / rank7 的 DATA"]
    R1["rank1<br/>等 rank0 的 ACK"]
    R7["rank7<br/>等 rank0 的 ACK"]
    R0 -->|"读模式：等 DATA"| R1
    R1 -->|"写模式：等 ACK"| R0
    R0 -->|"读模式：等 DATA"| R7
    R7 -->|"写模式：等 ACK"| R0

    classDef bad fill:#ffe3e3,stroke:#d33,stroke-width:2px;
    class R0,R1,R7 bad;
```

这就是「环上互相等待」：没有一张卡能先动，死锁。

## 7. 为什么只有这个组合会中招

把触发条件拆开看，只有「对称内存 + 框内 AG 走 NHR」同时成立才会踩中：

| 场景 | 框内 AG 模板 | root 是否单独切读 | 结果 |
| --- | --- | --- | --- |
| `-m 0`（非对称） | NHR | 否，全员写 | 正常 |
| `-m 1` + `parallel{mesh,nhr}`（MeshNHR） | Mesh1D | 否，框内全员统一读 | 正常 |
| `-m 1` + `parallel{nhr,nhr}`（NHRNHR） | NHR | **是，root 单独读** | **死锁** |

```mermaid
flowchart TB
    S["Reduce + 对称内存收尾"] --> Q1{"框内 AG 是 NHR 吗？"}
    Q1 -->|"否（Mesh1D）"| OK1["全员统一模式 → 正常"]
    Q1 -->|"是（NHR）"| Q2{"root 单独切读了吗？"}
    Q2 -->|"否（-m 0 等）"| OK2["全员写 → 正常"]
    Q2 -->|"是（-m 1）"| BAD["ACK / DATA 通道相反 → 互等 → 死锁"]
    classDef bad fill:#ffe3e3,stroke:#d33,stroke-width:2px;
    class BAD bad;
```

这也解释了为什么此前真机验证没拦住：当时测的 Parallel 是 **MeshNHR**，框内走 Mesh1D，全员统一模式，结构上不会触发；而 `parallel{nhr,nhr}` 是这次才首次在真机上执行。

## 8. 为什么 2 级和 3 级表现一样

很多人会直觉认为「级数越多，问题越复杂」。但这个缺陷只跟**框内子图**有关：

- **2 级组网**：16 卡 = 2 台机器 × 8 卡，框内就是同机 8 卡 NHR 环；
- **3 级组网**：32 卡，算法内部折叠成「框内 + 框间」两层后，**框内组仍然是同机 8 卡 NHR 环**，子图和 2 级同构。

级数只影响**框间层**；而框间层是全组统一写协议 + root 直写，协议自洽，不会挂。所以框内那一环在哪一级都一样会死。

```mermaid
flowchart TB
    subgraph L2["2 级组网（16P）"]
        A2["框内：同机 8 卡 NHR 环"] --> B2["框间：机器之间<br/>统一写 + root 直写"]
    end
    subgraph L3["3 级组网（32P）"]
        A3["框内：同机 8 卡 NHR 环<br/>（与 2 级同构）"] --> B3["超节点层"] --> C3["cluster 层<br/>（框间统一写，自洽）"]
    end
    A2 -.->|"同样的混协议"| X["框内死锁"]
    A3 -.->|"同样的混协议"| X
    classDef bad fill:#ffe3e3,stroke:#d33,stroke-width:2px;
    class X bad;
```

## 9. 同一个缺陷，两种现象

同一个根因，在仿真和真机上表现完全不同，这也是它容易被误判的原因：

```mermaid
flowchart LR
    D["同一缺陷<br/>框内 root 单独切读"] --> S["16P 二级仿真"]
    S --> S1["仿真桩的 notify 等待不真阻塞"]
    S1 --> S2["算子“执行完成”"]
    S2 --> S3["CheckerV3 任务图检查<br/>发现 Record/Wait 配不上 → ErrorCode 102"]

    D --> R["32P 三级真机"]
    R --> R1["AICPU 的等待是真实阻塞"]
    R1 --> R2["环上互等 → 静默挂死"]
    R2 --> R3["236s 被外部中断<br/>还没到 295s 执行超时"]
```

- **仿真**：桩不真阻塞，算子看起来跑完了，但 CheckerV3 在任务图里发现「某个 wait 永远等不到 record」，报 `ErrorCode 102`。
- **真机**：等待是真阻塞，进程直接挂住；因为外部在 236s 就中断了，还没到 295s 的执行超时，所以日志里**没有任何 ERROR**，表现为静默挂死。

> 说明：真机用例里 `FillChannelSymWinPeerAddrs success` 这条 keylog 未命中是**干扰项**——它打在 AI CPU 设备侧日志，用 host plog 检索本来就查不到，不代表对称流程没执行。

## 10. 几个常见误解

| 误解 | 事实 |
| --- | --- |
| 「是不是 costmodel 改动改坏了？」 | 不是。缺陷由 11 月零拷贝特性 !4005 引入，master 与 9.3.0 都带；costmodel 只是让这条用例在 2 级组网选中了 NHRNHR，属于暴露入口。不过修复本身会改变成本账本，成本模型要跟着改，见第 12 节 |
| 「是不是只有 2 级组网才有？」 | 不是。触发条件与级数无关，只看框内 AG 是否为 NHR；3 级框内也是同构的 8 卡 NHR 环 |
| 「keylog 没出现，说明没走对称内存？」 | 不一定。该 keylog 在设备侧日志，host plog 查不到 |
| 「CheckerV3 是误报吧？」 | 不是。它确实发现了「有 wait 没有对应的 record」，这是任务序列里真实存在的协议错配 |
| 「真机没报错，是不是没问题？」 | 不是。真机是静默挂死，只是恰好被外部中断提前杀掉了，没等到超时 ERROR |

## 11. 修复方向

一句话：**框内子步不要让 root 单独切读、不要直落用户输出**，并补上该子步的输出落点（走 CCL + 必要的一次拷贝）。改动收敛在 Reduce 执行器内。

```mermaid
flowchart LR
    subgraph BEFORE["修复前"]
        B1["框内末步：root 读、邻居写"] --> B2["ACK / DATA 通道相反"] --> B3["环上互等 → 死锁"]
    end
    subgraph AFTER["修复后"]
        A1["框内末步：统一写模式"] --> A2["root 经 CCL + 一次 LocalCopy 落输出"] --> A3["协议一致 → 正常"]
    end
    classDef bad fill:#ffe3e3,stroke:#d33,stroke-width:2px;
    classDef good fill:#e3f6e8,stroke:#2a8a4a,stroke-width:2px;
    class B3 bad;
    class A3 good;
```

修复后的回归建议：

| 回归项 | 目的 |
| --- | --- |
| 16P / 32P 真机 NHRNHR 对称用例 | 验证主场景不再挂死 |
| CheckerV3 配对检查（对应用例） | 确认任务图无「wait 等不到 record」 |
| `-m 0` 非对称对照 | 确认非对称路径不受影响 |
| MeshNHR 对称对照 | 确认同族算法不回归 |
| 1M 小数据量 | 确认与数据量无关的结论仍成立 |

> 这次修复还带来一个「账本」变化：root 不再整份跳过终局回拷，零拷贝真正省下的只剩 inter 片。成本模型里的 `savedB` 必须同步改，否则选路会失真——详见第 12 节。

## 12. 修复的连锁反应：成本模型里的「省掉的拷贝」要打折

先补一句背景。HCCL 的 selector 会给每个候选算法估算一个 cost，选最小的来执行。cost 可以粗略写成：

```text
cost = (A / 带宽 + B + 规约项) × 数据量 + C
```

其中 **B 是本地拷贝项**（拷贝份数 ÷ 本地拷贝带宽）。零拷贝省的正是本地拷贝，所以对称内存适配时给成本模型加了一个字段 `savedB`：

- 算系数时，B 一律按「没有零拷贝」算（非对称口径）；
- 同时记下 `savedB` = 这个算法走零拷贝能省掉多少 B；
- 每次调用算 cost 时，如果这次确实能走零拷贝，就用 `effB = max(B − savedB, 0)` 参与比较。

这样系数可以缓存（「能省多少」是算法属性），而「这次能不能省」每次现判，不会被首次调用的状态写死。

### 12.1 修复前：savedB 记的是「整份终局回拷」

非对称路径下，终局 AG 结束后 root 会做一次**全量** CCL→userOut 回拷，成本是 1 份全量（代码里记作 `finalCopyB`）。旧实现认为对称路径把这次回拷整个跳过，于是直接令 `savedB = finalCopyB`。

### 12.2 修复后：root 只回拷 intra 片

修复要求 intra 子步统一走 CCL、不能由 root 单独切读，这就意味着 **root 不能再「整份跳过」回拷**：

- **inter 片**：root 直写 userOut，确实跳过回拷；
- **intra 片**：仍要从 CCL 拷回 userOut，这份拷贝省不掉。

设框内分片占比为 `ratio`（intra 片占 `ratio`，inter 片占 `1 − ratio`），root 实际支付的终局回拷就是 **`ratio` 份**，零拷贝真正省下的只有 **`1 − ratio` 份**。

```mermaid
flowchart TB
    subgraph NOSYM["非对称（基线）"]
        N1["root：CCL → userOut<br/>回拷 1 份全量"]
    end
    subgraph SYM["对称（修复后）"]
        S1["inter 片：直写 userOut<br/>回拷 0 份"]
        S2["intra 片：CCL → userOut<br/>回拷 ratio 份"]
    end
    N1 -.->|"旧口径：认为整份都省"| OLD["savedB = 1 份全量（高估）"]
    S1 -.->|"新口径：只省 inter 片"| NEW["savedB = 1 − ratio 份"]
    S2 -.-> NEW
```

### 12.3 账本对齐

| 路径 | B 里的终局回拷 | savedB | 实际参与比较的终局回拷 |
| --- | --- | --- | --- |
| 非对称（基线） | 1 份全量 `finalCopyB` | 不扣 | 1 份全量 |
| 对称（修复前口径） | 1 份全量 | 1 份全量 | 0（高估了收益） |
| 对称（修复后口径） | 1 份全量 | `finalCopyB × (1 − ratio)` | `finalCopyB × ratio`（intra 片实付） |

改法只有一行：**B 的补全保持 1 份全量不动**（成本模型约定 B 恒按非对称口径固化），把 `savedB` 从 `finalCopyB` 改成 `finalCopyB × (1 − ratio)`。`CalcLocalCopyParams` 对份数是线性的，乘一个系数就等价于按份重算；终局两段 p6/p7 同属一个取 MAX 的组，同加同减等价于只算一次。该修正只对显式注册了对称内存的 AICPU Reduce 并行算法生效，CCU / MultiJetty 等未注册变体沿用旧标定保持冻结。

> 对应提交：`[fix] Reduce 对称终局回拷 savedB 按 inter 片占比折算`（master `d2854cb6`，9.3.0 `12042c98`）。

### 12.4 为什么必须改

- `savedB` 偏大，会把对称路径的 cost 算低，selector 可能在不划算的时候仍然选对称路径。`ratio = 0.5` 时偏差约半份全量拷贝，数据量越大绝对偏差越大。
- 这不影响结果正确性（数据仍然算对），属于**选路准确性**问题；但不改会让对称路径与 `SoleNHR` 的 cost 交叉点判断失真。

### 12.5 还没收尾的两件事

| 遗留项 | 说明 |
| --- | --- |
| 交叉点需重测 | `bConstEngine` 的 −7us 是按旧口径在 16rank 8×2 实机标定的；`savedB` 变小后对称与 `SoleNHR` 的交叉点会移动，需要实机重测 |
| ratio 口径待统一 | `CalcCostCoeff` 里 `ratio` 目前硬编码 0.5，运行时用的却是自适应 split；两者一致性（含 ratio=0 退化）需另行评估 |

## 13. 术语小抄

| 术语 | 一句话解释 |
| --- | --- |
| Reduce | 多张卡的数据逐元素规约（如求和），只有 root 需要结果 |
| RS / ReduceScatter | 每张卡只负责一段数据的规约，把结果分散在各卡 |
| AG / AllGather | 把各卡手里的片段拼回每张卡都有的完整结果 |
| NHR | 一种按距离翻倍交换的环状集合通信算法，8 卡 3 步完成 |
| 框内 / 框间 | 同机 8 卡之间 / 跨服务器之间 |
| 对称内存 | 双方能按固定地址互相访问的窗口，用于省掉数据中转 |
| 零拷贝 | 让对端直接写/读用户输出，省掉 LocalCopy |
| 写模式 / 读模式 | 把数据「推给对方」/「主动去对方拿」，通知通道正好相反 |
| ACK / DATA 信号 | 「缓冲区可用」/「数据到了」的通知 |
| cost model | 给候选算法估算耗时的模型，cost 最小的算法被选中 |
| savedB | 算系数时记下的「零拷贝能省掉的本地拷贝项」，每次调用按条件扣减 |
| CheckerV3 | hccl-vm 里检查任务图 Record/Wait、内存、语义的工具 |

---

[返回「实战复盘」目录](../index.md)
