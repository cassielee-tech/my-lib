# 第 4 章｜AllGather、ReduceScatter 与 AlltoAll

> 本课目标：掌握三大单原语的语义（数据布局怎么变）、典型算法与账本；把它们挂到 TP/SP/FSDP/MoE 的真实用法上；理解 MoE AlltoAll 失衡的根源与缓解路线。

## 本章导学

::: tip 本课只记住 3 件事
1. **AllGather：`[S/N] → [S]`**（每人一碎片 → 人人有全量，复制拼装）；**ReduceScatter：`[S] → [S/N]`**（规约后各持一段）——它们是 Ring AllReduce 拆开的两个半场，也是 TP/SP/FSDP 的日常动词。
2. **AlltoAll 是"定向搬运"不是"复制"**：每人发给每人不同的一块，**总量守恒、按目的地重排**——MoE dispatch/combine 的骨架。
3. **MoE 的 A2A 之难在动态失衡**：路由在运行时决定流量，同步集合通信被最慢的方向拖死——**木桶效应**。
:::

## 本章单元

- **04-1（约 15 分钟）**：[AllGather：从分片到完整](#_04-1-allgather-从分片到完整)
- **04-2（约 15 分钟）**：[ReduceScatter：规约后分着拿](#_04-2-reducescatter-规约后分着拿)
- **04-3（约 15 分钟）**：[AlltoAll：定向重分发](#_04-3-alltoall-定向重分发)
- **04-4（约 15 分钟）**：[MoE 的 AlltoAll 为什么难](#_04-4-moe-的-alltoall-为什么难)

- **本章总结**：[练习与串联](#本章总结)

## 这一课在整条路线中的位置

第 1 章的原语卡片在这里展开成完整推导，第 2 章的 Ring 两半场在这里各自独立成军。模型侧的对应叙事在 [《模型全景》第 1 章（并行通信总览）](/ai-basics/model-overview/01-from-model-to-collective-comm.md#_01-2-并行策略为什么产生通信) 与 [《并行策略》第 1 章 MoE](/ai-basics/parallelism/01-moe-expert-parallel.md#_01-3-token-重排与-alltoall)——本章是它们的系统视角补全。

## 04-1｜AllGather：从分片到完整

::: info 本单元目标
围绕 **AllGather 的布局变化与使用场景** 建立一条可以复述的因果链。读完后，尝试不看正文用一句话解释它。
:::

### 1. 语义：每人贡献一片，人人拿到全量

```text
开始：rank 0 有 [A]   rank 1 有 [B]   rank 2 有 [C]   rank 3 有 [D]
结束：每个 rank 都有 [A|B|C|D]（按 rank 顺序拼接）
```

- 输入每人 **S/N**，输出每人 **S**——**数据被复制了 N 份**（对比 AlltoAll：总量守恒，下一单元）；
- 没有计算，纯搬运拼装。

#### 1.1 算法：Ring AllReduce 的下半场

第 2 章 AG 阶段**原封不动**就是一个完整的 AllGather 算法：N−1 轮完全块传阅。账本也自然是 AllReduce 的一半：

$$
T_{AG} \approx (N-1)\alpha + \frac{S(N-1)}{N}\cdot\frac{1}{BW}
$$

（另有 RD 风格的 log 轮次变体，选型逻辑同第 3 章。）

### 2. 谁在用 AllGather

| 场景 | 用在哪 | 为什么 |
| --- | --- | --- |
| **TP 前向**（列并行后的激活拼装） | 每层线性层输出后 | 各 rank 算出激活的不同切片，拼全才能进下一个非并行算子 |
| **SP 前向** | Norm/Attention 前的序列维拼装 | 序列并行把序列切段，算子要全序列时先 AG |
| **FSDP** | forward/backward 取参数前 | 参数平时分片存着，用时 AG 展开成完整副本 |

::: tip TP+SP 要把两次通信合起来算
以一个张量并行计算区间为例，入口用 AllGather 拼回序列，出口用 ReduceScatter 留下本地序列分片。两者的发送量各是同尺寸 Ring AllReduce 的一半，合计与一次 AllReduce 相同。这样做能让区间外的部分激活保持分片，见[并行策略第 6 章](../ai-basics/parallelism/06-tensor-parallel.md#_06-4-tp-sp-与工程要点)。
:::

## 04-2｜ReduceScatter：规约后分着拿

::: info 本单元目标
围绕 **ReduceScatter 的布局变化与使用场景** 建立一条可以复述的因果链。读完后，尝试不看正文用一句话解释它。
:::

### 3. 语义：全员求和，结果各持一段

```text
开始：rank 0 有 [A₀|B₀|C₀|D₀]   rank 1 有 [A₁|B₁|C₁|D₁]   … （每人都有全长的输入）
结束：rank 0 有 [A*]   rank 1 有 [B*]   rank 2 有 [C*]   rank 3 有 [D*]
      （A* = A₀+A₁+A₂+A₃，即"逐块求和后按块分发"）
```

- 输入每人 **S**（N 份待规约），输出每人 **S/N**——**Reduce 的"人人有份"换成了"各拿一段"**；
- 这是第 1 章 ReduceScatter 卡片的落地，也是 Ring AllReduce 的**上半场**（RS 阶段原封不动）。

#### 3.1 算法与账本

Ring RS：N−1 轮"累积块右移、边传边加"（第 2 章手推过）。账本与 AG 对称：

$$
T_{RS} \approx (N-1)\alpha + \frac{S(N-1)}{N}\cdot\frac{1}{BW}
$$

::: warning 一个容易混的记号
公式里的 S 指**输入全长**。RS 和 AG 各自传 S(N−1)/N 字节——**AllReduce = 两者相加 = 2S(N−1)/N**，与第 2 章账本完全一致。恒等式在账本层面也成立。
:::

### 4. 谁在用 ReduceScatter

| 场景 | 用在哪 | 为什么 |
| --- | --- | --- |
| **TP 反向** | 梯度规约 | 各 rank 算出的梯度要先求和；求完和再分片，每人正好持有自己负责的参数段梯度 |
| **SP 反向** | 与 TP 前向 AG 对偶 | 前向拼装多少，反向散回多少 |
| **FSDP** | backward 梯度规约 | 各 rank 累完本地梯度，RS 后每人只规约自己参数段的梯度，随后更新 |

#### 4.1 与 FSDP 的省钱逻辑

FSDP 反向若用 **AllReduce** 规约梯度：每人拿全长梯度（通信 2S(N−1)/N）。用 **RS**：只拿自己那段（S(N−1)/N，**省一半**）——因为参数本来就是分片存的，别人的梯度段对我没用。**"语义上够用的最小原语"是通信优化的第一直觉**（呼应 [《训练与推理系统》第 1 章：训练中的通信](/ai-basics/training-inference/01-training-loop.md#_01-4-训练显存与梯度通信)）。

## 04-3｜AlltoAll：定向重分发

::: info 本单元目标
围绕 **AlltoAll 的定向搬运语义与均衡算法** 建立一条可以复述的因果链。读完后，尝试不看正文用一句话解释它。
:::

AG 复制、RS 规约——第三个原语干的是完全不同的事：**搬家**。

### 5. 语义：按目的地重排，总量守恒

每个 rank 的数据切成 N 块，**第 j 块只发给 rank j**（各 rank 收到的块数、块大小可以不同）：

```text
发送视角（rank 0 的数据按目的地切）：        接收视角（rank 0 收到来自各方的块）：
[→0][→1][→2][→3]                          [←0][←1][←2][←3]
                                              ↑ 每个"来自 j"的块被放进第 j 格
```

对每个 rank 来说：**发送总量 = 接收总量**（数据没有复制、没有减少）——但**内部布局按"目的地"重排了**。如果画成矩阵，AlltoAll 近似一次**转置**：行索引从"内容归属"变成"数据来源"。

#### 5.1 与 AllGather 的本质区别

| | AllGather | AlltoAll |
| --- | --- | --- |
| 语义 | 复制拼装 | 定向搬运 |
| 每 rank 持量 | S/N → **S**（变多） | V → **V**（守恒） |
| 谁拿什么 | 人人拿一样的全量 | 人人拿**不一样的**专属子集 |
| 典型用户 | TP/SP/FSDP | **MoE**、TP↔SP 布局互转 |

### 6. 均衡情况：逐对交换

当每个 rank 发往各方向的量**相等**（均衡），经典算法是**逐对交换（pairwise exchange）**：N−1 轮，每轮 rank r 与 (r XOR k) 互换双方互发的那一块——结构上就是"RD 的舞步、AG 的节奏"。

- 每 rank 总流量 ≈ 发送总量 V（带宽友好）；
- 轮次 N−1（α 项与 Ring 同量级）；
- 也可叠加 2N 分块、多 channel 等流水手段（第 5 章）。

::: tip 均衡是好日子，MoE 不是好日子
本单元的账本全部建立在"每方向等量"上。一旦各方向流量不等（下一单元的 MoE），逐对交换的每轮要对齐**较大方**，账本开始失真——这正是 A2A 成为"最难调优的集合通信"的原因。
:::

## 04-4｜MoE 的 AlltoAll 为什么难

::: info 本单元目标
围绕 **A2A 失衡的根源与缓解路线** 建立一条可以复述的因果链。读完后，尝试不看正文用一句话解释它。
:::

MoE 每个 token 由路由器**动态**决定去哪个专家——而专家分布在不同 rank 上。

### 7. 失衡的链条

```text
路由动态决策 → 各 rank 发往各方向的量不均且不可预测
        ↓
逐对交换的每轮要对齐"较大方"（快的一方在等）
        ↓
同步集合通信：最慢的方向决定整体时长（木桶效应）
        ↓
热点链路 + straggler 双重浪费
```

**为什么同步性放大了伤害？** 集合通信是"全员到齐才散场"的协议：哪怕 7 个方向都发完了，最后一个方向的链路没空出来，全体 rank 都在等——**最慢方向 = 全体耗时**。

#### 7.1 两条缓解路线

**模型侧**（改变流量的分布）：

- **辅助损失 / 负载均衡约束**：训练时惩罚"专家冷热不均"，让路由本身更均匀（详见 [《并行策略》第 1 章：Token 分发](/ai-basics/parallelism/01-moe-expert-parallel.md#_01-3-token-重排与-alltoall)）；
- **容量因子（capacity factor）限流**：每个专家设接收上限，超量 token 直接丢弃——通信变均匀的代价是少量计算被牺牲。

**通信侧**（在失衡下求效率）：

- **等大小块 + padding**：把不等长的发送拆成等大小小块矩阵（通信库喜欢的规整形状），短的一方补零——规整换吞吐，代价是白传 padding 字节；
- **多小块流水 + 多 channel**：把大块拆小流水化，压缩"等待对齐"的空泡（第 5 章的 chunk/channel 正是这里的钥匙）。

### 8. 本章收束：三原语各就各位

```text
AG：复制拼全   ← TP 前向 / SP 前向 / FSDP 取参数
RS：规约分持   ← TP 反向 / SP 反向 / FSDP 梯度
A2A：定向搬运  ← MoE dispatch/combine / 布局互转（难在动态失衡）
```

选原语的第一直觉：**"语义上够用的最小原语"**——要分片结果就别复制全量（RS 而非 AllReduce），要定向搬运就别全员广播（A2A 而非 AG）。算法与拓扑如何进一步托举这些原语，是下一课（《集合通信》收官）的主题。

## 本章总结

> 返回：[模块目录](index.md)

### 把本章串成一条主线

请先合上各单元正文，沿"AG → RS → A2A → MoE 失衡"复述整章；遇到断点时，再回到对应单元查阅。

```text
AG（04-1）：[S/N]→[S] 复制拼全 · Ring 下半场 · TP/SP 前向、FSDP 取参数
        ↓
RS（04-2）：[S]→[S/N] 规约分持 · Ring 上半场 · TP/SP 反向、FSDP 梯度
   （AllReduce = AG + RS：恒等式在场景与账本两层都成立）
        ↓
A2A（04-3）：定向搬运 · 总量守恒 · 逐对交换 · MoE dispatch/combine
        ↓
MoE 失衡（04-4）：路由动态 → 流量不均 → 木桶效应
   缓解：模型侧（均衡约束/限流）+ 通信侧（等块 padding/流水）
```

### 9. 动手练习

#### 练习 1：画 shape 图

4 rank、S=256 MB。分别画出 AllGather、ReduceScatter、（均衡）AlltoAll 三者在"开始/结束"时每个 rank 持有的数据形状与大小，并标注每个原语每 rank 的实际传输量。

#### 练习 2：TP+SP 的前后向通信

设完整激活为 512 MiB，8 卡等分。只看一个前向计算区间，比较一次 Ring AllReduce 和一次 Ring AllGather 加一次 Ring ReduceScatter 的单卡发送量。若后续只需要分片，省掉 AllGather 又能少发多少？

::: details 参考答案
单次 AG 或 RS 发送 512 × 7/8 = 448 MiB。两者合计 896 MiB，与一次 Ring AllReduce 相同。若只需 RS，且后面也不必补 AG，才真正少发 448 MiB。
:::

#### 练习 3：诊断 MoE 瓶颈

一个 8 rank MoE 训练任务，Profiling 显示 A2A 阶段耗时波动巨大（有时 2 ms、有时 15 ms），且各 rank 进入 A2A 的时间几乎相同。给出两条最可能的原因与对应的验证手段。

### 11. 本课小结

- AG 复制拼全、RS 规约分持——Ring AllReduce 的两个半场各自独立成军，支撑 TP/SP/FSDP；
- A2A 是定向搬运：总量守恒、按目的地重排，MoE 的 dispatch/combine 骨架；
- MoE 之难在动态失衡：模型侧调流量分布、通信侧在失衡下求效率；
- 选原语第一直觉：语义上够用的最小原语。

### 参考资料

- [《模型全景》第 1 章：并行与通信总览](/ai-basics/model-overview/01-from-model-to-collective-comm.md#_01-2-并行策略为什么产生通信)
- [《训练与推理系统》第 1 章：训练中的显存与通信](/ai-basics/training-inference/01-training-loop.md#_01-4-训练显存与梯度通信)
- [《并行策略》第 1 章：Token 的 AlltoAll 分发](/ai-basics/parallelism/01-moe-expert-parallel.md#_01-3-token-重排与-alltoall)
- [第 1 章：六大原语卡片](01-collective-semantics-and-cost-model.md#_01-2-六个核心原语的语义卡片)
- [第 2 章：Ring 两阶段手推](02-ring-allreduce-derivation.md#_02-2-第一阶段-reducescatter-轮转)

下一课收官《集合通信》：**拓扑、分层与重叠**——真实集群"机内高速 + 机间低速"的两层世界，以及算法、chunk/channel、重叠如何托举前面所有原语。

---


## 深度参考

- [AllGather](/HCCL-HCOMM/reference/operators/all_gather.md)、[ReduceScatter](/HCCL-HCOMM/reference/operators/reduce_scatter.md)、[AlltoAll/V/VC](/HCCL-HCOMM/reference/operators/all_to_all_v.md) 算子参考：产品支持矩阵、约束与实测算法名。
