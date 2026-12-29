# 第 6 章｜Prefill/Decode 调度与推理指标

## 本章导学

**首字出来得快，后续输出为什么还会卡？**

一个请求在第 120 ms 收到首个 Token，在第 320 ms 收到第 11 个 Token。首个 Token 之后只有 10 个间隔，平均每个间隔 20 ms。**首 Token 延迟和后续生成速度描述的是两段不同的等待。**

## 本章单元

- [06-1　怎样从请求时间戳计算 TTFT、TPOT 和整体吞吐量？](#_06-1-三指标与两种负载)
- [06-2　将长提示分块后，正在生成的请求能获得什么机会？](#_06-2-混跑干扰与-chunked-prefill)
- [06-3　分开部署 Prefill 和 Decode 后，KV 搬运成本怎么算？](#_06-3-pd-分离-分而治之)
- [06-4　如何判断多卡通信是否落在生成的关键路径上？](#_06-4-推理通信的账本与专栏收官)
- [本章总结与自测](#本章总结)

## 这一课在整条路线中的位置

```text
第 3 章（选修）：TTFT/TPOT 定义与 Decode 的延迟敏感
第 5 章：连续批——两种负载开始同批混跑
        ↓
本章：混跑干扰 → Chunked Prefill → PD 分离（终局）
        ↓
推理通信：与训练通信互补的另一半场景（回扣《集合通信》《昇腾平台》）
```

---

[开始单元 06-1 →](#_06-1-三指标与两种负载)

## 06-1｜三指标与两种负载

### 1. 三个指标

沿用[第 3 章](03-inference-and-kv-cache.md#_03-4-推理指标、服务与通信)的请求时间线。除首 Token 等待、平均生成间隔和吞吐量外，定位卡顿时还要看每一个输出间隔。

| 指标 | 定义 | 由谁决定 |
| --- | --- | --- |
| **TTFT**（Time To First Token） | 发起请求到收到首个 Token | 排队、输入处理、Prefill、采样与返回 |
| **TPOT**（Time Per Output Token） | 单次请求首 Token 之后，平均每个输出 Token 的耗时 | Decode 的平均节奏 |
| **ITL**（Inter-Token Latency） | 两个相邻输出 Token 到达的时间差 | 单次停顿及长尾 |
| **输出吞吐量** | 统计窗口内返回的 Token 总数除以窗口时长 | 并发、批大小、请求分布与调度 |

若逐个记录 N 个输出 Token 的到达时间，N 大于 1 时，`TPOT = (最后一个到达时刻 − 第一个到达时刻) / (N − 1)`。只有一个输出 Token 时没有可计算的间隔。TTFT 还包括请求排队和首个 Token 到达前的其他开销。

### 2. 两种负载的性格

[第 3 章 03-1](03-inference-and-kv-cache.md#_03-1-生成循环、prefill-与-decode) 埋的伏笔，用 [《单卡执行系统》05 章的 Roofline](/ai-basics/single-card/05-flops-bandwidth-and-roofline.md#_05-2-roofline-模型-一条线看清瓶颈) 彻底说清：

| | Prefill | Decode |
| --- | --- | --- |
| 输入形态 | 整段 prompt 一次算（大矩阵 GEMM） | batch 个 token 逐个算（GEMV 形态） |
| 算术强度 | 高（每个权重元素被大量 token 复用） | **极低**（每个权重只被 1 个 token 用一次） |
| 瓶颈 | **Compute-bound**（屋顶区） | **Memory-bound**（山坡区：每步读全部权重） |
| 时间尺度 | 一次几十~几百 ms | 每步几~几十 ms，连续几百步 |

一句话：**Prefill 是"搬一批货"，Decode 是"每天摸一遍所有货架"**——前者恨 GPU 不够快，后者恨带宽不够大，**两者的最优配置（batch 大小、算子选择、甚至硬件配比）完全相反**。

::: tip 制约的根源
第 5 章的连续批让两种负载**同批混跑**——吞吐上去了，但"一山二虎"的矛盾种下了：Prefill 的几百毫秒大计算一旦插入，Decode 的每步节拍立刻被打乱。这正是下一单元的课题。
:::

## 06-2｜混跑干扰与 Chunked Prefill

### 3. 干扰是双向的

连续批的混跑现场，两种负载互相踩脚：

**长提示可能拖慢正在生成的请求**。假设同一设备连续处理一个 32K Token 的 Prefill，期间没有调度 Decode。流式输出就会出现一次很长的间隔。即便单次请求的 TPOT 看起来正常，用户也能感到这次停顿。

**Decode 伤害 TTFT**：反过来，若调度偏向 Decode（小步快跑优先），新请求的 Prefill 一直排不上队——首字延迟飙升，用户对着"正在输入…"转圈。

```text
时间线（混跑）：
decode 步群: ██ ██ ██ ████████████████ ██ ██   ← 中间被 prefill 堵死
                ↑ 32K prefill（几百 ms）↑       ITL 毛刺！
```

### 4. Chunked Prefill：把大单切小

**手段**：把长 Prefill 切成固定大小的块（如 512~2048 token/块），**逐块穿插**进 Decode 步群之间：

```text
切块后：
decode: ██ ██ ██ ████ ██ ██ ████ ██ ██    ← 节拍恢复
prefill:   ····[块1]····[块2]····[块3]    ← 分次喂入
```

- Decode 每两次步进之间最多插一个块——**ITL 毛刺从"几百 ms"压到"一个块的时长"**（几十 ms 级）；
- Prefill 总计算量不变，只是**化整为零**——吞吐几乎不损失；
- 块大小是可调的旋钮：块大 → Prefill 效率高（大 GEMM）但毛刺大；块小 → 节拍顺但 Prefill 的算力利用率掉——**又一个熟悉的粒度权衡**（与 [《集合通信》05-3 的 Chunk](/collective-comm/05-topology-hierarchy-and-overlap.md#_05-3-chunk-与-channel-拆小、铺满) 同一个思想：拆小换平滑）。

::: warning 仍需共享设备
切分后，两种负载仍共享设备。若长输入持续挤占生成阶段的执行机会，还可考虑把两个阶段放在独立的设备池中。
:::

## 06-3｜PD 分离：分而治之

### 5. 架构：两个池 + 一条传输带

**PD 分离（Prefill/Decode Disaggregation，DistServe 等提出）**：把两种负载部署到**独立的实例池**：

```text
          ┌── Prefill 池 ──┐         ┌── Decode 池 ──┐
请求 ───► │ compute-bound  │  KV 传输 │ memory-bound  │ ───► 逐 token 流出
          │ 配置：大算力    │ ──────► │ 配置：大带宽/显存│
          │ 独立扩容       │  P2P 大块 │ 独立扩容       │
          └────────────────┘         └───────────────┘
        TTFT 在这里决定              TPOT 在这里决定
```

三个结构性收益：

1. **指标解耦**：TTFT 由 Prefill 池的排队+计算决定，TPOT 由 Decode 池的步进决定——**各自独立扩容**（TTFT 高就加 Prefill 卡，TPOT 高就加 Decode 卡），不再互相拆台；
2. **配置各得其所**：Prefill 池按 compute-bound 优化（大 batch、大 GEMM 算子），Decode 池按 memory-bound 优化（KV 显存配比、低延迟 kernel）——"一山二虎"变"两山二虎"；
3. **解码批更纯**：Decode 池里没有 Prefill 插队，节拍天然平稳。

### 6. 代价：KV 传输的账

Prefill 实例与 Decode 实例分开部署后，如果后者没有可复用的前缀，需要传入该请求已有的 KV。按[第 5 章](05-inference-engine-and-kv-cache.md#_05-3-paged-attention-kv-cache-分页)的两个例子，32,768 个 Token 对应 16 GiB 或 4 GiB。这里假设全量交接一次，不做压缩。

**先用有效带宽估算传输时间**。若聚合有效带宽为 20 GiB/s，传 16 GiB 需要 0.8 s，传 4 GiB 需要 0.2 s。两者的隐藏维和上下文长度可以相同，区别在于 KV 头数。

::: tip 这段时间会影响哪个指标？
看交接发生在哪个时刻。若首个 Token 必须等传输结束才能返回，它会影响 TTFT。若首个 Token 已经返回，后续生成还要等缓存就绪，首个输出间隔可能变长。可以重叠的部分要从请求时间线上核实。相关链路见[昇腾平台第 0 章](/ascend-ecosystem/platform/00-intro-to-ascend-and-cann.md#_0-1-cann-软件栈与模型执行路径)。
:::

**什么时候值得分离**：负载 TTFT/TPOT 要求都高（同时长 Prefill 与严格 TPOT SLO）、集群规模够大（两个池都养得起）——小集群单池 + Chunked Prefill 通常更省。

## 06-4｜推理通信的账本与专栏收官

### 7. 推理通信的完整版图

把本专栏（第 3/5/6 章）出现的推理通信与训练通信并排放好——这是给 HCCL 岗位的交接清单：

| 维度 | 训练通信 | 推理通信 |
| --- | --- | --- |
| 典型流量 | 梯度 AllReduce（GB 级、每步一轮） | ① TP/EP 每层小集合（MB 级、每 token 一轮）② PD 的 KV 大块 P2P（GB 级、每请求一次） |
| 频率/时机 | 低频、可与反向重叠 | ① 极高频、在关键路径（每字都过）② 低频、可与新请求并行 |
| 敏感指标 | **带宽**（β 主导） | ① **延迟**（α 主导，[《集合通信》03 章](/collective-comm/03-tree-rd-and-algorithm-selection.md#_03-3-选型地图-大小消息的分界线)的小消息区）② 带宽 |
| 算法偏好 | Ring（大消息） | ① Tree/低轮次（小消息）② 大块直传/分层 |

三行结论：

1. **Decode 的 TP 通信与训练 TP 同构**，但消息更小、频率更高——训练里"够快"的算法（如 Ring）在 Decode 的 5 ms 步预算里可能太慢，小消息算法（低轮次的 Tree 族）反而合适（[HCCL 源码 5](/HCCL-HCOMM/source-study/05-algorithms-and-selector.md) 的选型维度）；
2. **PD 的 KV 传输是新增形态**——大块、点对点、延迟宽容但带宽饥渴，正好落在机间高速链路（分层传输）的甜区（[《集合通信》05 章](/collective-comm/05-topology-hierarchy-and-overlap.md#_05-2-分层算法-先内后外)的分层思想）；
3. **重叠逻辑两处成立**：KV 传输与后续请求 Prefill 并行、Decode 通信与算子执行交叠（[《单卡执行系统》07-4](/ai-basics/single-card/07-stream-event-and-async-execution.md#_07-4-重叠的艺术-让设备闲不下来) 的三条件不变）。

### 8. 专栏收官：训练与推理的两张全景图

《训练与推理系统》六讲至此收齐。两张最小全景图带走：

```text
训练：数据 → 前向 → 反向（梯度桶就绪即 AllReduce，与反向重叠）→ 更新
      显存账本：P+G+O 三大件（Offload/累积/重计算腾挪）

推理：请求 → 调度（连续批）→ Prefill（compute-bound）⇄ Decode（memory-bound，
      分页 KV + 前缀复用 + 迭代级混跑）→ 逐 token 流出
      指标三角：TTFT / TPOT / 吞吐（分块控制单次阻塞，PD 分离需考虑 KV 传输）
```

**给主线的三句话**：训练的通信是"梯度的民主"（全员取平均），推理的通信是"token 的接力"（每层传递、每步累积）；前者要带宽与重叠，后者要延迟与分层——**HCCL 的完整战场，一半在训练，一半在推理**。

## 本章总结

> 返回：[模块目录](index.md)

### 把本章串成一条主线

::: details 如果 10 个间隔中有一次停了 110 ms，平均值仍可能是 20 ms 吗？
可以。其余 9 个间隔各为 10 ms，总计仍是 200 ms。要定位卡顿，应检查单次间隔和对应时间线，看看是否插入了长提示处理、排队或 KV 搬运。只看平均值无法定位这一次停顿。
:::

```text
指标（06-1）：TTFT（排队+Prefill）· TPOT（Decode 步进）· 吞吐
   两种负载性格相反：Prefill compute-bound ⇄ Decode memory-bound
        ↓
干扰（06-2）：混跑双向伤害——长 Prefill 拉长 ITL / Decode 挤 TTFT 排队
   Chunked Prefill：大单切块穿插——毛刺压平，矛盾仍在
        ↓
分离（06-3）：两个池可独立扩容，仍需核对 KV 传输和排队
   代价 = 实际交接的 KV 字节数 ÷ 有效带宽，另查排队与重叠
        ↓
版图（06-4）：推理通信两类流量——每层小集合（α 主导）+ KV 大块 P2P（β 主导）
   与训练通信（梯度 AllReduce、可重叠）互补 → HCCL 完整战场
```

### 9. 动手练习

#### 练习 1：毛刺测算

Decode 步长 20 ms，混入一个 32K Prefill（约 400 ms）。计算单个输出间隔（ITL）可能增加的时间（未切块 / 切成 2048 token 块两种情况），并说明块大小旋钮的两个方向各牺牲什么。

#### 练习 2：KV 传输账

沿用上一章练习中的 80 层、8 个 KV 头、每头 128 维、BF16。单次交接 16,384 个 Token 的全部 KV。若聚合有效带宽为 20 GiB/s，能否满足 200 ms 的交接预算？

::: details 核对传输时间
每个 Token 共 320 KiB，整次传输 5 GiB。只算数据传输就需 `5 / 20 = 0.25 s`，超过预算 50 ms。若数据量固定且不考虑其他开销，至少需要 25 GiB/s 的有效带宽。
:::

#### 练习 3：架构决策

三个场景各选"单池混跑 + Chunked Prefill"还是"PD 分离"：① 小团队 8 卡服务内部工具，负载轻；② 对外 API，TTFT SLO 500 ms 且 TPOT SLO 50 ms，长系统提示；③ 多租户大集群，负载波动大。

### 11. 专栏验收清单

《训练与推理系统》六讲收官。对照验收：

- [ ] 能算 7.5B 的训练显存账并说明梯度 AllReduce 的时机与重叠（[第 1-2 章](01-training-loop.md)）
- [ ] 能解释 Prefill/Decode 差异与 KV Cache 账（[第 3 章](03-inference-and-kv-cache.md)）
- [ ] 能说清连续批、分页、前缀复用各自消灭什么（[第 5 章](05-inference-engine-and-kv-cache.md)）
- [ ] 能用 Roofline 解释两种负载并给出调度/分离决策（本章）
- [ ] 能把训练与推理的通信需求对到《集合通信》的原语与算法版图（本章 06-4）

### 参考资料

- [DistServe 论文：Disaggregating Prefill and Decoding](https://arxiv.org/abs/2401.09670)
- [Sarathi-Serve 论文：Chunked Prefill 调度](https://arxiv.org/abs/2403.02310)
- [第 3 章：推理与 KV Cache](03-inference-and-kv-cache.md) 与 [第 5 章：推理引擎](05-inference-engine-and-kv-cache.md)
- [《单卡执行系统》05 章：Roofline](/ai-basics/single-card/05-flops-bandwidth-and-roofline.md#_05-2-roofline-模型-一条线看清瓶颈)
- [《集合通信》05 章：分层与重叠](/collective-comm/05-topology-hierarchy-and-overlap.md#_05-2-分层算法-先内后外)

下一专栏进入 **《并行策略》**：从 MoE 与 Expert Parallel 开始，把“切张量 → 产生什么通信”逐条推导出来。

---