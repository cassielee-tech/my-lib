---
title: 昇腾组网心智模型
description: 用"盒子、层、线、形、用法"五个维度建立昇腾集群组网的心智模型：rank、Server、超节点、轨的包含关系，L0～L3 网络层，HCCS、灵衢总线、RoCE、PCIe 链路，Mesh、Clos、Ring 形状，Np、对称、GCD 等规模概念，以及算法名拆解与各代硬件对照。
---

# 昇腾组网心智模型：一张图 + 五个维度

> 返回：[昇腾生态](index.md) · [首页](../index.md) ｜ 资料类型：参考手册（按需查）

> 概念核对日期：2026 年 12 月 15 日。定义取自 HCCL/HCOMM 仓库的源码注释与仓内文档，文中 `hccl/…`、`hcomm/…` 为仓库内路径，行号以当前版本为准。带宽数字是 HCCL 成本模型的标定值，只用于比较相对快慢，不代表链路线速；产品规格以 [昇腾产品全景](/ascend-ecosystem/ascend-product-overview.md) 为准。

## 本章导学

::: tip 本文只记住 3 件事
1. **组网越往上越慢**：机内直连最快，跨机经交换机次之，跨超节点更慢。集合通信算法因此分层执行，尽量把大数据量留在低层。
2. **看到任何组网先问四个问题**：分几层？每层是什么形状？同层各实例是否等大（对称）？不等大时最大公约数（GCD）是多少？
3. **算法名是组网的映射**：`引擎 + 算子 + 执行方式 + 各层算法`。读懂名字，就知道它在哪一层、用什么方式、跑了什么算法。
:::

**建议读法**：先用第 1 节的图建立整体印象，再按第 2～6 节逐个维度查概念表，最后用第 7 节对照各代硬件。源码级细节见第 9 节的延伸阅读。

## 1. 先看一张图

一个 32 卡通信域（32P），由 4 台 8 卡服务器组成：

```mermaid
flowchart TB
    SW["交换机（Spine / Leaf）"]
    subgraph S0["Server 0（框）· 8P"]
        A0["NPU 0"] <--> A1["NPU 1"]
        A1 <--> A2["NPU 2"]
        A2 <--> A3["NPU … 7"]
        A3 <--> A0
    end
    subgraph S1["Server 1（框）· 8P"]
        B0["NPU 0"] <--> B1["NPU 1"]
        B1 <--> B2["NPU 2"]
        B2 <--> B3["NPU … 7"]
        B3 <--> B0
    end
    subgraph S2["Server 2、Server 3（框）"]
        C0["每框 8 张 NPU"]
    end
    S0 <-->|"每张卡一张 RoCE 网卡"| SW
    S1 <-->|"每张卡一张 RoCE 网卡"| SW
    S2 <-->|"每张卡一张 RoCE 网卡"| SW
```

读图三个要点：

| 图上看到的 | 对应概念 | 说明 |
| --- | --- | --- |
| 框内 8 卡两两直连 | **L0**，形状为 **MESH_1D**（一维全互联） | 走 HCCS 链路，不经过交换机 |
| 每张卡出一张网卡接到交换机 | **L1**，形状为 **CLOS** | 走 RoCE，任意两卡可经交换机互通 |
| 整个通信域共 32 张卡 | **32P** | 由 4 个 L0 实例组成，L0 实例大小列表为 `{8, 8, 8, 8}` |

任何组网都可以拆成五个维度来理解：

```mermaid
flowchart LR
    T["一张组网图"] --> D1["① 盒子<br/>谁装着谁"]
    T --> D2["② 层<br/>L0 / L1 / L2 / L3"]
    T --> D3["③ 线<br/>HCCS / 灵衢 / RoCE / PCIe"]
    T --> D4["④ 形<br/>Mesh / Clos / Ring<br/>Np / 对称 / GCD"]
    T --> D5["⑤ 用法<br/>引擎 + 执行方式 + 各层算法"]
```

下面逐个维度展开。

## 2. 盒子：谁装着谁

```mermaid
flowchart TB
    C["AI 集群"] --> SP["超节点 SuperPod"]
    SP --> SV["服务器 Server（框）"]
    SV --> M["模组 Module"]
    M --> N["NPU 卡"]
    N --> D["die"]
    C -.-> R["轨 Rail：各超节点的同号卡<br/>与超节点是交叉关系，不互相包含"]
```

| 术语 | 通俗理解 | 出处 |
| --- | --- | --- |
| **rank** | 参与通信的最小成员，有唯一编号。A2 和 950 一张卡一个 rank；A3 一张卡两个 die，每个 die 是一个 rank | `hccl/docs/zh/user_guide/concepts.md:18`；`hccl/docs/zh/user_guide/cluster_info_config/rank_table_config_a3.md:3` |
| **Server（服务器，俗称"框"）** | 一台服务器，通常是 8 卡或 16 卡。代码注释里的"框内"指的就是 L0 | `hccl/docs/zh/user_guide/concepts.md:13` |
| **模组 Module** | 框内的一部分。正常一框就是一个模组；A2 的 A+X 形态下一框拆成两个模组，两个模组的卡数可以不同 | `hccl/src/ops/op_common/topo_info/topo_host.cc:507` |
| **超节点 SuperPod** | 若干台服务器通过灵衢总线交换设备连成一体 | `hccl/docs/zh/user_guide/concepts.md:16` |
| **Pod** | 有两个含义：`isPod` 指 POD 机型；`POD_NET_LAYER` 指第 1 网络层，在匹配代码里与超节点层同义 | `hccl/src/ops/op_common/inc/alg_param.h:53` |
| **轨 Rail** | 跨超节点的最高网络层，每条轨由各超节点的同号卡组成 | 见 5.4 节 |

两点补充：

- **950 起层级改用网络层表达**：源码注释说明，950 及以上版本 `TopoInfo` 中仅 `userRank`、`userRankSize`、`deviceType` 有效，超节点和服务器的层级信息改由 L0～L2 网络层表达，与 server、module 等概念不再一一对应（`topo_host.cc:53`）。
- **die 是 NPU 内部的物理裸片**。A3 和 950 的每张卡有两个 die，各自有独立的通信端口。

## 3. 层：软件怎么抽象

HCCL 不直接看盒子，而是通过 HCOMM 的 RankGraph 接口查看"网络层"（netLayer）。**通信质量逐层递减**（`hccl/docs/zh/architecture/architecture-brief.md:63`）。

| 网络层 | 典型范围 | 典型链路 | 相对速度 |
| --- | --- | --- | --- |
| **L0**（`SERVER_NET_LAYER`） | 服务器内 | HCCS、UB_MEM 直连 | 最快 |
| **L1**（`POD_NET_LAYER`） | 服务器间，通常即超节点内 | 灵衢总线或 RoCE，经交换设备 | 中 |
| **L2**（`RAIL_NET_LAYER`） | 超节点间，即轨层 | RoCE 等，经交换机 | 慢 |
| **L3** | 更大范围，例如机柜、可用区 | 视机型而定 | 最慢 |

层编号常量见 `alg_param.h:52-54`。HCCL 逻辑拓扑最多 4 级（`HCCL_LOGIC_TOPO_LEVEL_NUM = 4`，`alg_param.h:45`），可探测的物理层级上限为 10（`PHYSICAL_LEVEL_NUM_LIMIT = 10`，`alg_param.h:48`）。

> **层编号以配置文件为准**：L3 的语义在源码注释中没有统一说明，不同机型在配置文件里对层的编号方式也可能不同。

| 术语 | 含义 |
| --- | --- |
| **NetInstance（网络实例）** | 某一层里的一个子网。例如 L0 的实例大小列表 `{8, 8, 8, 8}` 表示 4 个实例，每个 8 卡 |
| **TopoInstance（拓扑实例）** | 带形状的实例，记录它是 1DMesh、CLOS 还是 Ring，以及包含哪些 rank |
| **Fabric** | 对交换或路由组的抽象，与它相连的通信实体两两互通 |
| **Endpoint（端点）** | 一张卡接入某一层网络的通信端口，一个 Node 可以有多个 |
| **Edge 与 Link** | Edge 描述"谁和谁连"，Link 描述"怎么建链"（含两端 Endpoint 与协议） |
| **topoLevelNums** | 实际层数：从低往上数，到第一个只剩 1 个实例的层为止 |

RankGraph 查询接口定义在 `hcomm/include/hccl/hccl_rank_graph.h`，常用的是 `HcclRankGraphGetLayers`、`HcclRankGraphGetRanksByLayer`、`HcclRankGraphGetInstSizeListByLayer`、`HcclRankGraphGetLinks`。

> **LOCAL 与 GLOBAL 两种视图**：只有 `GetInstSizeListByLayer` 能看到同层的兄弟实例（GLOBAL 视图），`GetTopoInstsByLayer` 只能看到自己所在的实例（LOCAL 视图）。判断对称性需要 GLOBAL 视图（`alg_param.h:232`）。

## 4. 线：链路与协议

协议枚举定义在 `hcomm/include/hcomm_res_defs.h:131`。

| 协议 | 语义 | 用在哪 | 成本模型标定带宽（GB/s） |
| --- | --- | --- | --- |
| **HCCS** | 内存语义 | 机内卡间、CPU 与 NPU 之间的高速互联，A2 和 A3 的 L0 | 约 56 |
| **UB（灵衢总线）** | UB_CTP、UBOE 等为网络语义，UB_MEM 为内存语义 | 950 起服务器间和超节点内的互联 | Clos 约 190～225，Mesh 约 74～92 |
| **RoCE** | 网络语义 | 跨服务器，经以太网交换机 | 约 25 |
| **PCIe** | — | A+X 形态下两个 Mesh 之间的连接等低速路径，算法一般不用它做 L0 通信 | 约 20～35 |
| **SIO** | — | 同一封装内两个 die 之间的直连（A3） | 仓内未给出 |

带宽数字出自 `hccl/src/ops/op_common/selector/cost_model.cc:114` 和 `hccl/src/ops/op_common/omnipipe_data_slice_calc.h:27`。**相对速度**：本地拷贝（约 1400）远高于 UB Clos，其后依次是 UB Mesh 和 HCCS，PCIe 与 RoCE 最慢。

| 术语 | 含义 | 出处 |
| --- | --- | --- |
| **UB** | Unified Bus，灵衢总线 | `hcomm/docs/zh/architecture/base_comm/hccp.md:296` |
| **UBOE** | UB over Ethernet，UB 承载在以太网上 | `hcomm/src/base_comm/README.md:369` |
| **CTP / RTP** | Connectionless Transport Plane（无连接传输面）/ Reliable Transport Plane（可靠传输面） | `hcomm/src/base_comm/README.md:368` |
| **URMA** | Unified Remote Memory Access，统一远程内存访问；`AIV_URMA` 展开模式仅支持 950PR 与 950DT | `hcomm/docs/zh/api_ref/comm_mgr_c/data_type_definition/HcclOpExpansionMode.md:21` |
| **Jetty** | UB 协议下的连接资源，类比 RoCE 的 QP | `hccl/docs/zh/architecture/architecture-brief.md:82` |
| **MultiJetty** | 对每个对端建立多条 channel，数据按 Jetty 切片，在多个端口上并发 | `hccl/docs/zh/user_guide/hccl_env/HCCL_ALGO.md:53` |
| **MultiLink** | 每条链路可含多个物理端口，数据按端口数切片到各链路并发 | `hccl/docs/zh/user_guide/hccl_env/HCCL_ALGO.md:51` |

## 5. 形：形状、规模与整齐度

### 5.1 形状

| 术语 | 含义 | 出处 |
| --- | --- | --- |
| **1DMESH** | 卡与卡直连，全互联 | `hcomm/include/hccl/hccl_rank_graph.h:38` |
| **CLOS** | 所有节点经交换机互通，例如胖树结构 | `hcomm/include/hccl/hccl_rank_graph.h:38`；`hccl/docs/zh/user_guide/cluster_info_config/rank_table_config_a5.md:80` |
| **Ring** | 所有 NPU 连成环，每张卡有左手卡和右手卡 | `hccl/docs/zh/user_guide/coll_algo_intro/Ring.md:5` |
| **特殊拓扑枚举** | `COMM_TOPO_910_93`、`COMM_TOPO_310P`、`COMM_TOPO_A2AXSERVER`、`COMM_TOPO_CUSTOM` 等，对应特定机型和自定义拓扑 | `hcomm/include/hccl/hccl_rank_graph.h:38` |
| **`Level0Shape`** | HCCL 对 L0 形状的归类，取值 `MESH_1D`、`CLOS`、`MESH_1D_CLOS` | `hccl/src/ops/op_common/inc/alg_param.h:183` |
| **`TopoType` 特殊枚举** | `8P_RING`、`4P_MESH`、`8P_MESH`、`NP_MESH`（3～8p）等特殊场景 | `hccl/src/ops/op_common/inc/alg_param.h:131` |

`Level0Shape` 的判定规则见 `CalcLevel0TopoShape`（`topo_host.cc:602`）：

| 取值 | 判定条件 | 通俗理解 |
| --- | --- | --- |
| `MESH_1D` | L0 只有一个拓扑实例，且为 1DMESH | 整个 L0 范围内的卡两两直连 |
| `CLOS` | L0 只有一个拓扑实例，且为 CLOS | L0 范围内没有直连，全部经交换机互通 |
| `MESH_1D_CLOS` | L0 有一个覆盖全部 rank 的 CLOS 实例，另有一个 1DMESH 实例 | L0 范围整体经交换机连通，其中一部分卡之间还有直连 |

> **区分 `MESH_1D_CLOS` 与"两级 Mesh + Clos"**：前者是 L0 这一层内部同时存在 Mesh 和 CLOS 两种实例；后者是 L0 为 Mesh、L1 为 Clos 的两层组网，`level0Topo` 取值为 `MESH_1D`。第 1 节的 32P 例子属于后者。

### 5.2 die 分布

`Level0MeshType`（`alg_param.h:189`）描述 L0 链路从卡的哪几个 die 引出，由 `CalcLevel0MeshType`（`topo_host.cc:1245`）计算：

| 取值 | 含义 |
| --- | --- |
| `SINGLE_DIE` | 链路全部从同一个 die 引出 |
| `TWO_DIE_REGULAR` | 两个 die 各引出一部分链路，数量相差 1。典型形态是一个 die 引出 7 条框内 Mesh 链路，另一个 die 引出 8 条跨框 CLOS 链路 |
| `TWO_DIE_NOT_REGULAR` | 两个 die 都有链路，但分布不满足上述规律 |

### 5.3 Np、对称与 GCD

**Np 表示一组里有 N 张 NPU**。8P 是一框 8 卡，32P 是 32 卡。"2 框 16 卡"指 16 卡分成 2 个框，每框 8 卡。配置里 `8P`、`16P`、`72P` 等写法中的数字与 NPU 数量对应。

**对称**指同一层各实例大小相等，**非对称**指不相等。

| 概念 | 含义 | 例子 |
| --- | --- | --- |
| **对称** | 同层各实例等大 | 4 台 8 卡机：L0 实例列表 `{8, 8, 8, 8}` |
| **非对称** | 同层各实例不等大，或各超节点内服务器数不一致 | `{16, 4}`；`{3, 5}` |
| **GCD 打平** | 非对称时取各实例大小的最大公约数，作为最小公共子组，把大实例切成若干等大的小组 | `{16, 4}` 的 GCD 为 4 |

判定代码在 `hccl/src/ops/op_common/algorithm/topo_match/topo_match_two_level.cc:33-86`：

1. 实例列表各元素相等，判定为对称，整个实例作为一组。
2. 不相等则判定为非对称，计算 GCD。内层维度 `d0` 取 GCD，外层维度 `d1` 取总卡数除以 GCD。
3. **GCD 为 1 时无法打平**，该拓扑不被支持，只有 HOSTCPU 引擎例外（`topo_match_two_level.cc:60`）。

**例子**：20 卡的通信域，L0 实例列表为 `{16, 4}`。

```text
GCD(16, 4) = 4
内层维度 d0 = 4              每 4 卡一组
外层维度 d1 = 20 / 4 = 5     共 5 组
rank 2 位于 16 卡实例中的第 2 位，它所在的组为 {0, 1, 2, 3}
```

GCD 还有两个用途：

| 用途 | 规则 | 出处 |
| --- | --- | --- |
| **退化标记** | 层数大于 1 且 L0 实例大小的 GCD 为 1 时，Mesh 没有意义，置 `Level1Nhr` 为 true，退化为单级 NHR | `topo_host.cc:665` |
| **计算框数** | 框数等于总卡数除以 GCD。16 卡且 GCD 为 8 时框数为 2，即 2 框 16 卡 | `hccl/src/ops/op_common/selector/auto_selector_base.cc:169` |

### 5.4 分轨组网

普通组网的最高层只有一个实例，覆盖全部 rank。分轨组网的最高层有多个实例，每个实例叫一条**轨**，每条轨由各超节点里的同号卡组成。

| 要点 | 说明 | 出处 |
| --- | --- | --- |
| 轨层判定 | 至少三个网络层，服务器层和超节点层都有多个实例，且最高层有多个实例时，最高层为轨层 | `hccl/src/ops/op_common/inc/alg_param.h:204` |
| 轨的组成 | 二级算法下，内层为整个超节点，外层为跨超节点的同号卡 | `hccl/src/ops/op_common/algorithm/topo_match/topo_match_base_v2.cc:746` |
| 约束 | 轨数不超过 16，各轨等大，每条轨包含完整的算法列 | `hccl/src/ops/op_common/algorithm/topo_match/topo_match_base_v2.cc:593` |
| 与超节点的关系 | 两者交叉，不存在谁包含谁 | `hccl/src/ops/op_common/inc/alg_param.h:244` |

文档里对应的说法是"Server 间同号卡通过交换机互联"（`hccl/docs/zh/user_guide/coll_algo_intro/Pipeline.md:5`）。

## 6. 用法：算法名怎么读

```text
Aicpu  +  ReduceScatter  +  Sequence  +  Mesh   +  NHR
引擎        算子              执行方式      L0 算法    L1 算法
```

算法名由 `AlgAttrsRegistry::ParseAlgName` 解析：先按前缀取引擎，再取算子类型，然后剥离最多两段执行方式，剩余部分对算法类型表做最长匹配（`hccl/src/ops/op_common/selector/alg_attrs_registry.cc:54`）。名字不符合规范时，算法不会被选中。

### 6.1 引擎：在哪个硬件上执行

引擎枚举为 `OpExecuteConfig`（`alg_param.h:148`）。

| 算法名前缀 | 枚举值 | 执行硬件 | 适用场景 |
| --- | --- | --- | --- |
| `Aicpu` | `AICPU_TS` | AI CPU，即 NPU 内的控制核 | 大数据、高带宽，不占计算核 |
| `Aiv` | `AIV` | Vector Core | 小数据、低延迟，但占用计算核 |
| `AivUrma` | `AIV_URMA` | Vector Core，采用 URMA 协议 | 仅 950PR 与 950DT |
| `CcuMS` | `CCU_MS` | CCU，经 CcuBuffer 读写内存 | 950 起；资源不足时回退到 `CcuSched`，再回退到 `AICPU_TS` |
| `CcuSched` | `CCU_SCHED` | CCU 作为调度器，向 UB 引擎下发任务，内存到内存直传 | 950 起 |
| `Dpu` | `HOSTCPU` | Host DPU，在宿主机侧搬运数据 | 最高层端点在 Host 的组网 |

CCU 是 Collective Communication Unit（集合通信加速单元），位于 IO Die 上。各引擎的详细介绍见 [通信引擎](/HCCL-HCOMM/reference/engines/)。

### 6.2 执行方式：各层怎么编排

| 名称 | 含义 |
| --- | --- |
| **Sole** | 单算法执行器，只运行一个模板、一层拓扑 |
| **Sequence** | 顺序执行器，先 L0 再 L1（再 L2），逐层串行 |
| **Concur** | 并发执行器，同一层内两种算法同时执行，例如一部分数据走直连 Mesh，另一部分走上行 CLOS |
| **Parallel** | 两维并行执行器，数据切两份，两个维度同时执行不同算法，下一步互换 |
| **PipeLine** | 流水线执行器，在二维或三维网格上交替执行，让快轴和慢轴重叠 |
| **StrictOrdered** | 严格保序执行器，归约顺序固定，用于确定性计算 |

出处：`hccl/docs/zh/user_guide/hccl_env/HCCL_ALGO.md:24-32`。

### 6.3 单层算法：一层内部怎么收发

| 名称 | 全称 | 特点 |
| --- | --- | --- |
| **Mesh** | — | 每个 rank 与其余所有 rank 直连，一步完成，时延最优 |
| **NHR** | Nonuniform Hierarchical Ring，非均衡层次环 | 通信步数为 ⌈log₂N⌉，N 不是 2 的幂也不增加通信量 |
| **RHD** | Recursive Halving-Doubling，递归折半倍增 | 对数步数。RHD 支持非 2 的幂的规模，HD 要求层内规模是 2 的幂 |
| **NDA** | NPU Direct RDMA Async | NPU 直接驱动网卡的变体，用于 UBX 机型的 Host 直驱网卡场景 |
| **Mesh2Die** | — | 端口分布在两个 die 上的 Mesh，按 die 分组并发执行后汇总 |
| **Ring** | — | 沿环逐卡传递 |

出处：`hccl/docs/zh/user_guide/coll_algo_intro/` 下的 `Mesh.md`、`NHR.md`、`RHD.md`、`Ring.md`，以及 `hccl/docs/zh/user_guide/hccl_env/HCCL_ALGO.md:39-56`。

### 6.4 选路流程

一次集合通信调用的算法选择过程如下（`hccl/src/ops/op_common/selector/selector_engine.cc`）：

```text
计算拓扑信息 topoInfo
  → 按引擎候选过滤
  → 按拓扑匹配过滤（TopoMatch：把通信域拆成逐层子通信域）
  → 计算每个候选算法的 cost
  → 选择 cost 最小的算法
  → executor 按算法名编排各层 template
  → template 在对应引擎上执行收发与归约
```

| 角色 | 职责 |
| --- | --- |
| **selector** | 根据拓扑、数据量和引擎，为每次调用选出一个算法名 |
| **executor** | 把通信域拆成逐层子通信域，申请资源，编排 template 的执行顺序 |
| **template** | 实现某一层算法的最小执行单元，决定与谁通信、搬运哪些数据切片 |

## 7. 各代硬件对照

| 代际 | 常见整机 | 一框规模 | rank 与卡 | 机内连线 | 典型层数 | 特点 |
| --- | --- | --- | --- | --- | --- | --- |
| **A2（910B）** | Atlas 800T A2 | 8 卡 | 一卡一 rank | HCCS 全互联 | 2 级：L0 机内，L1 机间 RoCE | 存在 A+X 模组形态，一框两个模组 |
| **A3（910_93）** | Atlas 900 A3 SuperPoD、Atlas 800 A3 | 8 张 NPU，每张 2 个 die | 每个 die 一个 rank，一框 16 个 rank | SIO 与 HCCS 混合 | 3 级：增加 L2 超节点间 | 超节点模式；支持借轨 |
| **A5（950PR、950DT）** | Atlas 950 SuperPoD、Atlas 850E、Atlas 650E | 单服务器 1～64 张 NPU | 一卡一 rank | 灵衢总线 | 多层，由拓扑文件描述 | CCU 加速；层级用 L0～L2 网络层表达 |
| **Atlas 训练系列（910）** | — | 4 卡一组 | 一卡一 rank | — | — | 0～3 卡与 4～7 卡分属两个组网 |

出处：`hccl/docs/zh/user_guide/cluster_info_config/` 下的 `rank_table_config_a2.md`、`rank_table_config_a3.md`、`rank_table_config_a5.md`，以及 `hccl/docs/zh/user_guide/constraints.md:56`。整机规格见 [昇腾产品全景](/ascend-ecosystem/ascend-product-overview.md)。

## 8. 容易混淆的概念

| 概念 A | 概念 B | 区别 |
| --- | --- | --- |
| **分轨组网** | **借轨通信** | 分轨是组网形态，最高层有多条轨。借轨是 A3 的故障备份机制：一张卡的网卡故障时，改用同一 NPU 另一个 die 的网卡 |
| **对称组网** | **对称内存** | 对称组网指同层各实例等大。对称内存是各 rank 通信缓冲区虚地址相同的内存特性，与组网无关 |
| **Pod 机型** | **Pod 网络层** | `isPod` 是硬件形态；`POD_NET_LAYER` 是第 1 网络层 |
| **rank** | **NPU 卡** | A2 和 950 一一对应；A3 一张卡两个 die，每个 die 是一个 rank |
| **`MESH_1D_CLOS`** | **两级 Mesh + Clos** | 前者是 L0 内部同时有 Mesh 和 CLOS 实例；后者是 L0 为 Mesh、L1 为 Clos 的两层组网 |
| **RankGraph 的 Edge** | **RankGraph 的 Link** | Edge 描述"谁和谁连"，Link 描述"怎么建链" |

> **仓内未展开全称的缩写**：UBX 是一种机型，源码注释写作"UBX 机型（350L）"（`hccl/src/ops/op_common/inc/alg_param.h:361`）；SIO 是同封装 die 间的直连链路协议。

## 9. 延伸阅读

**本知识库**

- [集群组网总览](/HCCL-HCOMM/reference/overview/cluster-networking-overview.md)：RankGraph 模型与配置文件字段映射。
- [层次化混合组网](/HCCL-HCOMM/reference/topology/hierarchical-hybrid-network.md)：Module、Server、SuperPod 多级嵌套，以及层级拓扑匹配器。
- [L0-L1-L2 分级原理](/HCCL-HCOMM/reference/overview/l0-l1-l2-grading-principles.md)：各算子的分级编排。
- 组网形态：[单机内部](/HCCL-HCOMM/reference/topology/intra-node.md)、[RoCE 集群](/HCCL-HCOMM/reference/topology/roce-cluster.md)、[UB 超节点](/HCCL-HCOMM/reference/topology/ub-supernode.md)、[多平面网络](/HCCL-HCOMM/reference/topology/multi-plane-network.md)。
- 协议与传输：[HCCS 与 PCIe](/HCCL-HCOMM/reference/protocols/hccs_pcie.md)、[UB 网络](/HCCL-HCOMM/reference/protocols/ub-network.md)、[RoCE 与 RDMA](/HCCL-HCOMM/reference/protocols/roce_rdma.md)。
- 算法：[NHR](/HCCL-HCOMM/reference/algorithms/nhr.md)、[RHD 递归倍增](/HCCL-HCOMM/reference/algorithms/rhd-recursive-doubling.md)、[FullMesh](/HCCL-HCOMM/reference/algorithms/fullmesh.md)、[算法选择](/HCCL-HCOMM/reference/algorithms/algo_selector.md)。
- [《集合通信》第 5 章：拓扑、分层与重叠](/collective-comm/05-topology-hierarchy-and-overlap.md)：平台无关的分层通信原理。

**HCCL/HCOMM 仓库**

- `hccl/docs/zh/user_guide/concepts.md`：术语表。
- `hccl/docs/zh/architecture/architecture-brief.md`：RankGraph 拓扑模型与通信引擎。
- `hccl/docs/zh/user_guide/hccl_env/HCCL_ALGO.md`：算法命名、层级与显式配置。
- `hccl/docs/zh/user_guide/coll_algo_intro/`：各算法原理。
- `hccl/src/ops/op_common/inc/alg_param.h`：`TopoType`、`Level0Shape`、`Level0MeshType`、`NetLayerDetails`、`PhysicalLevelInfo` 等结构。
- `hccl/src/ops/op_common/topo_info/topo_host.cc`：拓扑形状、对称性、NHR 退化标记的计算。
- `hccl/src/ops/op_common/algorithm/topo_match/`：层级拓扑匹配器。

## 10. 小结

- **盒子**：`AI 集群 ⊃ 超节点 ⊃ 服务器 ⊇ 模组 ⊃ 卡 ⊃ die`；轨与超节点交叉。A3 上每个 die 是一个 rank。
- **层**：L0 机内、L1 服务器间、L2 超节点间，通信质量逐层递减。
- **线**：HCCS 和 UB_MEM 是内存语义，UB 和 RoCE 是网络语义。相对速度从快到慢为 UB Clos、UB Mesh 与 HCCS、PCIe 与 RoCE。
- **形**：1DMESH 是直连，CLOS 是经交换机，Ring 是环。`MESH_1D_CLOS` 指 L0 内同时存在 Mesh 和 CLOS 两种实例。
- **整齐度**：对称指同层各实例等大；非对称时用 GCD 切成等大子组，GCD 为 1 则无法打平。
- **用法**：算法名等于引擎、算子、执行方式和各层算法的组合。

::: tip 数据使用说明
本文用于建立组网的概念框架。带宽数字是成本模型的标定值，各机型支持的卡数、层数和链路以对应版本的 CANN 文档和配置文件为准。
:::

---

[← 返回昇腾生态](index.md) · [进入昇腾平台 →](platform/) · [进入 HCCL & HCOMM →](/HCCL-HCOMM/)

