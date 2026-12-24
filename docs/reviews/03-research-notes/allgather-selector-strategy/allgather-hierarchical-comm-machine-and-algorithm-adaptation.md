# AllGather 分级通信：机型与算法适配

> 返回：[研究合集](index.md) · [实战复盘](/reviews/)

> 研究对象：`cann/hccl`（HEAD `66b4970b`，分支 `feature/sym-costmodel-agv-reduce`）+ `cann/hcomm`（HEAD `7e1e47baf`，分支 `master`），2026-12-02。
> 可视化决策图：[`allgather-hierarchical-path-decision.html`](../../../public/files/allgather-selector/allgather-hierarchical-path-decision.html)（按机型分区的完整选路图，可离线打开/打印）。
> 范围：`hccl/src/ops/all_gather`、`hccl/src/ops/op_common`、`hcomm/src/legacy/ascend910`、`hcomm/src/legacy/ascend950`。
> 方法：双仓代码静态阅读 + 6 路并行取证 + 2 路对抗校验；关键结论均附 `file:line`。
> 本文与同目录 `index.md` 互补：`index.md` 讲 hccl 新流程的选路机制与 cost model 边界，本文讲“机型 → 代码路径 → 分级 → 算法”的完整适配关系。

## 0. 结论速览

1. **AllGather 当前有三条代码路径**，不是一个选择器管所有机型：
   - **hccl 新 ops_v2**：`hccl/src/ops`，只在 A5/A6（Ascend 950PR/950DT、同代 350/350L UBX、Ascend 960）且 HCOMM≥9.0 时启用。
   - **hcomm ascend950 V2**：`hcomm/src/legacy/ascend950`，A5/A6 的“旧流程兼容”实现；当入口走 `HcclAllGatherInner` 且 SOC 为 950/350/960 时启用。
   - **hcomm ascend910 V1**：`hcomm/src/legacy/ascend910`，A2（910B）/A3（910_93）/910/310P 的实现。
2. **“仓外 legacy”不是一个东西，是两棵树**：`legacy/ascend910` 是 A2&A3 兼容代码，`legacy/ascend950` 是 A5 旧流程兼容代码；两棵树都“不承接新特性”（`hcomm/AGENTS.md:50`、`hcomm/docs/zh/architecture/architecture-brief.md:252`）。
3. **A2/A3 的分级 AllGather 现在可以给出具体代码证据**（以前只能写“仓外不可验证”）：
   - A2：`AllGatherMeshExecutor` 等执行 Level0（Server 内 Mesh）+ Level1（Server 间 Ring/NHR/NHR_V1/NB/HD）两级。
   - A3：多超节点时执行 Level0（Server 内）+ Level1（超节点内）+ Level2（超节点间）三级；单超节点时 L2 被跳过，实际为 2 级；单 Server 时只剩 L0。执行顺序为 L2→L1→L0。
4. **950/960 新流程的算法按拓扑字段选择**，显式按设备类型限定的只有两个：950 的 `AivUrmaAllGatherSequenceMeshConcurMesh`、960 的 `CcuSchedAllGatherSoleMeshConcur`。
5. hcomm V2 的算法池与 hccl 新流程**不同名、不同实现**：V2 用 `InsAllGather*` / `CcuAllGather*` / `AivAllGatherMesh1D`，且最多 2 个 AlgHierarchy 层；hccl 新流程用 `AicpuAllGather*` / `CcuSchedAllGather*` 等，支持 3 级。
6. 当前 hccl 新流程共 **37 个唯一 AllGather 算法名**：16 AICPU + 12 CCU + 1 AIV + 1 AIV_URMA + 7 DPU。

## 1. 口径：三个不能混用的量

| 口径 | 含义 | 代码位置 | 说明 |
|---|---|---|---|
| `topoLevelNums > 1` | 物理拓扑分级层数 | `hccl/src/ops/op_common/topo_info/topo_host.cc:1067` | 按 `netLayers` 逐层 +1，遇到某层 `netInstNumOfLayer==1` 立即停止。L0 单实例=1；L0 多实例且 L1 单实例=2；L0/L1 多实例且 L2 单实例=3；上限 4。 |
| `AlgHierarchyInfoForAllLevel` 的 level 数 | 算法**执行**分层数（level0/level1/level2） | `hccl/src/ops/op_common/inc/alg_param.h:628`；`op_common.cc:1634` | 由 `TopoMatchOneLevel/TwoLevel/ThreeLevel` 与算法名解析出的 `algoTypes.size()` 决定，**不等同于 `topoLevelNums`**。 |
| `netLayerNum > 1` | rank graph 返回的网络层个数 | `hccl/src/ops/op_common/topo_info/topo_host.cc:1029` | 可能大于 `topoLevelNums`（如 `netLayers={0,3}` 且 L0 单实例时，`topoLevelNums=1` 而 `netLayerNum=2`）。 |

**典型反例（名字会骗人）**：

> hcomm V2 的选择器使用 `topoInfo.levelNum`，语义与 hccl 的 `topoLevelNums` 相同；但 hcomm V2 的 `TopoMatch` 只建 Level0/Level1 两层，所以 `levelNum` 可以大于算法执行层数。

- hccl：`AicpuAllGatherParallelNHRNHR` 物理资格 3 级，但注册的 topoMatch 是 `TopoMatchTwoLevel`，只执行 2 个算法层（`hccl/src/ops/all_gather/algorithm/executor/ins_v2_all_gather_parallel_executor.cc:811`）。
- hccl：UBX 的 `CcuSchedAllGatherPipeLineMeshNHR`、`AicpuAllGatherParallelMeshNHRMultiJetty` 等 `maxTopoLevelNum=1`，但 topoMatch 为 `TopoMatchTwoLevel`，在单个物理 L0 内做 2 层执行（`ins_v2_all_gather_omnipipe_2d_executor.cc:497`）。
- hcomm V2：`InsAllGatherParallelNHRNHR` 名字是 NHR+NHR，但注册模板是 `InsTempAllGatherMesh2D + InsTempAllGatherNHR`，以注册代码为准（`hcomm/src/legacy/ascend950/service/collective/alg/coll_alg_factory/alg_executor/ins_alg_executor/all_gather/ins_all_gather_parallel_executor.cc:505`）。

## 2. 入口决策树与“仓外 legacy”

### 2.1 hccl 入口

```cpp
// hccl/src/ops/all_gather/all_gather.cc:28
if (GetHcommVersion() < CANN_VERSION(9, 0, 0)) {
    return HcclAllGatherInner(...);          // 旧入口
}
bool isOutPlace = false;
CHK_RET(IsOutPlaceDevice(isOutPlace));       // 仅 950/960 为 true
if (!isOutPlace) {
    return HcclAllGatherInner(...);          // A2/A3/910/310P
}
// 950/960 + HCOMM>=9.0 → hccl 新 ops_v2
```

### 2.2 hcomm 分流

`HcclAllGatherInner` 在 `hcomm/src/legacy/ascend910/framework/op_base/src/op_base.cc:2410`，先执行（仅 host 构建，`!HCCD && !CCL_KERNEL_AICPU`）：

```cpp
// hcomm/src/legacy/ascend910/framework/common/src/host/param_check_basic_v2.h:18
bool isSupportV2 = false;
hrtGetHcclV2Support(&isSupportV2);
if (isSupportV2) {
    return HcclAllGatherV2(...);             // legacy/ascend950 V2
}
// 否则走 V1 AllGatherOperator（legacy/ascend910）
```

`hrtGetHcclV2Support` 只对以下 SOC 返回 true（`hcomm/src/legacy/ascend910/platform/common/adapter/adapter_rts.cc:116`）：

- `Ascend950*`
- `Ascend350_355e`（A5 同代 / 350L UBX）
- `Ascend960*` / `ascend960*`

### 2.3 legacy 两棵树

`hcomm/docs/zh/architecture/architecture-brief.md:252`：

```text
src/legacy                           # 历史版本兼容目录
├── ascend910                        # A2&A3兼容代码
└── ascend950                        # A5旧流程兼容代码
```

`hcomm/AGENTS.md:50` 明确规定：“`legacy/` 仅历史兼容，不承接新特性；禁止在 `src/legacy/` 新增功能/算子/接口”。因此：

- A2/A3/910/310P 的 AllGather 会长期停留在 V1 `legacy/ascend910`，只做 bug 修复与兼容维护。
- A5/A6 的新能力在 `hccl/src/ops`，`hcomm/legacy/ascend950` 只是旧入口的兜底。

### 2.4 完整决策树

```text
HcclAllGather
├─ HCOMM < 9.0 ──────────────────────────────► HcclAllGatherInner
│                                                 ├─ SOC 950/350/960 → V2 (legacy/ascend950)
│                                                 └─ 其他            → V1 (legacy/ascend910)
└─ HCOMM >= 9.0
   ├─ SOC 950/960 ────────────────────────────► hccl 新 ops_v2 (src/ops)
   └─ 其他 ───────────────────────────────────► HcclAllGatherInner → V1
```

> 上图按当前 hcomm HEAD `7e1e47baf`（9.2.0）源码绘制。HCOMM<9.0 对应更旧的 hcomm 包，其 `HcclAllGatherInner` 是否包含 `HCCLV2_FUNC_RUN`、是否链接 `hccl_v2`、`HcclAllGatherV2` 弱符号是否存在，无法从当前源码证实；若旧包没有 V2 分流，950/960 可能落到 V1 并被 `SelectAlg` 以 `HCCL_E_NOT_SUPPORT` 拒绝。

## 3. hccl 新 ops_v2（A5/A6，HCOMM>=9.0）

### 3.1 命名规则

算法名格式：`<引擎><执行器><level0算法><level1算法>...`

- 引擎：`Aicpu` / `CcuMS` / `CcuSched` / `Aiv` / `AivUrma` / `Dpu`
- 执行器：`Sole` / `Sequence` / `Parallel` / `PipeLine` / `Concur`
- 算法段：`Mesh` / `MeshConcur` / `NHR` / `RHD` / `NHRMultiJetty`

例：`AicpuAllGatherSequenceMeshConcurNHR` = AICPU + Sequence + level0 `MeshConcur` + level1 `NHR`（`hccl/docs/zh/user_guide/hccl_env/HCCL_ALGO.md:23`）。

### 3.2 AICPU（16 个）

| 算法 | 执行分级 | 物理资格 | 关键约束 |
|---|---|---|---|
| `AicpuAllGatherSoleMesh` | 1 | 1 | MESH_1D/MESH_1D_CLOS；PcieMix；全连；symmetric memory |
| `AicpuAllGatherSoleMeshConcur` | 1 | 1 | 仅 MESH_1D；symmetric memory |
| `AicpuAllGatherSoleNHR` | 1 | 1~3；**单层 MESH_1D 被排除** | MESH_1D/MESH_1D_CLOS；`Level1Nhr`；symmetric memory |
| `AicpuAllGatherSoleNHRMultiLink` | 1 | 1~3（默认 max=3） | 仅 CLOS；`Level1Nhr` |
| `AicpuAllGatherConcurMeshNHR` | 1 层 + 2 并发子组 | 1 | MESH_1D_CLOS；mesh 数==clos 数且 rank<=4 |
| `AicpuAllGatherParallelMeshNHR` | 2 | 1~2 | MESH_1D/MESH_1D_CLOS；PcieMix 非全连；symmetric memory |
| `AicpuAllGatherParallelMeshNHRMultiJetty` | 2（物理 1 层内拆） | 1 | MESH_1D_CLOS；clos 是 mesh 倍数且非 4P 内并发 |
| `AicpuAllGatherParallelNHRNHR` | **2（两段 NHR）** | 3 | `topLevelUboe`；非双对称 8 module；`localNetInsSizeOfLayer[1]!=1` |
| `AicpuAllGatherSequenceMeshNHR` | 2 | 3~4 | MESH_1D；`IsAicpuRailTopology` 硬前提 |
| `AicpuAllGatherSequenceMeshRHD` | 2 | 3~4 | 同上；`topoCustomCheck=false`，默认禁用 |
| `AicpuAllGatherSequenceMeshConcurNHR` | 2 | 2 | MESH_1D；总数据>4GB；symmetric memory |
| `AicpuAllGatherSequenceMeshConcurRHD` | 2 | 2 | MESH_1D；默认禁用 |
| `AicpuAllGatherSequenceMeshConcurNHRNHR` | 3 | 3 | MESH_1D；symmetric memory |
| `AicpuAllGatherSequenceMeshConcurRHDRHD` | 3 | 3 | MESH_1D；默认禁用 |
| `AicpuAllGatherPipeLineMeshNHR` | 2（L2 模板不执行） | 1~3 | MESH_1D_CLOS；PcieMix 非全连或 mesh/clos 倍数 |
| `AicpuAllGatherPipeLineMeshNHRNHR` | 3 | 2~3 | `topLevelUboe`；`level0Symmetric`；`deviceNumPerModule==8` |

### 3.3 CCU（12 个：2 CcuMS + 10 CcuSched）

| 算法 | 执行分级 | 物理资格 | 关键约束 |
|---|---|---|---|
| `CcuMSAllGatherSoleMesh` | 1 | 1 | MESH_1D/MESH_1D_CLOS；PcieMix；全连；**UBX 拒绝 CCU_MS** |
| `CcuMSAllGatherSoleMesh2Die` | 1 | 1 | MESH_1D + `TWO_DIE_REGULAR` |
| `CcuSchedAllGatherSoleMesh` | 1 | 1~2 | MESH_1D/MESH_1D_CLOS；PcieMix；全连；rank<=64 |
| `CcuSchedAllGatherSoleMesh2Die` | 1 | 1 | MESH_1D + `TWO_DIE_REGULAR` |
| `CcuSchedAllGatherSoleNHR` | 1 | 1~2 | MESH_1D/CLOS；`Level1Nhr` |
| `CcuSchedAllGatherSoleNHRMultiLink` | 1 | 1 | MESH_1D_CLOS（UBX 单层 NHR） |
| `CcuSchedAllGatherSoleMeshConcur` | 1 层 + 并发 | 1 | **仅 960**；`netLayerNum>1` |
| `CcuSchedAllGatherConcurMeshNHRMultiLink` | 1 层 + 2 并发子组 | 1 | MESH_1D_CLOS；mesh==clos 且 rank<=4 |
| `CcuSchedAllGatherParallelMeshNHR` | 2 | 2 | MESH_1D；rank<=64 |
| `CcuSchedAllGatherParallelMeshNHRMultiLink` | 2（物理 1 层） | 1 | MESH_1D_CLOS；clos 是 mesh 倍数 |
| `CcuSchedAllGatherPipeLineMeshNHR` | 2（物理 1 层） | 1 | MESH_1D_CLOS；clos 是 mesh 倍数；rank<=64 |
| `CcuSchedAllGatherSequenceMeshMesh` | 2 | 2 | MESH_1D；rank<=64 |

> CCU_MS 在 `topoLevelNums>1` 时直接 `NOT_MATCH`；CCU_SCHED 在 `topoLevelNums>=3` 或 `level2UbRtp` 时不参与，分级上限 2 层（`hccl/src/ops/all_gather/selector/all_gather_auto_selector.cc:48`、`:229`）。

### 3.4 AIV / AIV_URMA（2 个）

| 算法 | 执行分级 | 物理资格 | 关键约束 |
|---|---|---|---|
| `AivAllGatherSoleMesh` | 1 | 1~2 | `!topLevelUboe`；rank<=1024；数据量受 cclBuffer 限制 |
| `AivUrmaAllGatherSequenceMeshConcurMesh` | 2 | 1~3 | **仅 950**；CANN>=9.2；`supportLevel0Topos=ANY` |

### 3.5 DPU / NDA（7 个）

| 算法 | 执行分级 | 物理资格 | 关键约束 |
|---|---|---|---|
| `DpuAllGatherSequenceMeshNHR` | 2 | 2~3 | hostDPU；MESH_1D/MESH_1D_CLOS/CLOS；`Level1Nhr` |
| `DpuAllGatherSequenceNHRNHRNDA` | 2 | 1~3 | hostDPU；MESH_1D_CLOS 非 PcieMix；NDA |
| `DpuAllGatherSequenceMeshConcurRHD` | 2 | 2 | hostDPU；默认禁用 |
| `DpuAllGatherSequenceMeshConcurNHRNHR` | 3 | 3 | hostDPU；MESH_1D |
| `DpuAllGatherSequenceMeshConcurRHDRHD` | 3 | 3 | hostDPU；默认禁用 |
| `DpuAllGatherPipeLineMeshNHRNHR` | 3 | 1~3 | hostDPU；MESH_1D_CLOS 非 PcieMix 或 3 层 MESH_1D 对称 |
| `DpuAllGatherPipeLineMeshNHRNHRNDA` | 3 | 1~3 | hostDPU；MESH_1D_CLOS 非 PcieMix；NDA |

> 默认自动选路的 DPU 子集：`SelectDPUAlgo` 只返回 `SequenceMeshNHR` / `PipeLineMeshNHRNHR`，`SelectNdaAlgo` 只返回 `SequenceNHRNHRNDA` / `PipeLineMeshNHRNHRNDA`；成本模型路径还可命中 `SequenceMeshConcurNHRNHR`。两个 RHD DPU 变体需 tuner/`HCCL_ALGO`。
> NDA 要求主板 `0x44`(UBX 350L) 或 `0x48`(大禹)，且 `topoLevelNums>1`（`hccl/src/ops/op_common/op_common.cc:2770`）。

### 3.6 组网速查

| 组网/机型 | 条件 | 典型算法 |
|---|---|---|
| 单层 MESH_1D | `topoLevelNums=1` | AICPU `SoleMesh`/`SoleMeshConcur`；CCU `SoleMesh`；AIV `SoleMesh`。**`SoleNHR` 被排除** |
| 两层 MESH_1D | `topoLevelNums=2` | AICPU `ParallelMeshNHR`、`SequenceMeshConcurNHR`（>4GB）、`SoleNHR`；CCU `ParallelMeshNHR`、`SequenceMeshMesh`、`SoleNHR` |
| 多层纯 CLOS | `topoLevelNums>1 && CLOS` | AICPU `SoleNHRMultiLink`（1~3 级，单层执行）；CCU `SoleNHR` |
| 三层/超节点 | `topoLevelNums=3` | AICPU `PipeLineMeshNHRNHR`、`SequenceMeshConcurNHRNHR`、`ParallelNHRNHR`（物理 3、执行 2）、`SequenceMeshNHR`（3~4 级 rail）；DPU 3 级；CCU/AIV ≥3 级回退 |
| 对称 8 卡/module + UBoE | `level0/1Symmetric && deviceNumPerModule=8 && topLevelUboe` | 2 级 `PipeLineMeshNHR`；3 级 `PipeLineMeshNHRNHR`；3 级对称非 8 `ParallelNHRNHR` |
| UBX（350L） | `MESH_1D_CLOS && !level0PcieMix` | AICPU `ConcurMeshNHR`(≤4P)、`ParallelMeshNHRMultiJetty`、`PipeLineMeshNHR`、`SoleMesh`、`SoleNHR`；CCU `ConcurMeshNHRMultiLink`、`ParallelMeshNHRMultiLink`、`PipeLineMeshNHR`、`SoleMesh`、`SoleNHRMultiLink`；DPU/NDA |
| PCIE-SW | `level0PcieMix` | AICPU `SoleMesh`、`ParallelMeshNHR`、`PipeLineMeshNHR`；CCU `SoleMesh`；AIV `SoleMesh`。**非 960 选不到 `CcuSchedAllGatherSoleMeshConcur`** |
| 2Die | `TWO_DIE_REGULAR` | `CcuMS/SchedAllGatherSoleMesh2Die`（1 级） |
| host-DPU | `isHostDpuOnly` | 默认 `SequenceMeshNHR`、`SequenceNHRNHRNDA`、`PipeLineMeshNHRNHR`、`PipeLineMeshNHRNHRNDA`；RHD 变体显式配置 |
| 950 专属 | `supportDevTypes={950}` | `AivUrmaAllGatherSequenceMeshConcurMesh` |
| 960 专属 | `supportDevTypes={960}` | `CcuSchedAllGatherSoleMeshConcur`；960 全部拓扑走成本模型 |

## 4. hcomm V1（legacy/ascend910）：A2/A3/910/310P

`coll_all_gather` 目录内共 26 个 `REGISTER_EXEC` 注册名（24 个主目录执行器 + 310P 2 个）；算法名即 `REGISTER_EXEC` 的第一个字符串参数。

### 4.1 选择器分派

`AllGatherOperator::SelectAlg` 按 `deviceType_` 分派（`hcomm/src/legacy/ascend910/algorithm/impl/operator/all_gather_operator.cc:34`）；`userRankSize_ == 1` 时先短路为 `AllGatherSingleExecutor`：

| deviceType | 分支函数 |
|---|---|
| `isDiffDeviceType_`（A+X 异构 module） | `SelectAlgforMix` |
| `DEV_TYPE_310P3` | `SelectAlgfor310P3` |
| `DEV_TYPE_910` | `SelectAlgfor910A` |
| `DEV_TYPE_910B`（A2） | `SelectAlgfor910B` |
| `DEV_TYPE_910_93`（A3） | `SelectAlgfor91093` |
| 其他 | `HCCL_E_NOT_SUPPORT` |

### 4.2 A2（910B）

`SelectAlgfor910B`（`:130`）的主要分支与算法：

| 条件 | 算法 |
|---|---|
| AIV 模式，opbase 且数据量≤`AIV_ALL_GATHER_SMALL_SIZE` | `AllGatherMeshAivSmallCountExecutor` |
| AIV 模式，其他 | `AllGatherMeshAivExecutor` |
| AIV RDMA 模式（Mesh 拓扑 + CCL Buffer≥16MB + 数据量约束） | `AllGatherAivRdmaExecutor` |
| Mesh 拓扑，opbase 且单 Mesh Aggregation | `AllGatherMeshOpbaseExecutor` |
| Mesh 拓扑，opbase 且 level1=Pipeline | `AllGatherMeshOpbasePipelineExecutor` |
| Mesh 拓扑，图模式 + moduleNum>1 + 数据量/模块约束 | `AllGatherMeshGraphPipelineExecutor` |
| Mesh 拓扑，opbase 或数据量>1MB | `AllGatherMeshExecutor` |
| Mesh 拓扑，图模式小数据 | `AllGatherMeshGraphExecutor` |
| Ring 拓扑 | `AllGatherRingExecutor` |
| 其他 | `AllGatherComm` |

A2 的两级分层在 `AllGatherMeshExecutor::KernelRun` 中可直接看到（`coll_all_gather_mesh_executor.cc:80`）：

- **Level0**：Server 内多流 Mesh AllGather（910B 用 `TEMPLATE_ALL_GATHER_MESH_ATOMIC`）。
- **Level1**：Server 间 Ring / NHR / NHR_V1 / NB / Halving-Doubling，由 `algType_.algoLevel1` 决定。

Level1 默认规则（V1）：Server 数为 2 的幂且 >1、或 Server 数 ≥8 时用 HD，否则用 RING；A3 的 HD 会再改为 NHR。A2 在单算子且非单 Mesh Aggregation 时改用 V2 代价模型（RING/NHR/HD，大数据 PIPELINE）。

A2 的 AHC 只支持“整配置 AHC”；level1 AHC 在 910B 上直接返回 `HCCL_E_PARA`（`coll_alg_operator.cc:935`）。

### 4.3 A3（910_93）

`SelectAlgfor91093`（`:292`）的主要分支与算法：

| 条件 | 算法 |
|---|---|
| AIV 跨节点 | `AllGatherMeshAivFor91093Executor` |
| AIV 单节点小数据 | `AllGatherMeshAivSmallCountExecutor` |
| AIV 其他 | `AllGatherMeshAivExecutor` |
| 2P HCCS+SIO | `AllGatherHccsSioExecutor`（**代码中 `isHccsPlusSio` 在 365 行被硬置 false，当前分支不可达**） |
| multiModuleDiff && multiSuperPodDiff | `AllGatherComm` |
| multiModuleDiff && !multiSuperPodDiff（ARS） | `AllGatherARSFor91093Executor` |
| 多 Pod 小数据 | `AllGatherComm`（level1=HD） |
| 单 Pod 小数据 | `AllGatherSmallCount` |
| 多超节点中等数据 | `AllGatherMidCountFor91093Executor` |
| 零拷贝/对称内存，多超节点且 pipeline | `AllGatherRingZerocopyPipelineExecutor` |
| 零拷贝/对称内存，Server<4 或 AHC | `AllGatherRingZerocopyExecutor` |
| 零拷贝/对称内存，其他 | `AllGatherRingZerocopyExchangeExecutor` |
| 多超节点 + 大数据 + Ring 拓扑 + opbase | `AllGatherPipelineFor91093Executor` |
| 其他：Unified March | `AllGatherSemiRingExecutor` |
| 其他：NP_DOUBLE_RING | `AlignedAllGatherDoubleRingFor91093Executor` |
| 其他：NP_SINGLE_RING | `AllGatherRingFor91093Executor` |
| 其他 | `AllGatherComm` |

A3 的三级分层证据（执行器同时调用 `CalcLevel0/1/2CommInfo`；**L2 由 `level2RankSize>1` 门控，只有多超节点时执行**；执行顺序为 **L2 超节点间 → L1 超节点内 → L0 节点内**）：

| 执行器 | Level0 | Level1 | Level2 |
|---|---|---|---|
| `AllGatherRingFor91093Executor` | Server 内 | 超节点内：NHR/NB/Ring/AHC | 超节点间：NHR/NB/Ring |
| `AllGatherSemiRingExecutor`（继承 RingFor91093，L0 改为 SemiRing） | Server 内 SemiRing | 超节点内：NHR/NB/Ring/AHC | 超节点间：NHR/NB/Ring |
| `AlignedAllGatherDoubleRingFor91093Executor`（继承 RingFor91093，L0 改为双环） | Server 内双环 | 超节点内：NHR/NB/Ring/AHC | 超节点间：NHR/NB/Ring |
| `AllGatherPipelineFor91093Executor` | Server 内 | 超节点内：NHR/NB/Ring | 超节点间：NHR/NB/Ring；L2 从流与 L1/L0 主流并发（三级流水） |
| `AllGatherRingZerocopyExecutor` | Server 内 | 超节点内：NHR/NB/Ring/AHC | 超节点间：NHR/NB/Ring |
| `AllGatherRingZerocopyPipelineExecutor` | Server 内 | 超节点内：NHR/NB/Ring | 超节点间：Pipeline |
| `AllGatherMidCountFor91093Executor` | — | 超节点内：NHR | 超节点间：NHR |
| `AllGatherARSFor91093Executor` | Server 内 Ring | 逻辑 Level1：Ring/NB/NHR | — |
| `AllGatherMeshAiv*` | Server 内 | — | — |
| `AllGatherHccsSioExecutor` | Level0（死分支，不可达） | — | — |

> `AllGatherCommExecutor` 使用 `COMM_COMBINE`（910_93 为 `COMM_COMBINE_ORDER`）单一组合平面，按 level1 配置选择 NHR/NHR_V1/NB/HD/Ring 模板（`coll_all_gather_comm_executor.cc:21`）。`AllGatherSmallCount` 同样是 COMM_COMBINE 单级。
> L2 门控：`RingFor91093Executor::KernelRun` 先判 `if (level2RankSize > 1)` 才执行 L2，再判 `if (level1RankSize > 1)` 执行 L1（`coll_all_gather_ring_for_910_93_executor.cc:312`、`:349`）；`COMM_LEVEL2` 平面由 `SetTopoInfoForLevel2` 按每个超节点取一个 rank 构建，`superPodNum_==1` 时该平面只有 1 个 rank，L2 整段跳过。因此单超节点 A3 实际是 L0+L1 两级，单 Server 时只剩 L0。
> Level2 默认 NHR；A3 执行器实际消费 NHR/NB/RING，`RingZerocopyPipeline` 的 Level2 只支持 PIPELINE。`CollExecutorBase::SetAlgType` 会把不在 `level2SupportedAlgos` 白名单里的值（含 HD）统一重置为白名单首元素；RingFor91093 / PipelineFor91093 / ZeroCopy 的白名单首元素都是 NHR，因此 HD 会落到 NHR，不是 RING（`coll_executor_base.cc:25`）。

### 4.4 910（旧 Atlas 训练）

`SelectAlgfor910A`（`:113`）：

| 拓扑 | 算法 |
|---|---|
| 4P/2P Mesh | `AllGatherMeshExecutor` |
| NP_SINGLE_RING / 8P_RING | `AllGatherRingExecutor` |
| 其他 | `AllGatherComm` |

无 AIV 分支；分层与 A2 类似（Mesh/Ring 执行器使用 Level0+Level1）。

### 4.5 310P（Atlas 300I Duo）

`SelectAlgfor310P3`（`:101`）：

| 条件 | 算法 |
|---|---|
| 1KB < count ≤ 320KB 且 rankSize ≤ 8 | `AllGatherSlimRingFor310PExecutor` |
| 其他 | `AllGatherFor310PExecutor` |

两个执行器均只建 Level0，不做跨节点分级；与文档“310P 仅节点内”一致。

### 4.6 A+X 异构 module

`SelectAlgforMix`（`:82`）：

| 条件 | 算法 | level1 |
|---|---|---|
| `gcdDeviceNumPerAggregation_ > 1` | `AllGatherMixExecutor` | NHR |
| 其他 | `AllGatherComm` | Ring |

### 4.7 测试覆盖（hcomm）

- 非 legacy 的 `test/st` AllGather 用例覆盖 `DEV_TYPE_310P3/910/910B/910_93` 的 V1 executor（如 `AllGatherMesh`/`AllGatherRing`/`AllGatherComm`/`For91093`/`SemiRing`）。
- `test/legacy/st` 的 AllGather 用例全部使用 `DEV_TYPE_950` 的 V2 算法（`InsAllGather*`/`CcuAllGather*`/`AivAllGatherMesh1D`）。
- 两棵树都没有 `DEV_TYPE_960` 的 AllGather 用例。

## 5. hcomm V2（legacy/ascend950）：A5/A6 旧流程

### 5.1 触发条件

- SOC 为 `Ascend950*` / `Ascend350_355e` / `Ascend960*`（`adapter_rts.cc:116`）。
- 入口走 `HcclAllGatherInner`（通常是 HCOMM<9.0，或旧 hccl 库）。
- `HcclAllGatherInner` 检测 V2 支持后调用 `HcclAllGatherV2`（`hcomm/src/legacy/ascend950/framework/entrance/op_base/op_base_v2.cc:2338`）。

V2 调用链：

```text
HcclAllGatherV2
→ Hccl::HcclCommunicator::LoadOpbasedCollOp
→ CommunicatorImpl::LoadOpbasedCollOp (rankSize==1 走 SingleRankProc)
→ ExecAlgSelect
→ CollAlgComponent::ExecAlgSelect
→ ExecuteSelector::Run
→ AllGatherAutoSelector (priority 18)
→ accState 分派：CcuMs / CcuSchedule / Aicpu / Aiv
→ curAlgName
→ CollService::Orchestrate
→ InsCollAlgRegistry::GetAlgImpl(opType, algName)
```

### 5.2 选择器

`Hccl::AllGatherAutoSelector`（`hcomm/src/legacy/ascend950/service/collective/alg/selector/all_gather_auto_selector.cc`）**纯拓扑驱动**：不读 `devType`、不读 `HCCL_ALGO`、不看数据量，只按 `levelNum`、`level0Shape`、`level0PcieMix`、`Is2DieFullMesh`、`HCCL_DETOUR_*` 分流。按引擎分四段：

| 引擎 | 入口 | 分层能力 |
|---|---|---|
| CCU_MS | `SelectCcuMsAlgo`（`:19`） | `levelNum>1` 直接 `NOT_MATCH`；只支持单层 MESH_1D/MESH_2D/MESH_1D_CLOS |
| CCU_SCHED | `SelectCcuScheduleAlgo`（`:89`） | 多级仅支持 MESH_1D：单实例层→`CcuAllGatherNHR1D`，否则→`CcuAllGatherParallelMesh1DNHR`；单层 MESH_1D_CLOS：全连→`CcuAllGatherMeshMem2Mem1D`，非全连且非 PcieMix→`CcuAllGatherParallelMesh1DNHR`；2Die 不支持 |
| AICPU | `SelectAicpuAlgo`（`:153`） | 支持 MESH_1D / MESH_2D / CLOS / MESH_1D_CLOS；`Level1Nhr`/`Level0Nhr` 分支因字段无赋值点而不可达，实际走拓扑分支。注意：多级 `MESH_1D_CLOS` 在 AICPU 分支没有专门匹配，会 `NOT_MATCH` |
| AIV | `SelectAivAlgo`（`:201`） | 固定 `AivAllGatherMesh1D` |

### 5.3 算法与层级

| 算法 | 层级 | 选择条件 |
|---|---|---|
| `InsAllGatherMesh` | 1（TopoMatchMesh） | 单层 MESH_1D；或 MESH_1D_CLOS 且全 Mesh 连通 |
| `InsAllGatherMesh2D` | 1（TopoMatchConcurrMesh） | 单层 MESH_2D |
| `InsAllGatherNHR` | 1（TopoMatchNHR） | 单层 CLOS；或 Level0 每个实例只出 1 卡（`Level1Nhr` 分支因字段无赋值点不可达） |
| `InsAllGatherParallelMesh1DNHR` | 2（Mesh+NHR） | 多级 MESH_1D；或单层 MESH_1D_CLOS 非全连且非 PcieMix |
| `InsAllGatherParallelMesh2DNHR` | 2（2D Mesh+NHR） | 多级 MESH_2D |
| `InsAllGatherParallelNHRNHR` | 2（注册为 Mesh2D+NHR） | 多级 CLOS（`Level0Nhr` 分支因字段无赋值点不可达） |
| `InsAllGatherParallelMesh1DNHRPcie` | 2（Mesh+NHR） | 单层 MESH_1D_CLOS 且 `level0PcieMix` |
| `CcuAllGatherMesh1D` | 1 | CCU_MS/CCU_SCHED 单层 MESH_1D |
| `CcuAllGatherMeshDetour1D` | 1 | CCU_MS 2P/4P 绕行 |
| `CcuAllGatherMeshMem2Mem1D` | 1 | CCU_SCHED 单层 MESH_1D |
| `CcuAllGatherMesh2D` / `CcuAllGatherMeshMem2Mem2D` | 1 | CCU 单层 MESH_2D |
| `CcuAllGatherMesh1D2Die` | 1 | CCU_MS 2Die |
| `CcuAllGatherNHR1D` | 1 | CCU_SCHED 多级 MESH_1D、Level0 单实例 |
| `CcuAllGatherParallelMesh1DNHR` | 2（Mesh+NHR） | CCU_SCHED 多级 MESH_1D；或单层 MESH_1D_CLOS 非全连且非 PcieMix |
| `AivAllGatherMesh1D` | 1 | AIV 固定 |

> V2 的 topo match 只建 Level0/Level1 两层（`TopoMatchMeshNHR` 的 `Describe()` 明确写 “level 0 Mesh, level 1 NHR”，`topo_match_mesh_nhr.h:30`）。真正两级执行的是 5 个 `Parallel*` 组合算法（`InsAllGatherParallelMesh1DNHR`、`InsAllGatherParallelMesh2DNHR`、`InsAllGatherParallelNHRNHR`、`InsAllGatherParallelMesh1DNHRPcie`、`CcuAllGatherParallelMesh1DNHR`），它们在 `levelNum>1` 或“单层 MESH_1D_CLOS 非全连”时被选中；`InsAllGatherNHR` / `CcuAllGatherNHR1D` 即使 `levelNum>1` 也是单级执行。hcomm V2 没有三级网络执行模型，3 级及以上物理拓扑会被收敛为“level0 Mesh + level1 NHR”。

> `CcuAllGatherMesh1DMem2MemWithStride` 只出现在 `INS_REGISTER_IMPL_BY_TEMP` 注册处，不由四个 `Select*Algo` 直接返回；它是 `CcuAllGatherParallelMesh1DNHR` 的内部模板之一（`ins_all_gather_parallel_executor.cc:513`），不计入选择器算法池。

> `prim_alg_executor` 下另有 `AllGatherMesh` / `AllGatherConcurrMesh` / `AllGatherSeqMeshRing`，属于更底层的模板实现，不由 `AllGatherAutoSelector` 直接返回；其中 `AllGatherSeqMeshRing` 使用 `TopoMatchMeshRing`，是 Mesh+Ring 两级。
> hcomm V2 没有 UBX 专属 AllGather 算法，也没有 hostDPU/NDA 的 AllGather 算法：UBX(350L) 在 hcomm 中通过物理拓扑（如 `atlas_850_3.json` 的 level0=4P mesh 组、`levelNum=3`）体现，选择器只按 `level0Shape`/`Is2DieFullMesh`/`level0PcieMix`/`levelNum` 分流。

### 5.4 与 hccl 新流程的差异

| 维度 | hccl 新 ops_v2 | hcomm V2 |
|---|---|---|
| 生效机型 | 950/960 + HCOMM>=9.0 | 950/350/960 + 旧入口 |
| 算法名前缀 | `AicpuAllGather*` / `CcuSchedAllGather*` / `Aiv*` / `Dpu*` | `InsAllGather*` / `CcuAllGather*` / `AivAllGatherMesh1D` |
| 最大执行层级 | 3 级（PipeLine/Sequence） | 2 级（Mesh+NHR） |
| 拓扑形态 | MESH_1D / CLOS / MESH_1D_CLOS / 2Die | 额外支持 MESH_2D |
| UBX/DPU | UBX 专属算法 + DPU/NDA 系列 | 无 UBX 专属；无 hostDPU/NDA AllGather |
| 选路方式 | 成本模型（MESH_1D/960）或显式选择器 | 显式选择器，纯拓扑驱动；不读 `HCCL_ALGO`、不看数据量 |
| 演进状态 | 新特性落点 | legacy 兼容，不新增特性 |

## 6. 机型总表

| 机型 | 主路径 | 分级层数 | 算法族（代表） |
|---|---|---|---|
| Atlas A2（910B） | hcomm V1 `SelectAlgfor910B` | 2 级（L0 Server 内 + L1 Server 间） | `AllGatherMeshExecutor`、`AllGatherMeshOpbaseExecutor`、`AllGatherMeshGraphExecutor`、`AllGatherRingExecutor`、AIV 系列；L1 Ring/NHR/NHR_V1/NB/HD/Pipeline/AHC |
| Atlas A3（910_93） | hcomm V1 `SelectAlgfor91093` | 1~3 级（多超节点：L0+L1+L2；单超节点：L0+L1；单 Server：L0） | `AllGatherRingFor91093`、`AllGatherPipelineFor91093`、`AllGatherARSFor91093`、`AllGatherMidCountFor91093`、`AllGatherSemiRing`、`AlignedAllGatherDoubleRingFor91093`、零拷贝系列、AIV 系列 |
| Atlas 训练 910 | hcomm V1 `SelectAlgfor910A` | 2 级（Mesh/Ring + level1） | `AllGatherMeshExecutor`、`AllGatherRingExecutor`、`AllGatherComm` |
| Atlas 推理 310P | hcomm V1 `SelectAlgfor310P3` | 1 级（节点内） | `AllGatherSlimRingFor310PExecutor`、`AllGatherFor310PExecutor` |
| Ascend 950PR/950DT | hccl 新 ops_v2；旧入口走 hcomm V2 | 2~3 级 | 新：`AicpuAllGather*`/`CcuSchedAllGather*`；旧：`InsAllGather*`/`CcuAllGather*` |
| Ascend 960 | hccl 新 ops_v2 | 2~3 级 | 新流程全算法池 + `CcuSchedAllGatherSoleMeshConcur` |
| UBX 350L | hccl 新流程：`DEV_TYPE_950` + `isUBX`；hcomm V2：仅拓扑 | hccl：物理 1 层、层内 2 段；hcomm V2：按 level0=4P mesh、levelNum=3 收敛为 2 级 | hccl：`*MeshNHRMultiLink`、`*PipeLineMeshNHR`、`*ConcurMeshNHR*`；hcomm V2：无 UBX 专属算法，走通用 `InsAllGather*`/`CcuAllGather*` |
| PCIE-SW 定制 | 同 950 + `level0PcieMix` | 1~2 级 | hccl：`*SoleMesh`、`*ParallelMeshNHR`、`*PipeLineMeshNHR`；hcomm V2：`InsAllGatherParallelMesh1DNHRPcie`、`InsAllGatherMesh` 等 |
| 2Die | 同 950/960 + `TWO_DIE_REGULAR` | 1 级 | hccl：`CcuMS/SchedAllGatherSoleMesh2Die`；hcomm V2：`CcuAllGatherMesh1D2Die` |
| host-DPU | 仅 hccl 新流程 + `isHostDpuOnly` | 2~3 级 | `DpuAllGather*`；hcomm V2 没有 hostDPU/NDA 的 AllGather 算法 |

## 7. 选路机制对比

### 7.1 hccl 新流程

| 管线 | 触发条件 | 候选来源 |
|---|---|---|
| 成本模型 | `level0Topo==MESH_1D` 或 `IsDevType960()` | 全部已注册算法，按 AlgAttrs 硬过滤后取最高引擎优先级层内 cost 最小 |
| 显式选择器 | 其余拓扑（CLOS/MESH_1D_CLOS/hostDPU/NDA） | `AllGatherAutoSelector` 硬编码分支 |

显式选择器回退顺序：`NDA/DPU → CCU_MS → CCU_SCHED → AIV → AICPU`（`hccl/src/ops/op_common/selector/auto_selector_base.cc:18`）。

### 7.2 hcomm V1

`AllGatherOperator::SelectAlg` 是一棵按 `deviceType_` 分派的 if-else 树；每台机器再按拓扑、Server/超节点数、数据量、`algType_.algoLevel1/2`、零拷贝、AIV、AHC 等选择算法名。没有 cost model。

### 7.3 hcomm V2

`ExecuteSelector` 按 opType 取出 `AllGatherAutoSelector`，优先级 18，命中即返回算法名（`hcomm/src/legacy/ascend950/service/collective/alg/selector/execute_selector.cc:74`）。同样是硬编码分支，没有 cost model。

### 7.4 引擎能力上限

| 引擎 | hccl 新流程 | hcomm V2 |
|---|---|---|
| CCU_MS | 1 层，UBX 拒绝 | 1 层 |
| CCU_SCHED | 2 层 | 多级仅 MESH_1D |
| AIV | 2 层，UBoE 不走 | 固定 Mesh1D |
| AICPU | 3~4 级（rail） | 2 级 |
| DPU/NDA | 2~3 级 | 无（hcomm V2 无 hostDPU/NDA AllGather） |

## 8. 容易踩的坑（含双仓校验修正）

1. **单层 MESH_1D 上 `SoleNHR` 不可选**：`AicpuAllGatherSoleNHR` / `CcuSchedAllGatherSoleNHR` 的 `topoCustomCheck` 都排除 `topoLevelNums==1 && level0Topo==MESH_1D`（`ins_v2_all_gather_sole_executor.cc:418`）。
2. **`AicpuAllGatherSoleNHRMultiLink` 不是 1 级专用**：未设 `maxTopoLevelNum`，默认 1~3；多级纯 CLOS 会选它。
3. **hccl 的 `ParallelNHRNHR` 名字骗人**：物理资格 3 级，但 topoMatch 是 `TopoMatchTwoLevel`，只执行 2 段 NHR。
4. **hcomm V2 的 `InsAllGatherParallelNHRNHR` 名字也骗人**：注册模板是 `Mesh2D + NHR`，不是 NHR+NHR。
5. **RHD 变体默认禁用**：hccl 的 `SequenceMeshRHD` / `SequenceMeshConcurRHD` / `SequenceMeshConcurRHDRHD` / 两个 DPU RHD 变体 `topoCustomCheck` 恒 false，只有 tuner/`HCCL_ALGO` 才启用。
6. **DPU 默认可命中不是 7 个**：默认只有 4 个（见 3.5），成本模型再加 `SequenceMeshConcurNHRNHR`。
7. **`CcuSchedAllGatherSoleMeshConcur` 仅 960**：`supportDevTypes={DEV_TYPE_960}`，非 960 的 PCIE-SW 选不到。
8. **hcomm V2 不是 hccl 新流程的同名实现**：两者算法名、分层能力、拓扑模型都不同，不能混用日志关键字。
9. **4 级不要说过头**：hccl 代码注册到 3~4 级（rail），但显式选择器只写到 3 级，4 级缺少商用 ST 覆盖。
10. **A3 的 2/3 级证据分两处**：hcomm V1 执行器的 `CalcLevel0/1/2CommInfo` 与 `desc_.level2SupportedAlgos` 直接证明三级（`coll_all_gather_ring_for_910_93_executor.cc:19`、`:50`）；hccl 的 `SetSuperPodInfo`（`hccl/src/ops/op_common/topo_info/topo_host.cc:134`，分支 `:146`/`:173`）只服务 hccl 侧拓扑建模，不直接参与 A3 AllGather 选路。
11. **A2 的 2 级现在有代码证据**：`AllGatherMeshExecutor` 的 L0 Mesh + L1 Ring/NHR/HD/NB 代码路径（`hcomm/src/legacy/ascend910/algorithm/impl/coll_executor/coll_all_gather/coll_all_gather_mesh_executor.cc:80`），不再只有文档依据。
12. **legacy 不演进**：`hcomm/AGENTS.md:50` 明确禁止在 `src/legacy/` 新增功能；A2/A3 的分级算法不会再有新特性落位。
13. **hcomm V2 的 `Level0Nhr`/`Level1Nhr` 是只读字段**：`base_selector.h:86-87` 只有声明，`base_selector.cc` 没有赋值点；因此 `SelectAicpuAlgo` 里基于这两个字段的 NHR 兜底分支（`all_gather_auto_selector.cc:158`、`:160`）实际不可达。实际可达的只有拓扑分支（MESH_1D/MESH_2D/CLOS）。

## 9. 证据索引

### hccl

| 主题 | 文件:行 |
|---|---|
| AllGather 入口分流 | `src/ops/all_gather/all_gather.cc:28` |
| A5/A6 判定 | `src/common/hccl_common.h:342` |
| `topoLevelNums` | `src/ops/op_common/topo_info/topo_host.cc:1067` |
| `Level1Nhr` | `src/ops/op_common/topo_info/topo_host.cc:665` |
| `topLevelUboe` | `src/ops/op_common/topo_info/topo_host.cc:690` |
| `level0Topo` | `src/ops/op_common/topo_info/topo_host.cc:602` |
| `isUBX` | `src/ops/op_common/topo_info/topo_host.cc:888` |
| `level0PcieMix` | `src/ops/op_common/topo_info/topo_host.cc:1344` |
| A3 `SetSuperPodInfo` | `src/ops/op_common/topo_info/topo_host.cc:134` |
| AICPU 分级分支 | `src/ops/all_gather/selector/all_gather_auto_selector.cc:328` |
| CCU 分支 | `src/ops/all_gather/selector/all_gather_auto_selector.cc:41`、`:224` |
| AIV/DPU/NDA | `src/ops/all_gather/selector/all_gather_auto_selector.cc:432`、`:496`、`:529` |
| 选路管线 | `src/ops/op_common/op_common.cc:236` |
| 成本模型过滤 | `src/ops/op_common/selector/cost_model.cc:187` |

### hcomm

| 主题 | 文件:行 |
|---|---|
| V1/V2 分流宏 | `src/legacy/ascend910/framework/common/src/host/param_check_basic_v2.h:18` |
| V2 SOC 判定 | `src/legacy/ascend910/platform/common/adapter/adapter_rts.cc:116` |
| `HcclAllGatherInner` | `src/legacy/ascend910/framework/op_base/src/op_base.cc:2410` |
| `HcclAllGatherV2` | `src/legacy/ascend950/framework/entrance/op_base/op_base_v2.cc:2338` |
| V1 选择器分派 | `src/legacy/ascend910/algorithm/impl/operator/all_gather_operator.cc:34` |
| A2 选择器 | 同上 `:130` |
| A3 选择器 | 同上 `:292` |
| 910 选择器 | 同上 `:113` |
| 310P 选择器 | 同上 `:101` |
| A2 两级执行 | `hcomm/src/legacy/ascend910/algorithm/impl/coll_executor/coll_all_gather/coll_all_gather_mesh_executor.cc:80` |
| A3 三级执行 | `hcomm/src/legacy/ascend910/algorithm/impl/coll_executor/coll_all_gather/coll_all_gather_ring_for_910_93_executor.cc:19`、`:50` |
| A3 Pipeline 三级 | `hcomm/src/legacy/ascend910/algorithm/impl/coll_executor/coll_all_gather/coll_all_gather_pipeline_for_910_93_executor.cc:25` |
| A3 零拷贝三级 | `hcomm/src/legacy/ascend910/algorithm/impl/coll_executor/coll_all_gather/coll_all_gather_ring_zerocopy_executor.cc:20` |
| V2 选择器 | `hcomm/src/legacy/ascend950/service/collective/alg/selector/all_gather_auto_selector.cc:19`、`:89`、`:153`、`:201` |
| V2 算法注册 | `hcomm/src/legacy/ascend950/service/collective/alg/coll_alg_factory/alg_executor/ins_alg_executor/all_gather/ins_v2_all_gather_sole_executor.cc:290`、`ins_all_gather_parallel_executor.cc:499` |
| V2 层级说明 | `hcomm/src/legacy/ascend950/service/collective/alg/coll_alg_factory/alg_topo_match/topo_match_mesh_nhr.h:30` |
| legacy 定义 | `hcomm/AGENTS.md:50`；`docs/zh/architecture/architecture-brief.md:252` |

## 10. 待确认项

1. hcomm V2 的 `InsAllGatherParallelNHRNHR` 注册模板是 `Mesh2D + NHR`，与名字不一致；且 `TopoMatchMeshNHR` 只产生 1D 平面，却配了 `InsTempAllGatherMesh2D`，可能注册但不可用，需与算法 owner 确认。
2. hcomm V2 是否真的会把 3 级及以上物理拓扑收敛为 2 个 AlgHierarchy 层，需上板日志确认。
3. hccl 新流程的 4 级拓扑（rail）缺少商用 ST 覆盖，默认选路是否实际落到 4 级需上板确认。
4. `Ascend350_355e` 运行期映射为 `DEV_TYPE_950`，但 hccl 图模式 GE 自定义算子注册按 SOC 字符串包含 `950/960` 判定；350_355e 不含这两个子串，图模式可能回退旧引擎。
5. “Atlas 960”对外产品名无法从两仓证实；960 仅靠 SOC 字符串启发式识别。
6. hcomm V1 的部分执行器（如 `AllGatherSmallCount`）的分层细节未逐一展开，需按具体分支确认。
7. A2/A3 的最终算法选择还受 `HCCL_ALGO`、`HCCL_ALGO_LEVEL1/2`、`HCCL_DETERMINISTIC`、零拷贝开关、AIV 开关、重执行等环境变量影响；本文给的是默认/主要分支。
8. hcomm 测试覆盖：非 legacy 的 `test/st` AllGather 用例覆盖 `DEV_TYPE_310P3/910/910B/910_93` 的 V1 executor；`test/legacy/st` 的 AllGather 用例全部使用 `DEV_TYPE_950` 的 V2 算法（`InsAllGather*` / `CcuAllGather*` / `AivAllGatherMesh1D`）；两棵树都没有 `DEV_TYPE_960` 的 AllGather 用例。
9. HCOMM<9.0 的 V2 分流无法从当前 hcomm HEAD 9.2.0 源码证实；若旧包没有 `HCCLV2_FUNC_RUN`/`hccl_v2`，950/960 在旧版本下可能落到 V1 并被 `HCCL_E_NOT_SUPPORT` 拒绝。需按实际旧包版本确认。
10. A3 的 L2 执行需要多超节点（`level2RankSize>1`）；单超节点 A3 是 2 级、单 Server 是 1 级。具体层级以实际 rank graph 与日志为准。

## 11. 复现与观测建议

- 先确认走哪条路径：hccl 新流程看 `[SelectorEngine] SelectMinCost` / `[CalcAlgCost]`；hcomm V1 看 `[AllGatherSelector][SelectAlg]` / `algName`；hcomm V2 看 `[Algo][Selector] ... selected algo type`。
- 确认 V1/V2：`hrtGetHcclV2Support` 只看 SOC；日志里 `HcclAllGatherV2` 表示 V2，`HcclAllGatherInner` 后续 `AllGatherOperator` 表示 V1。
- 查看拓扑层级：`HcclRankGraphGetLayers` + `topoLevelNums`，并与算法名里的段数区分。
- 强制算法：`HCCL_ALGO`（hccl 新流程与 hcomm V2 的 level 配置语义不同，需按对应仓文档使用）。
- 强制网络层：`HCCL_USE_NET_LAYER` 仅 950PR/950DT 支持（0~7 层）。

## 附录 A：机型 → 场景 → 算法速查表

**读法**：

- **A2 / A3 / 910 / 310P**（老流程 V1）：选择器是**自上而下 if-else，先命中先返回**，表中行的顺序就是判断优先级。
- **950 / 960 / UBX / PCIE-SW**（新流程）：不是先命中，而是**先按拓扑/属性过滤出候选集，再取 cost 最小**；表中写的是“该场景下会进入候选的算法”。

| 机型 | 场景 / 条件 | 选路方式 | AllGather 算法 |
|---|---|---|---|
| **A2（910B）** | rankSize=1 | V1 | `AllGatherSingleExecutor` |
| A2 | AIV 开启 + 单 Mesh + dtype 支持 + 数据≤AIV 上限；单算子且≤小数据阈值 | V1 | `AllGatherMeshAivSmallCountExecutor` |
| A2 | 同上，但数据超过小数据阈值 | V1 | `AllGatherMeshAivExecutor` |
| A2 | AIV + RDMA 条件（Mesh 拓扑 + CCL Buffer≥16MB + 数据量/Server 数约束） | V1 | `AllGatherAivRdmaExecutor` |
| A2 | Mesh 拓扑 + 单算子 + 单 Mesh Aggregation | V1 | `AllGatherMeshOpbaseExecutor` |
| A2 | Mesh 拓扑 + 单算子 + level1=Pipeline | V1 | `AllGatherMeshOpbasePipelineExecutor` |
| A2 | Mesh 拓扑 + 图模式 + 多 module 且设备数>1 +（数据>1MB 或 module≤4 或 Pipeline） | V1 | `AllGatherMeshGraphPipelineExecutor` |
| A2 | Mesh 拓扑 +（单算子 或 数据>1MB） | V1 | `AllGatherMeshExecutor` |
| A2 | Mesh 拓扑 + 图模式 + 数据≤1MB | V1 | `AllGatherMeshGraphExecutor` |
| A2 | Ring 拓扑 | V1 | `AllGatherRingExecutor` |
| A2 | 其余拓扑 | V1 | `AllGatherComm` |
| **A3（910_93）** | rankSize=1 | V1 | `AllGatherSingleExecutor` |
| A3 | AIV + 跨节点 | V1 | `AllGatherMeshAivFor91093Executor` |
| A3 | AIV + 单节点 + 小数据 | V1 | `AllGatherMeshAivSmallCountExecutor` |
| A3 | AIV + 其余 | V1 | `AllGatherMeshAivExecutor` |
| A3 | 2P HCCS+SIO | V1 | `AllGatherHccsSioExecutor`（死分支，代码硬置 false，实际不可达） |
| A3 | 多 module 异构 + 多超节点异构 | V1 | `AllGatherComm` |
| A3 | 多 module 异构 + 单超节点（ARS） | V1 | `AllGatherARSFor91093Executor` |
| A3 | 多超节点 + 小数据（≤16KB） | V1 | `AllGatherComm`（level1=HD） |
| A3 | 单 Pod 小数据 | V1 | `AllGatherSmallCount` |
| A3 | 多超节点 + 中等数据（≤256KB） | V1 | `AllGatherMidCountFor91093Executor`（L1+L2） |
| A3 | 零拷贝/对称内存 + 多超节点 + Pipeline | V1 | `AllGatherRingZerocopyPipelineExecutor` |
| A3 | 零拷贝/对称内存 + Server<4 或 AHC | V1 | `AllGatherRingZerocopyExecutor` |
| A3 | 零拷贝/对称内存 + 其余 | V1 | `AllGatherRingZerocopyExchangeExecutor` |
| A3 | 多超节点 + 大数据 + 环拓扑 + 单算子 | V1 | `AllGatherPipelineFor91093Executor` |
| A3 | 其余：Unified March | V1 | `AllGatherSemiRingExecutor` |
| A3 | 其余：双环拓扑 | V1 | `AlignedAllGatherDoubleRingFor91093Executor` |
| A3 | 其余：单环拓扑 | V1 | `AllGatherRingFor91093Executor` |
| A3 | 其余 | V1 | `AllGatherComm` |
| **910（训练）** | rankSize=1 | V1 | `AllGatherSingleExecutor` |
| 910 | 4P/2P Mesh | V1 | `AllGatherMeshExecutor` |
| 910 | 单环/8P 环 | V1 | `AllGatherRingExecutor` |
| 910 | 其余 | V1 | `AllGatherComm` |
| **310P（300I Duo）** | rankSize=1 | V1 | `AllGatherSingleExecutor` |
| 310P | 1KB<count≤320KB 且 rankSize≤8 | V1 | `AllGatherSlimRingFor310PExecutor` |
| 310P | 其余 | V1 | `AllGatherFor310PExecutor` |
| **950（950PR/950DT）** | 单层 MESH_1D | 成本模型 | 候选：`AicpuAllGatherSoleMesh`、`AicpuAllGatherSoleMeshConcur`、`CcuMSAllGatherSoleMesh`、`CcuSchedAllGatherSoleMesh`、`AivAllGatherSoleMesh` |
| 950 | 两层 MESH_1D，常规数据 | 成本模型 | 候选：`AicpuAllGatherParallelMeshNHR`、`CcuSchedAllGatherParallelMeshNHR`、`AicpuAllGatherSoleNHR`、`AicpuAllGatherSequenceMeshConcurNHR`（总数据>4GB） |
| 950 | 两层/三层 + 双对称 8 卡/module + UBoE | 显式选择器 | 2 级：`AicpuAllGatherPipeLineMeshNHR`；3 级：`AicpuAllGatherPipeLineMeshNHRNHR` |
| 950 | 三层对称（非 8 卡/module）+ UBoE | 显式选择器 | `AicpuAllGatherParallelNHRNHR`（物理 3 级、执行 2 段） |
| 950 | 三层对称 + `MESH_1D` | 显式选择器 | `AicpuAllGatherSequenceMeshConcurNHRNHR`（3 段） |
| 950 | 三层非对称 / Level1Nhr / 每框只出 1 卡 | 显式选择器 | `AicpuAllGatherSoleNHR` |
| 950 | 3~4 级 + rail 轨层 | 成本模型 | `AicpuAllGatherSequenceMeshNHR`（2 段） |
| 950 | 多层纯 CLOS | 显式选择器 | `AicpuAllGatherSoleNHRMultiLink`（1~3 级、单层执行） |
| 950 | 2Die（`TWO_DIE_REGULAR`） | 显式选择器 | `CcuMSAllGatherSoleMesh2Die` / `CcuSchedAllGatherSoleMesh2Die` |
| 950 | host-DPU 组网 | 显式选择器 | `DpuAllGatherSequenceMeshNHR`、`DpuAllGatherPipeLineMeshNHRNHR`、NDA 变体、`DpuAllGatherSequenceMeshConcurNHRNHR`（三级） |
| 950 | AIV_URMA 引擎 + CANN≥9.2 | 成本模型 | `AivUrmaAllGatherSequenceMeshConcurMesh`（950 专属，2 段） |
| **960** | 任意拓扑 | 成本模型（恒走） | 全部 950 候选 + 960 专属 `CcuSchedAllGatherSoleMeshConcur`（要求 `netLayerNum>1`） |
| **UBX（350L）** | `MESH_1D_CLOS` 且非 PcieMix、mesh 数==clos 数且 rank≤4 | 显式选择器 | 数据>512KB：`AicpuAllGatherConcurMeshNHR` / `CcuSchedAllGatherConcurMeshNHRMultiLink`；否则 `AicpuAllGatherSoleMesh` |
| UBX | clos 是 mesh 的整数倍、数据>512KB | 显式选择器 | 数据<16MB：`AicpuAllGatherParallelMeshNHRMultiJetty`；≥16MB：`AicpuAllGatherPipeLineMeshNHR`；CCU 侧 `CcuSchedAllGatherParallelMeshNHRMultiLink` / `CcuSchedAllGatherPipeLineMeshNHR` |
| UBX | 其余非对称场景 | 显式选择器 | `AicpuAllGatherSoleNHR` / `CcuSchedAllGatherSoleNHRMultiLink` |
| **PCIE-SW** | `level0PcieMix`，Mesh 未全连 | 显式选择器 | 数据<16MB：`AicpuAllGatherParallelMeshNHR`；≥16MB：`AicpuAllGatherPipeLineMeshNHR`；Mesh 全连：`AicpuAllGatherSoleMesh` |
| PCIE-SW | CCU 引擎 | 显式选择器 | 全连：`CcuMSAllGatherSoleMesh` / `CcuSchedAllGatherSoleMesh`；非全连：CCU 直接不支持 |

**三个容易踩的点**：

1. A3 不是恒定三级：L2 由 `level2RankSize>1` 门控；单超节点 A3 实际 2 级，单 Server 只有 L0。
2. 950 表里“成本模型”的行不保证选到某个固定名字，它是在候选集里比 cost；只有“显式选择器”的行才是分支直接返回。
3. RHD 系列（`*SequenceMeshRHD`、`*RHDRHD`、两个 DPU RHD 变体）默认被 `topoCustomCheck=false` 过滤，只有 `HCCL_ALGO` 显式指定或 tuner 接管才可能选中，不在上表默认路径里。
