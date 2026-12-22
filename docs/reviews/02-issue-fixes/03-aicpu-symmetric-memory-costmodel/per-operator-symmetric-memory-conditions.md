# HCCL 各算子对称内存开启条件（以最终实际生效为准）

> 基线：`cann/hccl` 分支 `feature/sym-costmodel-agv-reduce` 当前工作区（2026-12-02）。
> 范围：AICPU_TS / AIV 引擎，AllReduce、ReduceScatter、ReduceScatterV、Reduce、AllGather、AllGatherV、Broadcast、Scatter、AllToAll、AllToAllV、AllToAllVC，以及 Send/Recv/BatchSendRecv/Barrier。
> 配套：同目录《aicpu-symmetric-memory-costmodel-analysis.md》讲 costmodel 改造；本文只回答"最终到底走不走对称内存"。
> 说明：行号会随代码演进漂移，关键逻辑以函数名和条件为准。

---

## 0. 结论速览

1. **普通执行路径的唯一策略裁决点是 `HcclExecOp` 内的 `RefreshSymmetricMemory`**，不是算子入口的 `CheckAndSetSymmetricMemory`。
2. 入口探测只负责：查窗口、写偏移、置 `symMemChecked`，并把 `supportSymmetricMemory` 作为 **Selector / cost model 的选路提示**。
3. 两个例外不经过 Refresh：
   - **AIV 指令缓存命中**：入口直接重放对称指令集；
   - **插件算法**：`pluginSelected` 分支在 Refresh 前直接执行并返回。
4. **图模式静态路径恒不开启**（固定 `OpMode::OFFLOAD`）；但**动态 shape 图执行**会调用单算子 `OPBASE` 接口，窗口已注册时可以真正开启。
5. 入口置位后被 Refresh 清掉是常态；入口没探测也可能被 Refresh 补探测。判断"最终生效"必须看 Refresh 之后的 flag 和 executor/template 的实际消费。

---

## 1. 判定链路

```text
算子入口
  └─ CheckAndSetSymmetricMemory(param)          // 仅 version>=9.1.0 && OPBASE 时执行
       ├─ symMemChecked = true
       ├─ 按 NeedSymMemInputSide 探测 input/output 窗口
       ├─ AIV：in-place 拦截、LSA 覆盖校验
       └─ supportSymmetricMemory = 窗口是否可用
  └─ Selector / cost model                       // 消费 flag 做选路、savedB 扣减
  └─ HcclExecOp
       └─ RefreshSymmetricMemory                 // 按最终 engine + algName + topo 重判，可能清 flag
            ├─ symMemAllowed == false  → 清 false 并返回
            ├─ symMemChecked == true   → 只按窗口有效性 / AIV in-place / LSA 恢复
            └─ symMemChecked == false  → 补探测
  └─ executor / template                         // 真正使用 inputSymWindow/outputSymWindow
```

### 例外路径

| 路径 | 是否经过 Refresh | 对称内存行为 |
|---|---|---|
| AIV 指令缓存命中 | 否 | `cachedSymMode != 0` 时自行探测、校验窗口签名、刷新对端 VA 表并重放对称指令集（`op_common.cc:702-795`） |
| 插件算法 | 否 | `pluginSelected` 在 Refresh 前执行插件并返回（`op_common.cc:1423-1429`） |
| 9.0.0 CCU 老流程 / CCU FastLaunch / rankSize==1 | 否 | 提前返回，不涉及对称窗口 |
| 图模式静态 Direct/Refresh | 是（OFFLOAD） | Refresh 首段直接清 false |
| 图模式动态 shape | 是（OPBASE） | 走单算子接口，可正常判定 |

---

## 2. 所有算子共用的硬门禁

`RefreshSymmetricMemory` 的判定结构（`src/ops/op_common/op_common.cc:5708-5783`）：

```text
version >= CANN_VERSION(9,1,0)
&& opMode == OPBASE
&& AIV 引擎必须位于 UBX
&& 命中 UBX / Server / Dayu 之一
&& 通过算子级附加条件
&& 窗口有效
&& 非 AIV in-place 违规
&& AIV LSA 覆盖全部 rank
&& 非 Dayu 单级非白名单算子
```

### 2.1 三条放行通道

| 通道 | 条件 | 备注 |
|---|---|---|
| **UBX** | `level0Topo == MESH_1D_CLOS && !level0PcieMix`，再按"引擎 + 最终算法"过白名单 | `IsUbxAicpuTsSymAlg` / `IsUbxAivSymAlg`（`op_common.cc:5624-5693`） |
| **Server** | `level0Topo == MESH_1D && engine == AICPU_TS && !level0PcieMix` | **不限制 `topoLevelNums`**；AG / Broadcast / A2A / A2AVC / Scatter 在此通道无算法白名单 |
| **Dayu** | `CheckDayuMainboard()`（mainBoardId 0x48）`&& engine == AICPU_TS && topoLevelNums == 1` | 之后还要过 `IsDayuSymMemAllowedOp`，仅允许 **AllGather / AllToAll / AllReduce / ReduceScatter** |

> ⚠️ Dayu 过滤是叠加的：只要 `isDayu && AICPU_TS && 单级` 成立，即使同时满足 Server 通道，`AllGatherV / Broadcast / Scatter / Reduce / ReduceScatterV / AllToAllVC` 也会被清掉（`op_common.cc:5764-5766`）。

### 2.2 窗口有效性

```cpp
// sym_mem_gate.cc:72-78
input 侧有效 = !NeedSymMemInputSide(opType)
             || inputPtr == nullptr || inputSize == 0
             || inputSymWindow != nullptr;
output侧有效 = outputPtr == nullptr || outputSize == 0
             || outputSymWindow != nullptr;
```

- `NeedSymMemInputSide` 对 `SCATTER` 和 `REDUCE` 返回 `false`：这两个算子**只要求 output 侧窗口**（`sym_mem_gate.cc:67-70`）。
- 其余算子（含 `REDUCE_SCATTER_V`）要求双侧；某一侧 ptr 为空或 size 为 0 时该侧不要求窗口。

### 2.3 AIV 专属门禁

- **in-place**（`op_common.cc:5554-5584`，仅 AIV 生效）：
  - AllGather / ReduceScatter / AllToAll：任意地址区间重叠 → 拒绝；
  - AllReduce：同址放行，部分重叠拒绝；
  - 其他 opType 不拦。
- **LSA 覆盖**（`op_common.cc:5523-5546`、`:5845-5851`）：所有 rank 必须能换算成 LSA WorldTeam memberId，否则 AIV 回退非对称。

---

## 3. 各算子最终生效条件

> 下表"入口探测"只影响窗口是否预先查好、Selector 是否按零拷贝选路，**不直接决定最终结果**。

### 3.1 总表

| 算子 | 入口探测时机与条件 | 最终通道 | 最终算法白名单 | 额外条件 | 窗口侧 |
|---|---|---|---|---|---|
| **AllReduce** | Selector 前；仅 `version>=9.1.0 && OPBASE`，无拓扑/引擎/大小限制（`all_reduce.cc:232-235`） | UBX / Server / Dayu | UBX-AICPU_TS：`AicpuAllReducePipeLineMeshNHR`（单级）、`AicpuAllReduceConcurMeshTwoShotNHR`（单级）；UBX-AIV：`AivAllReduceSoleMeshTwoShot`；Server/Dayu：过确定性白名单 | 类型/规约；AIV 同址放行、部分重叠拒绝；AICPU_TS 不限 in-place | 双侧 |
| **ReduceScatter** | Selector 前；`version>=9.1.0 && OPBASE && outputSize >= 4MiB`（`reduce_scatter.cc:235-239`） | UBX / Server / Dayu | UBX-AICPU_TS：`AicpuReduceScatterPipeLineMeshNHR`（单级）、`AicpuReduceScatterConcurMeshNHR`（单级）；UBX-AIV：`AivReduceScatterSoleMesh`；Server/Dayu：过确定性白名单 | **`inputPtr != outputPtr`**；UBX concurrent 拓扑且 `<4MiB` 拒绝 | 双侧 |
| **ReduceScatterV** | **Selector 之后**；`version>=9.1.0 && OPBASE && AICPU_TS && MESH_1D && !pcieMix && 单级 && algName=="AicpuReduceScatterVSoleMesh" && 非空 && inputPtr!=outputPtr && 非64位 && 非PROD && inputSize > 128MiB`（`reduce_scatter_v.cc:382-416`） | **仅 Server** | 必须切到 `AicpuReduceScatterVSoleMeshChunk` | 探测成功且**全 rank sendCounts > 0** 才切算法；`inputSize <= 128MiB` 时主动 `symMemChecked=true` 阻断 Refresh 补探测 | 双侧 |
| **Reduce** | Selector 前；仅 `version>=9.1.0 && OPBASE`（`reduce.cc:261-264`） | **仅 Server + 多级** | `AicpuReduceSoleNHR`、`AicpuReduceParallelMeshNHR`、`AicpuReduceParallelNHRNHR`（`sym_mem_gate_alg.h:22-26`） | 单级直接 false；无 in-place 限制；仅 root 终局零拷贝 | **仅 output** |
| **AllGather** | Selector 前；仅 `version>=9.1.0 && OPBASE`（`all_gather.cc:221-223`） | UBX / Server / Dayu | UBX-AICPU_TS：`AicpuAllGatherPipeLineMeshNHR`（单级）、`AicpuAllGatherConcurMeshNHR`；UBX-AIV：`AivAllGatherSoleMesh`；Server：无算法白名单；Dayu：AG 在白名单内 | UBX concurrent 拓扑且 `inputSize < 8MiB` 拒绝；AIV in-place / LSA | 双侧 |
| **AllGatherV** | Selector 前；仅 `version>=9.1.0 && OPBASE`（`all_gather_v.cc:371-374`） | **仅 Server** | 必须 `AicpuAllGatherVSoleMesh` | UBX 恒 false；Dayu 单级被 op 白名单清掉 | 双侧 |
| **Broadcast** | Selector 前；仅 `version>=9.1.0 && OPBASE`（`broadcast.cc:276-278`） | **仅 Server** | 无 | UBX 恒 false；AIV 恒 false；Dayu 单级被清；同址 buffer | 同一侧 |
| **Scatter** | **Selector 之后**；`version>=9.1.0 && OPBASE && AICPU_TS && MESH_1D && !pcieMix`（`scatter.cc:182-186`） | **仅 Server** | 无 | UBX 恒 false；Dayu 单级被清；RHD 算法执行期主动回退 | **仅 output** |
| **AllToAll** | dispatch 开头；仅 `OPBASE && version>=9.1.0 && opType ∈ {ALLTOALL, ALLTOALLVC}`（`all_to_all_v.cc:713-736`） | UBX / Server / Dayu | UBX-AICPU_TS：`AicpuAllToAllSoleMeshMultiJetty`（单级）、`AicpuAllToAllSoleMeshConcurrent`；UBX-AIV：`AivAllToAllSoleMesh`；Server：无算法白名单；Dayu：A2A 在白名单内 | 4MiB / 1MiB 阈值；AIV in-place / LSA | 非空侧 |
| **AllToAllV** | **不探测** | — | — | **永不生效** | — |
| **AllToAllVC** | 同 AllToAll | **仅 Server** | 无 | UBX 恒 false；AIV 恒 false；Dayu 白名单不含 | 非空侧 |
| **Send / Recv / BatchSendRecv / Barrier** | 不探测 | — | — | **永不生效** | — |

### 3.2 Reduce 族细节

#### 类型与规约门禁（`sym_mem_gate.cc:17-29`）

| 引擎 | 排除 | 放行 |
|---|---|---|
| **AICPU_TS** | `INT64 / UINT64 / FP64`、`HCCL_REDUCE_PROD` | 其余 |
| **AIV** | `UINT64 / FP64`、`PROD` | **INT64 放行**（AIV 是 UB 本地归约） |

- `ReduceScatterV` 取 `vDataDes.dataType`，其余取 `DataDes.dataType`。

#### 确定性白名单（`sym_mem_gate.cc:31-63`）

- `AicpuAllReduceSoleNHR` / `AicpuReduceScatterSoleNHR`：**不受拓扑级数限制**，先放行；
- 其余算法：`topoLevelNums != 1` 一律拒绝；
- 单级白名单：
  - AR：`AicpuAllReducePipeLineMeshNHR`、`AicpuAllReduceSoleMeshChunkTwoShot`、`AicpuAllReduceConcurMeshTwoShotNHR`、`AicpuAllReduceSoleNHRMultiLink`、`AivAllReduceSoleMeshTwoShot`
  - RS：`AicpuReduceScatterPipeLineMeshNHR`、`AicpuReduceScatterSoleMeshChunk`、`AicpuReduceScatterConcurMeshNHR`、`AicpuReduceScatterSoleNHRMultiLink`、`AivReduceScatterSoleMesh`
  - RSV：`AicpuReduceScatterVSoleMeshChunk`

#### Reduce 的执行期特殊性

`Reduce` 只探测 output 窗口。复用的 RS/AG 模板要求 `supportSymmetricMemory && inputSymWindow != nullptr` 才走远端直访（`ins_temp_reduce_scatter_mesh_1D.cc:131-133` 等），因此：

- 中间 RS / AG 阶段**必然回退 CCL**；
- 只有 **root 终局回拷**能省掉一份本地拷贝。
- 即 `Reduce` 即使 flag=true，也只是**部分消费**对称内存。

### 3.3 AllToAll 阈值（`op_common.cc:5588-5619`）

- `dataSize = sendCounts[0] * sendType` 的字节数；
- `concurrentTopo = userRankSize<=4 && 单级 && mesh 数==clos 数`：
  - **只要命中 concurrentTopo 且 `dataSize < 4MiB`，所有算法都拒绝**（包括 MultiJetty）；
- `multiJetty && userRankSize==8 && dataSize < 1MiB` 额外拒绝。

### 3.4 AllToAll 入口探测的字段缺口

`PreCheckSymmetricMemory` 只填了 `hcclComm / inputPtr / inputSize / outputPtr / outputSize`，**没有填 `probeParam.engine` 和 `probeParam.opType`**（默认 `COMM_ENGINE_RESERVED` / `HCCL_CMD_INVALID`）。因此入口阶段：

- AIV in-place 拦截不生效；
- LSA 覆盖校验不执行；
- `NeedSymMemInputSide` 对 INVALID 恒为 true。

这些只在 Refresh 用真实 `param.engine/opType` 时补判。入口结果会先带入 `param.supportSymmetricMemory` 供 Selector / cost model 使用，属于"选路期乐观、执行期再收紧"。

---

## 4. `RefreshSymmetricMemory` 清 flag 全量清单

| # | 清 flag 条件 | 位置 |
|---|---|---|
| 1 | `GetHcommVersion() < 9.1.0` 或 `opMode != OPBASE`（图模式 OFFLOAD 一律） | `op_common.cc:5716-5720` |
| 2 | `engine == AIV` 且非 UBX（`level0Topo != MESH_1D_CLOS` 或 `level0PcieMix`） | `op_common.cc:5717-5720` |
| 3 | 不满足 UBX / Server / Dayu 任一通道 | `op_common.cc:5723-5734` |
| 4 | UBX 上最终 `algName` 不在该 opType 的 UBX 白名单（含回退后 algName 已变化） | `op_common.cc:5624-5693` |
| 5 | Dayu 单级且 opType 不在 `{AG, A2A, AR, RS}` | `op_common.cc:5695-5706`、`:5764-5766` |
| 6 | AR/RS/RSV/Reduce：数据类型或 reduceType 不满足 `IsReduceOpSymMemAllowed` | `sym_mem_gate.cc:17-29` |
| 7 | AR/RS/RSV/Reduce：最终算法不在确定性白名单 | `sym_mem_gate.cc:31-63` |
| 8 | RS/RSV：`inputPtr == outputPtr` | `op_common.cc:5750-5754` |
| 9 | AGV：最终算法不是 `AicpuAllGatherVSoleMesh` | `op_common.cc:5736-5739` |
| 10 | A2AV：opType switch 无 case，default false | `op_common.cc:5759-5762` |
| 11 | 上述任一通道/算子条件不满足，统一清 false | `op_common.cc:5768-5772` |
| 12 | `symMemChecked==true` 时：窗口无效 / AIV in-place 冲突 / AIV LSA 未覆盖 | `op_common.cc:5774-5781` |
| 13 | `symMemChecked==false` 时补探测：探测失败 / 空句柄 / AIV in-place / LSA 未覆盖 | `CheckAndSetSymmetricMemory` `op_common.cc:5785-5853` |

### 4.1 "入口先置位、Refresh 再清"的典型

1. **AIV 非 UBX**：入口能探测成功，Refresh 第 2 条直接清。
2. **UBX 上选中非白名单算法**：例如 AllGather 4P concurrent 且 `dataSize<=512KB` 选到 `AicpuAllGatherSoleMesh`，入口窗口可用，但 UBX 白名单只在 PipeLine/Concur，Refresh 因**算法不在白名单**清掉（不是因为 8MB；8MB 只约束 `ConcurMeshNHR`）。
3. **AllGatherV 在 UBX**：入口会探测，但 UBX 白名单没有 `ALLGATHER_V` case，Refresh 清。
4. **Broadcast 在 UBX**：UBX 对 Broadcast 恒 false。
5. **Reduce 在 UBX 或单级拓扑**：Refresh 的 Reduce 分支要求多级 + 算法白名单。
6. **RS 同址且 `outputSize>=4MiB`**：入口探测成功，Refresh 的 `inputPtr != outputPtr` 清。
7. **CCU 引擎**（未走快发早退时）：入口可能探测，三条通道都不命中，清。
8. **回退后算法变化**：入口按初始算法探测，Fallback 把 `algName`/engine 换掉，Refresh 按新算法重判。

### 4.2 "入口没探测、Refresh 补探测"

- **ReduceScatter `outputSize < 4MiB`**：入口不探测；若最终算法是 Server 可达的 `AicpuReduceScatterSoleNHR`（多级）或 `SoleMeshChunk`（单级），Refresh 的 `symMemChecked=false` 分支会补探测并开启。
- **Scatter 入口条件不满足但后续回退到 AICPU_TS**：入口没探测，Refresh 在 Server 通道命中时补探测。

### 4.3 "入口主动阻止 Refresh 补探测"

- **ReduceScatterV `inputSize <= 128MiB`**：入口显式 `symMemChecked=true; supportSymmetricMemory=false`（`reduce_scatter_v.cc:413-415`），Refresh 不会再探测。
- **AIV in-place 早退**：`CheckAndSetSymmetricMemory` 首行已置 `symMemChecked=true`，in-place 早退不会回退该标记；若随后回退到 AICPU_TS，Refresh 不会补探测，窗口为空 → 保持 false。

---

## 5. 执行期"真正消费"的判据

`RefreshSymmetricMemory` 置 true 后，还需 executor/template 真正使用窗口：

| 引擎 | 消费方式 |
|---|---|
| **AICPU_TS** | `RestoreChannelMap` → `FillChannelSymWinPeerAddrs` → `GetSymWinRemoteMem`，写 `channel.remoteInput/OutputGraphMode.addr`（`template_utils.cc:969-1006`） |
| **AIV** | 不走 channel，走 `FillAivSymWinPeerAddrs` → `RefreshAivSymPeerTable` 写 `aivCommInfo` 对端 VA 表（`op_common.cc:1878-1917`）；kernel 侧还要求 `gmSymIn/OutBase` 非零且地址条件满足（`aiv_communication_base_v2.h:252-255`） |

已知 **flag=true 但实际不用/部分用** 的情况：

1. **Reduce**：只有 root 终局回拷零拷贝，中间 RS/AG 回退 CCL；
2. **Scatter RHD**：`ScatterSequenceAicpu3LevelExecutor` 按算法名主动回退 CCL（`scatter_sequence_aicpu_executor_3level.cc:206-220`）；
3. **Broadcast 非 sole/parallel/sequence_3level executor**：concurrent、omnipipe、通用 sequence、sequence_rhd 没有对称消费逻辑；
4. **AllToAllVC**：模板只发不收，只有发送侧用 `remoteOutputGraphMode`；
5. **AIV kernel**：地址条件不满足时会自行关闭 sym 开关。

---

## 6. 速查伪代码

```text
AllReduce:
  OPBASE && Hcomm>=9.1.0
  && [ UBX + AICPU_TS + (PipeLineMeshNHR单级 | ConcurMeshTwoShotNHR单级)
     | UBX + AIV  + AivAllReduceSoleMeshTwoShot
     | Server MESH_1D + AICPU_TS + 确定性白名单（多级仅 SoleNHR）
     | Dayu 单级 + AICPU_TS + 确定性白名单 ]
  && 类型/规约合法 && 双侧窗口有效 && AIV 非重叠、LSA 覆盖

ReduceScatter:
  同上，算法换成 RS 白名单；额外要求 inputPtr != outputPtr；
  UBX concurrent 拓扑 <4MiB 拒绝

ReduceScatterV:
  Server MESH_1D + AICPU_TS + !pcieMix + 单级
  && alg == AicpuReduceScatterVSoleMeshChunk
  && inputSize > 128MiB && 全 rank sendCounts>0
  && inputPtr != outputPtr && 类型合法 && 双侧窗口有效
  （UBX / Dayu 均不可达）

Reduce:
  Server MESH_1D + AICPU_TS + !pcieMix + 多级
  && alg ∈ {AicpuReduceSoleNHR, AicpuReduceParallelMeshNHR, AicpuReduceParallelNHRNHR}
  && 类型合法 && 仅 output 窗口有效
  （UBX 不可达；Dayu 单级因单级直接 false）

AllGather:
  [ UBX + AICPU_TS + (PipeLineMeshNHR单级 | ConcurMeshNHR，concurrent<8MiB 拒绝)
  | UBX + AIV + AivAllGatherSoleMesh
  | Server MESH_1D + AICPU_TS + !pcieMix（无算法白名单、不限级数）
  | Dayu 单级 + AICPU_TS ]
  && 双侧窗口有效 && AIV 非 in-place、LSA 覆盖

AllGatherV:
  只有 Server MESH_1D + AICPU_TS + !pcieMix
  && alg == AicpuAllGatherVSoleMesh && 双侧窗口有效

Broadcast:
  只有 Server MESH_1D + AICPU_TS + !pcieMix
  && 窗口有效（同址）
  （flag=true 不代表所有 executor 都消费）

Scatter:
  只有 Server MESH_1D + AICPU_TS + !pcieMix
  && output 窗口有效（input 侧不要求）
  （RHD 算法会回退非对称）

AllToAll:
  [ UBX + AICPU_TS + (MultiJetty单级 | Concurrent)，按 4MiB/1MiB 阈值
  | UBX + AIV + AivAllToAllSoleMesh
  | Server MESH_1D + AICPU_TS + !pcieMix
  | Dayu 单级 + AICPU_TS ]
  && 非空侧窗口有效；AIV 还要非 in-place、LSA 覆盖

AllToAllV:   永不支持
AllToAllVC:  只有 Server MESH_1D + AICPU_TS + !pcieMix
Send/Recv/BatchSendRecv/Barrier: 永不支持
```

---

## 7. 代码位置索引

| 内容 | 位置 |
|---|---|
| `RefreshSymmetricMemory` | `src/ops/op_common/op_common.cc:5708-5783` |
| `CheckAndSetSymmetricMemory` | `src/ops/op_common/op_common.cc:5785-5853` |
| UBX AICPU_TS 白名单 | `src/ops/op_common/op_common.cc:5624-5672` |
| UBX AIV 白名单 | `src/ops/op_common/op_common.cc:5676-5693` |
| Dayu 算子白名单 | `src/ops/op_common/op_common.cc:5695-5706` |
| AIV in-place 判定 | `src/ops/op_common/op_common.cc:5554-5584` |
| AIV LSA 覆盖 | `src/ops/op_common/op_common.cc:5523-5546`、`:5845-5851` |
| 类型/规约门禁 | `src/ops/op_common/sym_mem_gate.cc:17-29` |
| 确定性白名单 | `src/ops/op_common/sym_mem_gate.cc:31-63` |
| input 侧探测策略 | `src/ops/op_common/sym_mem_gate.cc:67-70` |
| 窗口有效性 | `src/ops/op_common/sym_mem_gate.cc:72-78` |
| Reduce 白名单 / cost 资格 | `src/ops/op_common/sym_mem_gate_alg.h:22-39` |
| AIV 缓存重放 | `src/ops/op_common/op_common.cc:702-795` |
| AICPU 对端 VA 填充 | `src/ops/op_common/algorithm/template/template_utils.cc:969-1006` |
| AIV 对端 VA 填充 | `src/ops/op_common/op_common.cc:1878-1917` |

---

## 8. 已知风险与注意事项

1. **入口 flag 与最终门禁不同口径**：cost model 的 `canZeroCopy` 只看 `opParam.supportSymmetricMemory`，不校验最终拓扑/引擎/白名单。会出现"选路时扣了 savedB、执行时 Refresh 清 flag"的组合（如 RS 同址、AIV 非 UBX、AGV 在 UBX、CLOS/PCIe 上的 A2A），影响选路正确性，不改变最终是否对称。
2. **图模式静态/动态分叉**：静态 Direct/Refresh 恒 OFFLOAD、不开启；动态 shape 走单算子 OPBASE，窗口注册后可开启。同一张图两条路径可能选到不同算法。
3. **AIV 缓存命中绕过 Refresh**：`cachedSymMode != 0` 时按本次窗口签名决定是否重放对称指令集；`param.supportSymmetricMemory` 甚至可能保持 false。
4. **AICPU task cache 与单侧窗口**：`FillSymmetricMemForCache` 要求双侧窗口都存在，而 `Reduce/Scatter` 设计上只探测 output 侧，因此对称 `Reduce/Scatter` 无法命中 AICPU task cache（`aicpu_task_cache_utils.cc:18-24`、`kernel_launch.cc:820-828`）。
5. **逐 peer 取址接口缺失**：host 侧 `HcclCommSymWinGet` 通过只代表窗口存在；AICPU 模板逐 peer 取址还依赖 device 侧 `HcclSymWinGetRemoteAddr` / `HcclSymWinGetPeerPointer`，缺失时会直接报错而非回退非对称。
6. **Dayu 与 Server 通道叠加**：Dayu 单级板上非白名单算子即使满足 Server 条件也会被清；Dayu 多级板不触发 Dayu 过滤，Server 通道仍可能放行 `Reduce` 等算子。
7. **`IsSymMemWindowValid` 的"空侧不要求窗口"语义**：一侧 ptr 为空或 size 为 0 时该侧窗口可以为空；不要把"双侧必须有效"当成所有情况的硬条件。
