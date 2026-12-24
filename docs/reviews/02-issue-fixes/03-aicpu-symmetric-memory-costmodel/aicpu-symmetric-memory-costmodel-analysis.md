# HCCL AICPU 对称内存 costmodel 适配方案

> 基线：`cann/hccl` master `b1ed8ff4`（2026-11 同步）。范围：AICPU_TS 引擎，全15算子。
> 本版补充 AllGatherV/Reduce：两者数据面已支持零拷贝（master `a6370823`），但 cost 系数未扣减、入口探测仍在选路之后。
> 详细调研的完整版未随博客发布；本篇保留可公开的适配方案与结论，验证材料见同目录[验证报告](verification-report.md)。

## 1. 现状

**对称内存（零拷贝）**：用户 buffer 注册对称窗口后，AICPU 直接读写远端用户 buffer，省掉"用户 buffer↔CCL 中转 buffer"的本地拷贝。生效条件：版本≥9.1.0、单算子模式、AICPU_TS 引擎、机内 MESH_1D 拓扑（UBX 机型有例外算法清单），AllReduce/ReduceScatter/ReduceScatterV/Reduce 还要求非64位类型、非PROD、算法在确定性白名单内（`op_common.cc:5708-5782`、`sym_mem_gate.cc:15-62`）。AllGatherV 仅 `AicpuAllGatherVSoleMesh` 生效；Reduce 仅 root 侧生效、且只探测 output 窗口（`NeedSymMemInputSide`，`sym_mem_gate.cc:64-69`）。

**15个算子分四档**：

| 档 | 算子 | 说明 |
|---|---|---|
| 已支持零拷贝(9) | AllGather、Broadcast、AllReduce、ReduceScatter、AlltoAll、AlltoAllVC、AllGatherV、Reduce、ReduceScatterV | 只有白名单里的部分算法生效。AG 省中转拷贝、留本rank自己那份；Broadcast 全免；AR/RS 留一份结果搬运、规约计算照旧；AlltoAll 留自己发给自己那份；AGV 省中转回写、留本rank自己那份；Reduce 只省 root 终局回拷。**RSV 由入口直接切换、不参与 cost 竞争**。**RS Parallel 没生效**（白名单挡掉） |
| 代码备好没启用(1) | Scatter | 模板里有零拷贝分支但没接通，本次不涉及 |
| 还不支持(4) | AlltoAllV、Send、Recv、BatchSendRecv | 数据面还没支持零拷贝，本次不涉及 |
| 用不上(1) | Barrier | 不搬数据，纯同步 |

**cost 是怎么算的**：通信域内首次选路时惰性算一次系数 A/B/C/D 并缓存（`selector_engine.cc:317-378`）；每次调用按 `cost=(A/util+B+规约项)×数据量+C` 算出各算法 cost 选最小（`cost_table.cc:205-260`、`CalcAlgCost:424-500`，B 项在 :466）。其中 **B 就是本地拷贝项**（拷贝份数/1400GB/s）。

**问题**：
- 绝大多数算法的 B 没把零拷贝省掉的拷贝扣掉，导致零拷贝算法的 cost 被高估、选路选不对；**AGV/Reduce 数据面已支持零拷贝（master `a6370823`），但模板未声明 savedB，其中 AGV 的 B 还少计了 N−1 份中转回写**。
- 已经扣了的（OmniPipe 的 B、Concurrent 的切分权重）有两个毛病：① **探测太晚**——AGV/Reduce 选完算法才去查窗口（`all_gather_v.cc:370-378`、`reduce.cc:260-271`），算系数时还不知道这次能不能走零拷贝（仅 AG 已提前；Broadcast 尚无入口探测、A2A 选路后才回填，仍需本次处理）；② **缓存写死**——系数只算一次就缓存，首次调用能不能走零拷贝被固定住，后面换了 buffer 也不更新。
- 选路分两条轨道：MESH_1D 或 Ascend960 走 cost 比较，其余机型走规则选路（`op_common.cc:236-239`）；CLOS 机型禁用零拷贝。本方案改的是 cost 这条轨道。

## 2. 目标

每次调用算 cost 时，这次能走零拷贝就把 B 里省掉的拷贝扣掉，覆盖所有已支持零拷贝的算法（含 AGV/Reduce；多段算法的每一段都扣）。**不改数据面、不改选路架构、不动模板执行逻辑、不绕过确定性白名单。**

## 3. 怎么改（6处）

**核心做法：算系数时 B 固定按非对称路径算，另加一个字段 `savedB` 记下"零拷贝能省掉多少 B"；每次调用算 cost 时，判断这次能走零拷贝就用 `B−savedB`。** "能省多少"是算法固定属性、随缓存没问题；"这次能不能省"每次调用现判——缓存写死的毛病就没了。

| # | 改什么 | 在哪 | 解决什么 |
|---|---|---|---|
| 1 | 系数结构加 `savedB` 字段，每个算法算系数时顺手声明 | `cost_model.h` + 各算法 `CalcCostCoeff` | 省多少由最懂数据路径的地方声明，多段算法每段各自声明 |
| 2 | 算 cost 时按条件扣 `savedB` | `cost_table.{h,cc}` | 每次调用动态扣减 |
| 3 | 窗口探测提前到选路前 | `all_gather.cc`（已完成）；`broadcast.cc`/`all_to_all_v.cc`/`all_gather_v.cc`/`reduce.cc`（本次） | 算 cost 时能看到这次能不能走零拷贝 |
| 4 | 算系数时固定按非对称算 | OmniPipe/Concurrent 共6个 executor | 不再把首次调用状态写死进缓存 |
| 5 | AGV：B 补到 N + 声明 savedB；OFFLOAD 由谓词放行 | `ins_temp_all_gather_v_mesh_1D.cc` + `cost_table.cc` | 非对称 = own 1 + 中转回写 N−1；远端直访（sym/OFFLOAD）省 N−1 |
| 6 | Reduce：SoleNHR 声明 savedB；Parallel 终局回拷并入 B | `reduce_nhr.cc`、`reduce_parallel_executor.cc` | root 终局回拷 1 份全量，sym 省掉 |

## 4. 关键代码

**① 加字段**（`cost_model.h`，跟在 `reduceCopies` 后面；现有 `{A,B,C,D}` 初始化自动补0，约234处注册不用动，缓存按 sizeof 自适应）：
```cpp
struct CostModelParam {
    float A, B, C, D;
    float reduceCopies = 0.0f;
    // 零拷贝能省掉的本地拷贝项，是 B 的一部分，和 B 同单位。
    // B 始终按非对称算；每次调用算 cost 时能走零拷贝就 max(B-savedB, 0)。
    float savedB = 0.0f;
};
```
> 为什么直接存 B 的量而不是拷贝份数：份数换算成 B 要除以本地拷贝带宽，这个带宽是固定值，算系数时就能除好，没必要每次调用再换算（`reduceCopies` 存份数是因为它的换算随数据类型每次调用变，不一样）。

**② 声明示例**（AG SoleMesh，`ins_temp_all_gather_mesh_1D.cc:19-52`：B=B1+B2，零拷贝省掉 B1）：
```cpp
float B1 = 0, B2 = 0;
if (param.inputBuffer != param.scratchBuffer) CalcLocalCopyParams(param.dataRatio, AICPU, B1); // 用户→中转
if (param.inputBuffer != param.outputBuffer)  CalcLocalCopyParams(param.dataRatio, AICPU, B2); // 用户→输出
B = B1 + B2;                       // 始终按非对称算
float savedB = B1;                 // 零拷贝省掉的就是 B1
params.push_back({A, B, C, D, 0.0f, savedB});
```

**AR/RS 模板把确定性白名单自检放进 savedB**：白名单是"算法×拓扑"的静态属性，归 savedB（算系数时判一次、随缓存）。`CalcCostCoeffParam` 已带 algName+topoInfo，模板据此自检；共享模板按 algName 区分，RS Parallel/Sequence 等休眠算法自然得 savedB=0：
```cpp
// InsTempReduceScatterNHR::CalcCostCoeff 内（B 仍按非对称算）
float savedB = 0;
if (IsReduceOpSymMemDeterministic(param.algName, param.topoInfo, HcclCMDType::HCCL_CMD_REDUCE_SCATTER))
    CalcLocalCopyParams(param.rankSize / 2.0f - 1, AICPU, savedB);   // 省 N/2−1 份
params.push_back({A, B, C, D, 0.0f, savedB});
```

> **RS/AR 的前置修正（master 核验发现）**：
> - `AicpuReduceScatterSoleNHR` 的 executor 构造 `CalcCostCoeffParam` 时把 `topoInfo` 传成 `nullptr`（`ins_v2_reduce_scatter_sole_executor.cc:95-97`），而 `IsReduceOpSymMemDeterministic` 收到 nullptr 直接返回 false（`sym_mem_gate.cc:32-34`）——按②写法 RS 的 savedB 恒为 0。需改为传 `topoInfo`，或在 executor 层算 savedB 再下发。
> - `IsReduceOpSymMemDeterministic` 只判级数+算法，不判 level0 拓扑/PCIeMix/engine（`sym_mem_gate.cc:36-51`）；AR 入口在 Selector 前只按版本+OPBASE 探测（`all_reduce.cc:232-235`），CLOS 上 flag 会为 true。savedB 自检必须补 topology/engine 门禁，否则 CLOS 误扣。
> - RS 入口探测有 4MiB 门限（`reduce_scatter.cc:236-239`），server MESH_1D 小数据在 cost 阶段看不到窗口（Refresh 执行前才补探测），cost 不会扣减；需把门限限定到 UBX 分支或明确该档不参与扣减。

**③ 算 cost 时扣减**（`cost_table.cc:424-500`，B 项在 :466；谓词只收 opParam，CalcAlgCost 签名无需改）：
```cpp
bool canZeroCopy = IsSymMemCostEligible(opParam);  // 每算法判一次
// 每段：
float effB = canZeroCopy ? std::max(params[idx].B - params[idx].savedB, 0.0f) : params[idx].B;
float abCost = (params[idx].A / util + effB + bReduces[idx]) * static_cast<float>(dataSize);
```

**④ 判断这次能不能走零拷贝**（新增函数，约10行）：

静态资格（算法×拓扑是否支持零拷贝、AR/RS/Reduce 确定性白名单）在算系数时由 savedB 表达（见②），但 **savedB 只承担“算法/模板”这一层**：拓扑/engine/Dayu 等静态门禁必须由探测在置 flag 前判掉（否则 AR/RS 的 savedB 会在 CLOS 误扣，见②前置修正）；dtype/PROD 因是 per-call 输入，放在谓词。谓词因此只剩**每次调用才知道的动态条件**：窗口状态、RS input≠output、Reduce/AR/RS 的 64bit/PROD。**例外**：AGV 的 OFFLOAD 图模式也走远端直访（`enableRemoteMemAccess` 含 OFFLOAD），同样省回写，需在谓词里额外放行。

> **补充修正**：dtype/reduceType 是 per-call 输入，`CalcCostCoeffParam` 里没有，savedB 表达不了；探测入口 `CheckAndSetSymmetricMemory` 也不校验 64bit/PROD。因此谓词必须显式调 `IsReduceOpSymMemAllowed(param)`，否则 64bit/PROD 会在 cost 阶段误扣 savedB（AR/RS/Reduce 都适用）。

```cpp
bool IsSymMemCostEligible(const OpParam& param) {
    // AGV 图模式（OFFLOAD）同样走远端直访、省回写；sym 的静态门禁需已在探测时完成
    if (param.opType == HcclCMDType::HCCL_CMD_ALLGATHER_V)
        return param.opMode == OpMode::OFFLOAD || param.supportSymmetricMemory;
    if (!param.supportSymmetricMemory) return false;
    switch (param.opType) {
        case HcclCMDType::HCCL_CMD_ALLREDUCE:
        case HcclCMDType::HCCL_CMD_REDUCE_SCATTER:
        case HcclCMDType::HCCL_CMD_REDUCE_SCATTER_V:
        case HcclCMDType::HCCL_CMD_REDUCE:
            if (!IsReduceOpSymMemAllowed(param)) return false; // per-call 64bit/PROD，savedB 表达不了
            break;
        default: break;
    }
    if (param.opType == HcclCMDType::HCCL_CMD_REDUCE_SCATTER)
        return param.inputPtr != param.outputPtr;
    return true;
}
```
> **RS 的 input≠output**：门禁在 `RefreshSymmetricMemory`（`op_common.cc:5750-5753`），而 cost 算在选路中、早于 Refresh，inplace RS 的 flag 此时可能为 true，须在谓词排除。入口探测（`reduce_scatter.cc:235-240`）只按版本/OPBASE/输出阈值，未设此检查。

**⑤ 探测提前 + 系数固定按非对称算**：
- `all_gather.cc`：已完成，探测（`:221-223`）早于 Selector（`:226`）。
- `broadcast.cc`：目前没有入口探测（只有 Selector），需在 Selector 前补 `CheckAndSetSymmetricMemory`（版本/OPBASE 条件），算法/拓扑由 Refresh 兜底。
- `all_to_all_v.cc`：Selector 前已探测 `probeParam`（`:734`），但选路后才把窗口/开关回填给 `param`（`:776-780`）；需在 Selector 前回填 `supportSymmetricMemory`，否则 cost 阶段看不到。
- OmniPipe AG/RS/AR（`omnipipe_executor.cc:237/186/275`）：算系数时删掉 `sym?…:…` 分支，B 固定按非对称算，原来省的量改填到 `savedB`。Concurrent AG/RS/AR 算系数时把 `localParam.supportSymmetricMemory` 置 false（只改算系数这条路径，运行时切分权重不动）。

## 5. savedB 取值（N=rankSize；savedB=省掉的拷贝份数/1400GB/s）

| 算法 | 省掉份数 | B 变化 |
|---|---|---|
| AicpuAllGatherSoleMesh | 1 | 2→1 |
| AicpuAllGatherPipeLineMeshNHR(单级UBX) | N | (N+1)→1 |
| AicpuBroadcastSoleMeshTwoShot / SoleNHR | 1 | 1→0 |
| AicpuAllReduceSoleNHR / PipeLineMeshNHR | 2−1/N | 2→1/N |
| AicpuReduceScatterSoleNHR | N/2−1 | N/2→1 |
| AicpuReduceScatterSoleMeshChunk | 1 | 2→1 |
| AicpuReduceScatterPipeLineMeshNHR | N | (N+1)→1 |
| AicpuAllToAllSoleMesh / SingleChannel / MultiJetty / Concurrent | 1−1/N | 1→1/N |
| AicpuAllGatherVSoleMesh | N−1（仅 OPBASE） | OPBASE 1→N（先补全非对称口径）；OFFLOAD 保持 1；sym 后 1 |
| AicpuReduceSoleNHR | 1（全量） | 2→1 |
| AicpuReduceParallelMeshNHR / ParallelNHRNHR | 1（全量，终局 root 回拷） | 终局段补 1 份全量（替换 p6 现有部分代理），sym 后 0 |
| 其余 Reduce 算法（SoleNHRAicpuReduce、Sequence、Concurrent） | 0 | 不扣（不在白名单） |
| AG SoleNHR/HD、AR SoleMeshChunkTwoShot | 0 | B 本就≈零拷贝值 |
| 其余（RS Parallel、CLOS MultiLink、不支持/没启用的算子） | 0 | 不扣 |

> AGV 的 N−1 按最大 slice 计（`dataSize=max(counts)×dtype`）；各 rank counts 不等时实际上界为其余 rank 的 counts 之和，cost 侧拿不到 counts，取 N−1 偏保守。
> RSV 的 `AicpuReduceScatterVSoleMeshChunk` 由入口直接切换、`CalcCostCoeff` 返回空（不参与 cost 竞争），不需要 savedB。

**多段算法每段各自声明**（机制相同，无额外架构）：AG/Broadcast 的 Parallel/Sequence 首段省1份、后续段因 inplace 省0；Concurrent 按轴省（NHR 轴省 PreCopy、mesh 轴本地量不变）。声明位置就在各段算 B 的旁边，省多少对着数据路径填即可。

## 6. 代码行工作量（有效新增+修改，±20%）

| 工作项 | 行数 |
|---|---|
| `cost_model.h` 加 `savedB` 字段 | ~4 |
| ~12 个共享模板 `CalcCostCoeff` 声明 savedB（AR/RS 含白名单自检，每处 2~3 行） | ~32 |
| `CalcAlgCost` 扣减 + DFX 日志（签名无需改） | ~10 |
| `CalcCostCoeffParam` 加 `opType`（Reduce 白名单自检） | ~4 |
| `IsSymMemCostEligible` 判断函数（窗口 + RS inplace + 64bit/PROD） | ~10 |
| 探测提前（AG/Broadcast/A2A 入口重构） | ~35 |
| 探测提前（AGV/Reduce 入口重构） | ~22 |
| AGV 模板 B 补全 + savedB | ~6 |
| ReduceNHR savedB（含共享模板判空） | ~6 |
| ReduceParallel 终局段 B/savedB | ~8 |
| 抽取静态门禁共享函数（Refresh / CalcCostCoeff 同口径） | ~10 |
| OmniPipe×3 + Concurrent×3 系数固定按非对称算 | ~18 |
| 杂项（CMake/include） | ~4 |
| **合计** | **~169 行** |

核心机制（字段+扣减+64bit 谓词）仅 ~22 行；大头是探测提前的入口重构(~57)和逐模板声明(~30，分散但每处极小)。模板被 sole/parallel/sequence/concurrent 共享，改一处即覆盖所有用到它的算法段。

## 7. AGV / Reduce 实现设计（补充）

> 数据面依据 master `a6370823`（`[feat] 支持 AllGatherV、Reduce 算子的零拷贝模式`）。本节只补 costmodel 适配，不改数据面。

### 7.1 AllGatherV

**生效范围**：仅 `AicpuAllGatherVSoleMesh`（`ins_v2_all_gather_v_sole_executor.cc:274`），入口门禁 = 版本≥9.1.0 + OPBASE + AICPU_TS + level0 `MESH_1D` + `!level0PcieMix`（`all_gather_v.cc:374-378`，Refresh 同口径 `op_common.cc:5737-5739`）。PipeLineMeshNHR/DPU 不生效，savedB=0。

**本地拷贝账**（`InsTempAllGatherVMesh1D`，`dataSize=max(counts)×dtype`，executor 传 `dataRatio=1.0`，`ins_v2_all_gather_v_sole_executor.cc:240-242`）：

| 路径 | 本地拷贝 | 说明 |
|---|---|---|
| 非对称 | own 1 + 回写 N−1 = **N 份** | `LocalDataCopy` input→output[my]（`:119`、`:283-318`）；每个 peer 一次 `PostLocalCopy` scratch→output[peer]（`:137-139`、`:320-351`） |
| 对称 | **1 份** | `CalcScratchMultiple=0`（`:75-87`）；收发直落 userOut；`PostLocalCopy` 整段跳过（`:137-139`）；`LocalDataCopy` 保留 |

> **OFFLOAD 同样是远端直访**：`enableRemoteMemAccess = opMode==OFFLOAD || supportSymmetricMemory`（`ins_v2_all_gather_v_sole_executor.cc:120`），图模式下同样跳过 `PostLocalCopy`，本地只剩 own 1 份。而 costModel 按引擎缓存、不含 opMode（`selector_engine.cc:130-137`、`:450`），所以 B 不能依赖 opMode。正确做法：**B 固定 N、savedB 固定 N−1（模板“远端直访省回写”的静态属性），由 §4④ 谓词决定本次是否扣**——OFFLOAD 恒可扣（与拓扑无关）；OPBASE 仅在 `supportSymmetricMemory` 置位时扣。

**现状系数**：`CalcCostCoeff` 只在 `inputBuffer != scratchBuffer` 时计 1 份（`ins_temp_all_gather_v_mesh_1D.cc:26-28`）——这是 own 拷贝，没计 N−1 份回写。零拷贝省的正是 N−1 份，若只加 savedB 会造成 `B−(N−1)<0`（sym 仍有 own 1 份），所以 **B 必须先补到 N**。

```cpp
// InsTempAllGatherVMesh1D::CalcCostCoeff（executor 传 dataRatio=1.0）
// B/savedB 都是模板静态属性，不随 opMode/拓扑变；是否扣由谓词决定
float B = 0.0f;
float savedB = 0.0f;
CostModelManager::Global()->CalcLocalCopyParams(static_cast<float>(param.rankSize), EngineType::AICPU, B);        // own 1 + 回写 N−1
CostModelManager::Global()->CalcLocalCopyParams(static_cast<float>(param.rankSize) - 1.0f, EngineType::AICPU, savedB); // 远端直访省 N−1
params.push_back({A, B, C, D, 0.0f, savedB});
```

这里 savedB 不再做拓扑自检，前提是 `supportSymmetricMemory` 只在静态门禁（MESH_1D/非 PCIeMix/非 Dayu）通过后才置位（见下）。若实现仍保持入口最小探测，则 savedB 或谓词必须补这些门禁，否则 OPBASE 的 CLOS/Dayu 会误扣。

**探测提前**：当前 `all_gather_v.cc:370` 先 Selector、`:374-378` 再探测，cost 阶段看不到窗口。推荐把探测下沉到 Selector 的 `HcclCalcTopoInfo` 之后、算法选择之前（或入口先调 `HcclCalcTopoInfo` 再探测）：这样版本/OPBASE/引擎/MESH_1D/非 PCIeMix/Dayu 都能在置 flag 前判掉；算法白名单（仅 `AicpuAllGatherVSoleMesh`）仍由 savedB 承担，Refresh（`op_common.cc:5737-5739`）按最终 algName 兜底。**注意 `all_gather_v.cc` 目前不给 `param.hcclComm` 赋值**（靠 Selector 内部 `op_common.cc:206` 才赋），提前探测前必须补 `param.hcclComm = comm`（对照 `all_gather.cc:169`），否则 `HcclCommSymWinGet` 收到 nullptr 必然失败。`symMemChecked` 置位后 Refresh 只按窗口有效性恢复，不重复查询。

### 7.2 Reduce

**生效范围**：硬门禁 = 版本≥9.1.0 + OPBASE + AICPU_TS + level0 `MESH_1D` + `!level0PcieMix`（`reduce.cc:266-268`）。root 侧生效；只探测 output 侧（`NeedSymMemInputSide` 对 REDUCE 返回 false，`sym_mem_gate.cc:66-69`）；同址 inplace 放行（`IsSymMemInplaceOverlap` 仅对 AIV 生效，拦 AG/RS/A2A 的任意区间相交及 AllReduce 的部分重叠，AllReduce 同址放行；非 AIV 引擎不拦，`op_common.cc:5554-5583`）。算法白名单（`IsReduceOpSymMemDeterministic`，`sym_mem_gate.cc:52-58`）：`AicpuReduceSoleNHR`、`AicpuReduceParallelMeshNHR`、`AicpuReduceParallelNHRNHR`，且要求 `topoLevelNums>1`。UBX/Dayu 分支不放行（`IsUbxAicpuTsSymAlg`/`IsDayuSymMemAllowedOp` 均未列 Reduce，`op_common.cc:5624-5672`、`:5695-5704`），所以静态拓扑门禁就是 server 分支的 `level0Topo==MESH_1D && !level0PcieMix`。另需全 rank 的 recvBuf 都注册：每个 rank 用自身 outputPtr/Size 查窗口（`op_common.cc:5823-5840`），只注册部分 rank 会导致各 rank flag 不一致；非 root 的 recvBuf 只是窗口锚点。

**dtype/PROD**：`IsReduceOpSymMemAllowed`（`sym_mem_gate.cc:15-27`）是 per-call 条件，不能进 savedB；必须保留在入口探测（提前后）或 `IsSymMemCostEligible`（见 §4④修正）。注意 AICPU 路径排除 INT64/UINT64/FP64+PROD，AIV 路径允许 INT64（只排 UINT64/FP64+PROD）；本节 Reduce 走 AICPU，UT 断言按 AICPU 口径。

**① AicpuReduceSoleNHR（ReduceNHR 模板）**

| 路径 | root 本地拷贝 | 说明 |
|---|---|---|
| 非对称 | **2 份全量** | `PreCopy` input→CCL（`:280-322`）+ `PostCopy` CCL→userOut（`:497-534`） |
| 对称 | **1 份全量** | `rootUsesOutputWorkspace_ = supportSymmetricMemory && outBuffType!=HCCL_BUFFER`（`:165`），且 `myRank==root`；`inBuffType!=HCCL_BUFFER` 时 PreCopy 直接 input→userOut（`:299-310`），PostCopy 提前返回（`:507-511`） |

现有 B 已经是 2 份全量（`reduce_nhr.cc:33-34`：`dataRatio*rankSize*2`，sole 下 `dataRatio=1/rankSize`），所以 B 不用改，只加 savedB=1 份全量：

```cpp
// ReduceNHR::CalcCostCoeff（B 仍按非对称算）
float savedB = 0.0f;
// ReduceNHR 也被 AicpuReduceConcurMeshNHR 复用，其 CalcCostCoeffParam 未传 algName/topoInfo；
// 先判空，避免对 nullptr 构造 std::string
if (param.algName != nullptr && param.topoInfo != nullptr
    && IsReduceOpSymMemDeterministic(param.algName, param.topoInfo, HcclCMDType::HCCL_CMD_REDUCE)
    && IsSymMemServerTopoEligible(param.topoInfo)) {
    CostModelManager::Global()->CalcLocalCopyParams(
        param.dataRatio * param.rankSize, EngineType::AICPU, savedB); // 1 份全量
}
params.push_back({A, B, C, D, 0.0f, savedB});
```

> `ReduceNHR` 还被 `AicpuReduceConcurMeshNHR` 复用（`ins_v2_reduce_concurrent_executor.cc:537-539`），该 executor 构造 `CalcCostCoeffParam` 时只传前 8 个字段（`:101-103`），`algName/topoInfo` 均为 nullptr。除判空外，也可把 Reduce 的 savedB 上移到 `ReduceSoleExecutor` 段级（executor 有 algName/topoInfo），更稳妥。

注意 `IsReduceOpSymMemDeterministic` 只判级数+算法，不判 level0 拓扑；单看它会在 CLOS 上误扣。建议把 Refresh 里 server 分支的静态判定抽成共享函数 `IsSymMemServerTopoEligible(topoInfo)`（`level0Topo==MESH_1D && !level0PcieMix`，并显式排除 Dayu——`IsDayuSymMemAllowedOp` 未列 Reduce），Refresh 与 CalcCostCoeff 同源调用；AGV/Reduce 不需要 UBX/Dayu 白名单分支。

**② AicpuReduceParallelMeshNHR / AicpuReduceParallelNHRNHR（ReduceParallelExecutor，8 段）**

对称只改终局 AG（stage1/step1，`REDUCE_FINAL_AG_STAGE_IDX/STEP_IDX`）：root 的 executor 级终局回拷被跳过（`reduce_parallel_executor.cc:828-835`），intra Mesh1D 走 read 直落 userOut，inter NHR 走 root-only 直写（`:584-592`；`ins_temp_all_gather_nhr.cc:174-181`、`:626-634`）。

现有 cost 的终局输出拷贝只体现在 p6 的 `outputBuffer=OUTPUT` 代理（`dataRatio=ratio/rankSizeLevel0`，`reduce_parallel_executor.cc:116-121`），p7（NHR）B=0；而运行期非对称路径实际是 executor 末尾一次 **全量** CCL→userOut。按"B 固定非对称"口径，应把这次全量回拷显式并入终局段，savedB 同量：

```cpp
// ReduceParallelExecutor::CalcCostCoeff：p6/p7 的 outputBuffer 改回 HCCL_BUFFER，
// 终局全量回拷单独计入；MAX 组内两段各加同一常量 = max(p6,p7)+B_final。
float finalCopyB = 0.0f;
CostModelManager::Global()->CalcLocalCopyParams(1.0f, EngineType::AICPU, finalCopyB);
const bool reduceSymStatic = algName != nullptr && topoInfo != nullptr
    && IsReduceOpSymMemDeterministic(algName, topoInfo, HcclCMDType::HCCL_CMD_REDUCE)
    && IsSymMemServerTopoEligible(topoInfo);
for (auto* vec : {&p6, &p7}) {
    for (auto& p : *vec) {
        p.B += finalCopyB;
        p.savedB = reduceSymStatic ? finalCopyB : 0.0f;
    }
}
```

**③ 其余 Reduce 算法**：`AicpuReduceSoleNHRAicpuReduce`（`ReduceAicpuReduceNHR`）、Sequence/Concurrent 不在白名单，savedB=0；RHD sequence 在数据面还会显式拒绝对称内存（`ins_v2_reduce_sequence_executor.cc:350-355`），不要放宽。

**探测提前**：当前 `reduce.cc:260` 先 Selector、`:266-271` 再探测；且探测条件里的 `IsReduceOpSymMemDeterministic(algName,...)` 依赖选路结果，天然无法提前。推荐与 AGV 一样，把探测放到 `HcclCalcTopoInfo` 之后、算法选择之前：版本/OPBASE/引擎/MESH_1D/非 PCIeMix/Dayu + `IsReduceOpSymMemAllowed`（dtype/PROD）都在置 flag 前判掉；算法白名单（`IsReduceOpSymMemDeterministic` 的三项）由 savedB 承担，Refresh 兜底。若保持入口最小探测，则 savedB/谓词必须补同样的静态门禁（见①）。**`reduce.cc` 同样不给 `param.hcclComm` 赋值**（`ReduceConstructOpParam` 未设置），提前探测前必须补 `param.hcclComm = comm`，否则 `HcclCommSymWinGet` 收到 nullptr。

### 7.3 验证与风险

- **UT**：AGV/Reduce 在“有窗口 / 无窗口 / 非白名单算法 / 64bit / PROD / CLOS / PCIeMix”下 cost 与扣除；重点断言 64bit/PROD 不扣、非白名单不扣、sym 下 AGV effB=1、Reduce SoleNHR effB=1。
- **回归**：AGV 的 B 从 1 改到 N 会抬高非对称 cost，可能改变既有选路交叉点；Reduce Parallel p6/p7 参数改动会改变 8 段 cost 绝对值，需要重新跑选路 baseline。
- **口径**：savedB 只表达“数据面可省的量”（算法/模板静态属性）；本次是否可省由谓词决定（窗口 + dtype/PROD + opMode + 静态门禁），两者同时成立才扣。
- **接口**：`CalcCostCoeffParam` 没有 `opType`，Reduce 共享模板/executor 需要显式传 `HcclCMDType::HCCL_CMD_REDUCE`，推荐给结构体加 `opType` 字段，避免按 algName 猜；AGV 的 OPBASE/OFFLOAD 差异放在 §4④ 谓词，不影响系数缓存。
- **共享模板**：AGV/Reduce 专用模板可直接声明 savedB；Reduce Parallel 用的 `InsTempAllGatherMesh1D/NHR` 与 AG 共享，savedB 放在 executor 段级声明，避免污染 AG 路径。
