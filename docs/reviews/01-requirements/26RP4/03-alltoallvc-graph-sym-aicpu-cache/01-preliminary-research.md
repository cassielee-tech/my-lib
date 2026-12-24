# AllToAllVC 图模式 / 对称内存 / AICPU Task Cache 预调研纪要

| 项 | 内容 |
|----|------|
| 文档状态 | 预调研草稿（供 SE 需求串讲前对齐，非最终设计） |
| 需求名称 | AllToAllVC 图模式、对称内存支持 AICPU Task Cache（暂定名，需与 SE 对齐口径） |
| 代码基线 | hccl：分支 `pr-5042-update`，HEAD `876a541e`（2026-12-22）；hcomm：分支 `master`，HEAD `c5a6cc94d`（2026-12-15） |
| 调研范围 | `cann/hccl` 与 `cann/hcomm` 两仓当前实现；重点：AllToAllVC 入口/算法/对称内存/图模式、AICPU Task Cache 准入与地址刷新协议 |
| 目的 | 摸清 AllToAllVC、图模式、对称内存、AICPU Task Cache 四条线当前的交叉现状与真实阻断点，列出需与 SE 确认的范围与设计问题 |

> 说明：带 `file:line` 的为当前基线代码事实；标注 **【待确认】** 的为需求串讲时需要对齐的内容。行号会随代码演进漂移，关键逻辑以函数名与条件为准。

---

## 0. 结论速览

1. **AllToAllVC 单算子对称内存零拷贝已接入**：入口在 `OPBASE` 下探测双窗口，选择 `AicpuAllToAllVCSoleMesh`，执行器/模板用 `peerRdispls` + 对端 output 对称窗口地址直写；但生效拓扑当前仅 `Server` 通道（一级 `MESH_1D` + `AICPU_TS` + 非 PCIe 混合），UBX / 960 CLOS / 两级 CLOS / AIV 均不放行。
2. **V 类算子的 AICPU Task Cache 目前被显式关闭图模式/对称内存/图捕获/零拷贝**：`IsAlltoallvCacheSupported` 在 `isCapture`、`OFFLOAD || supportSymmetricMemory`、`isZeroCopy` 时直接拒绝；现有 V 类缓存只在 `OPBASE`、非对称、非捕获、非 inplace、全 peer send/recv 非零、每 peer 单 channel、单轮可容纳时生效。
3. **HCCL 与 HCOMM 现有缓存协议天然不支持「V 元数据 + 远端内存」组合**：HCCL 侧 V 格式用最高位标识、只传本端 `input/output` 与本地 counts/displs 切片，`GetRemoteMemInfoForCache` 明确排除 V 类；HCOMM 侧 `ParseTaskCacheArgs` 把 `hasRemoteMem` 与 `isVFormat` 定义为互斥，`InitCacheEntry` 直接拒绝 `hasRemoteMem && hasVOpInfo`。这是需求最核心的协议改造点。
4. **AllToAllVC 对称零拷贝的数据落点是「对端 output 窗口基址 + peer 视角的 `peerRdispls[rank]`」**，并非本端 `rdispls`；现有 V 缓存元数据只有 `sendCounts/recvCounts/sdispls/rdispls` 四个数组，HCOMM 的地址/长度刷新也按本端 displs 计算。要支持 VC 缓存命中重放，必须扩展 V 元数据与刷新逻辑（至少包含 `peerRdispls` 与按 rank 的远端基址刷新）。
5. **图模式本身存在多条路径且与对称内存的交叉关系不同**：GE 静态图/refresh 走 `OFFLOAD`，当前 `RefreshSymmetricMemory` 对 `OFFLOAD` 直接清对称标志，且此前已关闭 AllToAll 图模式 OFFLOAD 零拷贝直写（V/VC 模板未适配）；GE 动态 lowering 走 `OPBASE` 入口、ACLGraph 捕获也是 `OPBASE`，这两条可与对称内存叠加，Task Cache 需要重点确认目标图模式到底是哪一条。
6. **环境与配置前置**：Task Cache 仅 Ascend 950 及以上、HCOMM ≥ 9.1.0（独立开关 `HCCL_AICPU_TASK_CACHE_ENABLE` 需 HCOMM ≥ 9.3.0 正式版）且 `aicpuCacheEnable` 开启；V 类还有单轮容量与全 peer 非零约束。

---

## 1. 需求拆解与首要待确认项

需求关键词为「AllToAllVC / 图模式 / 对称内存 / 支持 aicpu cache」，当前没有 SE 串讲，存在多种合理解读，需先对齐：

### 1.1 可能的范围解读

| 编号 | 解读 | 对应代码现状 |
|------|------|--------------|
| A | **AllToAllVC 的图模式** + **对称内存** 两个既有能力下开启 **AICPU Task Cache**（即三者组合场景支持 cache） | 图模式与对称内存在静态 OFFLOAD 路径当前互斥；ACLGraph/动态图 OPBASE 可叠加对称内存。Cache 对 V 类三条件均已显式拒绝 |
| B | 新增「**AllToAllVC 图模式 + 对称内存零拷贝**」能力，同时支持 AICPU Task Cache | GE 静态图 OFFLOAD 目前不启用对称内存，也不对 AllToAllVC 开启远端直写；可能需要先补齐图模式对称零拷贝 |
| C | 分别支持 AllToAllVC 的图模式、对称内存、AICPU Cache 三件事（可能含 AllToAllV） | 范围更大，需 SE 明确是否包含 AllToAllV、GE 静态/动态、ACLGraph capture |

### 1.2 待 SE 确认清单（第一轮）

| 编号 | 待确认问题 | 影响 |
|------|-----------|------|
| D1 | 需求中的「图模式」具体指哪条路径：GE 静态图（`HcclAlltoAllVCGraphMode`，`OpMode::OFFLOAD`）、GE unknown-shape refresh、GE 动态 lowering（`HcclAlltoAllVC`，`OPBASE`）、还是 ACLGraph 捕获（`OPBASE + isCapture`）？是否要求相互组合？ | 决定对称内存开关、tag/缓存键、warmup 与执行器分支 |
| D2 | 「图模式 + 对称内存」是要求新打通「静态 OFFLOAD 图模式也启用对称窗口」，还是仅指「图模式/捕获路径中已能开启对称内存的场景（OPBASE）」？ | 决定是否要改图模式内存注册/对称探测主链路，工程量差异大 |
| D3 | 是否仅 AllToAllVC，还是 AllToAllV 同步支持？是否包含 AllToAll？ | V/VC 共用缓存框架与模板，但 VC 独有 peerRdispls，V 无此列；范围直接影响协议字段设计 |
| D4 | 目标产品与拓扑：是否仅 Ascend 950 + `Server` 通道（一级 `MESH_1D`、`AICPU_TS`、非 PCIe 混合）？是否要求 UBX/两级 CLOS/多级？ | 当前 AllToAllVC 对称仅 Server 通道生效，UBX 白名单显式返回 false |
| D5 | 目标算法：是否仅 `AicpuAllToAllVCSoleMesh`？MultiJetty / Concurrent / Pairwise / Sequence 是否在范围？ | 现有 V 缓存只允许 SoleMesh 单轮模型；HCOMM V notify 裁剪也写死单轮 mesh 假设 |
| D6 | 图模式下 cache 的目标收益与验收口径：减少算子展开耗时？是否要求 cache 命中率、首帧录制/回放性能数据？ | 影响是否必须处理 warmup、跨图复用与缓存键粒度 |
| D7 | 与 `isZeroCopy`、重执行、卡死检测计数、in-place 的约束是否沿用现有口径？ | 现有 policy/warmup 多处显式屏蔽这些标志 |
| D8 | 对称内存下 AICPU Task Cache 的地址刷新语义：命中时按本次对称窗口重新查远端地址，还是要求图内存地址稳定可复用？ | 决定 hccl 采集远端地址与 hcomm 刷新协议 |

---

## 2. AllToAllVC 现状

### 2.1 入口与算法

| 阶段 | 位置 | 关键动作 |
|------|------|---------|
| 单算子入口 | `src/ops/all_to_all_v/all_to_all_v.cc:157` `HcclAlltoAllVC` | 由 `sendCountMatrix` 构造 `sendCounts/recvCounts/sdispls/rdispls`，并额外构造 `peerRdispls`（`:188-191`，定义见 `:475` `ConvertPeerRdispls`：对每个对端 j 求矩阵第 j 列在 `[0,userRank)` 行上的前缀和） |
| 公共分发 | `src/ops/all_to_all_v/all_to_all_v.cc:838` `AlltoAllVOutPlaceCommon` | 先 `PreCheckSymmetricMemory`，命中时多分配一个 `peerRdispls` 槽位（`:849-850`，`varMemSize` 由 4 组变 5 组） |
| 图模式入口 | `src/ops/all_to_all_v/all_to_all_v.cc:340` `HcclAlltoAllVCGraphMode` | 透传 `tag/streams/scratchMem`，调用 `AlltoAllVOutPlaceGraphMode`（`:875`，固定 `OpMode::OFFLOAD`） |
| GE 图算子 | `src/ops/all_to_all_v/op_graph/hcom_alltoallv_op.cc:607` | 静态路径 `LaunchGraphMode` 调 `HcclAlltoAllVCGraphMode`；unknown-shape refresh 路径 `LaunchRefresh` 经 CCL buffer 调 GraphMode；动态 lowering 路径 `LaunchHcclOpDynamic` 调单算子 `HcclAlltoAllVC`（`OPBASE`） |
| 选择器 | `src/ops/all_to_all_v/selector/alltoallvc_auto_selector.cc:73-100` | AICPU 候选：`AicpuAllToAllVCSolePairwise`、`AicpuAllToAllVCSoleMeshConcurrent`、`AicpuAllToAllVCSoleMeshMultiJetty`、`AicpuAllToAllVCSoleMesh`；CCU/AIV/DPU 另有候选 |
| 执行器/模板 | `src/ops/all_to_all_v/algorithm/executor/ins_v2_all_to_all_v_sole_executor.cc:613-617` | `AicpuAllToAllVCSoleMesh` 注册属性 `op.isSupportSymmetricMemory = true`；模板 `InsTempAlltoAllVMesh1D` |

### 2.2 对称内存现状

| 环节 | 位置 | 事实 |
|------|------|------|
| 入口探测 | `src/ops/all_to_all_v/all_to_all_v.cc:753-777` `PreCheckSymmetricMemory` | 仅当 `opMode == OPBASE && hcommVersion >= 9.1.0 && opType ∈ {ALLTOALL, ALLTOALLVC}` 时调用 `CheckAndSetSymmetricMemory`；图模式 `OFFLOAD` 不探测 |
| 公共门禁 | `src/ops/op_common/op_common.cc:5845` `RefreshSymmetricMemory` | `isSupportVersionOpbase = hcommVersion >= 9.1.0 && opMode == OPBASE`（`:5858-5864`）；`ALLTOALLVC` 在 `IsOpSymMemAllowed`（`src/ops/op_common/sym_mem_gate.cc:104-110`）放行，但仅在 `Server` 通道生效；UBX 白名单 `IsUbxAicpuTsAllToAllSymAlg` 对 `ALLTOALLVC` 显式返回 false（`op_common.cc:5717` 函数入口 / `:5724-5727` 非 ALLTOALL 早退），AIV 与两级 CLOS 的算子白名单也不含 `ALLTOALLVC` |
| 窗口侧 | `src/ops/op_common/sym_mem_gate.cc:126-130` | `NeedSymMemInputSide` 对除 Scatter/Reduce 外算子均要求 input 侧；窗口有效性要求 input/output 双侧（本地某侧 ptr 空或 size 0 除外） |
| 执行器接线 | `src/ops/all_to_all_v/algorithm/executor/ins_v2_all_to_all_v_sole_executor.cc:92-113` | `supportSymmetricMemory_` 为真时保存 offset/window，并以 `FillChannelSymWinPeerAddrs` 填每个 channel 的 `remoteInputGraphMode/remoteOutputGraphMode` |
| 单轮发送 | 同上 `:318-330` | `supportSymmetricMemory` 且非 AIV 时 `loopTimes = 1`、`tempAlgParams.enableRemoteMemAccess = true` |
| peerRdispls 透传 | 同上 `:380-387` | 仅当 `supportSymmetricMemory && ALLTOALLVC` 时校验并拷贝 `peerRdispls` 到模板参数 |
| 模板数据面 | `src/ops/all_to_all_v/algorithm/template/aicpu/ins_temp_all_to_all_v_mesh_1D.cc:511-528` | `BuildRemoteMemSlices` 对 `ALLTOALLVC` 走专用分支：远端基址 `channelSend.remoteOutputGraphMode.addr`，远端偏移 `tempAlgParams.peerRdispls[remoteRank] * dataTypeSize_ + sendOffsetSplit_`；**只构造发送侧 `txSrc/txDst`，不构造接收侧切片**（对端主动写入本端 output） |

### 2.3 图模式与对称内存的交叉现状

1. **GE 静态图/refresh（`OFFLOAD`）**：
   - `IsGraphModeRemoteMemAccessEnabled`（`src/ops/op_common/inc/alg_param.h:497-503`）定义为 `opMode == OFFLOAD && !hostDpuOnly`，`HcclGetChannel` 会 `RegGraphModeBuffers`（`op_common.cc:2951-2956`、`:3059`），`BuildChannelInfo` → `GetGraphModeBuffers` 填对端图 buffer 地址（`:3036`、`:3088-3104`）。
   - 但 `RefreshSymmetricMemory` 在 `OFFLOAD` 下直接清 `supportSymmetricMemory`（`op_common.cc:5858-5864`）。
   - `InsV2AlltoAllVSoleExecutor` 只在 `supportSymmetricMemory` 时置 `enableRemoteMemAccess`（`:318-330`），未对 `OFFLOAD` 置位；历史提交 `fa63df88`（「AlltoAll关闭图模式OFFLOAD零拷贝直写」）移除了 `OFFLOAD` 直写逻辑，并注明「V/VC 变长模板未适配零拷贝」。因此当前 **静态图 AllToAllVC 既未启用对称内存，也未启用远端直写**，走 CCL/scratch 路径。
2. **GE 动态 lowering（`OPBASE`）**：`LaunchHcclOpDynamic`（`hcom_alltoallv_op.cc:539`）调 `HcclAlltoAllVC`（switch 分支 `:569`），入口会按 `OPBASE` 探测对称窗口，可命中对称内存路径（前提是拓扑/窗口满足 Server 通道）。
3. **ACLGraph 捕获（`OPBASE + isCapture`）**：
   - `IsAclgraphZeroCopySupportedOp`（`op_common.cc:1351-1356`）白名单仅 `ALLGATHER/ALLGATHER_V/BROADCAST/SEND/RECEIVE/ALLTOALL`，不含 `ALLTOALLVC`；且 gate 条件要求 `!param.supportSymmetricMemory`（`:1358-1364`），对称内存优先。
   - ACLGraph 捕获路径本身是 `OPBASE`，入口探测与 `RefreshSymmetricMemory` 均可保留对称标志；但 V 类缓存准入会因 `isCapture` 与 `supportSymmetricMemory` 直接拒绝（见 §3.2）。
4. **图模式 Tag 与注册**：GE 静态图使用 `param.tag + "_InputBuffer"/"_OutputBuffer"` 注册图内存；ACLGraph 零拷贝 gate 会为白名单算子追加 `_aclgraph_<seq>` 并改 `OFFLOAD`，但该 gate 当前不覆盖 AllToAllVC 且不作用于对称内存场景。

### 2.4 已知边界与风险

- **只支持 Server 通道**：UBX（`MESH_1D_CLOS`）、两级纯 CLOS、AIV 均不放行 `ALLTOALLVC` 对称；若需求希望图模式在 UBX 上走对称，需要新增算法白名单/门禁。
- **变长数据表述两套口径**：普通模式 `outputSize = sum(recvCounts)` 还是 `max(displs+counts)` 需按当前 `CalcInputOutputSize` 核对；模板单轮、全 peer 非零是现有 V 缓存前置假设。
- **仅发送切片**：VC 对称路径依赖「对端写本端 output」，不含本端接收任务；Task Cache 回放时只需刷新发送侧远端写地址与长度，但必须与通知/同步 task 的裁剪逻辑一致（HCOMM 现有 V notify 裁剪只识别固定 index 0/1 与单轮 mesh 握手）。
- **无 warmup**：`LaunchWarmupVOperator` 对 `OFFLOAD`、捕获流、`isZeroCopy`、`supportSymmetricMemory` 均直接跳过（`op_common.cc:1213-1239`）；若图模式/对称内存要启用缓存，预热与首帧录制策略需重新设计或确认不依赖预热。

---

## 3. AICPU Task Cache 现状

### 3.1 端到端链路（HCCL 侧）

| 阶段 | 位置 | 关键动作 |
|------|------|---------|
| 开关获取 | `src/ops/op_common/op_common.cc:1415` `GetAicpuTaskCacheEnable` | `HcclExecOp` 开始处读取 `aicpuCacheEnable` |
| V 类预热 | `src/ops/op_common/op_common.cc:1174` `LaunchWarmupVOperator` | 仅 AllToAllV/VC；要求算法名匹配、非 OFFLOAD、非捕获流、非 zeroCopy、非对称、`rankSize > 1`，用 UINT8 小数据走业务流预热录制 |
| 准入判断 | `src/ops/op_common/algorithm/template/aicpu/task_cache/aicpu_task_cache_policy.cc:31` `IsAicpuTaskCacheEnable` | 依次检查：`aicpuCacheEnable`、950+、非 MC2、`!isZeroCopy`、算子白名单、V 类附加条件 `IsAlltoallvCacheSupported`、inplace、拓扑协议 UB_CTP/UBOE |
| V 类附加准入 | 同上 `:264-381` `IsAlltoallvCacheSupported` | **显式拒绝**：`isCapture`（`:268-270`）、`opMode == OFFLOAD || supportSymmetricMemory`（`:273-278`）、`isZeroCopy`（`:280-282`）；要求算法名=`AicpuAllToAllV(SoleMesh)`、每 peer 至多 1 条有效 channel、全 peer（含自身）send/recv count 均非零、数据量不超过单轮容量（不拆分） |
| 远端内存采集 | `src/ops/op_common/algorithm/template/aicpu/task_cache/aicpu_task_cache_utils.cc:113` `GetRemoteMemInfoForCache` | 仅允许 `opMode == OFFLOAD || supportSymmetricMemory` 且 **`!IsAlltoallvType`**（`:127`）；按 channel 收集对端集合，对称路径按本次窗口实时 `GetSymWinRemoteMem`（`:32` `FillSymmetricMemForCache`），图模式读 `ChannelInfo.remoteInput/OutputGraphMode`（`:83` `FillGraphMemForCache`）；布局 `[localIn, localOut, rank0In, rank0Out, ...]` |
| 地址/大小组装 | `src/ops/op_common/algorithm/template/aicpu/kernel_launch.cc:843-883` | V 类走 `AppendVOpInfoForCache`（`utils.cc:193`）：本地 `[input,output]` 后追加 send/recv 每 rank 的「字节长度 + 字节偏移切片地址」，用 `count` 最高位标记 V 格式（`:875-876`）；非 V 远端内存用 `GetRemoteMemInfoForCache` 结果 |
| 缓存键 | `src/ops/op_common/algorithm/template/aicpu/task_cache/aicpu_task_cache_key.cc` `GetAicpuTaskCacheTag` | 拼 `commId / opType / dataType / reduceType / isZeroCopy / opMode / supportSymmetricMemory / isCapture / inplace diff / overlapBytes / rootRank / isEnableCounter`；V 类 `cacheInputSize` 固定 0（`:82` 附近），key 不含 counts/displs、peerRdispls、`param.tag` |
| 查找/录制/回放 | `kernel_launch.cc:886-963` | `HcommAicpuTsTaskCacheLookup` → miss 时 `Start(addrs, sizes, count)` → 正常 `OpOrchestrate` 展开 → `End` → 命中时 `Execute(addrs, sizes, count)` 直接刷新并下发缓存任务 |

### 3.2 HCOMM 侧协议与刷新

| 项 | 位置 | 事实 |
|----|------|------|
| 参数解析 | `hcomm/src/base_comm/primitives/api_c_adpt/aicpu_task_cache_c_adpt.cc:54-107` `ParseTaskCacheArgs` | `isVFormat = count 最高位`；`hasRemoteMem = !isVFormat && arrayCount > 2`；V 格式只允许 `2 + 2*rankSize`，从 addr-base 推导 bytes counts/displs，最后 `memCount` 降为 2（仅本端 input/output） |
| Entry 初始化 | `hcomm/src/base_comm/primitives/aicpu/task_cache/aicpu_task_cache_entry.cc:140-152` `InitCacheEntry` | **拒绝 `hasRemoteMem && hasVOpInfo`**，`hasRemoteMem` 要求 count 为 `2 + 2*rankSize` 且不能是 V | 
| V 元数据结构 | `aicpu_task_cache_entry.h` `VOpInfo` | 仅 `sendCounts/recvCounts/sdispls/rdispls` 四个字节数组，无 `peerRdispls` |
| 刷新入口 | `aicpu_task_cache_entry.cc:759` `RefreshAndLaunch` | 要求 `hasRemoteMem_ == hasRemoteMem`（`:765`）；V 路径校验 V range 不越界、校验 WQE 元数据，并**保留录制 token**（`:821-824`，非 V 才按新地址刷新 token） |
| 地址登记 | `aicpu_task_cache_entry.cc:1324-1360` `UpdateAddrRefreshInfo_` | 非 V+hasRemoteMem 时按 `remoteRankId` 缩到该 rank 的 `[rank*, rank*+2)` 槽位；本地地址只匹配前 2 项。V 路径只接受 `memIdx < 2`（`UpdateVAddrRankId_`：`:1266-1295`） |
| V 地址/长度写回 | `aicpu_task_cache_entry.cc:1525-1548` `RefreshTaskAddr_`、`:1594-1733` `RefreshWqeTasks_` | 对本端 `memIdx 0/1` 用本次 `sendCounts/recvCounts/sdispls/rdispls` 刷新 SQE/WQE 的地址与长度，count=0 时改占位符/NOP；**远端地址刷新没有 V 专用的 displs/peerRdispls 逻辑**，且 `RefreshWqeRead_/Write_` 直接用 `baseAddrs[rmtMemIdx]+offset` |
| V notify 裁剪 | `aicpu_task_cache_entry.cc:380-420` | 仅支持固定 index 0=ACK、1=DATA_SIGNAL 的单轮 mesh 握手，按 send/recv 方向决定 wait/record 是否保留；`vOpMode_` 由录制时 SDMA copy 方向推导（`:570-604`） |
| WQE 录制 | `aicpu_task_cache_entry.cc:605-666` | `isVOp_ || hasRemoteMem_` 才查询 channel 的 `remoteRankId`；V 类还用它索引本端 counts/displs，并写 `rankId` 到 addr refresh 信息 |
| 容量/条目限制 | `aicpu_task_cache_manager.h`、`aicpu_task_cache_c_adpt.cc:270-315` | 单条记录字节上限、`TASK_CACHE_MAX_RANK_SIZE = 256K`，V 元数据四数组上限约 8 MiB |

### 3.3 当前支持矩阵（与本需求相关）

| 场景 | 非 V 类（除 V/不支持的算子） | AllToAllV / AllToAllVC |
|------|----------------------------|------------------------|
| OPBASE 非对称非捕获 | 支持（950+、UB_CTP/UBOE、非 inplace 等门禁） | 支持（仅 SoleMesh、全 peer 非零、单 channel/peer、不拆分） |
| OPBASE + 对称内存 | 支持（按本次窗口重查远端地址） | **不支持**（policy 显式拒绝 + `GetRemoteMemInfoForCache` 排除 V） |
| 图模式 OFFLOAD | 支持（按 rank 采集图注册 buffer 地址） | **不支持**（policy/warmup 显式拒绝 + V/VC 图模式零拷贝未接通） |
| ACLGraph 捕获（OPBASE + isCapture） | 支持（key 区分 isCapture；按需采集远端内存） | **不支持**（policy 显式拒绝） |
| 零拷贝（`isZeroCopy=true`） | 不支持 | 不支持 |

---

## 4. 差距与风险点

### 4.1 HCCL 侧待改造点

1. **准入策略**（`aicpu_task_cache_policy.cc`）：
   - 放开 V 类 `isCapture`、`OFFLOAD`、`supportSymmetricMemory`（需与 SE 对齐范围后逐项放开，并保留 per-peer 单 channel、非 inplace、全 peer 非零、单轮容量等检查）；
   - 评估是否需要为对称/图模式 V 类增加算法/拓扑/数据量新门禁；注意 `IsAicpuTaskCacheEnable` 首段还有通用 `isZeroCopy` 与 inplace 规则（OFFLOAD inplace 亦被拒）。
2. **warmup**（`LaunchWarmupVOperator`）：当前在 `OFFLOAD`、捕获、`isZeroCopy`、`supportSymmetricMemory` 时直接跳过；若目标场景需要缓存预热（例如图首帧不录制完整会命中失败），需重新设计预热触发与内存/stream 选择，或明确不预热策略。
3. **缓存地址/元数据协议**（`kernel_launch.cc` + `aicpu_task_cache_utils.cc`）：
   - `GetRemoteMemInfoForCache` 需支持 V 类并产出按 rank 的远端窗口/图 buffer 基址（按侧采集，VC 可能仅需 output 侧）；
   - `AppendVOpInfoForCache` 需扩展布局：至少携带「本地 input/output + V 元数据 + 每 rank 远端基址/尺寸」，并与 HCOMM 约定新的格式标识；
   - AllToAllVC 需额外传 `peerRdispls`（每个对端的远端写偏移）；同时明确 `inputSize/outputSize` 与 slice 基址/长度按字节的转换及校验边界。
4. **缓存键**（`aicpu_task_cache_key.cc`）：现有 key 含 `opMode/supportSymmetricMemory/isCapture/isZeroCopy/inplace` 等，但 V 类 `inputSize=0`、不含 counts/displs 与 `peerRdispls`（设计上依赖回放时刷新）；需评估图模式下多算子实例/多 buffer 场景是否需要引入 tag 或额外结构特征，避免跨图共享缓存导致刷新语义不匹配。
5. **执行器/模板**：
   - AllToAllVC 对称路径已用 `remoteOutputGraphMode.addr + peerRdispls[rank]`，缓存命中重放依赖刷新出的远端基址与 `peerRdispls` 一致；
   - 图模式 OFFLOAD 若需零拷贝，需恢复并适配 V/VC 模板的 `enableRemoteMemAccess`（此前 `fa63df88` 明确因未适配关闭了 AllToAll OFFLOAD 直写）；
   - 检查模板/执行器对 `param.supportSymmetricMemory`、`opMode` 的分支与 loopTimes/scratch 计算（对称强制 `loopTimes=1`，与 V 缓存「不拆分」准入需一致）。

### 4.2 HCOMM 侧待改造点

1. **协议格式**：`ParseTaskCacheArgs` 需支持「V 元数据 + 远端内存」共存，替代当前 `isVFormat` 与 `hasRemoteMem` 互斥、`initCacheEntry` 拒绝 `hasRemoteMem && hasVOpInfo` 的设计；建议新的打包格式/版本标志，避免破坏既有非 V 与非 V+remote 协议。
2. **V 元数据扩展**：`VOpInfo` 需支持 VC 的 `peerRdispls`（或等价的对端写偏移数组）与按 rank 的远端基址引用；注意 `TASK_CACHE_MAX_RANK_SIZE` 与 8 MiB 上限是否需要随数组数量重新评估。
3. **V 远端地址刷新**：
   - `RefreshWqeTasks_` / `RefreshTaskAddr_` 当前 V 只按本端 `memIdx 0/1` 的 counts/displs 刷新，`UpdateVAddrRankId_` 拒绝 `memIdx >= 2`；需要新增按 rank 的远端基址 + `peerRdispls`/displs 计算（本地发送片 → 远端 output 片）。
   - `RefreshAndLaunch` V 类保留录制 token；对称窗口/图模式地址或窗口注册变化时是否需要刷新本地/远端 token（现有非 V 会刷新），需评估 UB 直接访问内存的 token 契约。
4. **V notify 与占位裁剪**：现有 V notify 裁剪假设固定 index 0/1 与单轮 mesh；对称/图模式下通知对象与 count=0 裁剪需与模板实际任务序列核对；VC 只发送侧任务，`IsVNotifyInactive_` 使用 send/recv counts 的方向映射需验证。
5. **图模式回放与地址稳定性**：ACLGraph 捕获态下缓存逻辑在 AICPU kernel 内执行（由 HCOMM 刷新并下发任务），需确认 V 类 + 对称/图模式在捕获/回放时的地址数组传递方式與同步语义；GE 静态图需核对多图/多 buffer 的远端地址采集与刷新。
6. **DFX/日志**：V+remote 新布局需要日志与错误码、越界/溢出检查覆盖；`RefreshAndLaunch` 的 `hasRemoteMem_` 校验与 `hasRemoteMem` 布局变化报错需要同步扩展。

### 4.3 已知风险清单

| 风险 | 说明 |
|------|------|
| 协议不兼容 | 修改 HCOMM 解析/布局必须与 HCCL 同步发布；旧版 HCOMM 不支持时应通过能力探测回退普通展开（现有 `HcommIsSupportHcommAicpuTsTaskCache*` / V 格式探测机制可复用，但需评估能力符号与最低版本） |
| 跨 rank 一致性 | V 缓存要求全 peer send/recv 非零，避免录制不完整任务模板；对称/图模式是否可能引入部分 rank 零 count/窗口缺失，需要统一跨 rank 准入与回退策略，任一 rank 回退会导致任务模板不一致 |
| 图模式 tag/缓存键粒度 | 缓存键不含 `param.tag`，图中多个同 comm 同 opType 的 AllToAllVC 可能共享同一 cache entry，依赖每次回放地址刷新；需验证多 buffer/多图场景 |
| 对称窗口缺失/查询失败 | `FillSymmetricMemForCache` 失败会回退普通展开；需确保回退不破坏图捕获/录制半成品（现有 `DiscardUnsubmittedTaskCacheEntry` 可复用） |
| token 保留 | V 类保留录制 token（`entry.cc:821`），对称窗口/图模式 buffer 变化后 token 是否仍匹配需实验验证 |
| 性能收益与录制成本 | V 类缓存需 warmup/首帧录制；图模式下缓存命中是否真实省时、显存开销是否可接受需真机测量 |

---

## 5. 待与 SE 对齐的问题汇总

**A. 需求口径与范围**
- A1 需求名称中三者关系：是「AllToAllVC 图模式 + 对称内存」组合场景开启 AICPU cache，还是新增图模式/对称内存能力？对应 §1.2 D1/D2。
- A2 是否包含 AllToAllV，是否包含 AllToAll / 其他变长算子（AGV/RSV）？
- A3 目标芯片、拓扑、引擎、算法清单（950 + Server + AicpuAllToAllVCSoleMesh 是否即为全部）。

**B. 图模式与对称内存**
- B1 目标图模式路径是 GE 静态 OFFLOAD、GE 动态 lowering、ACLGraph 捕获还是 unknown-shape refresh？各路径是否都要支持 cache？
- B2 是否要求静态 OFFLOAD 图模式新增对称内存支持/远端直写（当前 `RefreshSymmetricMemory` 在 OFFLOAD 清标志，且 V/VC 模板未接 OFFLOAD 远端直写）。
- B3 图模式下 AllToAllVC 的 buffer 来源与 tag/复用规则：是否来自图内存池、跨 replay 地址稳定？多算子实例缓存键是否要区分 tag？

**C. 缓存协议与行为**
- C1 V+remote 地址布局的新协议形态（标志位/版本、数组顺序、是否携带 peerRdispls、是否支持按侧采集）。
- C2 cache 命中时刷新语义：远端基址、peerRdispls、counts/displs、token、notify 的刷新边界；零 count/部分 peer 的行为是否沿用现有占位裁剪或继续全 peer 非零准入。
- C3 是否允许回退（任一 rank 探测/采集失败时禁用 cache 走普通展开），以及图模式下回退如何保证跨 rank 任务模板一致。
- C4 warmup 是否保留/扩展；是否允许在捕获流、对称窗口场景录制。
- C5 能力探测与版本门槛、旧 HCOMM 兼容策略。

**D. 约束与验收**
- D1 与 in-place、`isZeroCopy`、重执行、确定性、卡死检测计数、`HCCL_AICPU_TASK_CACHE_ENABLE` 的关系。
- D2 性能/命中率验收指标与真机测试矩阵（单机/多机、对称窗口注册、GE/ACLGraph、AllToAllVC/AllToAllV）。
- D3 文档更新：`HCCL_AICPU_TASK_CACHE_ENABLE.md`、`HCCL_OP_EXPANSION_MODE.md`、算子支持表/API 约束是否需补充。

---

## 6. 建议下一步（待 SE 对齐后细化）

1. **先做口径对齐实验/代码走查**（不先改代码）：
   - 明确 D1/D2 后，画一张「图模式 × 对称内存 × AICPU cache」路径矩阵，标注每条路径当前是否可叠加、在哪一行被拒；
   - 用现有 UT/日志确认目标场景下 `param.opMode / supportSymmetricMemory / isCapture / isZeroCopy / algName / channels / inputSize/outputSize` 的实际取值。
2. **HCCL/HCOMM 协议设计先行**：
   - 设计 V+remote 统一地址协议（兼容旧格式，带能力探测/版本门禁）；
   - 明确 VC 的 `peerRdispls` 编码与地址刷新公式，先在 HCOMM UT 增加录制/回放单测覆盖「V + remote + counts 变化」。
3. **分阶段落地建议（若范围与现有判断一致）**：
   - 阶段一：放开 V 类 OPBASE + 对称内存（非图）的 cache，HCCL 采集对称窗口远端地址 + 传 peerRdispls；HCOMM 支持 V+remote 刷新；
   - 阶段二：覆盖 ACLGraph 捕获 / GE 图模式（视 D1/D2 结果补充图模式直写与 tag/回放适配）；
   - 阶段三：补齐实验性能对比、回退路径、文档与回归测试。
4. **测试资产**：
   - HCCL：现有 `test/ut/aicpu_task_cache/aicpu_task_cache_test.cc`（含 `RejectsGraphAndSymmetricMemoryForVariableOps`、`RejectsCaptureWithOtherwiseSupportedInput`，需按新口径扩展）；
   - HCOMM：`test/ut/base_comm/primitives/aicpu/task_cache/ut_aicpu_task_cache_entry.cc`、`ut_aicpu_task_cache_c_adpt.cc`（V 格式解析、hasRemoteMem、地址刷新）；
   - ST/真机：对称窗口注册 + AllToAllVC + GE/ACLGraph 图重复执行，覆盖首次录制、命中回放、counts/displs 变化、部分 peer 窗口缺失回退。

> 本阶段仅做调研，未改动任何源码。

---

## 7. 证据索引

| 主题 | 位置 |
|------|------|
| AllToAllVC 单算子入口 / peerRdispls | `hccl/src/ops/all_to_all_v/all_to_all_v.cc:157`、`:188-191`、`:475-484` |
| AllToAllVC 图模式入口 / GraphMode 分发 | `hccl/src/ops/all_to_all_v/all_to_all_v.cc:340-395`、`:875-889` |
| GE 图算子静态/动态/refresh 路径 | `hccl/src/ops/all_to_all_v/op_graph/hcom_alltoallv_op.cc:495-545`、`:607-655`、`:764-830` |
| 对称内存入口探测条件 | `hccl/src/ops/all_to_all_v/all_to_all_v.cc:753-777`、`:838-873` |
| 对称内存公共门禁/清 flag | `hccl/src/ops/op_common/op_common.cc:5845-5905`、`:5858-5864` |
| AllToAllVC 对称算子白名单 | `hccl/src/ops/op_common/op_common.cc:5717-5727`、`:5796-5799`；`src/ops/op_common/sym_mem_gate.cc:104-110` |
| VC 对称执行器接线 / peerRdispls | `hccl/src/ops/all_to_all_v/algorithm/executor/ins_v2_all_to_all_v_sole_executor.cc:92-113`、`:318-330`、`:380-387`、`:613-617` |
| VC 对称模板数据面 | `hccl/src/ops/all_to_all_v/algorithm/template/aicpu/ins_temp_all_to_all_v_mesh_1D.cc:511-546` |
| 图模式注册 buffer / 开关 | `hccl/src/ops/op_common/inc/alg_param.h:497-503`；`src/ops/op_common/op_common.cc:2951-2956`、`:3036-3041`、`:3059-3104` |
| 图模式 AllToAll 关闭直写历史 | `hccl` commit `fa63df88`（2026-12-01，PR !4414） |
| ACLGraph 零拷贝 gate | `hccl/src/ops/op_common/op_common.cc:1351-1366`、`:1483-1493` |
| AICPU cache 主流程（HCCL） | `hccl/src/ops/op_common/op_common.cc:1415`；`src/ops/op_common/algorithm/template/aicpu/kernel_launch.cc:814-963` |
| V 类预热 | `hccl/src/ops/op_common/op_common.cc:1174-1265` |
| V 类缓存准入 | `hccl/src/ops/op_common/algorithm/template/aicpu/task_cache/aicpu_task_cache_policy.cc:31-130`、`:264-381` |
| 远端内存采集 / V 切片组装 | `hccl/src/ops/op_common/algorithm/template/aicpu/task_cache/aicpu_task_cache_utils.cc:32-185`、`:193-248` |
| 缓存键字段 | `hccl/src/ops/op_common/algorithm/template/aicpu/task_cache/aicpu_task_cache_key.cc` `GetAicpuTaskCacheTag` |
| HCOMM 参数解析 / V 格式 | `hcomm/src/base_comm/primitives/api_c_adpt/aicpu_task_cache_c_adpt.cc:54-107` |
| HCOMM Entry 准入（V 与 remote 互斥） | `hcomm/src/base_comm/primitives/aicpu/task_cache/aicpu_task_cache_entry.cc:140-152`、`:759-840` |
| HCOMM V 地址/长度刷新与通知裁剪 | `hcomm/src/base_comm/primitives/aicpu/task_cache/aicpu_task_cache_entry.cc:380-420`、`:1266-1360`、`:1525-1548`、`:1594-1733` |
| HCOMM 测试 | `hcomm/test/ut/base_comm/primitives/aicpu/task_cache/ut_aicpu_task_cache_entry.cc`、`ut_aicpu_task_cache_c_adpt.cc` |
| HCCL 测试 | `hccl/test/ut/aicpu_task_cache/aicpu_task_cache_test.cc:473`、`:555` |
| 环境变量文档 | `hccl/docs/zh/user_guide/hccl_env/HCCL_AICPU_TASK_CACHE_ENABLE.md`、`HCCL_OP_EXPANSION_MODE.md` |

---

## 8. 参考材料（本仓历史迭代）

- [AllGatherV、Reduce 零拷贝模式预调研纪要](../02-allgatherv-reduce-zero-copy/01-preliminary-research.md)
- [AllGatherV / Reduce 零拷贝 SE 设计](../02-allgatherv-reduce-zero-copy/03-se-design.md)
- [HCCL aclgraph 模式零拷贝方案](../../../02-issue-fixes/02-hccl-aclgraph-zero-copy/03-se-design.md)
- [AICPU 对称内存 costmodel 适配分析](../../../02-issue-fixes/03-aicpu-symmetric-memory-costmodel/aicpu-symmetric-memory-costmodel-analysis.md)
- [HCCL 各算子对称内存开启条件](../../../02-issue-fixes/03-aicpu-symmetric-memory-costmodel/per-operator-symmetric-memory-conditions.md)
