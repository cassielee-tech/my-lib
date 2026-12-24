# A5（950/960）AllGather 算子流程：到底在哪、什么时候走哪

> 返回：[研究合集](index.md) · [实战复盘](/reviews/)

> 范围：A5（950/960）AllGather 在 hccl 与 hcomm 两仓的入口、分流与算法归属。所有结论均附代码证据。
> 代码基线：`cann/hccl` 分支 `sym_costmodel_adapt_v2`（HEAD `8b70b688`）；`cann/hcomm` 分支 `master`（HEAD `7e1e47baf`）。
> 证据形式：所有结论均附 `file:line`，算法名取自代码注册/返回字符串。

---

## 0. 一句话结论

**A5 的 AllGather 主流程在 hccl 仓的 `src/ops`（ops_v2），不在 hcomm。**

hcomm 仓里有一套 A5 的 AllGather 旧实现（`hcomm/src/legacy/ascend950`，本文称 "hcomm V2"），它只在调用方走**旧入口 `HcclAllGatherInner`** 时才会被触发。当前 hccl 在 A5 上默认不走这个旧入口。

当前 hccl 在 A5 上、且 **HCOMM ≥9.0** 时，唯一会主动回退到旧入口的条件是：

```text
HCOMM 版本 == 9.0.0 且 单算子模式（OPBASE）且 引擎为 CCU
```

除此之外，A5 走 hccl ops_v2。

**HCOMM <9.0 是另一个版本兼容分支**：它在设备判断之前就直接走 `HcclAllGatherInner`；但 A5 + HCOMM<9.0 本身不受支持（见 §5）。

---

## 1. 三个 "V2" 的定义

| 名称 | 代码位置 | 算法名风格 | 实际角色 |
|---|---|---|---|
| **hccl ops_v2** | `hccl/src/ops` | `AicpuAllGather*`、`CcuSchedAllGather*`、`DpuAllGather*` | A5/A6 的**当前主流程** |
| **hcomm V2** | `hcomm/src/legacy/ascend950`（9.1+）；9.0.0 在 `hcomm/src/legacy/framework/entrance/op_base/` | `InsAllGather*`、`CcuAllGather*`、`AivAllGatherMesh1D` | A5 的**旧实现/兼容路径**，只从旧入口进入 |
| **hcomm V1** | `hcomm/src/legacy/ascend910` | `AllGatherMeshExecutor`、`AllGatherRing...` | A2/A3/910/310P 的实现 |

hcomm 自己的架构文档对这些目录的注释是：

```text
src/legacy                           # 历史版本兼容目录
├── ascend910                        # A2&A3兼容代码
└── ascend950                        # A5旧流程兼容代码
```

证据：`hcomm/docs/zh/architecture/architecture-brief.md:252-254`。

并且 hcomm 明确规定 legacy 不承接新特性：

> `legacy/` 仅历史兼容，不承接新特性；禁止在 `src/legacy/` 新增功能/算子/接口。

证据：`hcomm/AGENTS.md:50`。

**所以"hcomm V2 是 hcomm 里的旧 A5 实现"这句话的意思是：**
`hcomm/src/legacy/ascend950` 目录里放着一套完整的、能跑的 A5 AllGather 老代码（有入口、选择器、执行器、模板），但 hccl 的新入口不再调用它，它只服务旧入口。

---

## 2. A5 正常主流程：hccl ops_v2

### 2.1 调用链

```text
HcclAllGather                              hccl/src/ops/all_gather/all_gather.cc:23
└─ AllGatherOutPlaceCommon                 all_gather.cc:156
   ├─ Selector(...)                        hccl/src/ops/op_common/op_common.cc:198
   │    ├─ SelectorEngine（成本模型）
   │    └─ AllGatherAutoSelector（显式分支）
   └─ HcclExecOp(...)                      hccl/src/ops/op_common/op_common.cc:1309
        ├─ Executor                        hccl/src/ops/all_gather/algorithm/executor/ins_v2_all_gather_*.cc
        ├─ Template                        hccl/src/ops/all_gather/algorithm/template/{aicpu,aiv,ccu}/
        └─ Launch                          hccl/src/ops/op_common/algorithm/template/aicpu/kernel_launch.cc
```

### 2.2 入口判定代码

```cpp
// hccl/src/ops/all_gather/all_gather.cc:23
HcclResult HcclAllGather(...)
{
    int32_t hcommVersion = 0;
    CHK_RET(GetHcommVersion(&hcommVersion));
    if (hcommVersion < CANN_VERSION(9, 0, 0)) {                 // ①
        return HcclAllGatherInner(...);
    }

    bool isOutPlace = false;
    CHK_RET(IsOutPlaceDevice(isOutPlace));
    if (!isOutPlace) {                                          // ②
        return HcclAllGatherInner(...);
    }

    ...
    CHK_RET(AllGatherOutPlace(...));                            // ③ 进入 ops_v2
}
```

- `GetHcommVersion` 查的是**已安装 hcomm 包**的版本，不是 hccl 版本：
  `hccl/src/common/hcomm_dlsym/hcomm_dlsym.cc:38`，底层 `aclsysGetVersionNum("hcomm", ...)`。
- `IsOutPlaceDevice` 只对 `DEV_TYPE_950` / `DEV_TYPE_960` 返回 true：
  `hccl/src/common/hccl_common.h:357`，`EqualToOrGreaterThan950` 在 `:343`。
- hccl 的运行依赖写的是 `hcomm >=8.5`：`hccl/version.cmake:19`，所以 9.x hccl 可以和 8.5 hcomm 组合，① 是给这种组合准备的兼容分支。

### 2.3 进入 `AllGatherOutPlaceCommon` 后

```cpp
// hccl/src/ops/all_gather/all_gather.cc:156
HcclResult AllGatherOutPlaceCommon(...)
{
    ...
    CHK_RET(HcclGetOpExpansionMode(comm, param));

    int32_t hcommVersion = 0;
    CHK_RET(GetHcommVersion(&hcommVersion));
    // 9.0.0 ccu模式走老流程
    if (opMode == OpMode::OPBASE && hcommVersion == CANN_VERSION(9, 0, 0)
        && param.engine == CommEngine::COMM_ENGINE_CCU) {
        return HcclAllGatherInner(...);                         // ④ 9.0.0+CCU 回退
    }

    ... // CCU fast launch / AIV cache / rankSize==1 处理

    CHK_RET(Selector(comm, param, topoInfo, algName));          // ⑤ 选路
    CHK_RET(HcclExecOp(comm, param, topoInfo, algName, resPack));// ⑥ 资源 + 下发
}
```

对应行号：`all_gather.cc:201`（④）、`:230`（⑤）、`:233`（⑥）。

> `param.engine` 不是调用方直接传的，而是 `HcclGetOpExpansionMode` → `ApplyOpExpansionMode` 按通信域/环境配置设置（`op_common.cc:4800`，`ApplyOpExpansionMode` 中 `param.engine = COMM_ENGINE_CCU` 在 `:4937` 起）。

### 2.4 hcomm 在主流程里的角色

A5 主流程里，hcomm 只作为**资源/通道底座**被 dlsym 调用，例如：

- CCL Buffer
- Thread / Channel
- Rank Graph 查询
- 对称内存窗口

封装在 `hccl/src/common/hcomm_dlsym/*`，加载 `libhcomm.so` 的代码在 `hcomm_dlsym.cc:89`。

**hcomm 不参与 A5 主流程的 AllGather 选路和执行。**

---

## 3. 旧入口 `HcclAllGatherInner` 的分流

### 3.1 位置

`hccl` 里只有声明与调用，没有实现：

- 声明：`hcomm/pkg_inc/legacy/hccl/hccl_inner.h:41`
- 实现：`hcomm/src/legacy/ascend910/framework/op_base/src/op_base.cc:2410`

### 3.2 V2/V1 分流代码

```cpp
// hcomm/src/legacy/ascend910/framework/op_base/src/op_base.cc:2460
#if (!defined(HCCD)) && (!defined(CCL_KERNEL_AICPU))
    HCCLV2_FUNC_RUN([&]() -> HcclResult {
        hccl::hcclComm* hcclComm = static_cast<hccl::hcclComm*>(comm);
        HcclComm commV2 = hcclComm->GetCommunicatorV2();
        CHK_PTR_NULL(commV2);
        CHK_RET(HcclAllGatherV2(sendBuf, recvBuf, sendCount, dataType, commV2, stream));
        return HCCL_SUCCESS;
    }());
#endif
// 否则落到 V1 AllGatherOperator
```

`HCCLV2_FUNC_RUN` 的展开：

```cpp
// hcomm/src/legacy/ascend910/framework/common/src/host/param_check_basic_v2.h:18
bool isSupportV2 = false;
hrtGetHcclV2Support(&isSupportV2);
if (isSupportV2) {
    return func;
}
```

`hrtGetHcclV2Support` 只对以下 SOC 返回 true：

```cpp
// hcomm/src/legacy/ascend910/platform/common/adapter/adapter_rts.cc:127
if (socName.find("Ascend950") != npos || socName.find("Ascend350_355e") != npos) return true;
if (socName.find("Ascend960") != npos || socName.find("ascend960") != npos) return true;
```

> 以上是 master/9.1+ 的条件。9.0.0 用的是 `IsSupportHCCLV2`，只匹配 SOC 含 `Ascend950`；`Ascend960` / `Ascend350_355e` 在 9.0.0 不会进 V2。
> 证据：`v9.0.0:src/framework/common/src/param_check.cc:465-473`。

### 3.3 hcomm V2 的入口与算法

- V2 入口：`HcclAllGatherV2`
  - hcomm 9.1+：`hcomm/src/legacy/ascend950/framework/entrance/op_base/op_base_v2.cc:2338`
  - hcomm 9.0.0：`hcomm/src/legacy/framework/entrance/op_base/op_base_v2.cc:1913`（当时尚未拆 `ascend950` 子目录）
- V2 选择器：`hcomm/src/legacy/ascend950/service/collective/alg/selector/all_gather_auto_selector.cc`
  - `SelectCcuMsAlgo`（`:17`）
  - `SelectCcuScheduleAlgo`（`:87`）
  - `SelectAicpuAlgo`（`:149`）
  - `SelectAivAlgo`（`:200`）
- 返回的算法名：
  - CCU：`CcuAllGatherMesh1D`、`CcuAllGatherMesh2D`、`CcuAllGatherMeshDetour1D`、`CcuAllGatherMesh1D2Die`、`CcuAllGatherNHR1D`、`CcuAllGatherParallelMesh1DNHR`、`CcuAllGatherMeshMem2Mem1D/2D`
  - AICPU：`InsAllGatherMesh`、`InsAllGatherMesh2D`、`InsAllGatherNHR`、`InsAllGatherParallelMesh1DNHR`、`InsAllGatherParallelMesh2DNHR`、`InsAllGatherParallelNHRNHR`、`InsAllGatherParallelMesh1DNHRPcie`
  - AIV：`AivAllGatherMesh1D`

### 3.4 hcomm V1 的分派

```cpp
// hcomm/src/legacy/ascend910/algorithm/impl/operator/all_gather_operator.cc:34
if (isDiffDeviceType_)                  → SelectAlgforMix
else if (deviceType_ == DEV_TYPE_310P3) → SelectAlgfor310P3
else if (deviceType_ == DEV_TYPE_910)   → SelectAlgfor910A
else if (deviceType_ == DEV_TYPE_910B)  → SelectAlgfor910B
else if (deviceType_ == DEV_TYPE_910_93)→ SelectAlgfor91093
else                                    → HCCL_E_NOT_SUPPORT   // :55
```

**注意：V1 没有 950/960 分支。** 多 rank 时 A5 进入 V1 会在 `:55` 返回 `HCCL_E_NOT_SUPPORT`，不会回落到某个老算法；但 `rankSize==1 && OPBASE` 会在设备类型分派之前短路为 `AllGatherSingleExecutor` 并成功（`:36-40`）。

---

## 4. 判定条件总表（核心）

### 4.1 单算子 `HcclAllGather`

| # | 条件 | 结果 |
|---|---|---|
| 1 | `HCOMM < 9.0.0` | `HcclAllGatherInner` |
| 2 | `HCOMM >= 9.0.0` 且设备不是 950/960 | `HcclAllGatherInner` |
| 3 | `HCOMM == 9.0.0` 且 `OPBASE` 且 `engine == CCU` | `HcclAllGatherInner` → **hcomm V2**（A5） |
| 4 | 其他（A5，且不满足 #3） | **hccl ops_v2** |

在 `HcclAllGatherInner` 内部：

| SOC | 结果 |
|---|---|
| 含 `Ascend950` / `Ascend350_355e` / `Ascend960`，且 hcomm ≥9.0 | **hcomm V2** |
| 其他（A2/A3/910/310P） | **hcomm V1** |
| A5 + hcomm <9.0（如 8.5） | 多 rank 不支持：若设备识别成功则 V1 无 A5 分支，返回 `HCCL_E_NOT_SUPPORT`；也可能更早在 SOC 识别阶段失败。**单 rank 例外**：`rankSize==1 && OPBASE` 会短路为 `AllGatherSingleExecutor` 并成功 |

### 4.2 图模式要看两种

**静态图**走 `HcclAllGatherGraphMode`，`opMode=OFFLOAD`：

```text
HcclAllGatherGraphMode                    all_gather.cc:55
└─ AllGatherOutPlaceGraphMode             all_gather.cc:238
   └─ AllGatherOutPlaceCommon(opMode=OFFLOAD)
      └─ Selector + HcclExecOp            → hccl ops_v2
```

因为 `opMode=OFFLOAD` 不满足 #3 的 `OPBASE`，所以**静态图在 A5 上走 ops_v2**（HCOMM≥9.0 时能正常执行；8.5 见 §5 的说明）。

**动态 shape 图**不走 `HcclAllGatherGraphMode`，而是：

```text
HcclCustomOpBase::Execute                  hccl_custom_op.cc:558
└─ isDynamicShape == true
   └─ LaunchHcclOpDynamic                  hcom_all_gather_op.cc（`LaunchHcclOpDynamic` 调 `HcclAllGather`）
      └─ HcclAllGather(...)                ← 单算子入口，OPBASE
         └─ 按 §4.1 的单算子规则判定
```

所以动态 shape 图在 **HCOMM==9.0.0 + CCU** 时仍会命中 `all_gather.cc:201` 回退到 `HcclAllGatherInner`，不是 ops_v2。

**图算子注册不是只看 SOC**：`CreateSocGatedRegister` 有三重门控：

1. SOC 含 `950`/`960`（`hccl_custom_op.cc:67`）；
2. GE/RTS 新接口在位（`HcclGeRuntimeInterfaceAvailable`）；
3. hcomm unfold stream 资源接口在位（`HcclUnfoldStreamResApiAvailable`）。

三者任一不满足都会回退原 `hccl_engine`。证据：`hccl/src/common/op_graph/hccl_custom_op.cc:109-125`。

### 4.3 其他调用方

| 调用方 | 设备 | 结果 |
|---|---|---|
| 旧 hccl 库（无 `src/ops` 新流程） | A5 + hcomm ≥9.0 | `HcclAllGatherInner` → hcomm V2 |
| hcomm group replay（仅 9.0.0） | A5 + hcomm ==9.0.0 | `HcclLegacyGroupEnd → doLaunches` → `HcclAllGatherInner` → hcomm V2 |
| hcomm group replay（9.1+） | A5 + hcomm ≥9.1 | `HcclGroupEnd` 先命中 `HCCLV2_FUNC_RUN` → `HcclGroupEndV2/groupLaunchA5`，**不走** legacy `doLaunches`/`HcclAllGatherInner` |
| 直接调 `HcclAllGatherInner` 的组件 | A5 + hcomm ≥9.0 | hcomm V2 |
| 任意调用方 | A2/A3/910/310P | V1 |

hcomm group replay 的直接调用点只在 legacy：`hcomm/src/legacy/ascend910/framework/group/hccl_group.cc:217`。
但 master 的 `HcclGroupEnd` 会先走 V2 分支，命中的话根本到不了这里：
`hcomm/src/coll_communicator_mgr/api_c_adpt/coll_comm_res_c_adpt.cc:1007-1011`。

---

## 5. 版本组合矩阵

| 设备 / 场景 | HCOMM 8.5 | HCOMM 9.0.0 | HCOMM ≥9.1 |
|---|---|---|---|
| A5 单算子，非 CCU | 不支持（单 rank 例外，见 §4.1） | **hccl ops_v2** | **hccl ops_v2** |
| A5 单算子，CCU 引擎 | 不支持（单 rank 例外） | **hcomm V2**（`HcclAllGatherInner`） | **hccl ops_v2** |
| A5 静态图 `HcclAllGatherGraphMode` | 不支持（会进 ops_v2，但缺 8.5 资源符号） | **hccl ops_v2** | **hccl ops_v2** |
| A5 动态 shape 图 `LaunchHcclOpDynamic` | 不支持 | 同单算子：CCU → hcomm V2，其他 → ops_v2 | **hccl ops_v2** |
| A2/A3/910/310P | hcomm V1 | hcomm V1 | hcomm V1 |

> **9.0.0 的 SOC 范围**：9.0.0 的 `IsSupportHCCLV2` 只匹配 SOC 含 `Ascend950`；`Ascend960` / `Ascend350_355e` 在 9.0.0 不会进 V2（会落 V1，多 rank 无对应分支 → `HCCL_E_NOT_SUPPORT`）。master/9.1+ 才匹配 `Ascend950` / `Ascend350_355e` / `Ascend960`。
> **8.5 静态图的"不支持"**：`HcclAllGatherGraphMode` 在 hccl 侧没有版本门控，会直接进 ops_v2；但 8.5 缺少 ops_v2 依赖的 hcomm resource 符号，运行期会失败。这与单算子走 `HcclAllGatherInner` 的"不支持"是两种不同的失败原因。

"不支持"的依据（hcomm `v8.5.0-beta.1` tag）：

- `git ls-tree -r v8.5.0-beta.1 | grep -c legacy/ascend950` = **0**：没有 A5 树。
- `op_base.cc` 中 `HCCLV2_FUNC_RUN` 出现次数 = **0**：没有 V2 分流。
- `DevType` 只有 `DEV_TYPE_910_95 = 6`（早期代号），没有 `DEV_TYPE_950/960`。
- V1 `all_gather_operator.cc` 中 `DEV_TYPE_950|DEV_TYPE_960` 出现次数 = **0**。
- 8.5 的 `HcclAllGatherInner` 在 `v8.5.0-beta.1:src/framework/op_base/src/op_base.cc:1936`，走 V1 后仍是 `HCCL_E_NOT_SUPPORT`。

---

## 6. 如何用日志/算法名快速判断走了哪条

| 路径 | 关键字 |
|---|---|
| hccl ops_v2 | `[SelectorEngine]`、`[CalcAlgCost]`、`AllGatherAutoSelector`、算法名 `AicpuAllGather*` / `CcuSchedAllGather*` |
| hcomm V2 | `HcclAllGatherV2`、`[Algo][Selector] ... selected algo type`、算法名 `InsAllGather*` / `CcuAllGather*` / `AivAllGatherMesh1D` |
| hcomm V1 | `HcclAllGatherInner` 之后出现 `AllGatherOperator` / `AllGather*Executor`、算法名 `AllGatherMeshExecutor` / `AllGatherRing*` |

注意：`HcclAllGatherInner` 在 A2/A3 上也会出现，所以不能只凭这一个日志判断 V2；要看后续算法名是 `InsAllGather*` 还是 `AllGather*Executor`。

---

## 7. 代码证据索引

### 7.1 hccl 侧

| 事实 | 证据 |
|---|---|
| `HcclAllGather` 入口 | `hccl/src/ops/all_gather/all_gather.cc:23` |
| HCOMM 版本 <9.0 回退 | `hccl/src/ops/all_gather/all_gather.cc:30` |
| 非 950/960 回退 | `hccl/src/ops/all_gather/all_gather.cc:35` |
| 9.0.0 + OPBASE + CCU 回退 | `hccl/src/ops/all_gather/all_gather.cc:201` |
| `AllGatherOutPlaceCommon` | `hccl/src/ops/all_gather/all_gather.cc:156` |
| ops_v2 选路 | `hccl/src/ops/op_common/op_common.cc:198` |
| ops_v2 执行 | `hccl/src/ops/op_common/op_common.cc:1309` |
| 图模式入口（静态图） | `hccl/src/ops/all_gather/all_gather.cc:55`、`:238` |
| 动态 shape 图分支 | `hccl/src/common/op_graph/hccl_custom_op.cc:558`；`hccl/src/ops/all_gather/op_graph/hcom_all_gather_op.cc`（`LaunchHcclOpDynamic` → `HcclAllGather`） |
| `IsOutPlaceDevice` | `hccl/src/common/hccl_common.h:357` |
| `EqualToOrGreaterThan950` | `hccl/src/common/hccl_common.h:343` |
| `GetHcommVersion` | `hccl/src/common/hcomm_dlsym/hcomm_dlsym.cc:38` |
| hccl 运行依赖 hcomm >=8.5 | `hccl/version.cmake:19` |
| GE 图算子 SOC 门控 | `hccl/src/common/op_graph/hccl_custom_op.cc:67` |
| GE 图算子三重门控 | `hccl/src/common/op_graph/hccl_custom_op.cc:109-125` |

### 7.2 hcomm 侧

| 事实 | 证据 |
|---|---|
| `HcclAllGatherInner` 实现 | `hcomm/src/legacy/ascend910/framework/op_base/src/op_base.cc:2410` |
| `HCCLV2_FUNC_RUN` 调用 | `hcomm/src/legacy/ascend910/framework/op_base/src/op_base.cc:2460-2467` |
| `HCCLV2_FUNC_RUN` 宏 | `hcomm/src/legacy/ascend910/framework/common/src/host/param_check_basic_v2.h:18` |
| V2 SOC 判定 | `hcomm/src/legacy/ascend910/platform/common/adapter/adapter_rts.cc:116-137` |
| V2 入口 `HcclAllGatherV2` | `hcomm/src/legacy/ascend950/framework/entrance/op_base/op_base_v2.cc:2338` |
| V2 选择器 | `hcomm/src/legacy/ascend950/service/collective/alg/selector/all_gather_auto_selector.cc:17/87/149/200` |
| V1 选择器分派 | `hcomm/src/legacy/ascend910/algorithm/impl/operator/all_gather_operator.cc:34-55`（`return HCCL_E_NOT_SUPPORT` 在 `:55`） |
| V1 单 rank 短路 | `hcomm/src/legacy/ascend910/algorithm/impl/operator/all_gather_operator.cc:36-40` |
| group replay 直接调 Inner（legacy） | `hcomm/src/legacy/ascend910/framework/group/hccl_group.cc:217` |
| 9.1+ group V2 提前返回 | `hcomm/src/coll_communicator_mgr/api_c_adpt/coll_comm_res_c_adpt.cc:1007-1011` |
| legacy 目录定义 | `hcomm/docs/zh/architecture/architecture-brief.md:252-254` |
| legacy 不演进 | `hcomm/AGENTS.md:50` |
| hcomm 版本 | `hcomm/version.cmake:11`（9.2.0） |

### 7.3 hcomm 8.5（tag `v8.5.0-beta.1`）

| 事实 | 证据 |
|---|---|
| 无 `legacy/ascend950` 树 | `git ls-tree -r v8.5.0-beta.1 \| grep -c legacy/ascend950` = 0 |
| 无 `HCCLV2_FUNC_RUN` | `v8.5.0-beta.1:src/framework/op_base/src/op_base.cc` 中 0 次 |
| `HcclAllGatherInner` 位置 | `v8.5.0-beta.1:src/framework/op_base/src/op_base.cc:1936` |
| DevType 只有 910_95 | `v8.5.0-beta.1:pkg_inc/hccl/dtype_common.h:30` |
| V1 无 950/960 分支 | `v8.5.0-beta.1:src/algorithm/impl/operator/all_gather_operator.cc` 中 0 次 |
| V1 单 rank 短路 | `v8.5.0-beta.1:src/algorithm/impl/operator/all_gather_operator.cc:39-42`（`rankSize==1 && OP_BASE` → `AllGatherSingleExecutor` 成功） |

### 7.4 hcomm 9.0.0 / 9.1.0

| 事实 | 证据 |
|---|---|
| 9.0.0 已有 V2 入口 | `v9.0.0:src/legacy/framework/entrance/op_base/op_base_v2.cc:1913` |
| 9.0.0 已有 `HCCLV2_FUNC_RUN` | `v9.0.0:src/framework/common/src/host/param_check_basic_v2.h:14` |
| 9.0.0 `HcclAllGatherInner` | `v9.0.0:src/framework/op_base/src/op_base.cc:2501` |
| 9.1.0 起目录拆为 `legacy/ascend950` | `git ls-tree -r v9.1.0 \| grep -c legacy/ascend950` = 1423 |
| 9.0.0 V2 只匹配 Ascend950 | `v9.0.0:src/framework/common/src/param_check.cc:465-473` |
| 9.0.0 group replay 走 legacy | `v9.0.0:src/framework/group/hccl_group.cc:262-279` |

> 所以"hcomm V2 从 9.0 开始"成立；只是 9.0.0 的目录布局与 9.1+ 不同，引用路径时要注意版本。

---

## 8. 边界与待确认

1. **9.0.0 + CCU 分支的意图**：代码注释只写 "9.0.0 ccu模式走老流程"（`all_gather.cc:200`）。按代码语义，它会把 A5 送回 `HcclAllGatherInner`，再由 hcomm 的 V2 承接。
2. **HCOMM<9.0 的旧包行为**：本文按 `v8.5.0-beta.1` tag 核对；如果实际现场还有更早/定制的 hcomm 8.x 包，需要按那个包再确认。
3. **`Ascend350_355e` 图模式**：运行期 SOC 映射到 `DEV_TYPE_950`，但 GE 图算子注册按 SOC 字符串含 `950`/`960` 判断；`Ascend350_355e` 不含这两个子串，图模式可能回退旧引擎。单算子不受影响。
4. **hcomm group replay**：legacy `doLaunches` 直接调 `HcclAllGatherInner`，但只有 hcomm **9.0.0** 的 `HcclGroupEnd` 会走它；9.1+ 先命中 `HCCLV2_FUNC_RUN` → `HcclGroupEndV2/groupLaunchA5`，不会进 `HcclAllGatherV2`。证据：`hcomm/src/coll_communicator_mgr/api_c_adpt/coll_comm_res_c_adpt.cc:1007-1011`。
5. **动态 shape 图**：GE 走 `LaunchHcclOpDynamic` → `HcclAllGather`（OPBASE），不是 `HcclAllGatherGraphMode`；因此它按单算子规则判定，9.0.0 + CCU 仍会回退旧入口。
6. **本文只讨论 AllGather**；AllGatherV、ReduceScatter 等入口判断类似但不在本文范围。

---

## 9. 可直接引用的结论句

- **A5 的 AllGather 主流程在 `hccl/src/ops`，不在 hcomm；hcomm 在 A5 主流程里只提供 buffer/thread/channel/rank graph 等资源接口。**
- **hcomm 仓里有一套 A5 的旧实现（`legacy/ascend950`，算法名 `InsAllGather*`/`CcuAllGather*`），只有走旧入口 `HcclAllGatherInner` 才会进入。**
- **在 HCOMM ≥9.0 的前提下，当前 hccl 在 A5 上唯一主动回退旧入口的条件是：`HCOMM == 9.0.0 && OPBASE && engine == CCU`；动态 shape 图按单算子规则判定。**
- **A5 + HCOMM < 9.0 多 rank 不受支持：8.5 没有 `ascend950` 树、没有 V2 分流、V1 也没有 950/960 分支，返回 `HCCL_E_NOT_SUPPORT`；单 rank 例外，会短路为 `AllGatherSingleExecutor`。**
- **hccl `ops_v2` 与 hcomm `V2` 是两个不同实现：前者在 `hccl/src/ops`，后者在 `hcomm/src/legacy/ascend950`（9.0.0 在 `src/legacy/framework/...`）。**

---

## 10. 快速对答（可直接引用）

**Q1：A5 的 AllGather 算子走 hcomm 吗？**

> 主流程不走。A5 的选路和执行在 `hccl/src/ops`；hcomm 只通过 dlsym 提供 buffer/thread/channel/rank graph 等资源接口。

**Q2：那 `hcomm/src/legacy/ascend950` 是干什么的？**

> 它是 hcomm 里保留的 A5 AllGather 旧实现（算法名 `InsAllGather*`/`CcuAllGather*`），hcomm 自己的架构文档注释为"A5旧流程兼容代码"。只有调用方走旧入口 `HcclAllGatherInner` 时才会进入。

**Q3：什么时候会走这个旧入口？**

> 在 HCOMM ≥9.0 的前提下，当前 hccl 在 A5 上只有一个主动条件：`HCOMM == 9.0.0 && OPBASE && engine == CCU`（`all_gather.cc:201`）；动态 shape 图会走 `HcclAllGather`，所以也按这条规则。另外旧 hccl 库、hcomm **9.0.0** 的 group replay、直接调 `HcclAllGatherInner` 的组件也会走。
> A5 + HCOMM < 9.0 多 rank 不受支持：8.5 没有 V2，V1 也没有 A5 分支；单 rank 会短路为 `AllGatherSingleExecutor`。
