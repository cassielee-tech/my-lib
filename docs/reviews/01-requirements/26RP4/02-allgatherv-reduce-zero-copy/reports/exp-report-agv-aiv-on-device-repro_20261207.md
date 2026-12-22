# AGV + AIV 模式 对称内存 真机复现实验报告

> 口径：**qrun 真机**（Ascend 950DT，8P 单机）。与测试的 **HCCL-VM（x86 模拟 / CheckerL2）** 不同口径，结论分别标注。
> 日期：2026-12-07；平台：qrun 集群（登录 60.204.77.155:18880，账号 l00841484，master 节点）。

## 1. 目的

复现测试在 HCCL-VM 上报的「AGV + `HCCL_OP_EXPANSION_MODE=AIV` + 对称内存(`-m 1`) → 对称未开启」，在**真机**上确认是否同样存在。

## 2. 测试原始配置（run_hcclvm.sh + device_info.json）

- 环境：`x86_64` + `Ascend950DT_9582`（HCCL-VM 模拟），CANN `20261201_000024240`，git `2026.11.25.release`，账号 `dwx1122116`。
- 调用：`all_gatherv_test -d fp32 -b 268435456 -e 268435456 -n 1 -w 0 -m 1 -f 2 -c 0`；环境 `HCCL_ALGO=allgatherv:sole{mesh}`、`HCCL_OP_EXPANSION_MODE=AIV`；`hccl-vm ... @checker`。

## 3. 真机口径与代码身份

| 项 | 值 |
|---|---|
| 平台 | Ascend 950DT，aarch64，8P 单机，EulerOS 3.0 |
| CANN | `/data/l00841484/Ascend/cann-9.3.0` |
| AICPU 包 | `aicpu_hccl.tar.gz`，`aa55aa55`（官方签名，Nov 26） |
| 主线 master | commit `25c21677`，lib md5 `97745f9aaf238befc1b3eda422f5339c`（version 9.3.0） |
| costmodel 分支 | `sym_costmodel_adapt_v2 @ afc47735`，lib md5 `eb871521440603e6bb5e9ba6a7ee0e89`（version 9.3.0） |
| release-9.3.0 分支 | commit `5672544d`，`version.cmake=9.2.0` → **与 toolkit 9.3.0 不兼容，剔除**（见 §7） |

## 4. 用例设计

基于 run_hcclvm.sh 复刻（8 rank、fp32、256MB、`-m 1`、`-n 1 -w 0 -f 2`、`HCCL_ALGO=allgatherv:sole{mesh}`）：

- **g1 严格复刻**：`HCCL_OP_EXPANSION_MODE=AIV`，**不带 `-a`**，`-c 0`（同测试）。
- **g2 对照**：`HCCL_OP_EXPANSION_MODE=AIV` + `-a aicpu_ts`，`-c 1`。

## 5. 结果（主线 master 与 costmodel 两套库结果**完全一致**）

| 用例 | 初始 opExecuteConfig | 选中算法 / 引擎 | 对称内存证据 | check |
|---|---|---|---|---|
| g1（AIV，无 `-a`） | `3` = AIV | `AicpuAllGatherVSoleMesh` / `AICPU_TS` | **`FillChannelSymWinPeerAddrs ... success` ×112** | `-c0` 无校验 |
| g2（AIV + `-a aicpu_ts`） | `2` = AICPU_TS | `AicpuAllGatherVSoleExecutor` / `AICPU_TS` | **`... success` ×224** | `success` |

- 全程**无任何对称门禁失败日志**（`does not support symmetric memory` / `LSA team does not cover` / `symmetric direct access is disabled` 等均未出现）。
- `FillChannelSymWinPeerAddrs` 仅在 `supportSymmetricMemory_ == true` 时被调用（`executor_v2_base.cc` `RestoreChannelMap` 门控）→ **对称内存已开启、对端 user buffer 地址已直填**。
- 例：`[InsCollAlgBase][FillChannelSymWinPeerAddrs] GetSymWinRemoteMem success, remoteRank[0] in[0x124000000000]`。

## 6. 结论

1. **真机 950DT 上，AGV + AIV 模式（严格复刻 + `-a aicpu_ts` 对照）对称内存均正常开启**，两套 9.3.0 版本库一致；**未复现测试“没开启”的结论**。
   - 机理：`HCCL_OP_EXPANSION_MODE=AIV` 下，AGV 无 AIV 算法，选路收敛到 `AicpuAllGatherVSoleMesh / AICPU_TS`；拓扑/引擎/算法门禁均满足 → 对称生效。
2. 测试的「HCCL-VM 下未开启」很可能是**模拟口径（x86 HCCL-VM / CheckerL2）特有**，或其所用具体 release 包差异；**真机侧代码路径正常**。
3. **附带发现（重要）**：`release-9.3.0` git 分支 `version.cmake=9.2.0`，直接构建的 host 包与 9.3.0 toolkit/AICPU 不兼容（API `retcode 5` 执行失败）。**构建/验证须用 version=9.3.0 的分支（master / costmodel），或对齐版本**。

## 7. release-9.3.0 分支失败定性（非对称问题）

- 构建产物 `cann-hccl_9.2.0_linux-aarch64.run`（version 9.2.0）。
- 运行 `all_gatherv_test` → `hccl interface return err ... retcode: 5`，plog 出现 `not support package:cann-tsch-compat.tar.gz` 等，属 host 包与 toolkit/AICPU 版本不匹配，**与对称开关无关**。

## 8. 复现/构建要点（踩坑）

- 950 默认 `CCU_SCHED`；本场景在 AIV env 下仍收敛到 AICPU_TS 并开启（加 `-a aicpu_ts` 直接走 AICPU_TS）。
- 真机 host 包必须与 toolkit/AICPU 版本对齐（本机为 9.3.0）。
- 用 `fix/sym-log-agv-reduce-9.3.0`（基于 upstream/9.3.0 分支，version=9.2.0）构建会与 9.3.0 toolkit 不兼容；正确做法是用 version=9.3.0 的 `upstream/master` 或经 costmodel 分支构建。
- 本次构建均在独立 worktree，`third_party` 通过软链复用。

## 9. 产物路径

- 复现脚本：`/data/l00841484/hccl_validation/run_agv_aiv_sym.sh`
- costmodel 结果：`results/agv_aiv_sym_20261207_103445/`（job `53065d7eda1447a8`，done）
- 主线 master 结果：`results/agv_aiv_sym_20261207_110325/`（job `03111bd26ebe4c2f`，done）
- release-9.3.0 分支（失败）：`results/agv_aiv_sym_20261207_104816/`（job `3d04d3997b674e33`）
- 每例 stdout `g1_*.log/g2_*.log` + `plog_g1_*/plog_g2_*/`（选路/对称窗口证据）+ `analysis.txt` + `summary.tsv`

## 10. 未覆盖

- 性能（`-n1 -w0` 仅功能，不作带宽结论）；16P 跨机；其它 dtype / size；确定性。
- 未在 qrun 真机上跑通“release-9.3.0 分支”口径（版本不兼容）；如需，须以 version=9.3.0 重新对齐构建。
