# Reduce 16P root=7 对称内存 enable 日志验证报告（cann/hccl 9.3.0 分支）

> 口径：**qrun 真机（Ascend 950DT，2×8=16P）**；场景：`reduce_test -d fp32 -b/-e 67108872 -n1 -w0 -m1 -f2 -o sum -r7 -c0 -a aicpu_ts`，`HCCL_ALGO=reduce:sole{nhr}`、`HCCL_OP_EXPANSION_MODE=AI_CPU`。
> 目的：用 **cann/hccl 的 9.3.0 分支**验证该场景是否打印 `symmetric memory enabled`。

## 1. 结论先行

1. **9.3.0 分支源码本身包含该日志**：远端 `cann/hccl` `refs/heads/9.3.0`（head `b9cb5f4f`）的 `reduce_sole_executor.cc` 第 132-134 行，位于 `if (supportSymmetricMemory_)` 块内。
2. **但在本真机环境该日志不会打印**：实际执行 `ReduceSoleExecutor` 的是 **官方签名的 AICPU kernel 包** `libhccl_aicpu_kernel.so`（来自 `aicpu_hccl.tar.gz`，20261201 构建，Nov 26），它 **不包含** 该日志；替换 host `libhccl.so` 不改变执行体。
3. 因此：**无论 root=0/7、是否重装 host 库，本机都不会出现 `symmetric memory enabled`**；这是 AICPU kernel 包版本问题，与 root 无关。要观测到该日志，必须 **从 9.3.0 分支重建并签名 AICPU kernel 包**（需官方签名链路），或改用由 host 库执行 executor 的 HCCL-VM/CheckerL2。

## 2. 源码核验（cann/hccl 9.3.0）

通过 GitCode API 读取 `ref=9.3.0` 的 `src/ops/reduce/algorithm/executor/reduce_sole_executor.cc`（sha `151ccf19…`）：

```cpp
126:    supportSymmetricMemory_ = param.supportSymmetricMemory;
127:    if (supportSymmetricMemory_) {
...
132:        HCCL_INFO(
133:            "[ReduceSoleExecutor][Orchestrate] %s: symmetric memory enabled, engine[%d]", param.algName,
134:            static_cast<int32_t>(param.engine));
135:    }
```

即：**9.3.0 最新源码有这条日志**。

## 3. 实验过程

### 3.1 尝试 1：换匹配 9.2.0 的 toolkit（失败）

- 9.3.0 分支 `version.cmake = 9.2.0`；从镜像安装 `Ascend-cann-toolkit/950-ops_9.2.0~weekly.20260902.01` 到 `/data/l00841484/Ascend920`；
- 用 9.2.0 环境重建 9.3.0 分支 host 包 `cann-hccl_9.2.0` 并安装；16P 运行失败：
  - `hccl interface return err ... retcode: 6`
  - AICPU：`undefined symbol: HcclLaunchAicpuCacheEvictKernel`（`/usr/lib64/libaicpu_processer.so`）
- 结论：**9.2.0 用户态与本机 9.3.0 驱动/AICPU processer 不兼容**，该路线不可行。

### 3.2 尝试 2（Fallback）：9.3.0 分支源码 + 版本对齐 9.3.0（host 库可运行）

- 在 worktree `hccl_930v @ 5672544d` 中仅将 `version.cmake` 改为 `9.3.0`，其余源码即 9.3.0 分支（含 enable 日志）；
- 构建 `cann-hccl_9.3.0_linux-aarch64.run`，安装到 master/peer：
  - host `libhccl.so` md5 `e90cc8bf4247a6235961de0bdc6b7eab`
  - `strings` 中 `[ReduceSoleExecutor][Orchestrate] %s: symmetric memory enabled` 命中 **2** 次
- 16P qrun（job `51b5f636f8194cac`）：业务 **5/5 PASS**。

| 用例 | root | sym | 结果 | FillChannel | probe_fail | enable 日志 |
|---|---|---|---|---|---|---|
| g1_root7_sym_c0 | 7 | `-m1` | PASS | 112 | 0 | **0** |
| g2_root7_sym_c1 | 7 | `-m1` | PASS | 224 | 0 | **0** |
| g3_root0_sym_c1 | 0 | `-m1` | PASS | 224 | 0 | **0** |
| g4_root7_nosym_c1 | 7 | `-m0` | PASS | 0 | 16 | **0** |
| g5_root7_sym_1m_c1 | 7 | `-m1` | PASS | 224 | 0 | **0** |

即：对称数据面实际生效（`FillChannelSymWinPeerAddrs` 大量成功），但 **enable 日志始终为 0**。

## 4. 决定性证据：executor 不在 host 库，而在 AICPU kernel 包

### 4.1 plog 行号与安装源码不符

- 安装源码（`hccl_930v @ 5672544d`）：`Orchestrate Start` 在 **121** 行，enable 日志在 **133** 行；
- 实际 plog：`Orchestrate Start` 打在 `reduce_sole_executor.cc:**119**`，`template_utils.cc:**999**`；
- 说明执行体来自**另一份更早的代码**，不是刚安装的 host `libhccl.so`。

### 4.2 AICPU kernel 包不含 enable 日志

从官方签名包 `aicpu_hccl.tar.gz`（头 `aa55aa55`，文件日期 Nov 26）解出 `aicpu_kernels_device/libhccl_aicpu_kernel.so`（11.6MB）：

| 字符串 | 次数 |
|---|---|
| `ReduceSoleExecutor][Orchestrate] Orchestrate Start` | **2** |
| `ReduceSoleExecutor][Orchestrate] %s: symmetric memory enabled` | **0** |
| `FillChannelSymWinPeerAddrs` | 6 |

**结论**：`ReduceSoleExecutor` 的运行时执行（含 `FillChannel` 与 enable 判定）在 **AICPU kernel 包**里；该包是 20261201 构建的官方签名版本，**早于 12-02 的 enable 日志提交**，所以日志不可能打印。host `libhccl.so` 只承担 API/选路等，替换它无效。

## 5. 对原问题的回答

- **root=7 与 enable 日志无关**：root 不参与对称内存门禁；本次 root=0/7 的 `FillChannel/probe_fail` 完全对称。
- **“没有 enable 日志”不代表“对称未开启”**：`-m1` 下 `FillChannel=224`、`probe_fail=0`，对称数据面是开启的；日志缺失是 **AICPU kernel 包旧版本**所致。
- **9.3.0 分支源码有日志，但本机运行不到它**：要实测看到该日志，需要重建并签名 AICPU kernel 包（官方签名链路），或使用 host 库执行 executor 的 HCCL-VM/CheckerL2（且需含该日志的构建）。

## 6. 产物与复现

- 9.3.0 分支 host 包：`/data/l00841484/hccl_930v/build_out/cann-hccl_9.3.0_linux-aarch64.run`
- 9.2.0 隔离安装（失败路线）：`/data/l00841484/Ascend920`（可清理，约 12G）
- 16P 结果：`/data/l00841484/hccl_validation/results16p_root7/20261209_100603/`
- 实验脚本：`scripts/run_reduce_root7_16p.sh`（9.3.0 host 库）、`scripts/run_reduce_root7_16p_920.sh`、`scripts/run_hccl_test_920.sh`（9.2.0 路线）
- 证据归档：`reports/artifacts_20261209_enable_log_verify/`（`evidence_930v.txt`、`summary.tsv`、逐例 log）

```bash
# 复跑（9.3.0 host 库）
qrun run --topology /data/l00841484/hccl_validation/topology-16p.yaml \
  --timeout 600 --name red16p-root7-sym-930v --detach -- \
  bash /data/l00841484/hccl_validation/run_reduce_root7_16p.sh
```

## 7. 未覆盖 / 限制

- 未能重建并签名 AICPU kernel 包（缺官方签名链路），因此无法在本机让 9.3.0 分支的 enable 日志真正打印。
- 9.2.0 toolkit 路线因驱动/AICPU 版本不兼容失败，未继续深挖。
- 未评估性能；`-n1 -w0` 仅功能。
- qrun 终态 `failed/-15` 为多机 peer 收尾 artifact，业务以 `summary.tsv` 5/5 PASS 为准。
