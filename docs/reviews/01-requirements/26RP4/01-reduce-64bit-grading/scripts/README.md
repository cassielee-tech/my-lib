# Reduce 64bit/PROD 两级分级算法 — 实验环境一键执行脚本

配套需求 AR20260930049502：分支 `feature/reduce-64bit-prod-2level-hier`，PR **#3755** 已合入；STC 台账见《05-STC.xlsx》。早期脚本注释里的 `PR#3650` 是同一需求的前序 PR，以 #3755 为准。

## 脚本清单

| 脚本 | 用途 | 对应 STC 用例 |
| ---- | ---- | ---- |
| `run_reduce_64bit_ut.sh` | UT 一键构建 + 运行（含 core 崩溃调试模式） | UT_RD_2L_001~006 |
| `run_reduce_st.sh` | ST 仓内仿真框架构建 + 运行 | ST_RD_2L_001~015 |
| `run_checker_case.sh` | 单条 Checker（L2 仿真）用例执行 | CHK_RD_*（28 条） |
| `run_reduce_checker_test.sh` | Checker L2 仿真用例批量平铺（跑完直接回填 STC） | CHK_RD_*（28 条） |
| `run_reduce_npu_test.sh` | NPU 真机用例批量执行 | NPU_RD_001~011 |
| `run_reduce_3level_validation.sh` | 三级拓扑回归（`AicpuReduceSequenceNHRAicpuReduceNHR`） | 三级回归 / 单机回归 |
| `run_hccl_test.sh` | 多机真机 `hccl_test` 的 per-rank 启动器（被三级脚本调用） | 真机回归 |

## 快速上手（实验环境 Linux + 已装 CANN toolkit）

```bash
# 1. UT 全量（selector + core 两个目标）
bash run_reduce_64bit_ut.sh -r /path/to/hccl -c /usr/local/Ascend/ascend-toolkit/latest

# 2. UT 调试模式：ASAN 构建 + gdb 栈回溯
bash run_reduce_64bit_ut.sh -r /path/to/hccl -c /usr/local/Ascend/ascend-toolkit/latest -t core -d

# 3. ST 仓内仿真（需先部署 PR 分支的 libhccl.so）
bash run_reduce_st.sh -r /path/to/hccl

# 4. 单条 Checker 用例（148 拓扑 + int64 8M + sum，对应 CHK_RD_BASE_001）
bash run_checker_case.sh -r /path/to/hccl -m 148 -n 32 -d int64 -s 8M -o sum -r 0

# 5. Checker 后按关键字复核算法选中（可选）
bash run_checker_case.sh -r /path/to/hccl -m 148 -n 32 -d int64 -s 8M -o sum -r 0 \
     -k "ReduceAutoSelector" -k "OrchestrateLoop"

# 6. NPU 真机用例
bash run_reduce_npu_test.sh -r /path/to/hccl

# 7. 三级拓扑回归（单机默认；多机用 HOSTFILE）
NP_TOTAL=32 NP_PER_NODE=8 HOSTFILE=/path/to/hostfile_32p bash run_reduce_3level_validation.sh
```

## 验证状态（对应复盘第 7 节）

- **UT**：`reduce_64bit_hier_ut_test` 7/7 + `reduce_scatter_seq64_test` 7/7；
- **ST**：`reduce_aicpu_testcase.cc` 22 用例（ST_RD_2L_001-015，auto/spec 双模式），CI 22/22、实机 22/22，全量回归 31/31；
- **Checker**：L2 仿真 28 条 + NPU 组，全 PASS 反填 STC；
- **PR**：#3755 已合入。

> 脚本注释中若仍出现 `PR#3650`，属于前序 PR 编号遗留；执行前请以当前分支与 PR #3755 的安装包为准。
