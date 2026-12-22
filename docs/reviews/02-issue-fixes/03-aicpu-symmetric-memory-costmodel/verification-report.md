# AICPU 对称内存 costmodel 适配验证报告

- 日期：2026-12-03 ~ 2026-12-04
- 代码：`cann/hccl` 分支 `sym_costmodel_adapt_v2` @ `afc47735`（含本次两处注释）
- 范围：**AllGatherV（AGV）与 Reduce**；RSV/Scatter 等其他算子由对应 owner 负责，不在本报告结论内
- 结论：**CheckerL2（hccl_vm）28/28 All Success；真机 8P 8/8 PASS；真机 16P 8/8 PASS**。savedB 扣减系数与运行时对称路径均与设计一致，未发现数值/内存正确性问题。

---

## 1. 验证口径与环境

### 1.1 CheckerL2（hccl_vm，仿真口径）

| 项 | 值 |
|---|---|
| 机器 | `113.46.22.127:113`（aarch64，Huawei Cloud EulerOS 2.0） |
| CANN | 9.3.0；HCOMM 仓 `7e1e47ba` |
| 工具 | `test/hccl_vm`（真实 HCCL 算子代码 + 设备侧符号模拟 + `@checker` GenGraph/MemConflict/Semantic） |
| 代码副本 | `/mnt/map/cassie/hccl_symcost_v2` |
| 结果 | `/mnt/map/cassie/cases_v2/`（`summary.tsv/json`、28 个用例日志、约 1.6G） |

拓扑配置：
- `118`：8 rank、单级 MESH_1D；
- `128`：16 rank、两级（server + CLOS），`topoLevelNums=2`。

### 1.2 真机（NPU，Ascend950DT）

| 项 | 8P | 16P |
|---|---|---|
| 节点 | `60.204.77.155:18880` | master `172.16.0.181`（18880）+ peer `172.16.0.136`（18881） |
| 芯片 | Ascend950DT × 8 | 2 × Ascend950DT × 8 |
| 驱动 | 25.1.rc2 | 25.1.rc2 |
| CANN | 9.3.0 私有安装 `/data/l00841484/Ascend` | 同左（同步到 peer） |
| 拓扑 | `level0Topo=MESH_1D`、`topoLevelNums=1` | `topoLevelNums=2` |
| 调度 | qrun 单机 8P（`--timeout 300`） | qrun 16P（`--timeout 600`） |
| 任务 | `16ab74a03c364bd7`（done/0，96s） | `84eb2793754b4ccd`（业务 PASS；qrun 状态见 §4.2） |

补充说明：
- 950 默认展开模式为 `CCU_SCHED`；**所有用例显式加 `-a aicpu_ts`**，否则不会走本次验证的 AICPU 对称路径。
- `build.sh --pkg` 只产 host 包；驱动签名校验针对 `opp/built-in/op_impl/aicpu/kernel/aicpu_hccl.tar.gz`。本验证采用：
  - host：当前分支构建的 `libhccl.so`（md5 `eb871521440603e6bb5e9ba6a7ee0e89`，与 `build/src/libhccl.so` 一致）；
  - device：官方已签名 9.3.0 AICPU 包（`aa55aa55` ESBC 头，md5 `69d07a983b6600eaecf889af82dc97d2`）。
  - 因此 **host 侧 cost model/savedB 是当前分支代码；device 侧是官方签名包**。若需要验证分支的 device 侧代码，需提供机器可用的 custom sign script/key。

---

## 2. CheckerL2 验证结果（check）

### 2.1 总览

| 阶段 | 矩阵 | 结果 |
|---|---|---|
| Phase 1 | 118（8 rank） × {AGV, Reduce} × {1K, 64K} × {非对称, `-m 1`} | 8/8 `All Success` |
| Phase 2 | 128（16 rank） × {AGV, Reduce} × {1K, 64K} × {off, on} + 4 个强制 Parallel Reduce | 12/12 `All Success` |
| Phase 3 | 128 × {AGV, Reduce} × 1M × {off, on} + 强制 Parallel 1M + 强制 SoleNHR 1K | 8/8 `All Success` |
| **合计** | 28 个用例 | **28/28 `All Success`（Total Op: 2, Big Graph: 1）** |

> hccl_vm 未装 `@runner` 时，hccl_test 自身打印的 `check result failed` 是「数据不复放」的预期现象；权威结论以
> `[HCCL-VM-CHECKER][CHECKER_RUN_SUMMARY] All Success` 为准。

### 2.2 关键系数断言

**AGV**

| 场景 | `symZeroCopy` | B | savedB | effB |
|---|---|---|---|---|
| 118/128 非对称 | 0 | `5.714286e-12`（8 卡）/ `1.144e-11`（16 卡） | `5.0e-12` / `1.071e-11` | `= B`（不扣减） |
| 118 对称 | 1 | `5.714286e-12` | `5.0e-12` | `7.142858e-13 = B/8` |
| 128 对称 | 1 | `1.144e-11` | `1.071e-11` | `7.14e-13 = B/16` |

即 N 卡省 N−1 份、保留 1 份。运行时日志：
`InsV2AllGatherVSoleExecutor ... symmetric memory enabled, loopTimes[1]`。

**Reduce**

| 场景 | 选中算法 | 系数 / 运行时 |
|---|---|---|
| 118 单级 | `AicpuReduceSoleMesh` | `savedB=0`、`effB=B`（单级 Reduce 不走对称，符合 deterministic 否决） |
| 128 1K/64K 自然 | `AicpuReduceSoleMesh` | `savedB=0`；`symZeroCopy` 有 0/1，但算法未注册 sym |
| 128 1M 自然 | `AicpuReduceSoleNHR` | `B=1.428571e-12`、`savedB=7.142857e-13`；off `effB=B`，on `effB=B/2`；`ReduceSoleExecutor ... symmetric memory enabled` ×32 |
| 128 强制 Parallel | `AicpuReduceParallelMeshNHR` | p0–p5 `savedB=0`；p6/p7 `B=savedB=7.142857e-13`；off `effB=B`，on `effB=0`；`symmetric root skips final LocalCopy` ×2、`enableRemoteMemAccess` ×32 |

强制选路方式：
- `HCCL_ALGO="reduce:parallel{mesh,nhr}"` → `AicpuReduceParallelMeshNHR`；
- `HCCL_ALGO="reduce:sole{nhr}"` → `AicpuReduceSoleNHR`。

---

## 3. 真机 8P 验证结果

任务：`16ab74a03c364bd7`，qrun `done / returncode 0`，运行 96s，8 卡 `0-7`。

| 用例 | 结果 | 关键点 |
|---|---|---|
| AGV 1K 非对称 / 对称 | PASS | `symZeroCopy=0/1`；`effB=B` / `effB=B/8` |
| Reduce 1K 非对称 / 对称 | PASS | 选 `AicpuReduceSoleMesh`，`savedB=0` |
| AGV 1M 非对称 / 对称 | PASS | 同 1K；对称 `effB=B/8` |
| Reduce 1M 非对称 / 对称 | PASS | 选 `AicpuReduceSoleMesh`/`TwoShot`，`savedB=0` |

关键证据：
- AGV 对称：`B=5.714286e-12`、`savedB=5.0e-12`、`effB=7.142858e-13 = B/8`；
- 运行态：对称用例 HCOMM `RegisterSymmetricMemoryResource success`，device 侧
  `aicpu_scheduler` 日志 `FillChannelSymWinPeerAddrs GetSymWinRemoteMem success`（每个 device 日志 28 次）；
  非对称用例无这些日志；
- 选路：AGV 均为 `AicpuAllGatherVSoleMesh`；Reduce 单级为 `AicpuReduceSoleMesh` / `TwoShot`。

结果目录：`/data/l00841484/hccl_validation/results/20261203_205808/`（`summary.tsv`、8 个用例日志、337M plog）。

---

## 4. 真机 16P 验证结果（Reduce 重点）

任务：`84eb2793754b4ccd`；拓扑 master `172.16.0.181` + peer `172.16.0.136`，`topoLevelNums=2`。

### 4.1 业务结果：8/8 PASS

脚本在 2026-12-04 09:37:45 打印 `VALIDATION_RESULT=PASS total=8 failed=0`；
8 个用例全部 `check_result: success`：

| 用例 | 结果 | 选中算法 | 关键点 |
|---|---|---|---|
| Reduce 1K 非对称/对称 | PASS | `AicpuReduceSoleMesh` | `savedB=0`（该算法未注册 sym） |
| **Reduce 1M 非对称** | PASS | `AicpuReduceSoleNHR` | `B=1.428571e-12`、`savedB=7.142857e-13`、`effB=B` |
| **Reduce 1M 对称 `-m 1`** | PASS | `AicpuReduceSoleNHR` | `savedB=B/2`、`effB=7.142857e-13 = B/2` |
| AGV 1K/1M 非对称/对称 | PASS | `AicpuAllGatherVSoleMesh` | 非对称 `B=1.142857e-11`、`savedB=1.071429e-11`、`effB=B`；对称 `effB=7.142854e-13 = B/16` |

Reduce Parallel 候选（1M 未选中，系数已验证）：p0–p5 `savedB=0`；p6/p7 `B=savedB=7.142857e-13`，
对称 `effB=0`、非对称 `effB=B`。

**跨节点对称路径已生效**：device 日志 `FillChannelSymWinPeerAddrs` 命中 `remoteRank[0..15]`，
包含 peer 的 8–15 rank；symon/symoff 用例均数值 `success`。

### 4.2 qrun 任务状态说明

qrun `show` 显示 `failed / returncode -15`，原因是收尾时 **peer 的占位 sleep 脚本被 qrun SIGTERM**，
不是用例失败；业务脚本已正常打印 `VALIDATION_RESULT=PASS`。

若需要 qrun 状态干净地变为 `done`，可把 peer 分支改为：
- master 在用例结束后通过 SSH 在 peer 写一个 marker 文件；
- peer 轮询到 marker 后 `exit 0`，再让 master 退出。

### 4.3 16P 首轮失败与修复（工程记录）

首轮 16P 任务 `b772457fbf1d41e2` 失败，现象：
`aclrtGetSocName failed` → `hccl_test` 判定非 950 新代 SoC → `-a aicpu_ts` 被判非法（`invalid option -- 'a'`）。

根因：跨节点 MPI 的远程 rank 只通过 `-genv` 拿到 `LD_LIBRARY_PATH`，没有 source CANN 的完整环境。
修复：新增每 rank 启动 wrapper `run_hccl_test.sh`（先 `source set_env.sh`，再 `exec` hccl_test）；
修复后 `mpirun -n 16 ... wrapper all_gatherv_test --help` 返回 16 条 USAGE、0 个非法选项、0 个 SoC 失败。

---

## 5. 结论与遗留风险

### 5.1 结论

1. **savedB 建模与扣减正确**：
   - AGV：非对称 B= N 份本地拷贝，对称省 N−1 份、保留 1 份（8P `effB=B/8`，16P `effB=B/16`）；
   - Reduce SoleNHR：对称省 PostCopy，`savedB=B/2`、`effB=B/2`；
   - Reduce Parallel：p0–p5 清零，p6/p7 计入 root 全量回拷 `finalCopyB`，对称 `effB=0`。
2. **数值正确**：CheckerL2 28/28 All Success；真机 8P/16P 各 8/8 `check_result: success`。
3. **运行时路径正确**：设备侧日志确认对称窗口注册、跨节点远端地址解析（`remoteRank[0..15]`）正常。

### 5.2 遗留风险

- **device 侧代码非当前分支**：受签名限制，AICPU 包使用官方已签名 9.3.0；如需验证分支 device 侧执行器/模板，需提供 custom sign script/key。
- **性能未评估**：`-n 1 -w 0` 的耗时包含初始化，不能作为性能结论；需要单独做 warmup + 多轮 profiling。
- **参数覆盖有限**：仅 `int32/sum/root=0`、1K/1M；其他 dtype、reduceOp、root、非均衡 counts 未覆盖。
- **规模**：最大 16P（2×8）；更大规模、多级 CLOS 未覆盖。
- **RSV/Scatter**：不在本 owner 范围，未纳入本报告结论。

---

## 6. 复现命令（摘要）

### CheckerL2（113）

```bash
cd /mnt/map/cassie/hcomm_symcost/test/hccl_vm
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export HCCL_CODE_HOME=/mnt/map/cassie/hccl_symcost_v2
export HCOMM_CODE_HOME=/mnt/map/cassie/hcomm_symcost
bash build_pkg.sh --install hccl
bash /mnt/map/cassie/run_phase1.sh   # 118
bash /mnt/map/cassie/run_phase2.sh   # 128 + 强制 Parallel
bash /mnt/map/cassie/run_phase3.sh   # 1M + 强制 SoleNHR
python3 /mnt/map/cassie/parse_cases.py
```

### 真机 8P（60.204.77.155:18880）

```bash
cd /data/l00841484
export CANN_ENV=/data/l00841484/Ascend/cann/set_env.sh
export HCCL_TEST_BIN=/data/l00841484/Ascend/cann-9.3.0/tools/hccl_test/bin
export MPI_BIN=/data/l00841484/mpich/bin/mpirun
qrun run --num-cards 8 --timeout 300 --name agv-reduce-sym --detach -- \
  bash /data/l00841484/hccl_validation/run_agv_reduce_qrun.sh
```

### 真机 16P（同一 master 提交）

```bash
qrun run --topology /data/l00841484/hccl_validation/topology-16p.yaml \
  --timeout 600 --name agv-reduce-16p --detach -- \
  bash /data/l00841484/hccl_validation/run_agv_reduce_16p.sh
```

---

## 附录：证据索引

| 证据 | 位置 |
|---|---|
| CheckerL2 28 用例 summary | `/mnt/map/cassie/cases_v2/summary.tsv` |
| CheckerL2 逐用例日志 | `/mnt/map/cassie/cases_v2/*.log` |
| 真机 8P summary | `/data/l00841484/hccl_validation/results/20261203_205808/summary.tsv` |
| 真机 16P summary | `/data/l00841484/hccl_validation/results16p/20261204_093555/summary.tsv` |
| 真机 16P 脚本/wrapper | `/data/l00841484/hccl_validation/run_agv_reduce_16p.sh`、`run_hccl_test.sh` |
| 16P 拓扑 | `/data/l00841484/hccl_validation/topology-16p.yaml`（600） |
| host lib md5 | `eb871521440603e6bb5e9ba6a7ee0e89` |
| AICPU 官方签名包 md5 | `69d07a983b6600eaecf889af82dc97d2`（`aa55aa55` ESBC） |
