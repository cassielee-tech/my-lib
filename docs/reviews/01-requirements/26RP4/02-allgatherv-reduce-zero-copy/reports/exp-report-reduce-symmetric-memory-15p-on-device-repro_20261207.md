# Reduce 对称内存 15P(8+7) 真机复现实验报告

> 口径：**qrun 真机（Ascend 950DT × 2 节点，8+7=15 rank）** 为主；**HCCL-VM（x86 仿真 / CheckerL2）** 为对照。
> 日期：2026-12-07；平台：qrun 集群登录 `60.204.77.155:18880`，账号 `l00841484`。
> 结论先行：**GCD=1 → 回退 `AicpuReduceSoleNHR` 符合预期；`-m 1` 本身就会把算子 send/recv 放进对称窗口；测试“无法开启对称内存”是设备侧 enable 日志缺失造成的误判，不是算法回退。`-a aicpu_ts` 只决定引擎，不影响 buffer 是否在窗口。**

## 1. 背景

- 测试原始口径：HCCL-VM（`cluster_qqtest.yaml`，2 server、单 super node、Ascend950DT_9582），CANN `20261201_000024240`（12 月 1 号包），`reduce_test -d fp32 -b/-e 268435456 -n 1 -w 0 -m 1 -f 2 -o sum -r 0 -c 0`，15 rank。
- 测试日志确认：`level0Topo=1(MESH_1D)`、`topoLevelNums=2`、`netInstNumOfLayer[2,1,1]`、`localNetInsSizeOfLayer[7,15,15]`、`Level1Nhr=true`、选 `AicpuReduceSoleNHR`。
- 12 月 1 号包（9.3.0 分支 ≈ `f27ae24a7`）**没有** `symmetric memory enabled` 日志（12 月 2 日 `e46ac4f0`/`5672544d` 才加入），因此“日志缺失”不能证明未开启。

## 2. 环境与代码身份

| 项 | 值 |
|---|---|
| 平台 | Ascend 950DT，aarch64，2 节点 × 8 卡（qrun 16P 拓扑） |
| 节点 | master `172.16.0.181:18880` + peer `172.16.0.136:22` |
| CANN | `/data/l00841484/Ascend/cann-9.3.0` |
| host lib | `hccl_symcost_v2 @ afc47735`，`libhccl.so` md5 `eb871521440603e6bb5e9ba6a7ee0e89`（含 enable 日志） |
| AICPU 包 | 官方已签名 9.3.0（`aa55aa55`，11-26，**早于 12-02 enable 日志**） |
| mpich | `/data/l00841484/mpich/bin/mpirun` |
| 结果目录 | `/data/l00841484/hccl_validation/results15p/20261207_141024/` |

## 3. 用例设计

| 用例 | 引擎 | 对称 | 校验 | 数据量 |
|---|---|---|---|---|
| g1_replicate_c0 | 环境 `AI_CPU`，不带 `-a` | `-m 1` | `-c 0` | 256MB |
| g2_aicpu_sym_c1 | `-a aicpu_ts` | `-m 1` | `-c 1` | 256MB |
| g3_aicpu_nosym_c1 | `-a aicpu_ts` | `-m 0` | `-c 1` | 256MB |
| g4_aicpu_sym_1m_c1 | `-a aicpu_ts` | `-m 1` | `-c 1` | 1MB |

## 4. 结果

### 4.1 执行状态

| 任务 | 说明 | 结果 |
|---|---|---|
| `abed448047994438` | 首提 15P，peer `/data` 非共享盘、脚本未同步 | qrun `failed rc=125`（peer `rc=127`） |
| `e60fa0efef234b2e` | 修复后 15P | 业务 4/4 PASS；qrun `failed/-15`（peer 收尾） |
| `540b0b50a5c84fad` | 复跑 | 业务 4/4 PASS；qrun `failed/-15` |
| `017b13ef2bfc46ab` | marker 复跑（本报告采用 `20261207_141024`） | 业务 4/4 PASS；`remote_state=done/rc0`，master `-15`（qrun 收尾） |

### 4.2 逐用例结果（`20261207_141024`）

| 用例 | 结果 | 引擎 | input / output | 对称窗口 | 入口探针 | symZeroCopy |
|---|---|---|---|---|---|---|
| g1_replicate_c0 | PASS(NULL) | AICPU_TS | `0x124000000000` / `0x124010000000` | `0x124000000000` size 512MB，**覆盖** | 成功 | 1 |
| g2_aicpu_sym_c1 | PASS(success) | AICPU_TS | `0x124000000000` / `0x124010000000` | `0x124000000000` size 512MB，**覆盖** | 成功 | 1 |
| g3_aicpu_nosym_c1 | PASS(success) | AICPU_TS | `0x120065800000` / `0x120080000000` | **无窗口** | **失败 ×16（预期）** | 0 |
| g4_aicpu_sym_1m_c1 | PASS(success) | AICPU_TS | `0x124000000000` / `0x124000100000` | `0x124000000000` size 2MB，**覆盖** | 成功 | 1 |

- 全部用例选中 `AicpuReduceSoleNHR`；`level0Topo=1(MESH_1D)`、`topoLevelNums=2`、`level0Symmetric=0`、`Level1Nhr` 命中 → **非对称 8+7、GCD=1、选路回退 SoleNHR**（符合预期）。
- **唯一**的 `does not support symmetric memory, ret[0]` 来自 g3（`-m 0`）：没有注册对称窗口，回退是设计行为（8 个本端 PID × 2 次 = 16 行）。
- g1 即使**不带 `-a aicpu_ts`**，`opExecuteConfig` 仍是 `AICPU_TS`（环境 `HCCL_OP_EXPANSION_MODE=AI_CPU` + CCU 参数回退），且 input/output 落在窗口内、探针成功、`symZeroCopy=1`。
- `symmetric memory enabled` 计数为 **0**：因为**设备侧 AICPU 包是官方 9.3.0（11-26）**，没有 12-02 才加入的 enable 日志；host 侧为当前分支。
- 设备侧 `FillChannelSymWinPeerAddrs success` = 640，说明对称窗口地址已回填。

## 5. 源码机制（hccl_test `-m` / `-a` 的真实语义）

文件：`/data/l00841484/Ascend/cann-9.3.0/tools/hccl_test/common/src/hccl_test_common.cc`

1. **`-m 1` 直接决定 buffer 来自窗口** —— `alloc_hccl_send_recv_buffer`（约 L1252）：
```cpp
} else if (enable_symmetric_memory) {
    send_buff = vir_ptr;                                  // 窗口基址
    recv_buff = (void*)((uintptr_t)vir_ptr + send_bytes); // 窗口内
}
```
2. **窗口即注册的那块** —— `register_symmetric_memory`（约 L1397）：
```cpp
hccl_mem_alloc(reserve_size, &vir_ptr, &symmetric_handle);
HcclCommSymWinRegister(hccl_comm, vir_ptr, reserve_size, &sym_win, 1);
```
3. **`-a` 只改引擎** —— L40-41：`AICPU_TS=2`、`CCU_SCHED=6`；L706 默认 `CCU_SCHED`；`config.hcclOpExpansionMode = accelerator_config`。**`-a` 不参与 buffer 分配。**

结论：`-m 1` → send/recv 在窗口内；`-a aicpu_ts` → 只把引擎从默认 CCU_SCHED 改为 AICPU_TS。二者正交。

## 6. 结论

1. **GCD=1 → 回退 `AicpuReduceSoleNHR`、且不报错：符合预期**（软过滤，非错误）。
2. **`-m 1` 确实把 send/recv 放进对称窗口**：g1/g2/g4 host 侧探针成功、`symZeroCopy=1`、引擎 AICPU_TS。“缺 `-a` 导致 buffer 不在窗口”不成立。
3. **“无法开启对称内存”目前没有证据支持**：探针失败只出现在 `-m 0` 对照；`symmetric memory enabled` 缺失是**设备侧官方包版本早于日志提交**，不是算法回退。
4. **执行期是否真正消费对称仍未被直接观测**：设备包无模板 data-path 日志；需同分支 device 包（custom sign）或补 device 侧日志确认。
5. **HCCL-VM 测试**（窗口完整覆盖 output `0x8000000010000000`）同样应为“已开启”，缺的只是 12 月 1 号包的 enable 日志。

## 7. 建议

- **工具文档**：`hccl_test -m` HELP 建议明确“注册对称窗口并把 send/recv 指向窗口；引擎需 AICPU_TS；不满足回退 CCL（不报错）”。
- **可观测性**：`RefreshSymmetricMemory` 的每个 `supportSymmetricMemory=false` 分支补 INFO（level0Topo/engine/版本/窗口有效性/命中门禁），避免“没日志=没开启”。
- **版本对齐**：用与本分支同版本的 device AICPU 包（custom sign）复跑，才能观测/验证执行期对称消费。
- **测试用例**：`-m 1` 与 `-m 0` 成对出现，报告中明确 `-m 0` 的 `ret[0]` 属预期。

## 8. 未覆盖 / 限制

- HCCL-VM 精确复现受限于：本机未安装 `hccl-vm`，且缺 `cmake`/`boost`/`ibverbs` 与 root；测试的 `hccl_vm_install` 与 CCL_QQTest 用例在另一台机器（`dwx1122116`）上，本次不可达。
- 15P 真机业务 PASS，但 qrun 终态为 peer 收尾 artifact（failed/-15），已注明。
- 执行期 device 侧对称消费未直接观测（官方 device 包无 enable 日志）。
- 未评估性能（`-n 1 -w 0` 仅功能）。

## 9. 复现命令

```bash
# 15P（先在 master 生成，并 rsync 到 peer；peer /data 非共享）
rsync -a /data/l00841484/hccl_validation/{run_reduce_sym_15p.sh,hostfile_15p,topology-15p.yaml} \
  l00841484@172.16.0.136:/data/l00841484/hccl_validation/
qrun run --topology /data/l00841484/hccl_validation/topology-15p.yaml \
  --timeout 600 --name red-sym-15p-v2 --detach -- \
  bash /data/l00841484/hccl_validation/run_reduce_sym_15p.sh
```
