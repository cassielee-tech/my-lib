# 对称内存 costmodel 用例 00031（Reduce ParallelNHRNHR 16P）CheckerL2 复现结论

- 日期：2026-12-10
- 机器：`113.46.22.127:113`（aarch64，Huawei Cloud EulerOS 2.0，320 核 / 2TB）
- 代码：`cann/hccl` 分支 `9.3.0` @ `12314225`（clone 自 gitcode）；`cann/hcomm` @ `7e1e47ba`（hccl_vm 工具）
- 口径：**CheckerL2（hccl-vm）**，非 NPU 真机（本机只有 Ascend910，无 950）
- 结论：**CI 失败稳定复现**，失败签名与 CI 完全一致（`ErrorCode: 102`、`notifyId=4194306`、`blockedWaitNodeCount=15`、`Total Op: 1 / Big Graph: 1`）。仅「强制 `AicpuReduceParallelNHRNHR` + 对称内存 `-m 1`」组合触发；非对称同算法 `All Success`；对称下自然选路 `AicpuReduceParallelMeshNHR` 也 `All Success`。问题落在对称 final-AG（root 直写 / 跳过终局 LocalCopy）路径的 Record/Wait 顺序。

---

## 1. 环境与构建

| 项 | 值 |
|---|---|
| CANN | 9.3.0，`ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.3.0` |
| hccl 构建 | `HCCL_CODE_HOME=verify_00031/hccl`；`build_pkg.sh --install hccl`（`ENABLE_CLANG_TIDY_CHECK=off`） |
| 安装前 libhccl md5 | `82486d78f18ff293d649b716c883bce4`（2026-12-03 symcost_v2 构建） |
| 安装后 libhccl md5 | `6245952867a67d425f1b012044db15fc`（9.3.0 @ 12314225） |
| 备份 | `/mnt/map/cassie/verify_00031/toolkit_bak/`（libhccl*.so* + include/hccl + pkg_inc/hccl + ascend_package_load.ini） |
| 拓扑 | `config/topo_meta/128.yaml`：pod=1、server=2、rank=16；`topoLevelNum=2`、`level0Symmetric=1`、`level1Symmetric=1` |
| 算法属性 | `AicpuReduceParallelNHRNHR, minTopoLevelNum=2, maxTopoLevelNum=3, isSupportSymmetricMemory=1` |

> 说明：9.3.0 的 `AicpuReduceParallelNHRNHR` 为 `min=2,max=3`，因此 2 级 16P 拓扑即可命中；113 上原有的 symcost_v2 安装包为 `min=3,max=3`，会把该算法硬过滤，这是此前复跑“All Success 假阳性”的根因。

## 2. 复现矩阵（hccl 9.3.0）

用例参数：`reduce_test -d fp16 -b 64M -e 64M -o sum -r 0 -w 0 -n 1 -m <M> -a aicpu_ts -f 2 -c 0`；`HCCL_ALGO=reduce:parallel{nhr,nhr}`（FORCE=1 时）。

| 用例 | `-m` | 强制算法 | 实际算法（16/16 rank） | Checker 结果 | 102 次数 | sym 注册 |
|---|---|---|---|---|---|---|
| T01 | 1 | 是 | AicpuReduceParallelNHRNHR | **Failed (1,1)** | 4 | 16 |
| T02 | 0 | 是 | AicpuReduceParallelNHRNHR | All Success (1,1) | 0 | 0 |
| T03 | 1 | 否 | AicpuReduceParallelMeshNHR | All Success (1,1) | 0 | 16 |
| T04 | 1 | 是 | AicpuReduceParallelNHRNHR | **Failed (1,1)** | 4 | 16 |
| T05 | 1 | 是 | AicpuReduceParallelNHRNHR | **Failed (1,1)** | 4 | 16 |
| T06（1M） | 1 | 是 | AicpuReduceParallelNHRNHR | **Failed (1,1)** | 4 | 16 |
| T09 | 1 | 是 | AicpuReduceParallelNHRNHR | **Failed (1,1)** | 4 | 16 |
| T11 | 1 | 是 | AicpuReduceParallelNHRNHR | **Failed (1,1)** | 4 | 16 |

- 主用例重复 6 次，**6/6 稳定失败**；1M 数据量同样失败 → 与数据量/loop 次数无关。
- 成功对照组说明：非对称路径与同族 `ParallelMeshNHR` 对称路径均正常。

## 3. 关键日志

```
[ErrorCode: 102] Cross-rank Record/Wait matching is stuck. Some Wait tasks are still blocked,
but no new cross-rank Record task can unblock them, firstBlockedWaitNode=[TaskWaitAICPU]
node=165, device=1, rank=0, stream=<11~32 非固定>, protocol=INVALID,
notify={recordDevice=1, waitDevice=1, notifyId=4194306}, blockedWaitNodeCount=15
[HCCL-VM-CHECKER][CHECKER_RUN_SUMMARY] Failed (Total Op: 1, Big Graph: 1)
```

与 CI 日志对比：

| 项 | CI（2026-12-09） | 本次（9.3.0） |
|---|---|---|
| 错误码 | 102 GRAPH_DEADLOCK | 相同 |
| firstBlockedWaitNode | node=171, device=1 | node=165, device=1 |
| notifyId | 4194306 | 4194306 |
| blockedWaitNodeCount | 15 | 15 |
| 汇总 | Failed (Total Op: 1, Big Graph: 1) | 相同 |
| stream | 22 | 11~32（线程到流映射非确定） |

节点号/流号的小差异来自 hccl 版本与线程调度；错误语义与阻塞规模完全一致。

## 4. 定位分析

失败点：`hcomm/test/hccl_vm/src/plugin/checker/src/framework/task_graph_generator_v3/task_graph_generator_v3.cc:1087`
`AddInterRankNotifyEdges()` 的跨 rank Record/Wait 匹配阶段。

在失败点插桩（仅服务器实验副本，已还原）得到：

1. **stuck 队列 15 个节点全部是 `TaskWaitAICPU`**，其中混合本地 wait（`protocol=INVALID`）与跨 rank wait（`protocol=SDMA`，如 `srcDevice=8→waitDevice=1`）。
2. 依赖链示例（设备 1）：
   `n165(wait 4194306) ← n164(record) ← n17(wait 4194310) ← n16(wait 4194309) ← n131(record) ← n130(wait 4194313) ← n129(wait srcDevice=2, id=4194324) ← n128(record) …`
   同时设备 2 的 `n295` 等待设备 1 的 `record id=8388628`，形成**跨卡对偶等待**。
3. 多个 record 节点处于“未执行且不在队列中（inQ=0）”状态，其 stream 前驱是队列中的 wait → 遍历无法推进。
4. 对失败时刻的 DAG 做全边（实线 stream 序 + 虚线 notify）强连通分析：**SCC 数为 0**。说明静态图无环，死锁来自 `AddInterRankNotifyEdges` 的动态判定——它要求等待的跨 rank Record 已先执行；而本地 notify 的 FIFO 配对会把 wait 与“实际执行顺序更晚”的 record 配对。

判定：
- 现象是**对称路径特有的 Record/Wait 顺序问题**（`enableRootDirectWrite` / root 跳过终局 LocalCopy 改变了 AG 段的 wait/record 下发次序），不是内存或语义检查误报。
- 是否等同真机死锁：若该配对与实际下发顺序一致，则真机会死锁；若源于 checker 对 notifyId 复用的 FIFO 配对偏差，则为 checker 误报。**需真 950 环境最终判定**；本次按约定只做 CheckerL2 口径。

## 5. 限制

- 113 无 Ascend950，无法真机复核；`-a aicpu_ts` 的 950 路径只能由 hccl-vm 模拟。
- CI 的 `git info commit 7902448c` 在本机所有仓副本中均不存在，本次使用 `9.3.0` HEAD（`12314225`）复现；错误签名一致，但不等同 CI 分支逐 commit 等价。
- device 侧 AICPU 包由 `build_pkg.sh` 从安装包提取，host 侧为本次构建。
- 未覆盖其他 dtype/reduceOp/root、更大规模与 3 级 UBOE 拓扑。

## 6. 复现命令（hccl 9.3.0）

```bash
# 1) 构建并安装（会改写 /usr/local/Ascend，先备份）
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export HCCL_CODE_HOME=/mnt/map/cassie/verify_00031/hccl          # clone -b 9.3.0, HEAD 12314225
export HCOMM_CODE_HOME=/mnt/map/cassie/hcomm_symcost
export ENABLE_CLANG_TIDY_CHECK=off
cd $HCOMM_CODE_HOME/test/hccl_vm && bash build_pkg.sh --install hccl

# 2) 运行（脚本见 /mnt/map/cassie/verify_00031/run_case.sh）
bash run_case.sh T01 ascend950_cluster_32_server_normal 128 16 1 1
# 对照组
bash run_case.sh T02 ascend950_cluster_32_server_normal 128 16 0 1   # 非对称
bash run_case.sh T03 ascend950_cluster_32_server_normal 128 16 1 0   # 不强制选路
```

## 7. 证据索引（113）

| 证据 | 路径 |
|---|---|
| 结果汇总 | `/mnt/map/cassie/verify_00031/summary.tsv` |
| 逐用例日志 | `/mnt/map/cassie/verify_00031/cases/T*.log` |
| DAG dot | `/mnt/map/cassie/hcomm_symcost/test/hccl_vm/hccl_vm_install/data/TaskGraph_*.dot` |
| 运行/构建脚本 | `/mnt/map/cassie/verify_00031/{run_case.sh,build_install.log}` |
| toolkit 备份 | `/mnt/map/cassie/verify_00031/toolkit_bak/` |

> 实验结束后已还原 checker 二进制/manifest/源码补丁，并回滚 toolkit host 库；hccl-vm device 侧通过重建 symcost_v2 包恢复。
