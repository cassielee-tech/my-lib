# Reduce 16P root=7 对称内存复现实验报告

> 口径：**qrun 真机（Ascend 950DT，2 节点 × 8 卡 = 16P）** 为主；原始测试为 **HCCL-VM（x86 模拟 / CheckerL2）**，两者口径不同，结论分别标注。
> 日期：2026-12-07；平台：qrun 集群登录 `60.204.77.155:18880`，账号 `l00841484`。
> 结论先行：**“root=7（非 0 root 落点）无法开启对称内存”在真机 16P 上未复现。root=0 与 root=7 的对称内存证据完全一致；是否开启只取决于 `-m 1` 是否把算子 send/recv 缓冲纳入对称窗口，与 root 位置无关。**

## 1. 背景与原始测试配置

测试提供的 HCCL-VM 复现脚本（x86_64 + Ascend950DT_9582，CANN `20261201_000024240`）：

```bash
hccl-vm start cluster_qqtest.yaml --check-only --kpoolsize 64G
hccl-vm mock-comm hccl_alogtithm_hccl_test_AI_CPU_AICPU_SYM_MEM_asm4_0003
mpirun -np 16 reduce_test -d fp32 -b 67108872 -e 67108872 -n 1 -w 0 -m 1 -f 2 -o sum -r 7 -c 0
hccl-vm plugin run @checker
```

环境：`HCCL_ALGO="reduce:sole{nhr}"`、`HCCL_OP_EXPANSION_MODE="AI_CPU"`、`ASCEND_GLOBAL_LOG_LEVEL=1`；拓扑 `2 servers / 1 super node`、16 rank；选中 `AicpuReduceSoleNHR`、`level0Topo=1(MESH_1D)`、`topoLevelNums=2`、`level0PcieMix=0`。

测试结论为“root=7 无法开启对称内存”。本实验在真机同语义场景下复核 root=0/7 与 sym on/off。

## 2. 环境与代码身份

| 项 | 值 |
|---|---|
| 平台 | Ascend 950DT，aarch64，Huawei Cloud EulerOS 3.0，2 × 8 卡 |
| 节点 | master `172.16.0.181` + peer `172.16.0.136`（qrun topology） |
| CANN | `/data/l00841484/Ascend/cann-9.3.0` |
| host lib | `hccl_symcost_v2`（costmodel 分支），`libhccl.so` md5 `eb871521440603e6bb5e9ba6a7ee0e89`（master/peer 一致） |
| AICPU 包 | 官方已签名 9.3.0，`aicpu_hccl.tar.gz` 头 `aa55aa55` |
| mpich | `/data/l00841484/mpich/bin/mpirun` |
| hccl_test | `/data/l00841484/Ascend/cann-9.3.0/tools/hccl_test/bin/reduce_test` |
| qrun 任务 | 第 1 轮 `6c243070fa8647fa`；第 2 轮 `9e9448197fed4d8c`（均业务 PASS；qrun 终态 failed/-15 属多机收尾 artifact，见 §6） |
| 结果目录 | `/data/l00841484/hccl_validation/results16p_root7/20261207_150424/` |

## 3. 用例矩阵

固定：`reduce_test`、16 rank、`-n 1 -w 0 -f 2 -a aicpu_ts -p 8`、`HCCL_ALGO=reduce:sole{nhr}`、`HCCL_OP_EXPANSION_MODE=AI_CPU`。

| 用例 | root | sym | check | size | 目的 |
|---|---|---|---|---|---|
| g1_root7_sym_c0 | 7 | `-m 1` | `-c 0` | 67108872 | 严格复刻测试 |
| g2_root7_sym_c1 | 7 | `-m 1` | `-c 1` | 67108872 | root=7 + 正确性 |
| g3_root0_sym_c1 | 0 | `-m 1` | `-c 1` | 67108872 | root 对照 |
| g4_root7_nosym_c1 | 7 | `-m 0` | `-c 1` | 67108872 | 对称关闭基线 |
| g5_root7_sym_1m_c1 | 7 | `-m 1` | `-c 1` | 1048576 | 小包 sanity |

## 4. 结果

### 4.1 业务结果：5/5 PASS

| 用例 | 结果 | check | 选中算法 | sym 运行时证据 | symZeroCopy |
|---|---|---|---|---|---|
| g1_root7_sym_c0 | PASS | `-c0` | AicpuReduceSoleNHR | FillChannel=112，handles[1] | 1 |
| g2_root7_sym_c1 | PASS | success | AicpuReduceSoleNHR | FillChannel=224，handles[1] | 1 |
| g3_root0_sym_c1 | PASS | success | AicpuReduceSoleNHR | FillChannel=224，handles[1] | 1 |
| g4_root7_nosym_c1 | PASS | success | AicpuReduceSoleNHR | FillChannel=0，handles[0] | 0 |
| g5_root7_sym_1m_c1 | PASS | success | AicpuReduceSoleNHR | FillChannel=224，handles[1] | 1 |

### 4.2 关键证据：root=0 与 root=7 完全一致

```
g2_root7_sym_c1: root[7] input=0x124000000000 output=0x124004000008
                 probe_fail=0  FillChannel=224  handles[1]  symZeroCopy=1
g3_root0_sym_c1: root[0] input=0x124000000000 output=0x124004000008
                 probe_fail=0  FillChannel=224  handles[1]  symZeroCopy=1
g4_root7_nosym_c1: root[7] input=0x120065800000 output=0x120069a00000
                 probe_fail=16(ret[0])  FillChannel=0  handles[0]  symZeroCopy=0
```

- `-m 1` 时，算子 input/output 直接落在对称窗口内（`0x124000000000` / `0x124004000008`，窗口 tag `addr_20066087206912_size_134217744` ≈ 128MB），`CheckAndSetSymmetricMemory` 无失败，`FillChannelSymWinPeerAddrs` 成功 224 次，`hasSymmetricMemHandles[1]`。
- `-m 0` 时，算子缓冲在普通地址（`0x120065800000` / `0x120069a00000`），`CheckAndSetSymmetricMemory ... does not support symmetric memory, ret[0]` ×16，`FillChannel=0`，`handles[0]`。
- 小包 g5（1M）窗口 `size_2097152`，同样 `handles[1]`、`FillChannel=224`。

**判据说明**：本机安装的 `libhccl.so`（md5 `eb87...`）**不含** `symmetric memory enabled` 日志（所有 sym-on 用例该日志均为 0），因此不能以该日志缺失判定“未开启”。运行时 `FillChannelSymWinPeerAddrs > 0` 只在 `supportSymmetricMemory_ == true` 时才会出现，配合 `hasSymmetricMemHandles[1]` 与 `symZeroCopy=1` 构成“已开启”的确凿证据。

## 5. 根因判定

1. **root 不参与对称内存门禁**：`IsReduceOpSymMemAllowed` / `IsReduceOpSymMemDeterministic` / `RefreshSymmetricMemory` / `CheckAndSetSymmetricMemory` 均不读 root；root=0 与 root=7 的运行时证据逐项一致。
2. **是否开启只取决于对称窗口是否覆盖算子缓冲**：
   - `-m 1`：hccl_test 把 send/recv 缓冲纳入对称窗口 → 探测成功 → 对称开启（root=0/7 均开启）。
   - `-m 0`：无窗口 → `ret[0]` 空窗口 → 回退非对称。
3. **原始 HCCL-VM 日志的“未开启”是观测口径 artifact**：VM 日志中 `CheckAndSetSymmetricMemory` 无失败、窗口覆盖 output，门禁满足；12-01 包缺 `symmetric memory enabled` 日志（12-02 才补），导致把“没日志”误判为“没开启”。与 root 无关。

结论：**不符合“root=7 导致无法开启”的预期；该现象不是 root 引起的，真机 16P 上 root=7 对称内存正常开启。**

## 6. 脚本改进记录（自动分析→改进）

- **第 1 轮** `6c243070fa8647fa`：业务 5/5 PASS，qrun `failed/-15`。原因：peer 端 `QRUN_JOB_ID` 与 master 不同，且 `/data` 非共享盘，peer 永远看不到 master 写的 marker，被 qrun 取消。
- **改进**：marker 改为固定名，master 先清理两端旧 marker，结束时通过 SSH 在 peer 写 marker；peer 每 2s 轮询并 `exit 0`。
- **第 2 轮** `9e9448197fed4d8c`：peer 已 `marker seen; peer exit 0`，但 qrun 仍为 `failed/-15` —— qrun 在 peer 正常退出后执行 `stopping local command`，把仍在收尾的 master 记为 -15。属 **qrun 多机编排收尾 artifact**，业务结果以 `summary.tsv`（5/5 PASS）为准。
- 两次运行结果一致，复现性成立。

## 7. 未覆盖 / 限制

- 原始 HCCL-VM（x86 CheckerL2）无法在 950DT aarch64 集群原样运行；本报告为**同语义真机口径**，不是 CheckerL2 大图校验。
- `-n 1 -w 0` 仅功能验证，不作性能结论。
- 仅覆盖 fp32/sum、64MB/1M、root=0/7；未覆盖其他 dtype/规约/规模。
- `symmetric memory enabled` 日志在本机 lib 中缺失，已用 `FillChannel`/`handles`/`symZeroCopy` 替代判据。

## 8. 复现命令

```bash
# 上传脚本（master + peer）
scp -P 18880 run_reduce_root7_16p.sh l00841484@60.204.77.155:/data/l00841484/hccl_validation/
ssh -p 18880 l00841484@60.204.77.155 \
  'rsync -a -e "ssh -i /data/l00841484/.ssh/id_ed25519" \
   /data/l00841484/hccl_validation/run_reduce_root7_16p.sh l00841484@172.16.0.136:/data/l00841484/hccl_validation/'

# 提交（必须经 qrun）
ssh -p 18880 l00841484@60.204.77.155 'cd /data/l00841484 && \
  qrun run --topology /data/l00841484/hccl_validation/topology-16p.yaml \
  --timeout 600 --name red16p-root7-sym --detach -- \
  bash /data/l00841484/hccl_validation/run_reduce_root7_16p.sh'

# 轮询与取结果
qrun show <JOB_ID>; qrun logs <JOB_ID>
```

## 9. 产物

- 脚本：`scripts/run_reduce_root7_16p.sh`
- 本地归档：`reports/artifacts_20261207_root7_16p/`（`summary.tsv`、`evidence.txt`、`analysis*.txt`、逐用例 `g*.log`）
- 远端结果：`/data/l00841484/hccl_validation/results16p_root7/20261207_150424/`（含 plog）
