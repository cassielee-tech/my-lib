# qrun 真机实验方法论

> 沉淀自 **AGV/Reduce 对称内存 costmodel** 的 qrun 真机验证（2026-12）。
> 与同目录文档互补：
> - 《需求实验方法论参考》讲远程仿真平台 + 实验设计（校准点/临界点/产物）；
> - 《实验用例设计与脚本写法经验参考》讲 ST/UT/真机用例代码与驱动脚本；
> - **本篇只讲 qrun 真机调度平台**：环境准备、单机 8P、双机 16P、签名、脚本范式与踩坑。

---

## 0. 适用场景与口径边界

| 口径 | 能覆盖 | 不能覆盖 | 成本 |
|---|---|---|---|
| **qrun 真机** | 真实 NPU 执行、真实带宽/时延、真实对称窗口注册、跨节点通信 | 大规模参数矩阵、极端拓扑组合 | 分钟级（排队可能很久） |
| hccl_vm（CheckerL2） | 真实 HCCL 算子代码 + 设备侧符号模拟 + 任务图/语义/内存校验 | 真实带宽、真实注册行为 | 小时级 |
| ST 仿真 | 选路、任务图、内存语义、参数矩阵 | 真实执行 | 分钟级 |

**默认策略**：参数矩阵先用 hccl_vm/ST 铺开；真机只跑「必须真机才能证明」的点（对称窗口、跨节点、确定性、真实数值）。真机结果与仿真结果口径不同，报告必须分别标注。

---

## 1. 环境勘察（连接后一次性完成）

```bash
hostname; uname -m; cat /etc/os-release | head -3
npu-smi info -l | grep "Total Count"        # 本节点卡数
npu-smi info -t board -i 0 | grep -iE "Product Name|Chip Name|Software Version"
cat /usr/local/Ascend/version.info 2>/dev/null
ls -d /usr/local/Ascend/* 2>/dev/null        # 常见：只有 driver，没有 toolkit
command -v qrun && qrun devices | head -20
df -h /data; id; du -sh /data/<账号>
```

关注点：
- **登录节点通常只有驱动，没有 CANN toolkit**；CANN 需用户自己装到 `/data/<账号>`（非 root）。
- 账号必须在 `HwHiAiUser` 组，`/data/<账号>` 有写权限。
- `qrun devices` 的 `runtime_id` 才是设备可见 ID；**不同机器可能不同**，不要假设 0–7。
- 共享机队列可能很长；先看 `qrun list --active`，16P 与 8P 共用严格 FIFO。

---

## 2. CANN 私有安装（非 root）

CANN 包可从华为 CANN run 镜像取（目录按日期 tag 组织）：

```text
https://mirror-centralrepo.devcloud.cn-north-4.huaweicloud.com/artifactory/cann-run-mirror/software/master/
```

1. 列出 tag，进入最新 tag，按 SoC 选包：
   - `Ascend-cann-toolkit_<ver>_linux-aarch64.run`
   - 对应 SoC 的 ops 包（如 `Ascend-cann-950-ops_...`，按需）
2. 下载并安装到私有目录：

```bash
mkdir -p /data/<账号>/pkg /data/<账号>/Ascend
curl -L -o /data/<账号>/pkg/toolkit.run "<toolkit-url>"
chmod +x /data/<账号>/pkg/toolkit.run
/data/<账号>/pkg/toolkit.run --install --install-path=/data/<账号>/Ascend --quiet
source /data/<账号>/Ascend/cann/set_env.sh
echo $ASCEND_HOME_PATH
```

3. 校验布局：`$ASCEND_HOME_PATH/lib64 -> aarch64-linux/lib64`、`include -> aarch64-linux/include`、`tools/hccl_test` 存在。
4. **不要跨 SoC/驱动复制 toolkit**；950DT 与 910B/A3 的包不能互替。包版本要匹配驱动代际（本次 950DT + 驱动 25.1.rc2 使用 CANN 9.3.0）。

---

## 3. 构建依赖与 hccl_test

### 3.1 cmake

目标机常缺 cmake；优先 venv + 华为 PyPI 镜像（`pypi.org` 可能极慢）：

```bash
python3 -m venv /data/<账号>/.venv
/data/<账号>/.venv/bin/pip install -i https://repo.huaweicloud.com/repository/pypi/simple cmake
export PATH=/data/<账号>/.venv/bin:$PATH
```

### 3.2 MPI（hccl_test 需要）

MPICH 是可移植的：从一台已验证的 aarch64 机器整目录拷贝即可。

```bash
rsync -a /usr/local/mpich/ <目标>:/data/<账号>/mpich/
export LD_LIBRARY_PATH=/data/<账号>/mpich/lib:$LD_LIBRARY_PATH
/data/<账号>/mpich/bin/mpirun --version
```

MPICH hostfile 语法（**不支持 `slots=`**）：

```text
172.16.0.181:8
172.16.0.136:8
```

### 3.3 hccl_test

```bash
source <CANN>/set_env.sh
cd $ASCEND_HOME_PATH/tools/hccl_test
make -j32 MPI_HOME=/data/<账号>/mpich ASCEND_DIR=$ASCEND_HOME_PATH
ls bin/all_gatherv_test bin/reduce_test
```

关键参数：
- `-a aicpu_ts`：**950 默认 `CCU_SCHED`，不显式指定不会走 AICPU 对称路径**；
- `-p 8`：单节点设备数；
- `-m 1`：开对称内存；`-c 1`：结果校验；
- `-n 1 -w 0`：只适合功能验证，**不要用于性能结论**。

### 3.4 构建/安装当前 HCCL

```bash
cd /data/<账号>/hccl_symcost
source <CANN>/set_env.sh
export PATH=/data/<账号>/.venv/bin:/data/<账号>/mpich/bin:$PATH
bash build.sh --pkg -j64
./build_out/cann-hccl_*.run --full --install-path=/data/<账号>/Ascend --quiet
md5sum $ASCEND_HOME_PATH/aarch64-linux/lib64/libhccl.so build/src/libhccl.so
```

**必须 md5 比对**安装后的库与 `build/src/libhccl.so`；不一致说明装的是旧库。

---

## 4. 签名（真机最大的坑）

### 4.1 驱动校验的是 AICPU 包，不是 host 库

`$ASCEND_HOME_PATH/aarch64-linux/conf/ascend_package_load.ini` 中 HCCL 对应：

```text
name:aicpu_hccl.tar.gz
package_path:opp/built-in/op_impl/aicpu/kernel
```

驱动/安全启动会校验这个包。`build.sh --pkg` **只产 host 包**，不会生成/替换 AICPU 包；
若机器上没有合法的 AICPU 包，运行期会因签名/加载失败。

### 4.2 三种可行路径

| 路径 | 做法 | 适用 |
|---|---|---|
| **官方签名包 + 本分支 host 库** | device 用官方 9.3.0 `aicpu_hccl.tar.gz`，host 装当前分支 `libhccl.so` | 只验证 host 侧（cost model/选路）改动 |
| custom sign script/key | `build.sh --pkg --enable-sign --sign-script=<机器可用的签名脚本>` | 需要验证分支 device 侧代码，且有签名密钥 |
| 自定义算子包 | `--custom_ops_path/--ops/--vendor` | 只打包自定义算子，**不含 HCCL 核心库**，不能替代本场景 |

注意：默认社区签名器 `community_sign_build.py` 依赖
`/home/jenkins/signatrust_client/signatrust_client` + `client.toml`，普通机器没有；
不要只加 `--enable-sign` 就以为能签过。

### 4.3 官方签名包的识别

```bash
f=$ASCEND_HOME_PATH/opp/built-in/op_impl/aicpu/kernel/aicpu_hccl.tar.gz
ls -l $f; md5sum $f; xxd -l 4 $f
strings -n 5 $f | head -5
```

- ESBC 头魔数：`aa55 aa55`；
- 头部字符串含 `ascend_aicpu` 与版本（如 `9.3.0`）；
- 未签名包通常直接是 gzip（`1f 8b`）。
- 覆盖前先备份；host 库和 AICPU 包都要能回滚。

---

## 5. qrun 单机 8P

### 5.1 规则

- 单机 1–8 卡；单次运行默认/最大 **300s**；`--timeout 0` 也是 300s。
- 所有 NPU 业务命令必须经 `qrun run`，不要直接 `mpirun` 抢卡。
- 工作目录放 `/data/<账号>`；脚本用绝对路径；不要从 `/root` 或不可访问目录提交。
- qrun 注入 `ASCEND_RT_VISIBLE_DEVICES`、`QRUN_ASSIGNED_CARDS`、`QRUN_JOB_ID`；**不要覆盖**。

### 5.2 提交

```bash
cd /data/<账号>
export CANN_ENV=/data/<账号>/Ascend/cann/set_env.sh
source "$CANN_ENV"
export HCCL_TEST_BIN=$ASCEND_HOME_PATH/tools/hccl_test/bin
export MPI_BIN=/data/<账号>/mpich/bin/mpirun
qrun run --num-cards 8 --timeout 300 --name <任务名> --detach -- \
  bash /data/<账号>/<脚本>.sh
```

`qrun run` 继承当前 shell 的 `os.environ`；因此 `CANN_ENV/HCCL_TEST_BIN/MPI_BIN` 要在提交前 export，或在脚本里写绝对默认值（更稳）。

### 5.3 脚本骨架要点

- 开头校验 `QRUN_JOB_ID` / `ASCEND_RT_VISIBLE_DEVICES`，防止绕过 qrun；
- `source $CANN_ENV` 后检查 `ASCEND_HOME_PATH`；
- 用例循环 + 每例 `timeout`；**总预算 < qrun timeout**（如 240s < 300s）；
- 结果结构化落 `summary.tsv`（`case/result/exit/success_lines/failed_lines/log`）；
- 判读：`| success` 为通过、`check result failed ... | failed` 为失败；
- plog 落 `OUT_DIR/plog`，便于查选路与对称窗口。

---

## 6. qrun 16P（2 节点 × 8 卡）

### 6.1 前置信息（缺一不可）

- 对端内网 IP、SSH 端口、账号、密码或 `identity_file`；
- 本端内网 IP（`master_ip`，两端可访问）；
- 两端各 8 卡、同一账号、同一份业务脚本与 CANN 环境；
- `cwd` 在两端都存在。

本次实测：master `172.16.0.181`，peer `172.16.0.136`，账号相同；外网通过同一 IP 的不同端口映射（18880/18881）。

### 6.2 peer 环境同步

peer 的 `/data` 不是共享盘，需要把私有 CANN、MPICH、脚本同步过去（内网 rsync 很快）：

```bash
rsync -a /data/<账号>/Ascend/ <peer>:/data/<账号>/Ascend/
rsync -a /data/<账号>/mpich/  <peer>:/data/<账号>/mpich/
rsync -a --exclude results /data/<账号>/hccl_validation/ <peer>:/data/<账号>/hccl_validation/
```

并在 peer 上确认：`libhccl.so` md5、`hccl_test/bin`、`aicpu_hccl.tar.gz`（`aa55aa55`）都存在。

### 6.3 SSH 与拓扑

qrun 与 Hydra 都需要 master→peer 的 SSH。推荐部署一次公钥：

```bash
ssh-keygen -t ed25519 -N "" -f /data/<账号>/.ssh/id_ed25519
ssh-copy-id -i ...pub <账号>@<peer-internal-ip>
```

拓扑 YAML（**不要写密码，用 identity_file**；文件 600）：

```yaml
topology:
  master_ip: 172.16.0.181
  rendezvous_port: 29521
  cwd: /data/<账号>/hccl_validation
  local:
    host: 172.16.0.181
    port: 22
    user: <账号>
    cards: 8
    index: 0
  remotes:
    - host: 172.16.0.136
      port: 22
      user: <账号>
      identity_file: /data/<账号>/.ssh/id_ed25519
      cards: 8
      index: 1
```

```bash
chmod 600 topology-16p.yaml
```

### 6.4 跨节点 MPI

hostfile 用**内网 IP + 进程数**，不要 `slots=`，也不要写 `localhost`：

```text
172.16.0.181:8
172.16.0.136:8
```

原因：
- MPICH Hydra 不支持 `slots=`；
- 写 `localhost` 会让 peer 上的 proxy 回连自己的 localhost，报 `Connection refused`；
- 用 master 内网 IP，Hydra 才会把本地视为 local fork、远端 SSH 到 peer。

启动：

```bash
mpirun -n 16 -f hostfile_16p <每 rank 启动 wrapper> ...
```

### 6.5 每 rank 必须 source CANN（最隐蔽的坑）

只在 `mpirun` 外层 `source set_env.sh`、再用 `-genv LD_LIBRARY_PATH` 传给远程 rank 是**不够的**：

- 远程 rank 没有完整 CANN 环境（`ASCEND_HOME_PATH`/`ASCEND_OPP_PATH` 等）；
- `aclrtGetSocName` 失败 → hccl_test 判定「非新代 SoC」→ `-a aicpu_ts` 被判非法
  （现象：`invalid option -- 'a'`）。

正确做法：每个 rank 通过 wrapper 先 source：

```bash
#!/bin/bash
set -u
source /data/<账号>/Ascend/cann/set_env.sh
export LD_LIBRARY_PATH=/data/<账号>/mpich/lib:$LD_LIBRARY_PATH
exec "$HCCL_TEST_BIN/$1" "${@:2}"
```

`mpirun ... ./run_hccl_test.sh all_gatherv_test -b 1024 ...`。

### 6.6 peer 生命周期与 qrun 状态

qrun 会等待 peer 全部 running 才启动 local；local 结束后会取消 peer。
如果 peer 是 `while true; do sleep 30; done` 占位，会被 SIGTERM，qrun 记为
`failed / returncode -15`，即使业务脚本已经 PASS。

两种处理：
- **接受业务结果**：以脚本 `VALIDATION_RESULT=PASS` 和 summary 为准，报告注明 qrun 状态是收尾 artifact；
- **要干净 `done`**：master 在用例结束后通过 SSH 在 peer 写 marker，peer 轮询到 marker 后 `exit 0`，
  master 再退出；qrun 看到 peer 正常退出，任务状态变 `done`。

---

## 7. 脚本模板（可直接套用）

### 7.1 单机 8P

```bash
#!/bin/bash
set -uo pipefail
CANN_ENV=${CANN_ENV:-/data/<账号>/Ascend/cann/set_env.sh}
HCCL_TEST_BIN=${HCCL_TEST_BIN:-/data/<账号>/Ascend/cann-9.3.0/tools/hccl_test/bin}
MPI_BIN=${MPI_BIN:-/data/<账号>/mpich/bin/mpirun}
OUT_DIR=${OUT_DIR:-/data/<账号>/hccl_validation/results/$(date +%Y%m%d_%H%M%S)}
[[ -n "${QRUN_JOB_ID:-}" ]] || exit 2
source "$CANN_ENV"
export LD_LIBRARY_PATH="/data/<账号>/mpich/lib:${LD_LIBRARY_PATH:-}"
mkdir -p "$OUT_DIR/plog"; export ASCEND_PROCESS_LOG_PATH="$OUT_DIR/plog"

run_case() {  # name bin args...
  local name=$1 bin=$2; shift 2
  timeout 60 "$MPI_BIN" -n 8 "$HCCL_TEST_BIN/$bin" "$@" >"$OUT_DIR/$name.log" 2>&1
  local rc=$?
  local ok bad; ok=$(grep -ac '| success' "$OUT_DIR/$name.log" || true)
  bad=$(grep -acE 'check result failed|\| failed' "$OUT_DIR/$name.log" || true)
  if [[ $rc -eq 0 && $ok -gt 0 && $bad -eq 0 ]]; then echo "$name PASS"; else echo "$name FAIL"; return 1; fi
}
```

### 7.2 16P

```bash
#!/bin/bash
set -uo pipefail
NODE_INDEX=${QRUN_NODE_INDEX:-0}
if [[ "$NODE_INDEX" != "0" ]]; then
  while true; do sleep 30; done     # 或 marker 握手
fi
source /data/<账号>/Ascend/cann/set_env.sh
export LD_LIBRARY_PATH="/data/<账号>/mpich/lib:${LD_LIBRARY_PATH:-}"
mpirun -n 16 -f /data/<账号>/hccl_validation/hostfile_16p \
  -genv ASCEND_RT_VISIBLE_DEVICES "${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}" \
  /data/<账号>/hccl_validation/run_hccl_test.sh <bin> <args...>
```

### 7.3 判读

- 用例 PASS：`check_result: success` 或 `| success`；
- 选路：`selected algName=Aicpu...`；
- 对称扣减：`[CalcAlgCost] ... symZeroCopy=1` + `seg[...] savedB/effB`；
- 运行态：HCOMM `RegisterSymmetricMemoryResource success`，device `FillChannelSymWinPeerAddrs`；
- 有 `ERROR/segv/abort` 必须逐条归因，不能只看脚本 result。

---

## 8. 踩坑速查

| 现象 | 根因 | 处理 |
|---|---|---|
| 登录节点找不到 `set_env.sh` | 只装了驱动，CANN 需用户自装 | 从 CANN 镜像装到 `/data/<账号>` |
| `pip install cmake` 卡住 | pypi.org 慢 | 用 `repo.huaweicloud.com/repository/pypi/simple` |
| 装完库后行为没变 | 装的是旧包/没重新安装 | md5 比对 `$ASCEND_HOME_PATH/lib64/libhccl.so` 与 `build/src/libhccl.so` |
| 运行期签名/加载失败 | AICPU 包未签名/非官方 | 用官方 `aicpu_hccl.tar.gz`（`aa55aa55`）或提供 custom sign key |
| `build.sh --pkg` 后仍无 AICPU 包 | `--pkg` 只产 host 包 | 用官方签名 AICPU 包；或构建 device 包并签名 |
| `-a` 报 `invalid option` | `aclrtGetSocName failed`，被判定非新代 SoC | 每个 rank source CANN（wrapper），不要只传 `LD_LIBRARY_PATH` |
| MPICH 报 `token slots not supported` | hostfile 用了 `slots=` | 改成 `ip:进程数` |
| peer proxy `Connection refused ... localhost` | hostfile 写了 `localhost` | 用 master 内网 IP |
| 16P qrun `failed/-15` | peer 占位脚本被 SIGTERM | 业务 PASS 可接受；或 marker 握手后 peer exit 0 |
| 950 上不走对称路径 | 默认 `CCU_SCHED` | 显式 `-a aicpu_ts` |
| 16P 远程 rank 看不到设备/SoC | `ASCEND_RT_VISIBLE_DEVICES` 用错机器 ID | 确认两端 runtime_id；或让 rank 用本机默认可见设备 |
| plog 很大/难定位 | 全量 INFO + 多 rank | 按 PID/时间/device 目录过滤；只 grep 关键钩子 |
| 结果目录混入旧用例 | 未清目录/未按时间隔离 | 每次 `OUT_DIR` 带时间戳；必要时清理旧结果 |

---

## 9. 提交前检查清单

**环境**
- [ ] `npu-smi` 卡数正确、设备未被占用
- [ ] `qrun devices` 正常、队列状态已知
- [ ] `source CANN` 后 `ASCEND_HOME_PATH` 正确
- [ ] `libhccl.so` md5 与本次构建一致
- [ ] `aicpu_hccl.tar.gz` 为官方签名（`aa55aa55`）或已用可用 key 签名
- [ ] `hccl_test/bin` 存在，`-a aicpu_ts` 可用

**单机**
- [ ] `--num-cards` ≤8、`--timeout` ≤300
- [ ] 脚本绝对路径、`QRUN_JOB_ID` 校验
- [ ] 总预算 < timeout

**16P**
- [ ] 对端可达、账号/公钥/identity_file 可用
- [ ] 两端 CANN/mpich/脚本/路径一致
- [ ] topology `chmod 600`、`cwd` 两端存在、`master_ip` 内网可达
- [ ] hostfile 用内网 IP + `:8`，不用 `slots=`/`localhost`
- [ ] 每 rank wrapper source CANN
- [ ] peer 占位/退出策略明确

**提交后**
- [ ] 记录 `JOB_ID`
- [ ] 轮询 `qrun show` / `qrun logs`
- [ ] 业务 PASS 以日志 `success`/summary 为准，不被 qrun 收尾状态误导
- [ ] 归档 summary/plog/脚本/topology（600）/md5/任务 ID

---

## 10. 产物与交付

```text
<本地归档>/<实验主题>/
├── summary.tsv                  # 逐用例 result/exit/log
├── <case>.log                   # 原始 stdout
├── plog/                        # 选路/cost/对称窗口证据
├── run_*.sh                     # 驱动脚本
├── run_hccl_test.sh             # 16P per-rank wrapper
├── hostfile_16p                 # 内网 IP:8
└── topology-16p.yaml            # 600；用 identity_file，不写密码
```

报告必须写清：
- 口径（qrun 真机 / hccl_vm / ST）；
- 代码身份（分支/commit、host lib md5、AICPU 包 md5）；
- 拓扑（卡数、level0Topo、topoLevelNums、驱动/CANN）；
- 每用例结果 + 关键系数（B/savedB/effB）+ 运行时证据；
- qrun 任务状态与业务结果的差异（如 peer 收尾 -15）；
- 未覆盖项（性能、更大规模、其他 dtype/op）。

---

## 11. 本次实验关键证据（示例）

| 项 | 值 |
|---|---|
| 代码 | `sym_costmodel_adapt_v2` @ `afc47735` |
| host lib md5 | `eb871521440603e6bb5e9ba6a7ee0e89` |
| AICPU 官方签名包 md5 | `69d07a983b6600eaecf889af82dc97d2`（`aa55aa55`） |
| 单机 8P 任务 | `16ab74a03c364bd7`（done/0，8/8 PASS） |
| 16P 任务 | `84eb2793754b4ccd`（业务 8/8 PASS；qrun failed/-15 为 peer 收尾） |
| 16P 拓扑 | master `172.16.0.181` + peer `172.16.0.136`，`topoLevelNums=2` |
| 关键判据 | Reduce 1M 选 `AicpuReduceSoleNHR`，对称 `effB=B/2`；跨节点 `remoteRank[0..15]` |
