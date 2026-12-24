# HCCL 技能包：一键安装与使用指南

> 所属专栏：[AIE｜AI Engineering](index.md)

这份文档面向 HCCL / HCOMM 研发同学，说明如何在 CANNBot 中一键安装 HCCL 插件（`hccl-op-generator`）或独立安装 `cannbot-skills/communication/` 下的 9 个 HCCL Skill，以及每个 Skill 解决什么问题、什么时候用。

一句话理解：这是一套覆盖 **环境准备 → 算法设计 → 实现 → 白盒用例 → 仿真验证 → 故障定位 → 性能实验** 的 AI 协作技能包，覆盖 AICPU 与 CCU 两种引擎。

## 一、一键安装

团队主要使用 CANNBot，推荐 **方式 A：通过 CANNBot 插件安装**，一次获得 HCCL Skill、4 个子 Agent 与工作流；只使用单个 Skill 时可用 **方式 B：独立安装 Skill 包**。

### 方式 A：通过 CANNBot 插件一键安装（推荐）

**前置条件**

- 已安装 CANNBot 客户端（`@cannbot-plugin/cannbot`）及对应 AI 客户端，例如 OpenCode
- Node.js ≥ 20，且 `git`、`node` 在 `PATH` 中可用
- 建议已安装 CANN Toolkit ≥ 9.0.0；缺项可在后续用 `hccl-env-check` / `hccl-env-setup` 检查与准备

**一行安装插件**

在目标项目根目录执行：

```bash
npx @cannbot-plugin/cannbot@latest install hccl-op-generator --tool opencode
```

如果本机已安装 `install-helper`，也可以通过它委托安装（CANNBot 插件仅支持项目级）：

```bash
install-helper install hccl-op-generator --tool opencode --level project --yes
```

**或从 CANNBot 源码安装**

```bash
git clone --recurse-submodules --shallow-submodules https://gitcode.com/cann/cannbot.git
cd cannbot
bash plugins-official/hccl-op-generator/init.sh project opencode /path/to/your_project
```

如需联调本地 `cannbot-skills` 工作树，追加 `--skills`：

```bash
bash plugins-official/hccl-op-generator/init.sh project opencode /path/to/your_project \
  --skills /path/to/cannbot-skills
```

**安装产物**

```text
<目标项目>/
├── AGENTS.md                              # HCCLBot 编排指令
├── .agents/skills/                        # HCCL 技术 Skill（软链到 cannbot-skills/communication）
├── .opencode/agents/                      # hccl-architect / developer / reviewer / verifier
│   └── cannbot-plugin.json                # 安装记录与版本
└── .cannbot/plugins/hccl-op-generator/    # 工作流、模板与校验脚本
```

**验证安装**

```bash
ls .agents/skills | grep hccl
cat .opencode/cannbot-plugin.json
opencode agent list   # 应看到 hccl-architect / hccl-developer / hccl-reviewer / hccl-verifier
```

> 插件打包的 Skill 清单随 CANNBot 版本变化：1.2.x 为 8 个 AICPU Skill，较新版本（1.3.0+）增加 `hccl-ccu-best-practice`。若缺少某个 Skill，可升级 CANNBot，或按方式 B 单独安装。

### 方式 B：只安装 Skill（独立 Skill 包）

适用于只需要 Skill 能力、不启用 CANNBot 多 Agent 工作流的场景，也可用于补齐插件清单中缺失的 Skill（例如 CCU）。

#### 1. 安装 install-helper

Linux / macOS：

```bash
curl -fsSL https://raw.gitcode.com/cann/cannbot-skills/raw/master/install.sh | bash
```

Windows（PowerShell）：

```powershell
iwr -useb https://raw.gitcode.com/cann/cannbot-skills/raw/master/install.ps1 | iex
```

或者直接用 npm：

```bash
npm install -g @cannbot-ai/install-helper
```

#### 2. 一键安装 9 个 HCCL Skill

把 `--tool` 换成实际使用的 AI 客户端（`opencode`、`claude`、`codex`、`cursor`、`trae`、`copilot`、`codearts`、`qoder`、`dsh`）；`--level global` 表示本机所有项目可用，如需仅当前项目生效，改成 `--level project`：

```bash
install-helper install \
  hccl-env-setup \
  hccl-env-check \
  hccl-aicpu-design \
  hccl-aicpu-best-practice \
  hccl-aicpu-whitebox-design \
  hccl-test-tool-hvm \
  hccl-aicpu-debug \
  hccl-aicpu-perf-optimize \
  hccl-ccu-best-practice \
  --tool opencode --level global --yes
```

> 同时使用多个客户端时，按客户端分别执行一次。

其他安装方式：

- **交互向导**：执行 `install-helper` → 选择 Skill 模式 → 进入 `communication — 通信与 HCCL` → 全选安装
- **安装全部 Skill**：`install-helper install --all --tool opencode --yes`（会安装仓库内所有域的 Skill，不只 HCCL）
- **通过 skills CLI**：
  ```bash
  npx skills add https://gitcode.com/cann/cannbot-skills.git \
    --skill hccl-env-setup --skill hccl-env-check \
    --skill hccl-aicpu-design --skill hccl-aicpu-best-practice \
    --skill hccl-aicpu-whitebox-design --skill hccl-test-tool-hvm \
    --skill hccl-aicpu-debug --skill hccl-aicpu-perf-optimize \
    --skill hccl-ccu-best-practice --agent opencode
  ```
- **离线环境**：追加 `--offline`，使用本地缓存的仓库 checkout

#### 3. 验证安装

```bash
install-helper status
```

或直接检查安装目录：

```bash
# OpenCode（global 级）
ls ~/.config/opencode/skills | grep hccl

# Claude Code（global 级）
ls ~/.claude/skills | grep hccl
```

项目级（`--level project`）对应 `<项目根>/.opencode/skills/` 或 `<项目根>/.claude/skills/`。

在 AI 工具中验证：OpenCode 可直接问“当前会话有哪些可用的 HCCL skills？”，Claude Code 输入 `/skills` 查看。

#### 4. 更新与卸载

```bash
install-helper update                                     # 更新已安装内容（含 Skill）
install-helper update hccl-aicpu-best-practice            # 更新指定 Skill
install-helper uninstall hccl-aicpu-best-practice         # 卸载指定 Skill
```

## 二、9 个 Skill 一览

| Skill | 定位 | 典型使用场景 |
| --- | --- | --- |
| `hccl-env-setup` | 环境准备 | 本机缺少 hccl/hcomm 仓库或 CANN 环境，需要一键准备 |
| `hccl-env-check` | 环境检查 | 开发/构建/测试前，只读确认环境是否 READY |
| `hccl-aicpu-design` | 算法设计 | 新增或修改 AICPU 算法，需要分层方案与 Dataflow Spec |
| `hccl-aicpu-best-practice` | 实现与接线 | 把设计落成 template 代码，核对 executor/selector/TopoMatch 接线 |
| `hccl-aicpu-whitebox-design` | 白盒用例设计 | 从真实源码和 Spec 推导分支、边界与数据流用例矩阵 |
| `hccl-test-tool-hvm` | 仿真验证 | 用 HCCL-VM 执行 Checker、固化证据、做回归/补测/性能估算 |
| `hccl-aicpu-debug` | 故障定位 | 构建失败、算法未命中、Checker 失败、线程同步/卡死超时 |
| `hccl-aicpu-perf-optimize` | 性能实验 | 设计可复现的基线/候选测量与性能归因 |
| `hccl-ccu-best-practice` | CCU 算法开发 | 设计、实现、修改或检视 CCU 通信算法 |

## 三、逐个 Skill 说明

### 1. hccl-env-setup — 环境准备

- **做什么**：一键准备 HCCL 开发环境：clone 缺失的 `hccl` / `hcomm` 仓、探测或安装 CANN Toolkit（含 950 ops）、生成环境文件 `hccl-env.sh`。
- **输入**：`WORKSPACE`（必选），hccl 仓、hcomm 仓和 `Ascend/` 安装目录都放在该目录下。
- **流程**：
  - 探测模式（默认）：检查依赖（python3 / pip3 / gcc / g++ / cmake / curl / wget）→ clone 缺失仓库 → 仅探测 `$WORKSPACE/Ascend/cann-*` → 生成 `hccl-env.sh`。
  - 安装模式（`--install`）：下载并静默安装 CANN Toolkit 与 950 ops 包，再生成环境文件。
- **产物**：`hccl-env.sh`，内含 `HCCL_ROOT`、`HCOMM_CODE_HOME`、`HCOMM_DOCS`、`CANN_HOME`、`ASCEND_HOME_PATH`，并清理系统 CANN 残留变量。
- **注意**：clone、下载、安装会改变外部环境，执行前需确认路径与授权。

### 2. hccl-env-check — 只读环境检查

- **做什么**：以只读方式检查 HCCL / HCOMM / CANN 环境是否满足调用方约束，输出 `READY` 或 `NOT_READY`。
- **输入变量**：`HCCL_ROOT`、`HCOMM_CODE_HOME`、`HCOMM_DOCS`、`CANN_HOME`、`ASCEND_HOME_PATH`，以及可选的 workspace 约束。
- **检查项**：HCCL 仓库结构（`src/ops`、`build.sh`）与 git 分支/HEAD、HCOMM 文档目录、CANN 的 `set_env.sh` 与路径、workspace 一致性。
- **输出**：状态、解析后的路径、每项检查的命令/退出码/失败原因、缺项与未检查项。
- **注意**：不 clone、不安装、不修改环境；结果只证明环境前置条件，不代表构建或测试通过。

### 3. hccl-aicpu-design — AICPU 算法设计

- **做什么**：基于目标版本 HCCL 源码和算子契约，设计 AICPU 算法的层级改动、数据流、资源与选路方案。
- **什么时候用**：新增 AICPU 算法、修改数据流/切片/同步/收发模式，需要形成设计与 Dataflow Spec。
- **主要能力**：
  - 固定算子语义、拓扑、rank、dtype、数据量与验收范围；
  - 划分 template / executor / selector / TopoMatch 改动层，TopoMatch 优先复用适配；
  - 用 Dataflow Spec 描述每轮数据的源、目标、偏移、长度与同步，并通过 `scripts/check_spec.py`、`scripts/check_layout.py` 检查；
  - 区分“显式 `HCCL_ALGO` 启用”与“改变默认选路”。
- **产物**：分层方案、Dataflow Spec、支持矩阵、待确认设计输入。
- **参考资产**：`references/07-dataflow-spec.md`、`references/08-algorithm-design.md`、`dataflow-spec-template.md`、已核验范例 `assets/dataflow-spec.example.md`。

### 4. hccl-aicpu-best-practice — AICPU 实现实践

- **做什么**：把设计/Dataflow Spec 映射成 AICPU template 实现，修改已有 template，或核对 template 与 executor / selector / TopoMatch 的接线；也支持只读检视存量 template。
- **三种模式**：
  - **A 只读**：解释 API/概念、检视现有 template、排查 CMake 接线；
  - **B 局部改动**：日志、边界检查、CMake 接线等不改变数据流语义的改动；
  - **C 新算法 / 数据流重构**：需要已通过检查的 Dataflow Spec 作为输入。
- **覆盖内容**：
  - template 分层与接口契约（`CalcRes`、`KernelRun`、`CalcScratchMultiple`、`GetNotifyIdx*` 等）；
  - 两处 CMake 登记（host 侧 `libhccl.so` 与 device 侧 `libscatter_aicpu_kernel.so`）；
  - 线程同步模式、资源模型、五参数数据布局、选路与 cost model；
  - 生成器 `new_template.py`、检查器 `check_template.py`、来源校验 `check_sources.py`、清单 `list_templates.py`、编译回归 `selftest.sh` 等。
- **注意**：不预设仓库路径，必须提供 `HCCL_ROOT` / `HCCL_REPO`；生成器会写目标 HCCL 仓，执行前确认授权。

### 5. hccl-aicpu-whitebox-design — 白盒测试设计

- **做什么**：从真实源码与 Dataflow Spec 推导可追溯的分支、边界和数据流用例矩阵。
- **范围**：只设计用例，不执行测试、不修改源码、不宣称覆盖率达标。
- **方法**：标出 selector/成本候选、executor 分块、template 数据搬运与同步分支；针对实际分支选取 rank、count、对齐、dtype、拓扑、`loopTimes`/`repeatNum` 等边界。
- **产物**：用例矩阵（`case_id`、源码分支/条件、输入与拓扑、预期输出或错误、预期算法、工具、原始证据位置、未覆盖项）。
- **注意**：没有执行条件的用例标记为 `UNVERIFIED`，不凭用例数量宣称覆盖率。

### 6. hccl-test-tool-hvm — HCCL-VM 测试执行

- **做什么**：使用无需 NPU 的 HCCL-VM 仿真工具执行集合通信 Checker、固化证据、比较基线与回归、生成补测计划，并在功能验证通过后用 `estimate` 模式做性能估算。
- **支持模式**：`CCU_SCHED`、`CCU_MS`、`AI_CPU`。
- **支持算子**：`allgather`、`allreduce`、`alltoall`、`alltoallv`、`reduce`、`reduce_scatter`、`scatter`、`broadcast`。
- **脚本/能力**：
  - `run.sh`：执行单批测试并保存原始证据；
  - `plan.py`：多批次覆盖计划、参数检查与多 loop 换算；
  - `evidence.py`：证据检查与 baseline/regression 比较；
  - `repair.py`：失败/缺失用例的定点补测计划与证据合并。
- **证据类别**：`ordinary` / `baseline` / `directed` / `regression`；`directed` 需要 `HCCL_ALGO` 与 `--expect-algo`，`baseline`/`regression` 需要各自 `artifact.json` 且不设置 `HCCL_ALGO`。
- **PASS 判据**：单次成功退出、完整成功的 `CHECKER_RUN_SUMMARY`、无失败汇总、算法命中一致、证据可追溯。
- **注意**：不修改生产源码/测试期望；`--dry-run`、静态检查或单条文本不能替代完整证据；共享环境需串行执行并取得授权。

### 7. hccl-aicpu-debug — 故障定位

- **做什么**：定位 AICPU 算法的构建、注册选路、Checker 数据/语义错误、线程同步/卡死/超时等问题。
- **方法**：先核对 HCCL 仓与源码身份、目标算法、运行配置和原始日志，再按故障发生位置检查：
  - 构建/加载失败 → 构建命令与两侧 CMake 接线；
  - 指定算法未命中 → 通信域配置优先级、注册名、成本候选、拓扑属性；
  - Checker 数据/语义失败 → 源/目标方向、rank 映射、offset、length、repeat、stride、scratch；
  - 卡住/超时/资源错误 → 线程数、Notify 申请与配对、channel peer。
- **输出**：症状与阶段、已核验事实、候选原因、最小单变量检查、`SOURCE`/`ENVIRONMENT` 分类、未验证范围。
- **注意**：证据不足时标记 `UNVERIFIED`，不猜测根因，不把未命中目标算法的 Checker PASS 当成修复证明。

### 8. hccl-aicpu-perf-optimize — 性能实验

- **做什么**：为 AICPU 算法优化设计可复现的基线/候选测量与归因方法。
- **核心要求**：
  - 明确优化目标、指标与单位、测试程序的计时和字节定义；
  - 记录源码/包哈希、CANN/HCOMM、测试程序、集群、链路、环境变量、并发负载、预热与重复次数；
  - 确认实际选中目标算法（显式 `HCCL_ALGO` 定向实验与默认选路实验分开）；
  - 功能验证（Checker PASS）与性能收益分开证明，未标定成本系数不能当性能估计；
  - 保留每次原始样本、预处理/失败/异常样本与统计口径，不筛选不利样本。
- **局限**：偏重实验设计与证据判读；没有真实测量环境和原始数据时只输出实验方案并标记 `UNVERIFIED`。

### 9. hccl-ccu-best-practice — CCU 通信算法开发

- **做什么**：依据目标 HCCL/HCOMM 源码，设计、实现、修改或检视 CCU 通信算法。
- **覆盖范围**：template、CCU kernel、executor/selector 接线、启动参数、资源与同步。
- **主要资产**：
  - references：开发入口、算法设计、算子索引、实现步骤、验证方法、API 与同步、算子契约等；
  - scripts：`inspect_sources.py`、`check_contracts.py`（统一入口）、`check_knowledge.py`、`check_launch_contract.py`、`check_sync_contract.py`、`check_arith_ops.py`、`preview_cases.py` 等；
  - assets：设计与 Dataflow Spec 模板、CCU 代码范式、launch/sync contract 示例。
- **注意**：不适用于 AICPU/AIV 算法或单纯调用 HCCL API；源码写目标 HCCL 仓，不猜测路径；HCCL 通过自身 HCOMM dlsym 适配层调用，不引入 HCOMM 私有头。

## 四、推荐使用路径

### 新 AICPU 算法 / 数据流大改

```text
hccl-env-check
  → hccl-aicpu-design          （分层方案 + Dataflow Spec）
  → hccl-aicpu-best-practice   （template 实现 + 接线）
  → hccl-aicpu-whitebox-design （白盒用例矩阵）
  → hccl-test-tool-hvm         （Checker / 证据 / 回归）
  → hccl-aicpu-perf-optimize   （有明确性能目标时）
```

遇到构建/选路/Checker/同步问题转 `hccl-aicpu-debug`。

### 已有 AICPU template 局部修改

```text
hccl-aicpu-best-practice（模式 A/B）
  → 若改动涉及 slice/偏移/同步/收发模式：先回到 hccl-aicpu-design 补 Dataflow Spec
  → hccl-test-tool-hvm 回归
```

### CCU 算法

```text
hccl-ccu-best-practice
  → hccl-test-tool-hvm（CCU_SCHED / CCU_MS）
  → estimate 性能估算（功能通过后）
```

### 性能优化任务

- 先用 `hccl-test-tool-hvm` 的 `estimate` 做仿真估算与候选预筛；
- 最终性能结论仍以 `hccl-aicpu-perf-optimize` 要求的同环境、真实测量证据为准。

### 在 CANNBot 中使用

通过 CANNBot 插件安装后，直接在目标项目根启动 CANNBot 并提交需求即可。HCCLBot 会按四 Agent 状态机推进：

```text
hccl-architect（设计 / Dataflow Spec）
  → hccl-developer（实现）
  → hccl-reviewer（独立检视）
  → hccl-verifier（基线 / 双轨验证 / estimate）
```

各阶段会按需加载上面的 Skill；也可以在对话里直接指定单个 Skill（例如只做模板检视、只跑 HCCL-VM 验证）。联调本地 Skill 修改时，用 `--skills /path/to/cannbot-skills` 重新安装插件即可通过软链生效。

## 五、团队落地建议

1. **优先用 CANNBot 插件**：团队成员在目标项目执行一次 `hccl-op-generator` 安装即可获得完整能力，无需逐个配置。
2. **先跑通基础环境**：新同学先执行 `hccl-env-setup` / `hccl-env-check`，确保 `hccl-env.sh` 可用。
3. **明确路径输入**：Skill 不会猜测仓库路径，需要提供 `HCCL_ROOT` / `HCCL_REPO`、`HCOMM_CODE_HOME` 等变量。
4. **保留证据链**：设计 Spec、构建/验证报告、白盒矩阵、性能实验报告都按 Skill 的输出契约留档，便于评审和回溯。
5. **不要跳步**：功能 PASS、仿真估算、真实性能收益是三类不同证据，不能互相替代。
6. **反馈闭环**：使用中发现缺口或 bad case，可回到仓库 `communication/hccl-*/evals/` 补充评测案例并提 PR，让团队能力持续沉淀。

## 六、参考入口

- CANNBot 应用仓：<https://gitcode.com/cann/cannbot>
- HCCL 插件 `hccl-op-generator`：<https://gitcode.com/cann/cannbot/tree/master/plugins-official/hccl-op-generator>
- CANNBot 插件快速入门：<https://gitcode.com/cann/cannbot/blob/master/plugins-official/hccl-op-generator/quickstart.md>
- Skill 仓库：<https://gitcode.com/cann/cannbot-skills>
- Skill 目录：[`communication/`](https://gitcode.com/cann/cannbot-skills/tree/master/communication)
- 安装指南：[docs/installation-guide.md](https://gitcode.com/cann/cannbot-skills/blob/master/docs/installation-guide.md)
- 共享跨层契约：[`hccl-aicpu-best-practice/aicpu-shared-contract.md`](https://gitcode.com/cann/cannbot-skills/blob/master/communication/hccl-aicpu-best-practice/aicpu-shared-contract.md)

---

[← 返回 AIE 导览](index.md) · [进入 HCCL 源码学习 →](../source-study/) · [返回 HCCL & HCOMM →](../index.md)
