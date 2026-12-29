---
title: 2026 主流 AI 加速卡全景
description: 对比 NVIDIA、昇腾、AMD 与 Intel 数据中心 AI 加速器的计算精度、显存、带宽、互联和软件生态，覆盖 Rubin、Ascend 950、MI450 等 2026 年新一代产品。
---

# 2026 主流 AI 加速卡全景：NVIDIA、昇腾、AMD 与 Intel

> 返回：[《单卡执行系统》目录](index.md) · [AI基础学习](../index.md) · [首页](../../index.md) ｜ 专题（选修）

> 更新于 2026 年 12 月。本文聚焦大模型训练与推理使用的数据中心加速器。产品迭代和不同厂商服务器配置变化很快，采购或部署时应以对应型号最新技术规格为准；文中标注“路线图”的产品尚未完全上市，最终规格可能调整。

## 本章导学

::: tip 本文只记住 3 件事
1. 峰值算力必须统一精度、Dense/Sparse 和单卡/整机口径后才能比较。
2. 显存决定能否放下，HBM 与互联带宽决定能否及时搬完，软件生态决定纸面能力能否兑现。
3. 2026 年起，比较单位正在从“单卡”上移到“机柜/超节点”，选卡必须连系统形态一起看。
:::

**查规格时先固定比较条件**　先读第 0～4 节和两张总览图，再查对应厂商。比较表里至少要写明精度、是否使用稀疏加速、统计范围是单卡还是整机。

::: details 怎样把纸面带宽换成一个可验证的估计？
假设一次计算实际要从 HBM 读取 24 GB 数据，设备的持续读取带宽为 3 TB/s。统一用十进制单位，只计这部分搬运就需要 `24 / 3000 = 0.008 s`，即 8 ms。若用的是峰值带宽，结果只是理想下界。跨卡传输要另查互联链路，不能直接代入 HBM 带宽。
:::

## 0. 2026 年先记住四条变化

| 厂商 | 2026 年主线 | 关键词 |
| --- | --- | --- |
| NVIDIA | B300/GB300 规模出货，Rubin（Vera Rubin NVL144）进入下半年 | HBM4、NVLink 6、机柜级 |
| 昇腾 | 950PR/950DT 接棒，Atlas 950 SuperPoD 落地 | 自研 HBM、灵衢、8192 卡 |
| AMD | MI350 系列量产，MI450 + Helios 机柜登场 | 432 GB HBM4、UALink |
| Intel | Gaudi 3 之后转向 Crescent Island | LPDDR5X、推理成本 |

三条共同趋势：

- **显存继续膨胀**：HBM4 把单卡容量推到 288～432 GB，带宽从 8 TB/s 迈向 13～20 TB/s；
- **互联协议分化**：NVIDIA NVLink、AMD UALink、华为灵衢（UnifiedBus）各自成体系，跨厂商“拼机柜”越来越难；
- **比较单位上移**：NVL72、NVL144、Helios、Atlas 950 SuperPoD 让“整机/整柜算力”成为厂商主推口径。

## 1. 先说结论：不能只看“多少 TFLOPS”

评价一张 AI 加速卡，至少要同时看六个维度：

1. **计算能力**：BF16/FP16、FP8、FP4 等不同精度的矩阵算力；
2. **显存容量**：决定单卡能放多少权重、激活或 KV Cache；
3. **显存带宽**：决定计算单元能多快拿到权重和数据；
4. **卡间互联**：决定多卡训练与推理中的集合通信效率；
5. **软件生态**：框架、编译器、算子库、通信库和推理引擎是否成熟；
6. **系统形态**：PCIe 卡、OAM 模组、8 卡服务器还是几十卡的超节点，决定了可扩展的上限。

```text
峰值算力高
   │
   ├─ 数据喂不满 ──▶ 受 HBM 带宽限制
   ├─ 模型放不下 ──▶ 需要更多卡，引入通信
   ├─ 卡间传得慢 ──▶ 多卡扩展效率下降
   ├─ Kernel 不成熟 ─▶ 理论峰值无法兑现
   └─ 机柜域太小 ──▶ 大模型并行被跨机网络卡住
```

所以“哪张卡最快”不是一个完整问题。更准确的问题应该是：

> 对某个模型、某种精度、某个 Batch 和序列长度，在指定软件栈与集群拓扑下，哪种设备的端到端性能和成本更合适？

## 2. TFLOPS、TOPS 和 PFLOPS 分别是什么

- **FLOPS**：每秒浮点运算次数；
- **OPS**：每秒操作次数，常用于 INT8 等整数运算；
- **TFLOPS**：每秒 $10^{12}$ 次浮点运算；
- **PFLOPS**：每秒 $10^{15}$ 次浮点运算，$1\ PFLOPS=1000\ TFLOPS$；
- **TOPS**：每秒 $10^{12}$ 次整数或一般操作。

同一张卡可能同时标注多个完全不同的峰值：

| 口径 | 常见用途 | 特点 |
| --- | --- | --- |
| FP32 Vector | 科学计算、通用浮点 | 精度高，数字通常较小 |
| TF32 Tensor/Matrix | 深度学习训练 | 保留较大数值范围，利用矩阵单元 |
| BF16/FP16 Matrix | 大模型训练和推理 | 当前训练中最常见的比较口径之一 |
| FP8 Matrix | 低精度训练和推理 | 吞吐更高，但依赖硬件与软件支持 |
| FP6/MXFP6 | 新一代低精度推理 | AMD CDNA 4 等架构开始支持 |
| FP4/MXFP4/NVFP4 | 新一代低精度推理 | 峰值很高，但不能与 BF16 直接比较 |
| INT8 | 量化推理 | 厂商常使用 TOPS 表示 |

## 3. Dense 与 Sparse：最容易看错的地方

结构化稀疏允许硬件跳过一部分满足特定模式的零值，理论峰值经常是 Dense 的 2 倍。厂商规格表中的星号、`with sparsity` 或 `sparse` 非常重要。

例如 NVIDIA H100 SXM 官方页面列出的 FP16 Tensor Core 峰值是 1,979 TFLOPS，但该数字带有稀疏标记；对应 Dense 峰值约为 989 TFLOPS。[NVIDIA H100 官方规格](https://www.nvidia.com/en-us/data-center/h100/)

到了 Blackwell 和 Rubin 一代，FP4 又叠加了“单卡 / 单封装 / 整机”的计数差异，稀疏口径也更常见。看到“EFLOPS”时，先问三个问题：**什么精度、是否含稀疏、统计的是多少张卡**。

::: warning 比较规则
必须保持“同精度、同 Dense/Sparse 口径、同产品粒度”。不能拿一张卡的 Dense BF16，与另一台 8 卡服务器的 Sparse FP8 比较，也不能把整柜的 FP4 数字除以 GPU 数后直接与单卡表对比。
:::

## 4. 卡、模组、服务器和超节点不是一回事

![单卡、模组、服务器与超节点的层级关系](../../public/images/ai-infra/accelerator-product-levels.svg)

| 层级 | 示例 | 数字代表什么 |
| --- | --- | --- |
| PCIe 卡 / OAM / SXM 模组 | H100 SXM、MI355X OAM、Atlas 300I A2 | 单个加速设备或模组 |
| Baseboard | HGX B300、AMD UBB | 通常集成 8 个加速器和高速互联 |
| 服务器 | DGX B300、Atlas 800T A3 | 加速器、CPU、内存、网络和电源组成的整机 |
| SuperPOD / 超节点 | GB300 NVL72、Vera Rubin NVL144、Atlas 950 SuperPoD、Helios | 多服务器或大量加速器构成的 Scale-up/Scale-out 系统 |

“GB200”还可能指 Grace CPU 与 Blackwell GPU 组成的 Superchip，而 B200 指 GPU；“NVL144”里的 144 是 GPU 数，但按 72 个双 die 封装统计。看到型号时，先确认讨论的是芯片、模组、封装还是系统。

## 5. NVIDIA：从单卡优势走向机柜级优势

NVIDIA 主流数据中心产品大致经历：

```text
Ampere            Hopper              Blackwell / Ultra        Rubin / Rubin Ultra       Feynman
A100      →       H100 / H200    →    B200 / B300         →    Vera Rubin / NVL576   →   2028
```

### 5.1 主流型号对比

下表优先采用 SXM 数据中心形态；计算峰值统一尽量使用 **Dense Tensor/Matrix** 口径。不同形态、功耗配置和官方修订可能改变数值。

| 型号 | 架构 | 显存 | HBM 带宽 | BF16/FP16 Dense | FP8 Dense | FP4 Dense | 定位 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| A100 80GB | Ampere | 80 GB HBM2e | 约 2.0 TB/s | 约 312 TFLOPS | 不支持原生 FP8 | 不支持 | 大量存量训练集群 |
| H100 SXM | Hopper | 80 GB HBM3 | 3.35 TB/s | 约 989 TFLOPS | 约 1.98 PFLOPS | 不支持 | 训练与推理主力 |
| H200 SXM | Hopper | 141 GB HBM3e | 4.8 TB/s | 约 989 TFLOPS | 约 1.98 PFLOPS | 不支持 | 更大容量、长上下文和推理 |
| B200 SXM | Blackwell | 180 GB HBM3e | 最高约 8 TB/s | 约 2.25 PFLOPS | 约 4.5 PFLOPS | 约 9 PFLOPS | 新一代训练和低精度推理 |
| B300 SXM | Blackwell Ultra | 288 GB HBM3e | 最高约 8 TB/s | 官方未突出单卡口径 | 官方未突出单卡口径 | 约 15 PFLOPS | 大模型推理与更大显存需求 |

B300 的官方宣传以整机和 FP4 为主，单卡 BF16/FP8 没有像 B200 那样统一的公开口径，因此表中不填推算值。采购时应向厂商索取对应形态（SXM/整机/液冷）的完整规格表。

H100/H200 的主要差别不是 Tensor Core 峰值，而是 H200 将单卡显存提升到 141 GB、带宽提升到 4.8 TB/s。B200 提升到 180 GB 和最高约 8 TB/s；B300 进一步提升到 288 GB。[NVIDIA HGX H200/B200/B300 规格](https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory/latest/components.html)

### 5.2 从 NVL72 到 NVL144：机柜成为新的比较单位

2026 年再看 NVIDIA，只列单卡已经不够。GB300 NVL72 和 Vera Rubin NVL144 把销售和比较的单位变成了机柜。

| 系统 | 加速器数 | 显存总量 | Scale-up 域 | FP4 算力（厂商口径） | 状态 |
| --- | ---: | ---: | --- | ---: | --- |
| GB200 NVL72 | 72 × B200 | 约 13.4 TB HBM3e | NVLink 5，约 130 TB/s | 约 1.44 EFLOPS（含稀疏） | 已规模部署 |
| GB300 NVL72 | 72 × B300 | 约 20.7 TB HBM3e | NVLink 5，约 130 TB/s | 约 1.1 EFLOPS | 2025 起出货 |
| Vera Rubin NVL144 | 144 GPU（72 个双 die 封装） | 数十 TB 级 HBM4 | NVLink 6，约 260 TB/s | 约 3.6 EFLOPS | 2026 下半年（路线图） |
| Rubin Ultra NVL576 | 576 GPU | HBM4e | NVLink 后续世代 | 约 15 EFLOPS | 2027（路线图） |

::: warning 口径仍要逐行确认
GB200 的 1.44 EFLOPS 是含稀疏口径，GB300 的 1.1 EFLOPS 是 NVIDIA 新闻稿口径；不同代产品的脚注并不完全一致。整柜数字适合看趋势和代际倍数，不能直接跨行相除。
:::

NVIDIA 对 NVL144 的定位是“单柜即一个超大 GPU”：144 张 GPU 通过 NVLink 6 组成一个 Scale-up 域，官方给出的推理吞吐约为 GB300 NVL72 的 3.3 倍。Rubin Ultra 则把单封装扩展到 4 个 die，机柜级 GPU 数提升到 576。

::: warning 计数陷阱
NVL144 的“144”按 GPU 计，但物理上是 72 个封装、每封装 2 个 die；Rubin Ultra NVL576 又是 4 die 封装。厂商对“GPU”的计数方式并不统一，整柜算力不能简单除以 GPU 数后与单卡规格表对比。
:::

### 5.3 Rubin CPX：为 Prefill 单独造一张卡

NVIDIA 在 Rubin 一代还拆出了 **Rubin CPX**：不使用 HBM，而是 128 GB GDDR7，面向长上下文 Prefill，官方给出的 NVFP4 算力约 30 PFLOPS，计划 2026 年推出。

它释放的信号比参数本身更重要：**Prefill 与 Decode 的负载特征差异太大，开始值得用不同硬件分别承担**。这与推理框架里的 PD 分离（Prefill/Decode Disaggregation）是同一条趋势。

### 5.4 为什么 H200 的算力没大涨，却仍很有价值

Decode 阶段经常需要反复读取权重和 KV Cache，容易受显存容量和带宽限制。H200 相比 H100：

- 能在单卡放入更大的模型分片或更多 KV Cache；
- 可以减少 Tensor Parallel 卡数；
- 更高 HBM 带宽有利于带宽受限的推理；
- 卡数减少后，某些通信和调度开销也随之下降。

这说明大模型推理中，**容量和带宽本身就是核心性能指标**。这条规律在 B300（288 GB）和 Rubin（HBM4）上只会更明显。

### 5.5 NVIDIA 多卡互联

- H100/H200 SXM：单 GPU NVLink 双向带宽最高约 900 GB/s；
- B200/B300：单 GPU NVLink 5 带宽最高约 1.8 TB/s；
- Rubin：NVLink 6，NVL144 整柜域带宽约 260 TB/s；
- NVSwitch：让 8 卡或更大系统形成高带宽 Scale-up 域；
- ConnectX-9 / Quantum-X InfiniBand / Spectrum-X Ethernet：负责跨服务器 Scale-out 网络，800G 向 1.6T 演进；
- 硅光与共封装光学（CPO）：开始用于超大规模机柜间的光互联。

HGX B200 8 GPU 系统拥有 1.44 TB HBM3e 和最高 64 TB/s 聚合 HBM 带宽。[NVIDIA HGX 参考架构](https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory-h100-h200-b200/latest/components.html)

### 5.6 NVIDIA 软件栈

```text
PyTorch / JAX
  → CUDA
  → cuBLAS / cuDNN / CUTLASS / Transformer Engine
  → TensorRT-LLM / Triton / Dynamo
  → NCCL / NIXL
  → GPU、NVLink、InfiniBand / Ethernet
```

NVIDIA 的优势不仅是单卡峰值，更在于 CUDA、算子库、NCCL、Profiler 和推理框架组成的成熟生态。Dynamo 这类推理编排层又把 PD 分离、KV Cache 路由和机柜级调度纳入软件栈，进一步放大了硬件域大小的价值。

## 6. 昇腾：从 Atlas A2/A3 走向 950 与超节点

昇腾在公开产品和软件文档中，更多使用 **Atlas 产品系列**描述可采购和可部署形态。2026 年的分水岭是 **Ascend 950 系列（A5）** 与 **Atlas 950 SuperPoD**。

### 6.1 先按 Atlas 产品形态理解

现役产品主要包括：

- Atlas A2 训练系列；
- Atlas A2 推理系列；
- Atlas A3 训练系列；
- Atlas A3 推理系列；
- Atlas 200I/500 A2 边缘推理系列。

“910B”“910C”等名称在行业讨论中很常见，但实际开发、兼容性和部署时，应以 `Atlas 800T A2`、`Atlas 300I A2`、`Atlas 800T A3` 等官方产品名以及对应 CANN 版本为准。[昇腾官方产品形态总览](https://www.hiascend.com/document/detail/en/AscendFAQ/ProduTech/productform/hardwaredesc_0001.html)

### 6.2 现役 Atlas 产品

| 产品 | 形态 | 公开算力 | 内存/互联 | 主要场景 |
| --- | --- | ---: | --- | --- |
| Atlas 300I A2 | PCIe 推理卡 | 最高 280 TFLOPS FP16；560 TOPS INT8 | 32 GB / 0.8 TB/s，或 64 GB / 1.6 TB/s HBM | 大模型推理、内容生成与审核 |
| Atlas 800I A2 | 8 NPU 推理服务器 | 依具体服务器配置 | 常见 32/64 GB HBM 每 NPU | 中心侧大模型推理 |
| Atlas 800T A2 | 8 NPU 训练服务器 | 官方版本资料可见 376T 产品形态 | 依具体配置 | 训练、微调和推理 |
| Atlas 800T A3 | 8 NPU 超节点服务器 | 单机最高 6.0 PFLOPS FP16 | 最大 384 NPU 高速互联；官方标注 784 GB/s 互联带宽 | 大模型预训练、后训练 |
| Atlas 900 A3 | SuperPOD / 超节点 | 以系统配置为准 | 大规模统一互联域 | 超大规模训练和推理 |

Atlas 300I A2 的官方页面给出了 280 TFLOPS FP16、560 TOPS INT8、最高 64 GB HBM 和 1.6 TB/s 带宽。[Atlas 300I A2 官方规格](https://www.hiascend.com/zh/hardware/accelerator-card)

Atlas 800T A3 的官方页面给出整机 8 个昇腾处理器、最高 6.0 PFLOPS FP16，并支持扩展到最大 384 NPU 的超节点。若仅作平均理解，6.0 PFLOPS ÷ 8 约为 750 TFLOPS/NPU；但这是由**整机标称值推算**，不能替代单 NPU 的完整规格表。[Atlas 800T A3 官方页面](https://www.hiascend.com/hardware/ai-server/)

### 6.3 Ascend 950 与 Atlas 950 超节点（2026 路线图）

华为在 2025 年 9 月的全联接大会上公布了 950/960/970 路线图。核心变化是**自研 HBM、FP8/FP4 低精度和灵衢（UnifiedBus）超节点**。

| 产品 | 时间 | 显存/带宽 | 算力（官方口径） | 互联/形态 |
| --- | --- | --- | ---: | --- |
| Ascend 950PR | 2026 Q1 | 128 GB HiBL 1.0 / 1.6 TB/s | FP8 约 1 PFLOPS；FP4 约 2 PFLOPS | 灵衢 2 TB/s |
| Ascend 950DT | 2026 Q4 | 144 GB HiZQ 2.0 / 4 TB/s | 同 950PR | 灵衢 2 TB/s |
| Ascend 960 | 2027 Q4 | 自研 HBM，带宽更高 | 约为 950 的 2 倍 | 灵衢 |
| Ascend 970 | 2028 Q4 | 自研 HBM | 再翻一倍 | 灵衢 |
| Atlas 950 SuperPoD | 2026 Q4 | 8,192 NPU / 1,152 TB | FP8 约 8 EFLOPS；FP4 约 16 EFLOPS | 全光灵衢，聚合带宽约 16 PB/s |
| Atlas 960 SuperPoD | 2027 Q4 | 15,488 NPU | FP8 约 30 EFLOPS | 灵衢 |
| Atlas 950 SuperCluster | 2026 | 64 个 SuperPoD，50 万+ 卡 | FP8 约 524 EFLOPS | 集群级 |

几个容易忽略的细节：

- **950PR 与 950DT 分工不同**：PR（Prefill/Recommendation）用成本更低的 HiBL 1.0，DT（Decode/Training）用带宽更高的 HiZQ 2.0。同一代芯片用两种内存配置覆盖不同负载，是昇腾这代产品的重要思路。
- **950 的互联带宽为 2 TB/s**，明显高于 A3 时代的 784 GB/s，为 8,192 卡超节点提供基础。
- **路线图不等于现货**：上述时间与规格来自发布会，实际供货、CANN 版本和服务器形态仍需逐项确认。

### 6.4 昇腾软件与互联

```text
PyTorch / MindSpore
  → torch_npu / 框架适配
  → CANN 图引擎、算子库与 Runtime
  → HCCL（含 AICPU、AIV、CCU 等通信引擎）
  → Ascend NPU、灵衢 UnifiedBus / HCCS / RoCE
```

- **CANN**：涵盖编译、算子、Runtime、开发与性能工具；
- **Ascend C**：用于开发昇腾自定义算子；
- **HCCL**：完成 AllReduce、AllGather、ReduceScatter、Alltoall 等集合通信，950 上新增 CCU 等执行引擎；
- **灵衢（UnifiedBus）**：面向超节点的统一互联协议，支持全光组网；
- **MindCluster / MindIE**：分别面向集群调度运维和大模型推理。

对昇腾开发最重要的不是背下一张参数表，而是确认：**具体 Atlas 型号、NPU 数量、显存版本、CANN 版本、服务器拓扑和 HCCL 配置**。

## 7. AMD Instinct：以大显存和高 HBM 带宽竞争

AMD 数据中心 AI 产品采用 CDNA 架构，配套软件生态是 ROCm。2026 年的主线是 **MI350 量产 + MI450/Helios 登场**。

| 型号 | 架构 | 显存 | HBM 带宽 | BF16/FP16 Dense | FP8 Dense | FP4 | 状态 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| MI300X | CDNA 3 | 192 GB HBM3 | 5.3 TB/s | 约 1.31 PFLOPS | 约 2.61 PFLOPS | 不支持 | 存量 |
| MI325X | CDNA 3 | 256 GB HBM3e | 6.0 TB/s | 约 1.31 PFLOPS | 约 2.61 PFLOPS | 不支持 | 存量 |
| MI350X | CDNA 4 | 288 GB HBM3e | 8.0 TB/s | 约 2.3 PFLOPS | 约 4.6 PFLOPS | 约 9.2 PFLOPS | 量产 |
| MI355X | CDNA 4 | 288 GB HBM3e | 8.0 TB/s | 约 2.5 PFLOPS | 约 5.0 PFLOPS | 约 10.1 PFLOPS | 量产 |
| MI450 | CDNA 5 | 432 GB HBM4 | 19.6 TB/s | 官方未公布单卡口径 | 官方未公布单卡口径 | 官方未公布单卡口径 | 2026（路线图） |

MI325X 的显存容量达到 256 GB，峰值带宽为 6 TB/s；MI350X 则达到 288 GB、8 TB/s，并支持 MXFP4/MXFP6 等新数据类型。[AMD MI325X 官方规格](https://www.amd.com/en/products/accelerators/instinct/mi300/mi325x.html)、[AMD MI350X 官方规格](https://www.amd.com/en/products/accelerators/instinct/mi350/mi350x.html)

### 7.1 MI450 与 Helios：AMD 的机柜级答案

MI450 把单卡显存推到 **432 GB HBM4**、带宽 **19.6 TB/s**，正式进入 HBM4 时代。AMD 公开披露的重点更多在系统侧：

- **Helios 机柜**：72 张 MI450 组成一个 Scale-up 域；
- **UALink**：GPU 间开放互联协议，对标 NVLink；
- **Ultra Ethernet**：Scale-out 走标准以太网，降低对 InfiniBand 的依赖；
- **OpenAI** 是锚定客户，双方公布了多吉瓦级的部署计划。

对 AMD 来说，MI450 的胜负手不只是单卡参数，而是 **ROCm 7 + UALink + Ultra Ethernet** 这套组合能否把 72 卡机柜的效率跑出来。ROCm 7 在训练和推理栈上补齐了不少能力，但目标模型、算子和量化方案仍需逐项验证。

### 7.2 路线图

AMD 公布的后续路线是 **MI500（CDNA 6，HBM4e，2027）**。AMD 常用“相对 MI300X 的累计倍数”做宣传，这类数字跨越了多代产品和多种精度，只能作为方向参考，不能直接换算成单卡性能。

## 8. Intel：从 Gaudi 3 转向推理专用

### 8.1 Gaudi 3

Gaudi 3 是 Intel 面向训练和推理的 AI 加速器。PCIe 产品公开规格包括：

- 128 GB HBM；
- 3.7 TB/s HBM 峰值带宽；
- 支持 BF16、FP16、FP8 和 FP32；
- 集成以太网接口，强调基于标准网络的 Scale-out；
- 软件栈以 SynapseAI 为核心。

[Intel Gaudi 3 PCIe 产品说明](https://cdrdv2-public.intel.com/817488/Gaudi%203%20PCIe%20Product%20Brief_RB_1_V6.pdf)

Gaudi 的思路与 NVIDIA NVLink/NVSwitch 或昇腾超节点路线不同：它强调以标准以太网构建集群。实际是否合适，取决于目标框架支持、算子覆盖、集群网络设计和供应条件。

### 8.2 Crescent Island 与 Jaguar Shores

Intel 在 2025 年调整了加速器路线：Falcon Shores 不再作为独立商用产品，转而作为内部测试平台。对外的主力变成两颗：

| 产品 | 时间 | 关键规格 | 定位 |
| --- | --- | --- | --- |
| Crescent Island | 2026 送样，2027 上市 | Xe3P 架构；160 GB LPDDR5X；风冷 | 推理专用，强调单位 Token 成本 |
| Jaguar Shores | 2027 及以后 | 机柜级系统，细节未完全公开 | 对标 NVL 机柜 |

Crescent Island 值得单独注意：它**不用 HBM，而用 LPDDR5X**，牺牲带宽换容量和成本，明确瞄准“推理比训练更便宜”的市场。这与 NVIDIA Rubin CPX 的判断一致——推理负载正在分层，不是所有场景都需要最贵的 HBM。

## 9. 把主流产品放到同一张“能力地图”

![主流 AI 加速器显存容量与 HBM 带宽对比](../../public/images/ai-infra/accelerator-memory-bandwidth-map.svg)

这张图只比较显存容量和 HBM 峰值带宽，不代表端到端性能排名。可以观察到：

- H100 的峰值计算很强，但 80 GB 容量在超大模型推理中可能先成为限制；
- H200 主要通过更大、更快的 HBM 改善推理能力；
- B200/B300 与 MI350 系列同时站上 288 GB / 8 TB/s；
- Rubin 把带宽推到约 13 TB/s，MI450 则把容量和带宽同时推到 432 GB / 19.6 TB/s；
- Atlas 950DT 以 144 GB / 4 TB/s 进入 HBM4 之前的过渡区间，950PR 则用 128 GB / 1.6 TB/s 换取成本；
- Crescent Island 这类 LPDDR5X 产品不在这张图的坐标系里，不能因为带宽低就判定它没有价值。

## 10. 不同工作负载最看重什么

### 10.1 大模型预训练

优先关注：

- BF16/FP16/FP8 训练吞吐；
- HBM 容量与带宽；
- Scale-up 和 Scale-out 网络；
- AllReduce/ReduceScatter 效率；
- 框架稳定性、算子覆盖和故障恢复；
- 超节点域大小与光互联可靠性。

单卡快但多卡扩展差，无法高效完成大规模预训练。2026 年的新变量是：**超节点域从 8 卡、72 卡扩展到 144 卡甚至 8192 卡**，集合通信算法和故障域管理的重要性进一步上升。

### 10.2 大模型在线推理

优先关注：

- 权重是否能以较低 TP 放入显存；
- KV Cache 能容纳多少并发请求；
- HBM 带宽和低精度 Kernel；
- TTFT、TPOT、吞吐与调度能力；
- Tensor Parallel 通信延迟；
- 是否支持 PD 分离与 KV Cache 分层卸载。

Decode 经常 Memory-bound，因此不能只看 FP8/FP4 峰值。长上下文场景还要把 Prefill 和 Decode 分开算账，这也是 Rubin CPX、950PR/950DT 分工的由来。

### 10.3 微调和研发

优先关注：

- 单卡显存是否足够；
- PyTorch、LoRA/QLoRA、Checkpoint 和常用算子是否可用；
- 调试、Profiler 和社区资料是否完善；
- 云资源是否容易获得，按小时价格是否合理。

### 10.4 集合通信开发

对集合通信算子开发，还要额外关注：

- 单机内每张卡之间的物理拓扑；
- Scale-up 链路带宽和并发通道；
- 跨机 RoCE/InfiniBand/Ethernet 带宽；
- NUMA、PCIe Root Complex 与 NIC 亲和性；
- 通信库的算法、协议、Stream 和错误诊断能力。

### 10.5 超节点（Scale-up 域）选型

2026 年新增的一层判断：

| 维度 | 要问的问题 |
| --- | --- |
| 域大小 | 一个 Scale-up 域能放多少张卡？8、72、144 还是 8192？ |
| 域带宽 | 全互联还是分层？聚合带宽和单卡带宽分别是多少？ |
| 协议 | NVLink、UALink、灵衢还是以太网？是否开放、是否绑定厂商？ |
| 光互联 | 铜缆还是光？故障率和功耗如何？ |
| 软件 | 集合通信库是否针对该拓扑优化？是否支持容错和热迁移？ |

域越大，能容纳的 TP/EP 并行度越高，但交换机、光模块和供电的复杂度也指数上升。**不是所有模型都需要超节点**，中小规模推理用 8 卡服务器往往更划算。

## 11. 为什么峰值算力不能换算成 Tokens/s

假设某卡有 2 PFLOPS BF16，也不能直接得出它能生成多少 Token。还缺少：

- 模型参数量和架构；
- 实际使用 BF16、FP8 还是量化权重；
- Batch Size 和 Sequence Length；
- Prefill 与 Decode 的比例；
- KV Cache 数据类型；
- Kernel 有效利用率；
- Tensor Parallel 数量和通信；
- 推理引擎调度策略。

近似上限可以写成：

$$
Tokens/s\le\frac{Effective\ FLOPs/s}{FLOPs/Token}
$$

但 Decode 如果受 HBM 带宽限制，更相关的近似是：

$$
Tokens/s\le\frac{Effective\ Memory\ Bandwidth}{Bytes\ Read/Token}
$$

真实上限取这两种约束以及通信、调度约束中的较小者。HBM4 只是把第二个式子的分子抬高，不会改变这个分析方法。

## 12. 一套实用选卡流程

1. **确定工作负载**：训练、微调、离线推理还是在线服务；
2. **确定精度**：BF16、FP8、INT8、INT4 是否经过验证；
3. **计算容量**：权重、激活、优化器状态和 KV Cache 能否放下；
4. **判断瓶颈**：更可能受计算、HBM 带宽还是通信限制；
5. **检查多卡拓扑**：需要多少 TP/PP/DP，卡间和跨机链路如何；
6. **确认系统形态**：8 卡服务器够不够，是否需要 72 卡以上的超节点；
7. **验证软件支持**：目标模型、算子、量化和推理引擎是否成熟；
8. **跑真实 Benchmark**：使用自己的模型、Shape、并发和服务指标；
9. **计算总体成本**：硬件、网络、机房、功耗、迁移和运维都要计入。

## 13. 容易混淆的点

1. **TFLOPS 越高就一定越快吗？** 不一定，程序可能受显存、通信或软件效率限制。
2. **FP8 峰值能代表 BF16 训练性能吗？** 不能，精度和执行路径不同。
3. **Sparse 峰值能与 Dense 峰值直接比吗？** 不能，模型必须满足对应稀疏模式才能利用。
4. **显存容量大就一定吞吐高吗？** 不一定，容量决定放得下多少，带宽和算力决定处理速度。
5. **8 卡服务器算力等于单卡算力吗？** 不是，整机数字通常是多卡聚合值。
6. **H200 是 H100 的纯算力升级吗？** 主要升级是 HBM 容量与带宽。
7. **910B/910C 是所有官方文档中的产品名吗？** 不是，部署和兼容性更常按 Atlas A2/A3 及 950 系列的产品形态区分。
8. **纸面参数接近就代表迁移成本低吗？** 不代表，软件生态和算子成熟度非常关键。
9. **NVL144 是 144 张独立显卡吗？** 不是，是 72 个双 die 封装、按 144 个 GPU 计数，整柜算力不能除以 144 后当单卡规格。
10. **路线图产品能当现货采购吗？** 不能，发布时间、供货量和最终规格都可能变化，采购合同应写清型号与验收口径。
11. **超节点越大越好吗？** 不是，域越大通信和运维越复杂，要匹配模型并行度和预算。

## 14. 本文数据应该怎样使用

本文数据适合建立产品全景和数量级认知，不适合作为采购合同中的唯一依据。使用时应记录：

```text
厂商与准确型号：
PCIe / SXM / OAM / 整机形态：
Dense / Sparse：
数据类型：
功耗配置：
显存容量与带宽：
卡间与跨机互联：
超节点域大小与协议：
软件版本：
Benchmark 模型与 Shape：
```

## 15. 小结

- NVIDIA 当前主线是 Blackwell Ultra B300/GB300，Rubin NVL144 与 Rubin Ultra NVL576 已排入 2026～2027 路线图，优势是完整软硬件生态和机柜级 NVLink 域；
- H200、B300、Rubin 等产品说明显存容量和 HBM 带宽对大模型推理极其重要；
- 昇腾现役以 Atlas A2/A3 为主，2026 年进入 950PR/950DT 与 Atlas 950 SuperPoD 时代，自研 HBM、灵衢和 CANN/HCCL 是工程落地核心；
- AMD MI350 系列已量产，MI450（432 GB HBM4）与 Helios 机柜在 2026 参与竞争，ROCm 与 UALink 生态是关键变量；
- Intel 从 Gaudi 3 转向 Crescent Island 推理卡和 Jaguar Shores 机柜，走“低成本推理”的差异化路线；
- 任何峰值算力比较都必须统一精度、Dense/Sparse、单卡/整机口径；
- 2026 年起还要多问一句：这是一个 8 卡服务器，还是一个 72～8192 卡的超节点；
- 最终选型应以真实模型的端到端 Benchmark、稳定性和总体成本为准。

## 主要官方资料

- [NVIDIA H100 产品规格](https://www.nvidia.com/en-us/data-center/h100/)
- [NVIDIA Vera Rubin 平台](https://www.nvidia.com/en-us/data-center/vera-rubin/)
- [NVIDIA GB300 NVL72](https://www.nvidia.com/en-us/data-center/gb300-nvl72/)
- [NVIDIA HGX H200/B200/B300 参考架构](https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory/latest/components.html)
- [昇腾产品形态总览](https://www.hiascend.com/document/detail/en/AscendFAQ/ProduTech/productform/hardwaredesc_0001.html)
- [Atlas 300I A2 产品规格](https://www.hiascend.com/zh/hardware/accelerator-card)
- [Atlas 800T A3 产品规格](https://www.hiascend.com/hardware/ai-server/)
- [AMD Instinct 产品线](https://www.amd.com/en/products/accelerators/instinct.html)
- [AMD Instinct MI325X](https://www.amd.com/en/products/accelerators/instinct/mi300/mi325x.html)
- [AMD Instinct MI350X](https://www.amd.com/en/products/accelerators/instinct/mi350/mi350x.html)
- [Intel Gaudi 3 PCIe Product Brief](https://cdrdv2-public.intel.com/817488/Gaudi%203%20PCIe%20Product%20Brief_RB_1_V6.pdf)
- [Intel 数据中心 GPU 产品页](https://www.intel.com/content/www/us/en/products/details/discrete-gpus/data-center.html)

::: tip 关于路线图数据
华为 950/960/970、NVIDIA Rubin/Rubin Ultra、AMD MI450/MI500、Intel Crescent Island 的部分规格来自厂商发布会与路线图，产品未上市前可能调整。正式选型前请核对官网最新规格表，并向厂商索取对应形态的完整参数。
:::

---

[← 返回《单卡执行系统》目录](index.md) · [进入《训练与推理系统》 →](../training-inference/) · [返回首页 →](../../index.md)
