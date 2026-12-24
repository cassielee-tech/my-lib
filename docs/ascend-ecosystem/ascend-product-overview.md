---
title: 昇腾产品全景（2026 年 12 月）
description: 汇总昇腾当前在售的处理器、加速卡、加速模块、服务器、超节点与开发者套件，给出官方算力、内存、互联、功耗和定位，并说明选型口径与常见命名陷阱。
---

# 昇腾产品全景：从处理器、加速卡到超节点

> 返回：[昇腾生态](index.md) · [首页](../index.md) ｜ 资料类型：参考手册（按需查）

> 数据核对日期：2026 年 12 月 3 日。本文按昇腾社区官网当前产品目录整理，规格取自各产品页；同一芯片存在多个 bin（档位），表中优先写最高档或官网主推档，实际采购以具体产品页、整机配置和合同规格为准。

## 本章导学

::: tip 本文只记住 3 件事
1. **先分清产品层级**：处理器是芯片，加速卡/模块是板卡，服务器是整机，SuperPoD 是超节点。四者的“算力”口径完全不同。
2. **昇腾当前主线是 A2 / A3 / A5 三代**：A2、A3 官方产品页都写“昇腾910”，行业里分别常叫 910B、910C；A5 是 950PR / 950DT。部署时仍要以 Atlas 产品名和 CANN 配套为准。
3. **看算力必须同时看精度、内存和互联**：FP16、FP8、MXFP4 不能直接横比；HBM 容量/带宽决定放不放得下、喂不喂得饱；灵衢、HCCS、RoCE 决定多卡能扩展多大。
:::

**建议读法**：先看第 1 节的产品谱系和第 2 节的全产品总表，再用第 3～7 节查具体品类；采购或方案选型直接看第 9 节。

## 1. 一张图看懂产品谱系

```mermaid
flowchart LR
    subgraph CHIP["处理器（芯片）"]
        A["昇腾310 / 310P<br/>边缘与推理"]
        B["昇腾910B（A2）<br/>训练与推理"]
        C["昇腾910（A3）<br/>训练与推理"]
        D["昇腾950PR / 950DT（A5）<br/>2026 新代"]
    end

    subgraph BOARD["板卡与模组"]
        E1["Atlas 300I Pro / 300I Duo / 300V<br/>310P 推理/视频卡"]
        E2["Atlas 300I A2<br/>HBM 推理卡"]
        F["Atlas 350 / 150<br/>950PR 推理卡"]
        G["Atlas 200I A2<br/>边缘加速模块"]
    end

    subgraph SYSTEM["整机与超节点"]
        H["Atlas 800 / 500 系列<br/>训练、推理、边缘服务器"]
        I["Atlas 650E / 850E<br/>950DT 风冷服务器与超节点"]
        J["Atlas 900 A3 / 950 SuperPoD<br/>液冷超节点"]
    end

    A --> E1
    B --> H
    C --> H
    C --> J
    D --> F
    D --> I
    D --> J

    style CHIP fill:#e8f1ff,stroke:#4a7bd0
    style BOARD fill:#eef8ee,stroke:#4a9d5f
    style SYSTEM fill:#fff4e5,stroke:#c9842a
```

> 这张图只表达“芯片 → 板卡 → 整机/超节点”的装配关系，不代表性能排序。同一颗芯片可以做成不同板卡、不同整机，算力与内存配置也会随档位变化。图中把 300I A2 与 310P 系列分开：官网产品页没有把 300I A2 标为 310P，因此不画芯片归属连线。

## 2. 全产品总表（2026 年 12 月）

下表收录 22 个硬件产品与开发套件：其中官网“产品”导航 20 个（处理器 2、超节点 4、服务器 7、加速卡 6、加速模块 1），另加产品页展示但导航未单列的 **Atlas 350**，以及开发者套件 **Atlas 200I DK A2**。**“最高配置”指该产品页列出的最高档，不代表所有出货配置。**

| 类别 | 产品 | 形态 | 关键算力（官网口径） | 内存 / 带宽 | 互联 / 扩展 | 一句话定位 |
| --- | --- | --- | --- | --- | --- | --- |
| 处理器 | **Ascend 950PR** | NPU 芯片 | MXFP4 1784 TFLOPS；FP8/HiF8 919；BF16/FP16 486 | 128 GB / 1.6 TB/s | 灵衢 2.0，最大 2 TB/s 双向 | Prefill 与推荐业务，吞吐优先 |
| 处理器 | **Ascend 950DT** | NPU 芯片 | MXFP4 2007 TFLOPS；FP8/HiF8 1034；BF16/FP16 547 | 144 GB / 4 TB/s | 灵衢 2.0，最大 2 TB/s 双向 | 全量训练与复杂推理，带宽优先 |
| 超节点 | **Atlas 950 SuperPoD** | 液冷超节点 | 1 EFLOPS FP8/HiF8；2 EFLOPS MXFP4（1024 卡整超节点） | 1024 × 96 GB 片上内存，4 TB/s；256 TB 全局内存 | 最大 1024 NPU，总带宽 1.72 PB/s | 万亿级大模型训练与中心推理 |
| 超节点 | **Atlas 900 A3 SuperPoD** | 液冷超节点 | 307.2 PFLOPS FP16（384 卡整超节点，最高档） | 384 × 128 GB 片上内存，3.2 TB/s（48 TB 统一编址） | 最大 384 NPU，D2D 双向理论 784 GB/s | A3 代大规模训练与推理 |
| 超节点 | **Atlas 850E** | 风冷超节点 | 单节点 14.27 PFLOPS MXFP4；7.35 PFLOPS FP8；3.88 PFLOPS FP16 | 8 × 96 GB HBM，4 TB/s | 96 或 768 NPU，整机 13.4 TB/s | 950DT 风冷超节点 |
| 超节点 | **Atlas 800 A3** | 风冷超节点 | 单节点 6.0 PFLOPS FP16（最高档） | 8 × 128 GB，3.2 TB/s；超节点 48 TB 统一编址 | 最大 384 NPU，D2D 784 GB/s | A3 代风冷超节点 |
| 服务器 | **Atlas 650E** | 14U 机架服务器 | 12.48 PFLOPS MXFP4；6.43 PFLOPS FP8；3.40 PFLOPS FP16 | 8 × 96 GB HBM，4 TB/s | 双机 16 NPU Full-mesh | 950DT 风冷推理服务器（官网定位低精推理） |
| 服务器 | **Atlas 800I A3 Server** | 10U 机架服务器 | 4.48 PFLOPS FP16 | 8 × 128/64 GB，3.2 TB/s | D2D 双向 784 GB/s | A3 代推理服务器 |
| 服务器 | **Atlas 800T A2** | 4U 机架服务器 | 3.0 PFLOPS FP16；6.0 POPS INT8；0.79 PFLOPS FP32 | 8 × 64 GB，1.6 TB/s | 8 × 200GE RoCE | A2 代训练服务器 |
| 服务器 | **Atlas 800I A2** | 4U 机架服务器 | 2.24 PFLOPS FP16；4.48 POPS INT8 | 8 × 64 GB / 1.6 TB/s，或 8 × 32 GB / 0.8 TB/s | 8 × 200GE RoCE | A2 代推理服务器 |
| 服务器 | **Atlas 800I A2 2UP** | 2U 机架服务器（6 FHFL + 2 FHHL） | 2.24 PFLOPS FP16；4.48 POPS INT8 | 随 NPU 卡配置 | PCIe 5.0 | 高算力密度中心推理 |
| 服务器 | **Atlas 800 推理服务器（型号：3000）** | 2U 机架服务器（最大 8 × 300I/V Pro） | 1120 TOPS INT8 | 随加速卡配置 | 最多 9 × PCIe 4.0 | 中心侧推理与视频分析 |
| 服务器 | **Atlas 500 Pro 智能边缘服务器（型号：3000）** | 2U 边缘服务器（最大 3 × 300I/V Pro） | 420 TOPS INT8 | 随加速卡配置 | 4 × 10/25GE + 2 × GE | 边缘侧推理与视频分析 |
| 加速卡 | **Atlas 350**（产品页收录） | PCIe 标卡 | 1561 TFLOPS MXFP4；804 TFLOPS FP8；804 TOPS INT8；425 TFLOPS FP16 | 112 GB HBM，1.4 TB/s | 灵衢多卡互联，最高 424 GB/s | 950PR 高显存推理卡 |
| 加速卡 | **Atlas 150** | PCIe 标卡 | 1561 TFLOPS MXFP4；804 TFLOPS FP8；804 TOPS INT8；425 TFLOPS FP16 | 84 GB HBM，1.4 TB/s | 灵衢多卡互联，最高 424 GB/s | 950PR 推理卡 |
| 加速卡 | **Atlas 300I A2** | PCIe 卡 | 560 TOPS INT8；280 TFLOPS FP16 | 32 GB / 0.8 TB/s，或 64 GB / 1.6 TB/s HBM | PCIe 5.0 | 通用推理加速卡 |
| 加速卡 | **Atlas 300I Duo** | PCIe 卡 | 280 TOPS INT8；140 TFLOPS FP16 | 96/48 GB LPDDR4X，408 GB/s | PCIe 4.0 x16 | 视频分析与推理 |
| 加速卡 | **Atlas 300I Pro** | PCIe 卡 | 140 TOPS INT8；70 TFLOPS FP16 | 24 GB LPDDR4X，204.8 GB/s | PCIe 4.0 x16 | 低功耗通用推理 |
| 加速卡 | **Atlas 300V Pro** | PCIe 卡 | 140 TOPS INT8；70 TFLOPS FP16 | 48 GB LPDDR4X，204.8 GB/s | PCIe 4.0 x16 | 128 路视频解析 |
| 加速卡 | **Atlas 300V** | PCIe 卡 | 100 TOPS INT8；50 TFLOPS FP16 | 24 GB LPDDR4X，204.8 GB/s | —（详细规格书） | 100 路视频解析 |
| 模块 | **Atlas 200I A2** | MXM 加速模块 | 20 TOPS INT8；10 TFLOPS FP16 | LPDDR4X 12/8/4 GB | 8-lane SerDes，PCIe 3.0 等 | 边端 AI 加速模块 |
| 开发套件 | **Atlas 200I DK A2** | 开发者套件 | 20 TOPS INT8 | LPDDR4X 12/24 GB，4266 Mbps | 2 × HDMI 2.0、USB 3.0、M.2 | 昇腾入门开发与原型验证 |

::: warning 同名不同配置很常见
同一产品名可能对应多个 bin、多个内存档位或多个整机配置。例如 Atlas 300I A2 有 32 GB / 64 GB 两档；Atlas 800T A2 有 3.0 / 2.5 PFLOPS FP16 两档；Atlas 850E 有 14.27 / 12.48 PFLOPS MXFP4 两档。本文写最高档，选型时必须再确认具体 SKU。
:::

::: info 目录边界
本文以昇腾社区官网当前“产品”导航的 20 个硬件产品为主，另收录产品页展示但导航未单列的 Atlas 350，以及开发者目录中的 Atlas 200I DK A2；CCAE 是导航内唯一的集群管理软件。部分存量资料中还会出现 Atlas 300T A2 等训练标卡、早期 Atlas 200/300/800 型号；它们可能仍在兼容性列表或存量项目中，但不再作为当前主推目录单列。采购前请以最新产品页和兼容性查询工具为准。
:::

## 3. 处理器：950PR 与 950DT 的分工

2026 年昇腾处理器的绝对主角是 **Ascend 950PR** 和 **Ascend 950DT**。两者不是简单的“高低配”，而是按负载特征做了内存与算力取舍。

| 规格项 | Ascend 950PR | Ascend 950DT |
| --- | ---: | ---: |
| 主要场景 | LLM Prefill、推荐业务 | LLM 全量训练、复杂推理 |
| Cube Core 数量 | 32 / 28 | 36 / 32 / 28 |
| Vector Core 数量 | 64 / 56 | 72 / 64 / 56 |
| Cube+Vector MXFP4 | 1784 / 1561 TFLOPS | 2007 / 1784 / 1561 TFLOPS |
| Cube+Vector FP8 / HiF8 | 919 / 804 TFLOPS | 1034 / 919 / 804 TFLOPS |
| Cube+Vector INT8 | 919 / 804 TOPS | 1034 / 919 / 804 TOPS |
| Cube+Vector BF16 / FP16 | 486 / 425 TFLOPS | 547 / 486 / 425 TFLOPS |
| Cube+Vector TF32 | 243 / 212 TFLOPS | 273 / 243 / 212 TFLOPS |
| 片上内存 | 128 / 112 / 84 GB | 144 / 96 GB |
| 内存带宽 | 1.6 / 1.4 TB/s | 4 TB/s |
| 灵衢互联 | 2.0，最大 2 TB/s 双向 | 2.0，最大 2 TB/s 双向 |
| PCIe | 5.0 x16，128 GB/s 双向 | 5.0 x16，128 GB/s 双向 |

### 3.1 为什么同一代要拆成 PR 和 DT

- **950PR（Prefill / Recommendation）**：Prefill 阶段计算密集、需要高吞吐，推荐业务又强调单位成本。950PR 用 128 GB / 1.6 TB/s 的配置把算力做高，适合“算得快、显存够用”的场景。
- **950DT（Decode / Training）**：Decode 和训练更依赖权重、KV Cache 与梯度的搬运，带宽和容量往往先成为瓶颈。950DT 把片上内存推到 144 GB、带宽推到 4 TB/s，算力也更高，适合“放得下、喂得饱”优先的场景。

这与 NVIDIA Rubin CPX、AMD 大显存路线是同一个产业信号：**Prefill 与 Decode 的负载差异已经大到值得用不同硬件分别承担。**

### 3.2 代际与官方命名

昇腾官方产品页更常按 **Atlas 产品形态**命名，而行业讨论喜欢用芯片代际：

| 代际 | 行业常见叫法 | 官方产品落点 | 记忆点 |
| --- | --- | --- | --- |
| 推理代 | Ascend 310 / 310P | Atlas 300I Pro、300V、300I Duo、Atlas 500 Pro（3000）、Atlas 800 推理服务器（3000） | 低功耗推理与视频解析 |
| A2 | Ascend 910B | Atlas 800T A2、800I A2 | 8 卡整机 2.24～3.0 PFLOPS FP16 |
| A3 | Ascend 910C（官方多写“昇腾910”） | Atlas 800 A3（含 800T A3 / 800I A3 款型）、900 A3 SuperPoD | 单 NPU 128 GB / 3.2 TB/s 量级 |
| A5 | Ascend 950PR / 950DT | Atlas 350/150、650E/850E、950 SuperPoD | HBM 84～144 GB 档、FP8/FP4、灵衢 2.0 |

::: tip 官方叫法与行业叫法
昇腾官网的 A2、A3 产品页都把 NPU 写作“昇腾910”，并不出现 910B/910C；910B、910C 是行业按代际区分的叫法。做兼容性、驱动和 HCCL 组网时，请使用 Atlas 产品名，不要只用芯片代际名。
:::

::: warning 不要用“910B/910C”直接下单
910B、910C 是行业叫法，不是昇腾官网所有页面都使用的产品名。实际采购、驱动/CANN 兼容性、HCCL 组网参数，都应以 **Atlas 800T A2、Atlas 800I A2、Atlas 800 A3、Atlas 900 A3 SuperPoD** 等官方型号为准。
:::

## 4. 加速卡与模块：从 950PR 标卡到 300I / 300V 推理卡

### 4.1 950PR 标卡：Atlas 350 与 Atlas 150

| 规格项 | Atlas 350 | Atlas 150 |
| --- | ---: | ---: |
| 处理器 | Ascend 950PR | Ascend 950PR |
| 形态 | 扩高（OH）× 全长（FL）× 双宽（DW）PCIe 标卡 | 扩高（OH）× 全长（FL）× 双宽（DW）PCIe 标卡 |
| MXFP4 | 1561 TFLOPS | 1561 TFLOPS |
| MXFP8 / HiF8 / MXFP6 | 804 TFLOPS | 804 TFLOPS |
| INT8 | 804 TOPS | 804 TOPS |
| FP16 / BF16 | 425 TFLOPS | 425 TFLOPS |
| 内存 | 112 GB HBM，1.4 TB/s | 84 GB HBM，1.4 TB/s |
| 卡间互联 | 2 卡 424 GB/s；4 卡 318 GB/s（双向） | 同左 |
| PCIe | 5.0 x16，128 GB/s 双向 | 同左 |
| 最大功耗 | ≤ 600 W | ≤ 600 W |
| 散热 | 被动散热 | 被动散热 |

**怎么选**：两者算力相同，差别主要在 HBM 容量。350 的 112 GB 更适合权重更大、KV Cache 更长或多模态并发的推理；150 的 84 GB 在模型能放下时成本更友好。

### 4.2 推理卡：300I / 300V 系列（含 310P 与 300I A2 两种档位）

Atlas 300I A2 的规格与 300I Pro / 300V 所用的 310P 明显不同：560 TOPS INT8、HBM、PCIe 5.0。下表把两者放在一起只为横向比较，不能按“同为 300I”直接套用同一套芯片假设和兼容性结论。

| 规格项 | Atlas 300I A2 | Atlas 300I Duo | Atlas 300I Pro | Atlas 300V Pro | Atlas 300V |
| --- | ---: | ---: | ---: | ---: | ---: |
| INT8 | 560 TOPS | 280 TOPS | 140 TOPS | 140 TOPS | 100 TOPS |
| FP16 | 280 TFLOPS | 140 TFLOPS | 70 TFLOPS | 70 TFLOPS | 50 TFLOPS |
| 内存 | 32 GB HBM / 0.8 TB/s；64 GB HBM / 1.6 TB/s | 96/48 GB LPDDR4X / 408 GB/s | 24 GB LPDDR4X / 204.8 GB/s | 48 GB LPDDR4X / 204.8 GB/s | 24 GB LPDDR4X / 204.8 GB/s |
| CPU | 8 core × 2.0 GHz | 16 core × 1.9 GHz | 8 core × 1.9 GHz | — | 8 core × 1.9 GHz |
| 视频能力 | 通用推理 | 256 路 1080P30 解码 | 通用推理 | 128 路 1080P30 解码 | 100 路 1080P25 解码 |
| 功耗 | 最大 350 W | 150 W | 72 W | 72 W | —（以产品页为准） |
| 形态 | 双槽全高全长 | 单槽全高全长 | 半高半长 | 半高半长 | 单槽半高半长 |
| PCIe | 5.0 | 4.0 x16 | 4.0 x16 | 4.0 x16 | —（详细规格书） |

**怎么选**：

- **大模型推理、要 HBM 带宽**：优先 300I A2，64 GB / 1.6 TB/s 档更适合长上下文与较大权重分片；
- **视频分析与推理混跑、要单卡大内存**：300I Duo 的 96 GB LPDDR4X 和 256 路解码很有针对性，但带宽低于 HBM；
- **低功耗、机箱空间紧**：300I Pro / 300V Pro 为 72 W 半高半长；300V 的功耗产品页未列出，按整机 BOM 确认。它们都适合多卡密度部署。
- **纯视频解析**：300V Pro 128 路、300V 100 路，按路数和编码需求选。

::: tip LPDDR4X 不是“低端”的同义词
300I Duo 用 LPDDR4X 换来了 96 GB 大容量和 150 W 低功耗，面向的是视频分析这类“容量与路数优先、带宽不极端”的负载。不要拿它的 408 GB/s 去和 HBM 卡比大模型吞吐。
:::

### 4.3 边缘模块：Atlas 200I A2

| 规格项 | Atlas 200I A2（20 TOPS 档） | Atlas 200I A2（8 TOPS 档） |
| --- | ---: | ---: |
| INT8 | 20 TOPS | 8 TOPS |
| FP16 | 10 TFLOPS | 4 TFLOPS |
| 内存 | LPDDR4X 12/8/4 GB | LPDDR4X 4 GB |
| CPU | 4 core × 1.6 GHz | 4 core × 1.0 GHz |
| 视频解码 | 40 路 1080P30，4 路 4K75 | 20 路 1080P30，2 路 4K75 |
| 视频编码 | 20 路 1080P30，3 路 4K50 | 12 路 1080P30，2 路 4K50 |
| 典型功耗 | 25 W | 21 W |
| 工作温度 | -20℃～+103℃ | 同左 |
| 尺寸 | 82 × 60 × 7 mm（MXM） | 同左 |

它把 CPU、AI 计算、编解码、ISP、图形输出集成在一个 MXM 模块里，适合机器人、无人机、智能工控、智能边缘设备等“功耗、温度、体积”都比绝对算力更重要的场景。

## 5. 服务器：训练、推理与边缘

| 规格项 | Atlas 650E | Atlas 800I A3 Server | Atlas 800T A2 | Atlas 800I A2 | Atlas 800I A2 2UP | Atlas 800（3000） | Atlas 500 Pro（3000） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 形态 | 14U | 10U | 4U | 4U | 2U | 2U | 2U 边缘 |
| NPU | 8 × 950DT | 8 × 昇腾910 | 8 × 昇腾910 | 8 × 昇腾910 | 6 FHFL + 2 FHHL | 8 × 300I/V Pro | 3 × 300I/V Pro |
| CPU | 2 × 鲲鹏950 | 4 × 鲲鹏920 | 4 × 鲲鹏920 | 4 × 鲲鹏920 | 鲲鹏 7270Z / 7280Z | 2 × 鲲鹏920 | 1 × 鲲鹏920 |
| 算力 | 12.48 PF MXFP4；6.43 PF FP8；3.40 PF FP16 | 4.48 PF FP16 | 3.0 PF FP16；6.0 POPS INT8；0.79 PF FP32 | 2.24 PF FP16；4.48 POPS INT8 | 2.24 PF FP16；4.48 POPS INT8 | 1120 TOPS INT8 | 420 TOPS INT8 |
| 片上内存 | 8 × 96 GB，4 TB/s | 8 × 128/64 GB，3.2 TB/s | 8 × 64 GB，1.6 TB/s | 8 × 64 GB / 1.6 TB/s，或 8 × 32 GB / 0.8 TB/s | 随 NPU 卡配置 | 随加速卡配置 | 随加速卡配置 |
| 系统内存 | 24 × DDR5 6400 | 32 × DDR5 5200 | 32 × DDR4 3200 | 32 × DDR4 3200 | DDR5 5200 | 32 × DDR4 2933 | 4 × DDR4 2933 |
| 网络 | UBoE / RoCE，每 NPU 400 Gbps | 8 × 400GE RoCE + 56 × 400GE 灵衢 | 8 × 200GE RoCE | 8 × 200GE RoCE | PCIe 5.0 扩展 | 9 × PCIe 4.0 | 4 × 10/25GE + 2 × GE |
| 供电 / 最大功耗 | 14.5 kW | 14.6 kW | 5.8 kW | 未突出 | 未突出 | 900 W / 2000 W 电源模块（额定） | 550/900 W 或 1200 W 电源模块（额定） |
| 散热 | 风冷 | 风冷 | 风冷 | 风冷 | 风冷 | 风冷 | 风冷 |

::: warning 功耗列不是同一口径
650E / 800I A3 / 800T A2 填的是整机最大输入功耗；Atlas 800（3000）与 500 Pro 填的是电源模块额定功率，不能直接与整机输入功耗横向比较。做机房供电预算时，以整机铭牌和配置清单为准。
:::

### 5.1 四个“训练/推理”服务器的区别

- **Atlas 650E**：950DT 代的 14U 风冷推理服务器，8 颗 NPU，双机可通过灵衢组成 16 颗 NPU Full-mesh。官网把它定位为 mxFP4 低精推理（Agent、AI Coding、内容审核、智能客服等）；若用于训练，需单独确认整机与软件支持。它是“没有液冷条件、又想要 950DT 带宽”的推理选择。
- **Atlas 800T A2**：A2 代训练服务器，8 卡 3.0 PFLOPS FP16，偏重训练和高算力密度。
- **Atlas 800I A2**：A2 代推理服务器，8 卡 2.24 PFLOPS FP16，提供 64 GB / 32 GB 两种 HBM 档位，面向生成式大模型推理。
- **Atlas 800I A3 Server**：A3 代推理服务器，8 卡 4.48 PFLOPS FP16，单机 1 TB 片上内存，强调大模型推理的容量与带宽。

### 5.2 高密度、边缘与中心推理服务器

- **Atlas 800I A2 2UP**：2U 机箱塞入 6 张 FHFL + 2 张 FHHL NPU 卡，整机仍有 2.24 PFLOPS FP16，适合机房空间紧张、以中心推理为主的场景。
- **Atlas 500 Pro 智能边缘服务器（型号：3000）**：2U 边缘服务器，最多 3 张 300I/V Pro，整机 420 TOPS INT8，支持 5℃～50℃ 长期工作，适合安防、交通、园区、商场等边缘环境。
- **Atlas 800 推理服务器（型号：3000）**：2U 中心推理服务器，最多 8 张 300I/V Pro，整机 1120 TOPS INT8，可提供 1024 路 1080P30 视频实时分析。

## 6. 超节点：Scale-up 域才是 2026 年的比较单位

| 规格项 | Atlas 950 SuperPoD | Atlas 900 A3 SuperPoD | Atlas 850E | Atlas 800 A3 |
| --- | ---: | ---: | ---: | ---: |
| 形态 | 16 计算柜 + 4 灵衢互联柜 | 12 计算柜 + 4 总线设备柜 | 14U 计算节点 | 10U 计算节点 |
| NPU | 最大 1024 × 950DT | 最大 384 × 昇腾910 | 8 × 950DT / 节点 | 8 × 昇腾910 / 节点 |
| CPU | 最大 256 × 鲲鹏950 | 最大 192 × 鲲鹏920 | 2 × 鲲鹏950 / 节点 | 4 × 鲲鹏920 / 节点 |
| 算力 | 1 EFLOPS FP8；2 EFLOPS MXFP4（1024 卡整超节点） | 307.2 PFLOPS FP16（384 卡整超节点，最高档） | 14.27 PFLOPS MXFP4；7.35 PFLOPS FP8；3.88 PFLOPS FP16 / 节点 | 6.0 PFLOPS FP16（最高档）/ 节点 |
| 片上内存 | 1024 × 96 GB，4 TB/s | 384 × 128 GB，3.2 TB/s | 8 × 96 GB，4 TB/s / 节点 | 8 × 128 GB，3.2 TB/s / 节点 |
| 统一编址 / 全局内存 | 256 TB 全局内存统一编址 | 48 TB 片上内存统一编址 | — | 48 TB 统一编址（384 卡） |
| 互联 | 总带宽 1.72 PB/s；单柜 64 × 1.68 TB/s | D2D 双向理论 784 GB/s；1:1 无收敛 | 整机 13.4 TB/s；96 或 768 卡 | D2D 双向 784 GB/s；最大 384 卡 |
| 散热 | 全液冷 | 计算柜液冷 + 总线柜风冷 | 风冷 | 风冷 |
| 典型场景 | 万亿模型训练、中心推理 | 大规模训练与推理 | 风冷机房 950DT 超节点 | 风冷机房 A3 超节点 |

::: warning 48 TB 不是“额外内存池”
900 A3 与 800 A3 的 48 TB 都是 **384 × 128 GB 片上内存的统一编址总量**，与表中“片上内存”是同一块容量，不能相加成 96 TB。只有 950 SuperPoD 的 256 TB 是官方独立给出的全局内存口径。
:::

### 6.1 超节点到底改变了什么

普通 8 卡服务器通过 PCIe/网卡做卡间通信，跨机再走 RoCE；超节点则把几十到上千张 NPU 放进一个 **Scale-up 域**，用灵衢/总线做统一编址和高带宽互联。它带来的不是单卡变快，而是：

1. **更大的 TP/EP 并行度**：模型可以切得更细，单机放不下的专家并行成为可能；
2. **更低的跨卡延迟**：AllReduce、AllToAll 不必每次都绕到 Scale-out 网络；
3. **更大的全局内存池**：如 950 SuperPoD 的 256 TB 统一编址，减少了“数据在哪个节点”的显式管理；
4. **更高的故障域复杂度**：域越大，光模块、交换、供电和运维的复杂度也越高。

### 6.2 950 SuperPoD 的规模口径要特别注意

昇腾社区当前产品页写的是 **最大 1024 × 昇腾950DT、总带宽 1.72 PB/s、1 EFLOPS FP8 / 2 EFLOPS MXFP4**，并注明支持 64 或 1024 卡配置。2025 年发布会曾给出更大的路线图数字，二者并不矛盾：**发布会讲的是长期路线，产品页讲的是当前可配置规格。** 做方案时以产品页和合同配置为准，不要把路线图数字直接写进采购清单。

## 7. 开发套件：Atlas 200I DK A2

| 规格项 | Atlas 200I DK A2 |
| --- | --- |
| AI 算力 | 20 TOPS INT8 |
| 内存 | LPDDR4X 12 GB / 24 GB，4266 Mbps |
| CPU | 1 × DaVinci V300 AI core @ 1.224 GHz；4 × TAISHANV200M @ 1.6 GHz |
| 存储 | eMMC 32/64/256 GB；M.2 2280 SSD；TF 卡；32 MB SPI Flash |
| 接口 | 3 × USB 3.0、1 × USB Type-C、40Pin 扩展、3.5 mm 音频 |
| 视频输出 | 2 × HDMI 2.0（最大 4K60）、1 × MIPI DSI 4-lane |
| 电源 | Type-C PD 20 V，标准 65 W |
| 尺寸 | 115.23 × 83.26 × 1.6 mm |

它适合入门学习、课程实验和边缘原型验证。真正做产品时，通常会把 200I A2 模块集成到自己的主板或整机中，而不是直接使用开发套件。

## 8. 软件与集群管理：硬件之外的“产品”

昇腾官网当前“产品”导航中的软件只有集群自智引擎 CCAE；CANN、MindSpore、MindIE 等在开发者目录。把软件补齐，才能理解一颗芯片怎样变成可用的算力：

| 软件 | 作用 | 与硬件的关系 |
| --- | --- | --- |
| **CANN** | 异构计算架构，含 GE 图引擎、Runtime、Ascend C、毕昇编译器、算子库等 | 把框架算子翻译成 NPU 指令 |
| **HCCL / HIXL** | 集合通信库 / 单边通信库 | 把多卡、多机连成一个通信域 |
| **MindSpore** | 深度学习框架 | 原生支持昇腾，也可与 PyTorch 并存 |
| **MindIE** | 大模型推理引擎 | 把模型部署到 Atlas 服务器/超节点 |
| **MindCluster** | 集群调度与运维 | 管理大规模训练/推理集群 |
| **MindStudio** | 开发工具链 | 算子开发、调试、Profiling |
| **MindX** | 应用使能 | 视觉、OCR、搜索等行业应用 |
| **CCAE** | 集群自智引擎 | 计算/网络/存储跨域健康评估、故障诊断、API 集成 |

::: tip 目录归属
上表中只有 CCAE 位于官网“产品”导航；CANN、HCCL/HIXL、MindSpore、MindIE、MindCluster、MindStudio、MindX 位于开发者目录，属于昇腾软件栈而非本文统计的硬件产品目录。
:::

::: tip 版本配套比“最新版”更重要
CANN、驱动/固件、torch_npu、MindSpore、MindIE 之间是一条版本链。本文不写具体版本号，是因为产品页和软件包会持续更新；部署时请查对应 CANN 版本的配套表，并以实际环境的 `npu-smi info` 和 `ASCEND_HOME_PATH` 为准。
:::

## 9. 按场景选型

| 场景 | 优先看什么 | 推荐起点 | 说明 |
| --- | --- | --- | --- |
| 万亿级大模型预训练 | FP8/FP4 算力、HBM 带宽、Scale-up 域、光互联可靠性 | Atlas 950 SuperPoD / Atlas 900 A3 SuperPoD | 域越大，TP/EP 并行度越高，但运维复杂度也越高 |
| 千亿级模型训练/后训练 | FP16/BF16 算力、HBM 容量、RoCE | Atlas 800T A2 / Atlas 800 A3 / Atlas 900 A3 SuperPoD | 风冷机房优先 800 A3；有液冷条件再上 900 A3。650E 官方定位低精推理，训练需单独确认 |
| 中心侧大模型推理 | HBM 容量/带宽、低精度 Kernel、TP 通信 | Atlas 650E / Atlas 850E / Atlas 800I A3 Server / Atlas 800I A2 | 长上下文优先 950DT（96/144 GB 档）或 A3 128 GB/卡；成本敏感选 A2 |
| 高密度推理 | 单机卡数、功耗、机房空间 | Atlas 800I A2 2UP / Atlas 800I A2 | 2UP 为 2U 8 卡；800I A2 为 4U 8 卡，按机柜空间选择 |
| 视频分析与智慧城市 | 解码路数、单卡内存、功耗 | Atlas 300I Duo / 300V Pro / 300V | 300I Duo 96 GB + 256 路；300V Pro 128 路 |
| 通用推理、低功耗 | 单卡功耗、半高半长、成本 | Atlas 300I Pro / Atlas 300V Pro | 72 W，适合多卡密度部署 |
| 边缘与机器人 | 功耗、温度、体积、接口 | Atlas 200I A2 / Atlas 500 Pro | -20℃～+103℃ 模块；2U 边缘服务器 |
| 学习与原型 | 价格、接口、社区资料 | Atlas 200I DK A2 | 20 TOPS，适合课程与原型 |
| 集群运维 | 健康评估、故障诊断、API | CCAE + MindCluster | 硬件规模越大，运维软件越重要 |

## 10. 口径与陷阱

1. **单卡、整机、超节点不能直接比**：Atlas 350 的 1561 TFLOPS 是单卡 MXFP4；Atlas 950 SuperPoD 的 2 EFLOPS 是 1024 卡 MXFP4。把整机数字除以卡数，只能得到平均值，不能替代单卡规格。
2. **FP16、FP8、MXFP4 不能横比**：低精度峰值更高，但是否能用取决于模型、量化和 Kernel 支持。
3. **HBM 与 LPDDR4X 不是同一类内存**：HBM 带宽高、成本高；LPDDR4X 容量大、功耗低，适合视频与边缘。
4. **“昇腾910”是官方产品页的统一写法**：A2 与 A3 都写“昇腾910”，但整机算力、内存和互联不同；910B/910C 只是行业代际叫法。采购要写清 Atlas 型号与代际。
5. **Atlas 800 A3 包含多个款型**：官网注明包含 Atlas 800T A3、Atlas 800I A3 Server 等，算力有 6.0 / 5.0 / 4.48 PFLOPS FP16 等档位。
6. **950 SuperPoD 的规模有“路线图”和“当前产品页”两个口径**：本文采用当前产品页的 1024 NPU；发布会数字用于判断方向，不用于合同。
7. **风冷与液冷是硬约束**：950 SuperPoD 需要全液冷；900 A3 是计算柜液冷 + 总线柜风冷；650E、850E、800 A3 面向通用风冷机房。机房条件往往比纸面算力更早决定选型。
8. **软件版本决定纸面算力能否兑现**：CANN、HCCL、MindIE 对新型号和新精度的支持有版本门槛，先确认目标模型和算子是否已适配。

## 11. 小结

- **处理器**：950PR 偏 Prefill/推荐，950DT 偏训练/Decode；两者都用灵衢 2.0，带宽最高 2 TB/s。
- **加速卡**：350/150 是 950PR 标卡，差别在 112 GB vs 84 GB HBM；300I A2 是通用推理主力；300I Duo/300V 系列主攻视频与低功耗推理。
- **服务器**：650E 是 950DT 风冷推理服务器；800T/800I A2 是 A2 训练/推理；800I A3 Server 是 A3 推理；Atlas 800（3000）/500 Pro 面向中心与边缘视频推理。
- **超节点**：950 SuperPoD（1024 卡、液冷、1.72 PB/s）与 900 A3 SuperPoD（384 卡、计算柜液冷 + 总线柜风冷、理论 784 GB/s D2D）是两条规模路线；850E/800 A3 把超节点能力带到风冷机房。
- **边缘与开发**：200I A2 模块覆盖 -20℃～+103℃ 的边端场景，200I DK A2 适合入门与原型。
- **选型**：先确定负载（训练/推理/视频/边缘）、精度和机房条件，再选产品层级；不要从“多少 TFLOPS”单指标反推。

## 主要官方资料

- [昇腾 NPU 处理器（950PR / 950DT）](https://www.hiascend.com/hardware/processor)
- [Atlas 超节点（950 SuperPoD / 900 A3 / 850E / 800 A3）](https://www.hiascend.com/hardware/cluster)
- [Atlas 服务器（650E / 800I A3 Server / 800T A2 / 800I A2 / 2UP / 3000 / 500 Pro）](https://www.hiascend.com/hardware/ai-server)
- [Atlas 加速卡（350 / 150 / 300I A2 / 300I Duo / 300V / 300V Pro / 300I Pro）](https://www.hiascend.com/hardware/accelerator-card)
- [Atlas 200I A2 加速模块](https://www.hiascend.com/hardware/accelerator-module-A2)
- [Atlas 200I DK A2 开发者套件技术规格](https://www.hiascend.com/developer/devboard/spec)
- [CCAE 集群自智引擎](https://www.hiascend.com/software/ccae)
- [CANN 主页](https://www.hiascend.com/cann)

::: tip 数据使用说明
本文用于建立产品全景和数量级认知，不作为采购合同的唯一依据。正式选型时至少记录：**准确产品名、SKU/档位、形态、精度口径、HBM 容量与带宽、整机/超节点配置、风冷/液冷条件、CANN 版本、目标模型与 Benchmark**。
:::

---

[← 返回昇腾生态](index.md) · [进入组网心智模型 →](ascend-network-mental-model.md) · [进入昇腾平台 →](platform/)

