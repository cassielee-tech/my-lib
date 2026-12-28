// 侧栏保留全部章节，主线翻页和进度只使用必修章节。
type Lesson = { text: string, link: string, optional?: boolean }

function stage(title: string, goal: string, items: Lesson[]) {
  return { title, goal, items, required: items.filter(item => !item.optional) }
}

export const model = stage('模型全景', '画出一个 Decoder Block，标出梯度来自哪个张量。', [
  { text: '第 1 章｜从模型到集合通信', link: '/ai-basics/model-overview/01-from-model-to-collective-comm' },
  { text: '第 2 章｜张量、计算图与反向传播', link: '/ai-basics/model-overview/02-tensors-computation-graph-and-backprop' },
  { text: '第 3 章｜模型输入', link: '/ai-basics/model-overview/03-model-input' },
  { text: '第 4 章｜Self-Attention', link: '/ai-basics/model-overview/04-self-attention' },
  { text: '第 5 章｜完整 Decoder Block', link: '/ai-basics/model-overview/05-full-decoder-block' },
  { text: '第 6 章｜RoPE 与长上下文（选修）', link: '/ai-basics/model-overview/06-rope-and-long-context', optional: true },
])

export const device = stage('单卡执行系统', '画出计算流和通信流，标明梯度何时可读、何时可复用。', [
  { text: '第 1 章｜全景与性能分析', link: '/ai-basics/single-card/01-overview-and-performance-analysis' },
  { text: '第 2 章｜GPU/NPU 执行模型（选修）', link: '/ai-basics/single-card/02-gpu-and-npu-execution-model', optional: true },
  { text: '第 3 章｜存储层次与数据搬运', link: '/ai-basics/single-card/03-memory-hierarchy-and-data-movement' },
  { text: '第 4 章｜Kernel、Tiling 与流水线（选修）', link: '/ai-basics/single-card/04-kernel-tiling-and-pipeline', optional: true },
  { text: '第 5 章｜FLOPs、带宽与 Roofline', link: '/ai-basics/single-card/05-flops-bandwidth-and-roofline' },
  { text: '第 6 章｜Eager、计算图与图编译（选修）', link: '/ai-basics/single-card/06-eager-graph-and-graph-compilation', optional: true },
  { text: '第 7 章｜Stream、Event 与异步执行', link: '/ai-basics/single-card/07-stream-event-and-async-execution' },
  { text: '第 8 章｜数据类型、布局与融合（选修）', link: '/ai-basics/single-card/08-data-types-layout-and-fusion', optional: true },
])

export const training = stage('训练与推理系统', '估算一份梯度占多少显存，区分训练状态和一次同步的数据量。', [
  { text: '第 1 章｜训练循环', link: '/ai-basics/training-inference/01-training-loop' },
  { text: '第 2 章｜训练显存与计算优化', link: '/ai-basics/training-inference/02-training-memory-and-compute-optimization' },
  { text: '第 3 章｜推理与 KV Cache（选修）', link: '/ai-basics/training-inference/03-inference-and-kv-cache', optional: true },
  { text: '第 4 章｜后训练与对齐（选修）', link: '/ai-basics/training-inference/04-post-training-and-alignment', optional: true },
  { text: '第 5 章｜推理引擎与 KV Cache（选修）', link: '/ai-basics/training-inference/05-inference-engine-and-kv-cache', optional: true },
  { text: '第 6 章｜PD 调度与推理指标（选修）', link: '/ai-basics/training-inference/06-pd-scheduling-and-inference-metrics', optional: true },
])

export const partition = stage('并行策略 · 模型切分', '从张量的去向判断，哪些数据需要相加，哪些需要发往指定的卡。', [
  { text: '第 1 章｜MoE 与 Expert Parallel', link: '/ai-basics/parallelism/01-moe-expert-parallel' },
  { text: '第 2 章｜效率设计（选修）', link: '/ai-basics/parallelism/02-efficiency-design', optional: true },
  { text: '第 3 章｜系统分析', link: '/ai-basics/parallelism/03-llm-system-analysis' },
])

export const collectives = stage('集合通信', '手推四卡 Ring 的六轮收发，用消息大小和链路带宽估算耗时。', [
  { text: '第 1 章｜Collective 语义与代价模型', link: '/collective-comm/01-collective-semantics-and-cost-model' },
  { text: '第 2 章｜Ring AllReduce 推导', link: '/collective-comm/02-ring-allreduce-derivation' },
  { text: '第 3 章｜Tree、RD 与算法选择', link: '/collective-comm/03-tree-rd-and-algorithm-selection' },
  { text: '第 4 章｜AG、RS 与 AlltoAll', link: '/collective-comm/04-gather-scatter-alltoall' },
  { text: '第 5 章｜拓扑、分层与重叠', link: '/collective-comm/05-topology-hierarchy-and-overlap' },
])

export const parallel = stage('并行策略 · 分布式执行', '为 DP 和 TP 划分通信组，算出反向计算结束后还要等多久。', [
  { text: '第 4 章｜分布式基础', link: '/ai-basics/parallelism/04-distributed-basics' },
  { text: '第 5 章｜数据并行与 DDP', link: '/ai-basics/parallelism/05-data-parallel-and-ddp' },
  { text: '第 6 章｜Tensor Parallel', link: '/ai-basics/parallelism/06-tensor-parallel' },
  { text: '第 7 章｜Pipeline Parallel', link: '/ai-basics/parallelism/07-pipeline-parallel' },
  { text: '第 8 章｜Sequence/Context Parallel', link: '/ai-basics/parallelism/08-context-parallel' },
  { text: '第 9 章｜ZeRO、FSDP 与混合并行', link: '/ai-basics/parallelism/09-zero-fsdp-and-hybrid-parallel' },
])

export const ascend = stage('昇腾平台', '沿着 PyTorch、ProcessGroup 和 HCCL 追踪一次调用，区分提交和完成。', [
  { text: '第 0 章｜认识昇腾与 CANN', link: '/ascend-ecosystem/platform/00-intro-to-ascend-and-cann' },
  { text: '第 1 章｜Runtime 与任务执行', link: '/ascend-ecosystem/platform/01-runtime-and-task-execution' },
  { text: '第 2 章｜从 PyTorch 走向 HCCL', link: '/ascend-ecosystem/platform/02-from-pytorch-to-hccl' },
])

export const source = stage('HCCL 与 HCOMM 源码', '找出入口、算法选择和执行器注册点，再用样例设计自己的算子验证。', [
  { text: '0｜双仓全景与一次 AllReduce 的旅程', link: '/HCCL-HCOMM/source-study/00-two-repos-overview-and-call-chain' },
  { text: '1｜软件架构：分层、六族 API 与两仓边界', link: '/HCCL-HCOMM/source-study/01-software-architecture-and-six-api-families' },
  { text: '2｜控制面：通信域的一生', link: '/HCCL-HCOMM/source-study/02-control-plane-life-of-comm-domain' },
  { text: '3｜数据面：原语与资源', link: '/HCCL-HCOMM/source-study/03-data-plane-primitives-and-resources' },
  { text: '4｜通信引擎：模型、瀑布与三引擎编排', link: '/HCCL-HCOMM/source-study/04-comm-engines-and-three-engine-orchestration' },
  { text: '5｜集合通信算法与 selector 选择器', link: '/HCCL-HCOMM/source-study/05-algorithms-and-selector' },
  { text: '6｜AllReduce 调用链走读', link: '/HCCL-HCOMM/source-study/06-allreduce-call-chain-walkthrough' },
  { text: '7｜executor 与 template：执行机制', link: '/HCCL-HCOMM/source-study/07-executor-template' },
  { text: '8｜资源地基与 dlsym 解耦', link: '/HCCL-HCOMM/source-study/08-resource-foundation-and-dlsym' },
  { text: '9｜自定义算子开发：AI CPU 七步流程', link: '/HCCL-HCOMM/source-study/09-custom-operator-seven-steps' },
  { text: '10｜MC2 自定义算子框架与官方样例', link: '/HCCL-HCOMM/source-study/10-mc2-framework-and-official-examples' },
  { text: '11｜实战：examples 与第一个自定义算子', link: '/HCCL-HCOMM/source-study/11-hands-on-first-operator' },
  { text: '课程总结｜HCCL 与 HCOMM 源码阅读地图', link: '/HCCL-HCOMM/source-study/summary-source-code-reading-map' },
])

export const practice = stage('结课实战', '根据时间线诊断一次梯度同步变慢，再设计一组能检验判断的对照实验。', [
  { text: '四卡 AllReduce 为什么变慢了？', link: '/reviews/allreduce-workshop' }
])

export const stages = [model, device, training, partition, collectives, parallel, ascend, source, practice]
export const mainline = stages.flatMap((stage, index) =>
  stage.required.map(lesson => ({ ...lesson, stage: index }))
)
