import { posix } from 'node:path'
import { defineConfig } from 'vitepress'
import { withMermaid } from 'vitepress-plugin-mermaid'

/**
 * 正文图片和文件链接使用相对路径（如 `../../public/images/foo.svg`），这样
 * VS Code / Obsidian / Typora 的本地 Markdown 预览能直接渲染。VitePress 构建
 * 时再把指向 `public/` 的相对路径还原为站点根路径（`/images/foo.svg`），避免
 * Vite 报 “Assets in public directory cannot be imported from JavaScript”。
 */
function rewritePublicAssets(md: any) {
  const toPublicPath = (url: string, env: any) => {
    if (!url.startsWith('.') || !env?.relativePath) return url
    const [, pathname, suffix = ''] = /^([^?#]*)([?#].*)?$/.exec(url) ?? []
    const resolved = posix.normalize(posix.join(posix.dirname(env.relativePath), pathname))
    return resolved.startsWith('public/')
      ? `/${resolved.slice('public/'.length)}${suffix}`
      : url
  }

  const renderImage = md.renderer.rules.image
  md.renderer.rules.image = (tokens: any[], idx: number, options: any, env: any, self: any) => {
    const token = tokens[idx]
    const src = token.attrGet('src')
    if (src) token.attrSet('src', toPublicPath(src, env))
    return renderImage(tokens, idx, options, env, self)
  }

  const renderLink = md.renderer.rules.link_open
  if (renderLink) {
    md.renderer.rules.link_open = (tokens: any[], idx: number, options: any, env: any, self: any) => {
      const token = tokens[idx]
      const href = token.attrGet('href')
      if (href) token.attrSet('href', toPublicPath(href, env))
      return renderLink(tokens, idx, options, env, self)
    }
  }
}

export default withMermaid(defineConfig({
  lang: 'zh-CN',
  title: 'Cassie’s Stack',
  description: '记录 HCCL 开发主线课程、后端、效率工具与个人思考',
  base: '/my-lib/',
  cleanUrls: true,
  lastUpdated: true,
  sitemap: {
    hostname: 'https://cassielee-tech.github.io/my-lib/'
  },
  markdown: {
    math: true,
    config: rewritePublicAssets
  },
  mermaid: {
    flowchart: { wrappingWidth: 360 }
  },
  vite: {
    optimizeDeps: {
      include: ['fastdom', 'mermaid']
    }
  },

  head: [
    ['link', { rel: 'icon', type: 'image/svg+xml', href: '/my-lib/favicon.svg' }],
    ['meta', { property: 'og:type', content: 'website' }],
    ['meta', { property: 'og:site_name', content: 'Cassie’s Stack' }],
    [
      'script',
      {},
      "(function(){try{var d=document.documentElement;if(localStorage.getItem('vp-sidebar-collapsed')==='1')d.classList.add('sidebar-collapsed');if(localStorage.getItem('vp-aside-collapsed')==='1')d.classList.add('aside-collapsed')}catch(e){}})()"
    ]
  ],

  themeConfig: {
    nav: [
      { text: '首页', link: '/' },
      {
        text: 'AI基础',
        items: [
          { text: '专栏目录', link: '/AI基础/' },
          { text: '模型全景', link: '/AI基础/模型全景/' },
          { text: '训练与推理系统', link: '/AI基础/训练与推理系统/' },
          { text: '单卡执行系统', link: '/AI基础/单卡执行系统/' },
          { text: '并行策略', link: '/AI基础/并行策略/' }
        ]
      },
      { text: '集合通信', link: '/集合通信/' },
      {
        text: '昇腾生态',
        items: [
          { text: '专栏目录', link: '/昇腾生态/' },
          { text: '产品全景', link: '/昇腾生态/昇腾产品全景' },
          { text: '昇腾平台', link: '/昇腾生态/昇腾平台/' }
        ]
      },
      {
        text: 'HCCL & HCOMM',
        items: [
          { text: '专栏目录', link: '/HCCL-HCOMM/' },
          { text: '源码学习', link: '/HCCL-HCOMM/源码学习/' },
          { text: '参考手册', link: '/HCCL-HCOMM/参考手册/' },
          { text: 'AIE', link: '/HCCL-HCOMM/AIE/' }
        ]
      },
      { text: '实战复盘', link: '/实战复盘/' },
      { text: '后端知识', link: '/后端知识/' },
      { text: '工具与效率', link: '/工具与效率/' },
      { text: '个人杂谈', link: '/个人杂谈/' }
    ],

    sidebar: {
      '/AI基础/': [
        {
          text: 'AI基础',
          items: [
            { text: '专栏目录', link: '/AI基础/' },
            {
              text: '模型全景（第 1-6 章）', collapsed: false,
              items: [
                { text: '导读', link: '/AI基础/模型全景/' },
                { text: '⚡ 速通版｜模型全景', link: '/AI基础/模型全景/00-速通-上篇' },
                { text: '第 1 章｜从模型到集合通信', link: '/AI基础/模型全景/01-从模型到集合通信' },
                { text: '第 2 章｜张量、计算图与反向传播', link: '/AI基础/模型全景/02-张量、计算图与反向传播' },
                { text: '第 3 章｜模型输入', link: '/AI基础/模型全景/03-模型输入' },
                { text: '第 4 章｜Self-Attention', link: '/AI基础/模型全景/04-self-attention' },
                { text: '第 5 章｜完整 Decoder Block', link: '/AI基础/模型全景/05-完整Decoder-Block' },
                { text: '第 6 章｜RoPE 与长上下文（选修）', link: '/AI基础/模型全景/06-RoPE与长上下文' }
              ]
            },
            {
              text: '训练与推理系统（第 1-6 章）', collapsed: false,
              items: [
                { text: '导读', link: '/AI基础/训练与推理系统/' },
                { text: '⚡ 速通版｜训练与推理', link: '/AI基础/训练与推理系统/00-速通-下篇' },
                { text: '第 1 章｜训练循环', link: '/AI基础/训练与推理系统/01-训练循环' },
                { text: '第 2 章｜训练显存与计算优化', link: '/AI基础/训练与推理系统/02-训练显存与计算优化' },
                { text: '第 3 章｜推理与 KV Cache（选修）', link: '/AI基础/训练与推理系统/03-推理与KV-Cache' },
                { text: '第 4 章｜后训练与对齐（选修）', link: '/AI基础/训练与推理系统/04-后训练与对齐' },
                { text: '第 5 章｜推理引擎与 KV Cache（选修）', link: '/AI基础/训练与推理系统/05-推理引擎与KV-Cache' },
                { text: '第 6 章｜PD 调度与推理指标（选修）', link: '/AI基础/训练与推理系统/06-PD调度与推理指标' }
              ]
            },
            {
              text: '单卡执行系统（第 1-8 章 + 专题）', collapsed: false,
              items: [
                { text: '导读', link: '/AI基础/单卡执行系统/' },
                { text: '⚡ 速通版｜单卡执行', link: '/AI基础/单卡执行系统/00-速通-上篇' },
                { text: '第 1 章｜全景与性能分析', link: '/AI基础/单卡执行系统/01-全景与性能分析' },
                { text: '第 2 章｜GPU/NPU 执行模型', link: '/AI基础/单卡执行系统/02-GPU与NPU执行模型' },
                { text: '第 3 章｜存储层次与数据搬运', link: '/AI基础/单卡执行系统/03-存储层次与数据搬运' },
                { text: '第 4 章｜Kernel、Tiling 与流水线', link: '/AI基础/单卡执行系统/04-Kernel、Tiling与流水线' },
                { text: '第 5 章｜FLOPs、带宽与 Roofline', link: '/AI基础/单卡执行系统/05-FLOPs、带宽与Roofline' },
                { text: '第 6 章｜Eager、计算图与图编译', link: '/AI基础/单卡执行系统/06-Eager、计算图与图编译' },
                { text: '第 7 章｜Stream、Event 与异步执行', link: '/AI基础/单卡执行系统/07-Stream、Event与异步执行' },
                { text: '第 8 章｜数据类型、布局与融合', link: '/AI基础/单卡执行系统/08-数据类型、布局与融合' },
                { text: '专题｜2026 主流 AI 加速卡全景', link: '/AI基础/单卡执行系统/主流AI加速卡全景' }
              ]
            },
            {
              text: '并行策略（第 1-9 章）', collapsed: false,
              items: [
                { text: '导读', link: '/AI基础/并行策略/' },
                { text: '⚡ 速通版｜并行策略', link: '/AI基础/并行策略/00-速通-下篇' },
                { text: '第 1 章｜MoE 与 Expert Parallel', link: '/AI基础/并行策略/01-moe-expert-parallel' },
                { text: '第 2 章｜效率设计（选修）', link: '/AI基础/并行策略/02-效率设计' },
                { text: '第 3 章｜系统分析', link: '/AI基础/并行策略/03-大模型系统拆解' },
                { text: '第 4 章｜分布式基础', link: '/AI基础/并行策略/04-分布式基础' },
                { text: '第 5 章｜数据并行与 DDP', link: '/AI基础/并行策略/05-数据并行与DDP' },
                { text: '第 6 章｜Tensor Parallel', link: '/AI基础/并行策略/06-tensor-parallel' },
                { text: '第 7 章｜Pipeline Parallel', link: '/AI基础/并行策略/07-pipeline-parallel' },
                { text: '第 8 章｜Sequence/Context Parallel', link: '/AI基础/并行策略/08-context-parallel' },
                { text: '第 9 章｜ZeRO、FSDP 与混合并行', link: '/AI基础/并行策略/09-ZeRO、FSDP与混合并行' }
              ]
            }
          ]
        }
      ],
      '/集合通信/': [
        {
          text: '集合通信',
          items: [
            { text: '专栏目录', link: '/集合通信/' },
            { text: '⚡ 速通版｜集合通信', link: '/集合通信/00-速通' },
            { text: '第 1 章｜Collective 语义与代价模型', link: '/集合通信/01-Collective语义与代价模型' },
            { text: '第 2 章｜Ring AllReduce 推导', link: '/集合通信/02-Ring-AllReduce推导' },
            { text: '第 3 章｜Tree、RD 与算法选择', link: '/集合通信/03-Tree、RD与算法选择' },
            { text: '第 4 章｜AG、RS 与 AlltoAll', link: '/集合通信/04-gather-scatter-alltoall' },
            { text: '第 5 章｜拓扑、分层与重叠', link: '/集合通信/05-拓扑、分层与重叠' },
            { text: '下一步｜昇腾平台 →', link: '/昇腾生态/昇腾平台/' },
            { text: 'HCCL & HCOMM →', link: '/HCCL-HCOMM/' }
          ]
        }
      ],
      '/昇腾生态/': [
        {
          text: '昇腾生态',
          items: [
            { text: '专栏目录', link: '/昇腾生态/' },
            { text: '产品全景', link: '/昇腾生态/昇腾产品全景' },
            {
              text: '昇腾平台', collapsed: false,
              items: [
                { text: '导读', link: '/昇腾生态/昇腾平台/' },
                { text: '第 0 章｜认识昇腾与 CANN', link: '/昇腾生态/昇腾平台/00-认识昇腾与CANN' },
                { text: '第 1 章｜Runtime 与任务执行', link: '/昇腾生态/昇腾平台/01-Runtime与任务执行' },
                { text: '第 2 章｜从 PyTorch 走向 HCCL', link: '/昇腾生态/昇腾平台/02-从PyTorch走向HCCL' },
                { text: '笔记｜CANN Learning Hub', link: '/昇腾生态/昇腾平台/cann-learning-hub' }
              ]
            },
            { text: 'HCCL & HCOMM →', link: '/HCCL-HCOMM/' }
          ]
        }
      ],
      '/HCCL-HCOMM/': [
        {
          text: 'HCCL & HCOMM',
          items: [
            { text: '专栏目录', link: '/HCCL-HCOMM/' },
            { text: 'HCCL 与 HCOMM 源码学习', link: '/HCCL-HCOMM/源码学习/' },
            { text: 'HCCL 参考手册', link: '/HCCL-HCOMM/参考手册/' },
            { text: 'AIE｜AI Engineering', link: '/HCCL-HCOMM/AIE/' }
          ]
        }
      ],
      '/HCCL-HCOMM/AIE/': [
        {
          text: 'AIE｜AI Engineering',
          items: [
            { text: '专栏导览', link: '/HCCL-HCOMM/AIE/' },
            { text: '0｜现状调研：CANN 集合通信的 AI 工程化版图', link: '/HCCL-HCOMM/AIE/00-现状调研-CANN集合通信的AI工程化版图' },
            { text: 'HCCL & HCOMM →', link: '/HCCL-HCOMM/' }
          ]
        }
      ],
      '/HCCL-HCOMM/源码学习/': [
        {
          text: 'HCCL 与 HCOMM 源码学习',
          items: [
            { text: '课程导学', link: '/HCCL-HCOMM/源码学习/' },
            { text: '0｜双仓全景与调用链旅程', link: '/HCCL-HCOMM/源码学习/00-双仓全景与调用链旅程' },
            { text: '1｜软件架构与六族 API', link: '/HCCL-HCOMM/源码学习/01-软件架构与六族API' },
            { text: '2｜控制面：通信域的一生', link: '/HCCL-HCOMM/源码学习/02-控制面-通信域的一生' },
            { text: '3｜数据面：原语与资源', link: '/HCCL-HCOMM/源码学习/03-数据面-原语与资源' },
            { text: '4｜通信引擎与三引擎编排', link: '/HCCL-HCOMM/源码学习/04-通信引擎与三引擎编排' },
            { text: '5｜算法与 selector', link: '/HCCL-HCOMM/源码学习/05-算法与selector' },
            { text: '6｜AllReduce 调用链走读', link: '/HCCL-HCOMM/源码学习/06-AllReduce调用链走读' },
            { text: '7｜executor 与 template', link: '/HCCL-HCOMM/源码学习/07-executor-template' },
            { text: '8｜资源地基与 dlsym', link: '/HCCL-HCOMM/源码学习/08-资源地基与dlsym' },
            { text: '9｜自定义算子七步流程', link: '/HCCL-HCOMM/源码学习/09-自定义算子七步流程' },
            { text: '10｜MC2 框架与官方样例', link: '/HCCL-HCOMM/源码学习/10-MC2框架与官方样例' },
            { text: '11｜实战与第一个算子', link: '/HCCL-HCOMM/源码学习/11-实战与第一个算子' },
            { text: '课程总结｜源码阅读地图', link: '/HCCL-HCOMM/源码学习/总结-源码阅读地图' },
            { text: 'HCCL 参考手册 →', link: '/HCCL-HCOMM/参考手册/' }
          ]
        }
      ],
      '/HCCL-HCOMM/参考手册/': [
        {
          text: 'HCCL 参考手册',
              items: [
                { text: '导读', link: '/HCCL-HCOMM/参考手册/' },
                {
                  text: '总览', collapsed: true,
                  items: [
                    { text: 'HCCL 概述', link: '/HCCL-HCOMM/参考手册/总览/HCCL概述' },
                    { text: '算子与算法总览', link: '/HCCL-HCOMM/参考手册/总览/算子与算法总览' },
                    { text: 'L0/L1/L2 分级原理', link: '/HCCL-HCOMM/参考手册/总览/L0-L1-L2分级原理' },
                    { text: '集群组网总览', link: '/HCCL-HCOMM/参考手册/总览/集群组网总览' }
                  ]
                },
                {
                  text: '算子参考', collapsed: true,
                  items: [
                    { text: '目录', link: '/HCCL-HCOMM/参考手册/算子参考/' },
                    { text: 'AllReduce', link: '/HCCL-HCOMM/参考手册/算子参考/all_reduce' },
                    { text: 'AllGather', link: '/HCCL-HCOMM/参考手册/算子参考/all_gather' },
                    { text: 'AllGatherV', link: '/HCCL-HCOMM/参考手册/算子参考/all_gather_v' },
                    { text: 'Reduce', link: '/HCCL-HCOMM/参考手册/算子参考/reduce' },
                    { text: 'ReduceScatter', link: '/HCCL-HCOMM/参考手册/算子参考/reduce_scatter' },
                    { text: 'ReduceScatterV', link: '/HCCL-HCOMM/参考手册/算子参考/reduce_scatter_v' },
                    { text: 'Broadcast', link: '/HCCL-HCOMM/参考手册/算子参考/broadcast' },
                    { text: 'Scatter', link: '/HCCL-HCOMM/参考手册/算子参考/scatter' },
                    { text: 'AlltoAll/V/VC', link: '/HCCL-HCOMM/参考手册/算子参考/all_to_all_v' },
                    { text: 'Send / Recv', link: '/HCCL-HCOMM/参考手册/算子参考/send' },
                    { text: 'BatchSendRecv', link: '/HCCL-HCOMM/参考手册/算子参考/batch_send_recv' },
                    { text: 'Barrier', link: '/HCCL-HCOMM/参考手册/算子参考/barrier' }
                  ]
                },
                {
                  text: '算法参考', collapsed: true,
                  items: [
                    { text: '目录', link: '/HCCL-HCOMM/参考手册/算法参考/' },
                    { text: 'Ring', link: '/HCCL-HCOMM/参考手册/算法参考/ring' },
                    { text: 'Mesh/FullMesh', link: '/HCCL-HCOMM/参考手册/算法参考/fullmesh' },
                    { text: 'RHD（递归倍增）', link: '/HCCL-HCOMM/参考手册/算法参考/RHD递归倍增' },
                    { text: 'Star', link: '/HCCL-HCOMM/参考手册/算法参考/star' },
                    { text: 'NHR', link: '/HCCL-HCOMM/参考手册/算法参考/nhr' },
                    { text: 'NB', link: '/HCCL-HCOMM/参考手册/算法参考/nb' },
                    { text: 'AHC', link: '/HCCL-HCOMM/参考手册/算法参考/ahc' },
                    { text: 'Pipeline', link: '/HCCL-HCOMM/参考手册/算法参考/pipeline' },
                    { text: 'Pairwise', link: '/HCCL-HCOMM/参考手册/算法参考/pairwise' },
                    { text: '机制｜selector', link: '/HCCL-HCOMM/参考手册/算法参考/algo_selector' },
                    { text: '机制｜分层矩阵', link: '/HCCL-HCOMM/参考手册/算法参考/分层矩阵' },
                    { text: '机制｜组合', link: '/HCCL-HCOMM/参考手册/算法参考/算法组合' }
                  ]
                },
                {
                  text: '组网形态', collapsed: true,
                  items: [
                    { text: '目录', link: '/HCCL-HCOMM/参考手册/组网形态/' },
                    { text: 'RoCE 集群', link: '/HCCL-HCOMM/参考手册/组网形态/RoCE集群' },
                    { text: 'UB 超节点', link: '/HCCL-HCOMM/参考手册/组网形态/UB超节点' },
                    { text: '多平面网络', link: '/HCCL-HCOMM/参考手册/组网形态/多平面网络' },
                    { text: '层次化混合组网', link: '/HCCL-HCOMM/参考手册/组网形态/层次化混合组网' },
                    { text: '单机内部', link: '/HCCL-HCOMM/参考手册/组网形态/单机内部' },
                    { text: '整机形态', link: '/HCCL-HCOMM/参考手册/组网形态/整机形态' }
                  ]
                },
                {
                  text: '协议与传输', collapsed: true,
                  items: [
                    { text: '目录', link: '/HCCL-HCOMM/参考手册/协议与传输/' },
                    { text: 'HCCS/PCIe/SIO', link: '/HCCL-HCOMM/参考手册/协议与传输/hccs_pcie' },
                    { text: 'RoCE/RDMA', link: '/HCCL-HCOMM/参考手册/协议与传输/roce_rdma' },
                    { text: '对称内存', link: '/HCCL-HCOMM/参考手册/协议与传输/对称内存' },
                    { text: 'UB_MEM', link: '/HCCL-HCOMM/参考手册/协议与传输/ub_mem' },
                    { text: 'UB 网络（CTP/RTP/UBoE）', link: '/HCCL-HCOMM/参考手册/协议与传输/UB网络' },
                    { text: 'URMA', link: '/HCCL-HCOMM/参考手册/协议与传输/urma' }
                  ]
                },
                {
                  text: '通信域', collapsed: true,
                  items: [
                    { text: '目录', link: '/HCCL-HCOMM/参考手册/通信域/' },
                    { text: '创建方式', link: '/HCCL-HCOMM/参考手册/通信域/创建方式' },
                    { text: '配置', link: '/HCCL-HCOMM/参考手册/通信域/配置' }
                  ]
                },
                {
                  text: '通信引擎', collapsed: true,
                  items: [
                    { text: '目录', link: '/HCCL-HCOMM/参考手册/通信引擎/' },
                    { text: 'AICPU_TS', link: '/HCCL-HCOMM/参考手册/通信引擎/aicpu_ts' },
                    { text: 'AIV', link: '/HCCL-HCOMM/参考手册/通信引擎/aiv' },
                    { text: 'CCU', link: '/HCCL-HCOMM/参考手册/通信引擎/ccu' },
                    { text: 'Host CPU_TS', link: '/HCCL-HCOMM/参考手册/通信引擎/host_cpu_ts' }
                  ]
                },
                {
                  text: '执行模式', collapsed: true,
                  items: [
                    { text: '目录', link: '/HCCL-HCOMM/参考手册/执行模式/' },
                    { text: 'ACL Graph 图捕获', link: '/HCCL-HCOMM/参考手册/执行模式/ACL-Graph图捕获' },
                    { text: '框架集成', link: '/HCCL-HCOMM/参考手册/执行模式/框架集成' }
                  ]
                },
                {
                  text: '排障手册', collapsed: true,
                  items: [
                    { text: '总入口', link: '/HCCL-HCOMM/参考手册/排障手册/' },
                    { text: '定位流程', link: '/HCCL-HCOMM/参考手册/排障手册/定位流程' },
                    { text: 'EI 错误码全表', link: '/HCCL-HCOMM/参考手册/排障手册/EI错误码全表' },
                    { text: '案例｜精度', link: '/HCCL-HCOMM/参考手册/排障手册/案例/精度/' },
                    { text: '案例｜建链', link: '/HCCL-HCOMM/参考手册/排障手册/案例/建链/' },
                    { text: '案例｜整网', link: '/HCCL-HCOMM/参考手册/排障手册/案例/整网/' },
                    { text: '案例｜coredump', link: '/HCCL-HCOMM/参考手册/排障手册/案例/coredump/' },
                    { text: '案例｜资料配置', link: '/HCCL-HCOMM/参考手册/排障手册/案例/资料配置/' },
                    { text: '案例｜拦截', link: '/HCCL-HCOMM/参考手册/排障手册/案例/拦截/' },
                    { text: '案例｜AIC', link: '/HCCL-HCOMM/参考手册/排障手册/案例/aic/' },
                    { text: '案例｜AIV', link: '/HCCL-HCOMM/参考手册/排障手册/案例/aiv/' }
                  ]
                },
                {
                  text: '性能分析', collapsed: true,
                  items: [
                    { text: '目录', link: '/HCCL-HCOMM/参考手册/性能分析/' },
                    { text: '采集与分析', link: '/HCCL-HCOMM/参考手册/性能分析/采集与分析' },
                    { text: '慢快与拥塞', link: '/HCCL-HCOMM/参考手册/性能分析/慢快与拥塞' }
                  ]
                },
                {
                  text: '运行与约束', collapsed: true,
                  items: [
                    { text: '目录', link: '/HCCL-HCOMM/参考手册/运行与约束/' },
                    { text: '约束', link: '/HCCL-HCOMM/参考手册/运行与约束/约束' },
                    { text: '环境变量', link: '/HCCL-HCOMM/参考手册/运行与约束/环境变量' },
                    { text: '可靠性与安全', link: '/HCCL-HCOMM/参考手册/运行与约束/可靠性与安全' },
                    { text: '支持与构建', link: '/HCCL-HCOMM/参考手册/运行与约束/支持与构建' }
                  ]
                },
                {
                  text: '扩展机制', collapsed: true,
                  items: [
                    { text: '目录', link: '/HCCL-HCOMM/参考手册/扩展机制/' },
                    { text: '算法插件', link: '/HCCL-HCOMM/参考手册/扩展机制/算法插件' },
                    { text: 'MC2 与 RFC', link: '/HCCL-HCOMM/参考手册/扩展机制/mc2_and_rfc' }
                  ]
                }
              ]
        }
      ],
      '/实战复盘/': [
        {
          text: '实战复盘',
          items: [
            { text: '专栏目录', link: '/实战复盘/' },
            {
              text: '模板与方法论', collapsed: false,
              items: [
                { text: '复盘写作模板｜复盘手记', link: '/实战复盘/00-模板与方法论/复盘写作模板' },
                { text: 'SRS/SD 文档模板', link: '/实战复盘/00-模板与方法论/01-SRS_SD文档模板' },
                { text: '需求实验方法论参考', link: '/实战复盘/00-模板与方法论/需求实验方法论参考' },
                { text: '实验用例设计与脚本写法参考', link: '/实战复盘/00-模板与方法论/实验用例设计与脚本写法经验参考' }
              ]
            },
            {
              text: '需求迭代', collapsed: false,
              items: [
                {
                  text: '26RP4/01｜Reduce-64bit 分级算法', collapsed: true,
                  items: [
                    { text: '复盘｜Reduce 64bit 特殊规约分级算法', link: '/实战复盘/01-需求迭代/26RP4/01-Reduce-64bit与特殊规约分级算法/' },
                    { text: '前置知识', link: '/实战复盘/01-需求迭代/26RP4/01-Reduce-64bit与特殊规约分级算法/02-前置知识' },
                    { text: 'SE 设计', link: '/实战复盘/01-需求迭代/26RP4/01-Reduce-64bit与特殊规约分级算法/03-SE设计' },
                    { text: 'SRS/SD', link: '/实战复盘/01-需求迭代/26RP4/01-Reduce-64bit与特殊规约分级算法/04-SRS_SD' },
                    { text: '问题对齐', link: '/实战复盘/01-需求迭代/26RP4/01-Reduce-64bit与特殊规约分级算法/08-问题对齐-DPU-Reduce写非root用户输出buffer' },
                    { text: '经验总结', link: '/实战复盘/01-需求迭代/26RP4/01-Reduce-64bit与特殊规约分级算法/09-经验总结' }
                  ]
                },
                {
                  text: '26RP4/02｜AllGatherV/Reduce 零拷贝', collapsed: true,
                  items: [
                    { text: '复盘｜AllGatherV/Reduce 零拷贝实战', link: '/实战复盘/01-需求迭代/26RP4/02-AllGatherV与Reduce零拷贝模式/' },
                    { text: '预调研', link: '/实战复盘/01-需求迭代/26RP4/02-AllGatherV与Reduce零拷贝模式/01-预调研' },
                    { text: '前置知识', link: '/实战复盘/01-需求迭代/26RP4/02-AllGatherV与Reduce零拷贝模式/02-前置知识' },
                    { text: 'SE 设计', link: '/实战复盘/01-需求迭代/26RP4/02-AllGatherV与Reduce零拷贝模式/03-SE设计' },
                    { text: 'SRS/SD', link: '/实战复盘/01-需求迭代/26RP4/02-AllGatherV与Reduce零拷贝模式/04-SRS_SD' },
                    { text: '经验总结', link: '/实战复盘/01-需求迭代/26RP4/02-AllGatherV与Reduce零拷贝模式/09-经验总结' }
                  ]
                }
              ]
            },
            {
              text: '问题修复', collapsed: false,
              items: [
                { text: '01｜UBOE/UB_RTP 建链端口注入实战', link: '/实战复盘/02-问题修复/01-UBOE与UB_RTP建链端口注入实战' },
                {
                  text: '02｜HCCL aclgraph 零拷贝方案', collapsed: true,
                  items: [
                    { text: 'SE 设计', link: '/实战复盘/02-问题修复/02-HCCL-aclgraph模式零拷贝方案/03-SE设计' }
                  ]
                }
              ]
            },
            {
              text: '研讨笔记', collapsed: false,
              items: [
                {
                  text: 'AllGather Selector 算法选择策略研究', collapsed: true,
                  items: [
                    { text: '研究合集（决策树 · 代价模型 · Corner Case）', link: '/实战复盘/03-研讨笔记/allgather-selector-算法选择策略研究/' }
                  ]
                }
              ]
            }
          ]
        }
      ],
      '/后端知识/': [{ text: '后端知识', items: [{ text: '目录', link: '/后端知识/' }] }],
      '/工具与效率/': [
        {
          text: '工具与效率',
          items: [
            { text: '目录', link: '/工具与效率/' },
            { text: 'VS Code + SSH + Jupyter', link: '/工具与效率/vscode-remote-ssh-jupyter' },
            { text: 'Linux 服务器常用命令速查', link: '/工具与效率/Linux服务器常用命令速查' },
            { text: 'CANN 常用命令速查', link: '/工具与效率/CANN常用命令' },
            { text: 'Git 实用速查', link: '/工具与效率/Git实用速查' },
            { text: 'VS Code 快捷键速查', link: '/工具与效率/VSCode快捷键速查' },
            { text: 'opencode 使用教程', link: '/工具与效率/opencode使用教程' },
            { text: 'Ghostty 快捷键速查', link: '/工具与效率/Ghostty快捷键速查' },
            { text: 'macOS 快捷键速查', link: '/工具与效率/macOS快捷键速查' },
            { text: 'Vim 常用按键与技巧', link: '/工具与效率/Vim常用按键与技巧' }
          ]
        }
      ],
      '/个人杂谈/': [
        {
          text: '个人杂谈',
          items: [
            { text: '专栏目录', link: '/个人杂谈/' },
            {
              text: '读书笔记',
              collapsed: true,
              items: [
                { text: '《金刚经》研读笔记', link: '/个人杂谈/《金刚经》研读笔记' },
                { text: '《金字塔原理》读书笔记', link: '/个人杂谈/《金字塔原理》读书笔记' },
                { text: '《认知觉醒》读书笔记', link: '/个人杂谈/《认知觉醒》读书笔记' },
                { text: '《当下的力量》读书笔记', link: '/个人杂谈/《当下的力量》读书笔记' }
              ]
            },
            {
              text: 'AI 观察',
              collapsed: true,
              items: [
                { text: '2026 热门 AI Agent 产品地图', link: '/个人杂谈/01-2026热门AIAgent产品地图' },
                { text: 'AI Agent 工程化知识树', link: '/个人杂谈/AIAgent工程化知识树' },
                { text: 'AI Coding：从代码补全到智能体协作', link: '/个人杂谈/AICoding-从代码补全到智能体协作' },
                { text: '实用提示词收集', link: '/个人杂谈/实用提示词收集' }
              ]
            },
            {
              text: '生活与健康',
              collapsed: true,
              items: [
                { text: '《健身解剖完全手册》学习笔记', link: '/个人杂谈/《健身解剖完全手册》学习笔记' },
                { text: 'ADHD 日常管理指南', link: '/个人杂谈/ADHD日常管理指南' },
                { text: '日常抗焦虑指南', link: '/个人杂谈/日常抗焦虑指南' },
                { text: '生活化养生指南', link: '/个人杂谈/生活化养生指南' },
                { text: '柴犬日常养护笔记', link: '/个人杂谈/柴犬日常养护笔记' }
              ]
            }
          ]
        }
      ]
    },

    search: { provider: 'local' },
    outline: { label: '本页目录', level: [2, 3] },
    docFooter: { prev: '上一篇', next: '下一篇' },
    lastUpdated: { text: '最后更新于' },
    returnToTopLabel: '返回顶部',
    sidebarMenuLabel: '目录',
    darkModeSwitchLabel: '主题',
    socialLinks: [{ icon: 'github', link: 'https://github.com/cassielee-tech' }]
  }
}))
