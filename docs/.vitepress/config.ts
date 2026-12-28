import { posix } from 'node:path'
import { defineConfig } from 'vitepress'
import { withMermaid } from 'vitepress-plugin-mermaid'
import {
  model, device, training, partition, collectives, parallel, ascend, source, practice,
  mainline, stages
} from './course'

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
      if (href) {
        const url = toPublicPath(href, env)
        token.attrSet('href', url)
        // 独立实验工具是静态 HTML，让浏览器直接打开，避免被文档路由接管。
        if (/^\/tools\/.*\.html(?:[?#]|$)/.test(url)) {
          token.attrSet('target', '_blank')
          token.attrSet('rel', 'noopener')
        }
      }
      return renderLink(tokens, idx, options, env, self)
    }
  }
}

export default withMermaid(defineConfig({
  lang: 'zh-CN',
  title: 'Cassie’s Stack',
  description: 'HCCL 算子开发课程、双仓源码、集合通信实战与个人笔记',
  base: '/my-lib/',
  cleanUrls: true,
  lastUpdated: true,
  // 默认翻页由侧栏顺序决定，但主线要跨专栏并跳过选修和参考资料。
  transformPageData({ relativePath, frontmatter }) {
    const index = mainline.findIndex(lesson => lesson.link + '.md' === '/' + relativePath)
    if (index < 0) return
    frontmatter.courseIndex = index
    const neighbor = (i: number) => {
      const { link, text, stage } = mainline[i]
      return { link, text: stage === mainline[index].stage ? text : stages[stage].title + ' · ' + text }
    }
    frontmatter.prev ??= index ? neighbor(index - 1) : { text: '学习路线', link: '/learning-path' }
    frontmatter.next ??= index + 1 < mainline.length
      ? neighbor(index + 1)
      : { text: '更多实战复盘', link: '/reviews/' }
  },
  // 不把非站点内容渲染成页面：public/ 内的源文件、本地草稿与未发布需求预调研
  srcExclude: [
    'public/**',
    'note.md',
    'reviews/01-requirements/26RP4/03-alltoallvc-graph-sym-aicpu-cache/**'
  ],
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
      { text: '学习路线', link: '/learning-path' },
      {
        text: 'AI基础',
        items: [
          { text: '专栏目录', link: '/ai-basics/' },
          { text: '模型全景', link: '/ai-basics/model-overview/' },
          { text: '单卡执行系统', link: '/ai-basics/single-card/' },
          { text: '训练与推理系统', link: '/ai-basics/training-inference/' },
          { text: '并行策略', link: '/ai-basics/parallelism/' }
        ]
      },
      { text: '集合通信', link: '/collective-comm/' },
      {
        text: '昇腾生态',
        items: [
          { text: '专栏目录', link: '/ascend-ecosystem/' },
          { text: '昇腾平台（课程）', link: '/ascend-ecosystem/platform/' },
          { text: '产品全景', link: '/ascend-ecosystem/ascend-product-overview' },
          { text: '组网心智模型', link: '/ascend-ecosystem/ascend-network-mental-model' }
        ]
      },
      {
        text: 'HCCL & HCOMM',
        items: [
          { text: '专栏目录', link: '/HCCL-HCOMM/' },
          { text: '源码学习', link: '/HCCL-HCOMM/source-study/' },
          { text: '参考手册', link: '/HCCL-HCOMM/reference/' },
          { text: 'AIE', link: '/HCCL-HCOMM/AIE/' }
        ]
      },
      { text: '实战复盘', link: '/reviews/' },
      { text: '工具与效率', link: '/tools/' },
      { text: '个人杂谈', link: '/personal/' }
    ],

    sidebar: {
      '/ai-basics/': [
        {
          text: 'AI基础',
          items: [
            { text: '专栏目录', link: '/ai-basics/' },
            {
              text: '模型全景（第 1-6 章）', collapsed: true,
              items: [
                { text: '导读', link: '/ai-basics/model-overview/' },
                { text: '⚡ 速通版｜模型全景', link: '/ai-basics/model-overview/00-quickstart' },
                ...model.items,
              ]
            },
            {
              text: '单卡执行系统（第 1-8 章 + 专题）', collapsed: true,
              items: [
                { text: '导读', link: '/ai-basics/single-card/' },
                { text: '⚡ 速通版｜单卡执行', link: '/ai-basics/single-card/00-quickstart' },
                ...device.items,
                { text: '专题｜2026 主流 AI 加速卡全景（选修）', link: '/ai-basics/single-card/mainstream-ai-accelerators' }
              ]
            },
            {
              text: '训练与推理系统（第 1-6 章）', collapsed: true,
              items: [
                { text: '导读', link: '/ai-basics/training-inference/' },
                { text: '⚡ 速通版｜训练与推理', link: '/ai-basics/training-inference/00-quickstart' },
                ...training.items,
              ]
            },
            {
              text: '并行策略（第 1-9 章）', collapsed: true,
              items: [
                { text: '导读', link: '/ai-basics/parallelism/' },
                { text: '⚡ 速通版｜并行策略', link: '/ai-basics/parallelism/00-quickstart' },
                ...partition.items,
                { text: '第 3 章后先读集合通信 →', link: collectives.required[0].link },
                ...parallel.items,
                { text: '下一步｜昇腾平台 →', link: ascend.required[0].link }
              ]
            }
          ]
        }
      ],
      '/collective-comm/': [
        {
          text: '集合通信',
          items: [
            { text: '专栏目录', link: '/collective-comm/' },
            { text: '⚡ 速通版｜集合通信', link: '/collective-comm/00-quickstart' },
            ...collectives.items,
            { text: '🧪 原语交互实验室', link: '/tools/collective-primitives-lab.html', target: '_blank', rel: 'noopener' },
            { text: '下一步｜并行策略第 4 章 →', link: parallel.required[0].link },
            { text: 'HCCL & HCOMM →', link: '/HCCL-HCOMM/' }
          ]
        }
      ],
      '/ascend-ecosystem/': [
        {
          text: '昇腾生态',
          items: [
            { text: '专栏目录', link: '/ascend-ecosystem/' },
            {
              text: '课程｜昇腾平台', collapsed: false,
              items: [
                { text: '导读', link: '/ascend-ecosystem/platform/' },
                ...ascend.items,
              ]
            },
            {
              text: '参考资料', collapsed: false,
              items: [
                { text: '产品全景', link: '/ascend-ecosystem/ascend-product-overview' },
                { text: '组网心智模型', link: '/ascend-ecosystem/ascend-network-mental-model' },
                { text: '笔记｜CANN Learning Hub', link: '/ascend-ecosystem/platform/cann-learning-hub' }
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
            { text: 'HCCL 与 HCOMM 源码学习', link: '/HCCL-HCOMM/source-study/' },
            { text: 'HCCL 参考手册', link: '/HCCL-HCOMM/reference/' },
            { text: 'AIE｜AI Engineering', link: '/HCCL-HCOMM/AIE/' }
          ]
        }
      ],
      '/HCCL-HCOMM/AIE/': [
        {
          text: 'AIE｜AI Engineering',
          items: [
            { text: '导读', link: '/HCCL-HCOMM/AIE/' },
            { text: '0｜现状调研：CANN 集合通信的 AI 工程化版图', link: '/HCCL-HCOMM/AIE/00-cann-collective-comm-ai-engineering-landscape' },
            { text: '1｜HCCL 技能包：一键安装与使用指南', link: '/HCCL-HCOMM/AIE/01-hccl-skills-quickstart' },
            { text: 'HCCL & HCOMM →', link: '/HCCL-HCOMM/' }
          ]
        }
      ],
      '/HCCL-HCOMM/source-study/': [
        {
          text: 'HCCL 与 HCOMM 源码学习',
          items: [
            { text: '导读', link: '/HCCL-HCOMM/source-study/' },
            ...source.items,
            { text: '下一步｜结课实战 →', link: practice.required[0].link },
            { text: 'HCCL 参考手册 →', link: '/HCCL-HCOMM/reference/' }
          ]
        }
      ],
      '/HCCL-HCOMM/reference/': [
        {
          text: 'HCCL 参考手册',
              items: [
                { text: '导读', link: '/HCCL-HCOMM/reference/' },
                {
                  text: '总览', collapsed: true,
                  items: [
                    { text: 'HCCL 概述', link: '/HCCL-HCOMM/reference/overview/hccl-overview' },
                    { text: '算子与算法总览', link: '/HCCL-HCOMM/reference/overview/operators-and-algorithms-overview' },
                    { text: 'L0/L1/L2 分级原理', link: '/HCCL-HCOMM/reference/overview/l0-l1-l2-grading-principles' },
                    { text: '集群组网总览', link: '/HCCL-HCOMM/reference/overview/cluster-networking-overview' }
                  ]
                },
                {
                  text: '算子参考', collapsed: true,
                  items: [
                    { text: '目录', link: '/HCCL-HCOMM/reference/operators/' },
                    { text: 'AllReduce', link: '/HCCL-HCOMM/reference/operators/all_reduce' },
                    { text: 'Reduce', link: '/HCCL-HCOMM/reference/operators/reduce' },
                    { text: 'ReduceScatter', link: '/HCCL-HCOMM/reference/operators/reduce_scatter' },
                    { text: 'ReduceScatterV', link: '/HCCL-HCOMM/reference/operators/reduce_scatter_v' },
                    { text: 'AllGather', link: '/HCCL-HCOMM/reference/operators/all_gather' },
                    { text: 'AllGatherV', link: '/HCCL-HCOMM/reference/operators/all_gather_v' },
                    { text: 'Broadcast', link: '/HCCL-HCOMM/reference/operators/broadcast' },
                    { text: 'Scatter', link: '/HCCL-HCOMM/reference/operators/scatter' },
                    { text: 'AlltoAll/V/VC', link: '/HCCL-HCOMM/reference/operators/all_to_all_v' },
                    { text: 'Send', link: '/HCCL-HCOMM/reference/operators/send' },
                    { text: 'Recv', link: '/HCCL-HCOMM/reference/operators/recv' },
                    { text: 'BatchSendRecv', link: '/HCCL-HCOMM/reference/operators/batch_send_recv' },
                    { text: 'Barrier', link: '/HCCL-HCOMM/reference/operators/barrier' }
                  ]
                },
                {
                  text: '算法参考', collapsed: true,
                  items: [
                    { text: '目录', link: '/HCCL-HCOMM/reference/algorithms/' },
                    { text: '机制｜selector', link: '/HCCL-HCOMM/reference/algorithms/algo_selector' },
                    { text: '机制｜组合', link: '/HCCL-HCOMM/reference/algorithms/algorithm-combinations' },
                    { text: '机制｜分层矩阵', link: '/HCCL-HCOMM/reference/algorithms/hierarchical-matrix' },
                    { text: 'Ring', link: '/HCCL-HCOMM/reference/algorithms/ring' },
                    { text: 'Mesh/FullMesh', link: '/HCCL-HCOMM/reference/algorithms/fullmesh' },
                    { text: 'RHD（递归倍增）', link: '/HCCL-HCOMM/reference/algorithms/rhd-recursive-doubling' },
                    { text: 'Star', link: '/HCCL-HCOMM/reference/algorithms/star' },
                    { text: 'NHR', link: '/HCCL-HCOMM/reference/algorithms/nhr' },
                    { text: 'NB', link: '/HCCL-HCOMM/reference/algorithms/nb' },
                    { text: 'AHC', link: '/HCCL-HCOMM/reference/algorithms/ahc' },
                    { text: 'Pipeline', link: '/HCCL-HCOMM/reference/algorithms/pipeline' },
                    { text: 'Pairwise', link: '/HCCL-HCOMM/reference/algorithms/pairwise' }
                  ]
                },
                {
                  text: '组网形态', collapsed: true,
                  items: [
                    { text: '目录', link: '/HCCL-HCOMM/reference/topology/' },
                    { text: '单机内部', link: '/HCCL-HCOMM/reference/topology/intra-node' },
                    { text: 'RoCE 集群', link: '/HCCL-HCOMM/reference/topology/roce-cluster' },
                    { text: 'UB 超节点', link: '/HCCL-HCOMM/reference/topology/ub-supernode' },
                    { text: '多平面网络', link: '/HCCL-HCOMM/reference/topology/multi-plane-network' },
                    { text: '层次化混合组网', link: '/HCCL-HCOMM/reference/topology/hierarchical-hybrid-network' },
                    { text: '整机形态', link: '/HCCL-HCOMM/reference/topology/machine-forms' }
                  ]
                },
                {
                  text: '协议与传输', collapsed: true,
                  items: [
                    { text: '目录', link: '/HCCL-HCOMM/reference/protocols/' },
                    { text: 'UB_MEM', link: '/HCCL-HCOMM/reference/protocols/ub_mem' },
                    { text: 'URMA', link: '/HCCL-HCOMM/reference/protocols/urma' },
                    { text: 'RoCE/RDMA', link: '/HCCL-HCOMM/reference/protocols/roce_rdma' },
                    { text: 'HCCS/PCIe/SIO', link: '/HCCL-HCOMM/reference/protocols/hccs_pcie' },
                    { text: 'UB 网络（CTP/RTP/UBoE）', link: '/HCCL-HCOMM/reference/protocols/ub-network' },
                    { text: '对称内存', link: '/HCCL-HCOMM/reference/protocols/symmetric-memory' }
                  ]
                },
                {
                  text: '通信域', collapsed: true,
                  items: [
                    { text: '目录', link: '/HCCL-HCOMM/reference/comm-domain/' },
                    { text: '创建方式', link: '/HCCL-HCOMM/reference/comm-domain/creation-methods' },
                    { text: '配置', link: '/HCCL-HCOMM/reference/comm-domain/configuration' }
                  ]
                },
                {
                  text: '通信引擎', collapsed: true,
                  items: [
                    { text: '目录', link: '/HCCL-HCOMM/reference/engines/' },
                    { text: 'AICPU_TS', link: '/HCCL-HCOMM/reference/engines/aicpu_ts' },
                    { text: 'CCU', link: '/HCCL-HCOMM/reference/engines/ccu' },
                    { text: 'AIV', link: '/HCCL-HCOMM/reference/engines/aiv' },
                    { text: 'Host CPU_TS', link: '/HCCL-HCOMM/reference/engines/host_cpu_ts' }
                  ]
                },
                {
                  text: '执行模式', collapsed: true,
                  items: [
                    { text: '目录', link: '/HCCL-HCOMM/reference/execution-modes/' },
                    { text: 'ACL Graph 图捕获', link: '/HCCL-HCOMM/reference/execution-modes/acl-graph-capture' },
                    { text: '框架集成', link: '/HCCL-HCOMM/reference/execution-modes/framework-integration' }
                  ]
                },
                {
                  text: '排障手册', collapsed: true,
                  items: [
                    { text: '总入口', link: '/HCCL-HCOMM/reference/troubleshooting/' },
                    { text: '定位流程', link: '/HCCL-HCOMM/reference/troubleshooting/troubleshooting-workflow' },
                    { text: 'EI 错误码全表', link: '/HCCL-HCOMM/reference/troubleshooting/ei-error-codes' },
                    { text: '案例目录', link: '/HCCL-HCOMM/reference/troubleshooting/cases/' },
                    { text: '案例｜精度', link: '/HCCL-HCOMM/reference/troubleshooting/cases/precision/' },
                    { text: '案例｜coredump', link: '/HCCL-HCOMM/reference/troubleshooting/cases/coredump/' },
                    { text: '案例｜AIC', link: '/HCCL-HCOMM/reference/troubleshooting/cases/aic/' },
                    { text: '案例｜AIV', link: '/HCCL-HCOMM/reference/troubleshooting/cases/aiv/' },
                    { text: '案例｜资料配置', link: '/HCCL-HCOMM/reference/troubleshooting/cases/data-config/' },
                    { text: '案例｜拦截', link: '/HCCL-HCOMM/reference/troubleshooting/cases/intercept/' },
                    { text: '案例｜整网', link: '/HCCL-HCOMM/reference/troubleshooting/cases/network/' },
                    { text: '案例｜建链', link: '/HCCL-HCOMM/reference/troubleshooting/cases/connection/' }
                  ]
                },
                {
                  text: '性能分析', collapsed: true,
                  items: [
                    { text: '目录', link: '/HCCL-HCOMM/reference/performance/' },
                    { text: '采集与分析', link: '/HCCL-HCOMM/reference/performance/collection-and-analysis' },
                    { text: '慢快与拥塞', link: '/HCCL-HCOMM/reference/performance/slow-fast-and-congestion' }
                  ]
                },
                {
                  text: '运行与约束', collapsed: true,
                  items: [
                    { text: '目录', link: '/HCCL-HCOMM/reference/runtime-constraints/' },
                    { text: '环境变量', link: '/HCCL-HCOMM/reference/runtime-constraints/environment-variables' },
                    { text: '约束', link: '/HCCL-HCOMM/reference/runtime-constraints/constraints' },
                    { text: '可靠性与安全', link: '/HCCL-HCOMM/reference/runtime-constraints/reliability-and-security' },
                    { text: '支持与构建', link: '/HCCL-HCOMM/reference/runtime-constraints/support-and-build' }
                  ]
                },
                {
                  text: '扩展机制', collapsed: true,
                  items: [
                    { text: '目录', link: '/HCCL-HCOMM/reference/extensions/' },
                    { text: '算法插件', link: '/HCCL-HCOMM/reference/extensions/algorithm-plugins' },
                    { text: 'MC2 与 RFC', link: '/HCCL-HCOMM/reference/extensions/mc2_and_rfc' }
                  ]
                }
              ]
        }
      ],
      '/reviews/': [
        {
          text: '实战复盘',
          items: [
            { text: '专栏目录', link: '/reviews/' },
            ...practice.items,
            {
              text: '模板与方法论', collapsed: true,
              items: [
                { text: '复盘写作模板｜复盘手记', link: '/reviews/00-templates/review-writing-template' },
                { text: 'SRS/SD 文档模板', link: '/reviews/00-templates/01-srs-sd-template' },
                { text: '需求实验方法论参考', link: '/reviews/00-templates/requirement-experiment-methodology' },
                { text: '实验用例设计与脚本写法参考', link: '/reviews/00-templates/experiment-case-and-script-guide' },
                { text: 'qrun 真机实验方法论', link: '/reviews/00-templates/qrun-on-device-experiment-methodology' }
              ]
            },
            {
              text: '需求迭代', collapsed: true,
              items: [
                { text: '需求迭代总览', link: '/reviews/01-requirements/' },
                {
                  text: '26RP4/01｜Reduce-64bit 分级算法', collapsed: true,
                  items: [
                    { text: '复盘｜Reduce 64bit 特殊规约分级算法', link: '/reviews/01-requirements/26RP4/01-reduce-64bit-grading/' },
                    { text: '前置知识', link: '/reviews/01-requirements/26RP4/01-reduce-64bit-grading/02-prerequisites' },
                    { text: 'SE 设计', link: '/reviews/01-requirements/26RP4/01-reduce-64bit-grading/03-se-design' },
                    { text: 'SRS/SD', link: '/reviews/01-requirements/26RP4/01-reduce-64bit-grading/04-SRS_SD' },
                    { text: '问题对齐', link: '/reviews/01-requirements/26RP4/01-reduce-64bit-grading/08-issue-alignment-dpu-reduce-non-root-output-buffer' },
                    { text: '经验总结', link: '/reviews/01-requirements/26RP4/01-reduce-64bit-grading/09-lessons-learned' },
                    { text: '脚本说明', link: '/reviews/01-requirements/26RP4/01-reduce-64bit-grading/scripts/README' }
                  ]
                },
                {
                  text: '26RP4/02｜AllGatherV/Reduce 零拷贝', collapsed: true,
                  items: [
                    { text: '复盘｜AllGatherV/Reduce 零拷贝实战', link: '/reviews/01-requirements/26RP4/02-allgatherv-reduce-zero-copy/' },
                    { text: '预调研', link: '/reviews/01-requirements/26RP4/02-allgatherv-reduce-zero-copy/01-preliminary-research' },
                    { text: '前置知识', link: '/reviews/01-requirements/26RP4/02-allgatherv-reduce-zero-copy/02-prerequisites' },
                    { text: 'SE 设计', link: '/reviews/01-requirements/26RP4/02-allgatherv-reduce-zero-copy/03-se-design' },
                    { text: 'SRS/SD', link: '/reviews/01-requirements/26RP4/02-allgatherv-reduce-zero-copy/04-SRS_SD' },
                    { text: '经验总结', link: '/reviews/01-requirements/26RP4/02-allgatherv-reduce-zero-copy/09-lessons-learned' },
                    { text: '脚本说明', link: '/reviews/01-requirements/26RP4/02-allgatherv-reduce-zero-copy/scripts/README' },
                    {
                      text: '实验报告', collapsed: true,
                      items: [
                        { text: 'AGV + AIV 对称内存真机复现（12-07）', link: '/reviews/01-requirements/26RP4/02-allgatherv-reduce-zero-copy/reports/exp-report-agv-aiv-on-device-repro_20261207' },
                        { text: 'Reduce 15P 对称内存真机复现（12-07）', link: '/reviews/01-requirements/26RP4/02-allgatherv-reduce-zero-copy/reports/exp-report-reduce-symmetric-memory-15p-on-device-repro_20261207' },
                        { text: 'Reduce 16P root=7 对称内存复现（12-07）', link: '/reviews/01-requirements/26RP4/02-allgatherv-reduce-zero-copy/reports/exp-report-reduce16p-root7-symmetric-memory-repro_20261207' },
                        { text: 'Reduce 16P root=7 enable 日志验证（12-09）', link: '/reviews/01-requirements/26RP4/02-allgatherv-reduce-zero-copy/reports/exp-report-reduce16p-root7-enable-log-verify_20261209' }
                      ]
                    }
                  ]
                }
              ]
            },
            {
              text: '问题修复', collapsed: true,
              items: [
                { text: '问题修复总览', link: '/reviews/02-issue-fixes/' },
                { text: '01｜UBOE/UB_RTP 建链端口注入实战', link: '/reviews/02-issue-fixes/01-uboe-ub-rtp-port-injection-in-practice' },
                {
                  text: '02｜HCCL aclgraph 零拷贝方案', collapsed: true,
                  items: [
                    { text: '方案总览', link: '/reviews/02-issue-fixes/02-hccl-aclgraph-zero-copy/' },
                    { text: 'SE 设计', link: '/reviews/02-issue-fixes/02-hccl-aclgraph-zero-copy/03-se-design' }
                  ]
                },
                {
                  text: '03｜AICPU 对称内存 costmodel 适配', collapsed: true,
                  items: [
                    { text: '材料总览', link: '/reviews/02-issue-fixes/03-aicpu-symmetric-memory-costmodel/' },
                    { text: '适配方案', link: '/reviews/02-issue-fixes/03-aicpu-symmetric-memory-costmodel/aicpu-symmetric-memory-costmodel-analysis' },
                    { text: '验证报告', link: '/reviews/02-issue-fixes/03-aicpu-symmetric-memory-costmodel/verification-report' },
                    { text: 'Checker 复现结论（00031）', link: '/reviews/02-issue-fixes/03-aicpu-symmetric-memory-costmodel/00031-checker-repro-conclusion-20261210' },
                    { text: '各算子对称内存开启条件', link: '/reviews/02-issue-fixes/03-aicpu-symmetric-memory-costmodel/per-operator-symmetric-memory-conditions' }
                  ]
                },
                { text: '04｜Reduce 对称内存零拷贝收尾协议错配', link: '/reviews/02-issue-fixes/04-reduce-symmetric-memory-zero-copy-protocol-mismatch' }
              ]
            },
            {
              text: '研讨笔记', collapsed: true,
              items: [
                {
                  text: 'AllGather Selector 算法选择策略研究', collapsed: true,
                  items: [
                    { text: '研究合集（决策树 · 代价模型 · Corner Case）', link: '/reviews/03-research-notes/allgather-selector-strategy/' },
                    { text: 'A5（950/960）AllGather 算子流程', link: '/reviews/03-research-notes/allgather-selector-strategy/a5-operator-flow-ownership-and-call-path' },
                    { text: 'AllGather 分级通信：机型与算法适配', link: '/reviews/03-research-notes/allgather-selector-strategy/allgather-hierarchical-comm-machine-and-algorithm-adaptation' },
                    { text: 'tuner & costmodel', link: '/reviews/03-research-notes/allgather-selector-strategy/tuner-and-costmodel' }
                  ]
                }
              ]
            }
          ]
        }
      ],
      '/backend-notes/': [{ text: '后端知识', items: [{ text: '专栏目录', link: '/backend-notes/' }] }],
      '/tools/': [
        {
          text: '工具与效率',
          items: [
            { text: '专栏目录', link: '/tools/' },
            {
              text: '开发工作流', collapsed: false,
              items: [
                { text: 'VS Code + SSH + Jupyter', link: '/tools/vscode-remote-ssh-jupyter' },
                { text: 'Linux 服务器常用命令速查', link: '/tools/linux-server-commands' },
                { text: 'CANN 常用命令速查', link: '/tools/cann-commands' },
                { text: 'Git 实用速查', link: '/tools/git-cheatsheet' },
                { text: 'opencode 使用教程', link: '/tools/opencode-guide' }
              ]
            },
            {
              text: '快捷键速查', collapsed: true,
              items: [
                { text: 'VS Code 快捷键速查', link: '/tools/vscode-shortcuts' },
                { text: 'Ghostty 快捷键速查', link: '/tools/ghostty-shortcuts' },
                { text: 'macOS 快捷键速查', link: '/tools/macos-shortcuts' },
                { text: 'Vim 常用按键与技巧', link: '/tools/vim-keys-and-tips' }
              ]
            }
          ]
        }
      ],
      '/personal/': [
        {
          text: '个人杂谈',
          items: [
            { text: '专栏目录', link: '/personal/' },
            { text: 'Now｜我在做什么', link: '/personal/now' },
            {
              text: '读书笔记',
              collapsed: true,
              items: [
                { text: '《金刚经》研读笔记', link: '/personal/diamond-sutra-notes' },
                { text: '《金字塔原理》读书笔记', link: '/personal/pyramid-principle-notes' },
                { text: '《认知觉醒》读书笔记', link: '/personal/cognitive-awakening-notes' },
                { text: '《当下的力量》读书笔记', link: '/personal/power-of-now-notes' }
              ]
            },
            {
              text: 'AI 观察',
              collapsed: true,
              items: [
                { text: '2026 热门 AI Agent 产品地图', link: '/personal/01-2026-ai-agent-product-map' },
                { text: 'AI Agent 工程化知识树', link: '/personal/ai-agent-engineering-tree' },
                { text: 'AI Coding：从代码补全到智能体协作', link: '/personal/ai-coding-agent-collaboration' },
                { text: '实用提示词收集', link: '/personal/prompt-collection' }
              ]
            },
            {
              text: '行业与职业',
              collapsed: true,
              items: [
                { text: '集合通信行业竞争力与 AI 时代的职业策略', link: '/personal/collective-comm-career-strategy' }
              ]
            },
            {
              text: '学习与备考',
              collapsed: true,
              items: [
                { text: '雅思备考指南', link: '/personal/ielts-guide' }
              ]
            },
            {
              text: '生活与健康',
              collapsed: true,
              items: [
                { text: '《健身解剖完全手册》学习笔记', link: '/personal/fitness-anatomy-notes' },
                { text: 'ADHD 日常管理指南', link: '/personal/adhd-daily-guide' },
                { text: '日常抗焦虑指南', link: '/personal/anxiety-guide' },
                { text: '生活化养生指南', link: '/personal/wellness-guide' },
                { text: '柴犬日常养护笔记', link: '/personal/shiba-inu-care-notes' },
                { text: '柴犬居家玩耍与亲密感', link: '/personal/shiba-inu-home-play-notes' }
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
