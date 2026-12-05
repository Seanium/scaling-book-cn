---
title: "总结与延伸阅读（Conclusions and Further Reading）"
---

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">① 第一性原理主线</div>
    <p>大模型扩展的本质是三项时间的博弈：算力耗时 $T_{\text{math}}$、显存搬运耗时 $T_{\text{HBM}}$ 与跨卡通信耗时 $T_{\text{comms}}$。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">② 端到端系统闭环</div>
    <p>从硬件架构与集合通信出发，推导出训练与推理的并行最优解，再借 XProf 剖析与 JAX <code>shard_map</code> 闭环验证。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">③ 15 篇精选进阶路线</div>
    <p>按硬件内核、并行通信、推理算术与集群工程四大方向整理延伸书单，并衔接第 12 部分补全 NVIDIA GPU 视角。</p>
  </div>
</div>

**感谢你读完全书，也祝贺你一路坚持到了这里！** 本章首先将前 10 章散落的硬件参数、通信公式与并行策略收束为一套**统一的系统思维框架**，配合交互闪卡帮你查漏补缺；随后提供按专题分类的 **15 份精选延伸阅读资料**，并向全书贡献者致谢。

---

## <span class="step-badge">01</span> 全书核心思维框架总回顾

整本书看似跨越了硬件电路、集合通信、Transformer 算术、分布式训练、在线推理与编译器实战，实则始终在回答同一个工程问题：**给定模型规模、工作负载与硬件集群，性能的瓶颈在哪里，以及如何用最少的硬件成本逼近理论屋顶线？**

<div markdown=1 class="intuition-box">
<header class="box-label">核心直觉 · 六步统一分析链条</header>

面对任何未知的模型或集群配置，都可以沿同一条因果链自底向上推导系统上限：

1. **Roofline 定瓶颈**：先比较算法算术强度与硬件临界点（如 TPU v5e 的 $240\text{ FLOPs/byte}$），判定当前是计算受限还是带宽受限。
2. **硬件拓扑定墙高**：查清单芯片算力、HBM 容量与带宽，以及片间互联的拓扑与单向链路带宽（TPU 2D/3D Torus ICI，或 GPU 域内 NVLink + 跨节点 InfiniBand）。
3. **集合通信定切分代价**：用张量分片记号追踪每步矩阵乘法触发的 `AllGather`、`ReduceScatter`、`AllReduce` 与 `AllToAll`，计算跨卡字节数与延迟下界。
4. **Transformer 算术定基线**：核算总参数量、单 Token 训练算力（约 $6P$ FLOPs）、静态显存（全量 AdamW 约 $16\text{ B/param}$）与 KV Cache 占用。
5. **训练 / 推理分治寻优**：训练看 MFU 与吞吐极限，按显存与 Batch 约束组合 FSDP、TP、PP；推理拆解 Prefill（算力受限）与 Decode（显存带宽受限），在 TTFT 与 TPOT 的 Pareto 前沿上选型。
6. **Profiling 实测 + 代码落地**：用 XProf 对照理论屋顶线定位空泡与未重叠通信，并用 JAX `Mesh` / `NamedSharding` / `shard_map` 精确控制编译器执行计划。

</div>

### 全书知识图谱与核心不变量速查

| 章节 | 核心主题 | 关键瓶颈 / 思维模型 | 必背标尺与核心公式 |
| :--- | :--- | :--- | :--- |
| [Part 1 · Roofline](../roofline/) | 算力、带宽与通信上下界 | 运算总时间 $\approx \max(T_{\text{math}}, T_{\text{comms}})$ | 计算受限阈值 $\text{AI} > \text{FLOPs/s} \div \text{Bytes/s}$；bf16 矩阵乘临界 Batch $\approx 240$（v5e）/ $295$（H100） |
| [Part 2 · TPU 架构](../tpus/) | MXU、VPU、VMEM、HBM 与 Torus | 高脉动阵列算力 + 无交换机 2D/3D Torus 直接互联 | 1D 环上双向全归约带宽受制于 $2 \cdot W_{\text{ici}}$；大集群跨芯片跳数决定延迟下界 |
| [Part 3 · 分片矩阵乘法](../sharding/) | 4 种经典切分与集合通信 | 切分收缩维触发 `AllReduce`，切分权重非收缩维触发 `AllGather` / `ReduceScatter` | 双向环上 `AllGather`/`ReduceScatter` 耗时 $\approx \text{Bytes} / (2 W_{\text{ici}})$，与芯片数 $N$ 近乎无关 |
| [Part 4 · Transformer 数学](../transformers/) | 参数、FLOPs、KV Cache 与 MoE | Attention 随序列长度平方增长，MLP 主导常规长度算力 | 训练单 Token 约 $6P$ FLOPs；GQA 与 FlashAttention 压缩显存占用与 HBM 读写；MoE 解耦参数量与单 Token 算力 |
| [Part 5 · 训练并行化](../training/) | DP、FSDP (ZeRO)、TP、PP 与混合并行 | 用计算掩盖通信（Overlap），在显存容限内压低临界 Batch | 静态显存 $\approx 16\text{ B/param}$；FSDP($X$) + TP($Y$) 最优配比 $X_{\text{opt}} = \sqrt{(B/F)(M_X/M_Y)N}$ |
| [Part 6 · 实战训练 LLaMA 3](../applied-training/) | 端到端显存、通信与吞吐核算 | 从零算清激活检查点、微批次与多维 Mesh 映射 | 以 LLaMA 3-70B 为标尺，将理论公式转化为真实 Pod 拓扑与步时估算 |
| [Part 7 · Transformer 推理](../inference/) | Prefill / Decode、KV Cache 与量化 | Prefill 算力受限，Decode 永远受制于权重 + KV 显存带宽 | Decode 中每个请求 KV Cache 独立、跨样本零复用；W8A16 / INT8 量化直接减半权重搬运时间 |
| [Part 8 · 实战部署 LLaMA 3](../applied-inference/) | 吞吐–延迟 Pareto 前沿与延迟拆解 | 固定延迟预算（TTFT / TPOT）下最大化每芯片吞吐 | 合理选择 TP 度数与 Prefill/Decode 分离部署，平衡单用户速度与集群成本 |
| [Part 9 · 性能剖析](../profiling/) | XProf、Trace Viewer 与 Roofline 诊断 | 区分算力空转、HBM 瓶颈、ICI 阻塞与 Host 调度开销 | 先看 Step Time 拆解与 MFU，再定位未重叠的 Collective 与垫片（Padding）浪费 |
| [Part 10 · JAX 编程](../jax-stuff/) | `Mesh`、`NamedSharding` 与 `shard_map` | 自动分片（GSPMD）与显式集合通信的协同控制 | 优先用声明式 `NamedSharding` 表达全局布局，对关键路径用 `shard_map` 精准编排通信 |
| [Part 12 · 理解 GPU](../gpus/) | SM、Tensor Core、NVLink 与 InfiniBand | 域内高带宽 NVLink Switch 与跨机低带宽 IB 的断崖落差 | 规格表稠密算力须剔除 2:4 稀疏倍率（H100 稠密 bf16 为 $989\text{ TFLOP/s}$）；TP 严禁跨出 NVLink 域 |

### 训练 vs 推理：同一套物理定律的两种极限形态

<div class="compare-grid">
<div markdown=1 class="compare-card">
#### 大规模训练（Training）
- **核心目标**：最大化芯片算力利用率（MFU），把每美元 FLOPs 压榨到极限。
- **典型状态**：全局 Batch 足够大，绝大多数矩阵乘法处于**计算受限（Compute-Bound）**区。
- **主要约束**：静态权重/优化器状态 + 反向传播所需的海量激活显存。
- **主力并行**：以 **FSDP + PP** 扩展规模，仅在单卡 Batch 跌破阈值或显存吃紧时引入 **TP**。
</div>
<div markdown=1 class="compare-card">
#### 在线推理（Inference）
- **核心目标**：在严格延迟 SLA（TTFT、TPOT）内最大化有效吞吐（Tokens/s/chip）。
- **典型状态**：**Prefill** 类似单步前向（计算受限）；**Decode** 每次只吐 1 个 Token（极度 **Memory-Bound**）。
- **主要约束**：权重与线性增长的 **KV Cache** 显存带宽及容量双瓶颈。
- **主力并行**：用 **TP** 汇聚多卡 HBM 带宽以压低单步延迟，辅以**低比特量化**与 **GQA / 连续批处理**。
</div>
</div>

### 互动自测：全书核心公式闪卡

在翻开下一阶段的进阶论文之前，点击下方卡片检验你对 8 条全书核心直觉与数值标尺的掌握程度：

<div class="interactive-widget" data-widget="master-cheatsheet"></div>

<p class="announce">在离开之前，你或许还会喜欢阅读全新推出的关于 NVIDIA GPU 的<a href="../gpus/">第 12 部分：理解 GPU</a>，将整套 Roofline 与通信框架无缝迁移到 H100 / GB200 集群！</p>

---

## <span class="step-badge">02</span> 延伸阅读 {#further-reading}

这一领域还有许多精彩的相关资料。为了方便你按当前工程或研究目标挑选，下面将原书推荐的全部 15 份精选资料按主题归类整理：

### 硬件体系结构与底层内核（TPU / GPU / Pallas / CUDA）

- [**TPU Deep Dive**](https://henryhmko.github.io/posts/tpu/tpu.html)：一篇与本书一脉相承、深入剖析 TPU 体系结构的精彩文章。
- [**Domain specific architectures for AI inference**](https://fleetwood.dev/posts/domain-specific-architectures)：同样秉承本书精神，对 AI 推理专用硬件架构与模型展开深度解析的文章。
- [**A Domain-Specific Supercomputer for Training Deep Neural Networks**](https://dl.acm.org/doi/pdf/10.1145/3360307)：最早的经典 TPU 论文之一，包含大量本书未曾涵盖的 Google TPU 项目精彩细节。
- [**Writing TPU Kernels with Pallas**](https://jax.readthedocs.io/en/latest/pallas/tpu/details.html)：如今，TPU 编程越来越多地涉及使用 Pallas 编写自定义内核（Kernel）。这一系列文档详细介绍了内核的编写方法，以及许多本书未提及的底层 TPU 硬件细节。
- [**How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog**](https://siboehm.com/articles/22/CUDA-MMM)：虽然面向的是 GPU 和 CUDA，但这仍是一篇极为出色的博客，完整记录了如何一步步优化 CUDA 矩阵乘法（Matmul）内核直至逼近 cuBLAS 性能的过程。它也是深入理解 TPU 与 GPU 差异的绝佳读物。

### 屋顶线、Transformer 推理与分布式并行

- [**Making Deep Learning Go Brrrr From First Principles**](https://horace.io/brrr_intro.html)：一篇更侧重于 GPU 和 PyTorch 的教程，从第一性原理讲解大语言模型（LLM）的屋顶线（Roofline）分析与性能工程。
- [**&#91;2211.05102&#93; Efficiently Scaling Transformer Inference**](https://arxiv.org/abs/2211.05102)：一篇详尽阐述 Transformer 推理数学原理的经典论文，也是本书许多内容的灵感来源。
- [**Transformer Inference Arithmetic**](https://kipp.ly/transformer-inference-arithmetic/)：一篇与本书核心思路高度契合的博客，配有非常精美的图解，系统梳理了 Transformer 推理的算术开销。
- [**Huggingface Ultra-Scale Playbook**](https://huggingface.co/spaces/nanotron/ultrascale-playbook)：堪称本书的“GPU 姊妹篇”，更深入地探讨了 PyTorch 在训练阶段如何实现各类并行技术与显存节省（Memory-Saving）技巧。
- [**Distributed arrays and automatic parallelization**](https://jax.readthedocs.io/en/latest/notebooks/Distributed_arrays_and_automatic_parallelization.html)：一份非常清晰的 JAX 并行化 API 指南，非常适合用来动手实践我们在本书中讨论过的各种并行思想。
- [**The Anatomy of Collective Communication**](https://www.aleksagordic.com/blog/collective-operations)：一篇与本书风格一脉相承的佳作，细致剖析了 GPU 和 TPU 上的集合通信（Collective Communication），在多维（N-D）集合通信与 GPU 集合通信方面比本书讲解得更加透彻。

### 系统课程、框架底层与集群工程手册

- [**Rafi Witten's High Performance LLMs 2024 Class**](https://github.com/rwitten/HighPerfLLMs2024)：我们的前同事 Rafi 开设了一门精彩的 TPU 性能工程课程，全部幻灯片都已开源在 GitHub 上，其中不少专题比本书讲得更加深入。
- [**Stanford CS336 Slides and Videos**](https://stanford-cs336.github.io/spring2025/index.html#coursework)：斯坦福大学一门极佳的课程，涵盖了 LLM 训练与推理服务（Serving）的众多细节，并配有非常实用的编程作业——其中 Assignment 1 和 Assignment 2 与本书尤为相关。
- [**Stas Bekman's ML Engineering Handbook**](https://github.com/stas00/ml-engineering)：一本高度务实的机器学习基础设施（ML Infrastructure）工程手册，涵盖了不少本书未涉及的实战主题，例如如何与云服务商谈判、大规模集群管理，以及 GPU 吞吐量的实测数据。
- [**ezyang's blog**](https://blog.ezyang.com/2026/01/computing-sharding-with-einsum/)：一位 PyTorch 核心负责人撰写的博客，涵盖分片（Sharding）与 PyTorch 的方方面面，其中包括[PyTorch 内部原理指南（guide to PyTorch internals）](https://blog.ezyang.com/2019/05/pytorch-internals/)以及一篇关于[分片矩阵乘法的深度解析（writeup of sharded matrix multiplication）](https://blog.ezyang.com/2026/01/computing-sharding-with-einsum/)，此外还有许多其他干货好文。

<p markdown=1 class="takeaway"><strong>给继续探索者的寄语：</strong>这一领域仍有广阔的空间等待更全面、系统的写作来填补，希望本书能激发更多优秀作品的诞生。同时，这是一个极具价值的研究与学习方向——在许多情况下，即便手头没有大规模硬件加速器集群，凭借清晰的第一性原理建模，你依然能够开展深入的探索与研究。</p>

---

## <span class="step-badge">03</span> 致谢与反馈

### 致谢

这份文档凝聚了 Google DeepMind 许多同仁的巨大心血，作者团队在此向他们致以简短而诚挚的谢意：

- **核心思想奠基**：James Bradbury、Reiner Pope、Noam Shazeer 和 Blake Hechtman 最初推导出了本书中的许多核心思想，是最早从系统视角洞察 Transformer 的先驱。
- **项目发起与初稿脉络**：Sholto Douglas 撰写了这份文档的初稿并正式发起了该项目；本书整体的叙事脉络，归功于他的地方比任何人都多。
- **统筹打磨与出版**：Jacob Austin 主导了将初稿从零散笔记打磨成一部更加完善、系统之作的全部工作。他承担了大量的编辑、排版与发布事务，并协调了其他作者的贡献。
- **插图、动画与推理篇章**：书中的绝大多数插图与动画由 Anselm Levskaya 和 Charlie Chen 制作完成；Charlie Chen 撰写了推理章节，并绘制了许多推理相关的配图。
- **编辑与发布协作**：Roy Frostig 在出版发布、编辑润色以及一路走来的诸多环节中提供了大力协助。

此外，还要感谢在整个过程中给出关键反馈的众多同仁，特别是 **Zak Stone、Nikhil Sethi、Caitlin Stanton、Alek Dimitriev、Sridhar Lakshmanamurthy、Albert Magyar、Diwakar Gupta、Jeff Dean、Corry Wang、Matt Johnson、Peter Hawkins** 以及其他许许多多的伙伴。同时感谢 **Ruiqi Gao** 在 HTML 排版格式方面提供的帮助。

**衷心感谢以上每一位！**

### 反馈与建议

欢迎留下你的评论或问题，帮助原书团队进一步完善本书：

- **联系通讯作者**：通过邮箱 `jacobaustin123 [at] gmail [dot] com` 联系 Jacob Austin；
- **GitHub 协作**：直接前往 [jax-ml/scaling-book](https://github.com/jax-ml/scaling-book) 提交 Issue、Pull Request 或发起 Discussion 提出修改建议。
