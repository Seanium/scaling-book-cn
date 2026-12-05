---
title: "如何扩展你的模型（How To Scale Your Model）"
---

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">① 告别“炼金术”，用第一性原理算账</div>
    <p>从单卡到万卡集群，大模型性能并不神秘——只需算力、显存带宽与互联带宽三条标尺，就能精准推算耗时、显存与成本。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">② 强扩展的终极博弈：算力 vs 通信</div>
    <p>加芯片能把计算切薄，但跨卡同步会变重。在通信耗时追上计算耗时之前选对并行切分策略，才能真正跑出线性加速。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">③ 软硬件协同进化：Transformer × TPU/GPU</div>
    <p>矩阵乘法极高的算术强度造就了 TPU 脉动阵列与 GPU Tensor Core。看懂底层硬件，才能设计出在大规模下跑得飞快的算法。</p>
  </div>
</div>

{% include figure.liquid path="assets/img/dragon.png" class="img-fluid" caption="<b>图：</b>《如何扩展你的模型（How To Scale Your Model）》主视觉。欢迎来到 Google DeepMind 经典系统教材的中文交互精学版！" %}

> **✨ 交互精学版导读**：本版本完整保留原著全部硬核推导、核心图表、参考数据与经典习题，同时将全书重新梳理为**“直觉卡片 + 核心公式 + 交互模拟器 + 折叠自测”**的视觉精学路径。如果你想逐字对照英文原版全文，可随时点击页面顶部的 **完整译文版** 自由切换。

<p class="announce">🔥 特别推荐：全书已新增 <a href="gpus/">第 12 章：如何理解 GPU</a>，深入拆解 NVIDIA H100/B200 架构、NVLink / InfiniBand 互联网络，并与 Google TPU 进行全方位屋顶线对比！</p>

## <span class="step-badge">01</span> 为什么大模型扩展不是“黑魔法”？

深度学习中确实有不少领域至今仍像“炼金术”，但**优化大模型的运行性能完全不必如此**——哪怕面对数以万计的加速卡集群，背后遵循的依然是一套出奇简洁、普适的物理规律。

只要把这套第一性原理吃透，你在面对任何规模的 Transformer 时，都能胸有成竹地完成五件高价值实战任务：

1. **摸清硬件天花板**：随手估算模型各个模块的当前速度，距离硬件理论极限（Roofline）还差多远。
2. **科学选型并行策略**：给定任意芯片规模，在数据并行、FSDP、张量并行与流水线并行之间做出有理有据的权衡。
3. **精算时间与账单**：在真正砸钱启动集群前，先在纸面上推算出训练和部署一个大语言模型需要多少天、花多少钱。
4. **设计硬件友好型算法**：像 [FlashAttention](https://arxiv.org/abs/2205.14135)、[MQA](https://arxiv.org/abs/1911.02150) 与 [高性能注意力变体](https://arxiv.org/abs/2007.00072) 一样，打造天生契合硬件特性的新结构。
5. **反向指导硬件架构**：看清当下算法的真实瓶颈所在，为下一代 AI 芯片该堆多少算力、配多大带宽提供依据。

先别急着一头扎进公式——点一点下面的 **10 秒痛点诊断器**，看看你当下最头疼的问题对应全书的哪条核心法则与直达章节：

<div class="interactive-widget" data-widget="guide-scale-quiz"></div>

<div markdown=1 class="intuition-box">
<p class="box-label">阅读前置准备与预期收获</p>

我们假设你对大语言模型和 Transformer 的基本结构已有初步了解，但**完全不要求**你事先懂分布式训练或芯片硬件；如果你对 JAX 有一点印象就更好了。想快速温习 Transformer，推荐先翻看 Jay Alammar 的 [图解 Transformer 博客](https://jalammar.github.io/illustrated-transformer/) 与 [原始 Transformer 论文](https://arxiv.org/abs/1706.03762)，也可以随时查阅全书末尾整理的 [精选延伸书单](conclusion/#further-reading)。

读完本书后，面对任意一款硬件平台和任意规模的 Transformer，你都能独立设计出最优的并行分片方案，并准确估算出训练与推理的耗时、显存与成本。
</div>

## <span class="step-badge">02</span> 强扩展、微观瓶颈与软硬件协同

放在三四年前，绝大多数算法研究者还无需关心底层系统；但在今天，连“小”模型都已经被推到硬件极限的边缘，想要做出真正有影响力的前沿研究，系统效率已经成了绕不开的必修课。<d-footnote>纵观历史，机器学习研究一直遵循着系统创新与软件抽象交替推进的“钟摆周期（tick-tock cycle）”。当年 Alex Krizhevsky 为了让卷积神经网络跑得够快，不得不手写极其晦涩的 CUDA 代码；没过几年，Theano 和 TensorFlow 的出现就把这些底层细节抽象掉了。也许几年后大模型领域也会重演这一幕，但只要缩放定律（scaling laws）持续把模型推向硬件前沿，顶尖研究就注定与大规模硬件效率密不可分。</d-footnote>

<p markdown=1 class="takeaway"><strong>黄金法则：</strong>如果一项模型改进在基准测试上带来了 20% 的质量提升，代价却是屋顶线效率（roofline efficiency）下降 20%，那这项改进在真实世界里几乎毫无意义。许多极具潜力的架构之所以折戟，往往不是思想不好，而是天生无法在大规模集群上高效跑起来。</p>

### 强扩展（Strong Scaling）vs 弱扩展（Weak Scaling）

谈“模型扩展（model scaling）”，一定要先分清两种截然不同的扩展模式——其中真正考验系统功底的，是**强扩展**：

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>🚀 强扩展（Strong Scaling）：核心挑战</h4>
    <p><strong>定义：</strong>固定总任务规模（例如固定全局 Batch Size），把芯片数量翻倍，期望训练或推理耗时<strong>按比例减半（吞吐线性增长）</strong>。</p>
    <p><strong>瓶颈在哪？</strong>芯片越多，单卡分到的计算越薄，同时跨芯片通信（AllGather、ReduceScatter 等）反而越重。一旦<strong>通信耗时超过计算耗时</strong>，系统就跌入<strong>通信受限（Communication-Bound）</strong>区间，继续加卡几乎不再提速。</p>
  </div>
  <div markdown=1 class="compare-card">
    <h4>📦 弱扩展（Weak Scaling）：对照视角</h4>
    <p><strong>定义：</strong>芯片数量翻倍的同时，把总任务规模（如全局 Batch Size）也同步翻倍，让每张卡分摊到的计算量保持不变。</p>
    <p><strong>局限在哪？</strong>弱扩展更容易维持高算力利用率，但在真实世界里你无法无限放大 Batch Size（训练会损失收敛效率，推理则受限于单次请求延迟），因此最终还是必须直面强扩展的通信墙。</p>
  </div>
</div>

### 警惕“单芯片微观瓶颈”：算力标称 500 TFLOPs/s，为何只跑出 1/10？

跨芯片通信并不是唯一的拦路虎。随着计算不断被切薄，**单芯片内部的瓶颈**同样致命：<d-footnote>你手里那块崭新的 TPU 或 GPU 标称算力可能高达每秒 500 万亿次运算（500 TFLOPs/s），但如果稍不留神让它陷在把参数从显存里来回搬运的泥潭中，实际发挥出的算力可能连十分之一都不到。单芯片计算能力、显存带宽（HBM bandwidth）与总显存容量三者之间的博弈，正是整个扩展故事的底层主线。</d-footnote>

只要我们能提前预判瓶颈会在哪个环节冒头（是单卡显存带宽？还是跨卡通信？抑或是显存容量爆了？），就能通过调整模型维度、并行切分方式或算法实现巧妙绕开它。

### 软硬件协同设计（Co-Design）与 TPU 的诞生豪赌

从硬件架构师的视角看，他们面对的正好是这个问题的**逆问题**：在成本可控的前提下，为算法打造“刚刚好够用”的算力、带宽与显存配比。

<div markdown=1 class="intuition-box">
<p class="box-label">历史一瞥 · 为什么 TPU 能以脉动阵列打赢一场“三年豪赌”？</p>

一款 AI 芯片从立项到流片交付往往需要 **2 到 3 年**，这意味着硬件设计师必须提前押注“三年后主流算法长什么样”。

Google TPU 的诞生堪称这场软硬件协同豪赌中的一次辉煌胜利：**矩阵乘法**是一种极为独特的算法，每搬运 1 字节数据竟能触发高达 $O(N)$ 次浮点运算（算术强度远超几乎所有其他算子）。早期 TPU 放弃通用图形计算的包袱，凭借专精矩阵乘法的**脉动阵列（Systolic Array）**架构，在单位成本性能（perf / $）上大幅领先于同期 GPU。如今，配备**张量核心（Tensor Cores）**的 NVIDIA GPU 也迅速演化，抢占了同一片生态位。

但反过来想：如果当年神经网络没能迎来大爆发，或者算法突然演变成一种不依赖大矩阵乘法的范式，灵活性天生不如 GPU 的 TPU 就会付出极其惨重的代价。**本书的核心宗旨，正是揭示 TPU 与 GPU 的底层运作机制，以及 Transformer 架构如何围绕这些硬件特性一步步演化出惊人的扩展效率。**
</div>

## <span class="step-badge">03</span> 全书四幕全景图与知识依赖地图

在正式翻开第 1 章之前，先用下面的交互地图俯瞰全书 12 章是如何环环相扣的——点击不同阶段标签，即可预览每一章要解决的核心问题并一键直达：

<div class="interactive-widget" data-widget="book-roadmap"></div>

整本书由浅入深分为**四大篇章**，每一幕都紧扣前文建立的符号与直觉：

### 第一幕：底层第一性原理（[第 1 章](roofline/) · [第 2 章](tpus/) · [第 3 章](sharding/)）

[第 1 章](roofline/) 先立起全书的“度量衡”——**屋顶线分析（Roofline Analysis）**，用算力、通信与显存三大要素框定所有算法的理论速度边界。接着 [第 2 章](tpus/) 与 [第 3 章](sharding/) 解剖 TPU 的芯片内部构造与多卡互联网络，带你亲手回答四个最硬核的基础问题：

- 给定尺寸的矩阵乘法理论上该跑多久？在哪个临界点上会从“算力受限”掉进“显存或通信受限”？
- TPU 是如何通过片间互联（ICI）编织成超大规模集群的？每一级链路的真实带宽是多少？
- 在多颗芯片间执行张量聚合（AllGather）、分散归约（ReduceScatter）或重排（AllToAll）要花多少微秒？
- 当两个矩阵以不同方式分布式切分在多台设备上时，如何以最少通信代价算出它们的矩阵乘法？

{% include figure.liquid path="assets/img/pointwise-product.gif" class="img-small" caption="<b>图：</b>引自 <a href='tpus/'>第 2 章</a> 的动画演示，展示 TPU 执行逐元素乘法（elementwise product）的数据流动。取决于数组规模与链路带宽，算子可能处于算力吃满的<b>计算受限（compute-bound）</b>区，也可能被显存加载速度拖住进入<b>访存受限（memory-bound）</b>区。" %}

### 第二幕：吃透舞台中央的 Transformer 数学（[第 4 章](transformers/)）

五年前，深度学习舞台还是 ConvNets、LSTM、MLP、Transformer 百花齐放；如今，聚光灯几乎全部聚焦在了 **Transformer**<d-cite key="transformers"></d-cite> 身上。因此，把 Transformer 的每一颗螺丝钉都算清楚绝对物超所值。

在 [第 4 章](transformers/) 中，我们会逐层核对每个矩阵的精确维度、归一化层的位置、参数量与浮点运算次数（FLOPs）<d-footnote>FLOPs（FLoating point OPs）表示浮点运算的总次数，即所需的加法与乘法总数。尽管不少资料习惯把 FLOPs 混用作“每秒运算次数”，但在本书中，我们严格区分：用 <strong>FLOPs</strong> 表示总运算量，用 <strong>FLOPs/s</strong> 明确表示每秒运算速率。</d-footnote>，精确核算前向/反向耗时、KV Cache 体积，以及**注意力机制（Attention）在多长上下文下会反超前馈网络（MLP）成为头号开销**。

{% include figure.liquid path="assets/img/transformer-diagram.png" class="img-fluid" caption="<b>图：</b>标准 Transformer 层的计算流图——圆圈内的实心点代表一次矩阵乘法（matmul），紫色部分标出了全部权重参数（归一化层除外）。<a href='transformers/'>第 4 章</a> 将把这张图逐项拆解为精确的公式账本。" %}

### 第三幕：训练与推理的并行艺术（[第 5 章](training/) – [第 8 章](applied-inference/)）

[第 5 章（训练）](training/) 与 [第 7 章（推理）](inference/) 是全书的灵魂双核：给定模型规模与芯片数量，怎么切分才能稳稳留在“强扩展”甜点区？随后 [第 6 章](applied-training/) 与 [第 8 章](applied-inference/) 会把所有公式真刀真枪地用到热门开源模型 **LLaMA 3** 的训练与推理部署上。

这两大核心章节围绕**“四大并行切分策略 + 四大显存压缩利器”**展开：

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>🔀 四大并行化策略（拆算力与参数）</h4>
    <ul>
      <li><strong>数据并行（Data Parallelism）</strong>：按 Batch 切分样本，最基础也最常用。</li>
      <li><strong>张量并行（Tensor Parallelism）</strong>：沿隐藏维度把单个大矩阵切开多卡合算。</li>
      <li><strong>流水线并行（Pipeline Parallelism）</strong>：按层把模型切成多段接力前传与反传。</li>
      <li><strong>专家并行（Expert Parallelism）</strong>：专为 MoE 架构，把不同专家分散到不同设备上。</li>
    </ul>
  </div>
  <div markdown=1 class="compare-card">
    <h4>🗜️ 四大显存压缩手段（扛住 OOM）</h4>
    <ul>
      <li><strong>激活重计算（Rematerialization）</strong>：用额外算力换显存，反向时重新算中间激活。</li>
      <li><strong>分片优化器与权重（ZeRO / FSDP）</strong>：把庞大的优化器状态与参数打散到各卡。</li>
      <li><strong>主机端卸载（Host Offload）</strong>：把暂不用的张量腾挪到 CPU 内存中。</li>
      <li><strong>梯度累积（Gradient Accumulation）</strong>：分微批次累加梯度，模拟大 Batch 效果。</li>
    </ul>
  </div>
</div>

### 第四幕：从纸面到代码、剖析与 GPU 番外（[第 9 章](profiling/) – [第 12 章](gpus/)）

理论再漂亮，最终也要落地到真实集群。[第 9 章](profiling/) 与 [第 10 章](jax-stuff/) 将带你走入 **JAX + XLA** 工程世界，学习如何写出优雅的分片并行代码，以及在真实性能不及预期时如何用 **JAX / TensorBoard Profiler（XProf）** 揪出通信气泡与显存瓶颈。最后，[第 11 章](conclusion/) 汇总全书心法与进阶书单，[第 12 章](gpus/) 则献上一篇深度剖析 **NVIDIA GPU** 架构与互联的硬核番外。

## <span class="step-badge">04</span> 全书 12 章速查导航

这套教程篇幅不小，但**你完全不必按部就班从头读到尾**！前三章是底层基石（如果你已熟稔硬件与集合通信，可以直接跳过，只需留意第 3 章引入的分片符号体系）；后半部分则极具实战导向，直接教你拆解真实世界的大模型。

| 篇章 | 章节 | 一句话核心内容 |
| :--- | :--- | :--- |
| **第一部分：基础知识** | [**第 1 章：屋顶线分析**](roofline/) | 用计算、通信、显存三大约束建立 Roofline 模型，快速估算任何算子的速度上下界。 |
| | [**第 2 章：理解 TPU 架构**](tpus/) | 深入 MXU、VPU、VMEM、HBM 与 2D/3D Torus ICI 互联，看懂硬件如何塑造模型设计。 |
| | [**第 3 章：分片矩阵乘法**](sharding/) | 以分布式矩阵乘法为核心，彻底搞懂 AllGather / ReduceScatter / AllReduce / AllToAll 代价。 |
| **第二部分：Transformer 详解** | [**第 4 章：Transformer 数学**](transformers/) | 完整推演前向与反向 FLOPs（$6ND$）、参数量、KV Cache 体积、GQA、FlashAttention 与 MoE。 |
| | [**第 5 章：训练并行化策略**](training/) | 纯 DP、FSDP（ZeRO）、Megatron 张量并行、流水线并行——如何找出最高效的混合配比。 |
| | [**第 6 章：实战训练 LLaMA 3**](applied-training/) | 端到端算账：在 TPU 集群上训练 LLaMA 3 需要多少芯片、跑多久、花多少钱？ |
| | [**第 7 章：Transformer 推理**](inference/) | 引入“延迟（Latency）”新维度，剖析 Prefill / Decode、分离式推理服务与 KV Cache 优化。 |
| | [**第 8 章：实战部署 LLaMA 3**](applied-inference/) | 在 TPU v5e 上部署 LLaMA 3-70B：吞吐与延迟的 Pareto 前沿及每 token 耗时拆解。 |
| **第三部分：工程实战教程** | [**第 9 章：TPU 性能剖析**](profiling/) | 认识 JAX + XLA 编译流水线，学会用 XProf / Trace 工具精准诊断真实性能瓶颈。 |
| | [**第 10 章：用 JAX 编程 TPU**](jax-stuff/) | 掌握 Mesh、NamedSharding、`jit` 与 `shard_map` 等并行编程利器，配趣味实例与习题。 |
| **第四部分：总结与番外** | [**第 11 章：总结与延伸阅读**](conclusion/) | 全书核心心法总复习，以及关于 TPU、GPU 与大模型系统的精选进阶书单。 |
| | [**第 12 章：如何理解 GPU**](gpus/) | 重磅番外：全面拆解 NVIDIA GPU（SM、Tensor Core、NVLink、InfiniBand）及与 TPU 对比。 |

## <span class="step-badge">05</span> 原著作者团队与致谢

本书原著 *How To Scale Your Model* 由 **Google DeepMind** 研究与工程团队开源撰写，作者包括：

- **Jacob Austin**、**Sholto Douglas**、**Roy Frostig**、**Anselm Levskaya**、**Charlie Chen**、**Sharad Vikram**、**Federico Lebron**、**Peter Choy**、**Vinay Ramasesh**、**Albert Webson**、**Reiner Pope\***。

*特别致谢 **James Bradbury** 与 **Blake Hechtman**，本书中许多经典的屋顶线推导与并行直觉均源自他们的开创性工作。*

全书每一章都穿插了精心设计的动手推导题与交互实验——别光用眼睛看，动手拖一拖滑块、算一算数量级，才是掌握系统扩展科学最快的捷径。话不多说，现在就推开大门，走进 [**第 1 章：屋顶线分析**](roofline/) 吧！
