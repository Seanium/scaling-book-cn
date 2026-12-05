---
layout: distill
title: "如何扩展你的模型（How to Scale Your Model）"
subtitle: "从系统视角理解大模型在 TPU 上的扩展科学"
# permalink: /main/
description: "训练大语言模型（LLM）常常让人感觉像一门“炼金术”，但理解和优化模型性能其实大可不必如此。本书旨在揭开扩展语言模型的科学面纱：TPU（以及 GPU）如何工作并彼此通信、LLM 如何在真实硬件上运行，以及如何在训练和推理阶段对模型进行并行化，使其在超大规模集群上高效运转。如果你曾经好奇“训练这个 LLM 到底该花多少钱”、“自己部署这个模型需要多大显存”，或者“AllGather 究竟是什么”，我们希望这本书能为你带来切实的帮助。"
date: 2025-02-04
future: true
htmlwidgets: true
hidden: false

giscus_comments: true
giscus_discussion: 2

section_number: 0

previous_section_url: ""
previous_section_name: "第 0 部分：导言"

next_section_url: roofline
next_section_name: "第 1 部分：屋顶线分析"

bibliography: main.bib

citation: true

authors:
  - name: Jacob Austin
    url: "https://www.jacobaustin.org/"
    affiliations:
      name: Google DeepMind
  - name: Sholto Douglas
    url: "https://x.com/_sholtodouglas"
  - name: Roy Frostig
    url: "https://cs.stanford.edu/~rfrostig/"
  - name: Anselm Levskaya
    url: "https://anselmlevskaya.com/"
  - name: Charlie Chen
    url: "https://x.com/charliexychen"
  - name: Sharad Vikram
    url: "https://sharadvikram.com/"
  - name: Federico Lebron
    url: "https://fedelebron.com/"
  - name: Peter Choy
    url: "https://x.com/pchoy95"
  - name: Vinay Ramasesh
    url: "https://x.com/vinayramasesh"
  - name: Albert Webson
    url: "https://representation.ai/"
  - name: Reiner Pope<sup>*</sup>
    url: https://x.com/reinerpope

# Add a table of contents to your post.
#   - make sure that TOC names match the actual section names
#     for hyperlinks within the post to work correctly.
#   - please use this format rather than manually creating a markdown table of contents.
toc:
  - name: 全书结构概览
  - name: 章节目录

# Below is an example of injecting additional post-specific styles.
# This is used in the 'Layouts' section of this post.
# If you use this post as a template, delete this _styles block.
_styles: >
  .fake-img {
    background: #bbb;
    border: 1px solid rgba(0, 0, 0, 0.1);
    box-shadow: 0 0px 4px rgba(0, 0, 0, 0.1);
    margin-bottom: 12px;
  }
  .fake-img p {
    font-family: monospace;
    color: white;
    margin: 12px 0;
    text-align: center;
    font-size: 16px;
  }
---

> **欢迎阅读中文交互精读版**：本站完整收录 Google DeepMind 开源经典教材 *How To Scale Your Model* 全 13 篇中文精译内容，并专为深度阅读打造了多项交互辅助功能——你可以通过**左侧章节导航栏**随时跳转各章与本页目录，点击正文中的**行内注释编号**原地展开脚注，动手调节各章内置的**交互式模拟器与计算器**直观理解 Roofline、并行分片与推理权衡，点击**折叠习题解答框**自测推导过程，还可以通过顶部按钮一键切换**深色 / 浅色阅读模式**。

{% include figure.liquid path="assets/img/dragon.png" class="img-fluid" %}

深度学习中的许多领域至今仍像某种“黑魔法”，但优化模型的运行性能其实大可不必如此——即便是在超大规模集群上也是如此！从单张加速器到数以万计的芯片，背后都遵循着一套相对简洁的通用原则。掌握这些原则后，你将能够完成许多极具实用价值的工作：

- 粗略估算模型各个部分的性能距离理论最优值还有多远。
- 针对不同硬件规模，在各类并行化方案（即如何把计算拆分到多台设备上）之间做出有理有据的抉择。
- 估算训练和运行大型 Transformer 模型所需的时间与成本。
- 设计能够充分利用[特定](https://arxiv.org/abs/2205.14135)[硬件](https://arxiv.org/abs/1911.02150)[特性](https://arxiv.org/abs/2007.00072)的算法。
- 基于对当前算法性能瓶颈的清晰认知，反向指导硬件架构设计。

**前置背景要求：** 我们假设你对大语言模型（LLM）和 Transformer 架构有基本了解，但不要求你事先掌握它们在大规模集群上的运行机制。你应当熟悉 LLM 训练的基础知识，如果对 JAX 有一定初步认识就更理想了。推荐的前置参考资料包括[这篇图解 Transformer 博客](https://jalammar.github.io/illustrated-transformer/)以及[原始 Transformer 论文](https://arxiv.org/abs/1706.03762)。你也可以查阅[这份拓展书单](conclusion#further-reading)，获取更多值得同步或进阶阅读的优质资料。

**目标与反馈：** 读完本书后，你应当能够从容地为指定硬件平台上的某个 Transformer 模型估算出最佳的并行化方案，并大致推算出训练和推理所需的耗时。如果读完后你仍觉得不够明晰，欢迎发邮件或留言告诉我们！我们非常希望听到你的意见，以便把内容打磨得更加通俗透彻。

<p class="announce">你可能还会喜欢新增的 <a href="gpus">第 12 章</a>，专门深入探讨 NVIDIA GPU！</p>

### 为什么你应该关心这些内容？

放在三四年前，绝大多数机器学习研究者大概还不需要了解本书中的任何内容。但在今天，哪怕是“小”模型的运行也已经如此逼近硬件极限，以至于想要开展前沿原创研究，就必须将大规模扩展下的效率纳入考量。<d-footnote>纵观历史，机器学习研究似乎一直遵循着某种系统创新与软件抽象交替推进的“钟摆周期（tick-tock cycle）”。当年 Alex Krizhevsky 为了让卷积神经网络（CNN）跑得够快，不得不手写极其晦涩的 CUDA 代码；但没过几年，Theano 和 TensorFlow 这类框架的出现就让研究者不必再亲自动手了。也许今天的大模型领域也会重演这一幕，几年后本书所讲的一切都将被底层系统完全抽象掉。然而，缩放定律（scaling laws）正不断将模型推向硬件能力的绝对前沿——在可预见的未来，从事顶尖研究几乎注定与“如何把模型高效扩展到大规模硬件拓扑上”密不可分。</d-footnote> **如果一项改进在基准测试上带来了 20% 的提升，代价却是屋顶线效率（roofline efficiency）下降 20%，那这项提升便毫无意义。** 许多前景看好的模型架构之所以屡屡折戟，要么是因为它们天生*无法*在大规模下高效运行，要么是因为没人愿意投入精力去把它们优化到位。

**“模型扩展（model scaling）”的核心目标，是在增加用于训练或推理的芯片数量时，实现吞吐量按比例线性增长。** 这被称为“*强扩展（strong scaling）*”。虽然增加芯片数量（即“并行化”）通常能缩短计算时间，但同时也会引入额外的芯片间通信开销。一旦通信耗时超过了计算耗时，系统就会陷入“通信受限（communication bound）”状态，从而无法继续实现强扩展。<d-footnote>随着计算时间不断缩短，你往往还会遭遇单芯片层面的瓶颈。你手里那块崭新的 TPU 或 GPU 标称算力可能高达每秒 500 万亿次运算，但如果稍不留神，它一旦陷在把参数在显存中来回搬运的泥潭里，实际发挥出的算力可能连十分之一都不到。单芯片计算能力、显存带宽（memory bandwidth）以及总显存容量三者之间的相互作用，正是整个扩展故事的关键所在。</d-footnote> 只要我们对硬件有足够深刻的理解、能够提前预判瓶颈会在何处出现，就能通过重新设计或调整模型配置来巧妙规避它们。<d-footnote>硬件设计师面对的则是这个问题的逆问题：在尽可能降低成本的前提下，为算法打造刚好足够的算力、带宽与显存。你可以想象这种“软硬件协同设计（co-design）”的压力有多大——你必须提前押注两到三年后第一批芯片真正流片交付时，主流算法会演变成什么模样。TPU 的诞生堪称这场豪赌中的一次辉煌胜利。矩阵乘法是一种极为独特的算法，它在每字节访存上消耗的浮点运算量（FLOPs）远高于几乎所有其他算子（每字节 N 次 FLOPs）；早期 TPU 凭借其脉动阵列（systolic array）架构，在单位成本性能（perf / $）上大幅领先于同期的 GPU。TPU 天生就是为机器学习负载量身定制的，而配备张量核心（Tensor Cores）的 GPU 如今也在迅速演化以抢占这一生态位。但你完全可以设想，假如当年神经网络没能迎来爆发，或者算法发生了某种根本性的范式转变，令灵活性天生不如 GPU 的 TPU 难以胜任，那代价将会何等惨重。</d-footnote>

*本书的宗旨，就是阐明 TPU（以及 GPU）硬件的底层运作机制，以及 Transformer 架构是如何围绕现代硬件特性一步步演化出卓越性能的。我们希望它既能启发致力于设计新架构的研究者，也能助力让当代大语言模型跑得更快的系统工程师。*

## 全书结构概览

本书的整体结构如下：

<div class="interactive-widget" data-widget="book-roadmap"></div>

[第 1 章](roofline) 介绍屋顶线分析（roofline analysis），剖析制约我们扩展能力的三大核心因素（通信、计算与显存）。[第 2 章](tpus) 与 [第 3 章](sharding) 将深入讲解 TPU 的工作原理——既剖析单颗芯片内部结构，也重点探讨其作为互联系统时芯片间链路（inter-chip links）有限的带宽与延迟。我们将逐一解答如下问题：

* 给定尺寸的矩阵乘法理论上应该耗时多久？在什么临界点上，它会受限于算力、显存带宽或通信带宽？
* TPU 是如何通过互联网络组装成训练集群的？系统各个环节分别拥有多少带宽？
* 在多颗 TPU 之间执行张量的聚合（gather）、分散（scatter）或重新分布（re-distribute）需要多长时间？
* 当两个矩阵以不同方式分布式切分在多台设备上时，如何高效地计算它们的矩阵乘法？

{% include figure.liquid path="assets/img/pointwise-product.gif" class="img-small" caption="<b>图：</b>引自 <a href='tpus'>第 2 章</a> 的示意图，展示了 TPU 执行逐元素乘法（elementwise product）的过程。取决于数组规模与各条链路的带宽，我们的计算可能会处于计算受限（compute-bound，充分吃满硬件算力）或访存受限（memory-bound，被显存加载速度卡住）状态。" %}

五年前，机器学习领域还是百花齐放的架构格局——卷积网络（ConvNets）、LSTM、MLP、Transformer 各领风骚；而如今，舞台中央几乎只剩下了 Transformer<d-cite key="transformers"></d-cite>。我们坚信，彻底吃透 Transformer 架构的每一个部件物超所值：每个矩阵的确切维度、归一化（normalization）发生的位置、各个模块分别包含多少参数量与 FLOPs<d-footnote>浮点运算次数（FLoating point OPs），本质上就是所需的加法与乘法总次数。尽管不少资料习惯把 FLOPs 当作“每秒运算次数”来用，但在本书中，我们统一使用 FLOPs/s 来明确表示运算速率。</d-footnote>。[第 4 章](transformers) 将细致推演这套“Transformer 数学”，演示如何精确核算训练和推理阶段的参数量与 FLOPs。由此我们可以准确知道模型会占用多少显存、计算和通信各耗费多少时间，以及注意力机制（attention）何时会在开销上超过前馈网络模块（feed-forward blocks）。

{% include figure.liquid path="assets/img/transformer-diagram.png" class="img-fluid" caption="<b>图：</b>标准 Transformer 层的结构示意图，其中每一次矩阵乘法（matmul）都用圆圈内的实心点表示，所有参数（归一化层除外）均以紫色标出。<a href='transformers'>第 4 章</a> 将对这张图进行更细致的拆解。" %}

[第 5 章：训练](training) 与 [第 7 章：推理](inference) 是全书的核心章节。在这两章中，我们将探讨最根本的问题：给定一定规模的模型和一定数量的芯片，该如何并行化我的模型以保持在“强扩展”区间内？这个问题看似简单，答案却出人意料地错综复杂。从宏观上看，将模型切分到多颗芯片上主要有四种核心并行技术——**数据并行（data）**、**张量并行（tensor）**、**流水线并行（pipeline）**以及**专家并行（expert）**，此外还有一系列降低显存占用的关键手段，包括**重计算（rematerialization）**、**优化器/模型分片（即 ZeRO）**、**主机端卸载（host offload）**和**梯度累积（gradient accumulation）**。我们将在这里对它们逐一展开讨论。

我们希望在读完这些章节后，面对全新的模型架构或部署场景，你能够独立在各种策略之间做出合理权衡。[第 6 章](applied-training) 与 [第 8 章](applied-inference) 则是两篇实战教程，将前述理论完整应用到热门开源模型 LLaMA 3 上。

最后，[第 9 章](profiling) 和 [第 10 章](jax-stuff) 将带你了解如何用 JAX 将上述思想付诸代码实现，以及在性能不如预期时如何进行性能剖析（profile）与调试排错。[第 12 章](gpus) 是最新加入的章节，将同样深入剖析 GPU 架构。

全书各章穿插了许多供你亲自动手推导的练习题。完全不必有压力非得通读所有章节或严格按顺序阅读，也欢迎随时向我们提供反馈。目前本书仍处于持续完善阶段，未来还会继续修订更新。感谢你的阅读！

*在此谨向 James Bradbury 和 Blake Hechtman 致谢，本书中的许多核心思想均源自他们的推导与贡献。*

<h3 class="next-section">话不多说，现在就进入 <a href="roofline">第 1 章</a>，探索 TPU 的屋顶线分析吧。</h3>

## 章节目录

*这套系列文章的篇幅或许比必要的更长一些，但希望这不会吓退你。前三章属于基础知识铺垫——如果你对相关内容已经驾轻就熟，完全可以跳过，不过它们引入了后续章节沿用的符号体系。最后几部分或许最具实战价值，因为它们手把手讲解如何应对真实世界中的大模型。*

**第一部分：基础知识（Preliminaries）**

* [**第 1 章：屋顶线分析简介**](roofline)。算法性能受制于三大要素：计算、通信与显存。借助它们，我们就能近似估算算法的实际运行速度。

* [**第 2 章：如何理解 TPU**](tpus)。TPU 的内部机制是怎样的？这些硬件特性又如何决定我们能训练和部署怎样的模型？

* [**第 3 章：分片矩阵及其乘法运算**](sharding)。本章通过我们最钟爱的核心算子——（分片）矩阵乘法，深入浅出地讲解模型分片与多 TPU 并行化。

**第二部分：Transformer 详解（Transformers）**

* [**第 4 章：你必须掌握的全部 Transformer 数学**](transformers)。Transformer 在前向与反向传播中一共消耗多少 FLOPs？如何核算其参数量？KV 缓存（KV Cache）有多大？本章将带你完整推演一遍。

* [**第 5 章：如何并行化训练 Transformer**](training)。FSDP、Megatron 分片、流水线并行——给定芯片数量、模型规模与批大小（batch size），如何以最高效率完成训练？

* [**第 6 章：实战——在 TPU 上训练 LLaMA 3**](applied-training)。我们该如何在 TPU 上训练 LLaMA 3？需要耗时多久？总成本几何？

* [**第 7 章：关于 Transformer 推理的一切**](inference)。模型训练完成后，还必须将其部署上线提供服务。推理引入了一个全新维度——延迟（latency），并彻底改写了显存占用格局。我们将剖析分离式推理服务（disaggregated serving）的工作原理，以及如何理解与优化 KV 缓存。

* [**第 8 章：实战——在 TPU 上部署 LLaMA 3**](applied-inference)。在 TPU v5e 上提供 LLaMA 3 推理服务需要多少成本？延迟与吞吐量之间存在怎样的权衡（tradeoff）？

**第三部分：工程实战教程（Practical Tutorials）**

* [**第 9 章：如何对 TPU 代码进行性能剖析**](profiling)。真实世界中的 LLM 从不像纯理论推导那样简单。本章讲解 JAX + XLA 技术栈，并演示如何借助 JAX / TensorBoard Profiler 定位并解决实际性能问题。

* [**第 10 章：用 JAX 编程 TPU**](jax-stuff)。JAX 提供了一系列神奇的并行计算 API，但前提是你要懂得如何正确驾驭它们。本章包含趣味示例与详尽习题。

**第四部分：总结与拓展内容（Conclusions and Bonus Content）**

* [**第 11 章：总结与延伸阅读**](conclusion)。全书核心心得回顾，以及关于 TPU 与大语言模型的精选进阶书单。

* [**第 12 章：如何理解 GPU**](gpus)。一篇特别加更的番外篇章，深入剖析 GPU 的工作原理、互联网络架构，以及其屋顶线特征与 TPU 的异同。
