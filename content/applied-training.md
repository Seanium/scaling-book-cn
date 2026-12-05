---
layout: distill
title: "实战：在 TPU 上训练 LLaMA 3（Training LLaMA 3 on TPUs）"
# permalink: /main/
description: "让我们运用上一节学到的知识，仔细剖析如何在 TPU v5p 上训练 LLaMA 3 系列模型。它们究竟有多大？不同配置下的训练成本有多高？应当如何进行分片（Sharding）？让我们通过一系列估算（back-of-the-envelope estimates），把前面章节的理论真正映射到现实中的大模型上。"
date: 2025-02-04
future: true
htmlwidgets: true
hidden: false

section_number: 6

previous_section_url: "../training"
previous_section_name: "第 5 部分：训练"

next_section_url: ../inference
next_section_name: "第 7 部分：推理"

bibliography: main.bib

giscus_comments: true
giscus_discussion: 8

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
  - name: "LLaMA 3 的架构长什么样？"
  - name: "估算参数量与 FLOPs"
  - name: "如何为 LLaMA 3-70B 训练进行分片（Sharding）"
  - name: "练习题"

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
    text-align: left;
    margin: 12px 0;
    text-align: center;
    font-size: 16px;
  }
---

> **本章导读**：本章是一次“手把手算大账”的综合实战，我们将把前面几章建立的 Roofline、Transformer 数学与分布式并行理论直接应用到 **LLaMA 3-70B** 在 **TPU v5p Pod（8960 芯片）** 上的大规模训练中。你将亲手完成四项核心工程核算：从 `config.json` 反推 70B 参数量与 15T token 总 FLOPs、评估 40% MFU 下的集群训练天数、拆分显存占用并理解“用大集群是为了算力而非显存”，以及推导出如何组合**数据并行（DP/FSDP）+ 序列并行（SP）+ 张量并行（TP）**以避开通信瓶颈。

*本节的目标是将上一节的结论应用到一个极其贴近工程实践的问题中：训练 LLaMA 3 系列（herd）模型。与前面几节不同，我们希望这一节的大部分推导都由你亲自动手完成。因此，我们把每个小问题的解答都折叠隐藏了起来，方便你先独立思考。不妨拿起纸笔，亲自算一算吧！*

### LLaMA 3 的架构长什么样？

LLaMA 3 模型家族<d-cite key="llama3"></d-cite>包含 3 个主力尺寸：LLaMA 3 8B、70B 和 405B。本节我们主要聚焦于 70B 模型，并将 8B 与 405B 留到文末的练习题中供你探索。下表列出了 LLaMA 3-70B 的架构参数，数据取自 LLaMA 的 [HuggingFace 页面](https://huggingface.co/NousResearch/Meta-Llama-3-70B/blob/main/config.json)。

| **超参数（hyperparam）**      | **数值（value）** |
| --------------------------- | --------------- |
| $$n_\text{layers}$$ (L)     | 80              |
| $$d_\text{model}$$ (D)      | 8,192           |
| $$d_{ff}$$ (F)              | 28,672          |
| $$n_\text{heads}$$ (N)      | 64              |
| $$n_\text{kv_heads}$$ (K)   | 8               |
| $$d_\text{qkv}$$ (H)        | 128             |
| $$n_\text{embeddings}$$ (V) | 128,256         |

为了展示这些参数查起来有多容易，下面直接贴出原始的配置文件以及字段之间的对应关系：

{% include figure.liquid path="assets/img/llama-json.png" class="img-fluid" %}

*建议你为各种主流开源大语言模型整理一张包含这些数字的汇总大表，这样就能一眼对比出不同模型所做的架构设计取舍。*

### 估算参数量与 FLOPs

**问题：** 根据上面这张表，我们能算出 LLaMA 3-70B 的总参数量吗？🤫 让我们运用[第 4 部分](../transformers)的知识，看看能不能正好算出 70B！

| 参数模块（param）          | 计算公式（formula）                                                                                                                               | 参数量（count）                                                |
| ------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| FFW（前馈网络）参数         | d_model * d_ff * 3（对应 SwiGLU 的门控 gate、上投影 up 和下投影 down 三个矩阵）* n_layers                                                            | 8,192 * 8,192 * 3.5 * 3 * 80 = **56.3e9**                    |
| 词表（Vocab）参数          | 2（输入词嵌入和输出词嵌入）* n_embeddings * d_model                                                                                                 | 2 * 128,256 * 8,192 = **2.1e9**                              |
| 注意力（Attention）参数     | n_layers * [ 2（对应 q 投影以及拼接后的输出投影）* d_model * n_heads * d_qkv + 2（对应 k 和 v 投影）* d_model * n_kv_heads * d_qkv ]                     | 80 * (2 * 8,192 * 64 * 128 + 2 * 8,192 * 8 * 128) = **12e9** |
| **总计**                  |                                                                                                                                                 | 56.3e9 + 2.1e9 + 12e9 = **70.4e9**                           |

太棒了！算出来的结果与预期完全吻合。正如预料的那样，你可以看到 FFW 参数在总参数量中占据绝对主导地位，不过注意力层的参数量同样不可小觑。

<p class="takeaway"><strong>核心要点</strong>：MLP 模块中的 3 个大型权重矩阵比 Transformer 中所有其他张量都要庞大得多，因此在估算模型显存或 FLOPs 时，我们通常几乎可以忽略其他所有参数。以 LLaMA 3-70B 为例，这 3 个矩阵就占了 70B 总参数量中的 56B。</p>

接下来让我们看看 FLOPs！*请回忆[第 4 部分](../transformers)中关于训练计算量的通用法则。*

**问题：** LLaMA 3 在每个训练步（training step）中，每处理一个 token 需要执行多少次 FLOPs？*这有助于我们判断整个训练过程究竟有多昂贵。*

{% details 想好之后，点击查看解答！ %}

**解答**：正如[第 4 部分](../transformers)所示，每个 token 的训练计算量大约为 $$6 \cdot \text{param count}$$ FLOPs，因此这里大约是 `6 * 70e9 = 4.2e11` FLOPs / token，也就是每个训练步中每个 token 约消耗半个 TFLOP。假设我们处于计算受限（compute-bound）状态且能达到完美的算力利用率，在单颗 TPU v5p 芯片上这大约需要 `4.2e11 / 4.59E+14 = 1ms`。

{% enddetails %}

**问题：** LLaMA 3 总共训练了约 15 万亿（15 trillion）个 token。总计算量是多少 FLOPs？

{% details 想好之后，点击查看解答！ %}

**解答**：这很简单，只需相乘即可：`4.2e11 * 15e12 = 6.3e24 FLOPs`，也就是 6.3 yottaFLOPs（尧浮点运算）。这简直是个天文数字！在单颗 TPU 上，这需要耗时 `6.3e24 / 4.59E+14 = 435 years`（435 年）。这个时间同样惊人！

{% enddetails %}

**问题：** 假设我们打算在一个完整的 TPU v5p Pod（共 16×20×28 = 8960 颗芯片）上进行训练。在 bfloat16 精度、40% MFU（模型算力利用率，Model FLOPs Utilization）且处于计算受限的前提下，完整训练需要多久？

{% details 想好之后，点击查看解答！ %}

**解答**：我们知道每颗 TPU v5p 的峰值算力为 4.59e14 FLOPs/秒。在 40% MFU 下，总训练时间大约为 `T = 6.3e24 / (8960 * 4.59e14 * 0.4) = 3.8e6 seconds`（秒）。**换算下来大约是 44 天！** 假设我们确实能够跑到 40% MFU，这个周期是相当合理的。

{% enddetails %}

**问题：** LLaMA 3-70B 预训练时使用的批次大小（batch size）大约为 4M token。要以这一批次大小完成训练，我们最少需要多少颗 TPU？*你可以假设参数为 bfloat16、优化器状态（optimizer state）为 float32，并且每层保存 2 次激活值检查点（activation checkpoints，分别位于每层开头和注意力模块之后）。*

{% details 想好之后，点击查看解答！ %}

**解答**：这道题本质上是在问显存占用，因为显存容量是对可用算力规模唯一的硬性约束。训练期间，HBM 显存主要有三大用途：模型参数、优化器状态和激活值检查点。如果我们假设权重采用 bfloat16、优化器状态采用 float32，并采用一种*非常*保守的激活重计算检查点策略（每层仅保存 2 次），显存开销如下：

| **显存占用项** | **计算式** | **大小** |
| --- | --- | --- |
| **参数（Params）** | 2 * 70GB | ~140GB |
| **优化器状态（Optimizer State）** | 8 * 70GB | ~560GB |
| **激活值检查点（Activation Checkpoints）** | 2 * 8192 * 4e6 * 2 * 80 | ~10.5TB |
| **总计（Total）** | | ~11.2TB |

这里总计需要约 11.2TB 显存。你可以注意到，哪怕采用了非常保守的检查点策略，激活值检查点依然在总显存中占据绝对大头。从技术上讲，我们还可以进一步缩减到每层 1 个检查点，或者采用微批次（microbatching），不过上面的估算已经足以反映大致图景。在这些假设下，由于每颗 TPU v5p 拥有 96GB HBM，我们至少需要 `11.2e12 / 96e9 = 117` 颗 TPU。实际上并不算多！

*那为什么我们不直接只用 117 颗芯片来训呢？* 因为那样训练完需要整整 `44 days * 8960 / 117 = 3369 days`（3369 天），将近十年！**这也太久了。** 不过，这个计算清楚地说明了一个事实：我们使用超大规模集群并非因为被显存卡住，而是因为我们需要额外的 FLOPs 算力。另外，由于我们保存激活值检查点的频率很低，反向传播时需要大量重计算，实际总计算量会接近 8ND FLOPs 而不是 6ND。
{% enddetails %}

**问题：** 在与上一题相同的假设下，如果我们使用 8960 颗 TPU v5p 芯片，平均每颗芯片会占用多少显存？

{% details 想好之后，点击查看解答！ %}

**解答**：总显存需求依然约为 11.2TB，因此摊到每颗芯片上仅约 1.3GB，几乎微不足道。即使我们采用激进得多的检查点策略（例如每层保存 12 个检查点以减少重计算），每颗芯片的显存占用也才 8GB 左右。在这种集群规模下，我们在训练阶段远远不会遇到显存容量瓶颈。

{% enddetails %}

<p class="takeaway"><strong>核心要点</strong>：从技术上讲，即使是在规模很小的芯片拓扑上也能训练超大规模模型，代价只是训练周期会极其漫长。只要掌握一次训练总 FLOPs 的计算方法，再结合一个合理的 MFU 假设与已知的集群拓扑，我们就能迅速粗算出整个训练需要耗费多长时间。</p>

### 如何为 LLaMA 3-70B 训练进行分片（Sharding）

让我们沿用上面的设定：假设我们要在一个包含 8960 颗芯片的 TPU v5p Pod 上，以 4M token 的批次大小（即每个批次包含 1024 条长度为 4096 的序列）训练 LLaMA 3-70B。接下来讨论一下这个模型最佳的分片策略是什么。

**问题：** 在上述假设下，我们能仅靠 FSDP（全分片数据并行，Fully Sharded Data Parallelism）来训练这个模型吗？先从简单情况开始，假设我们不做任何序列并行/上下文并行（sequence/context parallelism）。*这理应是你脑海中浮现的第一个方案，因为它最简单，而且如果可行，就不会引入任何额外的通信开销。*

{% details 想好之后，点击查看解答！ %}

**解答**：这个答案会稍微有点“咬文嚼字”。如前所述，LLaMA 3-70B 初始训练时的序列长度为 4K，因此 4M token 的总批次大小对应的*序列级批次大小（sequence batch size）*是 1024。这意味着纯数据并行/FSDP 最多只能切分到 1024 颗芯片上，*因为我们总共只有 1024 条序列可以沿数据并行维度进行切分*。因此，在“不引入任何额外通信的纯数据并行”这一简单意义下，答案是不行的。下一道题将探讨一个不那么咬文嚼字的版本。

{% enddetails %}

**问题：** 现在放宽“不做序列切分”的限制。如果我们允许同时在批次（batch）*和*序列（sequence）两个维度上做 FSDP，那么在 8960 颗芯片上，我们能只靠 FSDP 来训练 LLaMA 3-70B 吗？

{% details 想好之后，点击查看解答！ %}

**解答**：既然允许同时使用序列/上下文并行（sequence/context parallelism），我们就能扩展到远超 1024 颗芯片的规模。首先来计算每张芯片分到的单设备批次大小（per-device batch size）：如果采用 8960 路 FSDP，每颗 TPU 分到的批次大小为 `4 * 1024 * 1024 / 8960 = 468 tokens`。根据上一节的结论，当 $$\text{per device batch size} < 2550 / M_X$$ 时，FSDP 会受到 ICI（芯片间互连）带宽的限制。由于完整的 3D Pod 可以动用全部 3 条互连轴（$M_X = 3$），这个下界为 850，而我们的 468 远低于 850。**因此答案依然是否定的——即使动用全部 3 条轴，我们也会彻底陷入通信受限（communication-bound）。**

{% enddetails %}

**问题：** 现在让我们考虑将张量并行（Tensor Parallelism）与 FSDP 混合使用。是否存在某种组合，能让我们保持在计算受限区间内？如果存在，FSDP 和张量并行各自应该切分多少路？

{% details 想好之后，点击查看解答！ %}

**解答**：首先检查一下这种混合方案在理论上是否可行。我们知道，只有当单芯片批次大小小于 $2550^2 / 2F = 113$ 时，才会无论如何都受限于通信。正如前面算出的，我们的单芯片批次大小是 468，稳稳高于 113，所以这绝对可行！接下来，为了选出最优的 FSDP 路数，可以直接套用上一节的公式：

$$X_{opt} = \sqrt{\frac{2BN}{F}} = \sqrt{\frac{2 \cdot 4.19e6 \cdot 8960}{28672}} = 1618$$

将其取整为最接近且合理的 2 的幂次，就能得到大约 **2048 路 FSDP** 搭配 **4 路张量并行**。这套配置跑起来应该会非常高效！

{% enddetails %}

<p class="takeaway"><strong>核心要点</strong>：在完整的 TPU v5p Pod 上，我们可以通过组合数据并行（1024 路）、序列并行（2 路）和张量并行（4 路），以 4M token 的批次大小顺利训练 LLaMA 3-70B 而不会陷入通信受限。反观纯 FSDP，或者仅用 FSDP 加序列并行，都会落入通信受限区间。由此可见，我们在上一节推导出来的那些解析公式在工程实战中非常管用。</p>

<div class="interactive-widget" data-widget="training-parallelism"></div>

## 练习题

**练习 1 [将 LLaMA 70B 扩展到更多芯片]：** 假设我们想在保持相同批次大小的前提下，用 4 个 Pod 来训练 LLaMA 3-70B。此时应当采用怎样的并行方案？我们会处于计算受限还是通信受限？整个训练大约需要多长时间？*请注意使用正确的屋顶线（roofline）界限。*

**练习 2 [LLaMA 405B]：**

(a) 查阅 LLaMA 3-405B 的[配置文件](https://huggingface.co/NousResearch/Hermes-3-Llama-3.1-405B/blob/main/config.json)（这是一个受限访问模型，你可能需要先登录并申请权限才能查看），仿照前文列出一张包含所有关键超参数的表格。该模型总共有多少参数？每个训练步需要多少 FLOPs？如果训练 15T token，总计需要执行多少 FLOPs？

(b) 假设我们计划在 8 个 TPU v5p Pod 上进行训练。应当选择哪种并行策略？训练大约需要耗时多久？此时系统是计算受限还是通信受限？

<h3 class="next-section">第 6 部分到此结束！想继续学习第 7 部分关于 Transformer 推理的内容，请<a href="../inference">点击这里</a>。</h3>
