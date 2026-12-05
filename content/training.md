---
layout: distill
title: "如何并行化训练 Transformer（How to Parallelize a Transformer for Training）"
# permalink: /main/
description: "本章探讨大语言模型训练中使用的四种主要并行策略：数据并行（DP）、全分片数据并行（FSDP）、张量并行（TP）以及流水线并行（PP）。针对每种策略，我们都会精确推导出系统何时开始受限于通信瓶颈。"
date: 2025-02-04
future: true
htmlwidgets: true
hidden: false

section_number: 5

previous_section_url: "../transformers"
previous_section_name: "第 4 部分：Transformer 数学"

next_section_url: ../applied-training
next_section_name: "第 6 部分：实战训练 LLaMA"

bibliography: main.bib

giscus_comments: true
giscus_discussion: 7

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
  - name: "我们所说的“扩展”究竟是什么意思？"
  - subsections:
    - name: "数据并行（Data Parallelism）"
    - name: "全分片数据并行（FSDP）"
    - name: "张量并行（Tensor Parallelism）"
    - name: "结合 FSDP 与张量并行"
    - name: "流水线并行（Pipelining）"
    - name: "跨 Pod 扩展"
  - name: "TPU 上训练大语言模型的核心要点"
  - name: "几道练习题"
  - name: "附录"
  - subsections:
    - name: "附录 A：推导反向传播的通信开销"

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

> **本章导读**：本章用统一的矩阵分片视角，系统剖析大模型训练的四大核心并行策略——**数据并行（DP）**、**全分片数据并行（FSDP / ZeRO-3）**、**张量并行（TP）**与**流水线并行（PP）**。你将学会对每种策略精确推导计算耗时 $T_\text{math}$ 与通信耗时 $T_\text{comms}$，掌握各自的通信受限阈值（如单卡批次阈值 $B/X > C/W_\text{ici}$、张量并行上限 $Y < M_Y \cdot F/2550$），并学会通过**混合 FSDP + TP** 求解最优切分比例 $X_\text{opt}$，将单卡最低计算受限批次压缩至约 100 tokens，最终理解如何跨越数据中心网络（DCN）实现多 Pod 扩展。

## 我们所说的“扩展”究竟是什么意思？

“模型扩展（model scaling）”的目标，是在增加用于训练或推理的芯片数量时，能够获得与之成正比的线性吞吐量提升（我们称之为*强扩展（strong scaling）*）。单颗芯片上的性能取决于显存带宽与算力（FLOPs）之间的权衡，而集群层面的性能则取决于能否将芯片间通信隐藏在有效的矩阵计算（FLOPs）之中，使二者重叠执行。这绝非易事：因为增加芯片数量不仅会增大通信负载，还会减少每颗设备上可用于掩盖通信开销的计算量。正如我们在[第 3 节](../sharding)中所见，分片矩阵乘法往往需要昂贵的 AllGather 或 ReduceScatter 集合通信，它们可能会阻塞 TPU，使其无法执行有效计算。本节的目标就是找出这些通信在何时变得*过于昂贵*。

在本节中，我们将讨论四种常见的并行策略：（纯）**数据并行（Data Parallelism）**、**全分片数据并行（Fully-Sharded Data Parallelism，FSDP / ZeRO 分片）**、**张量并行（Tensor Parallelism，也称模型并行）**，以及（简要介绍）**流水线并行（Pipeline Parallelism）**。针对每一种策略，我们都将展示它引入了怎样的通信开销，以及该开销在何处开始成为计算开销的瓶颈。<d-footnote>我们将重点关注通信瓶颈——尽管显存容量约束同样重要，但在预训练阶段，只要结合重计算（rematerialization，即激活检查点 / activation checkpointing）并使用规模足够大的芯片集群，显存容量通常不会构成瓶颈。此外，本文也不讨论面向 MoE 模型的专家并行（Expert Parallelism）——它会大幅扩展设计空间——而只聚焦于稠密（dense）Transformer 这一基础情形。</d-footnote>在本节中，你可以完全专注于芯片间的通信开销：因为只要单颗芯片上的批次大小（batch size）足够大，从 HBM 到 MXU 的片内数据搬运就已经能够与计算完全重叠。

为了简化本节的计算，我们将使用以下记号：

| 符号 | 含义（模型参数） |
| :------- | :--------------------------------------------------------------------- |
| D | **d**<sub>model</sub>（隐藏层维度 / 残差流维度） |
| F | **d**<sub>ff</sub>（前馈网络维度） |
| B | 批次维度（批次中的总 token 数；是全局总量，而非单设备量） |
| T | 序列长度（Sequence length） |
| L | 模型层数（Number of layers） |

| 符号 | 含义（硬件特性） |
| :------- | :------------------------------------------------------------------------------------------------ |
| C | 单颗芯片的算力（FLOPS/s） |
| W | 网络带宽（双向带宽，通常带下标如 $W_{\text{ici}}$ 或 $W_{\text{dcn}}$） |
| X | 沿网格轴（mesh axis）X 的芯片数量 |
| Y | 沿另一条网格轴（标记为 Y）的芯片数量 |
| Z | 沿第三条网格轴（标记为 Z）的芯片数量 |

为了简洁起见，**我们将把 Transformer 近似为若干 MLP 模块的堆叠**——正如我们在[第 4 节](../transformers)中看到的，对于较大的模型而言，注意力机制（attention）在总 FLOPs 中只占相对较小的比例。我们也将忽略门控（gating）矩阵乘法，从而为每一层留下如下简洁的结构：

{% include figure.liquid path="assets/img/transformer-layer.png" class="img-fluid" caption="<b>图：</b>简化的 Transformer 层结构。我们将每个前馈网络（FFW）模块视为两个矩阵的堆叠：<b>W<sub>in</sub></b>: <code>bf16[D, F]</code>（升维投影）和 <b>W<sub>out</sub></b>: <code>bf16[F, D]</code>（降维投影），输入为 <b>In</b>: <code>bf16[B, D]</code>。" %}

{% details 以下是未做并行化的小型 Transformer 完整算法。 %}

<div markdown=1 class="algorithm">

**前向传播（Forward pass）：** 需要计算 Loss[B]

1.  Tmp[B, F] = In[B, D] *<sub>D</sub> W<sub>in</sub>[D, F]
2.  Out[B, D] = Tmp[B, F] *<sub>F</sub> W<sub>out</sub>[F, D]
3.  Loss[B] = ...

**反向传播（Backward pass）：** 需要计算 dW<sub>out</sub>[F, D], dW<sub>in</sub>[D, F]

1.  dOut[B, D] = ...
2.  dW<sub>out</sub>[F, D] = Tmp[B, F] *<sub>B</sub> dOut[B, D]
3.  dTmp[B, F] = dOut[B, D] *<sub>D</sub> W<sub>out</sub>[F, D]
4.  dW<sub>in</sub>[D, F] = In[B, D] *<sub>B</sub> dTmp[B, F]
5.  dIn[B, D] = dTmp[B, F] \*<sub>F</sub> W<sub>in</sub>[D, F] (*供前一层使用*)

</div>

我们列出这一基准算法，以便与后续加入通信操作的并行算法进行对比。

{% enddetails %}

以下是我们将要讨论的 4 种并行策略。每一种策略都可以唯一地由上图中 **In**、**W<sub>in</sub>、W<sub>out</sub> 和 Out** 的分片方式来定义。

**1. 数据并行（Data parallelism）：** *激活值沿批次维（batch）分片，参数和优化器状态在每个设备上完整复制。通信仅发生在反向传播阶段。*

$$\text{In}[B_X, D] \cdot_D W_\text{in}[D, F] \cdot_F W_\text{out}[F, D] \rightarrow \text{Out}[B_X, D]$$

**2. 全分片数据并行（FSDP 或 ZeRO-3）：** *激活值沿批次维分片（与纯数据并行相同），参数沿同一网格轴分片，并在前向传播使用前即时执行 AllGather 收集。优化器状态也沿同一轴分片。有效消除了冗余显存占用。*

$$\text{In}[B_X, D] \cdot_D W_\text{in}[D_X, F] \cdot_F W_\text{out}[F, D_X] \rightarrow \text{Out}[B_X, D]$$

**3. 张量并行（Tensor parallelism，又称 Megatron 分片或模型并行）：** *激活值沿 D（$d_\text{model}$）分片，参数沿 F（$d_{ff}$）分片。在每个模块前后分别对激活值执行 AllGather 和 ReduceScatter。可与 FSDP 兼容组合。*

$$\text{In}[B, D_Y] \cdot_D W_\text{in}[D, F_Y] \cdot_F W_\text{out}[F_Y, D] \rightarrow \text{Out}[B, D_Y]$$

**4. 流水线并行（Pipeline parallelism）：** *权重沿层维度（layer）分片，激活值被切分为微批次（microbatch）并沿层维度依次传递。流水线各阶段之间的通信开销极小（只需将激活值传递单跳距离）。略微滥用记号，可写作：*

$$\text{In}[L_Z, B, D][i] \cdot_D W_\text{in}[L_Z, D, F][i] \cdot_F W_\text{out}[L_Z, F, D][i] \rightarrow \text{Out}[L_Z, B, D][i]$$

### 数据并行（Data Parallelism）

**记号表示：** $$\text{In}[B_X, D] \cdot_D W_\text{in}[D, F] \cdot_F W_\text{out}[F, D] \rightarrow \text{Out}[B_X, D]$$

当你的模型哪怕在极小的批次大小下（>240 个 token，从而处于计算受限状态）都能装进单颗芯片时，**你应当始终使用简单的数据并行。** 只要 TPU 数量小于批次大小，纯数据并行就能将激活值拆分到任意数量的 TPU 上。前向传播不包含任何通信；但在每个训练步结束时，**每颗 TPU 都会对其本地梯度执行一次 AllReduce，在更新参数之前完成梯度同步。**

{% include figure.liquid path="assets/img/data-parallelism.png" class="img-fluid" caption="<b>图：</b>纯数据并行示意图（前向传播）。我们的激活值（左侧）完全沿批次维度分片，而权重则完全复制，因此每颗 TPU 都保存有一份完全相同的权重副本。这意味着权重的总显存占用扩大了 N 倍，但前向传播不需要任何通信。" %}

{% details 以下是前向传播和反向传播的完整算法。为了简洁起见，我们略微滥用记号，将 dL/dOut 简记为 dOut。 %}

<div markdown=1 class="algorithm">

**纯数据并行算法：**

**前向传播：** 需要计算 Loss[B<sub>X</sub>]

1.  Tmp[B<sub>X</sub>, F] = In[B<sub>X</sub>, D] \*<sub>D</sub> W<sub>in</sub>[D, F]
2.  Out[B<sub>X</sub>, D] = Tmp[B<sub>X</sub>, F] \*<sub>F</sub> W<sub>out</sub>[F, D]
3.  Loss[B<sub>X</sub>] = ...

**反向传播：** 需要计算 dW<sub>out</sub>[F, D], dW<sub>in</sub>[D, F]

1.  dOut[B<sub>X</sub>, D] = ...
2.  dW<sub>out</sub>[F, D] {U<sub>X</sub>} = Tmp[B<sub>X</sub>, F] \*<sub>B</sub> dOut[B<sub>X</sub>, D]
3.  dW<sub>out</sub>[F, D] = **AllReduce**(dW<sub>out</sub>[F, D] {U<sub>X</sub>}) (*不在关键路径上，可异步执行*)
4.  dTmp[B<sub>X</sub>, F] = dOut[B<sub>X</sub>, D] \*<sub>D</sub> W<sub>out</sub>[F, D]
5.  dW<sub>in</sub>[D, F] {U<sub>X</sub>} = In[B<sub>X</sub>, D] \*<sub>B</sub> dTmp[B<sub>X</sub>, F]
6.  dW<sub>in</sub>[D, F] = **AllReduce**(dW<sub>in</sub>[D, F] {U<sub>X</sub>}) (*不在关键路径上，可异步执行*)
7.  dIn[B<sub>X</sub>, D] = dTmp[B<sub>X</sub>, F] \*<sub>F</sub> W<sub>in</sub>[D, F] (*供前一层使用*)

</div>

我们忽略了损失函数的细节，并简记 $\text{Tmp} = W_\text{in} \cdot \text{In}$。请注意，尽管最终损失值是平均后的 **AllReduce**(Loss[B<sub>X</sub>])，但实际上我们只需要在反向传播求权重梯度平均时执行 AllReduce。

{% enddetails %}

请注意，前向传播中没有任何通信——**所有通信都在反向传播中完成**！反向传播还有一个极佳的性质：这些 AllReduce 并不在“关键路径（critical path）”上，这意味着每次 AllReduce 都可以在方便的时候异步执行，而不会阻塞后续的矩阵计算操作。当然，如果总通信开销超过了总计算开销，通信*仍然会成为瓶颈*，但从工程实现的角度来看，这种策略要宽容得多。我们稍后会看到，模型/张量并行并不具备这一优良性质。

**为什么要这样做？** 纯数据并行通过沿批次维度切分激活值来缓解激活显存压力，只要有更多芯片来分摊批次维度，我们几乎可以任意增大批次大小。特别是在训练阶段，激活值往往占据了绝大部分显存，这种策略非常有效。

**为什么不总是这样做？** 纯数据并行对模型参数和优化器状态带来的显存压力毫无帮助，这意味着在真正有意思的大规模模型训练中，当参数 + 优化器状态无法装进单颗 TPU 时，纯数据并行就派不上用场了。为了建立数量级直觉：假设我们使用 bf16 存储参数、fp32 存储 Adam 优化器状态<d-footnote>Adam 需要存储参数、一阶矩累加器和二阶矩累加器。由于参数采用 bfloat16，优化器状态采用 float32，每个参数需要占用 `2 + 8 = 10` 字节。</d-footnote>，那么单卡能装下的最大模型参数量为 $$\text{TPU memory} / 10$$。例如，在拥有 96GB HBM 的 TPU v5p 芯片上，使用纯数据并行最多只能装下约 9B 参数的模型。

<p markdown=1 class="takeaway">**要点总结**：使用 Adam 优化器和纯数据并行时，我们能训练的最大模型规模为 $$\text{num_params} = \text{HBM per device} / 10$$。对于 TPU v5p 而言，这大约是 9B 参数。<d-footnote>请注意，这一估算尚未计入梯度检查点（激活值），因此在实际中并不可行。这只是一个批次大小为 1 token 时的绝对下界。</d-footnote></p>

*为了在真实的大模型训练中发挥作用，我们必须至少对模型参数或优化器状态进行部分分片。*

**我们何时会被通信卡住瓶颈？** 如前所示，每一层有两次 AllReduce，每次的数据量大小为 $$2DF$$（对应 bf16 权重）。那么，数据并行在什么条件下会让我们变成通信受限（communication-bound）？

按照前文的符号表，令 $C$ = 单芯片算力（FLOPs/s），$W_{\text{ici}}$ = **双向**网络带宽，$X$ = 批次维度切分的分片数量<d-footnote>我们假设该切分是在 ICI 网格上进行的，因此相关的网络带宽为 $W_\text{ici}$。</d-footnote>。让我们计算执行相关矩阵乘法所需的时间 $$T_\text{math}$$，以及所需的通信时间 $$T_\text{comms}$$。由于该并行策略在前向传播中没有通信，我们只需针对反向传播计算这两个量即可。

*通信时间：* 根据前几节的结论，在一维网格（1D mesh）上执行一次 AllReduce 所需的时间仅取决于被归约数组的总字节数和 ICI 带宽 $W_\text{ici}$；具体而言，AllReduce 耗时为 $2 \cdot \text{total bytes} / W_\text{ici}$。由于我们需要对 $W_\text{in}$ 和 $W_\text{out}$ 都执行 AllReduce，每层共有 2 次 AllReduce。每次 AllReduce 针对一个权重矩阵，包含 $DF$ 个参数，即 $2DF$ 字节。综合以上，单层反向传播中 AllReduce 的总耗时为：

$$\begin{align}
T_\text{comms} &= \frac{2 \cdot 2 \cdot 2 \cdot D \cdot F}{W_\text{ici}}. \\
\end{align}$$

*矩阵乘法时间：* 每一层在前向传播中包含 2 次矩阵乘法，在反向传播中包含 4 次矩阵乘法，每次都需要 $2(B/X)DF$ 次 FLOPs。因此，单层在反向传播中的计算耗时为：

$$\begin{align}
T_\text{math} &= \frac{2 \cdot 2 \cdot 2 \cdot B \cdot D \cdot F}{X \cdot C} \\
\end{align}$$

由于我们将计算与通信重叠执行，每一层的总耗时近似为二者的最大值：

$$\begin{aligned}
T &\approx \max(\frac{8 \cdot B \cdot D \cdot F}{X \cdot C}, \frac{8 \cdot D \cdot F}{W_\text{ici}}) \\
T &\approx 8 \cdot D \cdot F \cdot \max(\frac{B}{X \cdot C}, \frac{1}{W_\text{ici}})
\end{aligned}$$

当 $$T_\text{math}/T_\text{comms} > 1$$ 时，系统处于计算受限（compute-bound）状态，即：

$$\begin{align}
\frac{B}{X} > \frac{C}{W_\text{ici}}.
\end{align}$$

最终结论非常清晰：要在使用数据并行时保持计算受限，单设备批次大小 $$B / X$$ 必须超过 ICI 的计算强度（operational intensity）$C / W_\text{ici}$。这归根结底是因为计算时间随单设备批次大小线性增长，而通信时间与该量无关（因为我们传输的是模型权重）。请注意，条件 $B/X > C/W_\text{ici}$ 与单设备计算受限法则 $B > 240$ 极为相似；在那条单卡法则中，原因同样是计算时间随批次大小增长，而数据传输量（在 $B \ll F, D$ 的区间内）与批次大小无关。

让我们代入真实数字来感受一下量级。对于 TPU v5p，在 ICI 上进行一维数据并行时，`C=4.6e14` 且 `W=2 * 9e10`，因此**每颗芯片的批次大小必须至少为 2,550 个 token，才能避免通信受限**。由于我们可以在多个网格轴上同时执行数据并行，如果把一个 TPU v5p Pod 的全部三条轴都用于纯数据并行，我们的带宽 $W_\text{ici}$ 将扩大为 3 倍，从而可以将单颗 TPU 的批次大小下探到仅 BS=850，即整个 Pod（8960 颗芯片）每批次 7.6M tokens！**这告诉我们，纯数据并行实际上相当难以触及通信瓶颈！**

<p markdown=1 class="takeaway">**注释 [上下文并行 / Context Parallelism]：** 在本节中，$B$ 始终指**以 token 为单位**的总批次大小。不过显然，一个批次是由许多不同的序列组成的，这在实际中是如何运作的呢？就 MLP 而言，**token 就是 token**！无论它们属于同一条序列还是两条不同的序列，对 MLP 来说毫无区别。因此，我们基本上可以自由地同时在批次维度和序列维度上做数据并行：后者被称为上下文并行（context parallelism）或序列并行（sequence parallelism），但你可以直接把它理解为另一种形式的数据并行。注意力机制比 MLP 棘手一些，因为它涉及跨序列内的计算，但这可以通过在注意力计算期间收集 KV 或 Q 并精心重叠 FLOPs 与通信来解决（通常使用一种叫做“Ring Attention”的技术）。在整个本节中，我们将完全忽略序列维度，直接假设存在一定程度的批次并行或序列并行。</p>

**关于多网格轴的说明：** 我们应当简要说明使用多个网格轴（mesh axes）会如何影响可用带宽。当我们将某种并行策略分布到多个网格轴上时，我们可以获得更高的聚合带宽：

* **定义：** $M_X$（以及 $M_Y$、$M_Z$ 等）表示某种并行策略所跨越的硬件网格轴数量。
* **效果（带宽受限情形下）：** 使用 $M$ 条轴可以提供（大约 $M$ 倍的）聚合链路带宽，因此集合通信耗时按 $\propto 1/M_X$ 缩减。

### 全分片数据并行（FSDP）

**记号表示：** $$\text{In}[B_X, D] \cdot_D W_\text{in}[D_X, F] \cdot_F W_\text{out}[F, D_X] \rightarrow \text{Out}[B_X, D]$$

全分片数据并行（Fully-Sharded Data Parallelism，通常称为 FSDP 或 ZeRO 分片<d-cite key="zero"></d-cite>）将模型的优化器状态和权重切分到各个数据并行分片上，并在需要时高效地收集（gather）和归约散射（reduce-scatter）。**与纯数据并行相比，FSDP 大幅降低了单设备的显存占用，并节省了反向传播中的冗余更新算力，同时几乎不引入任何额外开销。**

{% include figure.liquid path="assets/img/fsdp.png" class="img-fluid" caption="<b>图：</b>FSDP 沿数据并行轴对 W<sub>in</sub> 的收缩维和 W<sub>out</sub> 的输出维进行分片。这降低了显存占用，但（根据第 3 节的规则）要求我们在执行矩阵乘法之前先 AllGather 收集 W 的完整权重。请注意，激活值（左侧）<i>并未沿收缩维分片</i>，这正是迫使我们收集权重的原因。<b>此外，我们的权重优化器状态也同样沿收缩维进行了分片。</b>" %}

你可能还记得（来自[第 3 节](../sharding)），一次 AllReduce 可以等价地分解为一次 AllGather 加一次 ReduceScatter。这意味着，与其像标准数据并行那样对完整梯度执行 AllReduce，不如把权重和优化器状态分片存储在各个芯片上：在前向传播的每一层中对权重执行 AllGather，在反向传播中对权重梯度执行 ReduceScatter——而且完全没有额外通信成本！

{% details 以下是 FSDP 的完整算法。 %}

<div markdown=1 class="algorithm">

**全分片数据并行（FSDP）：**

**前向传播：** 需要计算 Loss[B<sub>X</sub>]

1.  W<sub>in</sub>[D, F] = **AllGather**(W<sub>in</sub>[D<sub>X</sub>, F]) (*不在关键路径上，可在前一层计算时预取*)
2.  Tmp[B<sub>X</sub>, F] = In[B<sub>X</sub>, D] \*<sub>D</sub> W<sub>in</sub>[D, F] (*用完后即可丢弃 W<sub>in</sub>[D, F]*)
3.  W<sub>out</sub>[F, D] = **AllGather**(W<sub>out</sub>[F, D<sub>X</sub>]) (*不在关键路径上，可在前一层计算时预取*)
4.  Out[B<sub>X</sub>, D] = Tmp[B<sub>X</sub>, F] \*<sub>F</sub> W<sub>out</sub>[F, D]
5.  Loss[B<sub>X</sub>] = ...

**反向传播：** 需要计算 dW<sub>out</sub>[F, D<sub>X</sub>], dW<sub>in</sub>[D<sub>X</sub>, F]

1.  dOut[B<sub>X</sub>, D] = ...
2.  dW<sub>out</sub>[F, D] {U<sub>X</sub>} = Tmp[B<sub>X</sub>, F] \*<sub>B</sub> dOut[B<sub>X</sub>, D]
3.  dW<sub>out</sub>[F, D<sub>X</sub>] = **ReduceScatter**(dW<sub>out</sub>[F, D] {U<sub>X</sub>}) (*不在关键路径上，可异步执行*)
4.  W<sub>out</sub>[F, D] = **AllGather**(W<sub>out</sub>[F, D<sub>X</sub>]) (*可提前预取*)
5.  dTmp[B<sub>X</sub>, F] = dOut[B<sub>X</sub>, D] \*<sub>D</sub> W<sub>out</sub>[F, D] *(用完后即可丢弃 W<sub>out</sub>[F, D])*
6.  dW<sub>in</sub>[D,F] {U<sub>X</sub>} = In[B<sub>X</sub>, D] \*<sub>B</sub> dTmp[B<sub>X</sub>, F]
7.  dW<sub>in</sub>[D<sub>X</sub>, F] = **ReduceScatter**(dW<sub>in</sub>[D, F] {U<sub>X</sub>}) *(不在关键路径上，可异步执行)*
8.  W<sub>in</sub>[D, F] = **AllGather**(W<sub>in</sub>[D<sub>X</sub>, F]) (*可提前预取*)
9.  dIn[B<sub>X</sub>, D] = dTmp[B<sub>X</sub>, F] \*<sub>F</sub> W<sub>in</sub>[D, F] (*供前一层使用）（用完后即可丢弃 W<sub>in</sub>[D, F]*)

</div>

{% enddetails %}

这种策略也被称为“ZeRO 分片（ZeRO Sharding）”，源自“零冗余优化器（Zero Redundancy Optimizer）”，因为我们既不执行任何冗余计算，也不存储任何冗余状态。ZeRO-{1, 2, 3} 分别指按此方式对优化器状态、梯度和权重进行分片。由于它们具有相同的通信开销<d-footnote>严格来说，FSDP 在前向传播中增加了纯数据并行所没有的通信，但这与反向传播中的通信处于相同的计算通信比，因此不会改变整体的通信屋顶线。核心在于 ZeRO-3 将反向传播中的一次 AllReduce 拆分为一次 AllGather 和一次 ReduceScatter，总通信量保持不变。</d-footnote>，我们基本上总是可以直接采用 ZeRO-3 分片，将参数、梯度和优化器状态全部切分到一组设备上。

**为什么要这样做？** 标准数据并行包含大量重复工作：每颗 TPU 先对完整梯度执行 AllReduce，然后更新完整的优化器状态（所有 TPU 做着完全一模一样的计算），再更新完整参数（再次完全重复）。而使用 ZeRO 分片（切分梯度与优化器状态）后，无需执行 AllReduce，只需对梯度执行 ReduceScatter，每颗芯片只更新属于自己的那一份优化器状态和参数分片，然后在前向传播需要时再通过 AllGather 收集参数即可。

**我们何时会被通信卡住瓶颈？** 我们的相对 FLOPs 与通信开销之比与纯数据并行完全相同，因为反向传播中的每一次 AllReduce 都变成了 AllGather + ReduceScatter。回想一下，AllReduce 本身就是由一次 AllGather 和一次 ReduceScatter 实现的，二者各占一半成本。这里我们只对前向传播建模，因为它的算力与通信比和反向传播相同：

$$\begin{aligned}
T_\text{math} &= \frac{2 \cdot 2 \cdot B \cdot D \cdot F}{X \cdot C} \\
T_\text{comms} &= \frac{2 \cdot 2 \cdot D \cdot F}{W_\text{ici}} \\
T &\approx \max\left(\frac{4 \cdot B \cdot D \cdot F}{X \cdot C}, \frac{4 \cdot D \cdot F}{W_\text{ici}}\right) \\
T &\approx 4 \cdot D \cdot F \cdot \max\left(\frac{B}{X \cdot C}, \frac{1}{W_\text{ici}}\right)
\end{aligned}$$

因此，与纯数据并行一样，当 $$B / X > C / W_\text{ici}$$ 时我们处于计算受限状态，也就是当单设备批次大小 $B/X$ 超过“ICI 计算强度” $C/W_\text{ici}$（对 TPU v5p 而言为 `4.59e14 / 1.8e11 = 2550`）时。这对我们来说是个天大的好消息：只要我们的单设备批次大小足以让纯数据并行保持计算受限，我们就可以——完全不必担心跌入通信受限区间——直接升级到 FSDP，从而省下海量的参数与优化器状态显存！尽管我们确实在前向传播中引入了通信，但只要它与前向传播的 FLOPs 重叠执行，这部分开销就几乎可以忽略不计。

<p markdown=1 class="takeaway">**要点总结：** 在 TPU v5 上，当单设备批次大小小于 $2550 / M_X$ 时（其中 $M_X$ 为跨越的网格轴数量），FSDP 和纯数据并行都会进入带宽受限状态。</p>

举个例子，DeepSeek-V2（近期少数公开了训练批次大小的强力模型之一）使用了约 40M tokens 的批次大小。**这意味着在触及带宽上限之前，我们可以将其扩展到大约 47,000 颗芯片，即大约 5 个 TPU v5 Pod。**

再来看 LLaMA-3 70B，其总训练算力约为 `6.3e24 (15e12 * 70e9 * 6)` FLOPs。我们可以将 16M tokens 的批次拆分到大约 `16e6 / (2550 / 3) = 18,823` 颗芯片上（大约相当于 2 个 8960 芯片的 Pod），每颗芯片拥有 `4.59e14` FLOPs 算力，按 50% 的峰值算力利用率（通常称为 MFU，Model FLOPs Utilization）运行，**大约只需 17 天就能完成训练**。相当不错！但接下来让我们探索如何做得更好。

<p markdown=1 class="takeaway">**关于临界批次大小（critical batch size）的说明**：略微反直觉的是，在芯片数量固定时，总批次大小越小，我们反而越容易遭遇通信瓶颈。只要我们能不断增大批次大小，数据并行和 FSDP 就能扩展到任意多的芯片！然而在实践中，随着批次大小不断增加，由于梯度变得几乎无噪声，训练收益往往会出现边际递减，有时还会引发训练不稳定。因此，在“算力充裕区间（unlimited compute regime）”寻找最优分片方案的博弈，通常是从一个由缩放定律（scaling laws）决定的固定批次大小以及一个已知的（庞大的）芯片数量出发，然后寻找一种切分策略，让这个偏小的批次大小能够在如此多的芯片上高效运行。</p>

### 张量并行（Tensor Parallelism）

**记号表示：** $$\text{In}[B, D_Y] \cdot_D W_\text{in}[D, F_Y] \cdot_F W_\text{out}[F_Y, D] \rightarrow \text{Out}[B, D_Y]$$（这里我们使用 $$Y$$ 以便后续与 FSDP 组合）

在 FSDP 的通信中，我们在芯片间搬运的是模型权重。我们也可以反其道而行之：切分模型的前馈层维度（$F$），并在每一层内部搬运激活值——这就是所谓的“一维模型并行（1D model parallelism）”或 Megatron 分片<d-cite key="megatron"></d-cite>。这种方式能够解锁更小的单 Pod 高效批次大小。下图展示了以这种方式切分单个矩阵的示例：

{% include figure.liquid path="assets/img/model-parallelism.png" class="img-fluid" caption="<b>图：</b>基础张量并行的示例。由于我们只沿 Y 轴切分激活值（不像 FSDP 那样沿 X 轴切分），因此激活值在 X 轴上是复制的。用我们的标准记号表示为 <b>A</b>[B, D<sub>Y</sub>] * <b>B</b>[D, F<sub>Y</sub>] -> <b>C</b>[B, F<sub>Y</sub>]。因为我们只对其中一个参与运算矩阵的收缩维进行了分片，通常需要在矩阵乘法之前对激活值 <b>A</b> 执行 AllGather。" %}

如前所述，**In\[B, D<sub>Y</sub>\] \*<sub>D</sub> W<sub>in</sub>\[D, F<sub>Y</sub>\] \*<sub>F</sub> W<sub>out</sub>\[F<sub>Y</sub>, D\] \-\> Out\[B, D<sub>Y</sub>\] 意味着我们必须在第一次矩阵乘法之前收集（AllGather）激活值。当激活值小于权重时，这种做法比 ZeRO 分片更便宜。** 不过通常只有在配合一定程度的 ZeRO 分片时（从而缩小激活值收集的规模），这一条件才成立。这也是我们在实践中倾向于将 ZeRO 分片与张量并行混合使用的原因之一。

{% details 以下是张量并行的完整算法！ %}

<div markdown=1 class="algorithm">

**张量并行（Tensor Parallelism）：**

**前向传播：** 需要计算 Loss[B]

1.  In[B, D] = **AllGather**(In[B, D<sub>Y</sub>]) *(在关键路径上)*
2.  Tmp[B, F<sub>Y</sub>] = In[B, D] \*<sub>D</sub> W<sub>in</sub>[D, F<sub>Y</sub>] *(未沿收缩维分片，因此无需通信)*
3.  Out[B, D] {U<sub>Y</sub>} = Tmp[B, F<sub>Y</sub>] \*<sub>F</sub> W<sub>out</sub>[F<sub>Y</sub>, D]
4.  Out[B, D<sub>Y</sub>] = **ReduceScatter**(Out[B, D] {U<sub>Y</sub>}) *(在关键路径上)*
5.  Loss[B] = ...

**反向传播：** 需要计算 dW<sub>out</sub>[F<sub>Y</sub>, D], dW<sub>in</sub>[D, F<sub>Y</sub>]

1.  dOut[B, D<sub>Y</sub>] = ...
2.  dOut[B, D] = **AllGather**(dOut[B, D<sub>Y</sub>]) *(在关键路径上)*
3.  dW<sub>out</sub>[F<sub>Y</sub>, D] = Tmp[B, F<sub>Y</sub>] \*<sub>B</sub> dOut[B, D]
4.  dTmp[B, F<sub>Y</sub>] = dOut[B, D] \*<sub>D</sub> W<sub>out</sub>[F<sub>Y</sub>, D] *(此处可丢弃 dOut[B, D])*
5.  In[B, D] = **AllGather**(In[B, D<sub>Y</sub>]) *(可通过复用前向传播第 (1) 步的结果来跳过)*
6.  dW<sub>in</sub>[D, F<sub>Y</sub>] = In[B, D] \*<sub>B</sub> dTmp[B, F<sub>Y</sub>]
7.  dIn[B, D] {U<sub>Y</sub>} = dTmp[B, F<sub>Y</sub>] \*<sub>F</sub> W<sub>in</sub>[D, F<sub>Y</sub>] *(供前一层使用)*
8.  dIn[B, D<sub>Y</sub>] = **ReduceScatter**(dIn[B, D] {U<sub>Y</sub>}) *(在关键路径上)*

</div>

{% enddetails %}

张量并行的一个巧妙之处在于它与 Transformer 前向传播中的两个矩阵配合得天衣无缝。如果采用朴素做法，我们可能需要在每个矩阵乘法之后都做一次 AllReduce。但在这里，我们先计算 **In[B, D<sub>Y</sub>] \* W<sub>in</sub>[D, F<sub>Y</sub>] -> Tmp[B, F<sub>Y</sub>]**，紧接着计算 **Tmp[B, F<sub>Y</sub>] \* W<sub>out</sub>[F<sub>Y</sub>, D] -> Out[B, D<sub>Y</sub>]**。这意味着我们只需在最开始对 **In** 做一次 AllGather，在最后对 **Out** 做一次 ReduceScatter，而无需执行代价更高的两次 AllReduce。

**它的开销有多大？** 我们只需对前向传播建模——反向传播本质上只是这里每个操作的转置。在一维张量并行中，我们在第一次矩阵乘法前对激活值执行 AllGather，在第二次矩阵乘法后执行 ReduceScatter，每次传输每个元素占 2 字节（bf16）。让我们推导出何时会出现通信瓶颈：

$$\begin{align}
T_\text{math} & = \frac{4 \cdot B \cdot D \cdot F}{Y \cdot C} \\
T_\text{comms} & =
\frac{2 \cdot 2 \cdot (B \cdot D)}{W_\text{ici}}\\
\textnormal{T} & \approx \max \left(\frac{4 \cdot B \cdot D \cdot F}{Y \cdot C}, \frac{2 \cdot 2 \cdot (B \cdot D)}{W_\text{ici}}\right)
\end{align}$$

为了让计算时间大于通信时间，我们要求：

$$\begin{align}
\frac{4 \cdot B \cdot D \cdot F}{Y \cdot C} > \frac{2 \cdot 2 \cdot (B \cdot D)}{W_\text{ici}}
\end{align}$$

$$\begin{align}
\frac{F}{Y \cdot C} > \frac{1}{W_\text{ici}}
\end{align}$$

$$\begin{align}
F > Y \cdot \frac{C}{W_\text{ici}}
\end{align}$$

因此，举例来说，对于 TPU v5p，bf16 精度下 $C / W_{ici} = 2550$，我们最多只能做到 $Y < F / 2550$ 路的张量并行。如果我们在多条 ICI 轴上做张量并行，通信时间 $T_\text{comms}$ 会缩小为原来的 $1/M_Y$，从而得到上限 $Y < M_Y \cdot F / 2550$。

<p markdown=1 class="takeaway">**要点总结**：当 $Y > M_Y \cdot F / 2550$ 时，张量并行就会变成通信受限。对于大多数模型而言，这一上限大约在 8 路到 16 路张量并行之间。</p>

**请注意，这一结论与计算精度无关**——例如在 TPU v5p 上使用 int8 时，$$C_\text{int8} / W_{ici}$$ 会从 $$2550$$ 翻倍到 $$5100$$，但同时每个元素的通信字节数也减半了，两个因子 2 正好相互抵消。

**来看几个具体例子：**

* 在 TPU v5p 上训练 LLaMA 3-70B（其中 $$D = 8192,$$ $$F \approx 30,000$$），我们可以轻松运行 8 路张量并行，但在 16 路张量并行时就会受限于通信。8 路模型分片所需的 $F$ 下限约为 20k。

* 对于 Gemma 7B，$$F \approx 50k$$，因此在 19 路张量并行时才会触及通信瓶颈。这意味着我们大概率可以做到 16 路张量并行，同时依然保持良好的性能。

### 结合 FSDP 与张量并行

**记号表示：** $$\text{In}[B_X, D_Y] \cdot_D W_\text{in}[D_X, F_Y] \cdot_F W_\text{out}[F_Y, D_X] \rightarrow \text{Out}[B_X, D_Y]$$

FSDP 与张量并行的美妙之处在于它们可以无缝组合。通过同时沿两条网格轴切分 **W<sub>in</sub>** 和 **W<sub>out</sub>**，我们既节省了显存，又降低了单卡通信量。因为我们将 $B$ 沿 $X$ 轴切分，缩小了张量并行 AllGather 的通信量；又因为我们将 $F$ 沿 $Y$ 轴切分，缩小了 FSDP 的通信开销。这意味着将二者结合后，我们可以将每个副本（replica）的最小有效批次大小进一步压低。

{% include figure.liquid path="assets/img/mixed-fsdp-model-parallelism.png" class="img-fluid" caption="<b>图：</b>结合 FSDP 与张量并行的示意图。与其他单一策略不同，这里没有任何模型参数的冗余复制。" %}

{% details 以下是混合 FSDP + 张量并行的完整算法。虽然看起来通信操作很多，但由于我们对激活值做了批次分片、对权重做了更深度的张量分片，每一次 AllGather 和 ReduceScatter 的通信数据量都大大缩小了！ %}

<div markdown=1 class="algorithm">

**前向传播：** 需要计算 Loss[B]

1.  In[B<sub>X</sub>, D] = **AllGather**<sub>Y</sub>(In[B<sub>X</sub>, D<sub>Y</sub>]) *(在关键路径上)*
2.  W<sub>in</sub>[D, F<sub>Y</sub>] = **AllGather**<sub>X</sub>(W<sub>in</sub>[D<sub>X</sub>, F<sub>Y</sub>]) *(可提前预取)*
3.  Tmp[B<sub>X</sub>, F<sub>Y</sub>] = In[B<sub>X</sub>, D] \*<sub>D</sub> W<sub>in</sub>[D, F<sub>Y</sub>]
4.  W<sub>out</sub>[F<sub>Y</sub>, D] = **AllGather**<sub>X</sub>(W<sub>out</sub>[F<sub>Y</sub>, D<sub>X</sub>]) *(可提前预取)*
5.  Out[B<sub>X</sub>, D] {U<sub>Y</sub>} = Tmp[B<sub>X</sub>, F<sub>Y</sub>] \*<sub>F</sub> W<sub>out</sub>[F<sub>Y</sub>, D]
6.  Out[B<sub>X</sub>, D<sub>Y</sub>] = **ReduceScatter**<sub>Y</sub>(Out[B<sub>X</sub>, D] {U<sub>Y</sub>}) *(在关键路径上)*
7.  Loss[B<sub>X</sub>] = ...

**反向传播：** 需要计算 dW<sub>out</sub>[F<sub>Y</sub>, D<sub>X</sub>], dW<sub>in</sub>[D<sub>X</sub>, F<sub>Y</sub>]

1.  dOut[B<sub>X</sub>, D<sub>Y</sub>] = ...
2.  dOut[B<sub>X</sub>, D] = **AllGather**<sub>Y</sub>(dOut[B<sub>X</sub>, D<sub>Y</sub>]) *(在关键路径上)*
3.  dW<sub>out</sub>[F<sub>Y</sub>, D] {U<sub>X</sub>} = Tmp[B<sub>X</sub>, F<sub>Y</sub>] \*<sub>B</sub> dOut[B<sub>X</sub>, D]
4.  dW<sub>out</sub>[F<sub>Y</sub>, D<sub>X</sub>] = **ReduceScatter**<sub>X</sub>(dW<sub>out</sub>[F<sub>Y</sub>, D] {U<sub>X</sub>})
5.  W<sub>out</sub>[F<sub>Y</sub>, D] = **AllGather**<sub>X</sub>(W<sub>out</sub>[F<sub>Y</sub>, D<sub>X</sub>]) *(可提前预取)*
6.  dTmp[B<sub>X</sub>, F<sub>Y</sub>] = dOut[B<sub>X</sub>, D] \*<sub>D</sub> W<sub>out</sub>[F<sub>Y</sub>, D] *(此处可丢弃 dOut[B, D])*
7. In[B<sub>X</sub>, D] = **AllGather**<sub>Y</sub>(In[B<sub>X</sub>, D<sub>Y</sub>]) *(不在关键路径上 + 可与上一层的第 (2) 步共享)*
8.  dW<sub>in</sub>[D, F<sub>Y</sub>] {U<sub>X</sub>} = In[B<sub>X</sub>, D] \*<sub>B</sub> dTmp[B<sub>X</sub>, F<sub>Y</sub>]
9.  dW<sub>in</sub>[D<sub>X</sub>, F<sub>Y</sub>] = **ReduceScatter**<sub>X</sub>(dW<sub>in</sub>[D, F<sub>Y</sub>] {U<sub>X</sub>})
10. W<sub>in</sub>[D, F<sub>Y</sub>] = **AllGather**<sub>X</sub>(W<sub>in</sub>[D<sub>X</sub>, F<sub>Y</sub>]) *(可提前预取)*
11. dIn[B<sub>X</sub>, D] {U<sub>Y</sub>} = dTmp[B<sub>X</sub>, F<sub>Y</sub>] \*<sub>F</sub> W<sub>in</sub>[D, F<sub>Y</sub>] *(供前一层使用)*
12. dIn[B<sub>X</sub>, D<sub>Y</sub>] = **ReduceScatter**<sub>Y</sub>(dIn[B<sub>X</sub>, D] {U<sub>Y</sub>}) *(在关键路径上)*

</div>

{% enddetails %}

**FSDP 和 TP 的最佳配比是什么？** 一条简单却至关重要的格言是：FSDP 搬运权重，而张量并行搬运激活值。这意味着随着批次大小缩小（尤其是当我们增加数据并行度时），每个分片上的激活值变小，张量并行的开销就会随之降低。

* 张量并行执行 $$\mathbf{AllGather}_Y([B_X, D_Y])$$，其通信量随 $$X$$ 增大而减小。
* FSDP 执行 $$\mathbf{AllGather}_X([D_X, F_Y])$$，其通信量随 $$Y$$ 增大而减小。

因此，通过同时结合两者，我们可以将单副本的最小批次大小压得更低。我们可以用和前文相同的方法来求解 FSDP 与 TP 的最优配比：

令 $$X$$ 为分配给 FSDP 的芯片数，$$Y$$ 为分配给张量并行的芯片数，$$N$$ 为整个切片（slice）中的总芯片数，满足 $$N=XY$$。令 $$M_X$$ 和 $$M_Y$$ 分别为 FSDP 和 TP 所跨越的网格轴数量（二者之和应大致等于 3）。我们同样仅对前向传播建模，因为它的单位 FLOP 通信量最高。将上述算法中的通信量汇总，得到：

$$T_\text{FSDP comms}(B, X, Y) = \frac{2\cdot 2\cdot D \cdot F}{Y \cdot W_\text{ici} \cdot M_X}$$

$$T_\text{TP comms}(B, X, Y) = \frac{2 \cdot 2 \cdot B \cdot D}{X \cdot W_\text{ici} \cdot M_Y}$$

同样，总矩阵计算时间为：

$$T_\text{math} = \frac{2\cdot 2 \cdot B \cdot D \cdot F}{N \cdot C}.$$

为了简化分析，我们引入两个假设：第一，允许 $X$ 和 $Y$ 取非整数值（只要为正且满足 $XY=N$）；第二，假设 $X$ 轴和 $Y$ 轴上的通信可以完全相互重叠。在第二个假设下，总通信时间为：

$$T_\text{comms} = \max\left(T_\text{FSDP comms}, T_\text{TP comms}\right)$$

在追问系统何时处于计算受限之前，我们先来寻找能最小化总通信时间的 $X$ 和 $Y$ 最优值。由于总计算量（FLOPs）与 $X$ 和 $Y$ 的分配无关，最优配置就是单纯令通信时间最小化的配置。为此，我们将 $T_\text{comms}$ 改写为关于 $X$ 和 $N$（固定常数，即系统的总芯片数）的函数，而非 $X$ 和 $Y$：

$$T_\text{comms} (X) = \frac{4D}{W_\text{ici}} \max\left(\frac{F \cdot X}{N \cdot M_X}, \frac{B}{X \cdot M_Y}\right)$$

因为 $T_\text{FSDP comms}$ 随 $X$ 单调递增，而 $T_\text{TP comms}$ 随 $X$ 单调递减，所以二者的最大值必然在 $T_\text{FSDP comms} = T_\text{TP comms}$ 处取得最小值，即：

$$\begin{align*}
\frac{FX_{opt}}{M_X} = \frac{BN}{X_{opt} M_Y} \rightarrow \\
X_{opt} = \sqrt{\frac{B}{F} \frac{M_X}{M_Y} N}
\end{align*}$$

这个公式极其有用！它直接告诉我们，对于给定的 $B$、$F$ 和 $N$，最优的 FSDP 并行度是多少。让我们代入真实数值感受一下：取 $N = 64$（对应 4x4x4 的芯片阵列）、$B=48,000$、$F=32768$，算得 $X\approx 13.9$。因此我们会选择最接近理论最优值的 $X=16$ 和 $Y=4$。

<p markdown=1 class="takeaway">**要点总结：** 一般而言，在训练过程中，最优的 FSDP 并行度为 $$X_{opt} = \sqrt{\frac{B}{F} \frac{M_X}{M_Y} N}$$。</p>

现在回到我们对所有并行策略都在追问的核心问题：**在什么条件下我们才会处于计算受限状态？** 由于计算和通信可以重叠，处于计算受限的条件是：

$$\max\left(T_\text{FSDP comms}, T_\text{TP comms}\right) < T_\text{math}$$

令 $\alpha \equiv C / W_\text{ici}$ 表示 ICI 的算术强度（arithmetic intensity），上式可化简为：

$$\max\left(\frac{F}{Y \cdot M_X}, \frac{B}{X \cdot M_Y}\right) < \frac{B \cdot F}{N \cdot \alpha}$$

既然我们求出的 $X_{opt}$ 正好令左侧最大值中的两项相等，直接将其代入任意一项即可（注意 $Y_{opt} = N/X_{opt}$）：

$$\frac{F}{N \cdot W_\text{ici} \cdot M_X} \sqrt{\frac{B}{F} \frac{M_X}{M_Y} N} < \frac{B \cdot F}{N \cdot C}$$

进一步化简得到：

$$ \sqrt{\frac{B\cdot F}{M_X \cdot M_Y \cdot N}} < \frac{B \cdot F}{N \cdot \alpha},$$

其中左侧正比于通信时间，右侧正比于计算时间。请注意，虽然计算时间随批次大小呈线性增长（无论采用何种并行策略皆如此），但通信时间仅随批次大小的平方根增长！因此，计算时间与通信时间之比也随批次大小的平方根增长：

$$ \frac{T_\text{math}}{T_\text{comms}} = \frac{\sqrt{BF}\sqrt{M_X M_Y}}{\alpha \sqrt{N}}. $$

为了确保该比值大于 1（从而处于计算受限状态），我们要求：

$$ \frac{B}{N} > \frac{\alpha^2}{M_X M_Y F}$$

再次代入近似数值：$F=32,768$、$\alpha=2550$、$M_X M_Y=2$（对于三维网格，两条轴之和为 3，乘积必然为 $1 \times 2 = 2$）。算得 $B/N > 99$。与三维网格上的纯数据并行（或纯 FSDP，要求 $B/N > 850$ 才能计算受限）相比，这为我们赢得了大约 8 倍的优势！

<p markdown=1 class="takeaway">**要点总结：** 将张量并行与 FSDP 相结合，可将单芯片最小批次阈值 $B/N$ 降低至 $$2550^2 / 2F$$。这使我们能够高效处理低至每颗芯片仅 100 tokens 的批次大小，大约比单独使用 FSDP 小了 8 倍。</p>

下图绘制了在一个典型的 4x4x4 芯片阵列上，混合 FSDP + TP 与纯张量并行（TP）和纯数据并行（FSDP）的算力耗时/通信耗时之比。尽管纯 FSDP 在超大批次区间占据主导，但在单芯片批次大小介于约 100 到 850 之间的区间内，必须使用混合 FSDP + TP 策略才能保持计算受限。

{% include figure.liquid path="assets/img/mixed-fsdp-comms-2.png" class="img-fluid" caption="<b>图：</b>在 F=30k 的 TPU v5p 4x4x4 切片上，最优混合 FSDP/TP 策略的 FLOPs 与通信耗时之比。正如预期，纯张量并行的比值与批次大小无关；理想混合 FSDP + TP 按 $\sqrt{B}$ 增长，而纯 FSDP 按 $B$ 线性增长。但在中等批次大小区间内，只有混合 FSDP + TP 能使该比值大于 1。"%}

下面是另一个在 TPU v5p 16x16x16 切片上的例子，展示了不同分片方案下 FLOPs 耗时和通信耗时随批次大小的变化曲线。

{% include figure.liquid path="assets/img/math-comms-time.png" class="img-fluid" caption="<b>图：</b>不同并行策略下的通信耗时。黑色虚线表示矩阵乘法 FLOPs 耗时，因此任何位于该虚线上方的曲线都处于通信受限状态。可以看到，当批次大小低于 6e5 时所有策略均变为通信受限，这与我们的理论预期 4096 * 2550^2 / (2 * 8192 * 4) = 4e5 基本一致。" %}

黑色曲线代表模型 FLOPs 所花费的时间，这意味着只要某个批次大小下黑色曲线低于所有通信曲线，系统就严格处于通信受限状态。你会发现黑色曲线大约在 `4e5` 处与绿色曲线相交，与理论预测完全吻合。

下面是一张可供交互探索的动态图表，展示了不同批次大小下的总计算时间与通信时间：

<figure class="plotly-embed">
  <iframe src="{{ 'assets/plotly/training-roofline.html' | relative_url }}" title="MLP roofline for mixed FSDP/TP" loading="lazy" scrolling="no"></iframe>
  <figcaption><b>图：</b>基于前文推导的 $T_\text{FSDP comms}$、$T_\text{TP comms}$ 和 $T_\text{math}$，展示 TPU v5p 16x16x16（$D=8192$，$F=32768$）上前向传播 MLP 计算时间与通信时间随批次大小的变化。拖动滑块即可切换不同的 FSDP/TP 切分比例。阴影区域内的任意批次大小均处于通信受限状态。</figcaption>
</figure>

你会发现这与前面的分析大体一致：最佳切分配置 FSDP=512、TP=8 在批次大小超过约 4e5 时进入计算受限状态；而任何张量并行度更高的配置在所有批次大小下都始终受限于通信；张量并行度更低的配置则需要更大的批次大小才能脱离通信瓶颈。

<div class="interactive-widget" data-widget="training-parallelism"></div>

### 流水线并行（Pipelining）

你可能已经注意到，前面几节我们完全避开了流水线并行（Pipelining）。流水线并行是 GPU 分布式训练中的主流策略，但在 TPU 上相对没那么不可或缺。简而言之，流水线训练将模型的不同层切分到多个设备上，并在前向传播和反向传播期间在各个流水线阶段（pipeline stages）之间传递激活值。其算法大致如下：

1. 在 TPU 0 上初始化输入数据，同时将模型权重沿层维度分片（若将流水线与 FSDP、张量并行结合，权重形状为 $W_\text{in}[L_Z, D_X, F_Y]$）。
2. 在 TPU 0 上计算第一层，然后将得到的激活值拷贝至 TPU 1，依此类推，直到到达最后一颗 TPU。
3. 计算损失函数及其导数 $\partial L / \partial x_L$。
4. 在最后一个流水线阶段，计算梯度 $\partial L / \partial W_L$ 和 $\partial L / \partial x_{L-1}$，然后将 $\partial L / \partial x_{L-1}$ 拷贝回前一个流水线阶段，依此类推，直到回到 TPU 0。

{% details 以下是一段（可直接运行的）Python 伪代码 %}

这段伪代码可以直接在 Cloud TPU VM 上运行。尽管它既不高效也不够贴近生产环境，但能让你直观地理解数据是如何在设备间流动传播的。

```python
batch_size = 32
d_model = 128
d_ff = 4 * d_model

num_layers = len(jax.devices())

key = jax.random.PRNGKey(0)

# 假设每一层只是一次简单的矩阵乘法。
x = jax.random.normal(key, (batch_size, d_model))
weights = jax.random.normal(key, (num_layers, d_model, d_model))

def layer_fn(x, weight):
  return x @ weight

# 假设层数等于流水线阶段数：num_layers == num_pipeline_stages
intermediates = [x]
for i in range(num_layers):
  x = layer_fn(x, weights[i])
  intermediates.append(x)

  if i != num_layers - 1:
    x = jax.device_put(x, jax.devices()[i+1])

def loss_fn(batch):
  return jnp.mean(batch ** 2)  # 构造一个虚拟的损失函数

loss, dx = jax.value_and_grad(loss_fn)(x)

for i in range(num_layers - 1, -1, -1):
  _, f_vjp = jax.vjp(layer_fn, intermediates[i], weights[i])
  dx, dw = f_vjp(dx)  # 计算向量-雅可比积 dx @ J(L)(x[i], W[i])
  weights[i] = weights[i] - 0.01 * dw  # 更新权重

  if i != 0:
    dx = jax.device_put(dx, jax.devices()[i-1])
```

{% enddetails %}

**为什么流水线并行是个好主意？** 流水线并行有很多优点：它在各个流水线阶段之间的通信开销极低，这意味着即便在低带宽互连网络上，也能训练超大规模的模型。这在 GPU 集群上往往非常有用，因为 GPU 并不像 TPU 那样通过高密度的 ICI 网络实现大规模全互连。

**为什么它又很麻烦/讨厌？** 你可能已经在上面的伪代码中发现：TPU 0 几乎一直处于空闲状态！它只在整个流水线的第一步和最后一步干了活。这种芯片闲置的时间段被称为**流水线气泡（pipeline bubble）**，处理起来非常棘手。通常，我们首先会通过**微批次（microbatching）**来缓解这一问题——把一个批次拆分成多个微批次连续送入流水线，从而让 TPU 0 在整个训练步中至少有更大比例的时间保持忙碌。

第二种方法是精心重叠前向矩阵乘法 $W_i @ x_i$、反向激活梯度 $dx$ 的矩阵乘法 $W_i @ \partial L / \partial x_{i+1}$ 以及权重梯度 $dW$ 的矩阵乘法 $\partial L / \partial x_{i+1} @ x_i$。由于每一步都需要一定的 FLOPs，我们可以通过巧妙交错调度来完全隐藏气泡。下面是一张来自近期 DeepSeek-V3 论文<d-cite key="DeepSeek3"></d-cite>的示意图，展示了他们的“零气泡（bubble-free）”流水线调度方案：

{% include figure.liquid path="assets/img/deepseek-pipeline.png" class="img-fluid" caption="<b>图：</b>DeepSeek-V3 的流水线调度方案（摘自其<a href=\"https://arxiv.org/pdf/2412.19437\">最新论文</a>）。橙色表示前向矩阵乘法，绿色表示 dL/dx 矩阵乘法，蓝色表示 dL/dW 矩阵乘法。通过优先执行反向的 dL/dx 乘法，我们可以避免出现算力“空转（stranding）”的情况。" %}

由于流水线并行在 TPU 上相对没那么关键（TPU 单个 Pod 的片间互连规模已经非常庞大），我们在此不做更深入的展开，但理解流水线并行的核心瓶颈依然是一次极有价值的练习。

### 跨 Pod 扩展

单个 TPU 切片的最大规模是一个包含 8960 颗芯片（2240 台宿主机）的 TPU v5p SuperPod。当我们希望扩展到超过这一规模时，就必须跨越**数据中心网络（Data-Center Networking，DCN）**的边界。每台 TPU 宿主机都配备了一块或多块网卡（NIC，Network Interface Card），用于通过以太网将宿主机连接到其他 TPU v5p Pod。正如我们在[TPU 章节](../tpus)中所述，每台宿主机大约拥有 200Gbps（25GB/s）的全双工 DCN 带宽，折合每颗 TPU 约 6.25GB/s 的全双工（单向出站 / egress）带宽。

通常，在跨多个 Pod 扩展时，我们会在 ICI 域内部采用某种形式的模型并行或 FSDP，然后在多个 Pod 之间采用纯数据并行。令 $N$ 为我们希望扩展到的总 TPU 数量，$M$ 为每个 ICI 互连切片内的 TPU 数量。为了在 DCN 上执行 AllReduce，我们可以跨 Pod 集合执行环形归约（ring-reduction），从而在反向传播中得到：

$$T_\text{math} = \frac{2 \cdot 2 \cdot 2 \cdot BDF}{N \cdot C}$$

$$T_\text{comms} = \frac{2 \cdot 2 \cdot 2 \cdot DF}{M \cdot W_\text{dcn}}$$

通信带宽随 $M$ 线性增长——因为与 ICI 不同，随着单个 ICI 域扩大，我们拥有的宿主机和网卡（NIC）总数也在成比例增加。化简可得，当满足以下条件时 $T_\text{math} > T_\text{comms}$：

$$\frac{B}{\text{slice}} > \frac{C}{W_\text{dcn}}$$

对于 TPU v5p，$\frac{C}{W_\text{dcn}}$ 约为 `4.59e14 / 6.25e9 = 73,440`。这告诉我们，要在 DCN 上实现高效扩展，每个 ICI 域都必须满足一定的最小批次大小阈值，才能掩盖跨节点出站通信。

**这个限制在实际中影响大吗？** 让我们看一个具体例子：假设我们想在 TPU v5p 上以 BS = 2M tokens 训练 LLaMA-3 70B（其 $F\approx 30,000$）。根据前几节的推导，我们知道：

* 张量并行最多可以做到 $Y = M_Y \cdot F / 2550 \approx 11 \cdot M_Y$。
* 只要 $B / N > 2550 / M_X$，就可以使用纯 FSDP。这意味着如果以 BS=2M 并使用 3 条数据并行轴进行训练，我们最多只能用到 $\approx 2400$ 颗芯片，大约只占一个 TPU v5p Pod 的四分之一。
* 当结合 FSDP + 张量并行时，通信受限的阈值为 $B / N < 2550^2 / (2 \cdot 30000) = 108$，这使我们能够扩展到大约 18k 颗芯片！不过单个 TPU v5p Pod 的最大规模是 8k 颗芯片，因此超过这一规模就必须使用 DCN。

一句话总结：对于 BS=1M，我们在单 Pod 内就有一套漂亮的配方——大约使用 X (FSDP) = 1024 和 Y (TP) = 8；而当 BS=2M 时，我们需要借助 DCN 跨 2 个 Pod 运行。如上所述，DCN 的算术强度为 $\text{73,440}$，因此我们只需确保每个 ICI 域的批次大小大于这一数值即可。这对我们来说轻而易举：在 2 个 Pod 上，每个 Pod 的批次大小为 1M tokens（远大于 73k），单颗 TPU 的批次大小为 111 tokens，非常理想（虽然离 108 的下界略近，但理论上完全站得住脚）。

<p markdown=1 class="takeaway">**要点总结：** 只要每个 Pod 的批次大小至少达到 73k tokens，使用纯数据并行跨多个 TPU Pod 扩展就是相当直接且高效的。</p>

## TPU 上训练大语言模型的核心要点

* 提高并行度或减小批次大小，都会降低每颗芯片上的计算量，从而使系统更容易进入通信受限状态。

* 在合理的上下文长度以内（约 32k），我们可以放心地将 Transformer 近似建模为一系列 MLP 模块的堆叠，并通过每层两/三个核心矩阵乘法的分片方式来定义各种并行策略。

* 训练阶段我们主要考量 4 种并行策略，每种策略都有各自独特的带宽与算力需求（纯数据并行、FSDP、张量并行，以及混合 FSDP + 张量并行）：

| **策略（Strategy）** | **描述（Description）** |
| -------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **数据并行（Data Parallelism）** | 激活值按批次维分片，其余一切（权重、优化器状态）完整复制；反向传播期间对梯度执行 AllReduce。 |
| **全分片数据并行（FSDP）** | 激活值、权重和优化器状态均沿数据并行轴分片；权重在使用前即时 AllGather，梯度通过 ReduceScatter 同步。 |
| **张量并行（Tensor Parallelism，又称 Megatron / 模型并行）** | 激活值沿 $$d_\text{model}$$ 分片，权重沿 $$d_{ff}$$ 分片；在 W<sub>in</sub> 之前 AllGather 激活值，在 W<sub>out</sub> 之后对结果执行 ReduceScatter。 |
| **混合 FSDP + 张量并行（Mixed FSDP + Tensor Parallelism）** | 结合以上两种策略，其中 FSDP 收集的是已经过张量并行切分后的权重分片。 |

以下是每种策略的“分片公式”汇总：

$$\small
\begin{array}{cc}
\text{Strategy} & \text{Formula}\\
\hline
\text{DP} & \text{In}[B_X, D] \cdot_D W_\text{in}[D, F] \cdot_F W_\text{out}[F, D] \rightarrow \text{Out}[B_X, D] \\
\text{FSDP} & \text{In}[B_X, D] \cdot_D W_\text{in}[D_X, F] \cdot_F W_\text{out}[F, D_X] \rightarrow \text{Out}[B_X, D] \\
\text{TP} & \text{In}[B, D_Y] \cdot_D W_\text{in}[D, F_Y] \cdot_F W_\text{out}[F_Y, D] \rightarrow \text{Out}[B, D_Y] \\
\text{TP + FSDP}  & \text{In}[B_X, D_Y] \cdot_D W_\text{in}[D_X, F_Y] \cdot_F W_\text{out}[F_Y, D_X] \rightarrow \text{Out}[B_X, D_Y] \\
\hline
\end{array}$$

* 每种策略根据其单设备计算量与通信量，都有一个触及网络/通信瓶颈的临界点。下表汇总了每层的计算量与通信量（假设 $$X$$ 为 FSDP 并行度，$$Y$$ 为张量并行度）：

$$
\small
\begin{array}{ccc}
\text{Strategy} & \text{Compute per layer} & \text{Comms per layer} \\
& \text{(ignoring gating einsum)} & \text{(bytes, forward + backward pass)}\\
\hline
\text{DP} & 4BDF/X + 8BDF/X & 0 + 8DF \\
\text{FSDP} & 4BDF/X + 8BDF/X & 4DF + 8DF \\
\text{TP} & 4BDF/Y + 8BDF/Y & 4BD + 4BD \\
\text{FSDP + TP} & 4BDF/(XY) + 8BDF/(XY) & (4BD/X + 4DF/Y) + (8BD/X + 8DF/Y) \\
\hline
\end{array}$$

* 纯数据并行在实践中很少单独使用，因为模型参数及其优化器状态需要占用 10 倍于参数量的字节数。这意味着单卡很少能装下超过几十亿参数的模型。

* 当 $$\text{batch size per shard} < C / W$$（即网络的算术强度）时，数据并行和 FSDP 就会进入通信受限状态。对于 ICI 而言该值约为 2,550，对于 DCN 而言约为 71,000。通过跨越多条并行网格轴可以进一步放宽这一限制。

* 当 $$\lvert Y\rvert > F / 2550$$ 时，张量并行进入通信受限状态。**对于大多数模型而言，这大约是 8–16 路。** 该上限与批次大小无关。

* 混合 FSDP + 张量并行可以将单芯片最小批次大小压低至 $$2550^2 / 2F \approx 100$$。这是一个低得惊人的数字。

* 跨 Pod 数据并行在触及 DCN 瓶颈之前，要求每个 Pod 的最小批次大小大约达到 71,000 tokens。

* 归根结底，如果你的批次大小很大或者模型很小，事情非常简单：只需使用纯数据并行，或者 Pod 内 FSDP + 跨 DCN 数据并行即可。真正有意思且充满工程挑战的，正是处于中间地带的大规模训练场景。

## 几道练习题

本节练习我们以 LLaMA-2 13B 作为基准模型。以下是其超参数配置：

| 超参数 | 数值 |
| ---------- | ------ |
| L | 40 |
| D | 5,120 |
| F | 13824 |
| N | 40 |
| K | 40 |
| H | 128 |
| V | 32,000 |

LLaMA-2 拥有独立的词嵌入（embedding）矩阵和输出（output）矩阵，并采用门控 MLP 模块（gated MLP block）。

**问题 1：** LLaMA-2 13B 一共有多少个参数？（我知道这听起来有点傻，但请动手算一算！）*提示：正如[Transformer 数学](../transformers)一节所述，LLaMA 拥有 3 个大型 FFW 矩阵，包括两个升维投影矩阵和一个降维投影矩阵。虽然本节正文忽略了这两个“门控”矩阵乘法，但它们在本节中的分片与通信行为与 W<sub>in</sub> 完全相同。*

{% details 点击查看解答。 %}

* FFW 参数量：$$3LDF$$ = `8.5e9`
* 注意力机制参数量：$$4DNHL$$ = `4.2e9`
* 词表参数量：$$2VD$$ = `0.33e9`
* 总计：`8.5e9 + 4.2e9 + 0.33e9 = 13.0e9`，正如名称所示！

{% enddetails %}

**问题 2：** 假设我们以 BS=16M tokens 的批次大小并使用 Adam 优化器进行训练。暂时忽略并行化，模型参数、优化器状态和激活值总共占用多少显存？*假设我们用 bf16 存储参数，用 fp32 存储优化器状态，并在每一层做三次激活检查点（分别位于三个大型 FFW 矩阵乘法之后）。*

{% details 点击查看解答。 %}

模型参数（bf16）加上两份优化器状态（fp32，一阶矩和二阶矩累加器）的总显存占用为 `(2 + 4 + 4) * 13e9 ~ 130GB`。根据前文的 Transformer 结构图，前两次矩阵乘法后的激活值形状为 $BF$，最后一次矩阵乘法后的激活值形状为 $BD$，因此在 bf16 下激活值的总显存占用为 $2 \cdot L \cdot (BD + 2 * BF) = 2LB \cdot (D + 2F)$，代入 `B=16e6` 可得 `2 * 40 * 16e6 * 5,120 * (1 + 2 * 2.7) ~ 4.2e13 = 42TB`。其他所有激活值的显存占用基本可以忽略不计。

{% enddetails %}

**问题 3：** 假设我们希望在一块 TPU v5p 16x16x16 切片上，以 32k 序列长度和 3M tokens 的总批次大小进行训练。与上题相同，假设使用 bfloat16 权重和 float32 优化器状态。

1. 我们能使用纯数据并行吗？为什么？
2. 我们能在不进入通信受限的前提下使用纯 FSDP 吗？为什么？如果使用纯 FSDP，每颗设备会占用多少显存（假设仅在 3 个大型 FFW 矩阵后做梯度检查点）？
3. 我们能使用混合 FSDP + 张量并行吗？为什么？如果可以，$X$ 和 $Y$ 应该分别取多少？每颗设备将存储多少显存？仅使用屋顶线 FLOPs 估算并忽略注意力机制，在 40% MFU 下每个训练步需要耗时多久？

{% details 点击查看解答。 %}

首先，我们先列举几个基础数字。序列长度为 32k、总批次大小为 3M tokens，对应的序列批次大小（sequence batch size）为 96。一块 TPU v5p 16x16x16 切片共有 4096 颗芯片，总 HBM 容量为 `393TB`。

1. 我们不能使用纯数据并行，因为它会在每颗芯片上完整复制模型参数和优化器状态，而仅这两项就已经占用了约 130GB（见问题 2），超过了单颗芯片的 HBM 容量（96GB）。

2. 先单纯看显存占用。将问题 2 中的 BS=16M 替换为 3M，得到总激活检查点显存约为 `~7.86e12`，加上 `1.3e11` 的参数与优化器状态，总计几乎正好是 `8e12 = 8TB`。这块 TPU v5p 切片总计拥有 `393TB` HBM，因此显存完全绰绰有余（折合每颗设备仅约 `8TB / 4096 ≈ 1.95GB`）。接下来判断我们会是通信受限还是计算受限：在 4096 颗芯片、3 条网格轴全用于数据并行的情况下，保持计算受限所需的最小批次大小为 `850 * 4096 = 3.48M` tokens。这略高于我们的 3M 批次大小，因此我们实际上会进入通信受限状态——有点遗憾。所以总体答案是：**不行，我们无法仅靠纯 FSDP 而不触及通信瓶颈**。

3. 现在我们知道核心痛点在于通信受限，让我们代入混合策略的公式算一算。首先，由前文可知，采用混合 FSDP + 张量并行时，单芯片批次大小只需大于 $2550^2 / 2F = 235$ 即可（而我们当前单芯片批次大小为 `3e6 / 4096 ≈ 732 > 235`）。这意味着理论上完全可行！让我们算出两者的最优配比：

根据公式 $X_{opt} = \sqrt{(B / F) \cdot (M_X / M_Y) \cdot N}$，代入此处数值可得 `sqrt(3e6 * 2 * 4096 / 13824) = 1333`，这意味着我们大约会采用 1024 路数据并行（FSDP）和 4 路张量并行（TP）。每颗 TPU 的显存占用与第 (2) 问相同，而单步训练耗时为 `6 * 3e6 * 13e9 / (4096 * 4.6e14 * 0.4) = 300ms`。

{% enddetails %}

<h3 markdown=1 class="next-section">第 5 部分到此结束！想看如何将这些知识应用到真实的 LLaMA 模型训练中，请[点击进入第 6 部分](../applied-training)！</h3>

## 附录

### 附录 A：推导反向传播的通信开销

在前文中，我们将 Transformer 层的前向传播简化为 Out[B, D] = In[B, D] *<sub>D</sub> W<sub>in</sub>[D, F] *<sub>F</sub> W<sub>out</sub>[F, D]。那么，我们该如何推导出反向传播所需的通信操作呢？

这可以相当自然地从上一节关于单个矩阵乘法 **Y = X * A** 的求导法则推出：

$$\frac{dL}{dA} = \frac{dL}{dY}\frac{dY}{dA} = X^T \left(\frac{dL}{dY}\right)$$

$$\frac{dL}{dX} = \frac{dL}{dY}\frac{dY}{dX} = \left(\frac{dL}{dY}\right) A^T$$

应用这一法则，我们可以得到以下公式（令 Tmp[B, F] 代表 In[B, D] * W<sub>in</sub>[D, F]）：

<div markdown=1 class="algorithm">

1. dW<sub>out</sub>[F, D] = Tmp[B, F] *<sub>B</sub> dOut[B, D]
2. dTmp[B, F] = dOut[B, D] *<sub>D</sub> W<sub>out</sub>[F, D]
3. dW<sub>in</sub>[D, F] = In[B, D] *<sub>B</sub> dTmp[B, F]
4. dIn[B, D] = dTmp[B, F] *<sub>F</sub> W<sub>in</sub>[D, F]

</div>

请注意，以上四个公式纯粹是数学恒等式，尚未涉及任何分片。反向传播的任务就是计算出这四个张量。因此，为了推导出反向传播所需的通信操作，我们只需把并行策略所规定的所有参与运算张量（Tmp、dOut、W<sub>out</sub>、W<sub>in</sub>）的分片方式代入上述四个方程，然后直接套用分片矩阵乘法的通信规则，就能确定需要执行哪些集合通信。另外请注意，dOut 的分片方式与 Out 始终相同。
