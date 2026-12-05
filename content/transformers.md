---
layout: distill
title: "你必须懂的 Transformer 数学"
# permalink: /main/
description: "这里我们将快速回顾 Transformer 架构，重点聚焦如何核算其中的浮点运算量（FLOPs）、字节数及其他关键性能指标。"
date: 2025-02-04
future: true
htmlwidgets: true
hidden: false

section_number: 4

previous_section_url: "../sharding"
previous_section_name: "Part 3：分片矩阵及其乘法"

next_section_url: ../training
next_section_name: "Part 5：如何并行化训练 Transformer"

giscus_comments: true
giscus_discussion: 6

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

bibliography: main.bib

# Add a table of contents to your post.
#   - make sure that TOC names match the actual section names
#     for hyperlinks within the post to work correctly.
#   - please use this format rather than manually creating a markdown table of contents.
toc:
  - name: "计算点积与张量缩并"
  - subsections:
    - name: "前向与反向传播的 FLOPs"
  - name: "Transformer 账本核算"
  - name: "全局 FLOPs 与参数量计算"
  - name: "其他核心数学"
  - subsections:
    - name: "稀疏性与混合专家模型（MoE）"
    - name: "梯度检查点（Gradient Checkpointing）"
    - name: "键值缓存（KV Caching）"
  - name: "本节核心要点"
  - name: "课后练习题"
  - name: "附录"
  - subsections:
    - name: "附录 A：FlashAttention 是如何工作的？"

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

> **本章导读**：本章从最底层的点积与张量缩并（Tensor Contraction）出发，系统推导现代 Transformer 架构的参数量、训练与推理 FLOPs（经典的 $6ND$ 经验法则）、注意力机制在长上下文中的占比临界点（$T > 8D$），以及混合专家（MoE）、梯度检查点（Gradient Checkpointing）、KV Cache 与 FlashAttention 的核心核算公式。熟练掌握这本“Transformer 数学账本”，是后续设计分布式训练与推理并行方案的必备基本功。

## 计算点积与张量缩并

让我们先从具有如下形状的向量 $$x$$、$$y$$ 和矩阵 $$A$$、$$B$$ 开始：

$$
\def \red#1{\textcolor{red}{#1}}
\def \green#1{\textcolor{green}{#1}}
\def \blue#1{\textcolor{blue}{#1}}
\def \purple#1{\textcolor{purple}{#1}}
\def \orange#1{\textcolor{orange}{#1}}
\def \gray#1{\textcolor{gray}{#1}}

\begin{array}{cc}
\textrm{array}  & \textrm{shape} \\ \hline
x               & \textrm{[P]}   \\
y               & \textrm{[P]}   \\
A               & \textrm{[N P]} \\
B               & \textrm{[P M]} \\
\hline
\end{array}
$$

- 点积（Dot Product）$$x \cdot y$$ 需要执行 $$P$$ 次*加法*与*乘法*，总计 $$2P$$ 次浮点运算（FLOPs）。
- 矩阵-向量乘法 $$Ax$$ 需要沿矩阵 $$A$$ 的每一行执行 $$N$$ 次点积，总计 $$2NP$$ FLOPs。
- 矩阵-矩阵乘法 $$AB$$ 需要对矩阵 $$B$$ 的全部 $$M$$ 列分别执行一次矩阵-向量乘法，总计 $$2NPM$$ FLOPs。
- 更一般地，假设有两个高维数组 $$C$$ 和 $$D$$，其中某些维度是<span style="color:red">缩并维度（CONTRACTING）</span>，另一些是<span style="color:blue">批处理维度（BATCHING）</span>（例如 $$C[\blue{GH}IJ\red{KL}], D[\blue{GH}MN\red{KL}]$$），那么这次张量缩并（Contraction）的 FLOPs 代价等于 $$C$$ 和 $$D$$ 所有维度长度之积的 2 倍，其中批处理维度与缩并维度只各计算一次（例如 $$2\blue{GH}IJMN\red{KL}$$）。请注意，只有当某个维度同时出现在两个乘数中时，它才是批处理维度。（另外请注意，如果没有缩并维度、仅仅是逐元素相乘，那么就不存在这个系数 2。）<d-footnote><b>缩并维度（Contracting dimensions）</b>是指运算过程中会被求和消去的轴（它们同时出现在两个输入中，但不会出现在输出中），例如矩阵乘法中的内维。<b>批处理维度（Batching dimensions）</b>是指同时出现在两个输入中并原样保留到输出的共享轴；它们用于索引彼此独立的子问题，因此在统计 FLOPs 时不会重复相乘。用 einsum 的语言来说：同时出现在两个输入和输出中的标签是批处理维度；同时出现在两个输入但未出现在输出中的标签是缩并维度。</d-footnote>

$$
\begin{array}{ccc}
\textrm{Operation} & \textrm{FLOPs} & \textrm{Data} \\
\hline
x \cdot y  & 2P   & 2P      \\
A x        & 2NP  & NP + P  \\
AB         & 2NPM & NP + PM \\
[c_0,...,c_N] \cdot [d_0,...,d_N] &
2 \prod c_i \times \prod_{\substack{d_j \notin \blue{BATCH} \\ d_j \notin \red{CONTRACT}}} d_j
&
  \prod c_i + \prod d_j \\
\hline
\end{array}
$$

请特别留意这样一个事实：对于矩阵-矩阵乘法而言，*计算量*按立方级 $$O(N^3)$$ 增长，而数据传输量只按平方级 $$O(N^2)$$ 增长——这意味着随着矩阵乘法规模的扩大，我们反而*更容易*达到算力受限（Compute-Saturated）的上限。这一性质极为难得，也在很大程度上解释了为什么我们偏爱以矩阵乘法为主导的模型架构——它们天生就适合规模化扩展（Scaling）！

{% include figure.liquid path="assets/img/matmul-flops.gif" class="img-fluid" %}

### 前向与反向传播的 FLOPs

在训练过程中，我们并不是真的只关心某次矩阵乘法本身的结果，我们真正关心的是它的导数。事实证明，计算导数的开销大约是单次矩阵乘法本身的 3 倍。

假设 **B** 是更大神经网络中的某一个权重矩阵，**A** 是输入激活值，且满足 **C = A B**，那么根据链式法则，损失函数 **L** 对 **B** 的导数为：

$$\frac{\partial L}{\partial B} = \frac{\partial L}{\partial C}\frac{\partial C}{\partial B} = A^T \left(\frac{\partial L}{\partial C}\right)$$

计算它需要 $2NPM$ FLOPs（因为它沿着 $N$ 维度做缩并）。同样地，损失函数对 **A** 的导数为：

$$\frac{\partial L}{\partial A} = \frac{\partial L}{\partial C}\frac{\partial C}{\partial A} = \left(\frac{\partial L}{\partial C}\right) B^T$$

由于 **dL/dC** 是一个形状为 $$[N, M]$$ 的矩阵，这一步同样需要 $2NPM$ FLOPs。虽然这个量并不是对模型参数的导数，但它是计算网络前驱层导数的必需中间量（正如上面用 dL/dC 来计算 dL/dB 一样）。

将这几项加起来，我们可以看到：**在训练期间，总计需要 6NPM FLOPs**，而推理时只需要 2NPM：前向传播（Forward Pass）占 2NPM，反向传播（Backward Pass）占 4NPM。由于 PM 正是权重矩阵中的参数数量，这就是著名的 Transformer 训练算力近似公式 $$6 * \text{num parameters} * \text{num tokens}$$ 最简洁的由来：每个 token 需要 $$6 * \text{num parameters}$$ FLOPs。下面我们将给出更精确的推导。

## Transformer 账本核算

Transformer 代表着未来——好吧，至少它代表着现在。也许几年前它还只是众多架构之一，但在今天，这个架构几乎每一个细节都值得你烂熟于心。我们这里不再从头介绍 Transformer 架构，如果需要复习，可以参考[这篇图解博客](https://jalammar.github.io/illustrated-transformer/)和[原始 Transformer 论文](https://arxiv.org/abs/1706.03762)。

下面是一张标准的解码器（Decoder）Transformer 架构示意图：

{% include figure.liquid path="assets/img/transformer-diagram.png" class="img-fluid" caption="<b>图：</b>展示了标准 Transformer 单层从上到下的数据流。我们采用单字母约定来描述 Transformer 中各个张量的形状与排布，同样用红色标出缩并维度，用蓝色标出批处理维度。对于每一个运算，左上方标出输入形状，右上方标出参数形状，下方标出输出形状，例如门控 einsum 的输入形状为 BTD，权重形状为 DF。" %}

**注 1 [门控 einsum（gating einsum）]**：上图采用了一种“[门控 einsum](https://arxiv.org/abs/2002.05202)”<d-cite key="glu"></d-cite> 结构，将升维投影矩阵拆分为两个矩阵（即图中的 $W_\text{In1}$ 和 $W_\text{In2}$），并将二者的输出逐元素相乘，起到一种“门控函数”的作用。并非所有大语言模型（LLM）都采用这种设计，因此你有时也会看到只有一个 $W_\text{In}$ 矩阵、总 MLP 参数量为 2DF 而非 3DF 的版本。在那种情况下，通常会按比例放大 D 和 F，以保持总参数量与三矩阵版本一致。不过，LLaMA、DeepSeek 以及众多主流模型如今都采用了某种形式的门控 einsum。

**注 2 [多头注意力（MHA）]**：对于自注意力（Self-Attention），T 和 S 相等；而对于交叉注意力（Cross-Attention），二者可能不同。在标准多头注意力（Multi-Head Attention, MHA）中，N 与 K 相等；在[多查询注意力](https://arxiv.org/abs/1911.02150)（Multi-Query Attention, MQA）<d-cite key="mqa"></d-cite> 中，K=1；而在[分组多查询注意力](https://arxiv.org/abs/2305.13245)（Grouped MQA, GMQA / GQA）<d-cite key="gmqa"></d-cite> 中，只需保证 K 能整除 N 即可。

**注 3 [Pre-Norm 与 Post-Norm]**：上图展示的是所谓的 “Pre-Norm” 架构，即归一化层位于残差连接之前，通常写作 `x + attn(norm(x))`。如今像 LLaMA-3 这样的模型都采用这种结构。而原始 Transformer 论文使用的是 “Post-Norm” 架构，其 LayerNorm 位于残差连接之后，即 `norm(x + attn(x))`。

## 全局 FLOPs 与参数量计算

下面我们来逐项核算 Transformer **单层**的 FLOPs（这样可以省去在每个公式里反复写层数 **L**）。请注意，下面列出的训练 FLOPs 几乎总是推理（单次前向）FLOPs 的 3 倍，因此把任意一项总数除以 3 即可得到纯前向传播的开销。

### MLP 层

Transformer 的 MLP 块通常由两个输入矩阵乘法（其输出逐元素组合）以及一个输出矩阵乘法组成：

$$
\begin{array}{ccc}
\textrm{operation} & \textrm{train FLOPs} & \textrm{params} \\
\hline \\
A[B,T,\red{D}] \cdot W_{in1}[\red{D}, F] & 6BTDF & DF \\[10pt]
A[B,T,\red{D}] \cdot W_{in2}[\red{D}, F] & 6BTDF & DF \\[10pt]
\sigma\left(A_{in1}\right)[B,T, F] * A_{in2}[B,T, F] & \gray{O(BTF)} \\[10pt]
A[B,T,\red{F}] \cdot W_{out}[\red{F}, D] & 6BTDF & DF \\[10pt]
\hline \\
& \approx 18BTDF & 3DF
\end{array}
$$

### 注意力层（Attention）

考虑通用的分组查询注意力（Grouped-Query Attention, GQA），其中 **Q** 和 **KV** 的注意力头数可以不同，假设 **Q**、**K**、**V** 投影共享相同的单头维度 H，我们先来估算 **QKVO** 四个投影矩阵乘法的代价：

$$
\begin{array}{ccc}
\textrm{operation} & \textrm{train FLOPs} & \textrm{params} \\
\hline \\
A[B,T,\red{D}] \cdot W_{Q}[\red{D}, N, H] & 6BTDNH & DNH \\[10pt]
A[B,T,\red{D}] \cdot W_{K}[\red{D}, K, H] & 6BTDKH & DKH \\[10pt]
A[B,T,\red{D}] \cdot W_{V}[\red{D}, K, H] & 6BTDKH & DKH \\[10pt]
A[B,T,\red{N}, \red{H}] \cdot W_{O}[\red{N}, \red{H}, D] & 6BTDNH & DNH \\[10pt]
\hline \\ & 12BTD(N+K)H & 2D(N+K)H
\end{array}
$$

点积注意力（Dot-Product Attention）运算则稍微微妙一些：它本质上是在 $$B$$、$$K$$ 两个批处理维度上并行执行一次 $$TH \cdot HS$$ 矩阵乘法、一次 Softmax，再执行一次同样沿 $$B$$、$$K$$ 批处理的 $$TS \cdot SH$$ 矩阵乘法。我们用蓝色标出批处理维度：

$$
\begin{array}{cc}
\textrm{operation} & \textrm{train FLOPs} \\
\hline \\[3pt]
Q[\blue{B}, T, \blue{K}, G, \red{H}] \cdot K[\blue{B}, S, \blue{K}, \red{H}]
& 6BTSKGH = 6BTSNH  \\[3pt]
\textrm{softmax}_S \;\; L[B, T, S, K, G] & \gray{O(BTSKG) = O(BTSN)} \\[3pt]
S[\blue{B}, T, \red{S}, \blue{K}, G] \cdot V[\blue{B}, \red{S}, \blue{K}, H]
& 6BTSKGH = 6BTSNH \\[3pt]
\hline \\
& \approx 12BTSNH = 12BT^2NH \\
\end{array}
$$

**注 [因果掩码（Causal Masking）]**：现代大多数 Transformer 使用的是因果掩码，而非全双向注意力（Full Bidirectional Attention）。在这种情况下，点积注意力运算中的有效 FLOPs 会减半。不过在工程实践中，必须借助专门的注意力内核（Attention Kernel）而非朴素的 einsum，才能真正兑现这减半的计算量收益。

### 其他运算

Transformer 中还包含若干其他运算。层归一化（LayerNorm）的计算开销相对微不足道，在一阶估算中可以忽略不计（注意每层通常有两个 LayerNorm，一个在注意力之前，一个在 MLP 之前）。此外还有模型末端体量庞大（但全模型只有一次、并非逐层重复）的反嵌入（Unembedding）矩阵乘法：

$$
\begin{array}{ccc}
\textsf{operation} & \textsf{train FLOPs} & \textsf{params} \\
\hline \\
2 \times \textrm{layernorm}_D \;\; A[B,T,\red{D}] & \gray{O\left(BTD\right)} & \gray{2D} \\[10pt]
A[B,T,\red{D}] \cdot W_{unembed}[\red{D}, V] & 6BTDV & DV \\
\end{array}
$$

### Transformer FLOPs 的通用经验法则

如果我们忽略点积注意力的计算量（在较短上下文训练中这是合理的近似），那么全模型所有层的总 FLOPs 为：

$$
\begin{align*}
(18BTDF + 12BTD(N+K)H)L = 6 *BT * (3DF + 2D(N+K)H)L \\ = 6 * \textrm{num tokens} * \textrm{parameter count}
\end{align*}
$$

由此我们便得到了估算稠密（Dense）Transformer FLOPs 的著名经验法则（忽略点积注意力 FLOPs）。（反嵌入层本质上也是普通矩阵乘法，其 FLOPs 为 $6BTDV$，参数量为 $DV$，同样完全服从这一经验法则。）

### 注意力开销随上下文长度的变化占比

现在我们把点积注意力也纳入考量。按照常见配置假设 $$F=4D$$、$$D=NH$$ 且 $$N=K$$，则点积注意力的 FLOPs 与所有矩阵乘法 FLOPs（含注意力投影层）的比值为：

$$\small{\frac{\textrm{attention FLOPs}}{\textrm{matmul FLOPs}} = \frac{12BT^2NH}{18BTDF + 24BTDNH} = \frac{12BT^2D}{4*18 BTD^2 + 24 BTD^2} = \frac{12BT^2D}{96 BTD^2} = \frac{T}{8D}}$$

结论非常直白：**在训练期间，只有当上下文长度满足 T > 8D 时，点积注意力的 FLOPs 才会真正占据主导地位。** 对于 D ≈ 8k 的模型，这一临界点大约在 ~64K tokens。这也很符合直觉——随着 MLP 宽度增大，点积注意力在总计算量中的占比反而下降。因此对于超大模型而言，注意力的二次方复杂度实际上并没有人们常说的那样阻碍长上下文训练；但对于较小规模的模型，例如 D=4608 的 Gemma-27B，在序列长度达到约 37k 时注意力就会反超成为计算瓶颈。<d-footnote>请注意，一些现代开源模型引入了局部注意力（Local Attention）或其他优化手段，降低了注意力开销，从而改变了这一屋顶线比例。</d-footnote> 此外，FlashAttention 也能显著缓解长上下文的开销，我们将在[附录 A](#appendix-a-how-does-flash-attention-work)中简要探讨其原理。

## 其他核心数学

### 稀疏性与混合专家模型（MoE）

如果不简要讨论一下混合专家模型（Mixture of Experts, MoE）<d-cite key="moe"></d-cite>，本章就难免有所缺憾。MoE 将标准 Transformer 中的单个稠密 MLP 块替换为一整组相互独立的 MLP（专家），并支持对 token 进行动态路由。在一阶近似下，**一个 MoE 模型就相当于每层拥有 E 个 MLP 块（而非仅 1 个）的普通稠密模型**。每个 token 只会激活其中的 $k$ 个专家，且通常满足 $k \ll E$。比值 $E / k$ 被称为稀疏度（Sparsity），通常在 8 到 64 之间（例如 [DeepSeek-V3](https://arxiv.org/pdf/2412.19437) 等效于 $k=8$、$E=256$）。与稠密版本相比，这使总参数量扩大了 $O(E)$ 倍，而每个 token 实际激活的参数量仅乘以 $k$。

{% include figure.liquid path="assets/img/moe.png" class="img-fluid img-small" caption="<b>图：</b>包含 $n$ 个专家的 MoE 层示例。门控路由器将每个 token 分发给其中的 $k$ 个专家，再将这 $k$ 个 MLP 的输出加权求和。总参数量是单个专家的 $n$ 倍，但每个 token 仅使用其中的 $k$ 个专家。<a href=\"https://deepgram.com/learn/mixture-of-experts-ml-model-guide\">图片来源</a>。" %}

与稠密模型相比，MoE 引入了新的通信操作，主要是两次 `AllToAll`（一次在 MoE 块之前，一次在其之后），分别用于将 token 路由至目标专家所在设备，以及将计算结果送回原设备。<d-footnote>严格来说，只有当我们沿着与专家并行相同的网格轴进行数据分片或序列分片时，才会触发这种通信。</d-footnote> 不过正如我们在上一章看到的，沿单条双向环形轴执行一次 `AllToAll` 的通信开销，只有同等数据量 `AllGather` 的 1/4。

### 梯度检查点（Gradient Checkpointing）

反向传播（Backpropagation）本质上是一种用显存换算力的算法。为了避免反向传播消耗 $$O(n_\text{layers}^2)$$ 的 FLOPs，**它转而消耗 $$O(n_\text{layers})$$ 的显存**，保存前向传播过程中产生的所有中间激活值。虽然这比二次方计算量划算得多，但在显存上依然极其昂贵：对于一个批次总 token 数为 $$B * T=4M$$（400 万 tokens）、L=64 层、D=8192 维的模型，如果为了彻底避免反向传播中的任何重计算而保存所有中间激活，在 bfloat16 精度下大约需要保存 $$2 * 20 * B * T * D * L = 84TB$$ 的激活值！这里的系数 20 大致来自于清点前面 Transformer 架构图中的每一个中间节点，例如：

$$f(x) = \exp(g(x))$$

$$\frac{df}{dx} = \exp(g(x)) \cdot \frac{dg}{dx}$$

为了避免重算，前向传播时就需要把 $$g(x)$$ 和 $$\exp(g(x))$$ 都存下来。为了避免占用如此惊人的显存，我们可以选择只保存一部分中间激活值（其余的在反向传播时重新计算，称为重物化 / Rematerialization）。以下是工程中常用的几种策略：

* **块级重计算（Block remat）**：只保存每一层的输入激活值。这是我们使用的最激进策略，每层只保存 1 个检查点，在上述例子中只需保存 4.2TB 显存。代价是在反向传播时几乎必须把整套前向传播的 FLOPs 再算一遍，从而使总 FLOPs 从 $$6 \cdot \text{num params} \cdot \text{num tokens}$$ 增加到大约 $$8 \cdot \text{num params} \cdot \text{num tokens}$$。
* **仅保存大矩阵乘法输出（Big matmuls only）**：另一种简洁策略是只保存大矩阵乘法的输出结果。这样可以在反向传播中避免重算任何大矩阵乘法，只需重算激活函数以及注意力中的部分运算。这能把上文每层约 20 份的激活值缩减到接近每层 7 份。

这远非全部策略。在 JAX 中，这些策略通常通过 `jax.remat` / `jax.checkpoint` 来精细控制（更多细节可参阅[官方文档](https://jax.readthedocs.io/en/latest/_autosummary/jax.checkpoint.html)）。

### 键值缓存（KV Caching）

正如我们将在[第 7 章](../inference)中看到的，LLM 推理包含两个关键阶段：**预填充（Prefill）**与**生成（Generation / Decode）**。

* **预填充（Prefill）**负责一次性处理长提示词（Prompt），并将其注意力层的中间激活——具体来说就是注意力块中投影得到的 Key 与 Value——保存进键值缓存（Key-Value Cache, KV Cache），以供后续生成阶段复用。
* **生成（Generation）**则将多个请求的 KV Cache 组成一个批次，逐个为它们采样输出新的 token。

因此，每条序列的 KV Cache 本质上是一个形状为 $[2, S, L, K, H]$ 的数组，其中系数 2 分别对应 Key 和 Value。它的体积相当可观！在 int8 精度下，单条 KV Cache 的总字节数为 $2SLKH$。对于一个中等规模的模型（上下文长度 8k、64 层、$KH = NH = D = 8192$），仅单条序列的 KV Cache 就高达 $2 \cdot 8192 \cdot 64 \cdot 8192 = 8\text{GiB}$！这也让你一眼就能明白，为什么现代模型极力推崇让 $K \ll N$ 的分组多查询注意力（GMQA / GQA）。

<div class="interactive-widget" data-widget="transformer-math"></div>

## 本节核心要点

* Transformer 的总参数量与 FLOPs 其实非常容易核算。假设采用标准 MHA（批次大小 B、词表大小 V、序列长度 T、模型维度 D=d<sub>model</sub>、前馈层维度 F=d<sub>ff</sub>），核心公式汇总如下：


<!-- $$
\begin{array}{ccc}
\textrm{Component} & \textrm{Params per layer} & \textrm{Training FLOPs per layer} \\
\hline \\
\textbf{MLP} & 3DF & 18BTDF \\[10pt]
\textbf{Attention} & 4DNH & 24BTDNH + 12BT^2NH \\[10pt]
\textbf{Other} & D & BTD \\[10pt]
\textbf{Vocab} & DB \text{ (total, not per-layer)} & 12BTDV \\[10pt]
\end{array}
$$ -->


| 组件（Component） | 单层参数量（Params per layer） | 单层训练 FLOPs（Training FLOPs per layer） |
| :------------ | :------------------------ | :---------------------------- |
| **MLP**       | 3DF                       | 18BTDF                        |
| **Attention** | 4DNH                      | 24BTDNH \+ 12BT<sup>2</sup>NH |
| **其他（Other）** | 2D                        | BTD                           |
| **词表（Vocab）** | DV（全模型总计，非逐层） | 12BTDV                        |

* MLP 块的参数量在整个模型参数中占主导地位；并且只要序列长度满足 $T < 8D$，MLP 块在总 FLOPs 预算中也同样占据主导地位。
* 在常规上下文长度下，训练阶段的总 FLOPs 可以非常准确地用 $$6 \cdot \text{num_params} \cdot \text{num_tokens}$$ 来近似。
* 在推理阶段，单条请求的 KV Cache 大小（按元素计）大约为 $$2 \cdot S \cdot L \cdot K \cdot H$$（其中 K 为 KV 注意力头数），不过通过架构改进（如 GQA/MQA、MLA 等）往往可以大幅压缩这一体积。

## 课后练习题

**问题 1**：一个配置为 $D=4096$、$F=4 \cdot D$、$V=32,000$、$L=64$ 的模型共有多少参数？其中注意力参数占比多少？每个 token 的 KV Cache 占用多大空间？*假设满足 $N\cdot H=D$，采用标准多头注意力（MHA）且 KV 以 int8 存储。*

{% details 点击查看解答 %}

1. 总参数量大约为 $$L \cdot (3DF + 4DNH + 2D) + 2DV$$（计入每层的两个 LayerNorm，以及输入 Embedding 与输出 Unembedding 两个词表矩阵）。代入数值得到：$$64 \cdot (3 \cdot 4e3 \cdot 16e3 + 4 \cdot 4e3 \cdot 4e3 + 2 \cdot 4e3) + 2 \cdot 4e3 \cdot 32e3 = 16e9$$，即约 16B 参数。
2. 一般情况下，注意力参数占总参数的比例约为 $$4DNH / (4DNH + 3DF) = 4D^2 / (4D^2 + 12D^2) = 1/4$$。这意味着大约有 1/4 的参数分布在注意力层中。
3. 每个 token 在 int8 下的 KV Cache 体积为 $$2 \cdot L \cdot N \cdot H = 2 \cdot 64 \cdot 4096$$ 字节，即 `512 KiB / token`。

{% enddetails %}

**问题 2**：在网格 `{'X': 4, 'Y': 8, 'Z': 4}` 上执行分片矩阵乘法 A[B<sub>X</sub>, D<sub>Y</sub>] \*<sub>D</sub> W[D<sub>Y</sub>, F]，全集群总共需要执行多少 FLOPs？每颗 TPU 芯片上执行了多少 FLOPs？

{% details 点击查看解答 %}

该运算的“理论”总 FLOPs 为 $$2 \cdot B \cdot D \cdot F$$。然而，由于该计算没有沿着 Z 轴分片（而是在 Z 轴上被复制了 Z 份），整个集群实际上做了 Z 倍的重复计算，因此全集群总 FLOPs 为 $$2 \cdot B \cdot D \cdot F \cdot Z$$。由于计算沿 X 和 Y 轴均匀分片，每颗设备分摊的 FLOPs 大约为 $$2 \cdot B \cdot D \cdot F / (X \cdot  Y)$$。

{% enddetails %}

**问题 3**：执行张量缩并 $A[I,J,K,L] * B[I,J,M,N,O] \rightarrow C[K,L,M,N,O]$ 需要多少 FLOPs？

{% details 点击查看解答 %}

按照上文规则，I 和 J 是缩并维度，K、L、M、N、O 是非缩并维度，且不存在批处理维度，因此总 FLOPs 就是所有轴长度之积的 2 倍：$$2 \cdot I \cdot J \cdot K \cdot L \cdot M \cdot N \cdot O$$。如果存在共享的批处理轴，则该轴只需乘一次。

{% enddetails %}

**问题 4**：分组多查询注意力（GMQA，忽略 Q/K/V/O 投影层）的算术强度（Arithmetic Intensity）是多少？*请给出关于 Q 序列长度 T、KV 序列长度 S 以及多查询分组因子 G 的函数表达式。* 在什么上下文长度下注意力会进入算力受限（FLOPs-bound）区？给定 TPU 的 HBM 带宽，分析随着上下文长度增长，注意力相对 FFW（MLP）块的有效相对开销如何变化。*提示：假设使用高效的注意力实现，不产生任何多余的 HBM 读写；分别考虑 T = S 和 T << S 两种极限情形。*

{% details 点击查看解答 %}

自注意力需要从 HBM 加载 $$Q$$、$$K$$ 和 $$V$$ 激活值，计算 $$\text{softmax}(Q \cdot K) \cdot V$$，再将结果写回 HBM。实际中这会通过 FlashAttention 完成，因此核算会有一些细节差异，但基本而言在 bf16 精度下，自注意力执行以下操作：

$$\text{Q[B,T,N,H]} \rightarrow_\text{reshape} \text{Q[B, T, K, G, H]} \cdot \text{K[B, S, K, H]} \rightarrow \text{O[B, T, S, K, G]}$$

$$U=\text{softmax}_S(\text{O[B, T, S, K, G]})$$

$$\text{U[B, T, S, K, G]} \cdot \text{V[B, S, K, H]} \rightarrow \text{X[B, T, K, G, H]}$$

因此总访存字节数为 $$2 * \text{sizeof}(Q) + 2 * \text{sizeof(K or V)} = 4BTNH + 4BSKH = 4BHK * (TG + S)$$（这里计入了读 Q 写 X 以及读 K 读 V，每个 bf16 元素占 2 字节），总 FLOPs 为 $$4BTSNH + O(BTSN)$$，由此可得算术强度为 $$4BTSKGH / (4BHK * (TG + S))$$。

具体来看：在预填充（Prefill）阶段，$$S=T$$，因此算术强度为 $$4BT^2KGH / 4BHKT \cdot (G+1) = TG/(G + 1) = O(T)$$；在生成（Generation）阶段，$$T=1$$，因此算术强度为 $$4BSKGH / (4BHK \cdot (G + S)) = SG / (G + S) \rightarrow G$$（当 $$S$$ 很大时趋近于 $G$）。取决于对题目假设的理解，在无序列分片的预填充或训练阶段，大约在 S=240 左右自注意力就会进入算力受限区；而在生成阶段，由于 $$G$$ 通常很小，自注意力永远无法达到算力受限。尽管如此，我们也能清楚地看到，增大分组因子 $$G$$ 会让生成阶段的注意力更接近算力受限。

{% enddetails %}

**问题 5**：在什么序列长度下，点积自注意力的 FLOPs 恰好等于 QKVO 四个投影矩阵的 FLOPs？

{% details 点击查看解答 %}

这纯粹是求解方程 $$24BTDNH = 12BT^2NH$$。两边化简后得到 $$2D = T$$，例如当 $$D=4096$$ 时，临界序列长度为 $$8192$$。这告诉我们，在绝大多数常规上下文长度下，线性投影矩阵乘法的 FLOPs 仍然大于点积注意力本身。

{% enddetails %}

**问题 6**：假设我们在前向传播中仅保存 Transformer 单层中 7 个主矩阵乘法（Q、K、V、O 以及 3 个 FFW/MLP 矩阵）的输出。那么在反向传播时，需要“重物化（Rematerialize）”多少额外的 FLOPs？

{% details 点击查看解答 %}

如果仅保存这 7 个矩阵乘法的输出（Q、K、V、O、W₁、W₂、W₃），那么在反向传播中，为了求得 $\frac{\partial L}{\partial W_\text{O}}$，必须重新计算注意力中的两次矩阵乘法：

$$QK^{\top} \quad\text{and}\quad \operatorname{softmax}(QK^{\top})V$$

它们各自都是沿 $B$ 条序列和 $N$ 个注意力头批处理的 $T \times T$（与 $H$ 维相关）矩阵乘法，因此额外增加的重计算 FLOPs 为：

$$4 \; B \, T^{2} \, N \, H.$$

其余需要重算的逐元素/归一化操作代价为：
1. 计算 $\frac{\partial L}{\partial W_\text{In1}}$ 和 $\frac{\partial L}{\partial W_\text{In2}}$ 所需的 $O(BTD)$（例如 LayerNorm）。
2. 计算 $\frac{\partial L}{\partial W_\text{Out}}$ 所需的 $O(BTF)$（例如门控激活函数）。

{% enddetails %}

**问题 7**：DeepSeek-V3 报告称其在 14.8T tokens 上消耗了 279 万（2.79M）H800 GPU 小时进行训练（[论文来源](https://arxiv.org/pdf/2412.19437v1)）。已知其每 token 激活参数量为 37B，请大致估算他们实现了多高的硬件算力利用率（MFU）？*提示：注意他们使用的是不含结构化稀疏的 FP8 算力。*

{% details 点击查看解答 %}

查阅 [H800 规格表](https://lenovopress.lenovo.com/lp1814.pdf) 可知，启用结构化稀疏时的 FP8 峰值算力为 3,026 TFLOPs/s，因此不带稀疏的稠密 FP8 算力通常为其一半，即 `1.513e15` FLOPs/s。2.79M H800 小时对应的理论总算力供给为 `2.79e6 * 1.513e15 * 60 * 60 = 1.52e25` FLOPs。已知激活参数量为 37B，本次训练实际消耗的有效模型计算量约为 `6 * 37e9 * 14.8e12 = 3.3e24` FLOPs。由此可得，其硬件算力利用率约为 `3.3e24 / 1.52e25 = 21.7%`。

{% enddetails %}

**问题 8**：混合专家（MoE）模型包含 $E$ 份标准稠密 MLP 块的副本，每个 token 会激活其中的 $k$ 个专家。在 TPU v5e 上，如果权重以 int8 存储，需要多大的 token 批次大小（Batch Size）才能让 MoE 层进入算力受限（Compute-Bound）区？对于拥有 256 个（路由）专家且 $k=8$ 的 DeepSeek-V3，这个数字是多少？

{% details 点击查看解答 %}

因为我们有 $E$ 份专家权重，在 int8 精度下，每个权重矩阵需要从 HBM 加载 $E \cdot D \cdot F$ 字节。而由于每个 token 只激活 $k$ 个专家，每个权重矩阵执行的计算量为 $2\cdot k \cdot B \cdot D \cdot F$ FLOPs。在 int8 权重配合 bfloat16 算力的情况下，要达到算力受限，必须使算术强度（每加载一字节对应的 FLOPs）超过 TPU v5e 约 240 FLOPs/byte 的硬件拐点，即要求 $(2\cdot k \cdot BDF) / EDF > 240$，化简得 $k \cdot B / E > 120$。

因此，我们需要 $B > 120 \cdot E / k$ 才能进入算力受限区。代入 DeepSeek-V3 的参数，可得 $B > 120 \cdot 256 / 8 = 3840$。在推理生成阶段，这是一个相当惊人的大 Batch Size。

{% enddetails %}

<h3 class="next-section">Part 4 到此结束！想要阅读 Part 5（如何扩展 Transformer 训练），请<a href="../training">点击这里</a>！</h3>

## 附录

### 附录 A：FlashAttention 是如何工作的？ {#appendix-a-how-does-flash-attention-work}

人们反对将 Transformer 扩展到超长上下文的传统理由，是注意力的 FLOPs 和显存占用都会随上下文长度呈二次方增长。尽管注意力的 $QK^T$ 乘积确实具有形状 $[B, T, S, N]$（其中 B 为批次大小，T 和 S 分别为 Q 和 K 的序列维度，N 为注意力头数），但这一论断其实存在两个重要的前提与修正：

1. 正如我们前面指出的，即便计算量是二次方的，注意力 FLOPs 也只有在 $$T > 8 \cdot D$$ 时才占据主导；而且在训练过程中，单层注意力矩阵所占用的显存与驻留在 HBM 中的庞大模型权重和激活检查点相比其实并不算大（尤其是在分片之后）。
2. 我们根本不需要在显存中物化（Materialize）完整的注意力矩阵就能算出精确的注意力输出！通过分块维护局部和与局部最大值，我们在任意时刻都只需要在片上内存中保留数组的一小块。尽管总 FLOPs 仍然是二次方的，但显存容量与带宽压力却被大幅削减。

第二点洞察最早由 [Rabe 等人（2021）](https://arxiv.org/abs/2112.05682) 提出，随后在 [FlashAttention 论文](https://arxiv.org/abs/2205.14135)（Dao 等人，2022）中发扬光大。其核心思想是沿着 K/V 的序列维度分块（Chunk）计算注意力：对每一块计算局部 Softmax 及若干辅助统计量，然后传递给下一块，与下一块的局部结果合并。具体而言，我们在迭代中维护三个量：

1. **M**：沿序列维度不断更新的 $$q \cdot k$$ 滑动最大值（Running Max）
2. **O**：沿序列维度不断更新的完整注意力 Softmax 输出
3. **L**：滑动归一化分母 $$\sum_i \exp(q \cdot k_i - \text{running max})$$

借助这三个量，我们只需常量级的片上显存，就能在每个分块上递推更新新的最大值、新的分母和以及新的输出。下面给出一个直观的推导草图——标准注意力本质上是如下运算：

$$\text{Attn}(Q, K, V) = \sum_i \frac{\exp(Q \cdot K_i - \max_j Q \cdot K_j) V_i}{\sum_l \exp(Q \cdot K_l - \max_j Q \cdot K_j)}$$

减去最大值是为了数值稳定性，且不会改变最终结果，因为 $$\sum_i \exp(a_i + b) = \exp(b) \sum \exp(a)$$。先只看上面的分母：假设我们有两段连续的 Key 向量分块 $$K^1$$ 和 $$K^2$$，并分别算出了它们各自的局部 Softmax 分母和 $$L^1$$ 与 $$L^2$$：

$$L^1 = \sum_i \exp(Q \cdot K_i^1 - \max_j Q \cdot K_j^1)$$

$$L^2 = \sum_i \exp(Q \cdot K_i^2 - \max_j Q \cdot K_j^2)$$

那么只需利用下面这个公式，就能将两块精确合并为完整的 Softmax 分母和：

$$L^\text{combined} = \exp(M^1 - \max(M^1, M^2)) \cdot L^1 + \exp(M^2 - \max(M^1, M^2)) \cdot L^2$$

其中：

$$M^1 = \max_j Q \cdot K_j^1 \text{ and } M^2 = \max_j Q \cdot K_j^2$$

同样的重缩放合并技巧也完全适用于完整的 Softmax 分子（即输出 $O$），从而使我们能够以流式方式累加任意长度序列的 Softmax 结果。以下是 FlashAttention 原论文中的完整算法流程：

{% include figure.liquid path="assets/img/flash-algo.png" class="img-fluid" %}

从硬件视角来看，这使得我们可以把一小块 Q 常驻在 VMEM（也就是上面算法中所谓的片上 SRAM）里，在每次迭代中只需从 HBM 流式加载对应的 KV 分块，从而显著提升了算术强度。同时，滑动统计量也可以全程保留在 VMEM 中，彻底避免了把巨大的 $T \times S$ 注意力矩阵写回 HBM。

最后还有一点非常精妙、值得重点强调的数学性质——正是它使得 FlashAttention 的反向传播（VJP，向量-雅可比积）在训练中变得高效可行。定义中间 Softmax 概率矩阵：

$$S_{ij} = \frac{e^{\tau q_i \cdot k_j}}{\sum_l e^{\tau q_i \cdot k_l}}$$

在注意力的反向传播中，我们通过反向传入的梯度 *dO* 和前向张量 *V* 算得 *dS*：

$$dS_{ij} = dO_{id} \cdot_d V_{jd} = \sum_d dO_{id} V_{jd}$$

随后在将梯度继续反向传播回 Q 和 K 时，根据 Softmax 的求导法则有：

$$d(q_i \cdot k_j) = (dS_{ij} - S_{ij} \cdot_j dS_{ij}) S_{ij}$$

表面上看，$S_{ij} \cdot_j dS_{ij}$ 需要沿着庞大的 Key **序列长度**维度 $j$ 做全局求和，似乎破坏了分块局部性。但我们可以利用下面这个恒等式，巧妙地把沿 Key **序列长度**维度的缩并，替换为沿特征**深度**维度 $d$ 的纯局部缩并：

$$\begin{align*}
S_{ij} \cdot_j dS_{ij} &= \sum_j \frac{e^{\tau q_i \cdot k_j}}{\sum_k e^{\tau q_i \cdot k_k}} \sum_d dO_{id} V_{jd} \\
&= \sum_d dO_{id} \sum_j \frac{e^{\tau q_i \cdot k_j}}{\sum_k e^{\tau q_i \cdot k_k}} V_{jd} \\
&= \sum_d dO_{id} O_{id} \\
&= dO_{id} \cdot_d O_{id}
\end{align*}$$

这一替换堪称点睛之笔：它让我们能够以序列分块*局部化*的方式实现反向传播（VJP），进而也催生了诸如环形注意力（Ring Attention）等一系列更加巧妙的分布式分片方案。
