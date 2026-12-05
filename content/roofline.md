---
layout: distill
title: "关于屋顶线的一切（All About Rooflines）"
# permalink: /main/
description: "在硬件上运行算法时，我们受限于三件事：计算机的数学运算速度（OPs/秒）、搬运数据的带宽（bytes/秒），以及可用于存储数据的总内存容量（bytes）。这些“屋顶线（Roofline）”约束让我们能够为任意计算的耗时给出上界与下界。"
date: 2025-02-04
future: true
htmlwidgets: true
hidden: false

section_number: 1

previous_section_url: ".."
previous_section_name: "第 0 部分：导言"

next_section_url: ../tpus
next_section_name: "第 2 部分：TPU"

bibliography: main.bib

giscus_comments: true
giscus_discussion: 3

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

  - name: 时间都去哪儿了？
  - subsections:
    - name: "屋顶线可视化"
    - name: "矩阵乘法"
    - name: "网络通信屋顶线"
  - name: 几道练习题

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

> **本章导读**：本章建立全书最核心的性能分析心智模型——**屋顶线模型（Roofline Model）**。你将学会用计算耗时 $T_\text{math}$ 与通信耗时 $T_\text{comms}$ 估算任意算子的运行时间上下界，掌握**算术强度（Arithmetic Intensity）**如何区分计算受限（compute-bound）与通信/带宽受限（communication/bandwidth-bound），并推导出两条极其实用的黄金法则：单芯片 bf16 矩阵乘法何时吃满算力（$B > 240$），以及跨芯片分片矩阵乘法何时吃满算力（取决于收缩维 $D$ 而非批次 $B$）。

## 时间都去哪儿了？

让我们从一个极其简单的问题开始：*为什么某个算法耗时 50ms，而不是 50s 或 5ms？* 模型内部究竟在做什么耗费了大量时间，我们又该如何预估它理应耗时多久？

**计算（Computation）：** 深度学习模型本质上是一大堆矩阵乘法，每一次矩阵乘法都由浮点乘法和浮点加法“操作”（FLOPs）组成。加速器的运算速度决定了这些计算需要耗时多久：

$$\begin{equation}
T_\text{math} = \frac{\text{Computation FLOPs}}{\text{Accelerator FLOPs/s}}
\end{equation}$$

例如，一颗 NVIDIA H100 大约每秒可执行 9.89e14 次 bfloat16<d-footnote>bf16 是 <a href="https://en.wikipedia.org/wiki/Bfloat16_floating-point_format">bfloat16</a> 的简称，它是机器学习中常用的一种 16 位浮点格式。</d-footnote> FLOPs/s，而一颗 TPU v6e 每秒可执行 9.1e14 次 FLOPs/s。<d-footnote>H100 和 B200 在实际使用中通常只能达到标称峰值 FLOPs 的 80%–85% 左右，而 TPU 在正常使用下可以更接近 95%。</d-footnote> 这意味着执行 1e12 次 FLOPs 在 H100 上大约需要 `1e12 / 9.89e14 = 1.01ms`，在 TPU v6e 上大约需要 `1e12 / 9.1e14 = 1.1ms`。<d-footnote>请注意，这些芯片的定价各不相同，此处的对比并未按成本进行归一化。</d-footnote>

**芯片内通信（Communication within a chip）：** *在单个加速器内部*，张量需要在加速器显存（HBM）与计算核心之间来回搬运。你会看到这条链路的带宽被称为“HBM 带宽（HBM bandwidth）”。<d-footnote>NVIDIA 也将其称为“显存带宽（memory bandwidth）”。</d-footnote> 在 H100 上，[这一带宽约为 3.35TB/s](https://www.nvidia.com/en-us/data-center/h100/)，而在 TPU v6e 上[约为 1.6TB/s](https://cloud.google.com/tpu/docs/v6e)。

**芯片间通信（Communication between chips）：** 当我们将模型分布到*多个*加速器上时，张量经常需要在芯片之间传输。硬件上通常有多种互连方式可供选择（ICI、DCN 和 PCIe），各自的带宽各不相同。

无论是芯片内通信还是芯片间通信，我们都以 bytes/s（字节/秒）来衡量带宽，并用下式估算总通信时间：

$$\begin{equation}
T_\text{comms} = \frac{\text{Communication Bytes}}{\text{Network/Memory Bandwidth Bytes/s}}
\end{equation}$$

通常情况下（但并非总是如此），单芯片内的计算可以与芯片内通信以及芯片间通信相互重叠（overlap）。这意味着**我们可以用计算时间与通信时间的最大值来给出训练和推理耗时的下界**，也可以**用二者之和给出上界**。在实践中，我们通常以最大值为优化目标，因为其代数形式更简洁，而且通过重叠通信与计算，实际性能往往能非常接近这个下界。如果我们以最大值为基准进行优化，那么下界与上界之间最多相差 2 倍，因为 $T_\text{math} + T_\text{comms} \leq 2 * \max(T_\text{math}, T_\text{comms})$。在此基础上，我们还可以通过对特定模型与目标系统进行性能剖析（profiling），进一步对“重叠区域”及额外开销建模，从而提高估算精度。

$$\begin{equation}
T_\text{lower}=\max(T_\text{math}, T_\text{comms})
\end{equation}$$

$$\begin{equation}
T_\text{upper} = T_\text{math} + T_\text{comms}
\end{equation}$$

<div class="interactive-widget" data-widget="roofline-overlap"></div>

如果我们假设通信与计算可以完美重叠，那么当 $T_\text{math} > T_\text{comms}$ 时，硬件能够达到满利用率，我们称之为“计算受限（compute-bound）”。当 $T_\text{comms} > T_\text{math}$ 时，我们往往处于“通信受限（communication-bound）”状态<d-footnote>本书通篇将“通信受限（communication-bound）”、“comms-bound”、“访存受限（memory-bound）”和“带宽受限（bandwidth-bound）”作为同义词互换使用。</d-footnote>，此时至少有一部分加速器 FLOPs/s 算力被白白浪费在等待数据搬运上。判断一个操作究竟是计算受限还是通信受限的一种方法，就是考察它的**“算术强度（arithmetic intensity）”**或**“操作强度（operational intensity）”**。

**定义：** 一个算法的算术强度等于它执行的总 FLOPs 与它所需通信的字节数（无论是芯片内还是芯片间）之比：

$$\begin{equation}
\text{Arithmetic Intensity} = \frac{\text{Computation FLOPs}}{\text{Communication Bytes}}
\end{equation}$$

算术强度衡量的是某个操作“每搬运 1 字节能做多少次浮点运算（FLOPs per byte）”。在一阶近似下，当算术强度较高时，$T_\text{math}$ 相比 $T_\text{comms}$ 更大，我们通常能够利用大部分可用算力；反之，我们则会把更多时间花在通信上，造成算力闲置。发生这种转折的临界点被称为硬件的“峰值算术强度（peak arithmetic intensity）”，即加速器峰值 FLOPs/s 与加速器带宽之比：

$$\begin{align*}
T_\text{math} > T_\text{comms} \Leftrightarrow \frac{\text{Computation FLOPs}} {\text{Accelerator FLOPs/s}} > \frac{\text{Communication Bytes}}{\text{Bandwidth Bytes/s}} & \\[0.5em]
\Leftrightarrow \frac{\text{Computation FLOPs}}{\text{Communication Bytes}} > \frac{\text{Accelerator FLOPs/s}}{\text{Bandwidth Bytes/s}} & \\[0.5em]
\Leftrightarrow \text{Intensity}(\text{Computation}) > \text{Intensity}(\text{Accelerator}) & \\
\end{align*}$$

$\text{Intensity}(\text{Accelerator})$ 这个量就是加速器能够发挥峰值 FLOPs/s 算力所需的临界算术强度。**对于 TPU v5e 的 MXU 而言，这一数值约为 240 FLOPs/byte**，因为该 TPU 每秒可执行 `1.97e14` 次 FLOPs，并从 HBM 加载 `8.2e11` 字节/秒。<d-footnote>MXU 是 TPU 上的矩阵乘法单元（Matrix Multiply Unit）。我们这里特别指明这一点，是因为 TPU 上还有诸如 VPU 等负责逐元素（elementwise）运算的其他加速单元，它们具有不同的峰值 FLOPs/s。</d-footnote> 这意味着，如果某个算法的算术强度低于 240 FLOPs/byte，它就会受限于数据加载速度，从而无法充分利用硬件算力。<d-footnote>这仅在算法从 HBM 加载权重并在 MXU 中运行时成立。正如下一章将讨论的，我们有时可以将参数存放在带宽高得多的 VMEM 中。此外，许多算法运行在 VPU 上，其性能特征也各不相同。</d-footnote> 让我们看一个这样的例子：

**<span style="color:#7ab5ff">示例（点积，dot product）</span>：** 要计算两个 bfloat16 精度向量的点积 `x • y: bf16[N], bf16[N] → bf16[1]`，我们需要从显存加载 $x$ 和 $y$（各自占用 $2 * N = 2N$ 字节），执行 $N$ 次乘法和 $N-1$ 次加法，再将 $2$ 字节的结果写回 HBM：
$$\begin{equation}
\text{Intensity}(\text{dot product}) = \frac{\text{Total FLOPs}}{\text{Total Bytes}} = \frac{N + N - 1}{2N + 2N + 2} = \frac{2N - 1}{4N + 2} \rightarrow \frac{1}{2}
\end{equation}$$

当 $N\rightarrow\infty$ 时极限为 $\frac{1}{2}$。也就是说，点积的算术强度为 $\frac{1}{2}$——换句话说，每加载 1 字节数据只做 0.5 次浮点运算。这意味着它的算术强度远低于硬件的临界强度，因而必然处于通信受限状态。<d-footnote>上面的 240 其实并不是这里的恰当参照，因为正如你在下一章将看到的，点积是在 VPU 而非 MXU 上执行的。TPU v5p 的 VPU 每核每秒大约可执行 7e12 次 FLOPs，因此其临界算术强度约为 3，这意味着点积在这里仍然相当程度上受限于通信。无论如何，由于其算术强度既低又是常数，它在绝大多数硬件上都很难达到计算受限。</d-footnote>

### 屋顶线可视化

我们可以用**屋顶线图（roofline plot）**来直观展示内存带宽与计算能力之间的权衡：纵轴（y 轴）表示算法在目标硬件上可达到的理论峰值吞吐（FLOPs/s），横轴（x 轴）表示算法的算术强度。下面是一个双对数（log-log）屋顶线示例图：

{% include figure.liquid path="assets/img/roofline-improved.png" class="img-fluid" caption="<b>图：</b>屋顶线图示例，展示了两个具有不同算术强度的算法（Algo 1 和 Algo 2）在不同带宽（BW1 和 BW2）下对应的理论峰值吞吐。在红色区域内，算法在两种带宽下均受限于带宽，浪费了一部分硬件峰值 FLOPs/s 算力；黄色区域仅在较低带宽（BW1）下受限于带宽；绿色区域则在所有带宽下均为计算受限——此时硬件已跑满峰值 FLOPs/s，进一步提高带宽或提升算术强度都不会带来收益。" %}

<div class="interactive-widget" data-widget="roofline-dual-bw"></div>

在上图中，随着算术强度增大（从左向右移动），算法性能（以 FLOPs/s 计）最初呈线性上升，直到抵达硬件的临界算术强度（以 TPU v5e 为例即 240）。任何算术强度低于该临界值的算法都会受限于带宽（BW-bound），其性能天花板由峰值内存带宽决定（红色区域）；任何位于右侧的算法都能充分利用全部 FLOPs 算力（绿色区域）。在这个例子中，Algo 1 是通信受限的，只利用了硬件总 FLOPs/s 的一小部分；Algo 2 则是计算受限的。通常来说，我们可以通过两种途径提升算法性能：一是提高其算术强度，二是增加可用内存带宽（即从 BW1 提升到 BW2）。

### 矩阵乘法

现在来看看我们很快就会最熟悉的算法：矩阵乘法（matrix multiplication，简称 matmul）。给定两个矩阵 $X$ 和 $Y$，记作 $X * Y \rightarrow Z$，其中 $X$ 的形状为 $\text{bf16}[B, D]$，$Y$ 的形状为 $\text{bf16}[D, F]$，$Z$ 的形状为 $\text{bf16}[B, F]$。为了完成这次矩阵乘法，我们需要加载 $2DF + 2BD$ 字节数据，执行 $2BDF$ 次 FLOPs，并将 $2BF$ 字节结果写回显存。<d-footnote>严格来说，我们执行的是 $BF \times (2D - 1)$ 次 FLOPs，但 $2BDF$ 已经足够接近。它来自 $BDF$ 次乘法和 $BF * (D-1)$ 次加法。第 4 部分会有更详细的讨论。</d-footnote> <d-footnote>尽管矩阵乘法的累加结果在技术上是 float32，但我们在将其写回 HBM 之前通常会向下转换为 bfloat16。</d-footnote> 因此：

$$\begin{equation}
\text{Intensity}(\text{matmul}) = \frac{2BDF}{2BD + 2DF + 2BF} = \frac{BDF}{BD + DF + BF}
\end{equation}$$

如果我们假设“批次大小（batch size）” $B$ 远小于 $D$ 和 $F$，就能得到一个非常漂亮的简化结果：

$$\begin{equation}
\frac{BDF}{BD + DF + BF} \approx \frac{BDF}{DF} = B
\end{equation}$$

$$\begin{equation}
\text{Intensity}(\text{matmul}) > \text{Intensity}(\text{TPU}) \implies B > \frac{1.97e14}{8.20e11} = 240
\end{equation}$$

对于 Transformer 中的矩阵乘法而言，这是一个非常合理的假设：通常我们的本地（单副本，per-replica）token 批次大小 $B < 1024$（*注意，单位是 token，而不是序列条数*），而 $D$ 和 $F > 8000$。因此，只要单副本<d-footnote>我们之所以强调“单副本（per-replica）”，是因为如果我们通过某种模型分片（model sharding）来增加参与该矩阵乘法的芯片数量，我们同时以相同倍数扩展了可用算力和显存带宽。因此，这一临界批次大小是针对每一份独立模型权重副本成立的。</d-footnote>批次大小大于 240 个 token，我们一般就会进入计算受限区——多么简洁的一条经验法则！

<p markdown=1 class="takeaway">**核心结论（Takeaway）：** 在大多数 TPU 上，要让一次 bfloat16 矩阵乘法达到计算受限，我们的批次大小需要大于 240（tokens）。<d-footnote>请注意，这里的批次大小<em>并非</em>通常意义下以“序列条数”计量的 batch size。事实证明，大多数屋顶线只取决于 token 总数，而不管这些 token 属于同一条序列还是不同序列。例如，如果你在 2048 张 GPU 上运行 512 条长度为 4096 token 的序列，你的全局批次大小是 `512 * 4096 = 2M` tokens，而单副本本地批次大小是 1k tokens。</d-footnote></p>

<div class="interactive-widget" data-widget="roofline-matmul"></div>

这条结论有几个值得注意的前提与例外，我们将在下面的练习题中探讨，尤其是涉及量化（quantization）的情形（例如对激活值或权重进行量化，但仍以更高精度执行 FLOPs），但它依然是一条极好记的准则。对于 GPU，这个临界值会略高一些（更接近 300），但总体结论依然成立。此外，当我们[把一个大矩阵乘法拆分成多个小矩阵乘法](https://docs.jax.dev/en/latest/pallas/tpu/matmul.html#your-first-matrix-multiplication-kernel)时，分块（tile）大小也会产生影响。<d-footnote>执行大矩阵乘法时，我们需要将其拆分为能装入高带宽片上内存（VMEM/SMEM/TMEM）的小分块（tiles）。这会导致某些数据块被多次加载，因此总加载量不再严格是 $O(N^2)$ 字节。考虑一个 $(m, k) \cdot (k, n)$ 的矩阵乘法，分块大小为 $bm$、$bk$、$bn$。记 $tm = m / bm$，依此类推。则总 FLOPs 为 $2 \cdot tm \cdot tn \cdot tk \cdot bm \cdot bn \cdot bk$，总字节数为 $2 \cdot tm \cdot tn \cdot (tk \cdot (bm \cdot bk + bk \cdot bn) + bm \cdot bn)$。忽略最后一项，可得到算术强度为 $bm \cdot bn / (bm + bn)$，这与上面的公式形式类似。</d-footnote> 我们将在[下一章](../tpus)深入讨论 TPU 与 GPU 的底层硬件细节。

### 网络通信屋顶线

到目前为止，我们讨论的所有屋顶线都是内存带宽屋顶线，*全部发生在单颗芯片内部*。但千万不要把这当成定式。事实上，本书后面我们最关心的绝大多数屋顶线都涉及芯片之间的通信：通常是权重或激活分片在多颗 TPU 上的矩阵乘法。

举一个略微简化的例子：假设我们要把两个大矩阵 $X\sim \text{bf16}[B, D]$ 和 $Y \sim \text{bf16}[D, F]$ 相乘，且它们沿 $D$ 维均匀切分在 2 颗 TPU/GPU 上。为了完成这个乘法（正如我们将在[第 3 部分](../sharding)看到的），我们可以在每颗 TPU 上各自计算一半的矩阵乘积（在 TPU 0 上计算 `Z0 = X[:, :D // 2] @ Y[:D // 2, :]`，在 TPU 1 上计算 `Z1 = X[:, D // 2:] @ Y[D // 2:, :]`），然后把得到的“部分和（partial sums）”拷贝到另一颗 TPU 并相加。假设双向每个方向的拷贝带宽为 `4.5e10` bytes/s，每颗芯片每秒可执行 `1.97e14` FLOPs/s。那么 $T_\text{math}$ 和 $T_\text{comms}$ 分别是多少？

$T_\text{math}$ 显然是单芯片时的一半，因为每颗 TPU 只承担了一半的工作量，即<d-footnote>我们这里忽略了将两个部分和相加所需的 FLOPs（即额外的一次 BF 加法），因为这几乎可以忽略不计。</d-footnote>

$$T_\text{math} = \frac{2BDF}{2 \cdot \text{Accelerator FLOPs/s}} = \frac{BDF}{1.97e14}$$

那么 $T_\text{comms}$ 呢？现在它指的是芯片之间的通信耗时！它就等于发送的总字节数除以网络带宽，即

$$T_\text{comms} = \frac{2BF}{\text{Network Bandwidth}} = \frac{2BF}{4.5e10}$$

因此，当满足 $$\text{Intensity}(\text{matmul (2-chips)}) > \text{Intensity}(\text{TPU w.r.t. inter-chip network})$$ 时，我们就会进入（相对于芯片间网络的）计算受限状态；等价地说，即 $\frac{BDF}{2BF} = \frac{D}{2} > \frac{1.97e14}{4.5e10} = 4377$，也就是 $D > 8755$。请注意，与之前不同，这里的临界阈值取决于 $D$ 而不是 $B$！试着想一想为什么会这样。这只是一个简单的例子，但我们想借此强调：这类网络屋顶线对于判断何时能把一个操作并行化到多颗 TPU 上至关重要。

<div class="interactive-widget" data-widget="roofline-network"></div>

## 几道练习题

**练习 1 [int8 矩阵乘法]：** 假设我们要以 int8 精度（每个参数 1 字节）而非 bfloat16（每个参数 2 字节）执行矩阵乘法 $X[B, D] \cdot_D Y[D, F] \rightarrow Z[B, F]$<d-footnote>在此处及全书中，我们都会使用记号 $A \cdot_D B$ 来表示该乘法是在 $D$ 维度上进行收缩（contraction）。这是一种对 einsum 记法的简化借用。</d-footnote>，因为 TPU/GPU 在更低精度下可以更快地执行矩阵乘法。

1. 需要从显存加载多少字节？需要写回显存多少字节？
2. 总共执行了多少次操作（OPs）？
3. 算术强度是多少？
4. $T_\text{math}$ 和 $T_\text{comms}$ 的屋顶线估算值分别是多少？整个操作运行时间的合理上界和下界分别是什么？

假设 HBM 带宽为 `8.2e11` bytes/s，int8 峰值算力为 `3.94e14` OPs/s（约为 bfloat16 的 2 倍）。

{% details 点击查看解答 %}

1. 因为参数以 int8 存储，每个参数占 1 字节，所以从 HBM 加载的字节数为 $$BD + DF$$，写回的字节数为 $$BF$$。
2. 操作总数与 bfloat16 相同，只不过理论上 int8 的 OPs/s 更快。因此依然是 $2BDF$ 次 OPs。
3. 算术强度为 $$2BDF / (BD + DF + BF)$$。如果我们采用与前文相同的假设，即 $$B \ll D$$ 且 $$B \ll F$$，就可以得到算术强度约为 $$2B$$，这意味着判定条件变为 $B > \text{HBM int8 arithmetic intensity} / 2$。代入给定数值，int8 的临界强度为 `3.94e14 / 8.2e11 = 480`，因此判定条件为 $B > 480 / 2 = 240$。注意，临界批次大小基本没有变化！
4. $$T_\text{math} = 2BDF / 3.94e14$$ 且 $$T_\text{comms} = (BD + DF + BF) / 8.2e11$$，因此合理的下界是 $$\max(T_\text{math}, T_\text{comms})$$，合理的上界是 $$T_\text{math} + T_\text{comms}$$。

{% enddetails %}

**练习 2 [int8 + bf16 混合精度矩阵乘法]：** 在实践中，我们经常对权重和激活值采用不同的量化策略，因此可能会把权重存储为极低精度，但保持激活值（以及实际计算）在较高精度。假设我们将权重量化为 int8，而激活值（和计算）保持为 bfloat16。在多大的批次大小下我们会进入计算受限区？假设 bfloat16 算力为 `1.97e14` FLOPs/s。

*提示：具体来说，这意味着执行 `bf16[B, D] * int8[D, F] -> bf16[B, F]`，其中 $B$ 为“批次大小”。*

{% details 点击查看解答 %}

同样假设 B 较小，我们仍然执行 2BDF 次 bfloat16 FLOPs，但权重只需要加载 DF 字节（而非 bfloat16 下的 2DF 字节）。这意味着当 $$2B > 240$$ 即 $$B > 120$$ 时，我们就进入了计算受限状态。这个阈值低了一半，说明只要对权重做 int8 量化（这相当容易实现），即便计算仍用 bfloat16 FLOPs，也能在效率上获得显著收益（当然，如果能直接用 int8 OPs 计算会更好）。

{% enddetails %}

**练习 3：** 沿用练习 2 的设定，分别针对 $F = D = 4096$ 和 $F = D = 1024$ 绘制峰值 FLOPs/s 随 $B$ 变化的屋顶线图。*请使用精确的字节加载量，不要做近似。*

{% details 点击查看解答 %}

所求图像如下：

{% include figure.liquid path="assets/img/roofline-plot-q3.png" class="img-fluid img-small" %}

注意，两个规模的模型最终都能达到硬件峰值 FLOPs/s，但更大的 D/F 会更早达到峰值；当 D=F=1024 时，临界批次大小几乎翻倍。生成该图的代码如下：

```py
import matplotlib.pyplot as plt
import numpy as np

bs = np.arange(1, 512)

def roofline(B, D, F):
  total_flops = 2*B*D*F
  flops_time = total_flops / 1.97e14
  comms_time = (2*B*D + D*F + 2*B*F) / 8.2e11
  total_time = np.maximum(flops_time, comms_time)
  return total_flops / total_time

roofline_big = roofline(bs, 4096, 4096)
roofline_small = roofline(bs, 1024, 1024)

plt.figure(figsize=(8, 4))
plt.plot(bs, roofline_big, label='F=D=4096')
plt.plot(bs, roofline_small, label='F=D=1024')
plt.legend()
plt.xlabel('batch size')
plt.ylabel('peak bfloat16 FLOPs/s on TPU v5e')
plt.grid()
```

{% enddetails %}

**练习 4：** 如果我们要执行 $\text{int8}[B, D] \cdot_D \text{int8}[B, D, F] \rightarrow \text{int8}[B, F]$，即想象批次中的每个样本都有一个各自不同的权重矩阵。这项操作的算术强度是多少？

{% details 点击查看解答 %}

让我们先统计总 FLOPs 和总通信量：

1. 总 FLOPs：计算量基本不变，因为我们在做 $$B$$ 个相互独立的 $$[D] \times [D, F]$$ 乘积，总工作量与单次 $$[B, D] \times [D, F]$$ 矩阵乘法相同（第 4 部分会进一步讨论）。因此依然是 $$2BDF$$。
2. 总通信量：这里的通信量大得多，为 $$BD + BDF + BF$$。
3. 因此，我们的算术强度实际上变成了 $$2BDF / (BD + BDF + BF)$$。由于分母由 $$BDF$$ 主导，这个比值大约恒等于 $$2$$。也就是说，它不再随批次大小增长，而基本上是个常数。这是非常糟糕的情况，意味着无论批次多大，我们几乎永远处于通信受限状态。

{% enddetails %}

**练习 5 [GPU 的显存屋顶线]：** 查阅 [NVIDIA 官方提供的 H100 SXM 规格表](https://www.nvidia.com/en-us/data-center/h100/)，计算 bfloat16 矩阵乘法在多大的批次大小下会变成计算受限。*请注意，规格表上标注的 Tensor Core FLOPs 数值是真实值的 2 倍，因为那需要开启结构化稀疏（structured sparsity）才能达到。*

{% details 点击查看解答 %}

从规格表中可以看到，标注的 bfloat16 FLOPs 数值为 `1.979e15` FLOPs/s，并附带星号注明“with sparsity（启用稀疏）”。不启用稀疏时的真实峰值是它的一半，即 `9.89e14` FLOPs/s。显存带宽为 3.35TB/s，即 `3.35e12` bytes/s。因此 $B_\text{crit}$ 为 `9.89e14 / 3.35e12 = 295`，与 TPU 相当接近。

{% enddetails %}

<h3 markdown=1 class="next-section">第 1 部分到此结束！想了解真实的 TPU 如何处理 FLOPs 与通信，请前往第 2 部分：[点击这里](../tpus)。</h3>
