---
layout: distill
title: "分片矩阵及其乘法（Sharded Matrices and How to Multiply Them）"
# permalink: /main/
description: "当我们训练大规模机器学习模型时，必须将参数或输入切分（即“分片”，shard）到大量加速器上。由于大语言模型（LLM）的核心几乎全部由矩阵乘法构成，理解分布式扩展本质上就归结为：理解矩阵在跨设备切分后应当如何相乘。本章基于 TPU 通信原语的开销，建立一套简洁的分片矩阵乘法理论。"
date: 2025-02-04
future: true
htmlwidgets: true
hidden: false

section_number: 3

previous_section_url: "../tpus"
previous_section_name: "第 2 部分：理解 TPU 架构"

next_section_url: ../transformers
next_section_name: "第 4 部分：Transformer 数学"

giscus_comments: true
giscus_discussion: 5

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
  - name: "分片表示法与集合通信操作"
  - subsections:
    - name: "统一的分片表示法"
    - name: "如何在代码中描述分片？"
  - name: "分片数组上的计算"
  - subsections:
    - name: "情形 1：两个乘数在收缩维度上均未分片"
    - name: "情形 2：其中一个乘数在收缩维度上分片"
    - name: "情形 3：两个乘数在收缩维度上均分片"
    - name: "情形 4：两个乘数的非收缩维度沿同一硬件轴分片"
  - name: "深入理解 TPU 通信原语"
  - subsections:
    - name: "最后一个通信原语：AllToAll"
    - name: "深入理解 ReduceScatter"
    - name: "如何将矩阵乘法的通信与计算重叠"
  - name: "本章小结"
  - name: "思考与练习"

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

> **本章导读**：本章构建了全书分布式并行分析的“语言与代数”。你将掌握如何用简洁的命名轴表示法（如 $A[I_X, J_Y]$ 与 $\{U_X\}$）精准描述张量在多设备网格上的布局；系统拆解分片矩阵乘法的四种基本情形；并从环形拓扑的第一性原理推导出 **AllGather**、**ReduceScatter**、**AllReduce** 与 **AllToAll** 四大集合通信原语的吞吐与延迟公式，为后续分析数据并行、FSDP、张量并行及 MoE 打下坚实基础。

## 分片表示法与集合通信操作

当我们在成千上万张 TPU 或 GPU 上训练一个大语言模型（LLM）时，从抽象层面来看，我们所执行的计算与在单卡上训练完全相同。唯一的区别在于：**我们的数组无法装入单张 TPU/GPU 的 HBM 中**，因此必须将它们切分开来。<d-footnote>值得一提的是，我们有时也会单纯为了提升速度而选择并行化。即便模型能够装入更少数量的芯片，扩展到更多芯片依然能带来更高的 FLOPs/s。例如，在推理阶段，我们有时明明可以在更小的拓扑上放下模型，却依然选择扩展到更大的拓扑以降低延迟；同样地，在训练阶段，我们也经常扩展到更多芯片以缩短单步训练时间（step time）。</d-footnote>我们把这种切分数组的操作称为“**分片（sharding）**”或“**划分（partitioning）**”。模型扩展（scaling）的艺术，就在于找到合适的分片方式，让分布式计算依然保持高效。

下面是一个二维数组 **A** 在 4 张 TPU 上分片的示例：

{% include figure.liquid path="assets/img/sharding-example.png" class="img-fluid" caption="<b>图：</b>一个形状为 <b>A</b>[I, J] 的示例数组被分片到 4 台设备上。两个维度分别在 2 台设备上均匀切分，分片方式记为 <b>A</b>[I<sub>X</sub>, J<sub>Y</sub>]。每张 TPU 持有总内存的 1/4。" %}

请注意，分片后的数组仍然具有与未分片数组相同的*全局形状（global shape）*或*逻辑形状（logical shape）*，例如 `(4, 128)`；但同时它还具有一个*设备局部形状（device local shape）*，例如 `(2, 64)`，它表示每张 TPU 实际持有的字节大小（在上图中，每张 TPU 持有整个数组的 ¼）。接下来，我们将这一概念推广到任意数组。

### 统一的分片表示法

我们采用一种*命名轴表示法（named-axis notation）*的变体来描述张量是如何按块分片到各个设备上的：我们假设存在一个二维或三维的设备网格，称为**设备网格（device mesh）**，其中每个轴都赋予了**网格轴名称（mesh axis names）**，**例如 X、Y 和 Z**。随后，我们可以通过描述数组的每个命名维度如何划分到各个物理网格轴上，来指定矩阵数据在设备网格上的布局。我们称这种映射关系为一种**分片方案（sharding）**。

**示例（对应上图）**：对于上面的示意图，我们有：
* **设备网格（Mesh）：** 上图的设备网格为 `Mesh(devices=((0, 1), (2, 3)), axis_names=('X', 'Y'))`，它表明我们有 4 张 TPU 排列成 2×2 的网格，两个轴的名称分别为 $X$ 和 $Y$。
* **分片方案（Sharding）：** $A[I_X, J_Y]$，它表示将第一个维度 $I$ 沿网格轴 $X$ 分片，将第二个维度 $J$ 沿网格轴 $Y$ 分片。这种分片意味着每个分片（shard）持有整个数组的 $1 / (\lvert X\rvert \cdot \lvert Y\rvert)$。

综合这两者，我们就能知道数组的局部形状（即单个设备所持有的分片尺寸）为 $(\lvert I\rvert / 2, \lvert J\rvert / 2)$，其中 $$\lvert I\rvert$$ 是 $A$ 第一维的大小，$$\lvert J\rvert$$ 是 $A$ 第二维的大小。

<b style="color: #048affff;">随堂测验 [跨单轴二维分片]：</b> 考虑一个数组 `fp32[1024, 4096]`，其分片为 $A[I_{XY}, J]$，设备网格为 `{'X': 8, 'Y': 2}`。每台设备持有多少数据？在 H100 上（假设单卡显存带宽为 `3.4e12` 字节/秒）从 HBM 加载该数组需要多长时间？

{% details 点击查看解答。 %}

$A[I_{XY}, J]$ 将第一维（$I$）同时沿硬件轴 $X$ 和 $Y$ 进行分片。在本例中，局部形状为 $(\lvert I\rvert /(\lvert X\rvert \cdot \lvert Y\rvert), \lvert J\rvert)$。已知全局形状为 `fp32[1024, 4096]`，因此局部形状为 `fp32[64, 4096]`。

由于每张 GPU 持有 `4 * 64 * 4096 = 1MiB` 字节，加载耗时约为 `1e6 / 3.4e12 = 294ns`——不过由于数据量极小，实际耗时可能会因各类系统开销而显著更长。

{% enddetails %}

**可视化这些分片方案：** 让我们通过观察一个切分到 4 台设备上的二维数据数组，来直观地理解这些分片方案：

{% include figure.liquid path="assets/img/sharding-colored1.png" class="img-fluid img-small" %}

我们将*完全复制（fully-replicated）*形式的矩阵直接写作 $A[I, J]$，不带任何分片下标。这意味着*每台*设备都保存着整个矩阵的一份完整副本。

{% include figure.liquid path="assets/img/sharding-colored2.png" class="img-fluid img-small" %}

我们可以用网格轴作为下标来表示某个维度已沿该网格轴进行了划分。例如，$A[I_X, J]$ 表示逻辑轴 **I** 已沿网格维度 **X** 划分，而 **J** 维度*未*被划分，各个分块沿 **Y** 网格轴保持*部分复制（partially-replicated）*。

{% include figure.liquid path="assets/img/sharding-colored3.png" class="img-fluid img-small" %}

$A[I_X, J_Y]$ 表示逻辑轴 **I** 已沿 **X** 网格轴划分，同时 **J** 维度已沿 **Y** 网格轴划分。

{% include figure.liquid path="assets/img/sharding-colored4.png" class="img-fluid img-small" %}

我们在下图中展示了其余几种可能的情况：

{% include figure.liquid path="assets/img/sharding-colored5.png" class="img-fluid" %}

在这里，$A[I_{XY}, J]$ 表示我们将 **X** 和 **Y** 两个网格轴展平为一个更大的组合维度，并将命名轴 **I** 划分到所有设备上。多个网格轴下标的顺序至关重要，因为它规定了划分在网格上的遍历顺序。

{% include figure.liquid path="assets/img/sharding-colored6.png" class="img-fluid img-small" %}

最后请注意，我们*不能*将多个命名轴沿*同一个*网格维度分片。例如，$A[I_X, J_X]$ 是一种毫无意义、被禁止的分片方式。一旦某个网格维度被用于切分数组的某一个维度，从某种意义上讲，它就已经“用完”了。

<b style="color: #57cf57;">随堂测验：</b> 设 **A** 是一个形状为 `int8[128, 2048]` 的数组，分片为 $A[I_{XY}, J]$，设备网格为 `Mesh({'X': 2, 'Y': 8, 'Z': 2})`（共 32 台设备）。**A** 在每台设备上占用多少内存？在所有设备上总共占用多少内存？

{% details 点击查看解答。 %}

**解答：** 数组 **A** 沿 X 和 Y 分片，并沿 Z 复制，因此在每台设备上的局部形状为 `int8[128 / (2 * 8), 2048] = int8[8, 2048]`，大小为 `8 * 2048 = 16,384` 字节。由于它在 Z 轴上进行了复制（而在每个 Z 平面内沿 X 和 Y 完全分片），所有设备中一共存有 2 份完整的原始数组副本（每个 Z 平面各一份）。因此跨所有设备的总内存占用为：原始数组大小 × Z 副本数 = `128 * 2048 * 2 = 512 KiB`。或者我们也可以这样验证：`32 台设备 × 每设备 16,384 字节 = 512 KiB`。

{% enddetails %}

### 如何在代码中描述分片？

到目前为止我们一直在避免谈论代码，但现在是一个提前一窥代码实现的好机会。JAX 使用的命名分片（named sharding）语法与我们上面描述的抽象记号非常接近。我们将在[第 10 部分](../jax-stuff)中详细展开，这里先快速预览一下。你可以在[这个 Google Colab](https://colab.research.google.com/drive/15cxw66eABwZPG-V4QFmbLfiykPFf_gaP?usp=sharing) 中动手运行这段代码，并对结果进行性能剖析（profile），观察 JAX 如何处理不同的分片方案。下面这段代码完成了 3 件事：

1. 创建一个 **jax.Mesh**，将 8 张 TPU 映射为一个 4×2 网格，并将两个轴分别命名为 `'X'` 和 `'Y'`。
2. 创建矩阵 A 和 B，其中 A 在两个维度上均分片，B 仅在输出维度上分片。
3. 编译并执行一次简单的矩阵乘法，返回一个分片数组。

```py
import jax
import jax.numpy as jnp

# 创建设备网格！我们运行在一块 TPU v2-8 的 4x2 切片上，轴名称为 'X' 和 'Y'。
# Auto 轴类型告诉 JAX：由 XLA 编译器自动推断中间张量的分片方式。
assert len(jax.devices()) == 8
Auto = jax.sharding.AxisType.Auto
mesh = jax.make_mesh(axis_sizes=(4, 2), axis_names=('X', 'Y'), axis_types=(Auto, Auto))

# 一个辅助工具函数，用于更方便地定义分片。PartitionSpec 即我们的分片规范（数组轴到网格轴名称的映射）。
def P(*args):
  return jax.NamedSharding(mesh, jax.sharding.PartitionSpec(*args))

# 我们在非收缩维度上同时切分 A 和 B，并在收缩维度上切分 A。
A = jnp.zeros((8, 2048), dtype=jnp.bfloat16, device=P('X', 'Y'))
B = jnp.zeros((2048, 8192), dtype=jnp.bfloat16, device=P(None, 'Y'))

# 我们可以直接在这些分片数组上执行矩阵乘法！out_shardings 指定了期望的输出分片方式，
# 其余的分片与通信细节由 JAX/XLA 自动为我们处理。
y = jax.jit(lambda A, B: jnp.einsum('BD,DF->BF', A, B), out_shardings=P('X', 'Y'))(A, B)
```

JAX 最酷的地方在于，这些数组在编程接口上表现得就像完全没有分片一样！`B.shape` 会直接返回全局/逻辑形状 `(2048, 8192)`；我们必须查看 `B.addressable_shards` 才能看到它在本地是如何分片的。我们可以直接对这些数组执行各种运算，JAX 会自动推导出如何广播（broadcast）或变形（reshape）以完成运算。例如在上面的代码中，**A** 的局部形状为 `[2, 1024]`，**B** 的局部形状为 `[2048, 4096]`。JAX/XLA 会自动在这些数组之间插入必要的跨设备通信，从而完成最终的矩阵乘法。

## 分片数组上的计算

如果你有一个分布在多台设备上的数据数组，并希望对其执行数学运算，那么同时对数据和计算进行分片会带来什么样的开销？

显然，这取决于具体的计算类型：

* 对于*逐元素（elementwise）*操作，在分布式数组上执行**没有任何通信开销**。
* 当我们需要对驻留在不同设备上的元素执行跨元素运算时，情况就会变得复杂。幸运的是，对于绝大多数机器学习任务而言，几乎所有计算都以矩阵乘法（matrix multiplication）的形式存在，而矩阵乘法相对容易分析。

本节接下来的内容将聚焦于如何对分片矩阵执行乘法。一阶近似来看，这涉及在设备间搬运矩阵分块，以便能够完整地完成每个分块的相乘或求和。**不同的分片方案会引入不同的通信。** 例如，$A[I_X, J] \cdot B[J, K_Y] \to C[I_X, K_Y]$ 可以无需任何通信直接相乘，因为*收缩维度（contracting dimension）*（即 $J$，我们实际沿其求和的维度）并未分片。然而，如果我们希望输出是不分片的（即 $A[I_X, J] \cdot B[J, K_Y] \to C[I, K]$），我们就必须将 $A$ 和 $B$（或者最终结果 $C$）通过一次 *AllGather* 复制到每台设备上。这两种选择有着不同的通信代价，因此我们需要计算各自的通信开销，并挑选开销更低的那一种。

{% details 你可以用“分块矩阵乘法（block matrix multiplication）”的视角来理解这件事。 %}

为了理解这一点，回顾一下“分块矩阵（block matrix）”——即以矩阵为元素的嵌套矩阵——的概念会很有帮助：

$$\begin{equation}
\begin{pmatrix}
a_{00} & a_{01} & a_{02} & a_{03} \\
a_{10} & a_{11} & a_{12} & a_{13} \\
a_{20} & a_{21} & a_{22} & a_{23} \\
a_{30} & a_{31} & a_{32} & a_{33}
\end{pmatrix}
=
\left(
\begin{matrix}
\begin{bmatrix}
a_{00} & a_{01} \\
a_{10} & a_{11}
\end{bmatrix} \\
\begin{bmatrix}
a_{20} & a_{21} \\
a_{30} & a_{31}
\end{bmatrix}
\end{matrix}
\begin{matrix}
\begin{bmatrix}
a_{02} & a_{03} \\
a_{12} & a_{13}
\end{bmatrix} \\
\begin{bmatrix}
a_{22} & a_{23} \\
a_{32} & a_{33}
\end{bmatrix}
\end{matrix}
\right)
=
\begin{pmatrix}
\mathbf{A_{00}} & \mathbf{A_{01}} \\
\mathbf{A_{10}} & \mathbf{A_{11}}
\end{pmatrix}
\end{equation}$$

矩阵乘法有一个非常优美的性质：当两个乘数矩阵以分块形式表示时，它们的乘积可以直接按照标准矩阵乘法规则写成块矩阵乘法的形式：

$$\begin{equation}
\begin{pmatrix}
A_{00} & A_{01} \\
A_{10} & A_{11}
\end{pmatrix}
\cdot
\begin{pmatrix}
B_{00} & B_{01} \\
B_{10} & B_{11}
\end{pmatrix}
=
\begin{pmatrix}
A_{00}B_{00} + A_{01}B_{10} & A_{00}B_{01} + A_{01}B_{11} \\
A_{10}B_{00} + A_{11}B_{10} & A_{10}B_{01} + A_{11}B_{11}
\end{pmatrix}
\end{equation}$$

这意味着，实现分布式矩阵乘法最终就归结为：通过网络搬运这些分片矩阵块，在本地对矩阵块执行*局部*矩阵乘法，然后将结果相加。**核心问题便在于：需要插入哪些通信操作，以及它们的代价有多高。**

{% enddetails %}

令人欣慰的是，我们可以把所有可能的分片组合大致归纳为 4 种基本情形，每种情形都有一条关于需要插入何种通信的明确规则：
1. **[情形 1](#case-1-neither-multiplicand-has-a-sharded-contracting-dimension)：** 两个输入在收缩维度上均未分片。*我们可以直接对本地分片执行矩阵乘法，无需任何通信。*
2. **[情形 2](#case-2-one-multiplicand-has-a-sharded-contracting-dimension)：** 其中一个输入在收缩维度上分片。*通常我们会先沿收缩维度对被分片的输入执行一次“AllGather”。*
3. **[情形 3](#case-3-both-multiplicands-have-sharded-contracting-dimensions)：** 两个输入都在收缩维度上分片。*我们可以先将本地分片相乘，然后对结果执行一次“AllReduce”。*
4. **[情形 4](#case-4-both-multiplicands-have-a-non-contracting-dimension-sharded-along-the-same-axis)：** 两个输入的非收缩维度沿同一个网格轴分片。我们无法直接相乘，必须先对其中一个输入执行 AllGather。

你可以把这四条当作直接照做即可的规则，但理解它们为何成立以及各自开销几何同样极具价值。下面我们将逐一深入探讨这四种情形。

### 情形 1：两个乘数在收缩维度上均未分片 {#case-1-neither-multiplicand-has-a-sharded-contracting-dimension}

**引理：** 在对分片矩阵执行乘法时，*除非*收缩维度被分片，或者两个矩阵沿同一网格轴分片，否则该计算直接合法，且输出的分片自然继承自两个输入的分片。例如，下面这个运算可以毫无问题地直接执行：

$$\begin{equation*}
\mathbf{A}[I_X, J] \cdot \mathbf{B}[J, K_Y] \rightarrow \mathbf{C}[I_X, K_Y]
\end{equation*}$$

它不需要任何通信，并且输出的张量自然地同时沿 $X$ 和 $Y$ 两个硬件维度分片。不妨想一想为什么会这样：本质上，这里的计算与分片是*相互独立*的，因为每个批次（或行/列）条目在本地都拥有完整的待收缩轴，可以直接相乘并归约。以下任意一种情况都完全合法并遵循这一规则：

$$\begin{align*}
\mathbf{A}[I, J] \cdot \mathbf{B}[J, K] \rightarrow &\ \mathbf{C}[I, K] \\
\mathbf{A}[I_X, J] \cdot \mathbf{B}[J, K] \rightarrow &\ \mathbf{C}[I_X, K]\\
\mathbf{A}[I, J] \cdot \mathbf{B}[J, K_Y] \rightarrow &\ \mathbf{C}[I, K_Y]\\
\mathbf{A}[I_X, J] \cdot \mathbf{B}[J, K_Y] \rightarrow &\ \mathbf{C}[I_X, K_Y]
\end{align*}$$

因为 **A** 和 **B** 在收缩维度 **J** 上均未分片，我们只需在本地对输入分块执行局部矩阵乘法，得到的结果就*天然*符合期望的输出分片。但当两个乘数的非收缩维度沿同一个硬件轴分片时，上述结论便不再成立（详见[非法分片](#case-4-both-multiplicands-have-a-non-contracting-dimension-sharded-along-the-same-axis)一节）。

### 情形 2：其中一个乘数在收缩维度上分片 {#case-2-one-multiplicand-has-a-sharded-contracting-dimension}

接下来考虑当一个输入 **A** 沿收缩维度 **J** 分片，而另一个输入 **B** 完全复制时的情况：

$$\mathbf{A}[I, J_X] \cdot \mathbf{B}[J, K] \rightarrow \mathbf{C}[I, K]$$

我们不能直接将 **A** 和 **B** 的本地分块相乘，因为我们需要对 **A** 完整的收缩维度求和，而该维度目前被切分在 $X$ 轴上。通常，我们会先对 **A** 的分片执行一次“**AllGather（全收集）**”，使每台设备都拿到 **A** 的完整副本，然后再与 **B** 相乘：

$$\textbf{AllGather}_X[I, J_X] \rightarrow \mathbf{A}[I, J]$$

$$\mathbf{A}[I, J] \cdot \mathbf{B}[J, K] \rightarrow \mathbf{C}[I, K]$$

如此一来，实际的矩阵乘法就可以在每台设备上完整地本地完成了。

<p class="takeaway"><strong>核心要点：</strong>当矩阵乘法的其中一个乘数在收缩维度上分片时，我们通常先对其执行 AllGather，使收缩维度不再分片，然后再执行本地矩阵乘法。</p>

需要注意的是，当 **B** 同样没有沿 $X$ 分片时，我们也可以先只做局部的矩阵乘法得到分片的部分和，再通过一次 *AllReduce* 将部分和相加；这样做可以切分计算量，但通常通信开销更高。在某些场景下它反而可能更快，不过在实践中 **B** 往往也会带有某种分片。[下文](#some-problems-to-work)的练习题 4 会详细推导何时这种做法更优。

**什么是 AllGather？** AllGather 是我们将要讨论的第一个核心 [MPI](https://en.wikipedia.org/wiki/Message_Passing_Interface) 通信原语。AllGather 会*消除某个轴上的分片*，并将散布在各设备上的分片重新拼装到该轴上的*每一台*设备上。用上述记号来表示，AllGather 会从一组维度上移除某个下标，例如：

$$\textbf{AllGather}_{XY}(A[I_{XY}, J]) \rightarrow A[I, J]$$

我们并不需要一次性移除某个维度的所有下标，例如 $$A[I_{XY}, J] \rightarrow A[I_Y, J]$$ 同样是一次 AllGather，只不过仅在单个轴上进行。另请注意，我们有时也会使用 AllGather 来消除*非收缩*维度上的分片，例如对于矩阵乘法：

$$A[I_X, J] \cdot B[J, K] \rightarrow C[I, K]$$

我们既可以在一开始就对 **A** 执行 AllGather 来消除输入分片，也可以先执行分片矩阵乘法，再对结果 **C** 执行 AllGather。

**AllGather 在硬件上是如何执行的？** 要在单个 TPU 轴（一个环形拓扑）上执行一维 AllGather，基本做法是让每张 TPU 沿着环不断向邻居传递自己的分片，直到每台设备都收集齐完整副本。<d-footnote>GPU 上的 AllGather 也可以采用同样的方式工作：将单个节点内的 GPU 逻辑上组成一个环，并按照该（任意选定的）环序依次传递数据块。</d-footnote>下面是一段演示动画：

{% include figure.liquid path="assets/img/all-gather.gif" caption="<b>图：</b>展示如何在 8 张 TPU 或 GPU 设备组成的环上执行 AllGather 的动画。每台设备起始时只持有数组的 1/8，最终每台设备都获得一份完整副本。" %}

我们既可以单向执行 AllGather，也可以双向执行（上图展示的便是双向版本）。如果采用单向传输，每张 TPU 需要沿环经过 $N - 1$ 跳（hops），每跳发送大小为 $\text{bytes} / N$ 的数据块。如果采用双向传输，则只需 $\lfloor \frac{N}{2} \rfloor$ 跳，每跳发送总计 $2 \cdot \text{bytes} / N$ 的数据（每个方向各 $\text{bytes} / N$）。

**这一过程需要耗时多久？** 让我们以双向 AllGather 为例来计算其耗时。设 $$V$$ 为数组的总字节数，$X$ 为收缩维度上的分片数量。由上图可知，每一跳在每个方向上都发送 $V / \lvert X\rvert$ 字节，因此单跳耗时为：

$$T_{hop} = \frac{2 \cdot V}{\lvert X \rvert \cdot W_\text{ici}}$$

其中 $W_\text{ici}$ 是**双向（bidirectional）** ICI 带宽。<d-footnote>分子中的因子 2 来源于我们这里使用的是双向带宽：我们在两个方向上各发送 $V / X$ 字节，合计发送 $2V / X$ 字节。</d-footnote>数据总共需要传输 $\lvert X\rvert / 2$ 跳才能抵达环上的每一张 TPU<d-footnote>严格来说是 $\lfloor X / 2 \rfloor$ 跳。</d-footnote>，因此整个通信过程的总耗时为：

$$T_{total} = \frac{2 \cdot V \cdot X}{2 \cdot X \cdot W_\text{ici}}$$

$$T_{total} = \frac{V}{W_\text{ici}}$$

注意，这个结果**完全不依赖于 $X$！** 这相当令人惊叹——它意味着尽管 TPU 之间仅仅是近邻局部互联（而非全互联），连接的局部性在这里并不构成拖累，我们唯一的瓶颈只是单条链路的速度。

<p class="takeaway"><strong>核心要点：</strong>在吞吐受限（throughput-bound）区间执行 AllGather（以及 ReduceScatter 或 AllReduce）时，实际通信时间只取决于数组总大小和可用带宽，与数组切分到了多少台设备上无关！</p>

**关于 ICI 延迟的一点说明：** 无论传输的数据量有多小，数据在 ICI 链路上每走一跳都会产生固定的固有延迟开销，通常约为 1 μs。这意味着当数组 $$A$$ 非常小、以至于单跳的数据传输时间小于 1 μs 时，我们就会进入“延迟受限（latency-bound）”区间——此时总耗时*确实*会依赖于 $X$。

{% details 点击查看完整推导细节。 %}

设 $$T_\text{min}$$ 为单跳的最小延迟时间。那么：

$$T_{hop} = \max \left[ T_{min}, \frac{2 \cdot V}{X \cdot W_\text{ici}} \right]$$

$$T_{total} = \max \left[ \frac{T_{min} \cdot X}{2}, \frac{V}{W_\text{ici}} \right]$$

因为我们总共要走 $X / 2$ 跳。对于大数组的归约或收集操作，我们稳稳地处于带宽受限区间：传输的数据量极大，使得每一跳的固定延迟开销几乎可以忽略不计。但对于小数组（例如从模型中进行采样解码时），这部分延迟就不可忽略了，此时 ICI 带宽不再起决定作用，性能纯粹受限于延迟。换一种方式来说：给定特定型号的 TPU，例如单向 ICI 带宽为 `4.5e10` 字节/秒的 TPU v5e，发送任何小于 `4.5e10 * 1e-6 = 45kB` 的缓冲区都会落入延迟受限区间。

{% enddetails %}

下面是在 TPU v5e 8×16 切片上实测的 AllGather 带宽数据。该数组沿长度为 16 的轴进行分片，因此拥有完整的双向环回环路。

{% include figure.liquid path="assets/img/all-gather-bandwidth.png" class="img-small" caption="<b>图：</b>TPU v5e 在执行 AllGather 时的实测带宽与推算链路带宽。橙色曲线（BW）表示实际每秒完成 AllGather 的字节数，蓝色曲线则是根据已知的集合通信代价公式反推出的实测单向链路带宽。" %}

可以看到，我们不仅能够达到标称峰值带宽（`4.5e10`）的约 95%，而且在数组总大小仅约 10MB 时就达到了这一峰值——按 16 路分片折算，每张卡仅仅只有约 625kB（*顺带一提*：这一点比 GPU 表现要好得多）。

**当我们跨多个轴执行 AllGather 时会发生什么？** 当我们同时沿多个网格轴执行收集操作时，就会有多个维度的 ICI 链路可以并发用于此次收集。例如，AllGather<sub>XY</sub>([B, D<sub>XY</sub>]) 同时在两个硬件网格轴上执行。这会将可用带宽提升 $N_\text{axes}$ 倍。

综合考虑延迟因素后，我们得到通用公式：

$$T_{total} = \max \left[ \frac{T_{min} \cdot \sum_{i} |X_i|}{2}, \frac{V}{W_\text{ici} \cdot N_\text{axes}} \right]$$

其中 $$\sum_i \lvert X_i \rvert / 2$$ 是数据在 TPU 网格中所要走过的最长路径跳数。

<b style="color:rgb(144, 92, 255);">随堂测验 2 [AllGather 耗时]：</b> 使用[第 2 部分](../tpus)给出的硬件参数，在配备二维网格 `{'X': 8, 'Y': 4}` 的 TPU v5e 上，对 bfloat16 类型的数组执行 AllGather<sub>Y</sub>([E<sub>Y</sub>, F]) → [E, F]，当 $$E = 2048$$、$$F = 8192$$ 时耗时多久？当 $$E=256, F=256$$ 时又耗时多久？

{% details 点击查看解答。 %}

**解答：** 我们先计算几个基本量：

1) TPU v5e 的 2 个网格轴中，每个轴具有 `4.5e10` 字节/秒的单向 ICI 带宽。
2) 对于情况 (a)，采用 bfloat16 格式，数组为 $A[E_Y, F]$，因此每台设备持有形状为 `bf16[512, 8192]` 的数组，大小为 `512 * 8192 * 2 = 8.4MB`。整个数组总大小为 `2048 * 8192 * 2 = 34MB`。

*对于第 (1) 问*，我们可以套用上面的公式。由于我们只在单个轴上执行 AllGather，理论上有 $T_{\text{comms}} = \text{34e6} / \text{9e10} = \text{377us}$。检验是否受限于延迟：长度为 4 的轴最多需要 3 跳，延迟下界大约只有 3 μs，因此远未达到延迟受限。但需要特别注意一个细节：TPU v5e 只有在某一维长度为 16 时才具备环回连接（wraparound connection），因此在这里*我们实际上无法构成完整的双向环来执行 AllGather*。边缘设备的数据需要走 3 跳才能到达另一端，所以理论上实际更接近 $T_{\text{comms}} = 3 * \text{8.4e6} / \text{4.5e10} = 560\mu s$。[**这里**](https://imgur.com/a/RkvpRGQ) 是来自 [该 Colab](https://colab.research.google.com/drive/15tDZMfNqm2vJjvSzw5VC9qtSwc5td-oV?usp=sharing) 的**真实性能剖析结果**，实测耗时为 $680 \mu s$，考虑到实际很难跑满 100% 理论带宽，这个结果非常吻合！*对于第 (2) 问*，每个分片的大小仅为 `64 * 256 * 2 = 32kB`，`32e3 / 4.5e10 = 0.7us`，因此已经落入延迟受限区间。由于共有 3 跳，粗略估计耗时为 `3 * 1us = 3us`。[实测结果更接近 8us。](https://imgur.com/a/HZLQmYs)

{% enddetails %}

<p class="takeaway"><strong>注意：</strong>当我们定义一个二维逻辑网格（例如 <code>{'X': 16, 'Y': 4}</code>）时，每个逻辑网格轴并不一定只对应单个<em>硬件</em>轴。例如，上述逻辑网格完全可以映射到一个 4×4×4 的 TPU v5p 立方体上，其中 <code>X</code> 轴横跨了 2 个物理硬件轴。这一点稍后在讨论跨多轴的数据并行时会派上大用场。</p>

### 情形 3：两个乘数在收缩维度上均分片 {#case-3-both-multiplicands-have-sharded-contracting-dimensions}

第三种基本情形是：两个乘数在各自的收缩维度上都沿同一个网格轴进行了分片：

$$\textbf{A}[I, J_X] \cdot \textbf{B}[J_X, K] \rightarrow C[I, K]$$

在这种情形下，至少*本地的*分片块矩阵乘法是可以执行的，因为两个乘数在每台设备上共享同一组收缩维度索引。然而，每个本地乘积仅仅代表最终目标乘积的一个*部分和（partial sum）*，沿 **X** 维度的每台设备上都会留存一份各不相同的*部分和*。这种情况在分布式计算中极为常见，因此我们扩展符号体系来显式标记这一状态：

$$\textbf{A}[I, J_X] \cdot_\text{LOCAL} \textbf{B}[J_X, K] \rightarrow C[I, K] \{\ U_X \}$$

记号 **{ U<sub>X</sub> }** 读作“沿 X 网格轴**未归约（unreduced）**”，表示该运算在某种意义上尚未彻底完成，还需要一次最终的求和操作才能得到完整结果。$\cdot_\text{LOCAL}$ 语法则表示我们只执行本地乘加，并将结果保留在未归约状态。

我们可以借助矩阵乘法与外积（outer product）之间的如下恒等式来理解这一点：

$$A \cdot B = \sum_{i=1}^{P} \underbrace{A_{:,i} \otimes B_{i,:}}_{\in \mathbb{R}^{n \times m}}$$

其中 $\otimes$ 表示外积。因此，如果 **X** 轴上的第 **i** 张 TPU 持有 **A** 的第 **i** 列和 **B** 的第 **i** 行，我们就可以通过一次本地矩阵乘法直接算出 $$A_{:,i} \otimes B_{i,:} \in \mathbb{R}_{n\times m}$$。这个矩阵的每一个元素，恰好都是完整乘积 **A · B** 对应位置求和式中的第 **i** 项。为了得到完整的 **A · B**，我们只需沿 **P**（即已被切分到网格轴 **X** 上的维度）对所有项求和即可。当我们把 **A** 和 **B** 写成矩阵块（即分片）的形式，并对每个结果分片求和时，道理完全一致。

我们可以通过沿 **X** 轴执行一次完整的 **AllReduce（全归约）** 来完成这个求和过程：

$$\begin{align*}
A[I, J_X] \cdot_\text{LOCAL} B[J_X, K] \rightarrow &\ C[I, K] \{ U_X \} \\
\textbf{AllReduce}_X C[I, K] \{ U_X \} \rightarrow &\ C[I, K]
\end{align*}$$

AllReduce 会消除未归约的部分和状态，使得该轴上的*每一台*设备最终都拥有完全相同的完整求和结果。AllReduce 是本节要介绍的几个核心通信原语中的第二个（第一个是 AllGather，其余两个则是 ReduceScatter 和 AllToAll）。AllReduce 接收一个带有未归约（部分和）轴的数组，通过沿该未归约轴传递分片并累加结果来完成求和。其形式化签名为：

$$\textbf{AllReduce}_Y A[I_X, J] \{U_Y\} \rightarrow A[I_X, J]$$

也就是说，它仅仅移除了 $\{U_Y\}$ 后缀，其余维度的分片状态保持不变。

**一次 AllReduce 有多昂贵？** 理解 AllReduce 的一种直观心智模型是：每台设备把自己的局部矩阵发送给邻居，并将收到的所有局部矩阵逐一相加。显然，这比 AllGather 更昂贵，因为这里的每一个“局部矩阵”都拥有与完整数组相同的形状。一般而言，**一次 AllReduce 的代价是一次 AllGather 的两倍。** 看清这一点最直接的方法是注意到：**AllReduce** 可以拆解为另外两个基本原语的组合——一次 **ReduceScatter（归约散射）** 紧接着一次 **AllGather**。与 AllReduce 类似，ReduceScatter 同样会消解数组上的部分和，但它的输出结果是沿某个维度“散射（scattered）”或分片开来的；随后，AllGather 再将这些分片收集起来，将该逻辑轴沿同一物理轴“去分片/复制”回完整状态。

$$\begin{align*}
\textbf{ReduceScatter}_{Y,J} : A[I_X,J] \{U_Y\} \rightarrow &\ A[I_X, J_Y] \\
\textbf{AllGather}_Y : A[I_X, J_Y] \rightarrow &\ A[I_X, J]
\end{align*}$$

**那么 ReduceScatter 又是如何工作的？** 正如 AllGather 将分片数组重新拼装（移除一个下标），ReduceScatter 则会对一个未归约/部分和数组求和，同时将另一个逻辑轴沿同一网格轴散射（分片）：$X[F]\{U_Y\} \to X[F_Y]$。下面的动画展示了这一执行过程：注意它与 AllGather 非常相似，只不过在沿环传递的过程中，我们不再保留每个独立的分片，而是将对应的分片累加在一起。因此，撇开执行加法归约本身的计算时间，它的通信延迟与 AllGather 基本相同。

{% include figure.liquid path="assets/img/reduce-scatter.gif" class="img-fluid" %}

每一跳的通信时间同样是单分片字节数 $V / Y$ 除以带宽 $W_\text{ici}$，与 AllGather 如出一辙，因此我们得到：

$$T_{\text{comms per AllGather or ReduceScatter}} = \frac{V}{W_\text{ici}}$$

$$T_{\text{comms per AllReduce}} = 2 \cdot \frac{V}{W_\text{ici}}$$

其中只要我们拥有完整的环回环路可供归约，$$W_\text{ici}$$ 就是双向 ICI 带宽。

### 情形 4：两个乘数的非收缩维度沿同一硬件轴分片 {#case-4-both-multiplicands-have-a-non-contracting-dimension-sharded-along-the-same-axis}

在分片一个张量时，每个网格维度最多只能出现一次。机械地套用上述规则有时会导致违反这一限制的情形，例如：

$$A[I_X, J] \cdot B[J, K_X] \rightarrow C[I_X, K_X]$$

这是非法的，因为沿维度 **X** 的第 **i** 个设备只能计算出 **C** 的第 **(i, i)** 个分块——也就是对角线上的块！此时所有分片合在一起都缺乏足够的信息来恢复结果中除对角块以外的任何元素，因此我们绝不允许这种分片结果。

解决这一问题的方法是对其中一个维度先执行 AllGather。我们有两种选择：

$$\begin{align*}
\textbf{AllGather}_X A[I_X, J] \rightarrow &\ A[I, J] \\
A[I, J] \cdot B[J, K_X] \rightarrow &\ C[I, K_X]
\end{align*}$$

或者

$$\begin{align*}
\textbf{AllGather}_X B[J, K_X] \rightarrow &\ B[J, K] \\
A[I_X, J] \cdot B[J, K] \rightarrow &\ C[I_X, K]
\end{align*}$$

无论选择哪一种，最终结果的分片中 **X** 都只会出现一次。具体选择哪一种，取决于紧随其后的运算需要怎样的输入分片（以及两个乘数各自的大小）。

## 深入理解 TPU 通信原语

前面的 4 种情形已经引出了执行分片矩阵乘法时最核心的几种“通信原语”：

1. **AllGather（全收集）：** 从分片中移除一个下标，收集并拼接各个分片。
2. **ReduceScatter（归约散射）：** 通过沿某网格轴对分片求和来移除数组的“未归约”后缀，同时令数组沿第二个逻辑轴分片。
3. **AllReduce（全归约）：** 移除“未归约”后缀，使数组在该轴上保持未分片（完全复制）状态。

此外，还有一个核心通信原语值得特别介绍，它在混合专家模型（Mixture of Experts, MoE）和其他一些计算模式中频繁出现：那就是 **AllToAll（全对全交换）**。

### 最后一个通信原语：AllToAll

最后一个基本集合通信操作并不会在常规分片矩阵乘法中自然浮现，但在工程实践中却随处可见，那就是 **AllToAll** 集合通信——更准确地说，是*分片转置（sharded transposition）*或重分片（resharding）这一特例，例如：

$$\textbf{AllToAll}_{X, J} A[I_X, J] \rightarrow A[I, J_X]$$

当分布式计算的不同阶段采用互不兼容的分片布局时，通常就需要借助 AllToAll 来重新排布分片。在分布式混合专家（MoE）模型中，它会非常自然地出现。*你可以把 AllToAll 理解为将一个网格轴下标从一个逻辑维度移动到另一个逻辑维度*。由于 AllToAll 不需要把每个分片的所有数据都复制到环上的每一台设备，它实际上比 AllGather *更便宜*（仅为后者的 ¼）。<d-footnote>对于偶数长度的双向环，每台设备需要向右发送 $(N/2 + (N/2-1) + \ldots + 1)$ 个小块、向左发送 $((N/2-1) + \ldots + 1)$ 个小块，合计 $= 0.5 \cdot (N / 2) \cdot (N/2 + 1) + 0.5 \cdot (N / 2) \cdot (N/2 - 1) = N^2/4$ 个小块。每个小块（即分片的再分片）的大小为 $\text{bytes} / N^2$，因此单设备的发送量为 $(\text{bytes} / N^2) \cdot N^2 / 4 = \text{bytes} / 4$。由于系统总带宽随设备数线性扩展，这一结论对任意设备数都成立。</d-footnote>

{% include figure.liquid path="assets/img/all-to-all.gif" class="img-fluid" %}

如果将其推广到 $N$ 维（ND）AllToAll，对于总字节数为 $V$（跨所有设备之和）的数组，在形状为 $A \times B \times C \times \ldots$ 的网格上执行 AllToAll 的总体通信耗时为：

$$T_\text{comms per AllToAll} = \frac{V \cdot \max(A, B, C, ...)}{4 \cdot N \cdot W_\text{ici}}$$

其中一如既往，$W_\text{ici}$ 为双向 ICI 带宽，$N = A \cdot B \cdot C \cdot \ldots$ 为设备总数。等价地，若以每台设备持有的字节数 $V / N$ 来表示，其耗时为 $(V / N) \cdot \max(A, B, C, ...) / (4 \cdot W_\text{ici})$。对于一维网格，该式退化为 $V / (4 \cdot W_\text{ici})$，恰好是 AllGather 代价的 1/4。而在二维网格中，其通信代价实际上还会随着较短轴长度的增大而成比例缩小！

*延伸推导：如果你想直观地“手算”推导这一结论，不妨先从一维环面（torus）$\mathbb{Z} / N\mathbb{Z}$ 出发。如果我们随机挑选源节点和目标节点，它们之间的平均距离为 $N / 4$ 跳，因此单设备流量代价为 $(V \cdot N) / (4 * N)$。现在推广到 $N$ 维环面，各个轴之间基本相互独立：每个节点持有总数据的 $1 / N$，且在瓶颈维度上平均需要将数据传递 $\max(A, B, C, \ldots) / 4$ 跳。你也可以从对分带宽（bisection bandwidth）的角度严格推导：在一次 AllToAll 中，网格的每一半都要将自己一半的数据（即 $V / 4$ 字节）发送给另一半。最窄的对分切面垂直于最长轴，总共横切过 $2 \cdot N / \max(A, B, \ldots)$ 条链路（包含环回链路在内共有两个切面），因此跨切面的单向总带宽为 $N \cdot W_\text{ici} / \max(A, B, \ldots)$。用数据量除以该带宽，便立即得到上面的公式。*

<div class="interactive-widget" data-widget="sharding-collectives"></div>

### 深入理解 ReduceScatter

ReduceScatter 比它乍看起来还要更加基础——实际上，它正是 AllGather 的导数（伴随算子），反之亦然！也就是说，如果我们在前向传播中有：

$$\textbf{AllGather}_X A[I_X] \rightarrow A[I]$$

那么在反向传播中，我们就需要对反向模式导数（梯度）**A'**（通常在每个分片上取值不同）执行一次 ReduceScatter，以得到分片后的梯度 **A'**：

$$\textbf{ReduceScatter}_X A'[I] \{ U_X \} \rightarrow A'[I_X]$$

同理，如果在前向传播中执行 $$\text{ReduceScatter}_X(A[I] \{U_X\}) \to A[I_X]$$，则反向传播中对应的操作就是 $$\text{AllGather}_{X}(A'[I_X]) \to A'[I]$$。

{% details 点击查看 AllGather 与 ReduceScatter 互为导数的数学证明。 %}

这一性质源于：作为线性算子，广播（broadcast）与归约（reduce）互为转置，而 AllGather 与 ReduceScatter 分别是广播与归约的外积（亦称[克罗内克积，Kronecker product](https://en.wikipedia.org/wiki/Kronecker_product)）。具体而言，给定向量 $x \in \mathbb{R}^n$ 与任意设备数 $p \in \mathbb{N}$，令 $u = (1, \ldots, 1) \in \mathbb{R}^p$，我们可以按如下方式定义广播与归约算子，这应当与你的直观理解完全一致：

$$
\begin{align*}
\text{broadcast} &: \mathbb{R}^n \rightarrow \mathbb{R}^{p n} \\
\text{broadcast} &= u \otimes \mathbf{I}_n \\
\text{reduce} &: \mathbb{R}^{p n} \rightarrow \mathbb{R}^n \\
\text{reduce} &= u^T \otimes \mathbf{I}_n
\end{align*}
$$

来看一个具体例子：取 $n = 1$，$p = 2$。若 $x = (7)$，则有 $$\text{broadcast}(x) = \left(\begin{pmatrix} 1 \\ 1 \end{pmatrix} \otimes \begin{pmatrix} 1 \end{pmatrix}\right) x = \begin{pmatrix} 1 \\ 1 \end{pmatrix} x = \begin{pmatrix}  7\\  7  \end{pmatrix} \in \mathbb{R}^{p n}$$。这正符合预期——将一个 $\mathbb{R}^n$ 向量广播到了 $\mathbb{R}^{pn}$。再令 $y = (8, 9)$，则有 $$\text{reduce}(y) = \left(\begin{pmatrix} 1 & 1 \end{pmatrix} \otimes \begin{pmatrix} 1\end{pmatrix}\right) y = \begin{pmatrix} 1 & 1  \end{pmatrix} \begin{pmatrix}  8 \\ 9  \end{pmatrix} = \begin{pmatrix}   17    \end{pmatrix}$$。这也完全符合预期——将一个 $\mathbb{R}^{p n}$ 向量归约为了 $\mathbb{R}^{n}$ 中的向量。由于对任意两个矩阵 $A$ 和 $B$ 都有 $(A \otimes B)^T = A^T \otimes B^T$，可见 $\text{reduce} = \text{broadcast}^T$。接着，我们用如下外积即可还原出 AllGather 与 ReduceScatter：

$$
\begin{align*}
\text{AllGather} &: \mathbb{R}^{p n} \rightarrow \mathbb{R}^{p^2 n} \\
\text{AllGather} &= \text{broadcast} \otimes \mathbf{I}_p \\
\text{ReduceScatter} &= \mathbb{R}^{p^2 n} \rightarrow \mathbb{R}^{p n} \\
\text{ReduceScatter} &= \text{reduce} \otimes \mathbf{I}_p
\end{align*}
$$

这里我们将 $\mathbb{R}^{p^2 n}$ 视为 $\mathbb{R}^{p \times p n}$，即 $p$ 台设备各自持有一个 $\mathbb{R}^{p n}$ 向量。建议你自己动手拿一个小例子（比如 $n = 2$，$p = 3$）把这些算子的矩阵形式写出来感受一下。再次利用相同的转置性质，我们便得到 $\text{AllGather}^T = \text{ReduceScatter}$，当然也有 $\text{ReduceScatter}^T = \text{AllGather}$。在反向传播中，正是这个转置发挥作用：对于任意线性算子 $A$（如 AllGather 或 ReduceScatter），若 $y = Ax$，则在反向传播中已知损失函数对 $y$ 的导数 $\frac{\partial L}{\partial y}$ 时，损失对 $x$ 的导数由 $\frac{\partial L}{\partial x} = A^T \frac{\partial L}{\partial y}$ 给出。这就严格证明了 AllGather 的导数是 ReduceScatter，反之亦然。

{% enddetails %}

将 AllReduce 拆解为 ReduceScatter 与 AllGather 还有一个极为便利的好处：我们可以把最后那次 AllGather 推迟到更晚的时刻执行。在实际应用中，我们往往并不想立刻支付在所有设备上重拼完整复制矩阵的代价；即便是在合并两个收缩维度均分片的乘数时，我们也更希望将输出结果保持在分片状态：

$$A[I, J_X] \cdot B[J_X, K] \rightarrow C[I, K_X]$$

在这种情况下，我们可以直接用 ReduceScatter 替代 AllReduce，之后若有需要再择机执行 AllGather，即：

$$\begin{align*}
A[I, J_X] \cdot_{LOCAL} B[J_X, K] \rightarrow &\ C[I, K] \{ U_X \} \\
\textbf{ReduceScatter}_{X,K} C[I, K] \{ U_X \} \rightarrow &\ C[I, K_X]
\end{align*}$$

注意，ReduceScatter 会*引入*一个新的分片维度，因此在这个例子中它天然拥有自由度，可以选择沿命名维度 **I** 或 **K** 之一进行分片。使用 ReduceScatter 时，我们通常需要明确指定要为*哪一个*命名维度引入新分片（尽管这一选择往往会由更大的模型上下文直接决定）。这正是我们使用 **ReduceScatter<sub>X,K</sub>** 这一记号来指明待分片维度的原因。

### 如何将矩阵乘法的通信与计算重叠

正如我们在[第 1 部分](../roofline)所讨论的，只要通信速度足够快，我们通常假设总能将通信与某些有用的计算重叠（overlap）起来。本节介绍的集合通信原语通常确实可以与矩阵乘法本身的计算过程相重叠，但具体实现并非易事。我们使用的算法称为**集合矩阵乘法（collective matmul）**，最早由 [Wang 等人](https://dl.acm.org/doi/pdf/10.1145/3567955.3567959)提出。下面是一段关于如何实现这种重叠的简化动画：

{% include figure.liquid path="assets/img/ag_matmul.gif" caption="<b>图：</b>展示如何将单次分片矩阵-向量乘积与其产生的 AllReduce（即上文情形 3）重叠执行的动画。一次完整的矩阵乘法正是由多个矩阵-向量乘积组成的。" %}

简单来说，我们可以在计算矩阵某一分块的矩阵乘法的同时，启动前序已完成分块的环形归约通信；在某些情况下，我们还可以沿批次维度或矩阵输入维度进行分块平铺（tiling）。我们会在[第 10 部分](../jax-stuff)中带你动手写一个简洁的 JAX 实现，此外 [Mosaic 文档](https://docs.jax.dev/en/latest/pallas/gpu/collective_matmul.html) 也提供了一个非常出色的 GPU 端实现示例。我们强烈建议你在合适的时候亲手实现一遍这个算法。

## 本章小结

* 数组的分片由两部分共同定义：**设备网格（Mesh）**负责为 TPU 网格的物理硬件轴命名，而**分片方案（Sharding）**负责将网格轴名称分配给数组的逻辑轴。
  * 例如，**A**[I<sub>XY</sub>, J] 描述了一个抽象数组 **A**，其第一维同时沿网格轴 X 和 Y 分片。结合 `Mesh(mesh_shape=(4, 8), axis_names=('X', 'Y'))` 或简写 `Mesh({'X': 4, 'Y': 8})`，我们就知道该数组在第一维上进行了 32 路分片。

* **分片数组上的运算与未分片数组几乎完全一致，除非你在已分片的轴上执行收缩（contraction）**。一旦出现这种情况，就必须引入跨设备通信。我们将其归纳为四种情形：

  1. *两个数组在收缩维度上均未分片*：无需任何通信。
  2. *其中一个数组在收缩维度上分片*（或两者的收缩维度沿不同的网格轴分片）：先对其中一个输入执行 AllGather，再执行矩阵乘法。
  3. *两个数组在收缩维度上沿同一网格轴分片*：先在本地对分片相乘，再执行 AllReduce 或 ReduceScatter。
  4. *两个数组在各自的非收缩维度上沿同一网格轴分片*：必须先对其中一个输入执行 AllGather。

* TPU 大致使用 **4 个核心通信原语**：
  1. AllGather：$[A_X, B] \to [A, B]$
  2. ReduceScatter：$[A, B] \{U_X\} \to [A_X, B]$
  3. AllToAll：$[A, B_X] \to [A_X, B]$
  4. AllReduce：$[A_X, B]\{U_Y\} \to [A_X, B]$（严格来说不算原子原语，因为它是由 ReduceScatter + AllGather 组合而成的）

{% include figure.liquid path="assets/img/all-collectives.png" class="img-fluid" %}

* 上述每一种操作的通信开销和耗时**都不依赖于该轴上的设备数量（只要处于带宽受限区间）**，而仅仅取决于输入数组的数据量和链路带宽。对于单向环上的 AllGather / ReduceScatter：

$$T_{\text{comm per AllGather or ReduceScatter}} = \frac{\text{Data volume}}{\text{bandwidth}} \cdot \frac{\text{Axis} - 1}{\text{Axis}}
\longrightarrow \frac{\text{Data volume}}{\text{bandwidth (bidirectional)}}$$

* AllReduce 由一次 ReduceScatter 接一次 AllGather 构成，因此开销是上述值的 2 倍；AllToAll 只需将分片沿环传递一部分路程，因此开销仅为 AllGather 的 ¼。下表总结了这四种操作：

| 操作（Operation） | 描述（Description） | 记号（Syntax） | 运行时间（Runtime） |
| :---------------- | :----------------------------------------------------------------------------------------------------------------- | :------------------------------- | :----------------------------------------------- |
| **AllGather**     | 沿某轴收集分片数组的所有分片，移除一个下标。 | $[A_X, B] \to [A, B]$            | 总字节数 / (双向 ICI 带宽 × 轴数 `num_axes`) |
| **ReduceScatter** | 沿某轴对部分和数组求和，并将其沿另一逻辑维度分片（添加一个下标）。 | $[A, B] \{U_X\} \to [A_X, B]$  | 与 AllGather 相同 |
| **AllReduce**     | 沿某轴对部分和数组求和，移除一个 { U<sub>x</sub> }。等价于 ReduceScatter 与 AllGather 的组合。 | $[A_X, B]\{U_Y\} \to [A_X, B]$ | 2 × AllGather |
| **AllToAll**      | 沿某网格轴收集（去分片）一个逻辑维度，同时将另一个逻辑维度沿该网格轴分片。 | $[A, B_X] \to [A_X, B]$          | 双向环下为 AllGather / 4 |

## 思考与练习 {#some-problems-to-work}

*以下是基于本节内容设计的一组富有启发性的练习题。我们目前不会给出所有题目的完整解答，但会尽量陆续补充更多答案。*

**问题 1 [带复制的分片]**：一个数组的分片为 $A[I_X, J, K, \ldots]$（即仅沿 $X$ 分片），设备网格为 `Mesh({'X': 4, 'Y': 8, 'Z': 2})`。请问 $A$ 在所有芯片上占用的总字节数，与单份完整数组大小的比值是多少？

{% details 点击查看解答。 %}

我们的数组仅沿大小为 4 的 X 轴分片，因此每个分片的大小为 $[I / 4, J, K, \ldots] = \text{sizeof}(A) / 4$。由于数组沿 Y 和 Z 两个轴进行了复制，所有芯片占用的总内存为 $Y \cdot Z \cdot \text{sizeof}(A)$，因此总占用与单份数组大小的比值为 $Y \cdot Z \cdot \text{sizeof}(A) / \text{sizeof}(A) = 16$。

{% enddetails %}

**问题 2 [AllGather 耗时]**：在设备网格为 `Mesh({'X': 4, 'Y': 4, 'Z': 4})` 的 TPU v4p 4×4×4 切片上，设 $B=1024$、$D=4096$ 且数据类型为 bfloat16，执行 $\text{AllGather}_X([B_X, D_Y])$ 应该耗时多久？$$\text{AllGather}_{XY}([B_X, D_Y])$$ 呢？$$\text{AllReduce}_Z([B_X, D_Y] \{U_Z \})$$ 呢？

{% details 点击查看解答。 %}

因为我们拥有一个完整的 `4x4x4` 立方体，所有三个轴上都存在环回链路，因此可用双向 ICI 带宽为 `9e10` 字节/秒。

1. 由于我们只在单个轴（$X$）上执行收集，而另一个轴（$Y$）保持分片状态，我们实际是在单个轴上收集 $2BD / Y$ 字节。*你可以把视线固定在 Y 轴的某一个分片上，此时沿 X 轴的 AllGather 看起来就像是对一个大小为原数组 1/Y 的未分片数组执行 AllGather。* 因为 TPU v4p 的双向 ICI 带宽为 `9e10` 字节/秒，耗时为 $2BD / (\text{9e10} \cdot Y) = 2 \cdot 1024 \cdot 4096 / (\text{9e10} \cdot 4) = 23 \mu s$。

2. 此时我们有两倍的可用带宽（2 个轴），但需要 AllGather 整个完整数组，因此 `T = 2BD / (2 * W) = 2*1024*4096 / (2 * 9e10) = 46us`。这远大于 4 μs 的延迟下界（每跳 1 μs），因此完全处于带宽受限区间。

3. AllReduce 的代价是 AllGather 的两倍。每台设备上的分片大小为 $2BD / (X * Y)$，因此代价约为 $4BD / (X * Y * W)$，即大约 `4 * 1024 * 4096 / (16 * 9e10) = 11.6us`。

*冷知识：* 第 (1) 问和第 (2) 问的方案实际上都不是最优的！因为该数组还在闲置的 Z 轴上进行了复制，我们可以充分利用那些空闲的链路：先“免费”地执行重分片 $[B_X, D_Y] \to [B_{XZ}, D_Y]$（每台设备只需直接丢弃自己分片的一部分即可），然后再执行 $$\text{AllGather}_{XZ}$$（或 $$\text{AllGather}_{XYZ}$$），这样在抵达完全相同的最终状态的同时，利用了更多轴的并发带宽。这能把第 (1) 问的耗时砍半至 11.5 μs，把第 (2) 问降至 31 μs——在实践中，只要从一开始就沿尽可能多的轴对数组做精细分片，就能自动获得这一收益，这也是为什么我们要尽可能细粒度地分片数组的原因之一。

{% enddetails %}

**问题 3 [延迟受限的 AllGather]**：假设我们在执行一次 $\text{AllGather}_X([B_X])$，但 $B$ 非常小（例如 128）。在设备网格为 `Mesh({'X': 4, 'Y': 4, 'Z': 4})` 的 TPU v4p 4×4×4 切片上（使用 bfloat16），这应该耗时多久？*提示：你很可能处于延迟受限区间。*

{% details 点击查看解答。 %}

在 bfloat16 下，我们的整个数组总共只占 256 字节，分摊到每台设备上只有 64 字节。由于 TPU v4p 上长度为 4 的轴带有环回链路，我们可以双向发送数据。在单向带宽为 `4.5e10` 字节/秒的情况下，单跳的数据传输时间约为 `64 / 4.5e10 ~ 0`，因此毫无疑问处于延迟受限区间。数一下跳数，双向环上只需 2 跳就能完成完整收集，因此大约 2 μs 是一个很好的估算。

{% enddetails %}

**问题 4 [矩阵乘法策略对比]**：为了计算 $X[B, D] \cdot_D Y[D_X, F] \to Z[B, F]$，我们在本节中建议先执行 $\text{AllGather}_X(Y[D_X, F])$，然后对完全复制的两个矩阵相乘（情形 2，*策略 1*）。作为替代方案，你也可以直接对局部切片执行本地乘法，即 $X[B, D_X] \cdot_D Y[D_X, F] \to Z[B, F] \{U_X\}$（情形 3，*策略 2*），然后执行 $\text{AllReduce}_X(Z[B, F] \{ U_X\})$。这两种策略各自执行了多少 FLOPs 和多少通信？哪一种更好，为什么？

{% details 点击查看解答。 %}

我们先看基线方案（*策略 1*）。如前所述，AllGather 的通信开销为 $2DF / W_\text{ici}$。拿到完全复制的数组后，总计算时间为 $2BDF / C$（其中 $C$ 为单张加速器的 FLOPs/s 算力，因为每张 TPU 都在执行相同的完整 FLOPs）。因此我们有：

$$T_\text{total (Strategy 1)} = \max\left(\frac{2BDF}{C}, \frac{2DF}{W_\text{ici}}\right)$$

相比之下，新策略（策略 2）需要对 $2BF$ 字节执行 AllReduce，其通信开销为 $4BF / W_\text{ici}$，但计算量减少为原来的 $1 / X$（因为计算也被分片了）。这意味着每卡仅执行 $2\cdot B\cdot D\cdot F / X$ 次 FLOPs，随后的 AllReduce 在 bfloat16 下通信 $$2 \cdot 2 \cdot B \cdot F$$ 字节。因此，*策略 2*（前期不做 AllGather，后期改做 AllReduce）的总耗时约为：

$$T_\text{total} = \max\left(\frac{2BDF}{X \cdot C}, \frac{4BF}{W_\text{ici}}\right)$$

现在的问题是：*这两项中哪一个更大？* 策略 (2) 处于计算受限的条件是 $D / (X \cdot C) > 2 / W_\text{ici}$，即 $D / 2X > C / W_\text{ici} \approx 2550 \rightarrow X < D / (2 * 2550)$。通常我们预期 $D \approx 8\text{k}$，这意味着大约需要 $X < 2$，这在实际中几乎不可能——因此策略 2 基本总是通信受限的。而对于基线方案（策略 1），处于通信受限的条件是 $$B < C / W_\text{ici} = 2550$$，这经常发生，但也并非总是如此。

因此，如果 $B < 2550$，两种策略都处于通信受限状态，此时：

$$T_\text{comms for Strategy 2} < T_\text{comms for Strategy 1} \Leftrightarrow \frac{4BF}{W_\text{ici}} < \frac{2DF}{W_\text{ici}}$$

这在 $D > 2B$（且 $2B < 5100$）时成立。该条件经常满足，所以在批次较小时，策略 2 有时确实更优。而当批次较大（$B > 2550$）时，策略 1 转为计算受限，此时比较的是：

$$T_\text{comms for Strategy 2} < T_\text{math for Strategy 1} \Leftrightarrow \frac{4BF}{W_\text{ici}} < \frac{2BDF}{C}$$

这等价于 $2 / W_\text{ici} < D / C$，即 $D > 2 * 2550 = 5100$，这对于大模型而言通常成立。因此，除非 $D$ 很小，否则对于大模型来说这种替代策略往往反而更快！

*那为什么我们不总是这么做呢？* 事实上在实践中我们有时确实会采用这种策略，但在真实场景里，很少会出现“矩阵乘法其中一个乘数的收缩维度沿某轴分片，而另一个乘数却完全不沿该轴分片”的情况。例如，如果我们在做 FSDP（将在[第 5 部分](../training)中详细介绍），我们会将参数沿数据维度分片，但我们的激活值*同样已经沿数据维度分片了*。因此从这个意义上讲，本题这种纯粹的情形在现实中并不常见。

{% enddetails %}

**问题 5 [最小延迟]**：假设我希望在一块 TPU v4p 4×4×4 上以尽可能低的延迟完成矩阵乘法 $A[I, J] \cdot_J B[J, K] \to C[I, K]$。假设输入可以任意分片，但最终输出必须完全复制。我应该如何分片输入？总 FLOPs 和通信时间分别是多少？

{% details 点击查看（部分）解答。 %}

这里我们不给出完整解答，先列出最有可能胜出的四种候选方案：

1. $A[I_{XYZ}, J] \cdot B[J, K]$ + 末尾执行 AG（AllGather）
2. $A[I, J] \cdot B[J, K_{XYZ}]$ + 末尾执行 AG
3. $A[I, J_{XYZ}] \cdot B[J_{XYZ}, K]$ + 末尾执行 AR（AllReduce）
4. $A[I, J] \cdot B[J, K]$（完全复制）

我们当然也可以考虑把不同的逻辑轴分片到不同的网格轴上，但这不太可能改变最终代价。除了方案 (4) 之外，其余三种方案在每张 TPU 上的总 FLOPs 都相同，区别仅在于通信开销。接下来只需分别计算每种方案的通信时间并比较大小即可。简而言之（TL;DR）：方案 (1) 和 (2) 同等优秀。

{% enddetails %}

**问题 6：** 假设我们想在 TPU v5e 4×4 上执行 $A[I_X, J_Y] \cdot_J B[J_Y, K] \to C[I_X, K]$。我们需要执行什么通信操作？通信与计算各自耗时多少？

* 如果是 $A[I_X, J] \cdot_J B[J_X, K_Y] \to C[I_X, K_Y]$ 呢？这是训练中最标准的配置，结合了数据并行、张量并行和 ZeRO 分片。
* 如果是 $A[I_X, J] \cdot_J B[J, K_Y] \to C[I_X, K_Y]$ 呢？这是推理中的标准配置，我们采用纯粹的张量并行（+ 数据并行）。

**问题 7：** 一个典型的 Transformer 块包含两个权重矩阵 $W_\text{in}[D, F]$ 和 $W_\text{out}[F, D]$，其中 $F \gg D$。设批次大小为 $B$，则整个前馈块的计算为 $In[B, D] \cdot W_\text{in}[D, F] \cdot W_\text{out}[F, D]$。取 $D=8192$、$F=32768$、$B=128$，假设所有张量均为 bfloat16。假设我们在 TPU v5e 2×2 切片上运行，但假定每张 TPU 只有 300MB 可用空闲显存。应如何分片 $In$、$W_\text{in}$、$W_\text{out}$ 和 $Out$，才能在不超过显存上限的同时使总耗时最小？通信与 FLOPs 各自耗时多久？*提示：最终输出无需完全复制，但应与输入保持相同的分片方式，以便该“层”能够反复堆叠。*

{% details 点击查看（部分）解答。 %}

首先来核算显存。两个大权重矩阵各自占用 `2 * 8192 * 32768 = 536MB`；而激活值 `In` 仅占 `2 * 128 * 8192 = 2MB`（小到基本不必担心）。由于每台设备只有 300MB 空闲显存，我们显然必须对矩阵乘法进行分片：

1. $In[B_X, D] * W_\text{in}[D_{XY}, F] * W_\text{out}[F, D_{XY}] \rightarrow Out[B_X, D]$（这种方案通常称为 FSDP）
2. $In[B, D_{XY}] * W_\text{in}[D, F_{XY}] * W_\text{out}[F_{XY}, D] \rightarrow Out[B, D_{XY}]$（这种方案称为张量并行，Tensor Parallelism）

第一种方案在这里表现很差，因为我们必须先对庞大的权重矩阵执行 AllGather（或者先对激活值做处理）。第二种方案只需要在开头执行一次小激活值的 AllGather，并在末尾执行一次 ReduceScatter（比 AllReduce 更便宜）。剩下的数值计算就留作练习交给你来完成吧。

{% enddetails %}

**问题 8 [编程挑战]**：以上面的简短代码片段为模板，分配一个分片数组，并使用 `pmap` 或 `shard_map` 对 4 个核心通信原语（AllGather、AllReduce、ReduceScatter 和 AllToAll）分别进行基准测试（benchmark）。你会用到 `jax.lax.all_gather`、`jax.lax.psum`、`jax.lax.psum_scatter` 以及 `jax.lax.all_to_all`。你理解这些函数的语义吗？它们的实际耗时分别是多少？

**问题 9 [分片矩阵乘法的另一种策略？]**：在[上文](#case-2-one-multiplicand-has-a-sharded-contracting-dimension)中我们指出，当矩阵乘法只有其中一个输入沿收缩维度分片时，我们应当先对该分片矩阵执行 AllGather，再在本地完成收缩计算。你可能会想到的另一种策略是：直接执行分片矩阵乘法，再对结果执行 AllReduce（就像两个输入都在收缩维度上分片那样），即通过以下两步计算 $A[I, J_X] *_J B[J, K] \to C[I, K]$：

1. $C[I, K] \{ U_X \} = A[I, J_X] \cdot B[J_X, K]$
2. $C[I, K] = \text{AllReduce}(C[I, K] \{ U_X\})$

请回答以下问题：

1. 针对矩阵 $A[N, M]$ 和 $B[M, K]$，用显式下标写出该算法，明确说明每台设备具体执行哪些计算。假设 $A$ 以 $A[I, J_X]$ 的形式分片在 $N_D$ 台设备上，且希望输出在所有设备上完全复制。
2. 现在假设你允许最终结果不在每台设备上完全复制，而是保持分片状态（沿 $N$ 维或 $K$ 维均可）。上述算法应当如何修改？
3. 仅从通信代价来看，上述策略（第 2 问的版本，而非第 1 问）的通信开销与“先对 $A$ 执行 AllGather 再做矩阵乘法”的算法相比如何？

{% details 点击查看解答。 %}


1. 首先计算外积并将部分和存入 $$O[N, K]: o_{kj} = \sum_i a_{ki} b_{ij}$$。请注意，这里外积计算中每台设备遍历的下标 $i$ 仅覆盖驻留在该特定设备上的那一段取值。例如，若收缩轴大小为 16、设备数为 4，则在设备 0 上 $i$ 的取值范围为 `{0, 1, 2, 3}`；设备 1 上为 `{4, 5, 6, 7}`；设备 2 上为 `{8, 9, 10, 11}`；设备 3 上为 `{12, 13, 14, 15}`。随后对驻留在各设备上的 $O[N, K]$ 部分和执行 AllReduce，从而得到完整的 $O[N, K]$。
2. 第 2 步无需执行 AllReduce，改用更便宜的 ReduceScatter 即可，且可以沿任意一个轴散射：$[N, K] \{ U_X \} \to [N_X, K]$ 或 $[N, K] \{ U_X \} \to [N, K_X]$。
3. 如正文所述，在吞吐受限区间内，AllGather 与 ReduceScatter 的通信代价相同，均正比于被处理的完整矩阵大小。因此，在“先收集再相乘”算法中，通信代价与 $NM$ 成正比（因为我们对 $A$ 执行 $\text{AllGather}$）；而在“先相乘再归约散射”算法中，通信代价与 $NK$ 成正比（因为我们对 $O$ 执行 ReduceScatter）。故两种算法的通信开销之比为 `M/K`。

{% enddetails %}

**问题 10：玩转 AllToAll：** 在上面的汇总表中，我们提到 AllToAll 的耗时比 AllGather 或 ReduceScatter 低 4 倍（在吞吐受限区间内）。本题将带你一步步看清这个 4 倍因子从何而来，并探究如果只有单向 ICI 链路而非双向 ICI 链路，这一比例会发生怎样的变化。

1. 先从单向链路情形入手。假设我们有 *D* 台设备组成环形拓扑，想对一个 $N \times N$ 的矩阵 $A[I_X, J]$（为简便起见设 $D$ 整除 $N$）执行 AllGather 或 ReduceScatter。请描述这两种集合通信中的通信过程，并计算在整个算法运行期间，流经**单条** ICI 链路的标量（浮点数或整数）总数。
2. 现在考虑单向 ICI 情形下的 AllToAll。与 AllGather 相比，该算法有何不同？请计算此算法中流经单条 ICI 链路的标量总数。
3. 你应该会发现第 (1) 问与第 (2) 问的答案之比是一个非常简洁的数字。请用通俗的语言解释这个因子来自哪里。
4. 现在引入双向通信。这对 AllGather 所需的总时间有何影响？
5. 引入双向通信对 AllToAll 所需的总时间又有何影响？
6. 最后，简洁地解释为什么在双向环中 AllGather 与 AllToAll 的耗时之比为 4。

{% details 点击查看解答。 %}

(1) **解析：** 过程非常直接：在算法的每一步中，每台设备都会向其最近邻发送矩阵的一条单分片“长条”（总计包含 $$\frac{N}{D} \times N$$ 个元素）。这一过程重复执行 $$D-1$$ 次，因为每个分片都需要传递给除起点设备以外的所有其他设备。因此，总计有 $$\frac{N^2(D-1)}{D}$$ 个标量由每台设备发出——也就是说流经单条 ICI 链路。

**答案：** $$N^2 (1-\frac{1}{D})$$，当 $$D >> 1$$ 时简写为 $$N^2$$。

(2) **解析：** 从通信视角看，AllToAll 与 AllGather 的核心区别在于：在 AllToAll 中，驻留在某台设备上的完整分片并不需要发送给所有其他设备。想象某台设备（称为设备 0）上存储的分片为 $$[A, B, C, D]$$（这里 $A, B, C, D$ 都是子矩阵，我们以 4 台设备的环为例说明）。其中子矩阵 $$A$$ 原地保留无需发送；子矩阵 $$B$$ 最终要去往设备 1；子矩阵 $$C$$ 要去往设备 2；子矩阵 $$D$$ 要去往设备 3。因此在算法第 1 步，设备 0 将 $$B$$、$$C$$ 和 $$D$$ 发给设备 1；第 2 步，设备 1 将 $$C$$ 和 $$D$$ 继续转发给设备 2；最后一步，设备 2 只需将 $$D$$ 发给设备 3。整个过程中传输的元素总数为 $$(\text{size of A/B/C/D}) * (3 + 2 + 1)$$。在一般情形下，每个子块 A/B/C/D 的大小为 $$\frac{N^2}{D^2}$$，而 $$(3 + 2 + 1)$$ 这一项变为 $$((D-1) + (D-2) + \ldots + 1)$$，即 $$\frac{(D)(D-1)}{2}$$。因此流经单条 ICI 链路的总元素数为 $$\frac{N^2(D-1)}{D \times 2}$$。

**答案：** $$\frac{N^2}{2}(1-\frac{1}{D})$$，当 $$D >> 1$$ 时简写为 $$\frac{N^2}{2}$$。

(3) **解析：** 该比值正好是 $$\frac{1}{2}$$，也就是说在单向环拓扑上，AllToAll 的开销是 AllGather / ReduceScatter 的一半。回顾上述推导，根源在于：AllGather 中我们每次都传递同样大小的整块，共传 $$(D-1)$$ 次，即求和式为 $$ \text{tiny block size} * (D + D + D + \ldots + D)$$；而 AllToAll 中的求和式则是 $$\text{tiny block size} * (D + D-1 + D-2 + \ldots + 1)$$。因此这个 2 倍因子本质上来源于等差数列求和公式 $$1 + 2 + \ldots + n = n(n+1)/2$$。

(4) **解析：** 任意单条链路需要承载的标量总数减半（变为原来的 1/2），因为在双向环中，每条“分片长条”都可以同时沿两个方向发送。

(5) **解析：** 在双向情形下，与单向情形相比我们获得了高达 **4 倍**的加速！最容易看清这一点的方法是追踪单个分片长条（比如源自设备 0 的那一条）中每一个大小为 $N^2/D^2$ 的子块的去向。不同于单向情形下需要把各个子块分别传输 $D-1, D-2, \ldots, 1$ 跳，现在我们把长条分成两半，分别向左和向右传递，最大传输距离只有 $\lfloor D/2 \rfloor$ 跳。于是每个方向的求和式变为 $$D/2 + D/2 - 1 + D/2 - 2 + \ldots = D/2 \cdot (D/2+1)/2$$，在 $$D$$ 很大时趋近于 $$D^2/8$$。将其与单向情形下的 $$D^2/2$$ 对比，便可见我们赢得了 4 倍的优势！

(6) **解析：** 在单向环中，我们已经看到 AllToAll 的耗时本来就是 AllGather 的 1/2（因为不需要把完整长条发送给所有设备）。而当我们引入双向通信时，AllToAll 获得了 4 倍加速，而 AllGather 只获得了 2 倍加速。将这两个比例相乘，就得到了我们苦苦追寻的 4 倍差距！

{% enddetails %}

<h3 class="next-section">第 3 部分到此结束！点击<a href="../transformers">这里</a>继续阅读第 4 部分（Transformer 数学）！</h3>
