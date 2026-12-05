---
layout: distill
title: "如何理解 TPU（How to Think About TPUs）"
# permalink: /main/
description: "本章全面解析 TPU 的工作原理、多芯片互联网络如何支撑分布式训练与推理，以及这些硬件特性如何影响核心算法的性能表现。GPU 读者也能从中获益良多！"
date: 2025-02-04
future: true
htmlwidgets: true
hidden: false

# Anonymize when submitting

section_number: 2

previous_section_url: "../roofline"
previous_section_name: "第 1 部分：屋顶线模型"

next_section_url: ../sharding
next_section_name: "第 3 部分：分片矩阵乘法"

bibliography: main.bib

giscus_comments: true
giscus_discussion: 4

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
  - name: 什么是 TPU？
  - name: TPU 网络互联
  - name: 核心要点总结
  - subsections:
    - name: TPU 规格参数
  - name: 实战练习题
  - name: 附录
  - subsections:
    - name: "附录 A：深入了解 TPU 内部架构"
    - name: "附录 B：脉动阵列是如何工作的？"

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

> **本章导读**：本章带你从零建立关于 TPU 硬件与集群互联的清晰心智模型。我们将自底向上剖析单颗 TPU 芯片内部的三大核心组件（MXU、VPU、VMEM）与高带宽显存（HBM），接着深入讲解支撑万卡级 Pod 的 2D/3D Torus 芯片间互联（ICI）与数据中心网络（DCN），并给出从 TPU v3 到 TPU7x 的权威硬件规格表与六道实战估算题。附录还进一步拆解了 VPU、标量核心以及脉动阵列（Systolic Array）的底层流水线机制。

<p class="announce">你可能也会喜欢阅读全新的关于 NVIDIA GPU 的<a href="../gpus">第 12 节</a>！</p>

## 什么是 TPU？

**从本质上讲，TPU 就是一个专精于矩阵乘法的计算核心（称为 TensorCore），外加紧邻其侧的高速显存堆叠（称为高带宽显存，High-Bandwidth Memory，简称 HBM）<d-cite key="tpu_paper"></d-cite>。** 如下图所示：

{% include figure.liquid path="assets/img/tpu-chip.png" class="img-fluid" caption="<b>图：</b>TPU 芯片的基本组成结构。左侧灰色方框为 TensorCore，内部包含矩阵乘法单元（MXU）、向量处理单元（VPU）和向量内存（VMEM）。" %}

你可以把 TensorCore 简单理解为一台性能极强的矩阵乘法专用机，不过它也包含一些值得留意的其他功能模块。TensorCore 内部有三个关键单元：

* **MXU（Matrix Multiply Unit，矩阵乘法单元）**是 TensorCore 的核心。在 TPU7x 上，它借助脉动阵列（Systolic Array）每 `4` 个时钟周期就能完成一次 `bf16[8,256] @ bf16[256,256] -> f32[8,256]` 矩阵乘法（详见<a href="#appendix-b-how-does-a-systolic-array-work">附录 B</a>）。
  * 在 TPU7x 的 2.2 GHz 主频下，这相当于单个 MXU 提供约 `5.8e14` bf16 FLOPs/s 的算力。每颗 TPU7x 芯片拥有 2 个 TensorCore，每个 TensorCore 包含 2 个 MXU，因此单颗 TPU7x 芯片的 bf16 总算力约为 `2.3e15` FLOPs/s。
  * TPU 还支持吞吐量更高的低精度矩阵乘法（例如，每颗 TPU7x 芯片可执行高达 `4.6e15` fp8 OPs/s）。

* **VPU（Vector Processing Unit，向量处理单元）**负责执行通用的数学运算，例如 ReLU 激活函数，或向量之间的逐元素加法和乘法。归约（Reduction，如求和）操作也在这里完成。<a href="#appendix-a-more-on-tpu-internals">附录 A</a> 提供了更详细的介绍。
* **VMEM（Vector Memory，向量内存）**是位于 TensorCore 内部、紧贴计算单元的片上暂存器（On-chip Scratchpad）。它的容量比 HBM 小得多（例如在 TPU7x 上，每颗芯片拥有 128 MiB VMEM，而 HBM 为 192 GiB），但通往 MXU 的带宽却高得多。VMEM 的作用有点像 CPU 上的 L1/L2 缓存，只不过容量更大，且由程序员显式控制。HBM 中的数据必须先拷贝到 VMEM，TensorCore 才能对其执行计算。

**TPU 做矩阵乘法快得惊人。** 这正是它的看家本领，而且它把这件事做到了极致。作为迄今为止最强大的 TPU 之一，[TPU7x](https://cloud.google.com/tpu/docs/tpu7x#system_architecture) 的单核 bf16 算力高达 `1.15e15` FLOPs/s，单芯片高达 `2.3e15` FLOPs/s。一个由 9216 颗芯片组成的完整 Pod，算力可达 21 bf16 exaFLOPs/s。这是一个*极其庞大*的数字，堪称世界上最强大的超级计算机之一——而 Google 拥有许多个这样的 Pod。<d-footnote>TPU 及其脉动阵列之所以能成为如此强大的硬件加速器，是因为矩阵乘法是少数以 $O(n^2)$ 字节的数据量换取 $O(n^3)$ 计算量的算法之一。这使得普通 ALU 很容易陷入算力瓶颈，而不必受限于内存带宽。</d-footnote>

上图中还包含 SMEM 和标量单元（Scalar Unit）等其他组件，它们用于控制流处理，我们会在<a href="#appendix-a-more-on-tpu-internals">附录 A</a> 中简要讨论，目前无需深究。另一方面，HBM 非常重要，而且概念上相当直观：

* **HBM（High Bandwidth Memory，高带宽显存）**是一块大容量高速显存，用于存放供 TensorCore 使用的张量。HBM 的容量通常在几十到数百 GB 的量级（例如 TPU7x 的 HBM 容量为 [192 GiB](https://cloud.google.com/tpu/docs/tpu7x#system_architecture)）。

  * 当计算需要用到数据时，张量会从 HBM 流式读出，经由 VMEM（见下文）送入 MXU，计算结果再从 VMEM 写回 HBM。

  * HBM 与 TensorCore（经由 VMEM）之间的带宽称为“HBM 带宽”（TPU7x 约为 7 TB/s），它决定了显存受限（Memory-Bound）型工作负载的计算速度上限。

**总体而言，所有 TPU 操作都是流水线化（Pipelined）且相互重叠（Overlapped）执行的。** 为了完成一次矩阵乘法 $X \cdot A \to Y$，TPU 首先需要将矩阵 $A$ 和 $X$ 分块从 HBM 拷贝到 VMEM，再加载进 MXU 对 8×256（来自 $X$）和 256×256（来自 $A$）的矩阵块做乘法，最后把结果逐块拷贝回 HBM。为了高效完成这一过程，矩阵乘法采用流水线方式运行，使 VMEM 的读写搬运与 MXU 的计算高度重叠。这样 MXU 就能持续满载运算，而不必停下来等待内存传输，从而让矩阵乘法保持在算力受限（Compute-Bound）而非内存受限（Memory-Bound）的状态。

下面展示一个从 HBM 读取数据并执行逐元素乘法（Elementwise Product）的例子：

{% include figure.liquid path="assets/img/pointwise-product.gif" caption="<b>图：</b>展示 TPU 上从 HBM 加载数据并执行逐元素乘法的动画。注意字节流如何以分块（Chunk）方式从显存中持续读出，部分结果又如何以流水线方式写回，而无需等待整个数组全部计算完成。" %}

矩阵乘法的执行过程与此几乎一模一样，只不过数据被送入 MXU 而非 VPU/向量单元，且读写顺序有所不同——因为同一个权重块会被复用在多个激活值块的计算上。你可以看到，数据块依次流入 VMEM，再进入向量寄存器（VREG），送往向量单元，随后回写到 VMEM 和 HBM。正如我们即将看到的，如果从 HBM 到 VMEM 的加载速度慢于向量单元（或 MXU）的算力吞吐，我们就会陷入“带宽受限（Bandwidth Bound）”状态，因为 VPU 或 MXU 处于“无米下锅”的等待状态。

<p class="takeaway"><strong>核心要点：</strong>TPU 的原理非常简单。它把权重从 HBM 加载到 VMEM，再从 VMEM 送入脉动阵列，后者每秒可执行约 290 万亿次乘加运算。HBM $\leftrightarrow$ VMEM 以及 VMEM $\leftrightarrow$ 脉动阵列之间的带宽，决定了 TPU 能够高效执行哪些计算的根本上限。</p>

**VMEM 与算术强度（Arithmetic Intensity）：** VMEM 虽然比 HBM 小得多，但它到 MXU 的带宽却高出很多。正如我们在[第 1 节](../roofline)中所见，这意味着如果某个算法能将所有输入和输出都塞进 VMEM，它就远不容易遭遇通信瓶颈。对于算术强度较低的计算而言，这一点尤其宝贵：在 TPU7x 上，VMEM 带宽大约是 HBM 带宽的 7 倍，这意味着直接从 VMEM 读写的 MXU 运算只需比使用 HBM 时低约 7 倍的算术强度，就能达到峰值算力利用率。换言之，只要能把权重放进 VMEM 而不是 HBM，我们的矩阵乘法在更小的批量大小（Batch Size）下就能达到算力受限状态；同时，那些本质上算术强度较低的算法也依然能够高效运行。唯一的难题在于 VMEM 实在太小，要装下所有数据往往颇具挑战。<d-footnote>我们有时会提到 VMEM 预取（Prefetching），指的是提前将权重加载到 VMEM 中，以掩盖矩阵乘法的数据加载开销。例如，在标准的 Transformer 中，我们有时可以在执行注意力机制（Attention）期间就把庞大的前馈网络（Feed-Forward）权重加载到 VMEM 里；如果我们原本处于显存带宽受限状态，这种做法就能隐藏权重加载的时间成本。前提是权重必须足够小，或者分片切分得足够细，以便在 VMEM 中装下完整一层的同时还能留出富余空间。</d-footnote>

{% include figure.liquid path="assets/img/tpu-bandwidth.png" class="img-fluid" %}

**一颗 TPU 芯片通常（但并非总是）包含两个共享显存的 TPU 核心，可以看作一颗算力翻倍的大型加速器**（称为“MegaCore”配置）。v4、v5 和 v6 代 TPU 均采用这种设计（TPU v7 取消了 MegaCore，转而在两个核心之间提供高带宽直连链路）。较早期的 TPU 芯片（TPU v3 及更早版本）则拥有各自独立的显存，因此被视为两颗独立的加速器。而面向推理优化的芯片（如 TPU v5e）每颗芯片则仅包含一个 TPU 核心。

{% include figure.liquid path="assets/img/cores.png" class="img-fluid img-small" %}

**多颗芯片以 4 颗为一组排布在“托盘（Tray）”上，并通过 PCIe 网络连接到一台 CPU 主机（Host）。** 这也是大多数读者最熟悉的形态——通过 Colab 或单台 TPU-VM 访问到的 4 颗芯片（在 TPU7x 上由于每颗芯片有 2 个 TensorCore，因此共有 8 个核心；不过部分旧世代会将它们合并为 4 个逻辑 MegaCore）。对于像 TPU v6e 这样的推理芯片，每台主机挂载 2 个托盘而非 1 个，但由于每颗芯片只有 1 个核心，最终同样得到 8 颗芯片 = 8 个核心。<d-footnote>在 Cloud TPU VM 上，每个托盘都作为一台独立的虚拟机（VM）暴露出来，因此单台 VM 上可见的依然是 4 个核心。</d-footnote>

{% include figure.liquid path="assets/img/pcie.png" class="img-fluid" %}

**PCIe 带宽非常有限：** 与 HBM $\leftrightarrow$ VMEM 链路类似，CPU $\leftrightarrow$ HBM 的 PCIe 连接同样存在带宽上限，制约了主机内存（Host Memory）与 HBM 之间双向加载数据的速度。例如，TPU v4 的 PCIe 单向带宽为 16 GB/s，比 HBM 慢了将近 100 倍。我们*确实*可以把数据卸载（Offload）到主机 CPU 内存中，或者从中读取，但速度并不会很快。

## TPU 网络互联

**在同一个 Pod 内部，各颗芯片通过 ICI 网络直接相连。** 在 Trillium（TPU v6e）中，ICI（Inter-Chip Interconnects，芯片间互联）将每颗芯片连接到其最近的 4 个邻居（边缘链路首尾相连构成 2D 环面，即 2D Torus），这是面向推理优化芯片的典型设计。另一方面，TPU7x 上的每颗芯片连接到最近的 6 个邻居（构成 3D 环面，即 3D Torus），从而为训练工作负载提供更高的 ICI 带宽。请注意，这些连接**不经过**宿主机 CPU，而是芯片之间的物理直连链路。

{% include figure.liquid path="assets/img/ici-wraparound.png" class="img-fluid img-small" %}

环面（Toroidal）拓扑结构将任意两个节点之间的最大跳数从 $N$ 减半为 $N / 2$，大幅提升了通信速度。TPU 还支持“扭曲环面（Twisted Torus）”配置，以类似莫比乌斯带（Möbius Strip）的方式缠绕环面，从而进一步缩短节点间的平均通信距离。

**由 ICI 互联构成的 TPU Pod 规模可以极其庞大：** TPU7x 的最大 Pod 规模（称为 **Superpod**）包含 9216 颗芯片，它由多个可重构的 `4x4x4` 芯片立方体组成<d-footnote>所谓“可重构（Reconfigurable）”，是指它们可以借助共享的光学电路交换机（Optical Circuit Switch，OCS），动态重组为任意 $4n \times 4m \times 4k$ 形状的 3D 拓扑。OCS 本质上就是带宽与 ICI 相同的可重构连接，它让我们在拼接多个立方体的同时依然能够保留环绕链路（Wraparound Link）。</d-footnote>，这些立方体之间通过可重配置的[光学环绕链路](https://arxiv.org/pdf/2208.10041)相连，从而能够拼装出超大规模的集群拓扑。

{% include figure.liquid path="assets/img/tpu-rack.png" class="img-fluid" %}

我们也可以申请更小的拓扑（例如 `2x2x1`、`2x2x2`），不过它们不带环绕连接（Wraparound）。这是一个非常关键的注意事项，因为缺少环绕连接通常会使大多数通信耗时翻倍。而任何完整立方体的整数倍（例如 `4x4x4` 或 `4x4x8`）都会通过光学交换机提供完整的环绕连接。<d-footnote>请注意，`2x2x4` 拓扑不会有任何环绕连接，因为环绕连接是由光学交换机提供的，而光学交换机只存在于完整的 `4x4x4` 立方体边界上。不过，TPU v6e 的 `8x16` 拓扑在较长的那个轴上<em>确实</em>拥有环绕连接，因为它不使用可重构光学网络。</d-footnote>

{% include figure.liquid path="assets/img/subslices.png" class="img-fluid" %}

TPU v5e 与 Trillium（TPU v6e）的 Pod 由单个 `16x16` 2D 环面构成，凡是长度为 16 的轴都具备环绕连接（也就是说 `8x16` 在长轴上拥有环绕连接）。对于这些代际的 TPU，ICI 拓扑无法突破 `16x16` 环面的上限，但不同 Pod 之间仍然可以通过连接各台 TPU 主机的标准数据中心网络（Data-Center Networking，DCN）相互通信。同样地，我们也可以申请更小的拓扑，只是长度 $<16$ 的维度上没有环绕连接。

{% include figure.liquid path="assets/img/more-subslices.png" class="img-fluid" %}

**这种最近邻（Nearest-Neighbor）直连架构，正是 TPU 与 GPU 之间的核心差异之一。** GPU 通常采用分层交换机架构，在任意两颗 GPU 之间近似提供点对点连接，而不是像 TPU 那样依赖局部邻居直连。通常情况下，单节点内的 GPU（例如 H100 为 8 卡，B200 NVL72 可达 72 卡）彼此直连，而更大规模的集群则需要在任意两颗 GPU 之间经过 $O(\log(N))$ 跳交换机。一方面，这意味着 GPU 只需极少的跳数就能向任意节点发送任意数据；但另一方面，TPU 成本要低得多（因为 NVLink 交换机非常昂贵），布线更加简洁，而且由于每颗设备的链路数量与带宽均为常数，它可以轻松扩展到超大规模的拓扑。更多细节请参阅[此处](../gpus#networking)。

**ICI 相对于 DCN 非常快，但与 HBM 带宽相比仍然较慢。** 例如，单颗 [TPU7x](https://cloud.google.com/tpu/docs/tpu7x#system_architecture) 芯片具备：

* 每芯片 `7.4e12` bytes/s（7380 GB/s）的 HBM 带宽。
* 每芯片 `1.2e12` bytes/s（1200 GB/s）的双向（Bidirectional）ICI 总带宽，即每个轴向 `4e11` bytes/s（400 GB/s）。<d-footnote>TPU 的 ICI 链路带宽会根据具体执行的通信操作略有差异。一般而言，直接使用本文档中给出的数值即可，无需过度纠结。</d-footnote>
* 每芯片 `1.25e10` bytes/s（12.5 GB/s）的 DCN（出站，Egress）带宽。

这意味着，当我们把模型拆分到多颗芯片上运行时，必须格外小心，避免让较慢的跨设备通信拖累 MXU 成为瓶颈。

**多切片训练（Multi-slice Training）：** 一组通过 ICI 相互连接的 TPU 称为一个**切片（Slice）**。不同的切片之间可以通过 DCN 互联，例如将分布在不同 Pod 上的切片连接起来协同训练。由于 DCN 比 ICI 慢得多，我们应当尽量减少计算等待 DCN 数据的时间。DCN 是主机到主机（Host-to-Host）的网络，因此要通过 DCN 把缓冲区数据从一颗 TPU 传到另一颗 TPU，必须先经由 PCIe 传给本地主机，再从网卡发出（Egress）经网络送达目标主机（Ingress），最后再经由 PCIe 写入目标芯片的 HBM。

## 核心要点总结

* TPU 的架构非常简洁，在大多数场景下都可以将其抽象为一个矩阵乘法单元，分别连接着极快的显存（HBM）、相当快的片间直连网络（ICI），以及相对较快的数据中心网络（DCN）。

* 通信性能受限于各级网络带宽，按速度从快到慢依次为：
  * **HBM 带宽**：位于 TensorCore 与其配套 HBM 之间。
  * **ICI 带宽**：位于一颗 TPU 芯片与其最近的 4 个或 6 个邻居之间。
  * **PCIe 带宽**：位于 CPU 主机与其挂载的芯片托盘之间。
  * **DCN 带宽**：位于多台 CPU 主机之间（通常用于连接未通过 ICI 直连的主机）。

* **在同一个切片内，TPU 仅通过 ICI 与其最近邻芯片相连。** 这意味着切片内相距较远的芯片之间进行 ICI 通信时，数据必须逐跳转发，途经中间的芯片。

* **权重矩阵的两个维度都必须填充（Pad）到 256 的倍数**（在 TPU v6e 之前的代际中为 128 的倍数），才能充分填满 MXU（事实上，较小的轴也会被填充至 256）。

* **低精度矩阵乘法通常更快。** TPU v6e 执行 int8 / int4 矩阵乘法的速度分别是 bfloat16 的 2 倍 / 4 倍；TPU7x 执行 fp8 矩阵乘法的算力是 bfloat16 的 2 倍。VPU 运算则仍以 fp32 或 bf16 执行（不过 TPU v6e 之前的代际仅支持 fp32 的 VPU 运算）。

* 为了不让通信拖慢 TPU 计算单元，我们必须**确保每条通信通道上传输的数据量与其带宽速度成正比**。

### TPU 规格参数

以下是各代 TPU 芯片的具体硬件参数：

| 型号 | Pod 规模 | 单主机拓扑 | 单芯片 HBM 容量 | 单芯片 HBM 带宽 (bytes/s) | 单芯片算力 (bf16 FLOPs/s) | 单芯片算力 (int8 FLOPs/s) |
| :----------------------------------------- | :------: | :-------: | :---------------: | :-------------------: | :-----------------: | :-----------------: |
| <span class="nowrap-header">TPU v3</span>  |  32x32   |    4x2    |       32GiB       |        9.0e11         |       1.4e14        |       1.4e14        |
| <span class="nowrap-header">TPU v4p</span> | 16x16x16 |   2x2x1   |       32GiB       |        1.2e12         |       2.75e14       |       2.75e14       |
| <span class="nowrap-header">TPU v5p</span> | 16x20x28 |   2x2x1   |       96GiB       |        2.8e12         |       4.59e14       |       9.18e14       |
| <span class="nowrap-header">TPU v5e</span> |  16x16   |    4x2    |       16GiB       |        8.2e11         |       1.97e14       |       3.94e14       |
| <span class="nowrap-header">TPU v6e</span> |  16x16   |    4x2    |       32GiB       |        1.6e12         |       9.20e14       |       1.84e15       |
| <span class="nowrap-header">TPU7x</span>   | 4x4x576  |   2x2x1   |      192GiB       |        7.4e12         |       2.31e15       |       4.61e15 (fp8) |

“单主机拓扑（Host size）”指的是连接到同一台 CPU 主机的 TPU 芯片排列方式（例如，TPU v5e 的单台 CPU 主机以 4x2 拓扑连接着 8 颗 TPU 芯片）。关于最新一代芯片的更多信息，请参阅 [TPU7x 文档](https://docs.cloud.google.com/tpu/docs/tpu7x)。以下是片间互联（ICI）带宽数据：

| 型号 | 单链路单向 ICI 带宽 (one-way, bytes/s) | 单链路双向 ICI 带宽 (bidi, bytes/s) |
| :---------- | :----------------------------: | :-------------------------: |
| **TPU v3**  |             1.0e11             |           2.0e11            |
| **TPU v4p** |             4.5e10             |           9.0e10            |
| **TPU v5p** |             9.0e10             |           1.8e11            |
| **TPU v5e** |             4.5e10             |           9.0e10            |
| **TPU v6e** |             9.0e10             |           1.8e11            |
| **TPU7x**   |             9.0e10             |           1.8e11            |

我们同时列出了单向（One-way / Unidirectional）带宽和双向（Bidi / Bidirectional）带宽：单向带宽更贴近物理硬件定义，而双向带宽在涉及完整环形通信（Ring）的公式中出现得更为频繁。<d-footnote>所谓双向（Bidi / Bidirectional）带宽，指的是单条链路在两个方向上合计能传输的总字节数；或者等价地说，在假设能充分利用两条相邻链路的前提下，单颗 TPU 沿某一特定轴向外发送的总字节速率。当该轴上存在完整的环（即具备环绕连接）时，这一条件成立：对于推理芯片，需要该轴长度为完整的 16；对于训练芯片（v*p），需要该轴长度为 4 的倍数。我们更常使用双向带宽，因为它在双向通信的估算公式中频繁出现。</d-footnote>

PCIe 带宽通常约为每颗 TPU `1.6e10` bytes/s（TPU v6e 为 `3.2e10`），而 DCN 带宽通常约为每颗 TPU `6.25e9` bytes/s（TPU v6e 和 TPU7x 为 `12.5e9`，TPU v5e 为 `3.125e9`）。

<div class="interactive-widget" data-widget="tpu-mesh"></div>

## 实战练习题

这些硬件数字乍看可能有些枯燥，但它们能让你迅速对模型性能做出基础的屋顶线（Roofline）估算。下面让我们通过几道练习题来体会它们的威力。你将在第 3 部分看到更多实战案例。

**问题 1 [估算大语言模型采样延迟下界]：** 假设你想对一个以 bf16 存储、参数量为 200B 的大语言模型进行采样推理，该模型被切分在 32 颗 TPU v6e 芯片上。将所有参数从 HBM 加载到脉动阵列中需要多长时间？*提示：使用上表中的规格数据。*

{% details 点击查看解答 %}

**解答：** 我们需要在 32 颗芯片上总共加载 `sizeof(bf16) * 200e9 = 400e9` 字节，即每颗芯片加载 `12.5e9` 字节。每颗 TPU v6e 芯片的 HBM 带宽为 `1.6e12` bytes/s，因此加载耗时约为 7.8 ms。

这个结论非常酷，因为*它给出了该模型采样延迟的一个合理下界*。每一步采样都需要把全部参数从 HBM 中读取一遍，因此单步耗时不可能低于 7.8 ms。在工程实践中，当批量大小（Batch Size）较小时，实际延迟非常接近这一理论下界。

{% enddetails %}

**问题 2 [TPU Pod 规模核算]：** 考虑一个完整的 TPU v5e Pod。它总共有多少台 CPU 主机？有多少个 TPU TensorCore？整个 Pod 的总 FLOPs/s 是多少？总 HBM 显存容量是多少？请对一个完整的 TPU v5p Pod 重复同样的计算。

{% details 点击查看解答 %}

**解答：** 对于 TPU v5e，完整 Pod 的拓扑为 `16x16`，每台主机管理一个 `4x2` 的切片，因此主机总数为 `16*16 / 8 = 32` 台。TPU v5e 每颗芯片只有 1 个核心，因此共有 256 个 TensorCore。整个 Pod 的 bf16 总算力为 `16*16*2e14 = 5.1e16` FLOPs/s。每颗芯片拥有 16 GiB HBM，因此总显存容量为 `256 * 16 = 4 TiB`。

对于完整的 TPU v5p Pod，共有 `16x20x28` 颗芯片，每台主机管理 `2x2x1` 的芯片，因此主机总数为 `(16*20*28) / (2*2) = 2,240` 台。TPU v5p 每颗芯片有 2 个 TensorCore，因此共有 `8960 * 2 = 17,920` 个核心。整个 Pod 的 bf16 总算力为 `8960 * 4.59e14 = 4.1e18` FLOPs/s。每颗芯片拥有 96 GiB HBM，因此总显存容量为 `8960 * 96 = 840 TiB`。

{% enddetails %}

**问题 3 [PCIe 场景下的算术强度阈值]：** 假设我们不得不把一个庞大的权重矩阵 $A$（类型为 $\text{bf16}[D, F]$）和一批激活值 $x$（类型为 $\text{bf16}[B, D]$）存放在主机 DRAM 中，并希望将它们相乘。该任务运行在单台主机上，使用挂载其上的单颗 TPU v6e 芯片。你可以假设 $B \ll D$ 且 $F = 4D$（在后续章节中我们会看到为什么这些假设非常合理）。为了在 PCIe 传输下依然保持算力受限（FLOPs-bound），所需的最小批量大小 $B$ 是多少？假设 PCIe 带宽为 `1.6e10` bytes/s。

{% details 点击查看解答 %}

**解答：** 我们需要执行 $2BDF$ 次浮点运算，而单颗 TPU v6e 芯片的算力为 `9.2e14` FLOPs/s，因此计算耗时为 $2BDF / 9.2e14$ 秒。数据搬运方面，我们需要从主机 DRAM 加载 $2DF + 2BD$ 字节，并将 $2BF$ 字节写回主机 DRAM。由于瓶颈在于 PCIe 传输速度，往返 TPU 的数据搬运需要 $2 \cdot (BD + DF + BF) / 1.6e10$ 秒。假设所有权重加载都能与计算完全重叠，为了让计算耗时大于权重加载耗时，我们需要满足 $2BDF / 9.2e14 > 2 \cdot (BD + DF + BF) / 1.6e10$。利用 $B \ll D$ 和 $F = 4D$ 的假设化简，可得

$$\frac{8BD^2}{9.2 \times 10^{14}} > \frac{8D^2}{1.6 \times 10^{10}}$$

即

$$B > \frac{9.2 \times 10^{14}}{1.6 \times 10^{10}} \simeq 57{,}500$$

{% enddetails %}

**问题 4 [通用矩阵乘法延迟分析]：** 假设我们要将一个形状为 `int8[16384, 4096]` 的权重矩阵与一个形状为 `int8[B, 4096]` 的激活值矩阵相乘，其中 $B$ 为未知的批量大小。我们先从单颗 TPU v5e 芯片入手。

1. 作为 $B$ 的函数，这次矩阵乘法需要多长时间？*提示：分别计算从 HBM 加载数组所需的时间，以及实际执行矩阵乘法所需的时间，看看哪一项构成了瓶颈。*
2. 如果我们改为直接在 VMEM 中运行这一运算，作为 $B$ 的函数它又需要多长时间？

{% details 点击查看解答 %}

**解答：** (1) 我们需要执行的总操作数为 $2 \cdot 4096 \cdot 16384 \cdot B = 1.3 \times 10^{8} \cdot B$。因此计算耗时为 $T_{\text{math}} = (1.3 \times 10^{8} \cdot B) / 3.94 \times 10^{14}$ 秒。数据搬运方面，我们需要从 HBM 向 VMEM 加载 $16384 \cdot 4096 + 4096 \cdot B$ 字节，并将 $16384 \cdot B$ 字节从 VMEM 写回 HBM，因此通信耗时为 $T_{\text{comms}} = (6.7 \times 10^{7} + 2 \times 10^{4} \cdot B) / 8.2 \times 10^{11}$ 秒。假设通信与计算尽可能完全重叠，整个矩阵乘法的总耗时大约为

$$\max\{T_{\text{math}}, T_{\text{comms}}\} = \max\left\{\frac{1.3 \times 10^{8} \cdot B}{3.94 \times 10^{14}}, \frac{6.7 \times 10^{7} + 2 \times 10^{4} \cdot B}{8.2 \times 10^{11}}\right\}$$

当 $\frac{6.7 \times 10^{7} + 2 \times 10^{4} \cdot B}{8.2 \times 10^{11}} < \frac{1.3 \times 10^{8} \cdot B}{3.94 \times 10^{14}}$，即等价于 $B > 267$ 时，运算进入算力受限（FLOPs-bound）区间。这个数值比我们在[第 1 节](../roofline)中推导的 240 略大一些，因为这里我们完整计入了 $D$ 和 $F$ 带来的输入/输出访存影响。

(2) 如果改为从 VMEM 加载，假设 VMEM 到 MXU 的带宽是 HBM $\leftrightarrow$ VMEM 带宽的 22 倍，那么数据加载公式中的分母会从 `8.2e11` 提升至 `1.80e13`，由此算得临界批量大小为 $B > 11$。请注意，在实际运行中，我们无法将全部 VMEM 带宽都专用于加载权重矩阵，因此实际临界值会更接近 20。

{% enddetails %}

**问题 5 [ICI 带宽与跳数延迟]：** 假设我们有一个 TPU v5e 的 `4x4` 切片，需要将一个类型为 `bf16[8, 128, 8192]` 的数组从 `TPU{0,0}` 发送到 `TPU{3, 3}`。已知 TPU v5e 的单跳（Per-hop）延迟为 $1\mu s$。

1. 第一个字节最快多久能到达目的地？
2. 整个数组传输完成总共需要多长时间？

{% details 点击查看解答 %}

**解答：** TPU v5e 采用 2D 互联拓扑。因为我们只有一个 `4x4` 切片（没有任何一个轴的长度达到 16），所以不存在环绕连接。由此可知，目标芯片有两个端口可以接收数据，源芯片同样有两个端口可以发送数据。待传输的总数据量为 `2 * 8 * 128 * 8192 = 1.7e7` 字节。我们可以同时从两个端口并行发送（即一半数组向右发送，另一半向下发送），从而获得 `2 * 4.5e10 = 9e10` bytes/s 的有效带宽，这意味着传输全部字节大约需要 `1.7e7 / 9e10 = 188us`（假设受限于带宽）。在没有环绕链路的 `4x4` 切片中，芯片 $(0, 0)$ 到芯片 $(3, 3)$ 之间相隔 6 跳。由于每跳延迟约为 $1\mu s$，第一个字节大约在 `6us` 后到达；而最后一个字节离开源芯片后同样需要跨越这 6 跳，因此总传输时间约为 `188 + 6 = 194us`（一般而言，延迟项与带宽项是相加的，尽管在这里延迟只是很小的修正项）。

{% enddetails %}

**问题 6 [综合挑战题，较难]：** 假设你有一个大型矩阵 **A**（类型为 `int8[128 * 1024, 128 * 1024]`），它均匀地分片存储在 TPU v5e `4x4` 切片各芯片对应的主机 DRAM 中。现在你想把整个数组汇总拷贝到 `TPU{0, 0}` 上，并与一个形状为 `bf16[8, 128 * 1024]` 的向量相乘。整个过程需要多长时间？*提示：使用上文给出的硬件参数。*

{% details 点击查看解答 %}

**解答：** 首先梳理一下需要执行的操作。我们的数组总大小约为 16 GB。从前文表格可知，TPU v5e 的单台主机拓扑为 `4x2`，因此 `4x4` 切片包含 2 台主机。由于数组均匀分片，每台主机各自持有 1/2 的数组，即 8 GB。要将这些分片全部汇集到 `TPU{0,0}`，我们有两种方案：

1. 先通过 DCN 将数据汇聚到同一台主机，再通过 PCIe 将完整的未分片数组加载进 HBM。
2. 先将各自分片通过 PCIe 加载到对应的各颗 TPU 上，再通过 ICI 执行汇聚（Gather），最后在 `TPU{0,0}` 上完成矩阵乘法。

显然方案 (2) 优越得多。相比 ICI，DCN 非常缓慢；而且我们也更愿意通过多条 PCIe 链路并行加载大数组，而不是仅靠少数几条（主机 0 上的 8 条）。下图展示了系统的局部结构。正如前文所述，请注意所有 TPU 芯片之间均由 ICI 连接邻居（即便跨主机也是如此），每颗 TPU 通过 PCIe 连接到各自的 CPU 主机，而主机之间通过 DCN 互联。

{% include figure.liquid path="assets/img/challenge-problem.png" class="img-fluid img-small" caption="实际上每颗芯片都拥有各自通往主机的独立 PCIe 链路，为清晰起见图中仅绘制了一条。" %}

现在让我们逐项估算各个阶段的耗时：

1. **PCIe 加载**：我们将 16 GB 的分片数据通过 16 条 PCIe 链路并行加载，每条链路带宽为 `1.6e10` bytes/s，因此耗时约为 63 ms。

2. **ICI 拷贝**：此时每颗 TPU 上各持有 16 GB / 16 = 1 GB 的数组数据。TPU v5e 单条 ICI 链路的*双向*带宽为 `9e10` bytes/s，从上图可以看到，在此拓扑下 `TPU{0,0}` 在 4 条 ICI 链路中仅使用了 2 条。由于 `TPU{0,0}` 需要沿 2 个轴向以每链路 `4.5e10` bytes/s 的速率接收总计 15 GB 的数据，我们可以给出通信耗时的下界：`15e9 / (4.5e10 * 2) = 167ms`。在实践中，由于流量负载高度不均，可能难以刚好跑满这一理论下界，但实际耗时大概率在 2 倍以内。正如你将在第 3 节看到的，执行一次完整的 AllGather 耗时也大致为 `16e9 / (4.5e10 * 2)`，因此这一估算已经非常接近最优值。

3. **HBM $\rightarrow$ MXU 加载**：为了完成最终的矩阵乘法，我们需要将这 `16e9` 字节连同 bf16[8, 128 \* 1024] 数组（另加 2 MB，可忽略不计）一起通过 HBM 带宽加载进 MXU，耗时为 `16e9 / 8.2e11 = 20ms`。

4. **FLOPs 计算**：总共需要执行 $$2 \cdot 8 \cdot 128 \cdot 1024 \cdot 128 \cdot 1024 = 2.7 \times 10^{11}$$ 次浮点运算；由于单颗芯片的 bf16 算力为 `1.97e14` FLOPs/s，计算耗时仅为 1.4 ms。

总耗时的上界是上述各项时间之和；不过由于 TPU 通常能够将这些操作重叠执行，我们可以把它看作一个由最慢环节决定瓶颈的流水线问题。在这一假设下，总耗时至少为 167 ms，考虑到实际重叠并非完美，最终时间很可能更接近 200 ms。

{% enddetails %}

<h3 class="next-section">第 2 部分到此结束！如需阅读涵盖分片策略与跨 TPU 通信的第 3 部分，请<a href="../sharding">点击这里</a>。</h3>

## 附录

### 附录 A：深入了解 TPU 内部架构 {#appendix-a-more-on-tpu-internals}

下面我们将更深入地探讨 TPU 的内部运行机制。除非另有说明，以下规格参数均以 TPU7x 为准。

### VPU

VPU 是 TPU 的向量算术核心。它由一个二维 SIMD 向量引擎（即 **VPU** 本体，负责执行如 `vadd` 向量加法、`vmax` 逐元素取最大值等算术指令）和一组为 VPU 与 MXU 存放数据的向量寄存器（**VREGs**）组成。

**VREGs：** 每个 TPU7x 核心配备 64 个 32 位 VREG（TPU v4 为 32 个），单个核心的 VREG 总容量约为 `64 * 8 * 128 * 4 = 256kB`（整颗芯片由于有两个核心，总容量翻倍）。TPU7x 每个时钟周期最多可以从 VMEM 读取 3 个寄存器并向 VMEM 写入 2 个寄存器，但总读写操作上限为 4 次，因此组合方式只能是“3 读 + 1 写”或“2 读 + 2 写”。

对于以 float32 为输入的程序，VREG 中的每个 32 位字（Word）恰好存放一个 float32 元素。而在处理更低精度的数据类型时，多个元素可以被**打包（Packed）**进同一个 32 位字中，从而更高效地利用 VMEM 和 VREG；某些指令也要求其操作数必须以这种打包格式存放。

**VPU：** VPU 是一个形状为 `(8, 128)` 的二维向量算术单元，其中大小为 128 的维度称为通道轴（Lane Axis），大小为 8 的维度称为子通道轴（Sublane Axis）。在 TPU7x 上，每个 `(lane, sublane)` 位置都包含 4 个彼此独立的标准浮点 ALU。VPU 的每个 ALU 都能在单个周期内发射大多数算术指令（例如 `vadd` 向量加法），指令延迟为 2 个周期；也就是说，在 TPU7x 上，每个周期可同时对 VREG 中的 4 对 f32 数值执行加法运算。一条典型的 VPU 指令形如 `{v2 = vadd.8x128.f32 v0, v1}`，其中 `v0` 和 `v1` 为输入 VREG，`v2` 为输出 VREG。所有代际 TPU 的 ALU 均支持一系列逐元素整数、按位和逻辑运算；此外，TPU v6e 和 TPU7x 还支持直接对打包后的 bfloat16 VREG 执行逐元素算术运算。

所有通道（Lane）和子通道（Sublane）每个周期都以纯粹的 SIMD 方式执行同一条指令流，但每个 ALU 可以执行不同的操作。因此，我们可以在单个周期内同时处理 1 条 `vadd` 和 1 条 `vsub`，每条指令各自读取两个完整的 VREG 并将结果写入第三个 VREG。

**随堂小测 [计算 VPU 吞吐量]：** 根据上述信息，计算一颗 TPU7x 的 VPU 每秒能执行多少次向量浮点运算（FLOPs/s）。已知 TPU7x 的主频约为 2.2 GHz。

{% details 点击查看解答 %}

*解答*：每个时钟周期，每个核心可在 `8 * 128` 个 ALU 位置上并行执行 4 条向量指令。这意味着单核每周期可执行 `8 * 128 * 4` 次浮点运算，即 `8 * 128 * 4 * 2.2e9 = 9e12 FLOPs/s`（对于 bfloat16 则为 `1.8e13 FLOPs/s`，因为打包后的 bfloat16 VREG 包含的元素数量是 float32 VREG 的两倍）。请注意，这一数值远小于单核约 `1.2e15` 的 MXU 算力（在 bfloat16 下相差约 64 倍）。

{% enddetails %}

**归约操作（Reductions）：** 一般而言，沿子通道（Sublane）维度进行通信或归约比跨通道（Lane）维度容易得多。例如，VPU 支持通道内混洗（Intra-lane Shuffle）操作，只需约 1 个时钟周期就能沿长度为 8 的轴进行循环移位。利用这一点可以非常高效地完成子通道维度的归约（只需依次移位 4、2、1 位并执行 3 次逐元素加法即可）。

相比之下，跨通道（Cross-lane）归约要困难得多，需要动用一个名为 XLU（Cross Lane Unit，跨通道单元）的独立硬件模块，它的速度较慢且开销相当高。

**与 GPU 的对比：** 对于熟悉 NVIDIA GPU 的读者来说，VPU 中的每个 ALU 类似于一个 CUDA Core，而单个 VPU 通道（Lane）则类似于一个“线程束调度器（Warp Scheduler）”——即通常由 32 个执行 SIMD 算术运算的 CUDA Core 组成的集合。通道内的归约相当轻松，但一旦需要跨通道交换数据，就必须至少途经 VMEM / XLU / SMEM，速度会慢得多。更多对比请参见 [GPU 章节](../gpus)。

### 标量核心（Scalar Core）

标量核心（Scalar Core）是 TPU 的控制单元。它负责取指、派发所有指令、发起从 HBM 到 VMEM 的数据传输，也可以被编程用于执行标量元数据（Metadata）计算。由于标量核心是单线程的，一个附带影响是 TPU 的每个核心在每个时钟周期最多只能发起一条 DMA 请求。

为了让你对这种比例有更直观的认识：单个标量核心要统一调度一整套 VPU（包含 4096 个 ALU）、2 个 MXU、2 个 XLU 以及多个 DMA 引擎。这种极高比例的“算力 / 控制逻辑”配置正是 TPU 硬件高能效的源泉，但同时也限制了它执行复杂数据依赖型向量化（Data-dependent Vectorization）的能力。

### 附录 B：脉动阵列（Systolic Array）是如何工作的？ {#appendix-b-how-does-a-systolic-array-work}

TPU MXU 的核心是一个 `256x256` 的脉动阵列（在 TPU v6e 之前的代际中为 `128x128`）。当流水线完全饱和时，该脉动阵列每 4 个时钟周期<d-footnote>MXU 可以每 4 个周期加载 8 行 `f32` 输入并将其转换为 `bf16`，或者每 8 个周期加载 16 行 `bf16` 输入。无论哪种方式，平均吞吐量都相当于每 4 个周期处理 8 行 `bf16` 输入。</d-footnote>（TPU v6e 之前为每 8 个周期）可执行一次 `bf16[8,256] @ bf16[256,256] -> f32[8,256]`<d-footnote>如果你不熟悉这种记法，它的意思是：将一个元素为 bfloat16 的 `8x256` 矩阵与一个元素为 bfloat16 的 `256x256` 矩阵相乘，并将结果存入一个元素为 float32 的 `8x256` 矩阵中。</d-footnote> 矩阵乘法。

* 脉动阵列的本质是一个二维的 `256x256`（`=65,536`）ALU 网格，网格中的每个单元都能执行一次乘加（Multiply-Add）运算。
* 权重（**W**，即 `256x256` 输入，称为右操作数 RHS）从上方自顶向下流入，而输入激活值（**X**，即 `8x256` 输入，称为左操作数 LHS）从左侧自左向右流入。

下面是一段简化动画，演示了一组权重（蓝色）与一组激活值（绿色）相乘的过程。你会注意到，权重（RHS）首先沿对角线方向部分载入阵列，接着激活值也沿对角线方向依次送入。在下图的每一帧中，所有重叠的绿色和蓝色单元相乘，将乘积与从上方传入的部分和（Residual）相加，然后再将累加结果向下传递一格。

{% include figure.liquid path="assets/img/systolic-array.gif" %}

下面这个更完整的动画展示了计算结果是如何从阵列底部持续流式输出的：

{% include figure.liquid path="assets/img/systolic-array2.gif" class="img-small" %}

下图展示了如何在多个 RHS 和 LHS 矩阵块之间实现连续流水线化：

{% include figure.liquid path="assets/img/systolic-array-pipelining.png" class="img-fluid" %}

在最初载入权重（RHS）和激活值（LHS）时，会产生一段初始流水线气泡（Pipeline Bubble）。度过这个初始气泡后，后续新的输入和权重就可以无缝衔接送入，不再产生额外的气泡。

这里还有一段略显粗糙的动画，展示了 `bf16[2, 3] x bf16[3, 3]` 矩阵乘法——你可以把它想象成一个 `2x3` 权重矩阵与 batch 为 1、特征维度为 3 的输入激活值相乘。相比前面几张幻灯片，这里的方向旋转了一下，结果是向右流出而不是向下流出，但依然可以大致看出其内部结构。

{% include figure.liquid path="assets/img/systolic-array-bad.gif" class="img-small" %}

借助高效的流水线机制，我们可以对大型矩阵执行乘法，而不会引入过大的流水线气泡。即便如此，矩阵的维度必须大于 MXU 的单边尺寸（128×128 或 256×256）这一点依然至关重要。自 TPU v3 起，部分 TPU 配备了多个 MXU——TPU v3、TPU v6e 和 TPU7x 为 2 个，而 TPU v4/v5 为 4 个——因此我们需要确保分块（Tiling）尺寸大于 `256（旧代际为 128）× MXU 数量`。[这里](https://www.youtube.com/watch?v=sJltBQ4MOHA)有一段很棒的演示动画。

[这篇博客文章](https://fleetwood.dev/posts/domain-specific-architectures#google-tpu)中也提供了另一段非常出色的动画，演示了固定权重矩阵在脉动阵列上的乘法执行过程。
