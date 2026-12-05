---
layout: distill
title: "关于 Transformer 推理的一切（All About Transformer Inference）"
# permalink: /main/
description: "对 Transformer 执行推理与训练截然不同，部分原因在于推理引入了一个全新的关键因素：延迟（latency）。在本章中，我们将从如何从模型中采样单个新 token 讲起，一直深入到如何在推理引擎中将大型 Transformer 高效扩展至多片（slice）加速器。"
date: 2025-02-04
future: true
htmlwidgets: true
hidden: false

section_number: 7

previous_section_url: "../applied-training"
previous_section_name: "第 6 部分：实战训练 LLaMA"

next_section_url: ../applied-inference
next_section_name: "第 8 部分：实战部署 LLaMA"

bibliography: main.bib

giscus_comments: true
giscus_discussion: 9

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
  - name: "Transformer 推理基础"
  - subsections:
    - name: "我们真正想要优化什么？"
    - name: "线性运算：瓶颈在哪里？"
    - name: "注意力机制又如何？"
    - name: "LLM 延迟与吞吐量的理论估算"
    - name: "显存占用情况如何？"
    - name: "LLaMA 2-13B 的吞吐量与延迟建模"
  - name: "提升生成阶段吞吐量与延迟的技巧"
  - name: "在多张加速器上分布式执行推理"
  - subsections:
    - name: "预填充（Prefill）"
    - name: "生成（Generation）"
    - name: "对 KV 缓存进行分片"
  - name: "设计高效的推理引擎"
  - subsections:
    - name: "连续批处理（Continuous Batching）"
    - name: "前缀缓存（Prefix Caching）"
    - name: "来看一个实际实现：JetStream"
  - name: "实战练习题"
  - name: "附录"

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

> **本章导读**：本章全面拆解 Transformer 推理的系统科学。我们将从**预填充（Prefill）**与**生成（Generation / Decode）**的本质差异出发，用屋顶线模型推导出推理的延迟与吞吐理论边界，量化 **KV 缓存（KV Cache）** 带来的显存与带宽压力，并系统梳理 GQA/GMQA、量化、PagedAttention、多卡分片策略、连续批处理、Prefill-Decode 分离（Disaggregated Serving）与投机采样（Speculative Sampling）等核心优化手段。

## Transformer 推理基础

假设你已经训练好了一个 Transformer，现在想用它来生成一些新的序列。*归根结底，基准测试分数上升、损失曲线下降，都只是真实落地时能否产出有趣结果的代理指标！*<d-footnote>从历史来看，你可以在完全不碰推理代码的情况下完成相当惊人数量的 Transformer 研究——基于打分的多选题基准评测甚至不需要正经实现 KV 缓存或生成循环就能高效运行。这意味着，尤其是在科研代码库中，推理路径上往往存在大量触手可及的优化空间。</d-footnote>

采样在概念上非常简单。我们输入一段序列，心爱的 Transformer 就会输出 $$\log p(\text{next token}_i \vert \text{previous tokens})$$，也就是所有可能下一个 token 的对数概率分布。我们可以从这个分布中采样得到一个新 token，将其拼接到序列末尾并重复这一过程，就能得到一段续写提示词（prompt）的 token 序列。

{% include figure.liquid path="assets/img/naive-inference.png" class="img-fluid" caption="<b>图：</b>对 Transformer 进行朴素采样。蓝色的 logits 给出了下一个 token 的概率分布，我们可以从中采样。请注意，每一步都会重新处理整个前缀，导致该算法的时间复杂度为 $\Theta(n^2)$。" %}

上面描述的就是 Transformer 采样的朴素实现。它虽然能跑通，但**我们在实践中绝不会这么做**，因为每生成一个新 token 都要把整条序列重新算一遍。为了生成 $$n$$ 个 token，这种算法在前馈网络（FFW）上的复杂度高达 $$O(n^2)$$，在注意力机制上更是高达 $$O(n^3)$$！

**我们该如何避免这种浪费？** 与其每次都做一次完整的前向传播，实际上我们可以把每次前向传播中的部分中间激活值保存下来，从而避免重复计算先前的 token。具体来说，由于在点积注意力（dot-product attention）中，任意 token 只会关注它之前的 token，我们只需要将每个 token 的键（key）和值（value）投影写入一种新的数据结构——**KV 缓存（KV cache）**。一旦保存了历史 token 的键/值投影，后续新 token 只需直接计算各自的 $$q_i \cdot k_j$$ 点积，而无需再对更早的 token 付出任何额外 FLOPs。太棒了！

基于这一点，推理过程被划分为两个关键阶段：

* <b style="color: red;">预填充（Prefill）</b>：给定一段长提示词，我们一次性并行处理提示词中的所有 token，并将产生的激活值（具体来说是键-值投影）保存到 **“KV 缓存”** 中，同时保留最后一个 token 的 logits。
* <b style="color: blue;">生成（Generation）</b>：基于已有的 KV 缓存和上一步的 logits，我们增量地从 logits 中采样出一个新 token，将这个 token 送回 Transformer，产出下一步的新 logits，并把这个新 token 的 KV 激活值追加到 KV 缓存中。我们不断重复这一步，直到生成特殊的 `<EOS>` 结束符或达到最大长度限制。

下面是带 KV 缓存的采样示意图：

{% include figure.liquid path="assets/img/cached-inference.png" class="img-fluid" caption="<b>图：</b>带 KV 缓存的高效 Transformer 采样示意图。<b style=\"color: red;\">预填充（Prefill）</b>处理提示词，并将每个 token 的键-值激活存入缓存。<b style=\"color: blue;\">生成（Generation）</b>接收该缓存（以及最后一个 token 的 logits），采样一个新 token 并将其送入模型，令其对 KV 缓存做注意力计算，再把新 token 的键-值投影写回缓存。这使得 MLP 模块的复杂度降为 $O(n)$。" %}

借助 KV 缓存，我们将生成 $n$ 个 token 的时间复杂度降低到了 FFW 上的 $$O(n)$$ 和注意力上的 $$O(n^2)$$，因为我们再也不用重复处理历史 token 了。然而，生成一条完整序列仍然需要执行许多次前向传播——当你向 Gemini 或 ChatGPT 提问、看到回答逐字流式返回时，背后发生的就是这个过程。通常来说，每一个输出 token 都对应着一次独立（但复用了部分缓存）的超大规模 Transformer 前向调用。

我们很快就会发现，<b style="color: red;">预填充</b>与<b style="color: blue;">生成</b>是截然不同的两头猛兽——Transformer 推理本质上是披着同一层外衣的两种完全不同的任务！而且与训练相比，KV 缓存也引入了全新且显著的复杂性。

### 我们真正想要优化什么？

在继续深入之前，有必要强调推理中一个全新的维度：**延迟（latency）**。在训练阶段，我们只关心吞吐量（throughput，即**单芯片**每秒处理的总 token 数）；而在推理阶段，我们还必须关心产出 token 的速度——既包括**首 token 延迟（Time To First Token, TTFT）**，也包括**单 token 延迟（per-token latency）**。举例来说：

* **离线批量推理（Offline batch inference）**（如评测集跑分与合成数据生成）只关心推理的总摊销成本，对单条样本的延迟毫不在意。
* **对话界面 / 流式交互任务**需要在大规模部署时保持低成本，同时具备较低的 TTFT，并且 token 生成速度要快于人类阅读速度。
* **端侧推理（Edge inference）**（例如在笔记本电脑上运行 `llama.cpp`）只需一次服务单个用户，追求尽可能低的延迟，但往往面临苛刻的硬件资源约束。

最大化硬件利用率依然至关重要，它有助于降低成本并缩短 TTFT；但与训练不同，在所有场景下，更高的硬件利用率并*不一定*直接等同于更好的单用户体验。加速器层面、系统层面乃至模型架构层面的诸多优化，本质上都是在延迟、吞吐量、上下文长度甚至模型质量之间做权衡（tradeoff）。

### 更细粒度地审视 Transformer

截至目前，我们大多把 Transformer 粗略看作一摞前馈块（feedforward blocks）的堆叠。从 FLOPs 与显存的宏观视角来看这往往够用，但要准确建模推理性能则远远不够。<d-footnote>你在本章中会反复体会到一点：推理比训练严苛得多。我们的 FLOPs 往往少得多，凑大批次（batching）的机会更少，对延迟的敏感度高得多，而且 KV 缓存还极大地增加了推理的复杂性。</d-footnote> 正如我们在[第 4 部分](../transformers)中看到的，Transformer 单次前向传播的主要组成部分包括：

1. **大量线性运算（Linear operations）**：包括 MLP（$W_{in}$、$W_{out}$）以及注意力的 QKV 投影与输出投影（$W_Q$、$W_K$、$W_V$ 和 $W_O$）。它们都需要从 HBM 读取参数和一批激活值，执行若干 FLOPs，再将结果写回 HBM。
2. **点积注意力（Dot-product attention）**：需要从 HBM 读取一批键-值投影和一批查询（query）激活值，执行若干内积与 softmax 运算，再把注意力结果写回 HBM。
3. **其他所有操作**：包括层归一化（LayerNorm）、激活函数、token 采样、更新 KV 缓存以及位置编码。这些操作虽然也会消耗一定 FLOPs，但耗时远小于上述两类，或已直接融合（fused）进上述算子之中。

在接下来的几节中，我们将在预填充与生成两个语境下逐一审视这些模块，追问究竟是什么卡住了性能脖子。在单张加速器内部，我们到底是计算受限（compute-bound）还是显存受限（memory-bound）？我们要特别强调：预填充与生成这两个阶段给出的答案将截然不同。

### 线性运算：瓶颈在哪里？

无论位于 MLP 模块还是注意力模块，所有线性运算在概念上都是一样的，其**算术强度（Arithmetic Intensity）**取决于批次大小（batch size）。我们在[第 1 部分](../roofline)做过这项推导，但这里值得重温一遍。考虑一个 $\text{bf16[B, D]}$ 激活批次与一个 $\text{bf16[D, F]}$ 权重矩阵的乘法——这既可以是庞大的 MLP 模块（$W_\text{in}$ 或 $W_\text{out}$），也可以是规模较小的注意力投影（$W_Q$、$W_K$、$W_V$、$W_O$）。要完成这次矩阵乘法（matmul），我们需要将这两个数组从 HBM 加载到 MXU，完成乘法运算，再将结果写回 HBM。与之前一样，我们有：

$$T_\text{math} = \frac{\text{Computation FLOPs}}{\text{Accelerator FLOPs/s}} = \frac{2BDF}{\text{Accelerator FLOPs/s}}$$

$$T_\text{comms} = \frac{\text{Communication Bytes}}{\text{Bandwidth Bytes/s}} = \frac{2BD + 2FD + 2BF}{\text{Bandwidth Bytes/s}}$$

TPU 或 GPU 可以在执行计算的同时重叠（overlap）数据加载，因此要达到计算受限，我们需要 $$T_\text{math} \geq T_\text{comms}$$，即：

$$\frac{2BDF}{2BD + 2DF + 2BF} \geq \frac{\text{Accelerator FLOPs/s}}{\text{Bandwidth Bytes/s}} \underset{\text{TPU v5e}}{=} \frac{1.97E+14}{8.20E+11} = 240$$

其中不等式右侧正是硬件的算术强度（亦称算存比）。现在假设 $D$ 和 $F$ 远大于 $B$（通常我们的批次大小至多几百，而 $D$ 和 $F > 10k$），于是可以用 $\small{2BD + 2DF + 2BF \approx 2DF}$ 化简分母，得到：

$$\begin{align*}
\frac{2BDF}{2BD + 2DF + 2BF} \approx \frac{2BDF}{2DF} \geq \frac{\text{Accelerator FLOPs/s}}{\text{Bandwidth Bytes/s}} \\
\underset{\text{TPU v5e}}{=} \frac{1.97E+14}{8.20E+11} \implies B \geq 240 = B_{\text{crit}}
\end{align*}$$

如果我们对权重量化，或以更低精度执行矩阵乘法，这个临界批次大小（critical batch size）就会随之变化。例如，如果将权重量化为 int8 或 fp8，$B_\text{crit}$ 会减小 2 倍；如果同时以 int8 或 fp8 执行 FLOPs，$B_\text{crit}$ 又会增大 2 倍。因此，如果令 $\beta = \text{bits per param} / \text{bits per activation}$ 且 $\alpha_\text{hbm} = C / W_\text{hbm}$，则实际的临界批次大小为 $B_\text{crit} = \beta \alpha_\text{hbm}$。

<p class="takeaway"><strong>核心要点（Takeaway）：</strong>当且仅当每个模型副本上的 <strong>token 批次大小</strong>大于 $B_\text{crit} = C / W_\text{hbm} \cdot (\text{bits per param} / \text{bits per activation}) = \beta \cdot \alpha_\text{hbm}$ 时，Transformer 的矩阵乘法才是计算受限的。对于 TPU v5e 上的 bf16 激活与 bf16 权重，这一阈值是 240 个 token；对于 H100，这一阈值约为 280 个 token。</p>

在训练期间，由于我们在非常大的批次上复用同一份权重，所有矩阵乘法都拥有极高的算术强度。**这种高算术强度自然延续到了预填充阶段，因为用户的提示词通常都有几百乃至上千个 token。** 正如前面算出的，TPU v5e 的硬件算术强度为 240，因此只要把长度超过 240 个 token 的序列以 bf16 送入该硬件上的稠密模型，我们就会处于计算受限状态，一切皆大欢喜。比这更短的提示词在技术上也可以拼成批次以提高利用率，但实践中通常并无必要。

<p class="takeaway"><strong>核心要点（Takeaway）：</strong>在预填充阶段，所有矩阵乘法基本上始终处于计算受限状态。因此，只需单纯最大化硬件利用率或 MFU（模型算力利用率，Model FLOPs Utilization），就足以同时优化单芯片吞吐量（成本）与延迟（即 TTFT）。除非提示词极短，否则在提示词级别做批处理只会增加延迟，对预填充吞吐量的提升微乎其微。</p>

然而在生成阶段，由于相邻生成步之间存在严格的串行依赖，对于每条请求，我们每次前向传播只能处理一个 token！因此，想要轻松获得良好的硬件利用率，唯一办法就是把多条请求凑在一起，沿批次维度并行处理。我们稍后会详细展开，但在不影响延迟的前提下把大量并发请求批处理在一起非常困难。正因如此，**生成阶段要吃满硬件 FLOPs 算力要困难得多。**

<p class="takeaway"><strong>核心要点（Takeaway）：</strong>在生成阶段，总 token 批次大小必须大于 $B_{\text{crit}}$（在 TPU v5e 上使用 bf16 参数时为 240），线性层/前馈网络才能达到计算受限。由于生成过程是逐 token 串行进行的，这就要求我们同时批处理大量请求——而这非常棘手！</p>

*不妨感受一下这个数字有多大！* 生成批次大小达到 240，意味着同一时刻有 240 条并发请求正在生成，对于稠密模型来说也意味着同时维护 240 份独立的 KV 缓存。除了某些离线批量推理场景外，这在实践中很难达到。相比之下，在预填充阶段一次性推入超过 240 个 token 则是家常便饭（不过随着模型稀疏度提升，也需要注意其中的细节）。

**请注意，具体阈值取决于量化方案与硬件规格。** 加速器在更低精度下往往能提供更高的算力。例如，若参数为 int8 而计算仍以 bf16 进行，临界批次大小会减半至 120；若激活与参数均为 int8，由于 TPU v5e 可提供 400 TOPs/s 的 int8 × int8 算力，临界批次大小又会跳回 240。

### 注意力机制又如何？

当我们转向点积注意力运算、尤其必须把 KV 缓存纳入考量时，情况就变得更加复杂了。以纯多头注意力（MHA）中的单个注意力头为例，在一次 Flash Attention 融合算子中，我们会执行以下操作<d-footnote>这里我们做了不少简化，忽略了 softmax、掩码（mask）等非矩阵乘法 FLOPs。它们理应与主计算或 HBM 读取相互重叠，但在某些代际的 TPU 上做到这一点并不容易。虽然这些细节不会改变“KV 缓存通常是访存受限”的核心结论，但实际工程中仍值得留意。</d-footnote>：

1. 从 HBM 读取形状为 $\text{bf16[B, T, D]}$ 的查询激活 $Q$。
2. 从 HBM 读取 $KV$ 缓存，它是一对形状为 $\text{bf16[B, S, D]}$ 的张量。
3. 在 $$QK$$ 矩阵乘法中执行 $2BSTD$ 次 FLOPs。得益于 Flash Attention，我们无需将 $\text{bf16[B, S, T]}$ 的注意力矩阵写回 HBM。
4. 在注意力 $$AV$$ 矩阵乘法中执行 $2BSTD$ 次 FLOPs。
5. 将结果张量 $\text{bf16[B, T, D]}$ 写回 HBM。

把这些合起来，我们得到：

$$\text{Multiheaded Attention Arithmetic Intensity} = \frac{4BSTD}{4BSD + 4BTD} = \frac{ST}{S+T}$$

在预填充阶段，我们做的是自注意力，因此 $S=T$，上式化简为 $T^2 / 2T = T / 2$。这非常理想，意味着**预填充阶段注意力的算术强度为 $\Theta(T)$**——也就是说注意力也很容易达到计算受限。只要序列长度不算太短，就没问题！

然而在生成阶段，序列维度退化为 1，且分子分母中的 $B$ 和 $D$ 直接约去，于是我们得到近似：

$$S \gg T = 1 \implies \frac{ST}{S+T} \approx 1$$

这就很糟糕了——这意味着我们几乎无计可施来提高生成阶段注意力的算术强度。我们只做了一丁点儿 FLOPs，却要搬运庞大的 KV 缓存。**因此，生成阶段的注意力基本上永远受限于显存带宽（memory bandwidth-bound）！**

<p class="takeaway"><strong>核心要点（Takeaway）：</strong>在预填充阶段，只要序列长度合理（大约 $\gt 480$ 个 token），注意力通常处于计算受限状态；而在生成阶段，算术强度极低且为常数，因此我们永远受限于显存带宽。</p>

*从概念上讲，为什么会这样？* 根本原因在于：模型的线性层之所以能达到计算受限，是因为占据带宽大头的参数可以在大批次样本之间共享复用；然而，批次中的**每一条样本都拥有自己独立的 KV 缓存**，增大批次大小只会等比例增加 KV 缓存的总搬运量。除非我们对模型架构进行大刀阔斧的改动，否则在这里几乎*永远*都会被显存带宽卡住。

这也意味着，一旦 KV 缓存的访存量与模型参数的访存量旗鼓相当，继续增大批次大小对吞吐量的提升就会出现显著的边际收益递减（diminishing returns）。收益递减的严重程度取决于单条序列的“参数字节数”与“KV 缓存字节数”之比，大致为 $2DF / SHK$。由于 $HK\approx D$，这一比值主要取决于 $F$ 与序列长度 $S$ 之比，同时也取决于那些能缩小 KV 缓存的模型架构改进（稍后我们会详细介绍）。

### LLM 延迟与吞吐量的理论估算

基于上述数学推导，我们可以得出优化推理时应当瞄准的单步耗时边界。**（注：如果说本章有什么最希望读者牢记的结论，那就是下面这几个公式。）** 在生成阶段的小批次场景（也是最常见的场景）下，假设注意力与 MLP 两个模块都受限于显存带宽，我们就能给出单步延迟的下界：

$$\begin{equation*}
\text{Theoretical Min Step Time} = \frac{\text{Batch Size} \times \text{KV Cache Size} + \text{Parameter Size}}{\text{Total Memory Bandwidth}}
\end{equation*}$$

相应地，吞吐量的理论上限为：

$$\begin{equation*}
\text{Theoretical Max Tokens/s} = \frac{\text{Batch Size} \times \text{Total Memory Bandwidth}}{\text{Batch Size} \times \text{KV Cache Size} + \text{Parameter Size}}
\end{equation*}$$

最终，随着批次大小不断增大，FLOPs 计算耗时开始超过参数加载耗时，因此实践中我们有更一般的公式：

$$\begin{align}
\tiny \text{Theoretical Step Time (General)} = \underbrace{\frac{\text{Batch Size} \times \text{KV Cache Size}}{\tiny \text{Total Memory Bandwidth}}}_{\text{Attention (always bandwidth-bound)}} + \underbrace{\max\left(\frac{2 \times \text{Batch Size} \times \text{Parameter Count}}{\text{Total FLOPs/s}}, \frac{\text{Parameter Size}}{\text{Total Memory Bandwidth}}\right)}_{\tiny \text{MLP (can be compute-bound)}}
\end{align}$$

其中左侧的注意力项永远不会计算受限，因此无需引入 FLOPs 屋顶线。这些公式非常适合做快速粗算（back-of-the-envelope calculations），例如：

<b style="color: #57cf57;">随堂测验：</b>假设我们想在一个 TPU v5e 4x4 切片上，对一个 30B 参数的稠密模型以 int8 权重与 bf16 FLOPs 执行一步生成，批次大小为 4 个 token，上下文长度 8192，每 token 的 KV 缓存大小为 100 kB。这一步延迟的合理下界是多少？如果我们想采样 256 个 token 的批次呢？

{% details 点击查看解答。 %}

**解答：** 在 int8 下，模型参数占用 30e9 字节；按照给定规格，单条序列的 KV 缓存占用 `100e3 * 8192 = 819MB`。我们共有 16 颗芯片，每颗提供 `8.2e11` bytes/s 的显存带宽与 `1.97e14` bf16 FLOPs/s 的算力。根据上述公式，在批次大小较小时，预计单步耗时至少为 `(4 * 819e6 + 30e9) / (16 * 8.2e11) = 2.5 ms`。当批次大小为 256 个 token 时，MLP 模块已完全进入计算受限区间，因此单步耗时大约为 `(256 * 819e6) / (16 * 8.2e11) + (2 * 256 * 30e9) / (16 * 1.97e14) = 21ms`。

{% enddetails %}

如你所见，这里存在一条清晰的**吞吐量与延迟权衡（tradeoff）**。小批次响应快，但硬件利用率低；大批次效率高，但延迟慢。下图展示了几款早期 PaLM 模型的延迟-吞吐帕累托前沿（Pareto frontier，出自 [ESTI 论文](https://arxiv.org/pdf/2211.05102)<d-cite key="esti"></d-cite>）：

{% include figure.liquid path="assets/img/latency-cost.png" class="img-fluid" caption="<b>图：</b>多款 PaLM 模型的成本（可理解为吞吐量）与延迟帕累托前沿。注意芯片数（C）与批次大小（B）如何推动系统沿帕累托前沿移动；唯一的例外是绿点（PaLM 540B 的 C:32 B:16），由于可用显存不足，无法支撑足够大的批次大小，导致吞吐量受损。同时注意，吞吐量通常在批次大小超过 240 后趋于平缓。int8 权重能带来更优的延迟-吞吐帕累托前沿，但并不会提高最大吞吐量上限。" %}

我们不仅可以用批次大小作为旋钮来权衡延迟与吞吐，当受限于 HBM 容量时，甚至可能更倾向于采用更大的拓扑规模，以便塞下更大的批次。[下一章](../applied-inference)将对此做更深入的探讨。

<p class="takeaway"><strong>核心要点（Takeaway）：</strong>如果你在意生成吞吐量，就尽量使用单芯片所能容纳的最大批次大小。任何高于 TPU 算术强度（$B_\text{crit}$，通常为 120 或 240）的单芯片批次大小都能使吞吐量最大化；为此你可能需要扩大硬件拓扑。较小的批次大小则能以牺牲吞吐量为代价来换取更低延迟。</p>

{% details 从硬件角度来看，这一结论还有一些需要注意的细微之处。点击查看补充说明。 %}

以上分析都相当偏理论。在实践中，我们往往看不到如此尖锐的屋顶线拐点，原因有几点：

* 我们假设 HBM 读取能够与 FLOPs 完美重叠，这在现实中并不总是成立，因为编译器（XLA）并非万无一失。
* 对于分片部署的模型，XLA 也常常无法将模型分片矩阵乘法中的 ICI 通信与 FLOPs 充分重叠，因此在线性层上，往往在批次超过 $$\text{BS}=32$$ 后就会开始出现延迟惩罚。
* 正因为重叠并不完美，大于理论屋顶线的批次大小仍然会带来一定的吞吐量提升；不过上述阈值依然是一个极佳的经验法则。

{% enddetails %}

### 显存占用情况如何？

前面我们花了不少篇幅讨论带宽与 FLOPs，但还没有讨论显存容量。由于引入了全新的数据结构——KV 缓存，推理阶段的显存图景与训练阶段大相径庭。本节我们以一个真实模型（LLaMA 2-13B）为例，看看情况究竟有多大变化：

| 超参数 | 数值 |
| ------------------ | ------ |
| L (num_layers) | 40 |
| D (d_model) | 5,120 |
| F (ffw_dimension) | 13,824 |
| N (num_heads) | 40 |
| K (num_kv_heads) | 40 |
| H (qkv_dim) | 128 |
| V (num_embeddings) | 32,000 |

推理期间是什么在消耗显存？首先显然是模型参数。我们来逐项清点：

| 参数项 | 计算公式 | 参数量（按元素计，原表标为 bytes） |
| ---------------- | ---------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| FFW 参数 | d_model<sup>2</sup> x ffw_multiplier x 3（对应 SwiGLU 的 gate、up 和 down 投影）x n_layers | 5,120 x 5,120 x 2.7 x 3 x 40 = **8.5e9** |
| 词表参数 | 2（输入与输出词嵌入）x n_embeddings x d_model | 2 x 32,000 x 5,120 = **0.3e9** |
| 注意力参数 | [2（*q 与输出*）x d_model x n_heads x d_qkv + 2（*k 与 v*）x d_model x n\_kv\_heads x d_qkv] x n_layers | (2 x 5,120 x 40 x 128 + 2 x 5,120 x 40 x 128) x 40 = **4.2e9** |

把这些参数加起来，我们得到 8.5e9 + 4.2e9 + 0.3e9 = **总计 13e9 参数**，与预期完全吻合。正如前几章看到的，训练时我们可能会以 bfloat16 存储参数、以 float32 存储优化器状态，大约占用 100GB 显存；而这与动辄数 TB 的梯度检查点（gradient checkpoints）相比仍只是小巫见大巫。

**推理有何不同？** 推理时，我们只需保存一份参数副本——假设采用 bfloat16，仅占 26GB（实践中通过量化往往还能大幅压缩）。这里没有优化器状态，也没有梯度需要维护。而且因为无需为反向传播保留激活值（不做重计算检查点），无论是在预填充<d-footnote>尤其得益于 Flash Attention，它避免了将巨大的注意力矩阵实体化到显存中。</d-footnote>还是生成阶段，激活值的显存开销几乎都可以忽略不计。如果我们预填充 8k 个 token，单层激活大约只占 `8,192 x 5,120 x 2 bytes = 80MB` 显存。更长的预填充还可以切分成多次较小的前向传播，因此长上下文也不会构成激活显存问题。生成阶段处理的 token 数更少，激活开销就更微不足道了。

**真正的区别在于 KV 缓存。** 它们保存了所有历史 token 的键和值投影，其大小仅受最大允许序列长度的约束。对于 $$T$$ 个 token，KV 缓存的总大小为：

$$\text{KV cache size} = 2 \cdot \text{bytes per float} \cdot H \cdot K \cdot L \cdot T$$

其中 $$H$$ 是每个注意力头的维度，$$K$$ 是 KV 头数，$$L$$ 是层数，系数 2 来自同时存储键（K）和值（V）。

**即便在适中的批次大小和上下文长度下，它也会迅速膨胀。** 对于 LLaMA-13B，单条长度为 8192 的序列在 bf16 下的 KV 缓存大小为：

$$8192\ (T) \times 40\ (K) \times 128\ (H) \times 40\ (L) \times 2\ (\text{bytes}) \times 2 = 6.7 \text{GB}$$

**仅仅 4 条这样的序列，其 KV 缓存就超过了整个模型参数的显存占用！** 需要说明的是，LLaMA 2 并没有针对长上下文下的 KV 缓存大小做专门优化（实际情况并不总是这么糟糕，因为现代模型如 LLaMA-3 中的 $K$ 通常小得多），但这个例子依然极具警示意义：在估算显存或延迟时，我们绝对不能忽略 KV 缓存。

### LLaMA 2-13B 的吞吐量与延迟建模

下面我们来看看，如果在 8 颗 TPU v5e 上以理论完美效率执行不同批次大小的生成，一直拉高到前面推导的临界批次大小（240，以追求理论最大吞吐量），会发生什么情况：

| 批次大小（Batch Size） | 1 | 8 | 16 | 32 | 64 | 240 |
| :-------------------------------- | -----: | -----: | -----: | -----: | -----: | -----: |
| KV 缓存显存 (GiB) | 6.7 | 53.6 | 107.2 | 214.4 | 428.8 | 1608 |
| 总显存 (GiB) | 32.7 | 79.6 | 133.2 | 240.4 | 454.8 | 1634 |
| 理论单步耗时 (ms) | 4.98 | 12.13 | 20.30 | 36.65 | 69.33 | 249.09 |
| 理论吞吐量 (tokens/s) | 200.61 | 659.30 | 787.99 | 873.21 | 923.13 | 963.53 |

8 颗 TPU v5e 总计提供 128GiB HBM 显存、6.5TiB/s 的 HBM 带宽（每颗 0.82TiB/s）以及 1600TF/s 的算力。

对于这个模型，增大批次大小确实能提高吞吐量，但边际收益递减得极快。批次超过 16 就会显存溢出（OOM），想逼近 240 更是需要高出一个数量级的显存容量。扩大硬件拓扑固然能改善延迟，但我们在单芯片吞吐量上已经撞墙了。

现在假设我们保持总参数量不变，但神奇地把 KV 缓存缩小 5 倍（例如采用 1:5 的 [GMQA](#tricks-for-improving-generation-throughput-and-latency)，即让 8 个 KV 头在 40 个 Q 头之间共享——详见下一节）：

| 批次大小（Batch Size） | 1 | 8 | 16 | 32 | 64 | 240 |
| :-------------------------------- | -----: | -------: | -------: | -------: | -------: | -------: |
| KV 缓存显存 (GiB) | 1.34 | 10.72 | 21.44 | 42.88 | 85.76 | 321.6 |
| 总显存 (GiB) | 27.34 | 36.72 | 47.44 | 68.88 | 111.76 | 347.6 |
| 理论单步耗时 (ms) | 4.17 | 5.60 | 7.23 | 10.50 | 17.04 | 52.99 |
| 理论吞吐量 (tokens/s) | 239.94 | 1,429.19 | 2,212.48 | 3,047.62 | 3,756.62 | 4,529.34 |

KV 缓存缩小之后，收益递减依然存在，但理论单芯片吞吐量一路有效扩展到了批次大小 240。我们在 128GiB 显存内轻松塞下了大得多的 64 批次，而且所有批次大小下的延迟也都全面改善。延迟、最大吞吐量和最大批次大小全都实现了跨越式提升！事实上，后续的 LLaMA 系列模型正是采用了这项优化——LLaMA-3 8B 就配备了 32 个查询头和 8 个 KV 头（[配置来源](https://huggingface.co/MaziyarPanahi/Llama-3-13B-Instruct-v0.1/blob/dfdeb40bdb2c149dfa399ea2be0d56eb120f0831/config.json)）。

<p class="takeaway"><strong>核心要点（Takeaway）：</strong>除了模型参数之外，KV 缓存的大小对模型的最终推理性能有着举足轻重的影响。我们需要综合运用架构设计与运行时优化，把 KV 缓存牢牢控制在合理范围内。</p>

<div class="interactive-widget" data-widget="inference-sim"></div>

## 提升生成阶段吞吐量与延迟的技巧 {#tricks-for-improving-generation-throughput-and-latency}

自最初的 [Attention is All You Need 论文](https://arxiv.org/abs/1706.03762)问世以来，业界发展出了诸多让模型更高效的技术，其中许多都直指 KV 缓存。总体而言，更小的 KV 缓存让我们更容易在不牺牲延迟的前提下提升生成批次大小和上下文长度，也能极大减轻 Transformer 外围系统（如请求缓存）的负担。暂不考虑对模型质量的影响，常见技术包括：

**分组多查询注意力（Grouped multi-query attention，简称 GMQA、GQA）：** 我们可以减少 KV 头的数量，让多个 Q 头共享同一组 KV 头。在极端情况下，甚至可以让所有 Q 头共享单个 KV 头（即 MQA）。相较于纯多头注意力（MHA），这按 Q:KV 的比例直接缩小了 KV 缓存体积，而且实验表明模型效果对这一改动相对不敏感。

{% include figure.liquid path="assets/img/gmqa.png" class="img-fluid" %}

同时，这还切实提高了注意力计算的算术强度（参见[第 4 部分](../transformers)中的第 4 题）。

**混入部分局部注意力层（Local attention layers）：** 局部注意力将上下文限制在一个中小型最大窗口长度内。在训练与预填充时，这表现为将注意力矩阵掩码成一条对角带状区域，而非整个下三角矩阵。这样就有效封顶了局部注意力层 KV 缓存的最大长度。通过将部分局部注意力层与全局注意力层交替混排，一旦上下文超过局部窗口，KV 缓存总大小就会大幅缩减。

**跨层共享 KV（Sharing KVs across layers）：** 模型可以学习按某种模式在多个层之间共享同一份 KV 缓存。虽然这同样能减小 KV 缓存占用，进而有利于增大批次大小、前缀缓存以及离线存储等，但共享的 KV 缓存可能仍需要被多次从 HBM 读取，*因此未必能直接缩短单步耗时。*

{% include figure.liquid path="assets/img/kv-sharing.png" class="img-fluid" caption="<b>左图：</b>多层纯全局注意力。<b>右图：</b>全局/局部交错并结合相邻层 KV 共享的架构示例。来源：<a href=\"https://research.character.ai/optimizing-inference/?ref=blog.character.ai\">Character.ai 博客</a>。" %}

**量化（Quantization）：** 推理通常对参数与 KV 的数值精度不那么敏感。通过将参数与 KV 缓存量化（例如量化到 int8、int4、`fp8` 等），我们能够双向节省显存带宽、降低触及计算屋顶线所需的临界批次大小，并腾出显存空间以运行更大批次。量化还有一个额外优势：即使模型在训练时并未启用量化感知训练，往往也能在训练后直接应用（Post-Training Quantization, PTQ）。

**使用不规则 HBM 读取与分页注意力（Ragged HBM reads & Paged Attention）：** 在前文计算中，我们为每条 KV 缓存都按完整的 8k 上下文进行了分配，但实际上往往没必要把整块 KV 缓存都从显存里读出来——真实请求的长度分布跨度很大，远未用满模型的最大上下文，因此我们常常可以实现只读取非填充（non-padding）部分的定制核函数（如 Flash Attention 变体）。

分页注意力（Paged Attention）<d-cite key="paged"></d-cite>在此基础上更进一步，它像操作系统的页表一样按页管理 KV 缓存，从而几乎彻底消除了 KV 缓存中的填充浪费。虽然这增加了不少实现复杂度，但意味着每个批次只占用其实际所需的显存。它属于纯粹的运行时优化，同样与模型架构无关。

{% include figure.liquid path="assets/img/paged-attention.png" class="img-fluid img-small" caption="<b>图：</b>生成阶段，单个 token（\"forth\"）对多个 KV 缓存块/页执行注意力计算。通过对 KV 缓存分页，我们避免加载或存储超出实际需要的显存。摘自 <a href=\"https://arxiv.org/pdf/2309.06180\">PagedAttention 论文</a>。" %}

<p class="takeaway"><strong>宏观视野（Big Picture）：</strong>综合运用上述 KV 缓存优化技术，我们可以将 KV 缓存体积相对于标准 MHA Transformer 缩减一个数量级以上，进而为 Transformer 推理带来数量级级别的整体成本下降。</p>

## 在多张加速器上分布式执行推理

截至目前，我们一直对如何扩展到多张芯片一带而过。承接[第 5 部分](../training)，现在让我们探讨可用的各类分布式策略及其权衡。一如既往，我们将分别考察预填充与生成两个阶段。

### 预填充（Prefill）

从屋顶线的视角看，**预填充与训练几乎完全相同**，几乎所有相同的并行技术与权衡都直接适用——模型（Megatron）并行、序列分片（针对足够长的上下文）、流水线并行，甚至 FSDP 全都可行！唯一的区别在于你得把算出的 KV 留下来供后续生成使用。与训练一样，增加芯片数量让我们获得更高的总 FLOPs/s（有望降低 TTFT），但同时会引入通信开销（可能拉低单芯片吞吐量）。

**预填充的分片通用法则：** 下面是一套面向预填充的通用分片策略（假设我们只对单条序列做预填充，即无批次维度）：

1. *模型分片（Model sharding）：* 我们通常先启用一定程度的模型并行，直到触及 ICI 通信瓶颈。正如在[第 5 部分](../training)推导的，对于单轴分片，这个上限大约是 $F / 2200$（通常为 4 到 8 路分片）。
2. *序列并行（Sequence parallelism）：* 超过该上限后，转而使用序列并行（类似数据并行，但是沿序列维度切分）。尽管序列并行会在注意力层引入一些额外通信，但在较长上下文下通常占比很小。与训练一样，我们可以将通信与计算重叠（在 Megatron 并行中使用集合矩阵乘法 collective matmuls，在序列并行中使用 Ring Attention）。

<p class="takeaway"><strong>核心要点（Takeaway）：</strong>在预填充阶段，几乎任何适用于训练的分片策略都能很好地工作。先做模型并行直至触及 ICI 瓶颈，再做序列并行。</p>

### 生成（Generation）

生成阶段是比预填充棘手得多的猛兽。一方面，由于必须把大量请求批处理在一起，很难获得很大的批次大小；另一方面，延迟目标也严苛得多。这两点叠加在一起，意味着我们通常更加受限于显存带宽，也对通信开销更加敏感，从而大大收窄了可选的分片策略：

1. **FSDP 不可行：** 既然我们从 HBM 向 MXU 加载参数和 KV 缓存时都已经受限于带宽，就绝不希望通过比 HBM 慢几个数量级的 ICI 来搬运它们。*我们希望搬运的是激活值，而不是权重。* 这意味着类似 FSDP 的方法在生成阶段通常完全不可行。<d-footnote>训练结束后忘了把 FSDP 关掉，是导致推理性能暴跌一个数量级的常见低级失误。</d-footnote>

2. **没有理由做数据并行：** 纯数据并行毫无帮助，因为它把参数完整复制到了每张卡上，并不能帮我们更快地加载参数。你还不如直接多起几个独立的模型副本服务。<d-footnote>这里的意思是，用较小的批次大小启动多个独立的模型服务实例。在模型层面做数据并行严格更差。</d-footnote>

3. **没有序列维度 = 无法做序列分片。** 序列长度只有 1，祝你切分愉快。

*因此，对于稠密模型的生成阶段，基本只剩下模型分片的各种变体可供选择。* 与预填充一样，最简单的做法是朴素模型并行（激活值完全复制，MLP 权重沿隐藏维度完全分片），一直做到 4–8 路直至触及 ICI 瓶颈。然而，由于生成阶段我们常常处于显存带宽受限状态，实际上还可以**突破这一限制**以进一步压低延迟！

**关于生成阶段 ICI 瓶颈的说明：** 在训练中，我们的目标是保持计算受限，因此屋顶线考察的是“ICI 通信耗时何时超过 FLOPs 耗时”。但在生成阶段，如果我们受限于参数加载的显存带宽，就可以把模型分片继续做大、超过原来的 FLOPs-ICI 拐点，从而以极小的单芯片吞吐量（tokens/sec/chip）代价换取更低的延迟。更高路数的模型分片为我们提供了更多的聚合 HBM 带宽来加载权重，而此时 FLOPs 本身并不构成瓶颈。<d-footnote>意思是 FLOPs 耗时并未卡住我们，所以我们真正需要担心的是 ICI 通信耗时超过参数加载耗时。</d-footnote> 让我们算一下，在 ICI 通信成为新瓶颈之前，我们最多能做多少路模型并行：

$$\begin{align*}T_\text{HBM comms} = \frac{2DF}{Y \cdot W_\text{hbm}} && T_\text{ICI comms} = \frac{2BD}{W_\text{ici}}\end{align*}$$

$$T_\text{ICI comms} > T_\text{HBM comms} \rightarrow \frac{W_\text{hbm}}{W_\text{ici}} > \frac{F}{Y \cdot B} \rightarrow Y > F / (B \cdot \beta)$$

其中 $\beta = W_\text{hbm} / W_\text{ici}$。对于 TPU v5e 和 TPU v6e，这个比值通常在 8 左右。这意味着，例如当 $F = 16,384$ 且 $B = 32$ 时，理论上我们可以做到高达 `16384 / (32 * 8) = 64` 路模型并行，而吞吐量几乎不受明显影响。当然，这前提是我们的 KV 缓存也能完整做到 64 路分片——这并不容易，下文将马上讨论。

在注意力层，我们同样按照 Megatron 风格沿注意力头维度对 $$W_Q$$ 和 $$W_O$$ 进行模型分片。而 KV 投影权重相当小，在分片路数超过 $K$ 时，直接复制它们往往比强行继续分片更划算。

<p class="takeaway"><strong>核心要点（Takeaway）：</strong>在生成阶段，我们唯一的选择是模型并行的各种变体。我们的目标是搬运体积更小的激活值，而不是搬运庞大的 KV 缓存或参数。当批次较大时，做到 FLOPs-ICI 拐点（$F / \alpha$）即可；当批次较小时，可以以适度的吞吐量代价进一步加大模型分片路数以降低延迟。当所需模型分片路数超过 KV 头数时，还可以同时沿批次维度对 KV 缓存进行分片。</p>

### 对 KV 缓存进行分片

**我们还有一项额外的数据结构需要分片——那就是 KV 缓存。** 同样，我们几乎总是竭力避免复制 KV 缓存，因为它是注意力延迟的首要来源。为此，我们首先按 Megatron 方式沿注意力头维度对 KV 分片。但这最多只能做到 $K$ 路分片；因此对于 KV 头数很少的模型，我们会先把头维度分片到极限，然后再沿批次维度继续分片，即 $\text{KV}[2, B_Z, S, K_Y, H]$。这样一来，整个 KV 缓存就实现了完全分布式存储。

{% include figure.liquid path="assets/img/esta-figure.png" class="img-fluid" caption="<b>图：</b>注意力机制的两种分片对比：(a) 纯模型分片下的多头注意力；(b) 对 KV 缓存进行批次分片下的多查询注意力。注意我们需要两次额外的 AllToAll，将激活值从模型分片重排为批次分片，以便与本地 KV 缓存进行计算。" %}

这种做法的代价是每一层注意力都需要额外执行两次 AllToAll——一次用于将 Q 激活值转换到批次分片以完成注意力计算，另一次用于将批次分片的注意力输出转换回纯模型分片。

{% details 点击查看完整算法！ %}

这里我们完整写出同时沿 $Y$ 和 $Z$ 两轴进行模型并行的注意力算法。抱歉在这里既用 $K$ 表示键张量（key tensor），又用 $K$ 表示 KV 头数维度。令 $M=N/K$。

<div markdown=1 class="algorithm">

1. X[B, D] = ...（来自上一层的未分片激活）
2. K[B<sub>Z</sub>, S, K<sub>Y</sub>, H], V[B<sub>Z</sub>, S, K<sub>Y</sub>, H] = ...（已有的 KV 缓存，按批次与头分片）
3. Q[B, N<sub>YZ</sub>, H] = X[B, D] \* W<sub>Q</sub>[D, N<sub>YZ</sub>, H]
4. Q[B<sub>Z</sub>, N<sub>Y</sub>, H] = **AllToAll**<sub>Z->B</sub>(Q[B, N<sub>YZ</sub>, H])
5. Q[B<sub>Z</sub>, K<sub>Y</sub>, M, H] = **Reshape**(Q[B<sub>Z</sub>, N<sub>Y</sub>, H])
6. O[B<sub>Z</sub>, S, K<sub>Y</sub>, M] = Q[B<sub>Z</sub>, K<sub>Y</sub>, M, H] \*<sub>H</sub> K[B<sub>Z</sub>, S, K<sub>Y</sub>, H]
7. O[B<sub>Z</sub>, S, K<sub>Y</sub>, M] = **Softmax**<sub>S</sub>(O[B<sub>Z</sub>, S, K<sub>Y</sub>, M])
8. O[B<sub>Z</sub>, K<sub>Y</sub>, M, H] = O[B<sub>Z</sub>, S, K<sub>Y</sub>, M] \*<sub>S</sub> V[B<sub>Z</sub>, S, K<sub>Y</sub>, H]
9. O[B, K<sub>Y</sub>, M<sub>Z</sub>, H] = **AllToAll**<sub>Z->M</sub>(O[B<sub>Z</sub>, K<sub>Y</sub>, M, H])
10. O[B, N<sub>YZ</sub>, H] = **Reshape**(O[B, K<sub>Y</sub>, M<sub>Z</sub>, H])
11. X[B, D] {U<sub>YZ</sub>} = W<sub>O</sub>[N<sub>YZ</sub>, H, D] \*<sub>N,H</sub> O[B, N<sub>YZ</sub>, H]
12. X[B, D] = **AllReduce**(X[B, D] { U<sub>YZ</sub>})

这套流程看起来相当复杂，但你能大致看清它的运作机制。新增的通信操作作用于体积较小的激活值，因此开销相对温和；作为回报，我们在加载驻留本地的 KV 缓存时节省了海量的显存带宽。

</div>

{% enddetails %}

* **序列分片（Sequence sharding）：** 如果批次大小实在太小，或者上下文极长，我们还可以沿序列维度对 KV 缓存进行分片。同样，这里需要在跨分片归约注意力结果时付出集合通信代价：首先对 Q 激活执行 AllGather，然后以类似 Flash Attention 的在线归约方式汇总各分片的 KV 注意力结果。

## 设计高效的推理引擎

至此，我们一直在孤立地考察如何分别优化和分片预填充与生成操作。要真正高效地用起来，我们还需要设计一个推理引擎，把这两种操作编排在一起，使系统稳稳运行在延迟-吞吐帕累托前沿上我们选定的工作点。

最简单粗暴的做法，就是凑齐一批请求先统一跑一遍预填充，再统一跑完这整批的生成：

{% include figure.liquid path="assets/img/batched-prefill.png" class="img-fluid" caption="<b>图：</b>在最简单的方案中，服务端先把多条请求攒成一批，然后交替执行整批预填充与循环调用生成函数，直到所有序列全部生成完毕。" %}

这种方法实现简单，也是绝大多数代码库里的第一版推理架构，但它存在诸多硬伤：

1. **延迟惨不忍睹。** 预填充与生成的批次大小被强行耦合在了一起。预填充批次一大，首 token 延迟（TTFT）就糟透了——必须等所有请求的预填充全部算完，任何用户才能看到第一个字；而批次一小，生成吞吐量又会崩掉。
2. **短生成会被长生成死死拖住。** 许多序列会比其他序列更早结束，在生成批次里留下大量空槽位，进一步拉低生成吞吐量。批次越大、生成长度越长，这个问题就越严重。
3. **预填充存在大量填充（padding）浪费。** 同一批预填充必须按最长序列对齐填充，白白浪费大量算力。虽然有办法规避，但历史上 XLA 一直很难跳过这些无效 FLOPs。同样，批次越大、提示词越长，浪费越严重。
4. **预填充与生成被迫共用同一套分片方案。** 两者都驻留在同一片加速器切片上，这意味着它们必须使用相同的拓扑与分片策略（除非在显存里存两份权重），而这对双方性能通常都很不友好——例如生成阶段往往需要高得多的模型分片路数。

因此，这种方案只推荐用于端侧应用（通常只需服务单个用户，且硬件算存比较低），以及 Transformer 代码库早期为了快速迭代（胜在简单）。

稍微聪明一点的办法是：预填充采用批次大小 1（既能保持计算受限，延迟又合理），而在生成阶段把多条请求合批处理：

{% include figure.liquid path="assets/img/interleaving.png" class="img-fluid" %}

这样既避免了批量预填充带来的 TTFT 浪费，又能维持较高的生成吞吐量。我们称之为**交错式（interleaved）**架构，因为我们在时间轴上“交错”执行预填充与生成步。这对于离线评测等以吞吐量为首要目标的批量生成任务非常强悍：只要生成批次中空出一个槽位，调度器（orchestrator）就可以立即优先安排预填充补位，即使在极大的生成批次下也能维持极高利用率。而且由于预填充不再与其他请求合批，也彻底避免了按最大长度填充的算力浪费。

它的主要缺点在于：每当服务器执行一次预填充时，所有正在进行的生成请求都会被迫暂停，因为全部计算资源都被预填充占用了。正在流畅解码的用户 A，会被突然闯入的用户 B 的预填充直接卡住。这意味着尽管 TTFT 改善了，但 token 输出节奏会变得卡顿抖动、平均生成速度变慢——其他用户的预填充被硬生生塞进了当前请求的关键延迟路径上，在很多交互式应用中体验很差。

为了绕开这个问题，我们将解码与预填充彻底拆开。虽然 Transformer 推理完全可以在同一组服务器上完成，但从延迟视角来看，把这两类截然不同的任务分别放到两组独立的 TPU/GPU 集群上执行往往好得多：预填充服务器负责算出 KV 缓存，并通过网络发送给生成服务器；生成服务器将多份 KV 缓存合批，为每条请求持续生成新 token。我们称之为 **“分离式（disaggregated）”服务**。

{% include figure.liquid path="assets/img/disaggregation.png" class="img-fluid" %}

这种架构带来了几大优势：

1. **大规模下的低延迟：** 除非预填充集群产能不足，否则一个用户的请求永远不会被另一个用户阻塞。请求一到达即可立即预填充，随即传给生成服务器并马上插入生成缓冲区。如果预计并发请求激增，我们可以独立扩缩容预填充服务器与生成服务器的数量，避免用户在预填充队列中苦等。

2. **高度特化（Specialization）：** 预填充与生成的延迟最优参数分片策略及硬件拓扑往往截然不同（例如生成需要更深度的模型并行，预填充却不需要）。强行让两者共用一套分片会两败俱伤，而存两份权重又太费显存。此外，把预填充独立到专用服务器后，它无需常驻任何历史生成请求的 KV 缓存，只需容纳当前正在处理的那一条即可——这腾出了大量空闲显存，可用于历史前缀缓存（见下一节）或进一步优化预填充延迟。

它的一个代价是 KV 缓存现在必须跨网络传输。这在实践中通常可以接受，但再次为我们压缩 KV 缓存大小提供了强有力的动机。

<p class="takeaway"><strong>核心要点（Takeaway）：</strong>对于延迟敏感且要求高吞吐量的在线服务，我们通常必须将预填充与生成拆分到独立的服务器上：预填充以批次大小 1 运行，而生成则将大量并发请求合批处理。</p>

### 连续批处理（Continuous Batching）

前文提到的问题（2）催生了**连续批处理（continuous batching）**的概念。我们分别优化并编译两个核心函数：

* 一个**预填充函数（prefill）**，能够处理可变上下文长度，并将结果写入一个具有最大批次大小与最大上下文长度（或最大页数）的 KV 缓冲区。
* 一个**生成函数（generate）**，接收该 KV 缓存，为当前所有活跃请求同步推进一个生成步。

随后，我们用一个调度器（orchestrator）将这两个函数串联起来：由调度器负责对新到达的请求排队，根据空闲生成槽位动态调用预填充与生成，管理历史缓存（见下一节），并将生成的 token 流式返回给用户。

{% include figure.liquid path="assets/img/continuous-batching.gif" class="img-fluid" %}

### 前缀缓存（Prefix Caching）

既然预填充开销昂贵且已处于计算受限（意味着硬件本身没太多压榨空间），降低其成本的最佳途径之一就是**少做预填充**。由于大语言模型是自回归的，查询 `["I", "like", "dogs"]` 与 `["I", "like", "cats"]` 在前两个 token 上产生的 KV 缓存完全一致。这意味着原则上如果我们先算了 `"I like dogs"` 的缓存，再处理 `"I like cats"` 时，只需付出 1/3 的计算量——复用已有缓存就能省下绝大部分工作。这在以下几类场景中尤为强大：

1. **聊天机器人（Chatbots）：** 大多数多轮对话都严格以追加方式不断延长历史记录。只要把每一轮对话的 KV 缓存保存下来，下一轮就可以跳过所有历史内容，只计算最新输入的那部分 token。
2. **少样本提示（Few-shot prompting）：** 任何形式的少样本示例提示词都可以直接缓存并免费复用；系统提示词（system instructions）往往也具备同样特征。

这件事之所以难以落地，唯一障碍就是显存约束。正如我们所见，KV 缓存体积庞大（动辄数 GB），而且要让缓存发挥作用，必须把它保留到后续追问到来为止。通常，预填充服务器上所有空闲的 HBM 都可以拿来构建本地缓存系统。此外，加速器的 CPU 宿主机（host）往往配备海量内存（例如一台 8×TPU v5e 服务器拥有 128GiB HBM，但宿主机 DRAM 高达约 450GiB）。宿主机内存比 HBM 慢得多——通常慢到无法直接跑生成步——但用来做前缀缓存读取却绰绰有余。在实践中：

* 由于 KV 缓存只驻留在处理首次请求的那组 TPU 本地，我们需要某种**亲和性路由（affinity routing）**，确保同一会话的后续追问落到同一个模型副本上。这可能会给负载均衡带来一定挑战。
* 更小的 KV 缓存（再一次）大有裨益——它让我们能在同等空间内缓存更多前缀，并缩短缓存读取耗时。
* KV 缓存及其检索索引天然适合组织成树（tree）或前缀树（trie），并采用 LRU（最近最少使用）策略进行淘汰。

{% include figure.liquid path="assets/img/prefix-caching-trie.png" class="img-fluid" caption="<b>图：</b>以 LRU 前缀树（trie）实现的 KV 前缀缓存。通过共享公共前缀，我们避免了 KV 显存的重复存储。来源：<a href=\"https://research.character.ai/optimizing-inference/?ref=blog.character.ai\">Character.ai 博客</a>。" %}

### 来看一个实际实现：JetStream

Google 开源了一个实现上述完整逻辑的推理库，名为 [JetStream](https://github.com/google/JetStream)。该服务端包含一组通常部署在不同 TPU 切片上的“预填充引擎（prefill engines）”与“生成引擎（generate engines）”，由单个控制器统一编排。预填充运行在“[prefill 线程](https://github.com/AI-Hypercomputer/JetStream/blob/c0f83127c16d7861cacc560303a28404c6cbb24c/jetstream/core/orchestrator.py#L499)”中，生成运行在“[generate 线程](https://github.com/AI-Hypercomputer/JetStream/blob/c0f83127c16d7861cacc560303a28404c6cbb24c/jetstream/core/orchestrator.py#L629)”中；此外还有一个“[transfer 线程](https://github.com/AI-Hypercomputer/JetStream/blob/c0f83127c16d7861cacc560303a28404c6cbb24c/jetstream/core/orchestrator.py#L592)”负责协调将 KV 缓存从预填充切片拷贝到生成切片。

Engine 接口（实现见[此处](https://github.com/google/JetStream/blob/445f1aa8e857d0a09d72618e365daf80723bdf4c/jetstream/engine/engine_api.py#L138)）是任意大语言模型都需要实现的通用接口，核心方法包括：

* **prefill：** 接收一组输入 token，生成对应的 KV 缓存。
* **insert：** 接收一份 KV 缓存，将其插入生成引擎正在服务的批次 KV 缓存中。
* **generate：** 接收一批 KV 缓存，为批次中的每一条请求生成一个新 token，并将每个新 token 对应的单步 KV 追加到解码状态中。

我们也提供了 PyTorch 版本的 JetStream，见[此处](https://github.com/google/jetstream-pytorch)。

## 实战练习题

为了这一节的练习，我基于 LLaMA-2 13B 构想了一个新模型，具体规格如下：

| 超参数 | 数值 |
| :----------------- | :----- |
| L (num_layers) | 64 |
| D (d_model) | 4,096 |
| F (ffw_dimension) | 16,384 |
| N (num_heads) | 32 |
| K (num_kv_heads) | 8 |
| H (qkv_dim) | 256 |
| V (num_embeddings) | 32,128 |

**问题 1：** 上述模型总共有多少参数？在 int8 精度下，它每个 token 的 KV 缓存有多大？*可以假设输入与输出词嵌入投影矩阵共享权重。*

{% details 点击查看解答。 %}

**参数量计算：**

* MLP 参数量：$L * D * F * 3$
* 注意力参数量：$L * 2 * D * H * (N + K)$
* 词表参数量：$D * V$（因为输入输出矩阵共享）

因此总参数量为 $L * D * (3F + 2H * (N + K)) + D * V$。代入上述数值：`64 * 4096 * (3*16384 + 2 * 256 * (32 + 8)) + 4096 * 32128 = 18.4e9`。也就是说，该模型大约有 184 亿（18.4B）参数。

在 int8 下，每 token 的 KV 缓存大小为 $2 * L * K * H$，即 `2 * 64 * 8 * 256 = 262kB` / token。

{% enddetails %}

**问题 2：** 假设我们要在一块 TPU v5e 4x4 切片上部署这个模型，且可以将 KV 缓存完整分片到这套拓扑上。如果全部使用 int8 并且要支持 128k 长度的序列，我们最多能装下多大的批次？如果把 KV 头数降为 1 呢？

{% details 点击查看解答。 %}

int8 下每 token 的 KV 缓存大小为 $2 \cdot L \cdot K \cdot H$，即 `2 * 64 * 8 * 256 = 262kB`。对于 128k 长度的序列，每条请求需要 `262e3 * 128e3 = 33.5GB`。由于每颗 TPU 拥有 16GB HBM，扣除模型参数后，最多能容纳的批次大小为 `(16 * 16e9 - 18.4e9) / 33.5e9 = 7`。如果 $K=1$，则可以放大 8 倍，大约能容纳 56。

{% enddetails %}

**问题 3：** 假设参数以 int8 存储并完全分片在一块 TPU v5e 4x4 切片上，将所有参数从 HBM 加载到 MXU 需要多长时间？*这是单步延迟的一个良好下界。*

{% details 点击查看解答。 %}

我们总共有 18.4B 参数，int8 下即 18.4e9 字节。每颗芯片的 HBM 带宽为 8.2e11 bytes/s，因此假设能够吃满全部 HBM 带宽，耗时大约为 `18e9 / (8.2e11 * 16) = 1.4ms`。

{% enddetails %}

**问题 4：** 假设我们要在一块 TPU v5e 4x4 切片上使用 int8 FLOPs 和 int8 参数/激活来部署该模型。预填充和解码分别应该如何分片？*提示：不妨先回答以下几个小问题：*

1. 4x4 切片上的 ICI 互联长什么样？
2. 张量并行的屋顶线边界是多少？
3. 我们该如何分片 KV 缓存？

在你的分片方案下，生成阶段的单步延迟大致是多少？

**问题 5：** 现在假装上面的模型其实是一个 MoE（混合专家模型）。一个 MoE 模型本质上就是把稠密模型里的 FFW 模块复制 E 份；每个 token 会经过其中 k 个 FFW 模块，再把这 `k` 个输出加权平均得到最终输出。沿用上述配置，设 `E=16`、`k=2`：

1. 它的总参数量和激活参数量分别是多少？*激活参数是指任意单个 token 实际用到的参数。*
2. 在 TPU v5e 上需要多大的批次大小才能达到 FLOPs 计算受限？
3. 它每个 token 的 KV 缓存有多大？
4. 处理 T 个 token 的一次前向传播涉及多少 FLOPs？

{% details 点击查看解答。 %}

(1) 作为 MoE，每个 MLP 模块现在包含 $3 * E * D * F$ 个参数，是稠密版本的 $E$ 倍。因此总参数量为 $L * D * (3EF + 2H * (N + K)) + D * V$，即 `64 * 4096 * (3*16*16384 + 2 * 256 * (32 + 8)) + 4096 * 32128 = 212e9`，比稠密版本增大了约 12 倍。对于激活参数，每个 token 只激活 $k$ 个而非 $E$ 个专家，因此激活参数总量为 `64 * 4096 * (3*2*16384 + 2 * 256 * (32 + 8)) + 4096 * 32128 = 31.2e9`，比稠密版本增加不到 2 倍。

(2) 因为我们的参数量膨胀了 $E$ 倍，而 FLOPs 只增加了 $k$ 倍，所以 HBM 屋顶线临界批次会放大 $E/k$ 倍。这意味着在 TPU v5e 上，我们需要大约 `240 * (16 / 2) = 1920` 个 token。

(3) KV 缓存大小保持不变，因为 MoE 结构并没有改动注意力机制的任何部分。

(4) 前向计算量仍然是 $2 \cdot \text{activated params} \cdot T$，即 $2 * \text{31.2e9} * T$。

{% enddetails %}

**问题 6：** 对于 MoE，我们可以执行“专家分片（expert sharding）”，即将所有专家拆分到网格（mesh）的某一轴上。用我们的标准记法，第一层 FFW 权重形状为 `[E, D, F]`，分片为 [E<sub>Z</sub>, D<sub>X</sub>, F<sub>Y</sub>]，其中 `X` 仅在训练时作为 FSDP 维度使用。假设我们要在 TPU v5e 上执行推理：

1. 在 Y=8、Z=16 的 TPU v5e 8x16 切片上，上述模型的 HBM 权重加载时间是多少？每颗 TPU 还剩多少空闲 HBM？
2. 能够装下这个模型的最小切片规模是多大？

**问题 7 [2D 模型分片]：** 在本题中，我们将推导 [ESTI 论文](https://arxiv.org/pdf/2211.05102)中称为“二维权重驻留分片（2D weight-stationary sharding）”的数学原理。我们在附录 B 中简要介绍了该方法，但建议你先尝试自己做这道题，看看能否推出相关数学式。二维权重驻留分片的基本思想是同时沿 $D$ 轴和 $F$ 轴切分权重，使每一块分片大致呈正方形，从而降低通信总量，让我们能够扩展得更远。

下面是二维权重驻留分片的算法流程：

<div markdown=1 class="algorithm">

1.  In[B, D<sub>X</sub>] = **AllGather**<sub>YZ</sub>(In[B, D<sub>XYZ</sub>])
2.  Tmp[B, F<sub>YZ</sub>] {U<sub>X</sub>} = In[B, D<sub>X</sub>] \*<sub>D</sub> W<sub>in</sub>[D<sub>X</sub>, F<sub>YZ</sub>]
3.  Tmp[B, F<sub>YZ</sub>] = **AllReduce**<sub>X</sub>(Tmp[B, F<sub>YZ</sub>] {U<sub>X</sub>})
4.  Out[B, D<sub>X</sub>] {U<sub>YZ</sub>} = Tmp[B, F<sub>YZ</sub>] \*<sub>F</sub> W<sub>out</sub>[F<sub>YZ</sub>, D<sub>X</sub>]
5.  Out[B, D<sub>XYZ</sub>] = **ReduceScatter**<sub>YZ</sub>(Out[B, D<sub>X</sub>] {U<sub>YZ</sub>})
</div>

你的目标是推导出该算法的 $T_\text{math}$ 与 $T_\text{comms}$，并找出它在什么条件下会优于传统的 3D（此处指沿 3 轴展开的 1D 权重）模型分片？

{% details 点击查看解答！ %}

我们来推导 $T_\text{math}$ 和 $T_\text{comms}$。所有 FLOPs 依然完全均匀分片，因此与之前一样有 $T_\text{math} = 4BDF / (N \cdot C)$；但通信耗时现在变为：

$$\begin{align*}
T_\text{2D comms} = \frac{2BD}{2X \cdot W_\text{ici}} + \frac{4BF}{YZ \cdot W_\text{ici}} + \frac{2BD}{2X \cdot W_\text{ici}} = \frac{2BD}{X \cdot W_\text{ici}} + \frac{4BF}{YZ \cdot W_\text{ici}}
\end{align*}$$

注意其中 AllReduce 的开销是普通集合通信的 2 倍，同时各操作均按其跨越的互联轴数折算了有效带宽。假设我们可以自由选择拓扑，并且设 $F=4D$（如 LLaMA-2），通过简单的微积分求极值可知，$X$、$Y$、$Z$ 的最优取值为 $X = \sqrt{N / 8}$、$YZ = \sqrt{8N}$，代入得总通信耗时为：

$$T_\text{2D comms} = \frac{2B}{W_\text{ici}} \left(\frac{D}{X} + \frac{8D}{YZ}\right) = \frac{\sqrt{128} BD}{\sqrt{N} \cdot W_\text{ici}} \approx \frac{11.3 BD}{\sqrt{N} \cdot W_\text{ici}}$$

首先沿用前文结论，常规 1D 模型并行（跨 3 轴）的通信耗时为 $T_\text{model parallel comms} = 4BD / (3 \cdot W_\text{ici})$，那么新方案的通信耗时何时更小？我们解不等式：

$$\begin{align*}
T_\text{model parallel comms} > T_\text{2D comms} \iff \frac{4BD}{3 \cdot W_\text{ici}} > \frac{\sqrt{128} BD}{\sqrt{N} \cdot W_\text{ici}} \\
\iff N > 128 \cdot \left(\frac{3}{4}\right)^2 = 72
\end{align*}$$

对于一般的 $F$，这一条件可以推广为：

$$N > 32 \cdot \left(\frac{F}{D}\right) \cdot \left(\frac{3}{4}\right)^2$$

这告诉我们，只要芯片数量超过 72 颗，采用这种新方案就会更划算。这看起来是个有点反直觉的结果——因为我们以往在大约 ~20 路张量并行时就已经触及 ICI 瓶颈了。但在这里，即使处于通信受限区间，**总通信耗时依然会随着芯片总数 $N$ 的增加而持续下降**（以 $1/\sqrt{N}$ 衰减）！这说明我们可以继续加卡、增大批次、扩展参数规模，并实打实地换来更低的延迟。

{% enddetails %}

<h3 class="next-section">第 7 部分到此结束！想看第 8 部分如何在 TPU 上实战部署 LLaMA 3，请<a href="../applied-inference">点击这里</a>。</h3>

## 附录

### 附录 A：“批次大小 > 240”法则在现实中有多准？

我们前文给出的简单法则——“批次大小必须大于 240 个 token 才能达到计算受限”——大体上是准确的，但忽略了 TPU 在其他操作未占满全部 HBM 带宽时（例如执行跨设备通信期间）提前预取（prefetch）权重的能力。

下图是一个小型 Transformer（d<sub>model</sub>=8192，d<sub>ff</sub>=32768，每层仅含 2 次矩阵乘法）单层耗时的实测曲线（单位：微秒），数据来自[这个 Colab 笔记本](https://colab.sandbox.google.com/drive/1_6krERgtolH7hbUIo7ewAMLlbA4fqEF8?usp=sharing)。你可以看到，在批次大小达到约 240 之前，单步耗时增长得非常缓慢，之后则转为线性上升。

{% include figure.liquid path="assets/img/batch-scaling-latency.png" class="img-fluid img-small" %}

下面是以 tokens / us 计量的实际吞吐量曲线，它把这一点展示得非常清楚。由于这一层约有 600M 参数并做了 4 路分片，我们理论上预期最小延迟约为 365us。

{% include figure.liquid path="assets/img/batch-scaling-throughput.png" class="img-fluid img-small" %}

因此，至少在这个模型上，我们确实观察到吞吐量一直攀升到每个数据并行分片约 BS=240 左右才趋于饱和。

### 附录 B：二维权重驻留分片（2D Weight Stationary Sharding）

随着拓扑规模扩大，如果我们拥有更高维度的互联网格（例如 TPU 的 2D/3D Torus），就可以通过引入第二个分片轴，用 **“二维权重分片（2D Weight Sharding）”** 做进一步优化。我们称之为 **“二维权重驻留（2D Weight Stationary）”**，在 [Efficiently Scaling Transformer Inference 论文](https://arxiv.org/pdf/2211.05102)中有更详尽的阐述。

因为在标准 Megatron 并行中我们只沿隐藏维度 $$F$$ 切分，当采用 1D 分片且芯片数变得很大时，这一维度会变得显著小于 $$E$$（即 $$d_\text{model}$$ 维度）。这意味着在较大批次下，先完成第一层 MLP 计算、再沿隐藏维度执行一部分集合通信，在经济性上可能反而更优。

{% include figure.liquid path="assets/img/2d-weight-stationary.png" class="img-fluid img-small" %}

上图对比了两种方案：

1. **一维权重驻留分片（1D weight-stationary sharding）**，即纯 Megatron 分片：激活值在 AllGather 后完全复制，权重仅沿隐藏维度 F 完全分片。
2. **二维权重驻留分片（2D weight stationary sharding）**：权重同时沿隐藏维度 F 与归约维度 E 进行二维分片，激活值沿 E 维度分片。我们在第一层前沿 (yz) 轴执行 AllGather，随后沿 (x) 轴执行 ReduceScatter。

对于注意力层，在芯片数较少时 Megatron 风格分片也相对简单；但 Megatron 沿 $$n_\text{heads}$$ 维度切分，这为最大可分片路数设下了硬上限。将二维分片改造并应用到注意力层（把原来切分隐藏维度改为切分 $$n_\text{heads}$$ 维度），就能让我们获得继续向上扩展的能力。

### 附录 C：延迟受限的通信（Latency-Bound Communications）

回顾[第 3 部分](../sharding)，我们推导过在由 X 颗芯片组成的 1D 环上（链路全双工带宽为 WICI、单跳延迟为 Tmin），对每颗 TPU 上大小为 B 的张量执行一次 AllGather 的耗时：

$$T_{total} = \max\left(\frac{T_{min} \cdot |X|}{2}, \frac{B}{W_{ICI}}\right)$$

当 B 很大时，墙钟时间（wall clock）基本保持恒定——因为向系统添加更多芯片时，操作所需搬运的数据量与系统总可用带宽会同步按比例放大。

{% include figure.liquid path="assets/img/all-gather.gif" class="img-fluid" %}

然而在延迟优化型推理中，需要搬运的数据量相对很小，针对激活值的集合通信往往会受限于**延迟项**（尤其是小批次场景）。只要数一数完成一次通信需要经过多少跳（hops），就能非常直观地感受到延迟瓶颈。

在 TPU 上，如果通信耗时中与张量大小成正比的那部分低于每跳 1 微秒（一跳指相邻两颗设备间的一次传输），我们就会被实际下发集合通信的固定开销卡住。以 `4.5e10` bytes/s 的单向 ICI 带宽计算，当 $$(\text{bytes} / n_\text{shards}) / 4.5e10 < 1e-6$$ 时，ICI 通信便会进入延迟受限区间。对于 8 路 Megatron 分片，这个门槛对应 `buffer_size < 360kB`。**在推理中，这个门槛其实一点也不小：** 当 `BS=16`、`D=8192` 且采用 int8 时，激活值大小只有 `16*8192=131kB`，也就是说我们已经落入延迟受限区间了。

<p class="takeaway"><strong>核心要点（Takeaway）：</strong>当 $$\text{total bytes} < W_{ICI} \times 1e-6$$ 时，集合通信进入延迟受限区间。例如，在沿 $$Y$$ 轴做模型并行、采用 int8 时，一旦 $$Y > BD / 45,000$$ 就会触发延迟受限。</p>

这里可以和计算屋顶线做一个类比——本质上都是我们在为极小的操作支付固定成本（通信中的固定延迟，矩阵乘法中的显存带宽开销）。

### 附录 D：投机采样（Speculative Sampling）

当我们*极度*看重端到端延迟时，还有一个压箱底的绝招——**投机采样（speculative sampling）**<d-cite key="spec1"></d-cite><d-cite key="spec2"></d-cite>。回顾一下，正常情况下我们从大型 Transformer 中逐个生成 token：

{% include figure.liquid path="assets/img/spec-sampling1.png" class="img-fluid" %}

而在投机采样中，我们先用一个更小、更便宜的模型一口气草拟若干 token，再让大模型统一检验这些结果。用*贪心解码（greedy decoding）*最容易理解这一过程：

{% include figure.liquid path="assets/img/spec-sampling2.png" class="img-fluid" %}

1. 我们先从某个更小、更便宜的模型中贪心采样。理想情况下，这个小模型是经过蒸馏等手段专门训练、用于逼近大模型分布的；但哪怕简单到只用 n-gram 或在小型语料中做 token 匹配，也同样可行。
2. 生成 K 个草稿 token 后，我们用大模型一次性前向计算出截至目前所有这些 token 对应的下一个 token logits。
3. 由于采用贪心解码，我们只需逐位检查小模型生成的 token 是否恰好在大模型给出的所有候选 token 中概率最高。如果其中某个 token 猜错了，就保留最长的正确前缀，把第一个错误 token 替换为大模型的正确 token，然后回到步骤（1）；如果全部猜对，还可以顺便用最后一个正确的 logit 免费多采样出一个额外 token，再回到步骤（1）。

**为什么这能赢下延迟？** 这一方案平均到每个 token 依然需要执行相当于大模型一次前向传播的 FLOPs，但因为我们可以把这批草稿 token 打包在一起、在**单次前向传播**里并行算完，恰好利用了生成阶段*本来就不受计算限制*的特点，相当于“白嫖”闲置算力同时校验了多个 token！

平均而言，每个最终被接受的 token 消耗的 FLOPs 确实变多了（因为部分草稿会被拒绝，而且还要调用草稿模型），但我们把硬件里原本闲置的 FLOPs 榨了出来，再加上小模型极其便宜，总体上仍是净赚。同时，我们在多个生成步之间复用了同一轮 KV 缓存加载，因此**在长上下文下，投机解码甚至还能同时提升吞吐量！** 而且由于每个输出都经过了大模型的严格校验，采样分布与直接用大模型采样完全一致（尽管在非贪心采样下具体随机轨迹会有所不同）。

传统上，投机解码依赖于存在一个与目标模型分布相近的同族小模型（例如用 LLaMA-2 2B 给 LLaMA-2 70B 打草稿），但这样的现成小模型往往并不存在；即便有，若接受率偏低，独立小模型的开销依然可能过高。作为替代方案，把草稿器直接嵌入主模型内部往往更有效——例如在基础模型的较后层外挂一个专用的草稿预测头（drafter head）<d-cite key="eagle"></d-cite><d-cite key="medusa"></d-cite><d-cite key="DeepSeek3"></d-cite>。由于该预测头与主模型共享绝大部分参数，它不仅运行极快，输出分布也与主模型贴合得更紧密。

在普通自回归采样中，每秒 token 数就是单步耗时的倒数。我们依然受制于前文算术强度部分给出的理论最小单步耗时（事实上，投机采样的单步耗时通常比普通自回归采样还要慢不少，但因为平均每步能吐出不止 1 个 token，最终的 tokens/s 反而可以大幅提升）。

{% include figure.liquid path="assets/img/spec-sampling3.png" class="img-fluid" caption="<b>图：</b>展示了 Chinchilla（DeepMind 的 70B 模型）搭配 4B 参数草稿模型时的单步延迟与投机成功率。对于 XSum（自然语言摘要数据集），理想的投机步数约为提前 3–4 个 token；而 HumanEval（代码生成数据集）的可预测性更强，能从更激进的投机步数中获益。" %}

**在非贪心（随机）采样下，投机采样如何工作？** 这会稍微复杂一点，但核心本质是一个受 Metropolis-Hastings 启发的接受-拒绝算法：我们根据 logits 算出 $$P_{\text{draft model}}(\text{chosen token})$$ 与 $$P_{\text{target model}}(\text{chosen token})$$，若两者概率之比小于某个阈值，则按一定概率拒绝该草稿 token（并从修正后的残差分布中重采样）。

这[两篇](https://arxiv.org/abs/2211.17192)[论文](https://arxiv.org/abs/2302.01318)同期独立推导了这一算法，并给出了丰富的实战示例。

<p class="takeaway"><strong>核心要点（Takeaway）：</strong>投机采样是又一个强有力的杠杆，可以用吞吐量换取更优的单 token 延迟。而在批次大小受限的场景下（例如硬件规模较小或 KV 缓存庞大），它甚至能实现延迟与吞吐的双赢。</p>
