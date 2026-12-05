---
layout: distill
title: "实战：在 TPU 上部署 LLaMA 3-70B（Serving LLaMA 3-70B on TPUs）"
# permalink: /main/
description: "让我们仔细剖析如何在 TPU v5e 上部署并服务 LLaMA 3-70B 模型。不同配置在屋顶线（Roofline）下的推理成本有多高？它们的 KV Cache 有多大？我们应该选用多大的批大小（Batch Size）？推理期间参数与激活值又该如何分片（Sharding）？让我们通过一系列估算（back-of-the-envelope estimates），核算生产环境中的推理延迟与吞吐量。"
date: 2025-02-04
future: true
htmlwidgets: true
hidden: false

section_number: 8

previous_section_url: "../inference"
previous_section_name: "第 7 部分：推理"

next_section_url: ../profiling
next_section_name: "第 9 部分：性能剖析"

giscus_comments: true
giscus_discussion: 10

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
  - name: "LLaMA 的推理部署全景"
  - subsections:
    - name: "深入思考吞吐量"
    - name: "Prefill 阶段又该如何考量？"
  - name: "可视化延迟与吞吐量的权衡"
  - name: "实战练习题"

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

> **本章导读**：本章是一场面向生产级推理部署的“手把手算大账”实战，我们将把第 7 部分建立的推理 Roofline 与分片理论直接落地到 **LLaMA 3-70B** 在 **TPU v5e** 集群上的部署场景。你将亲手估算 KV Cache 显存、不同量化精度（bfloat16 / int8 / int4）下的最小切片与临界批大小、模型并行的通信上限，以及分离式推理（Disaggregated Serving）中 Prefill 与 Decode 服务器的配比，并通过交互式图表直观审视长上下文场景下延迟与吞吐量的帕累托前沿（Pareto Frontier）。

*本节将探讨部署 LLaMA-3 需要付出怎样的资源代价，以及推理效率究竟能做到多高。与之前的“实战”章节一样，建议你在点开解答之前，先拿起纸笔自己动手推算一遍！*

## LLaMA 的推理部署全景

让我们先回顾一下 LLaMA 3-70B 的架构规格（可参考[第 6 部分](../applied-training)）：

| **超参数（hyperparam）**      | **数值（value）** |
| --------------------------- | :-------------: |
| $$n_\text{layers}$$ (L)     |       80        |
| $$d_\text{model}$$ (D)      |      8,192      |
| $$d_{ff}$$ (F)              |     28,672      |
| $$n_\text{heads}$$ (N)      |       64        |
| $$n_\text{kv heads}$$ (K)   |        8        |
| $$d_\text{qkv}$$ (H)        |       128       |
| $$n_\text{embeddings}$$ (V) |     128,256     |

让我们从一个最简单的问题开始：**应该选用什么硬件来做推理服务？** 答案基本可以归结为一句话：哪款硬件的单位美元算力（FLOPs / dollar）最便宜，就选哪款。<d-footnote>这并不总是绝对成立——有时更大的 HBM 容量或更高的 ICI 带宽比纯算力更关键，但总体而言这是一个非常好的经验法则。</d-footnote> 正因如此，我们通常会选择在 TPU v5e 上部署推理服务，它是我们目前专攻推理场景的芯片（以下价格取自 2025 年 2 月的 [Google Cloud 定价页面](https://cloud.google.com/tpu/pricing)）：

| **芯片型号（TPU type）** | **bfloat16 FLOPs/s** | **Google Cloud 美元 / 小时** | **FLOPs / $** |
| ---------------------- | :------------------: | :-------------------------: | :-----------: |
| H100                   |        9.9e14        |            $10.8            |    3.3e17     |
| v5p                    |       4.59e14        |            $4.2             |    3.9e17     |
| v5e                    |       1.97e14        |            $1.2             |  **5.8e17**   |

每颗 TPU v5e 芯片仅有 16GB 的 HBM 显存，这迫使我们必须相当激进地对模型进行分片（Sharding）。下面让我们从几个最关键的基础量入手展开分析：

**问题：** LLaMA 3-70B 平均每个 token 的 KV Cache 有多大？*你可以假设我们采用 int8 精度存储 KV Cache。这个数值决定了我们在给定拓扑结构下能塞进多大的批大小（Batch Size）。*

{% details 想清楚后点击这里查看解答！ %}

LLaMA 3-70B 共有 8 个 KV 头（KV heads），因此每个 token 的 KV Cache 大小为 `2 * K * H * L = 2 * 8 * 128 * 80 = 160kB`。

**请注意这个体积有多庞大！** 如果上下文序列长度达到 32k token（如今这非常常见），单条序列就需要占用 `160e3 * 32,768 = 5.3GB / sequence`。当批大小 BS=240 时，KV Cache 总量高达 1.3TB！由于单颗 TPU v5e 只有 16GB 显存，光是装下这些数据就需要约 `(70e9 + 1.3e12) / 16e9 = 86` 颗 TPU v5e 芯片。同时也不妨对比一下：模型参数本身才占 70GB，而 KV Cache 却远超参数体积。

{% enddetails %}

**问题：** 假设我们希望在批大小为 32、序列长度为 8192 的条件下部署 LLaMA 3-70B，且所有数据（参数与 KV Cache）均采用 int8 精度。这总共会占用多少显存？能够承载这一配置的最小 TPU 切片（Slice）是什么？

{% details 点击查看解答 %}

由于 int8 精度下每个 token 的 KV Cache 为 `160e3` 字节，总 KV 显存占用为 `160e3 * 8192 * 32 = 41.9e9` 字节。模型参数每个占 1 字节，共 `70e9` 字节。因此，总显存占用为 `41.9e9 + 70e9 = 112GB`。

我们能使用的最小切片至少需要 `112e9 / 16e9 = 7` 颗 TPU，向上取整到合法的偶数拓扑规模，即 TPU v5e `4x2`（8 颗芯片）。不过这个空间已经非常紧绷，一旦算上其他运行时开销可能装不下，因此实际中我们至少可能需要一个 `4x4` 切片（或者调小批大小）。

{% enddetails %}

**问题：** 在上述批大小和量化配置下，部署在 TPU v5e `4x2` 上时，每步解码（Decode Step）的延迟大约是多少？吞吐量（tokens / sec / chip）又是多少？如果换成 `4x4` 呢？*假设我们在 bfloat16 下执行浮点运算（FLOPs），且所有张量都已充分分片。*

{% details 点击查看解答 %}

我们可以直接套用上一节给出的通用公式：

$$\begin{align*}
\tiny \text{Theoretical Step Time (General)} = \underbrace{\frac{\text{Batch Size} \times \text{KV Cache Size}}{\tiny \text{Total Memory Bandwidth}}}_{\text{Attention (always bandwidth-bound)}} + \underbrace{\max\left(\frac{2 \times \text{Batch Size} \times \text{Parameter Count}}{\text{Total FLOPs/s}}, \frac{\text{Parameter Size}}{\text{Total Memory Bandwidth}}\right)}_{\tiny \text{MLP (can be compute-bound)}}
\end{align*}$$

由于这里权重是 int8 而浮点计算在 bfloat16 下执行，临界批大小（Critical Batch Size）大约为 120。我们也可以手动算出右侧 $\max$ 中的两项，不过这个计算此前已经重复过多次了。**显然，此时无论是矩阵乘法还是注意力计算，我们都深处于显存带宽受限区（Memory-bound Regime）。**

因此，纯粹从显存带宽出发，单步延迟基本就是 `(KV size + param size) / (8 * HBM bandwidth) = 112e9 / (8 * 8.2e11) = 17ms`。**所以理论上的单步时间约为 17ms。** 对应的系统总吞吐量为 `32 / .017 = 1882 tokens / sec`，折合单芯片吞吐量为 `1882 / 8 = 235 tokens / sec / chip`。

这里还有一个需要注意的前提：检查矩阵乘法是否会受限于芯片间互联带宽（ICI-bound）。此处我们可以将 2 个拓扑轴都用于模型并行，因此理论上只有当 $Y > 2 * F / 2200 = 2 * 28672 / 2200 = 26$ 时才会受限于 ICI 通信——我们当前只有 8 颗芯片，完全绰绰有余！

如果换成 `4x4`（16 颗芯片）运行，在 ICI 通信上依然毫无压力，此时单步延迟会减半至 `17 / 2 = 8.5ms`，而单芯片吞吐量保持不变。

{% enddetails %}

### 深入思考吞吐量

现在让我们花一点时间纯粹从吞吐量（Throughput）的视角来思考问题。在优化吞吐量时，我们的目标是进入计算受限区（Compute-bound），也就是尽可能吃满 TPU 矩阵乘法单元（MXU）的全部算力。通常这意味着我们要尽可能增大批大小，让每次权重加载都能伴随尽可能多的计算量。

**问题：** 在 TPU v5e 上，如果权重和激活值都使用 bfloat16，批大小需要达到多大才能让矩阵乘法进入计算受限区？如果采用 int8 权重但用 bfloat16 执行 FLOPs 呢？如果 int8 权重配合 int8 FLOPs 又会怎样？

{% details 点击查看解答 %}

正如第 7 部分所讨论的，对于任意满足 $B \ll D, F$ 的 bfloat16 矩阵乘法，有：

$$\begin{equation*}
T_\text{math} > T_\text{comms} \leftrightarrow \frac{2BDF}{2DF} \geq \frac{\text{TPU bfloat16 FLOPs/s}}{\text{HBM bandwidth}} = 240
\end{equation*}$$

当权重变为 int8 时，分母中的权重字节数少了一个系数 2，因此不等式变为 $2BDF / DF = 2B > 240$，等价于 $B > 120$——临界批大小直接砍半。这对推理部署非常有利！而当我们同时采用 int8 权重与 int8 FLOPs 时，分子中的 TPU 峰值算力需要替换为 int8 算力，它从 bfloat16 的 `1.97e14` 翻倍至 `3.94e14`。这意味着临界批大小又回到了起点，大约为 $B > 240$。

“int8 权重 + bfloat16 算力”（即常说的 W8A16）的组合在工程实践中非常普遍，因为对参数做无损量化往往比用低精度执行算术运算容易得多。

{% enddetails %}

**问题：** 在 8k 上下文长度下，分别使用 bfloat16、int8 和 int4（同时应用于参数与 KV Cache）部署 LLaMA 3-70B，所需的最小 TPU v5e 拓扑分别是什么？*在这道题中，你可以先假设 KV Cache 体积小到可以忽略不计。*

{% details 点击查看解答 %}

这道题很简单！如果我们能接受极小的批大小，那么唯一的约束就是把模型参数装进 HBM，也就是 `ceil(num_params * sizeof(dtype) / HBM per TPU)`，即 `ceil(70e9 * sizeof(dtype) / 16e9)`，再向上取整到最接近的合理拓扑（2 的幂次倍数）：

| 精度（dtype） | 参数体积 | 单 token KV Cache 大小 | 理论最少 TPU v5e 数 | 实际最小切片 | 剩余 HBM（用于 KV Cache，GB） | 8k 上下文下可容纳的 KV 序列数 |
| :----------: | :-----: | :-------------------: | :----------------: | :----------: | :-------------------------: | :-------------------------: |
|     bf16     |  140GB  |         324kB         |        8.75        | 4x4 = 16 芯片 |             116             |             43              |
|     int8     |  70GB   |         162kB         |        4.38        | 4x2 = 8 芯片  |             58              |             43              |
|     int4     |  35GB   |         81kB          |        2.81        | 2x2 = 4 芯片  |             29              |             43              |

这非常酷！它告诉我们只要愿意，甚至能把 LLaMA 70B 塞进一张 TPU v5e `2x2`（仅 4 颗芯片）里。不过你也会立刻注意到，此时能容纳的 KV Cache 序列数非常少——而这正是我们的最大批大小！这意味着算力利用率（FLOPs utilization）会非常糟糕。为了把批大小推高到 240，我们其实非常乐意使用更大规模的拓扑。

{% enddetails %}

**问题：** 假设我们在上述各个最小拓扑上都塞满 HBM、使用能放下的最大批大小，那么每步生成（Generate Step）的预期延迟是多少？

{% details 点击查看解答 %}

这同样非常直观，因为我们选定的批大小恰好塞满了全部 HBM！于是问题就退化为：把一整颗 TPU v5e 的 HBM 数据全部搬运进 MXU 需要多长时间？也就是 `v5e HBM / v5e HBM memory bandwidth = 16GB / 8.2e11 = 19ms`，即 **19ms / step**。假设生成内容的中位长度为 512 个 token，那么完整解码一条请求大约需要 9 秒。需要注意的是，如果减小批大小，延迟可以略微下降——例如在 int4 精度下，如果只考虑加载模型参数本身（此时 HBM 未被塞满），最低延迟大约是 10ms / step。

{% enddetails %}

<p class="takeaway"><strong>要点总结</strong>：我们始终可以通过计算“将全部模型参数从 HBM 加载到 MXU 需要多长时间”来估算解码延迟的下界。当 KV Cache 较小时，你可以把每一层想象成逐块读取权重、算完即丢的过程。除非批大小很大或者存在大量跨设备通信，否则这个下界通常相当准确（误差在 1.5 倍以内）。而当批大小变大后，我们必须把 KV Cache 的读取时间也纳入建模，因为此时它已经盖过了参数读取的开销。</p>

同理，在算力受限区（FLOPs-bound regime，例如训练或大批量推理），我们可以直接使用忽略通信开销的理论下界：$$\text{Total FLOPs} / (N \cdot C) = 2 \cdot \text{param count} \cdot B / (N \cdot C)$$。

**问题：** 在上述三种精度配置下，单芯片吞吐量（以每秒查询数 queries / chip，即 QPS / chip 计）分别是多少？*你可以假设解码生成的中位长度为 512 个 token。*

{% details 点击查看解答 %}

这是一个至关重要的问题，因为它直接对应着每 token 的推理成本（cost / token）。

在中位解码长度为 512 token 的假设下，单芯片吞吐量就是 $$B / (\text{per-step latency} \cdot \text{median steps} \cdot N) \approx 43 / (0.019 * 512 * N)$$。这大约等于 $$(4.42 / N)$$ QPS，将各自的芯片数 $$N$$ 代入即可得到：

| 精度（dtype） | QPS / chip |
| :----------: | :--------: |
|   bfloat16   |    0.27    |
|     int8     |    0.55    |
|     int4     |    1.11    |

需要注意的是，这组数字其实偏乐观，因为它完全忽略了前向传播过程中的工作内存（Working Memory，即分配给激活值与注意力中间结果的显存）。配合 FlashAttention 后这一假设倒也不算离谱，但距离真实情况仍有差距，实际数值大约只有这里的一半左右。为了榨取出绝对意义上的峰值吞吐量，我们通常需要将芯片数量扩大到两倍以上，并大幅提高批大小。

{% enddetails %}

**问题：** 如果我们将上述每个例子的拓扑规模翻倍，峰值吞吐量会如何变化？

{% details 点击查看解答 %}

如果我们在 bfloat16 下改用 `4x8` 切片，加载完权重后将剩下 372GB 显存用于存放 KV Cache，从而把批大小提升至 140。由于每颗芯片仍然塞满 HBM，单步时间保持不变，于是单芯片吞吐量变为 `14.39 / num_chips`，具体如下：

|    精度与拓扑配置    | QPS / chip |
| :----------------: | :--------: |
| bfloat16 (on 4x8)  |    0.44    |
|   int8 (on 4x4)    |    0.90    |
|   int4 (on 2x4)    |    1.80    |

继续扩大规模还能带来更显著的收益！这里的核心洞见在于：**当你受限于 KV Cache 显存容量时，能够装下模型的最小拓扑往往并不是性价比最高、性能最强的拓扑。**

{% enddetails %}

**问题：** 现在让我们深入剖析分片（Sharding）问题。假设我们希望在 TPU v5e `4x8` 上以 bfloat16 精度提供推理服务。在生成（Generation）阶段，我们应当采用什么分片策略？能否避免陷入通信受限（Communication-bound）？

{% details 点击查看解答 %}

正如上一节所讨论的，在生成阶段我们实际上只有一种核心分片选择：模型并行（Model Parallelism，即张量并行）。那么模型并行最多能做到多少路才不会沦为通信受限？根据上一节的结论，模型大致会在满足以下条件时受限于通信：

$$Y > \frac{F \cdot M_Y}{2200}$$

对于 LLaMA 3-70B，我们有 `F = 28,672`。如果沿 2 个拓扑轴进行模型分片，那么上限大约为 $$Y = 28672 \cdot 2 / 2200 = 26$$。这意味着一般而言我们最多只能扩展到 16 颗芯片而不受通信拖累——也就是说可以很好地跑在 `4x4` 上，但跑在 `4x8` 上就会撞墙。况且由于现实中计算与通信无法做到完美重叠（Overlap），就连这个理论估算都还是偏乐观的。

**结论：我们实际上无法在 `4x8` 上用纯模型并行高效服务。** 在这种场景下，最好的选择是 `4x2`，*顶多*用到 `4x4`。

不过，正如我们之前讨论过的，当批大小较小时，我们往往能够施展更大路数的模型并行而不会显著损害吞吐量，因为此时模型本就处于显存带宽受限区，而非算力受限区。前面提到过这个临界值大致是 $Y=F / (8\cdot B)$，因此若批大小为 64，理论上我们最多可以做到 `Y = 28,672 / (8 * 64) = 56` 路模型并行才会受限于 ICI 通信。为了做个量级核验（Sanity Check），我们可以直接比较单个矩阵乘法的 $T_\text{ici comms}$、$T_\text{hbm comms}$ 和 $T_\text{math}$。显然有：

$$\begin{align*}T_\text{ici comms} = \frac{2BD}{W_\text{ici}} && T_\text{hbm comms} = \frac{2DF}{Y \cdot W_\text{hbm}} && T_\text{math} = \frac{2BDF}{Y \cdot C}\end{align*}$$

对于 `4x8`（32 芯片），代入可得 $T_\text{ici comms}$ = `(2 * 64 * 8192) / 9e10 = 11us`，$T_\text{hbm comms}$ = `(2 * 8192 * 28,672) / (32 * 8.2e11) = 18us`，而 $T_\text{math}$ = `(2 * 64 * 8192 * 28,672) / (32 * 1.97e14) = 4us`。可见理论上我们依然处于 HBM 带宽受限状态，这是个好消息！*注意：从 `4x4` 扩展到 `4x8` 在吞吐量层面可能并没有帮助，但它能够有效降低延迟！*

再回头看看 int8 和 int4 的配置（分别是 `4x4` 和 `2x4`），它们*完全可以*用纯模型并行跑得很好。由此我们发现，量化除了带来更快的算力与更小的显存外，还带来了另一项实打实的优势：它让我们在撞上通信墙之前能够使用更大的批大小。**因此这个故事的结局是：在 bfloat16 的 `4x8` 上我们无法达到峰值吞吐，但对于 int8 和 int4 配置，纯模型并行完全可行。**

{% enddetails %}

<p class="takeaway"><strong>工程提示</strong>：有效模型并行度的上限取决于 $$d_{ff}$$ 以及用于分片的拓扑轴数。根据模型规模的不同，这一上限通常落在 8 到 32 之间。你也可以突破这一上限以换取更低的延迟，但代价是会损失一部分吞吐量。</p>

### Prefill 阶段又该如何考量？

到目前为止我们基本忽略了预填充（Prefill）阶段，因为它的性能建模要简单得多。现在让我们把几个概念串联起来，拼出端到端推理服务的完整图景。

**问题：** 假设我们在 Prefill 阶段实现了 40% 的算力利用率（FLOPs utilization / MFU）。在 16 颗 TPU v5e 芯片上，对一段长度为 8192 的提示词做一次 Prefill 需要多长时间？

{% details 点击查看解答 %}

在 8k token 的输入规模下，我们稳稳地处于计算受限区，因此只需要按 FLOPs 核算即可。模型有 `70e9` 个参数，每次前向传播消耗约 `2 * 70e9 * B` 次浮点运算。在 40% MFU 下，耗时约为 `2 * 70e9 * 8192 / (16 * 1.97e14 * 0.4) = 0.91s`。相比前面看到的十几毫秒解码步长，这其实是一笔相当可观的延迟！

{% enddetails %}

**问题：** 假设请求的 Prefill 中位长度为 8192 token，解码（Decode）中位长度为 4096 token，生成阶段的批大小为 32。平均每个解码步会有多少条序列完成生成？平均每步又会从 KV Cache 中驱逐（Evict）多少个 token？

{% details 点击查看解答 %}

这个问题相当直接。既然解码的中位长度是 4096 token，那么平均每生成 4096 个 token 就会有一条序列结束（即每条序列每步有 1 / 4096 的概率结束）。在批大小为 32 时，平均每步有 `32 / 4096` 条序列被驱逐。由于完成时的 KV Cache 长度大约为 `8192 + 4096`，因此平均每步驱逐的 token 数为 `32 * (8192 + 4096) / 4096 = 96` 个。推广到一般情形，公式为 $B * (P + G) / G$，其中 $P$ 和 $G$ 分别代表 Prefill 长度和生成长度。

{% enddetails %}

**问题：** 假设我们采用分离式推理服务（Disaggregated Serving），Prefill 中位长度为 8192，解码中位长度为 512，且沿用上面算出的 bfloat16 Prefill 与生成延迟。为了让两类服务器都保持满载饱和，Prefill 服务器与生成服务器的配比应当是多少？

{% details 点击查看解答 %}

这是一道很有意思的题。设 $P$ 为 Prefill 服务器数量，$G$ 为生成服务器数量。从宏观上看，这是一个流水线匹配问题：Prefill 侧以 `P / prefill_latency` 的速率向系统输入新序列，而生成侧以 `B * G / (generate_latency * median_decode_length)` 的速率消费并吐出完成序列。前面我们算得单次 Prefill 耗时 `910ms`，在批大小为 43（这里姑且近似为 32）时单步解码耗时 `19ms`。因此供需平衡条件为 `P / 0.91 = 32 * G / (0.019 * 512)`，解得 `P = 3G`——也就是说，我们需要的 Prefill 服务器数量大约是生成服务器的 3 倍！

{% enddetails %}

## 可视化延迟与吞吐量的权衡

让我们继续聚焦 LLaMA 70B，直观看看生成阶段在不同批大小下的延迟与吞吐量表现。正如上一节我们在 PaLM 模型上所展示的那样，这会勾勒出一条吞吐量与延迟的帕累托前沿（Pareto Frontier）。这里我们固定采用 16 路张量并行（Tensor Parallelism），因为这是在 MLP 块中保持计算受限的合理上限，对应的硬件拓扑是 TPU v5e `4x4`。**拖动下方的滑块可以调节上下文序列长度，直观观察更大的 KV Cache 带来的影响。**

<figure class="plotly-embed">
  <iframe src="{{ 'assets/plotly/pareto.html' | relative_url }}" title="Latency/throughput Pareto frontier for LLaMA 3-70B" loading="lazy" scrolling="no"></iframe>
  <figcaption><b>图：</b>LLaMA 3-70B（int8 权重，16 路张量并行）在 TPU v5e 4x4 上的单芯片吞吐量 vs. 单 token 延迟曲线，沿曲线变化的参数为批大小（Batch Size）。拖动滑块可切换上下文长度；每条曲线的终点对应 KV Cache 刚好填满 HBM 时的最大批大小。</figcaption>
</figure>

* **请留意成本与延迟之间的权衡有多么剧烈。** 仅仅以单 token 延迟翻倍为代价，我们就能将单 token 成本降低大约 100 倍！同时，单步延迟的范围横跨了从低批大小的 5.5ms 到超大批大小的 20ms。
* 注意在 2k 上下文长度下，当批大小触及 120 的 Roofline 拐点（之所以是 120，是因为这里使用 int8 权重 + bf16 FLOPs）时，吞吐量便在约 1 token / ms / chip 处趋于平缓。然而随着序列长度不断增加，显存再也装不下 120 的批大小，因此我们永远无法触及算力完全饱和的拐点。
* 还可以注意到，在同等吞吐量下，大上下文/大批大小时的延迟要高出许多，因为此时 KV Cache 加载已经取代参数加载成为主导瓶颈。

为了更透彻地理解这一现象，我们可以将成本与延迟的来源进一步拆解为三个部分：参数加载时间（param loading time）、KV 加载时间（KV loading time）以及浮点计算时间（FLOPs time）。图中阴影区域代表 MLP 块进入计算受限区的范围。

<figure class="plotly-embed">
  <iframe src="{{ 'assets/plotly/latency_breakdown_log.html' | relative_url }}" title="Decode step time breakdown for LLaMA 3-70B" loading="lazy" scrolling="no"></iframe>
  <figcaption><b>图：</b>LLaMA 3-70B 在 TPU v5e 4x4 上单步解码耗时随批大小的变化拆解，分为参数加载、KV Cache 加载和 FLOPs 计算三部分。总耗时等于 KV 加载时间加上“参数加载与 FLOPs 耗时二者中的较大值”。拖动滑块可改变上下文长度。</figcaption>
</figure>

这张图极具说服力。你可以清楚地看到：起初参数加载占据了绝大部分延迟，直到批大小增长到足够大，FLOPs 计算和 KV Cache 加载才开始变得显著。尤为引人注目的是，在所有超过 2048 的序列长度上，花在 KV Cache 加载上的时间都要超过花在 FLOPs 计算上的时间！**因此，尽管增大批大小依然能提升硬件利用率，但在长上下文场景下，KV Cache 的读取始终主导着总单步耗时。**

<p class="takeaway"><strong>要点总结</strong>：对于 LLaMA 3-70B 而言，在几乎所有上述配置中，我们都严重受限于 KV Cache 的显存带宽（以及 HBM 容量），这再次凸显出缩减 KV Cache 体积对提升生成吞吐量有多么关键。同时别忘了，延迟与吞吐量之间的剧烈权衡在这里依然主导着一切决策。</p>

{% details 实现这套屋顶线计算的代码其实非常简单。 %}

以下是计算上述 Roofline 曲线的完整代码：

```py
import numpy as np

num_chips = 16  # 固定总模型并行路数为 16
bytes_per_param = 1  # int8 表示每个参数占 1 字节
param_count = 70e9
param_size = bytes_per_param * param_count
sequence_length = 8192  # 可按需调整该上下文长度

hbm_bandwidth = 8.20E+11  # TPU v5e HBM 带宽
flops = 1.97E+14  # TPU v5e bf16 算力

def kv_cache_size(bs):
    return 2 * bs * 128 * 8 * 80

def min_topology(bytes):
    return 2 ** np.ceil(np.log2(bytes / 16e9))

def get_max_batch_size(
    num_chips: int,
    sequence_length: int,
    param_size: float,
) -> int:
  batch_sizes = np.arange(1, 1024, 4)
  kv_sizes = kv_cache_size(sequence_length * batch_sizes)
  required_chips = min_topology(kv_sizes + param_size)
  max_idx = np.where(required_chips <= num_chips)[0][-1]
  return max_idx

max_idx = get_max_batch_size(
    num_chips=num_chips,
    sequence_length=sequence_length,
    param_size=param_size,
)  # 计算显存可容纳的最大批大小
batch_sizes = np.arange(1, 512, 1)[:max_idx]
kv_sizes = kv_cache_size(sequence_length * batch_sizes)

kv_comms_time = kv_sizes / (num_chips * hbm_bandwidth)

param_comms_time = param_size / (num_chips * hbm_bandwidth)
param_comms_time = np.asarray([param_comms_time] * batch_sizes.shape[0])

flops_time = 2 * param_size * batch_sizes / (num_chips * flops)  # 按 2ND 近似成立

mlp_time = np.maximum(flops_time, param_comms_time)
attn_time = kv_comms_time  # 生成阶段注意力始终受限于显存带宽

latency = 1000 * (mlp_time + attn_time)
throughput = batch_sizes / (latency * num_chips)
```

请注意代码是如何极其明确地将延迟拆分为两个来源（KV 加载与参数加载），并体现出 MLP 延迟取决于 FLOPs 与显存通信时间二者中较大者的。

{% enddetails %}

你也可以通过下方的交互式模拟器，自由调节量化精度（bf16 / int8 / int4）、并发批大小 $B$ 与上下文长度 $S$，亲身感受不同配置下 LLaMA 3-70B 的解码延迟、系统吞吐与显存占用变化：

<div class="interactive-widget" data-widget="inference-sim"></div>

## 实战练习题

这里准备了若干道练习题。其中一部分与上文推导过的内容有所呼应，但对加深理解非常有帮助。

**问题 1：** LLaMA 3-405B 每次前向传播平均每个 token 需要多少 FLOPs？假设处于算力受限区（FLOPs-bound），在 $N$ 颗 TPU v5e 芯片上执行一次前向传播的耗时下界是多少？如果处于通信/显存带宽受限区（Comms-bound）又如何？*暂且忽略单卡放不下该模型的事实。*

**问题 2：** 假设我们要用批大小 BS=240、int8 权重和 int8 KV Cache 部署 LLaMA 3-8B。请问（a）模型参数、（b）KV Cache 以及（c）峰值工作激活值（粗略估算）分别占用多少字节？能够运行这一配置的最小拓扑是什么？

**问题 3：** 你会如何在 TPU v5e 上部署 LLaMA 3-405B？假设采用 int8 权重与 bfloat16 FLOPs。若业务给出了严格的 15ms / token 延迟上限，能达到最高吞吐量的部署配置是什么？理论上的最小单步耗时又是多少？

**问题 4：** 学习大语言模型最好的方式就是亲手从零实现一个。搭建完整的训练流水线既繁琐又昂贵，但把你可以直接从 [HuggingFace 下载](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/)的已训练权重改造成一个可运行的推理实现，则极具启发意义。大致上，你可以尝试按以下步骤推进：

1. 下载 LLaMA 3-8B 权重并在 Colab 中加载。对权重做可视化（我个人很喜欢用 [TreeScope](https://github.com/google-deepmind/treescope) 来做这件事），看看你能否认出每一个张量。统计一下参数总量：它和你的预期一致吗？MLP 与注意力（Attention）各自占了多少参数？

2. 实现模型的完整前向传播。一开始不必操心 Prefill/Decode 分离或任何花哨的优化，只要做到输入一段序列、能输出合理的下一个 token 概率分布即可。你应该能喂入一段提示词，拿到概率分布，挑出概率最高的那个 token，再循环重复。这是一种很慢但完全可用的采样循环。尽量只对照 LLaMA-3 论文来做，但也可以把 [`jax-ml/jax-llm-examples/llama3`](https://github.com/jax-ml/jax-llm-examples/tree/main/llama3) 仓库作为细节参考（务必留心位置编码和因果掩码）。你的目标是让模型吐出连贯通顺的文本。*只要能申请到超过 16GiB HBM 的单颗 TPU，这些都可以跑在单卡上。*

3. 现在该提速了。动手实现 KV Caching：把前向传播中算出的 Key/Value 激活值保存下来，在后续生成步中直接对它们做注意力计算。这会让你的采样循环快上一个数量级。

4. 实现分离的 Prefill 服务器与 Decode 服务器。你可以把它们部署在不同的芯片组上：Prefill 服务器一次处理单条提示词，完成后将状态发送给负责批量处理 token 的 Decode 服务器。

5. 用 Pallas 实现 FlashAttention。这会大幅提升注意力计算的效率。*我认为尽量不看参考答案、独立尝试实现它非常有益。*

<h3 class="next-section">以上就是第 8 部分的全部内容！想进入第 9 部分深入探索 XLA 与 TPU 性能剖析（Profiling），请点击<a href="../profiling">这里</a>。</h3>
