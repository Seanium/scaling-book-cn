---
layout: distill
title: "如何对 TPU 程序做性能剖析（How to Profile TPU Programs）"
# permalink: /main/
description: "到此为止，本系列文章一直在从理论层面展开讨论：基于硬件屋顶线（Roofline）进行粗略的纸笔估算。这种理解能帮你走得很远，但许多性能优化最终还是落脚于工程实践细节：XLA 编译器如何工作，以及当编译器表现不如预期时，如何使用 JAX/TensorBoard Profiler 等性能剖析工具定位问题并加以解决。本章将重点探讨这些内容。"
date: 2025-02-04
future: true
htmlwidgets: true
hidden: false

section_number: 9

previous_section_url: "../applied-inference"
previous_section_name: "第 8 部分：部署 LLaMA"

next_section_url: ../jax-stuff
next_section_name: "第 10 部分：JAX"

giscus_comments: true
giscus_discussion: 11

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
  - name: "从宏观视角看 TPU 软件栈"
  - name: "JAX Profiler：多用途 TPU 性能剖析工具"
  - subsections:
    - name: "Trace Viewer（时间线视图）"
    - name: "如何读懂一个 XLA 算子"
    - name: "Graph Viewer（计算图视图）"
    - name: "分析一个（近似）真实的性能剖析示例"
    - name: "Memory Profile（内存剖析）"
  - name: "实战练习"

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

> **本章导读**：前面八章从理论层面建立了屋顶线模型与并行计算核算方法，本章则带你走进真实的 TPU 性能调优现场。你将了解从高层 JAX 代码经由 StableHLO、HLO 到 LLO 与机器码的完整编译链路，掌握如何使用 **JAX/TensorBoard Profiler（XProf）** 的 **Trace Viewer**、**Graph Viewer** 与 **Memory Profile** 三大视图，学会读懂 HLO 算子语法与内存分块布局（Tiling）标记，并通过真实 Transformer 剖面案例将实测耗时与屋顶线理论值逐一核对。

## 从宏观视角看 TPU 软件栈

Google 为 TPU 编程提供了一整套不同层级的 API，涵盖从高层的 JAX 代码到底层的 Pallas 或 HLO。绝大多数开发者只需编写 JAX 代码——它允许你用类似 NumPy 的抽象线性代数风格编写程序，并自动编译以高效运行在 TPU 上。

下面是一个简单的例子：一段将两个矩阵相乘的 JAX 程序：

```py
import jax
import jax.numpy as jnp

def multiply(x, y):
  return jnp.einsum('bf,fd->db', x, y)

y = jax.jit(multiply)(jnp.ones((128, 256)), jnp.ones((256, 16), dtype=jnp.bfloat16))
```

通过调用 `jax.jit`，我们指示 JAX 追踪（trace）该函数并生成一种更底层的中间表示（Intermediate Representation，IR），称为 [StableHLO](https://openxla.org/stablehlo)——一种面向机器学习计算的平台无关 IR；随后 XLA 编译器会将其进一步降级（lower）为 HLO（High-Level Optimizer IR）。编译器会运行大量优化 Pass，以决定算子融合（fusion）、内存布局（layout）及其他关键细节，最终得到我们在 JAX 性能剖析报告（profile）中看到的 HLO。这份 HLO 以类似 LLVM 的计算图形式表示了 JAX 代码中所有的核心线性代数运算（矩阵乘法、逐点运算、卷积等）。例如，上面这段程序对应的精简版 HLO 如下所示<d-footnote>要获取这段 HLO，你可以运行 `jax.jit(f).lower(*args, **kwargs).compile().as_text()`。</d-footnote>：

```c
ENTRY %main.5 (Arg_0.1: f32[128,256], Arg_1.2: bf16[256,16]) -> f32[16,128] {
  %Arg_1.2 = bf16[256,16]{1,0} parameter(1), metadata={op_name="y"}
  %convert.3 = f32[256,16]{1,0} convert(bf16[256,16]{1,0} %Arg_1.2),
  %Arg_0.1 = f32[128,256]{1,0} parameter(0), metadata={op_name="x"}
  ROOT %dot.4 = f32[16,128]{1,0} dot(f32[256,16]{1,0} %convert.3, f32[128,256]{1,0} %Arg_0.1), lhs_contracting_dims={0}, rhs_contracting_dims={1},
}
```

我们稍后会详细解释 HLO 的语法，不过现在只需注意到它其实与上面的 JAX 代码对应得相当直观。例如：

```c
ROOT %dot.4 = f32[16,128]{1,0} dot(f32[256,16]{1,0} %convert.3, f32[128,256]{1,0} %Arg_0.1), lhs_contracting_dims={0}, rhs_contracting_dims={1}
```

正是上述真正的矩阵乘法，它将两个 f32 矩阵分别沿着第 0 维和第 1 维进行收缩相乘。

**为了把这份 HLO 转换为可以在 TPU 上执行的代码，XLA 编译器会先将其降级为 LLO**（Low-Level Optimizer，底层优化器）IR。LLO 直接对 TPU 硬件编程，负责调度不同内存层级之间的数据拷贝、将数组推入脉动阵列（systolic array）等操作。LLO 代码包含一系列底层原语，用于把缓冲区送入脉动阵列、拉回计算结果，以及调度在 TPU 不同内存区域之间通信的 DMA（直接内存访问）。完成向 LLO 的降级后，编译器再将其编译为机器码，加载进 TPU 的指令内存（IMEM）并执行。

当程序运行速度低于预期时，我们主要还是在 JAX 层级进行优化以提升性能。但要做到这一点，我们往往需要理解 HLO 的部分语义，以及代码在 TPU 上究竟是如何运行的。而当底层出现问题、高层手段无能为力时，我们还可以祭出另一道“逃生舱门”——用 [Pallas](https://jax.readthedocs.io/en/latest/pallas/tpu/details.html) 编写自定义核函数（kernel）。为了查看程序的 HLO 及其运行时统计信息，我们需要借助 JAX Profiler。

## JAX Profiler：多用途 TPU 性能剖析工具

JAX 内置了一款多用途的 TPU 性能剖析工具（Profiler），集成了多种实用视图，帮助你洞察程序在 TPU 上运行时的真实细节。你可以利用 `jax.profiler` 模块在程序运行时抓取追踪日志（trace），记录从每个子组件的耗时、各段程序的 HLO，到显存占用等在内的全方位信息。例如，下面这段代码会将追踪结果导出到 `/tmp/tensorboard` 目录下的文件中，随后即可在 TensorBoard 中打开查看（[这里](https://docs.jax.dev/en/latest/profiling.html#tensorboard-profiling)有一份手把手的分步指南）。

```py
import jax
with jax.profiler.trace("/tmp/tensorboard"):
  key = jax.random.key(0)
  x = jax.random.normal(key, (1024, 1024))
  y = x @ x
  y.block_until_ready()

# 现在你可以在 Google Colab 中用以下命令加载 TensorBoard：
#
# !pip install -U xprof
# !pip install -U protobuf
# %load_ext tensorboard
# %tensorboard --logdir=/tmp/tensorboard
#
# 或者在外部终端中运行：
#
# > tensorboard --logdir=/tmp/tensorboard
#
```

以下是你在 Profiler 中可以执行的操作总览：

{% include figure.liquid path="assets/img/xprof-overview.png" class="img-fluid" %}

进入 TensorBoard 后，Profiler 提供了几个最核心的标签页，帮助你全面理解程序行为：

1. **Trace Viewer（时间线视图）**：以详细的时间线展示 TPU 上实际发生的一切操作。
2. **Graph Viewer（计算图视图）**：展示 HLO 计算图，让你看清程序各部分的数据流向以及张量是如何分片（sharded）的。
3. **Memory Profile 与 Memory Viewer（内存剖析与内存视图）**：直观展示你的程序消耗了多少显存。

虽然完整分享性能剖析文件略显不便，但[这里](https://ui.perfetto.dev/#!/?s=fa9f13b487bde622707c1a503f9227c34594760a)提供了一个 Perfetto 链接，至少包含了某个简易 Transformer 的 Trace Viewer 部分。如果你想亲自生成完整的 JAX/TensorBoard 追踪日志并动手探索，可以使用[这个 Colab](https://colab.research.google.com/drive/1_6krERgtolH7hbUIo7ewAMLlbA4fqEF8?usp=sharing)。

### Trace Viewer（时间线视图）

**Trace Viewer 很可能是整个 Profiler 中最有用的组件。** 下面的示例展示了一个简易 Transformer 的时间线，并对其中的关键片段做了标注——这些名称均来自我们在代码中添加的标签。

{% include figure.liquid path="assets/img/trace-viewer.png" class="img-fluid" %}

Trace Viewer 按时间顺序展示了每个 TPU 核心上发生的所有操作。这里我们只查看 TPU:0，因为通常所有 TPU 核心执行的指令都是一致的。有几点需要重点留意：

1. 最上方的一行（XLA Ops）展示了 TPU 上实际执行的算子（名称即 HLO 算子名）。下方其余各行则是基于 `jax.named_scope`、`jax.named_call` 以及 Python 调用栈生成的近似追踪层级。
2. 观察不断重复出现的模块，我们就能分离出单个 Transformer 层。结合源码以及对 Transformer 结构的理解，我们还可以分辨出哪一部分属于注意力（Attention），哪一部分属于多层感知机（MLP）。
3. 点击任意一个 XLA 算子，就能查看它源自哪一行代码（这对读懂时间线大有帮助），并能看到直达 Graph Viewer 的跳转链接。

<p class="takeaway"><strong>提示：</strong>你可以在 Trace Viewer 中使用类似“电子游戏”的键位操作进行导航——按 A/D 键左右平移，按 W/S 键放大缩小。这些快捷键会让浏览时间线轻松得多。</p>

### 如何读懂一个 XLA 算子

HLO 其实并不难读，而且读懂它对于理解上方时间线中每一段究竟对应什么操作非常有帮助。下面以一个名为 `fusion.3` 的算子为例：

```c
%fusion.3 = bf16[32,32,4096]{2,1,0:T(8,128)(2,1)S(1)} fusion(bf16[32,32,8192]{2,1,0:T(8,128)(2,1)S(1)} %fusion.32), kind=kCustom, calls=%all-reduce-scatter.3
```

让我们把它逐项拆解开来：

* **算子名称（Op Name）**：`fusion.3`
  * 一个 `dot` 或 `fusion` 算子是一组融合运算的集合，其中最多包含 1 次矩阵乘法，以及可能附带的一系列相关逐点 VPU 运算。
* **形状（Shape）**：`bf16[32,32,4096]`
  * 这是该算子的输出形状。可以看到数据类型（dtype）为 `bf16`（每个元素占 2 字节），张量形状为 `[32,32,4096]`。
* **布局（Layout）**：`{2,1,0:T(8,128)(2,1)}`
  * `{2,1,0:T(8,128)(2,1)}` 告诉我们各个坐标轴在内存中的排列顺序（列主序、行主序等）以及数组填充（padding）方式。下文会进一步展开。
* **内存位置（Memory location）**：`S(1)`
  * `S(1)` 表示该数组驻留在 VMEM 中；`S(0)`（有时会省略不写）代表 HBM；`S(2)` 和 `S(3)` 则代表其他内存空间。
* **输入参数（Arguments）**：`bf16[32,32,8192]{2,1,0:T(8,128)(2,1)S(1)} %fusion.32`
  * 该算子有一个输入，即名为 `fusion.32`、具有特定形状的 bf16 数组。这指明了是哪个上游计算的输出送入了当前算子。

让我们再稍微深入理解一下这套记号。先看一个简单的例子：

`f32[3,5]{1,0:T(2,2)}`

同样，这表示该算子返回一个形状为 `[3, 5]` 的 float32 数组，并采用特定的分块布局（tiling）`{1,0:T(2,2)}`。虽然大多数时候我们不必*过度*纠结分块布局，但简而言之，tiling 描述了一个 $N$ 维数组在物理内存中是如何按线性顺序排布的。下面这张图展示了该数组在内存中的排布方式：

{% include figure.liquid path="assets/img/tiling.png" class="img-fluid" %}

在 `{1,0:T(2,2)}` 中，`1,0` 这部分指明了数组各维度在物理内存中的排列顺序，按从最次要维（most minor，内存中相邻连续）到最主要维（most major）排列。你可以从右向左读取这段数字，并依次对应到 `f32[3,5]` 中的维度，从而确定数组的物理布局。在这个例子中，物理布局是 `[3,5]`，与逻辑形状完全一致。
紧随其后的 `T(2,2)` 表示数组以 `(2, 2)` 大小的块（tile）进行分块存储，在每个分块内部按行优先（**行主序，row-major**）再按列排列，即 `(0, 0)` 之后依次是 `(0, 1)`、`(1, 0)` 和 `(1, 1)`。由于采用了 `T(2, 2)` 分块，数组会被填充（pad）到 `[4, 6]`，导致显存占用膨胀了约 1.6 倍。再看前面那个大型 bf16 数组 `bf16[32,32,8192]{2,1,0:T(8,128)(2,1)S(1)}`，其中 `T(8,128)(2,1)` 表示它采用了两级分块：外层是 `(8, 128)` 的分块，而在该分块单元内部还有一层 `(2, 1)` 的细粒度分块（专门用于 bf16，以保证每次内存加载始终是 4 字节的整数倍）。举个例子，下图展示了 `bf16[4,8]{1,0:T(2,4)(2,1)}` 的布局（不同颜色块表示 `(2,4)` 分块，红色方框表示 `(2,1)` 分块）：

{% include figure.liquid path="assets/img/tiling2.png" class="img-fluid img-small" %}

分块布局（Tiling）会影响张量块加载到 VMEM 的效率，有时 XLA 会在程序内部插入拷贝操作来对张量进行“重新分块（retile）”或“重排布局（re-layout）”，这偶尔会带来不可忽视的开销。<d-footnote>JAX 提供了一项<a href="https://docs.jax.dev/en/latest/notebooks/layout.html">实验性功能</a>来规避这一问题：允许 XLA 为程序输入自行推导出“首选”布局。当你使用 `jax.jit` 即时编译程序时，通常会传入“占位（mock）”输入来告知 JAX 期望的形状与数据类型，而这些输入往往携带着并非最优的分块布局信息。相反，你可以将输入布局指定为 `AUTO`，`jax.jit` 便会返回编译后程序偏好的布局，随后你只需显式按该布局加载张量，即可避免程序内部触发额外的拷贝。</d-footnote>

### Graph Viewer（计算图视图）

尽管上面提到的某些融合算子（fusion）乍看之下颇为复杂，但 XLA Graph Viewer 能让它们清晰得多。例如，下面是一个相当复杂的融合算子在计算图视图中的样子：

{% include figure.liquid path="assets/img/graph-viewer.png" class="img-fluid" %}

多花时间端详各种 HLO 计算图，并试着将 HLO 算子一一映射回你正在剖析的源码，会让你获益匪浅。将鼠标悬停在图中的方框上时，你通常还能直接看到该函数是在哪一行代码中定义的。

### 分析一个（近似）真实的性能剖析示例

[这个 Colab](https://colab.research.google.com/drive/1_6krERgtolH7hbUIo7ewAMLlbA4fqEF8?usp=sharing) 包含了一个模拟 Transformer 的性能剖析示例。如果你时间紧迫，也可以直接打开[这个 Perfetto 链接](https://ui.perfetto.dev/#!/?s=fa9f13b487bde622707c1a503f9227c34594760a)，至少可以先看看其中的 Trace Viewer。我在这里比平时多花了不少功夫，用 `jax.named_scope` 对追踪日志做了细致标注，方便你辨认每一块都在干什么。

{% include figure.liquid path="assets/img/transformer-xprof.png" class="img-fluid" %}

仔细观察这份性能剖析图，试着真正弄明白每个部分都在执行什么任务。我们先从前馈网络（FFW）模块入手，逐步拆解：

{% include figure.liquid path="assets/img/transformer-ffw.png" class="img-fluid" %}

这里我们放大查看了 FFW 模块。你会发现升维投影（up-projection）算子是一个融合矩阵乘法（fusion/matmul），其输入为 `bf16[8, 1024, 8192]` 和 `bf16[8192, 16384]`，输出为 `bf16[8, 1024, 16384]`。我知道（因为这段代码是我写的）这其实是一个采用 4 路数据并行（DP）、2 路模型并行（MP）的分片矩阵乘法的单芯片局部视角，因此全局实际上正在执行：

**X：** `bf16[32, 1024, 8192]` \* **W<sub>in</sub>**：`bf16[8192, 32768]` -> **Tmp**：`bf16[32, 1024, 32768]`

**我们预期这项操作应该耗时多久？** 首先，每个数据并行分片上的批次大小（batch size，按 token 计）为 `8 * 1024 = 8192`，因此它应该稳稳处于计算受限（compute-bound）区间。这是在 8 颗 TPU v2 核心上运行的，因此我们预估其耗时约为 `2 * 32 * 1024 * 8192 * 32768 / (23e12 * 8) = 95.6ms`，而实际耗时几乎分毫不差（96ms）。这非常棒！说明我们获得了极高的 FLOPs 利用率！

请注意，Google Colab 已不再免费提供 TPU v2-8 切片（slice）。如果你想获取一个真实的 8 核切片跟着实操，可以使用目前仍免费提供该资源的 [Kaggle](https://www.kaggle.com/)，或者在 GCP 上按需申请一个 8 核切片。<d-footnote>如果你只想在玩具问题上折腾一下分片（sharding），也可以在 CPU 上模拟 8 个设备：运行 `import jax; jax.config.update("jax_num_cpu_devices", 8)`（要求 jax >= 0.4.27 左右），然后执行 `print(jax.devices())`。但这种方法仅适用于玩具级问题，无法反映真实硬件性能。</d-footnote>

**那通信部分呢？** 你会注意到在第二个矩阵乘法末尾藏着一个小小的 fusion 算子。点开它，你会看到：

```c
%fusion.1 = bf16[8,1024,4096]{2,1,0:T(8,128)(2,1)} fusion(bf16[8,1024,8192]{2,1,0:T(8,128)(2,1)} %fusion.31), kind=kCustom, calls=%all-reduce-scatter.1
```

这本质上就是一个小型的 ReduceScatter 操作（下图是它在 Graph Viewer 中的样子）：

{% include figure.liquid path="assets/img/reduce-scatter-xprof.png" class="img-fluid" %}

我们预期这个通信操作应该耗时多久？我们在一个 TPU v2 4x2 拓扑上执行 ReduceScatter，按理只需要在双向带宽为 `1.2e11` bytes/s 的链路上跳 1 跳（one hop）。该数组全局大小为 `2*32*1024*8192` 字节，由于批次轴做了 4 路分片，每个分片的大小为 `2*8*1024*8192=128MB`。因此耗时应大约为 1.1ms。**实际耗时是多少？** 性能剖析报告显示为 1.13ms。这说明我们的通信性能已经极其逼近硬件屋顶线了！

**再来看看注意力（Attention）模块！** 下面是注意力组件的性能剖析视图：

{% include figure.liquid path="assets/img/attn-xprof.png" class="img-fluid" %}

这里我点击了 Q 投影算子，它使用了一个形状为 [d<sub>model</sub> = 8192, n<sub>heads</sub> = 32, d<sub>qkv</sub> = 256] 的权重矩阵 $$W_Q$$。我们沿注意力头维度采用了 Megatron 分片策略。不妨试着用同样的方法，自己算一算这些算子理论上应该耗时多久。

### Memory Profile（内存剖析）

Memory Profile 让你可以一目了然地查看程序显存占用随时间的变化曲线，这对于排查显存溢出（OOM）问题极其有用。在下图中可以看到，大约有 7.5GB 显存分配给了模型参数，同时还有约 8.5GB 的空闲显存。因此我们完全可以在显存里塞下更多内容。

{% include figure.liquid path="assets/img/memory-viewer.png" class="img-fluid" %}

## 实战练习

**问题 1**：查看[这份](https://colab.research.google.com/drive/1LfLO3OTr-_MWFPxUN36KJ3cqH0BcAoli?usp=sharing) Colab 及对应的性能剖析图，找出其中看上去可疑的地方，并弄清楚究竟发生了什么。你能准确说出正在执行什么计算、每个算子各自在做什么吗？涉及的各个矩阵真实形状是多少，又是如何分片的？*试着先不要看代码，仅凭剖析图来分析。*

{% include figure.liquid path="assets/img/all-reduce-profile.png" class="img-fluid" %}

{% details 点击查看解答 %}

这里执行的是连续两次矩阵乘法，具体而言就是下面这段代码：

```py
def matmul(w1, w2, x):
  return jnp.einsum('wf,bf->bw', w2, jnp.einsum('fw,bw->bf', w1, x))
```

在图中可以看到一次 `reduce`、两个大型 `fusion` 以及一次 `all-reduce`。第一个大型 fusion 算子为：

```%fusion.1 = bf16[4096]{0:T(1024)(128)(2,1)} fusion(bf16[4096,8192]{1,0:T(8,128)(2,1)} %param.1, bf16[8192]{0:T(1024)(128)(2,1)} %reduce.6), kind=kLoop, calls=%fused_computation.1```

这告诉我们单分片上的局部形状为 `bf16[8192] * bf16[4096, 8192] -> bf16[4096]`（沿 8192 维收缩）。再观察末尾的 AllReduce，其参数带有 {% raw %}`replica_groups={{0,16,32,48,64,80,96,112}, ...}`{% endraw %}，由此可知这里采用的是 8 路模型并行，因此矩阵的全局真实形状为 `bf16[8, 8192] * bf16[32768, 8192] -> bf16[8, 32768]`。

{% enddetails %}

**问题 2：**[前文提到的 Transformer Colab](https://colab.research.google.com/drive/1_6krERgtolH7hbUIo7ewAMLlbA4fqEF8?usp=sharing) 实现了一个简易的模拟 Transformer。由于 Colab 已不再提供 TPU v2-8 切片，你可以在 [Kaggle](https://www.kaggle.com/) 或 GCP 8 核切片上运行该笔记本以跟着实操。按照 Colab 中的说明，测出使用 GSPMD 自动切分的朴素版 Transformer 的基准耗时。每个部分实际耗时多久？理论上应该耗时多久？它实际采用了怎样的分片方案？试着修复其中的分片问题！*提示：使用 `jax.lax.with_sharding_constraint` 来约束编译器的分片行为。加上这一修复后，你能达到的最高 MFU 是多少？*

作为参考，初始版本大约为 184ms / 层，而优化后的剖析结果可以降到 67ms / 层。完成优化后，试着只盯着性能剖析图，看看你能否纯粹从剖析图中回答以下问题：

- 这里采用了什么分片策略？
- 批次大小（batch size）、$$d_\text{model}$$ 和 $$d_\text{ff}$$ 分别是多少？
- 注意力模块与 MLP 模块各自占据了多大比例的耗时？
- 在硬件屋顶线极限下，每个算子理应占据多大比例的耗时？

**注：** 自这道练习题编写以来，XLA 编译器本身已经有了明显进步。如今初始版本大约就在 90ms / 层左右，而优化后的剖析结果只比它快大约 10ms / 层（约 80ms / 层）。即便如此，依然非常值得亲自动手试一试，看看你能否优化出更好的结果。

<h3 class="next-section">第 9 部分到此结束。想深入探索 JAX 并行编程，请点击前往第 10 部分：<a href="../jax-stuff">点击这里</a>。</h3>
