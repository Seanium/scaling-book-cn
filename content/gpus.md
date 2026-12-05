---
layout: distill
title: "如何理解 GPU（How to Think About GPUs）"
description: "在 Google 我们深爱 TPU，但 GPU 同样极其出色。本章将深入剖析 GPU 的内部世界——单颗芯片如何运转、多卡集群如何通过网络互联，以及这些特性对大语言模型（LLM）扩展意味着什么（尤其是与 TPU 的对比）。尽管 NVIDIA、AMD、Intel 等厂商推出了众多 GPU 架构，本章将聚焦于 NVIDIA GPU。本节建立在<a href='../tpus'>第 2 部分</a>和<a href='../training'>第 5 部分</a>的基础上，建议先阅读这两章。"
date: 2025-08-18
future: true
htmlwidgets: true
hidden: false

section_number: 12

previous_section_url: "../conclusion"
previous_section_name: "第 11 部分：总结与延伸阅读"

next_section_url:
next_section_name: "全书完"

bibliography: main.bib

giscus_comments: true
giscus_discussion: 66

authors:
  - name: Jacob Austin<sup>†</sup>
    url: "https://www.jacobaustin.org/"
    affiliations:
      name: <sup>†</sup>Google DeepMind
  - name: Swapnil Patil<sup>†</sup>
    url: "https://www.linkedin.com/in/swapnil-patil-5b47a068"
  - name: Adam Paszke<sup>†</sup>
    url: https://x.com/apaszke
  - name: Reiner Pope<sup>*</sup>
    url: https://x.com/reinerpope
    affiliations:
      name: <sup>*</sup>MatX

# Add a table of contents to your post.
#   - make sure that TOC names match the actual section names
#     for hyperlinks within the post to work correctly.
#   - please use this format rather than manually creating a markdown table of contents.
toc:
  - name: 什么是 GPU？
  - subsections:
    - name: 显存与片上存储层级
    - name: "GPU 规格参数汇总"
    - name: 芯片层面的 GPU 与 TPU 对比
    - name: "测验 1：GPU 硬件"
  - name: GPU 网络互联
  - subsections:
    - name: 节点级互联
    - name: "测验 2：GPU 节点"
    - name: 超越单节点：跨节点网络
    - name: "测验 3：超越单节点"
  - name: 集合通信在 GPU 上如何工作？
  - subsections:
    - name: 节点内集合通信
    - name: 跨节点集合通信
    - name: "测验 4：集合通信"
  - name: "GPU 上 LLM 扩展的屋顶线模型"
  - subsections:
    - name: "数据并行"
    - name: "张量并行"
    - name: "专家并行"
    - name: "流水线并行"
    - name: "真实集群案例"
    - name: "GPU 上 LLM 扩展要点速览"
    - name: "测验 5：LLM 屋顶线分析"
  - name: "致谢与延伸阅读"
  - name: "附录"
  - subsections:
    - name: "附录 A：GB200 会带来哪些变化？"
    - name: "附录 B：更多网络互联细节"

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

> **本章导读**：本章以系统工程视角全面拆解现代 NVIDIA GPU（从 V100/A100 到 H100/H200 与 B200/GB200 NVL72）的硬件微架构、集群网络拓扑与大语言模型并行屋顶线（Roofline）。我们将自底向上剖析 SM、Tensor Core、CUDA Core、SMEM/L2/HBM 存储层级以及 GPU 与 TPU 在芯片层面的核心差异；随后深入 NVLink 节点内互联、InfiniBand 胖树（Fat Tree）跨节点网络与 SHARP 网络内归约；最终推导出数据并行、张量并行、专家并行（MoE）与流水线并行在 GPU 集群上的定量计算与通信瓶颈，并结合 DeepSeek-V3、LLaMA-3 与 Megatron-LM 真实配置进行实战核算。

## 什么是 GPU？

现代机器学习 GPU（例如 H100、B200）本质上是一大批专精于矩阵乘法的计算核心（称为**流式多处理器**，**Streaming Multiprocessors**，简称 **SM**）连接到一整块高速显存（称为 **HBM**）上。示意图如下：

{% include figure.liquid path="assets/gpu/gpu-diagram.png" class="img-fluid" link="true" caption="<b>图：</b>H100 或 B200 GPU 的抽象布局示意图。H100 拥有 132 个 SM，而 B200 拥有 148 个 SM。我们在这里较广义地使用“Warp 调度器（Warp Scheduler）”一词，用来同时指代一组 32 个 CUDA SIMD 核心<i>以及</i>向它们派发任务的调度器。注意它看起来和 TPU 有多么相似！" %}

与 TPU 的 Tensor Core 类似，每个 SM 都包含一个专用的矩阵乘法核心（遗憾的是它也叫 **Tensor Core**<d-footnote>GPU 的 Tensor Core 是 SM 内部负责矩阵乘法的子单元，而 TPU 的 TensorCore 则是包含 MXU、VPU 及其他组件的顶层大单元。</d-footnote>）、一个向量算术单元（称为 **Warp 调度器，Warp Scheduler**<d-footnote>NVIDIA 对这一整体并没有一个特别贴切的名称，所以我们只能在几个都不算完美的叫法中选一个相对最好的。严格来说，Warp 调度器主要是向一组 CUDA Core 派发任务的单元，但我们在这里用它同时指代控制单元以及受其控制的那一组核心。</d-footnote>），以及一块高速片上缓存（称为 **SMEM**）。不过，与最多只有 2 个独立“Tensor Core”的 TPU 不同，现代 GPU 拥有超过 100 个 SM（H100 上为 132 个）。其中每个 SM 的算力远不如单个 TPU Tensor Core，但整个系统因此更加灵活。每个 SM 几乎完全独立，因此一颗 GPU 可以同时执行上百个互不相关的任务。<d-footnote>尽管各个 SM 在逻辑上相互独立，但由于它们共享一块容量有限的 L2 缓存，为了榨干峰值性能，它们往往仍然被迫协同运行。</d-footnote>

让我们更细致地观察单个 H100 SM 的内部结构：

{% include figure.liquid path="assets/gpu/blackwell-sm.png" class="img-small" link="true" caption="<b>图：</b>H100 SM 的结构示意图（<a href='https://wccftech.com/nvidia-hopper-gh100-gpu-official-5nm-process-worlds-fastest-hpc-chip-80-billion-transistors-hbm3-memory/'>来源</a>），展示了 4 个<i>子分区（Subpartition）</i>，每个子分区包含一个 Tensor Core、一个 Warp 调度器、寄存器堆（Register File）以及不同精度的 CUDA Core 集合。底部的“L1 Data Cache”就是容量为 256 kB 的 SMEM 单元。B200 的结构与之类似，但额外增加了可观的 Tensor Memory（TMEM），用来喂给体型庞大的 Tensor Core。" %}

每个 SM 被划分为 4 个完全相同的象限，NVIDIA 称之为 **SM 子分区（SM subpartitions）**，每个子分区包含一个 Tensor Core、16k 个 32 位寄存器，以及一个名为 Warp 调度器的 SIMD/SIMT 向量算术单元——其内部的各个运算通道（ALU）被 NVIDIA 称为 **CUDA Cores**。每个子分区最核心的部件无疑是 Tensor Core，它负责执行矩阵乘法并贡献了绝大部分 FLOPs/s，但其他组件同样值得关注。

* **CUDA Cores：** 每个子分区都包含一组名为 CUDA Cores 的 ALU，用于执行 SIMD/SIMT 向量算术运算。每个 ALU 通常每个时钟周期能执行 1 条算术指令，例如 `f32.add`。<d-footnote>较新的 GPU 支持 FMA（Fused Multiply-Add，融合乘加）指令，技术上每个周期可以完成两次浮点运算（2 FLOPs），NVIDIA 毫不客气地利用这一事实把官方宣传的算力规格直接翻了一倍。</d-footnote> 每个子分区包含 32 个 fp32 核心（以及数量较少的 int32 和 fp64 核心），它们在每个周期都执行同一条指令。就像 TPU 的 VPU 一样，CUDA Core 负责 ReLU、逐元素向量运算以及归约（如求和）。<d-footnote>历史上在 Tensor Core 诞生之前，CUDA Core 就是 GPU 的绝对主力，主要用于图形渲染，包括射线-三角形求交和着色（Shading）。在今天的消费级游戏显卡上，它们依然承担着大部分渲染工作，而 Tensor Core 则用于超分辨率采样（DLSS），使 GPU 能够以更低分辨率渲染画面（像素更少 = 计算量更小），再通过机器学习放大。</d-footnote>

* **Tensor Core (TC)：** 每个子分区都有专属的 Tensor Core，它是类似于 TPU MXU 的专用矩阵乘法单元。Tensor Core 贡献了 GPU 绝大部分的算力（例如在 H100 上，bf16 Tensor Core 算力高达 990 TFLOPs/s，而 CUDA Core 仅提供 66 TFLOPs/s）。
  * [990 bf16 TFLOPs/s](https://www.nvidia.com/en-us/data-center/h100/) 分布到 132 个主频为 1.76 GHz 的 SM 上，意味着每个 H100 Tensor Core 每周期可执行约 `7.5e12 / 1.76e9 / 4 ~ 1024` 次 bf16 FLOPs，大致相当于一次 8×8×8 的矩阵乘法。<d-footnote>NVIDIA 并未公开太多 Tensor Core 的硬件微架构细节，因此这里更多是合理推算而非确凿事实——当然这也不涉及 Tensor Core 的具体电路实现方式。我们已知 V100 每个 TC 每周期可执行 256 FLOPs，A100 为 512，H100 为 1024；虽然 B200 的细节尚未公开，但很可能是约 2048 FLOPs/TC/cycle，因为 `2250e12 / (148 * 4 * 1.86e9)` 大约等于 2048。更多细节在<a href='https://forums.developer.nvidia.com/t/how-to-calculate-the-tensor-core-fp16-performance-of-h100/244727'>这里</a>得到了证实。</d-footnote>
  * 与 TPU 类似，GPU 可以以更高的吞吐率执行低精度矩阵乘法（例如 H100 的 fp8 FLOPs/s 是 fp16 的 2 倍）。低精度训练或推理服务可以带来显著的速度提升。
  * 自 Volta 以来，每一代 GPU 都比上一代增大了 Tensor Core 的规模（关于这一演进有一篇[很棒的文章](https://semianalysis.com/2025/06/23/nvidia-tensor-core-evolution-from-volta-to-blackwell/)）。到了 B200，Tensor Core 已经庞大到输入数据无法再塞进 SMEM，因此 B200 引入了一种名为 TMEM 的全新存储空间。<d-footnote>在 Ampere 架构中，Tensor Core 可以由单个 warp 供数；到了 Hopper 需要整个 SM（warpgroup）供数；而在 Blackwell 中则需要 2 个 SM 协同供数。Blackwell 上的单条矩阵乘法指令规模也已经大到操作数（特别是累加器）无法放进寄存器堆或 SMEM，因此 Blackwell 专门新增了 TMEM 来解决这一问题。</d-footnote>

**CUDA Core 比 TPU 的 VPU 更加灵活：** GPU 的 CUDA Core（自 V100 起）采用的是所谓的 SIMT（*Single Instruction Multiple Threads*，单指令多线程）编程模型，而非 TPU 的 SIMD（*Single Instruction Multiple Data*，单指令多数据）模型。与 TPU VPU 中的 ALU 一样，同一个子分区内的 CUDA Core 在每个周期必须执行相同的操作（例如，如果一个核心在做两个浮点数相加，那么该子分区内其他所有 CUDA Core 也必须执行加法）。但与 VPU 不同的是，每个 CUDA Core（在 CUDA 编程模型中称为一个“线程 / thread”）都拥有自己独立的指令指针，可以*独立编程*。当同一个 warp 中的两个线程被指令要求执行不同分支的操作时，硬件实际上会*两个分支都执行*，并将不需要执行当前分支的核心掩码屏蔽（Mask out）掉。

{% include figure.liquid path="assets/gpu/warp-divergence.png" class="img-fluid" caption="<b>图：</b>一组线程中发生 Warp 分支发散（Warp Divergence）的示例（<a href='https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf'>来源</a>）。空白区域表示至少有一部分物理 CUDA Core 处于停顿（Stall）状态。" %}

这种设计实现了线程级别的灵活编程，但代价是一旦 warp 频繁发散，性能就会悄无声息地大幅退化。此外，线程在访存模式上也更加灵活：VPU 只能对连续内存块进行操作，而 CUDA Core 可以访问共享寄存器中的单个浮点数并维护每个线程各自的状态。

**CUDA Core 的调度机制也更加灵活：** SM 的运行方式有点像多线程 CPU，它可以同时“调度”很多个程序（即 **warp**，每个 SM 最多可驻留 64 个），但在每个时钟周期里，每个 *Warp 调度器* 实际上只执行其中一个程序。<d-footnote>调度并常驻在给定 SM 上的 warp 称为“驻留 warp（resident warps）”。</d-footnote> Warp 调度器会自动在活跃的 warp 之间切换，从而隐藏内存加载等 I/O 操作的延迟。相比之下，TPU 通常是单线程顺序执行的。

### 显存与片上存储层级

除了计算单元之外，GPU 还拥有一套多级存储体系：容量最大的是 HBM（GPU 主显存），其下依次是逐级变小但更快的片上缓存（L2、L1/SMEM、TMEM 以及寄存器内存）。

* **寄存器（Registers）：** 在 H100/B200 上，每个子分区拥有独立的寄存器堆，包含 16,384 个 32 位字（每个 SM 共 `4 * 16384 * 4 = 256 kiB`），供 CUDA Core 直接访问。
  * 每个 CUDA Core（线程）一次最多只能使用 256 个寄存器，因此尽管每个 SM 理论上最多可以调度 64 个“驻留 warp”，但如果每个线程都用满 256 个寄存器，那么同时只能容纳 8 个 warp（`256 * 1024 / (4 * 32 * 256)`）。

* **SMEM（L1 缓存）：** 每个 SM 拥有一块 256 kB 的私有片上高速缓存，称为 SMEM。它既可以由程序员显式控制作为“共享内存（Shared Memory）”，也可以交给硬件当作 L1 片上缓存使用。SMEM 主要用于存放激活值以及送入 Tensor Core 矩阵乘法的输入分块。

* **L2 缓存（L2 Cache）：** 所有 SM 共享<d-footnote>严格来说，L2 缓存在物理上被一分为二，因此在 H100 上每半数 SM 直接访问各自的 25 MB。两半 L2 之间有一条互联总线相连，但带宽较低。</d-footnote>一块相对较大的约 50 MB L2 缓存，用于减少对主显存（HBM）的访问。
  * 它的容量与 TPU 的 VMEM 相近，但速度要**慢得多**，而且无法由程序员直接控制。这导致了一种类似“超距幽灵作用（spooky action at a distance）”的现象：程序员不得不反复调整访存模式，以期让硬件自动充分利用 L2 缓存。<d-footnote>L2 缓存由所有 SM 共享这一事实，实际上迫使程序员依然必须让各个 SM 以高度协调的方式协同工作，尽管从原理上讲它们是彼此独立的单元。</d-footnote>
  * NVIDIA 并未公布其芯片的 L2 带宽，但[实测数据](https://chipsandcheese.com/p/nvidias-h100-funny-l2-and-tons-of-bandwidth)显示 H100 的 L2 带宽约为 5.5 TB/s。这大约是 HBM 带宽的 1.6 倍，不过由于它是全双工的，有效双向带宽接近 3 倍。相比之下，TPU 的 VMEM 容量不仅大 2 倍，*而且*带宽高得多（约 40 TB/s）。

* **HBM（高带宽显存）：** GPU 的主显存，用于存放模型权重、梯度、激活值等。
  * HBM 容量从 Volta 的 32 GB 一路暴涨至 Blackwell（B200）的 192 GB。
  * 从 HBM 到 CUDA / Tensor Core 的数据传输带宽称为 HBM 带宽（或显存带宽），在 H100 上约为 3.35 TB/s，在 B200 上则达到 9 TB/s（注：下表采用规格书中的 8.0 TB/s 保守口径）。

### GPU 规格参数汇总

下表汇总了近几代主流 GPU 的硬件规格。同一款 GPU 的不同变体（如 SXM vs PCIe）在 SM 数量、时钟频率和 FLOPs 上会略有差异。首先是计算单元与显存/缓存容量参数：

|  GPU  | 架构代次 |   时钟频率   | SM 数量/芯片 | SMEM 容量/SM | L2 缓存容量/芯片 | HBM 容量/芯片 |
| :---: | :--------: | :-------------: | :------: | :--------------: | :--------------: | :---------------: |
| V100  |   Volta    | 1.25GHz/1.38GHz |    80    |       96kB       |       6MB        |       32GB        |
| A100  |   Ampere   | 1.10GHz/1.41GHz |   108    |      192kB       |       40MB       |       80GB        |
| H100  |   Hopper   | 1.59GHz/1.98GHz |   132    |      256kB       |       50MB       |       80GB        |
| H200  |   Hopper   | 1.59GHz/1.98GHz |   132    |      256kB       |       50MB       |       141GB       |
| B200  | Blackwell  |        ?        |   148    |      256kB       |      126MB       |       192GB       |

上述各代 GPU 每个 SM 均配备 256 kB 的寄存器内存。Blackwell 还为每个 SM 额外增加了 256 kB 的 TMEM。下表列出各款芯片的峰值算力（FLOPs/s）与显存带宽：

|  GPU  | 架构代次 | HBM 带宽/芯片 | FLOPs/s/芯片 (bf16/fp16) | FLOPs/s/芯片 (fp8/int8) | FLOPs/s/芯片 (fp4) |
| :---: | :--------: | :---------: | :----------------------: | :---------------------: | :----------------: |
| V100  |   Volta    |   9.0e11    |            —             |            —            |         —          |
| A100  |   Ampere   |   2.0e12    |          3.1e14          |         6.2e14          |         —          |
| H100  |   Hopper   |   3.4e12    |          9.9e14          |         2.0e15          |         —          |
| H200  |   Hopper   |   4.8e12    |          9.9e14          |         2.0e15          |         —          |
| B200  | Blackwell  |   8.0e12    |          2.3e15          |         4.5e15          |       9.0e15       |

这里我们排除了 B100，因为它并未大规模量产。<d-footnote>虽然 NVIDIA 推出了 B100 这一代产品，但只短暂生产和销售过，据称是由于设计缺陷导致其难以接近宣称的规格运行——在散热和功耗限制下，它很难在不降频节流（Throttling）的情况下跑到峰值 FLOPs。</d-footnote> 部分规格会因 GPU 具体型号版本不同而略有波动，因为 NVIDIA GPU 不像 TPU 那样高度标准化。

下面是一份非常实用的 GPU 与 TPU 组件对照速查表：

|              GPU              |     TPU     |              功能说明              |
| :---------------------------: | :---------: | :-----------------------------------: |
| Streaming Multiprocessor (SM) | Tensor Core | 包含其他计算与存储子单元的核心“细胞” |
|        Warp Scheduler         |     VPU     |      SIMD 向量算术单元      |
|           CUDA Core           |   VPU ALU   |               SIMD 算术逻辑单元（ALU）                |
|        SMEM (L1 Cache)        |    VMEM     |       高速片上缓存/暂存内存       |
|          Tensor Core          |     MXU     |      专用矩阵乘法单元       |
|        HBM (又称 GMEM)         |     HBM     |  高带宽大容量主显存  |

### 芯片层面的 GPU 与 TPU 对比

GPU 最初是为了渲染电子游戏而生的，但自从 2010 年代深度学习兴起以来，它们的行为越来越像专用的矩阵乘法机器——换句话说，越来越像 TPU。<d-footnote>在深度学习热潮之前，GPU（Graphics Processing Units，图形处理器）干的就是本职工作——图形渲染，主要用于电子游戏。电子游戏用数百万个微小三角形来构建三维物体，游戏引擎需要将这些三角形渲染（或“光栅化 / Rasterize”）成二维图像，并以每秒 30–60 次的频率显示在屏幕上（这个频率称为帧率）。光栅化需要将这些三角形投影到摄像机坐标系中，并每秒数十亿次地计算哪些三角形覆盖了哪些像素。可想而知这非常昂贵，而这还仅仅是开始——接下来你还要把穿过同一条射线的多个半透明三角形颜色混合起来，给每个像素着色。GPU 正是为了极速执行这类操作而设计的，并着眼于高度通用性：你必须同时运行许多不同的 GPU 工作负载（称为“着色器 / Shaders”），且没有任何单一运算占据绝对主导。因此，面向消费级图形渲染的 GPU 虽然也能做矩阵乘法，但这并不是它的首要职责。</d-footnote> 在某种程度上，这段演进史解释了为什么现代 GPU 长成今天这副模样。它们并非纯粹为 LLM 或机器学习模型而生，而是作为通用加速器设计的；硬件所追求的这种“通用性”既是一份恩赐，也是一种诅咒。在面对全新任务时，GPU 往往更容易“开箱即用”，对优秀编译器的依赖远不如 TPU 那么深。但这也让 GPU 更难进行精确的性能推理或跑出接近屋顶线的极致性能，因为众多硬件与运行时特性都可能悄然成为瓶颈。

**GPU 的模块化粒度更细。** TPU 只有 1–2 个大型 Tensor Core，而 GPU 拥有上百个小型 SM。同样，每个 TPU Tensor Core 配备一个大型 VPU，由 4 个可独立编程的 8×128 单元组成（共 4096 个 ALU）；相比之下，一颗 H100 拥有 `132 * 4 = 528` 个独立的 32 宽 SIMD 单元（总计 16k 个 ALU）。下面这份一对一对比表清晰地凸显了这一差异：

|              GPU              |           TPU            | H100 数量/容量 | TPU v5p 数量/容量 |
| :---------------------------: | :----------------------: | :----: | :-------: |
| SM（流式多处理器） |       Tensor Core        |  132   |     2     |
|        Warp 调度器         |        VPU 槽位（slots）         |  528   |     8     |
|        SMEM（L1 缓存）        |           VMEM           |  32MB  |   128MB   |
|           寄存器（Registers）           | 向量寄存器（VRegs） |  32MB  |   256kB   |
|          Tensor Core          |           MXU            |  528   |     8     |

<div class="interactive-widget" data-widget="gpu-vs-tpu"></div>

这种模块化粒度的差异一方面使 TPU 制造成本更低、架构更简单易懂，另一方面也把更重的优化担子压在了编译器肩上。由于 TPU 只有单一控制流线程且仅支持 VPU 宽度的向量化指令，编译器必须手动对所有内存加载以及 MXU/VPU 计算做深度流水线排程，以避免流水线停顿。而在 GPU 上，程序员可以直接并行发射几十个互不相关的 kernel，让它们各自运行在完全独立的 SM 上。但硬币的另一面是，这些 kernel 的性能可能会惨不忍睹——它们可能把 L2 缓存冲得支离破碎（Thrashing），或者未能合并内存访存（Memory Coalescing）；由于硬件在运行时接管了太多调度决策，幕后究竟发生了什么往往很难推演清楚。正因如此，TPU 往往花更少的调优精力就能跑出更接近屋顶线峰值的性能。

**从历史上看，单颗 GPU 比同代 TPU 更强（也更贵）：** 单颗 H200 的算力接近单颗 TPU v5p 的 2 倍，HBM 容量则是其 1.5 倍。与此同时，在 Google Cloud 上，单颗 H200 的挂牌价约为 10 美元/小时，而单颗 TPU v5p 约为 4 美元/小时。相比 GPU，TPU 通常更依赖将大量芯片通过高速网络互联成一个整体。

**TPU 拥有大得多的高速片上缓存。** TPU 的 VMEM 容量远超 GPU 的 SMEM（即便加上 TMEM），而且这块内存可以用来存放权重和激活值，使其能够被极高速地加载和复用。在 LLM 推理场景下，如果你能够持续将模型权重驻留或预取到 VMEM 中，这会让 TPU 获得显著的速度优势。

### 测验 1：GPU 硬件

下面有几道实战练习题，用来检验上面学到的内容。每道题都附有解答，但最好先拿出纸笔自己算一遍再点开答案。

**问题 1 [CUDA Core 数量]：** 一颗 H100 有多少个 fp32 CUDA Core（ALU）？B200 呢？与一颗 TPU v5p 的独立 ALU 数量相比如何？

{% details 点击查看解答 %}

**解答：** 一颗 H100 有 132 个 SM，每个 SM 有 4 个子分区，每个子分区包含 32 个 fp32 CUDA Core，因此共有 `132 * 4 * 32 = 16896` 个 CUDA Core。B200 有 `148` 个 SM，因此总数为 `18944`。一颗 TPU v5p 有 2 个 TensorCore（通常通过 Megacore 合并使用），每个 TensorCore 的 VPU 具有 (8, 128) 个通道（lanes），每个通道包含 4 个独立的 ALU，因此总计 `2 * 4 * 8 * 128 = 8192` 个 ALU。这大约是 H100 向量通道数量的一半，且两者的主频大致相当。

{% enddetails %}

**问题 2 [向量 FLOPs 计算]：** 单颗 H100 拥有 132 个 SM，基础时钟频率为 1.59 GHz（加速频率最高可达 1.98 GHz）。假设每个 ALU 每周期可以执行 1 次向量运算，那么每秒可以执行多少 fp32 向量 FLOPs？在加速频率下呢？与矩阵乘法 FLOPs 相比如何？

{% details 点击查看解答 %}

**解答：** 基础频率下为 `132 * 4 * 32 * 1.59e9 = 26.9 TFLOPs/s`；在加速频率下为 33.5 TFLOPs/s。这恰好是官方[规格表](https://www.nvidia.com/en-us/data-center/h100/)中所标称数值的一半，因为技术上单个周期可以执行一条 FMA（融合乘加）指令，算作 2 次 FLOPs，但在绝大多数实际向量运算场景下并不能总是凑出 FMA。而 H100 的 bfloat16 矩阵乘法算力为 990 TFLOPs/s，因此如果不计 FMA，Tensor Core 的算力大约是 CUDA Core 的 30 倍。

{% enddetails %}

**问题 3 [GPU 矩阵乘法算术强度]：** H100 的峰值 fp16 矩阵乘法临界算术强度（Intensity）是多少？B200 呢？fp8 又如何？*这里的算术强度指矩阵乘法 FLOPs/s 与显存带宽的比值。*

{% details 点击查看解答 %}

**解答：** 对于 H100，峰值 fp16 算力为 990e12 FLOPs/s，显存带宽为 3.35e12 字节/秒，因此临界算术强度为 `990e12 / 3.35e12 = 295`，与 TPU 的 240 非常接近。对于 B200，则是 `2250e12 / 8e12 = 281`，也十分接近。这意味着与 TPU 类似，我们在矩阵乘法中大约需要 280 左右的 batch size 才能进入算力受限（Compute-Bound）区间。

对于 H100 和 B200，fp8 算力都恰好是 fp16 的 2 倍，因此峰值临界强度也翻倍至 590 和 562；不过从某种意义上说，临界 batch size 仍基本保持不变，因为此时权重通常也以 fp8 格式加载（每参数字节数减半）。

{% enddetails %}

**问题 4 [矩阵乘法耗时]：** 利用问题 3 的结论，估算在单颗 B200 上执行一次 `fp16[64, 4096] * fp16[4096, 8192]` 矩阵乘法大概需要多长时间？如果是 `fp16[512, 4096] * fp16[4096, 8192]` 呢？

{% details 点击查看解答 %}

**解答：** 由上题可知，当 batch size 低于 281 个 token 时处于通信（显存带宽）受限区间，因此第一次矩阵乘法纯粹受显存带宽限制。需要读写的数据量为 $2BD + 2DF + 2BF$ 字节（`2*64*4096 + 2*4096*8192 + 2*64*8192 = 69e6`），显存带宽为 `8e12` 字节/秒，因此理论耗时约为 `69e6 / 8e12 = 8.6 us`。实践中通常只能跑满理论带宽的一部分，所以实际耗时可能更接近 10–12 us。当我们把 batch size 增大到 512 时，运算完全进入算力受限区间，因此理论耗时为 `T = 2*512*4096*8192 / 2.3e15 = 15 us`。同样，实际往往只能达到峰值算力的一部分，因此真实耗时可能接近 20 us。

{% enddetails %}

**问题 5 [L1 缓存容量]：** 一颗 H100 的 L1/SMEM 总容量是多少？寄存器内存总容量呢？与 TPU 的 VMEM 容量相比如何？

{% details 点击查看解答 %}

**解答：** 每个 SM 拥有 256 kB 的 SMEM 和 256 kB 的寄存器内存，因此全芯片各自约有 33 MB（`132 * 256 kB`）。两者加起来总计约 66 MB。这大约是现代 TPU 120 MB VMEM 的一半，不过 TPU 全芯片总共只有 256 kB 的寄存器内存！由于 TPU 的 VMEM 访存延迟比 GPU 的 SMEM 更低，寄存器容量在 TPU 上并不那么关键（向 VMEM 溢出和回填的开销很低）。

{% enddetails %}

**问题 6 [推算 B200 时钟频率]：** NVIDIA 在[这份文档](https://resources.nvidia.com/en-us-blackwell-architecture)中报告 B200 可提供 80 TFLOPs/s 的 fp32 向量算力。已知每个 CUDA Core 在执行 FMA（融合乘加）指令时每周期可完成 2 FLOPs，请估算 B200 的峰值时钟频率。

{% details 点击查看解答 %}

**解答：** 我们知道 B200 共有 `148 * 4 * 32 = 18944` 个 CUDA Core，因此每周期可执行 `18944 * 2 = 37888 FLOPs / cycle`。于是峰值频率约为 `80e12 / 37888 = 2.1 GHz`，这是一个偏高但完全合理的峰值主频。由于 B200 通常采用液冷散热，跑上更高的频率也更有底气。

{% enddetails %}

**问题 7 [估算 H100 向量加法耗时]：** 利用上述数据，计算在单颗 H100 上将两个 `fp32[N]` 向量相加理论上需要多长时间。请分别计算 $T_\text{math}$ 和 $T_\text{comms}$，并求出该操作的算术强度。如果手头有机器，不妨在 PyTorch 或 JAX 中分别实测 `N = 1024` 和 `N = 1024 * 1024 * 1024` 的耗时，看看与理论值对比如何？

{% details 点击查看解答 %}

**解答：** 首先，两个 `fp32[N]` 向量相加需要执行 $N$ 次 FLOPs，同时需要加载 `4 * N * 2` 字节并写回 `4 * N` 字节，总访存量为 `3 * 4 * N = 12N` 字节。计算两者的比值，算术强度为 `总 FLOPs / 总字节数 = N / 12N = 1 / 12`，低得惨不忍睹。

如前所算，不计 FMA 时加速频率下的向量算力约为 33.5 TFLOPs/s——而且这仅在所有 CUDA Core 全部打满时成立。当 `N = 1024` 时，最多只能用到 1024 个 CUDA Core（即 8 个 SM），如果处于算力受限区间耗时会明显更长（大约慢 16 倍）。此外 H100 的显存带宽为 3.35e12 字节/秒，因此向量运算的峰值硬件算术强度为 `33.5e12 / 3.35e12 = 10`。<d-footnote>值得注意的是，这一比值在近几代 GPU 上几乎保持恒定：H100 是 33.5 / 3.5，B200 是 80 / 8。背后的确切原因尚不清楚，但这是一个很有意思的观察。</d-footnote> 显然这个操作会严重受限于显存带宽（Comms-Bound）。因此总耗时就是：

$$T = \max(T_\text{comms}, T_\text{math}) = \frac{12 \cdot N}{\text{3.35e12}} = \frac{N}{\text{2.8e11}}$$

对于 `N = 65,536`，理论值约为 0.23 us。实践中在 JAX 里测得大约 1.5 us，这完全正常，因为如此小的规模下系统会极度受限于内核启动等固定延迟（Latency-Bound）。而对于 `N = 1024 * 1024 * 1024`，屋顶线理论下界约为 3.84 ms，实测约为 4.1 ms，拟合得非常漂亮！

{% enddetails %}

## GPU 网络互联 {#networking}

网络互联是 GPU 与 TPU 差异最大的领域之一。如前所述，TPU 采用 2D 或 3D 环面（Torus）互联，每颗 TPU 只与其直接相邻的芯片相连。这意味着在两颗非相邻 TPU 之间发送消息必须途经沿途每一颗 TPU，也迫使我们只能在网格上使用规则均匀的通信模式。虽然这在某些方面不太方便，但它保证了每颗 TPU 的链路数量是恒定的，因此可以几乎无带宽损失地扩展到任意庞大的 TPU “Pod”。

相比之下，GPU 采用的是更传统的层级树状交换网络（Hierarchical Tree-Based Switching Network）。每 8 颗 GPU 组成一个**节点（Node）**（在 GB200 上可扩展至多达 72 颗<d-footnote>“节点（Node）”一词存在多义性，可以指两件事：一是 NVLink 域（NVLink domain），即通过 NVLink 全互联的一组 GPU；二是连接到同一台 CPU 宿主机（Host）的一组 GPU。在 B200 之前这两者通常重合，但在 GB200 NVL72 中，一个 NVLink 域包含 72 颗 GPU，而每台宿主机仍只连接 4/8 颗 GPU（原文写 8 颗）。本章中我们使用“节点”来指代 NVLink 域，不过这一叫法在业内尚有争议。</d-footnote>），节点内任意两颗 GPU 之间通过高带宽的 NVLink 互联在 1 跳（1 hop）内直达；随后，这些节点借助每颗 GPU 绑定的网卡（NIC），通过带宽较低的 InfiniBand（IB）或以太网（Ethernet）互联组成更大规模的单元（称为 **SU**，即 Scalable Unit，可扩展单元）。这些单元还可以再经由更高层级的交换机，互联成任意规模的超大集群。

{% include figure.liquid path="assets/gpu/superpod-diagram.png" class="img-fluid" caption="<b>图：</b>典型的 H100 集群网络拓扑示意图。每 8 颗 GPU 通过 NVSwitch（又称 NVLink 交换机）互联构成一个节点（NVLink 域），多个节点再通过交换式 InfiniBand 网络相互连接。在 NVLink 域内，每颗 H100 拥有约 450 GB/s 的出向（Egress）带宽；而每个节点通往 IB 网络的出向带宽为 400 GB/s。" %}

### 节点级互联

一个 GPU 节点通常是一个由 8 颗 GPU 组成的小单元（在 GB200 上多达 72 颗），内部通过全互联（All-to-All）、全带宽、低延迟的 NVLink 链路相连。<d-footnote>有人曾向我把 NVLink 形容为“超级魔改版 PCIe”——延迟极低、协议开销很小，但设计初衷并非面向超大规模扩展或容错；而 InfiniBand 则更接近以太网，面向规模更大、可能出现丢包的网络环境。</d-footnote> 每个节点内部配有若干高带宽 NVSwitch，负责在本地所有 GPU 之间交换数据包。节点级的实际拓扑结构随代际演进变化不小（包括每个节点的交换机数量），以 H100 为例，每个节点包含 4 颗 NVSwitch，每颗 GPU 按 `5 + 4 + 4 + 5` 的链路分布连接到这 4 颗交换机上，如下图所示：

{% include figure.liquid path="assets/gpu/nvlink-nodes.png" class="img-fluid" caption="<b>图：</b>从 Pascal（P100）起的历代 GPU 节点（即 NVLink 域）拓扑演进图。自 Volta（V100）起，节点内借助一组交换机实现了全互联（All-to-All）连通性。H100 节点通过 4 颗 NVSwitch 以 25 GB/s 的链路将全部 8 颗 GPU 互连。" %}

对于 Hopper 架构（NVLink 4.0），每条 NVLink 链路具备 25 GB/s 的全双工（Full-Duplex）<d-footnote>这里的全双工指双向各自拥有 25 GB/s 的带宽，且两个方向相互独立。你总共可以在一条链路上同时收发 50 GB/s，但单方向最高为 25 GB/s。</d-footnote>带宽（B200 上提升至 50 GB/s），因此每颗 H100 GPU 接入节点内网络的全双工带宽为 `18 * 25 = 450 GB/s`。庞大的 NVSwitch 单颗拥有多达 64 个 NVLink 端口，意味着配备 4 颗交换机的 8×H100 节点在交换机层面最多能承载 `64 * 25e9 * 4 = 6.4 TB/s` 的带宽。下表总结了这些指标随 GPU 架构代际的演进：

| NVLink 代次 | NVSwitch 代次 | GPU 架构代次 | 单条 NVLink 带宽（GB/s，全双工） | 每 GPU NVLink 端口数 | 节点内 GPU 间带宽（GB/s，全双工） | 节点规模（NVLink 域） | 每节点 NVSwitch 数量 |
| :--------: | :----------: | :------------: | :----------------------------------: | :----------------: | :------------------------------------------: | :-----------------------: | :-----------------: |
|  **3.0**   |   **2.0**    |     Ampere     |                  25                  |         12         |                     300                      |             8             |          6          |
|  **4.0**   |   **3.0**    |     Hopper     |                  25                  |         18         |                     450                      |             8             |          4          |
|  **5.0**   |   **4.0**    |   Blackwell    |                  50                  |         18         |                     900                      |           8/72            |        2/18         |

Blackwell（B200）默认采用 8 卡节点，而 GB200 NVL72 支持高达 72 颗 GPU 的超大 NVLink 域。上表同时列出了 8 卡与 72 卡系统的参数。

### 测验 2：GPU 节点

下面再来几道关于网络互联的练习题。我觉得亲手把这些题算一遍特别有价值，因为它们会迫使你真正推演底层的通信流量路径。

**问题 1 [H100 节点总带宽]：** 在一个配备 4 颗 NVSwitch 的 8×H100 节点中，每个节点总共拥有多少带宽？*提示：请同时考虑 NVLink 链路带宽和 NVSwitch 交换机带宽。*

{% details 点击查看解答 %}

**解答：** 节点内有 4 颗 NVSwitch（注：原文误写 Gen4，H100 对应的是 Gen3 NVSwitch，端口为 NVLink 4.0），每颗具备 `64 * 25e9 = 1.6 TB/s` 的单向带宽，交换机层面总计提供 `4 * 1.6e12 = 6.4e12` 字节/秒的带宽。但别忘了，每颗 GPU 只能承受 450 GB/s 的单向（出向）带宽，因此 8 颗 GPU 合计最多只能产生 `450e9 * 8 = 3.6 TB/s` 的流量。取两者较小值，节点的实际峰值总带宽为 3.6 TB/s。

{% enddetails %}

**问题 2 [对分带宽]：** 对分带宽（Bisection Bandwidth）定义为将网络均匀划分为两个相等半区时，跨越两个半区之间的最小可用带宽。换句话说，把网络一分为二，两边之间最多能通过多少带宽？请计算一个 8×H100 节点的对分带宽。*提示：对分带宽通常计入双向流量。*

{% details 点击查看解答 %}

**解答：** 任意均匀划分都会让每个半区包含 4 颗 GPU，每个半区最多可以向另一半区出向发送 `4 * 450 GB/s` 的数据。计入两个方向同时流动的流量，跨过分割面的总带宽为 `8 * 450 GB/s`，即 3.6 TB/s 的对分带宽。这正是 NVIDIA 在[官方报告](https://hc34.hotchips.org/assets/program/conference/day2/Network%20and%20Switches/NVSwitch%20HotChips%202022%20r5.pdf)中公布的数值。

{% enddetails %}

**问题 3 [AllGather 开销]：** 给定一个总大小为 $B$ 字节的数组，在 8×H100 节点上执行一次（吞吐量受限的）AllGather 需要多长时间？请针对 `bf16[D_X, F]`（其中 `D = 4096`，`F = 65,536`）算出具体时间。*回答此题前建议先阅读 TPU 集合通信[章节](../sharding)。先试着在这里自己推导，下一节我们会更深入地讲解 GPU 集合通信。*

{% details 点击查看解答 %}

**解答：** 每颗 GPU 的出向带宽为 450 GB/s，初始时每颗 GPU 持有 $B / N$ 字节（这里节点大小 `N = 8`）。我们可以想象每个节点（GPU）依次将自己的分片发送给其余 $N - 1$ 颗 GPU，总共需要 $(N - 1)$ 轮，每轮耗时 $T_\text{comms} = (B / (N * W_\text{unidirectional}))$，因此总耗时为 $T_\text{comms} = (N - 1) * B / (N * W_\text{unidirectional})$。近似来看就是 $B / W_\text{uni}$，即 $B / \text{450e9}$。

对于题目给定的数组，总字节数为 `B = 4096 * 65536 * 2 = 536e6` 字节，因此总时间为 `536e6 * (8 - 1) / (8 * 450e9) = 1.04 ms`（使用近似公式则为 `536e6 / 450e9 = 1.19 ms`）。由于实际可能受延迟和软件开销影响，真实耗时往往高于理论值（实测大约在 1.5 ms 左右）。

{% enddetails %}

### 超越单节点：跨节点网络

一旦跨越单个节点，GPU 网络拓扑的标准化程度就低得多了。NVIDIA 发布了一份[参考 DGX SuperPod 架构](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/network-fabrics.html)，展示了如何用 InfiniBand 将多个节点互联成超大规模 GPU 集群，但客户和数据中心运营商通常会根据自身需求自由定制。<d-footnote>例如，Meta 训练 LLaMA-3 所用的数据中心网络就与这里的参考架构截然不同——它采用的是以太网、三层交换架构，且顶层交换机存在收敛比（Oversubscribed，即非满对分带宽）。</d-footnote>

下面是一套 1024 卡 H100 参考系统的拓扑图，其中最底层的每个方框代表一台 8×H100 节点，内置 8 颗 GPU、8 张 400 Gbps CX7 网卡（每颗 GPU 配一张）以及 4 颗 NVSwitch。

{% include figure.liquid path="assets/gpu/h100-superpod.png" class="img-fluid" caption="<b>图：</b>参考 1024 卡 H100 DGX SuperPod 拓扑图，包含 128 个节点（有时为 127 个），每个节点装有 8 颗 H100 GPU 并接入 InfiniBand 横向扩展（Scale-Out）网络。每 32 个节点（256 颗 GPU）组成一个“可扩展单元（Scalable Unit / SU）”。Leaf 层和 Spine 层 IB 交换机为节点间提供了充足的满对分带宽。" %}

**可扩展单元（Scalable Units，SU）：** 每 32 个节点挂接在同一组 8 台 Leaf（叶）InfiniBand 交换机下，构成一个“可扩展单元（SU）”。单个 SU 包含 256 颗 GPU、节点内的 4 颗 NVSwitch/节点以及 8 台 InfiniBand Leaf 交换机。图中所示的全部外部线缆均为 InfiniBand NDR（全双工 50 GB/s），搭配 64 端口 NDR IB 交换机（每端口同样为 50 GB/s）。*注意：单台 IB 交换机的总带宽是 NVSwitch 的 2 倍（64 个 400 Gbps 端口）。*

**SuperPod：** 整个 SuperPod 再通过 16 台顶层“Spine（脊）”IB 交换机将 4 个 SU 互联起来，从而组成 1024 卡集群：共计 512 颗节点级 NVSwitch、32 台 Leaf IB 交换机和 16 台 Spine IB 交换机，总计 `512 + 32 + 16 = 560` 台交换机。Leaf 交换机按每 32 个节点一组连接节点（因此每 256 颗 GPU 对应 8 台 Leaf 交换机），而所有 Leaf 交换机与所有 Spine 交换机全互联。

**我们究竟拥有多少带宽？** 这套 InfiniBand 网络（又称“横向扩展网络 / Scale-Out Network”）的整体拓扑是一棵**胖树（Fat Tree）**，其线缆和交换机配置保证了在节点层之上具备**满对分带宽（Full Bisection Bandwidth）**（此处为每节点 400 GB/s）。这意味着无论你如何将所有节点一分为二，每个节点都可以同时以 400 GB/s 的速率向另一半区的节点发送数据。更重要的是，这保证了在横向扩展网络中我们拥有近似恒定的 AllReduce 带宽！虽然底层未必完全按环形实现，但你可以想象在横向扩展网络中跨越任意多个节点构造一个逻辑环来做环形归约——因为在胖树上你总能构造出一条囊括全部节点的满带宽逻辑环。

| 层级 | GPU 数量 | 每单元交换机数 | 交换机类型 | 每单元总带宽（TB/s，全双工） | 单 GPU 对单 GPU 带宽（GB/s，全双工） | 胖树有效带宽（GB/s，全双工） |
| :---: | :------------: | :-------------------------: | :---------: | :------------------------------------------: | :--------------------------------------: | :---: |
| Node（节点）  |       8        |              4              |     NVL     |                     3.6                      |                   450                    | 450 |
| Leaf（叶层）  |      256       |              8              |     IB      |                     12.8                     |                    50                    | 400 |
| Spine（脊层） |      1024      |             16              |     IB      |                     51.2                     |                    50                    | 400 |

作为对比，一颗 TPU v5p 每条链路拥有约 90 GB/s 的出向带宽，沿 3D 环面全部轴向合计高达 540 GB/s 的出向带宽。虽然 TPU 的互联并非点对点全交换，因此只能用于受限且均匀的通信模式，但它依然提供了高得多的芯片间带宽，并且能够平滑扩展至超大规模拓扑（至少可达 8960 颗 TPU）。

理论上，GPU 交换网络也可以通过增加交换机数量或引入更多层级来扩展到任意规模，代价则是更高的通信延迟和极其昂贵的网络交换设备。

<p class="takeaway"><strong>核心要点：</strong>在 H100 单节点内部，每颗 GPU 拥有 450 GB/s 的满胖树有效带宽；而跨越节点边界后，该数值降为节点到节点的 400 GB/s。这一落差对各类集合通信原语的性能将产生决定性影响。</p>

**GB200 NVL72：** NVIDIA 近期开始量产新一代 GB200 NVL72 GPU 集群，它将 72 颗 GPU 整合进同一个 NVLink 域内，域内任意 GPU 之间拥有高达 900 GB/s 的全带宽。这些超大节点还可以继续通过按比例放大（9 倍）的 IB 胖树带宽互联成更大规模的 SuperPod。其拓扑示意图如下：

{% include figure.liquid path="assets/gpu/gb200-superpod.png" class="img-fluid" caption="<b>图：</b>包含 576 颗 GPU 的 GB200 DGX SuperPod 拓扑示意图。最底层的每个机柜（Rack）内部装有 72 颗 GB200 GPU。" %}

统计单个节点（即单个 NVL72 机柜，对应图中的橙色连线）的出向带宽：我们有 `4 * 18 * 400 / 8 = 3.6 TB/s` 的带宽通往 Leaf 层，正好是 H100 节点的 9 倍（与单节点 GPU 数量翻 9 倍相匹配）。这意味着决定跨节点通信的关键指标——节点出向带宽——得到了*大幅*跃升，甚至使得跨节点集合通信的瓶颈时间反而可能*低于*节点内部！更多讨论请参阅[附录 A](#appendix-a-how-does-this-change-with-gb200)。

|  节点类型  | 每节点 GPU 数 | 单 GPU 出向带宽 | 节点出向带宽 |
| :---------: | :-----------: | :------------------: | :-------------------: |
|    H100     |       8       |        450e9         |         400e9         |
|    B200     |       8       |        900e9         |         400e9         |
| GB200 NVL72 |      72       |        900e9         |        3600e9         |

<p class="takeaway"><strong>核心要点：</strong>GB200 NVL72 SuperPod 极大地提升了单节点规模与节点出向带宽，这将显著改写我们的性能屋顶线。</p>

### 测验 3：超越单节点

**问题 1 [胖树拓扑验证]：** 根据上面的 DGX H100 拓扑图，计算整个 1024 卡 Pod 在节点层级上的对分带宽，并证明每一层的链路与交换机带宽都恰好被设计成保证满对分带宽。*提示：请务必同时核算链路带宽和交换机带宽。*

{% details 点击查看解答 %}

**解答：** 我们逐层逐组件来算：

* 首先，每个节点通过 8 条 400 Gbps NDR IB 线缆连接到 Leaf 交换机，为每个节点提供 `8 * 400 / 8 = 400 GB/s` 的上行带宽。每个 SU 有 8 台 Leaf 交换机，每台总带宽 3.2 TB/s（64 个 400 Gbps 端口），但其中只有一半（32 个端口）朝下连接节点、接入 SU 内部流量，因此每台 Leaf 交换机承接 `32 * 400 / 8` 字节/秒？不对，注意这里 8 台 Leaf 交换机每台有 32 个下行端口，合计 `8 * 32 * 50 GB/s = 12.8 TB/s`（原文笔误略去了乘以 8 台的过程，结果 12.8 TB/s 正确），分摊到 32 个节点上恰好又是每节点 400 GB/s。
* 接着看 Spine 层：每个 SU 通过 `8 * 16 * 2` 条 400 Gbps NDR IB 线缆连接到 Spine 交换机，为每个 SU 提供 `8 * 16 * 2 * 400 / 8 = 12.8 TB/s` 的带宽，分摊到 32 个节点同样恰好是 400 GB/s/节点。整个集群共有 16 台 Spine 交换机，每台带宽 3.2 TB/s，总计 `16 * 3.2 = 51.2 TB/s`，分摊到 128 个节点依然恰好是 400 GB/s/节点。

因此，无论如何将这 128 个节点一分为二，任意对分面都能提供每节点 400 GB/s 的带宽。每一个组件都精准匹配了构成满对分胖树所需的带宽。

{% enddetails %}

**问题 2 [扩展到更大规模的 DGX Pod]：** 假设我们想在 2048 颗 GPU 而非 1024 颗上训练，改造上述 DGX 拓扑最简单/最合理的方法是什么？如果要扩展到 4096 颗呢？*提示：没有唯一标准答案，但请尽量控制成本，并时刻留意交换机端口数上限。[这份文档](https://docs.nvidia.com/dgx-superpod-reference-architecture-dgx-h100.pdf)可能会有帮助。*

{% details 点击查看解答 %}

**解答：** 一种很自然的方案是保持 SU 结构不变（每 32 个节点挂在 8 台 Leaf 交换机下），只增加 SU 数量并配套增加顶层交换机。对于 2048 颗 GPU，我们需要 8 个 SU，配合 2 倍数量即 32 台 Spine 交换机，即可提供足够的带宽。

这里会遇到一个小问题：每台 Leaf 交换机只有 64 个端口，而在 1024 卡架构图中全部端口已经用满了（32 个朝下连节点，32 个朝上通过每台 Spine 2 条线缆连到 16 台 Spine）。解决办法很简单：把每台 Leaf 到每台 Spine 的 2 条 400 Gbps NDR 线缆改为 1 条，这样连到 32 台 Spine 同样只占 32 个上行端口，总带宽不变却省出了端口。

但当规模扩大到 4096 颗 GPU 时，端口数就真的耗尽了，因此必须引入新一层的间接转发——也就是再增加一层交换层级。NVIDIA 将这一层称为“核心交换机（Core Switches）”，构建 4096 卡集群时使用 128 台 Spine 交换机和 64 台 Core 交换机。你可以自己算一下，验证这套配置同样能提供充足的满对分带宽。

{% enddetails %}

## 集合通信在 GPU 上如何工作？

GPU 可以执行与 TPU 完全相同的集合通信操作（Collectives）：ReduceScatter、AllGather、AllReduce 和 AllToAll。但与 TPU 不同的是，这些操作在 GPU 上的工作方式和代价会取决于它们是在节点内部（经由 NVLink）还是跨节点（经由 InfiniBand）执行。NVIDIA 在 [NVSHMEM](https://developer.nvidia.com/nvshmem) 和 [NCCL](https://developer.nvidia.com/nccl)（读作 “nickel”）库中实现了这些集合通信原语，其中 NCCL 已在[这里](https://github.com/NVIDIA/nccl)开源。尽管 NCCL 会根据延迟要求和网络拓扑动态选用多种不同算法实现（详见[讨论](https://github.com/NVIDIA/nccl/issues/1415#issuecomment-2310650081)），但从下文开始，我们将围绕交换式树状网络上的理论最优模型展开分析。

### 节点内集合通信

**AllGather 或 ReduceScatter：** 在节点内部执行 AllGather 或 ReduceScatter 时，你可以像在 TPU 上一样沿一个逻辑环（Ring）执行，每一跳都跑满单 GPU 到 GPU 的全部带宽。只需将节点内的 GPU 任意排成一个环，然后沿环以满带宽传递数据分片即可。<d-footnote>你也可以等价地理解为：每颗 GPU 将其大小为 $\text{bytes} / N$ 的分片分别发送给其余 $N - 1$ 颗 GPU，总通信字节数为 $(N - 1) * N * \text{bytes} / N$，得到的结果完全相同。</d-footnote> 每一跳的耗时为 $T_\text{hop} = \text{bytes} / (N * \text{GPU egress bandwidth})$，因此总通信时间为：

$$T_\text{AG or RS comms} = \frac{\text{bytes} \cdot (N - 1)}{N \cdot \text{GPU egress bandwidth}} \rightarrow \frac{\text{bytes}}{\text{GPU egress bandwidth}}$$

你会发现这与 TPU 上的公式完全一致。至于 AllReduce，照例可以拆成一次 ReduceScatter 加一次 AllGather，代价为上述的 2 倍。

{% include figure.liquid path="assets/gpu/all-gather.gif" class="img-fluid" caption="<b>图：</b>带宽最优的一维环形（1D Ring）AllGather 算法。对于总计 $B$ 字节的数据，该算法通过顶层交换机发送 $X - 1$ 次、每次发送 $B / X$ 字节。" %}

如果你更关心通信延迟（例如待通信的张量非常小），可以改用树形归约（Tree Reduction）：先两两一组归约，再四人一组，再八人一组，总跳数从 $N - 1$ 降至 $\log(N)$，而总传输数据量与带宽理论下界仍然相同。

<p class="takeaway"><strong>核心要点：</strong>在单个节点内部对大小为 $B$ 字节的数组执行 AllGather 或 ReduceScatter，耗时约为 $T_\text{comms} = B * (8 - 1) / (8 * W_\text{GPU egress}) \approx B / W_\text{GPU egress}$。理论上在 H100 上约为 $B / \text{450e9}$，在 B200 上约为 $B / \text{900e9}$。除非启用网络内归约（In-Network Reduction），否则 AllReduce 的代价是它的 2 倍。</p>

<b style="color: #57cf57;">随堂测验 1 [AllGather 耗时]：</b> 在一个全双工带宽为 450 GB/s 的 8×H100 节点上，执行 `AllGather(bf16[B_X, F])` 需要多长时间？设 $B = 1024$，$F = 16,384$。

{% details 点击查看解答 %}

**解答：** 数组总大小为 $2 \cdot B \cdot F$ 字节，单向出向带宽为 450e9 字节/秒。粗略耗时为 $T_\text{comms} = (2 \cdot B \cdot F) / \text{450e9}$，更精确地说是 $(2 \cdot B \cdot F \cdot (8 - 1)) / (8 \cdot \text{450e9})$。代入题目数值，粗略结果为 $(2 \cdot 1024 \cdot 16384) / \text{450e9} = \text{75 us}$，精确结果则为 $\text{65 us}$。

{% enddetails %}

**AllToAll：** 节点内的 GPU 彼此全互联，这使得 AllToAll 变得……非常简单：每颗 GPU 直接把数据发给目标 GPU 就行了。在节点内部，对于总大小为 $B$ 字节的数据，每颗 GPU 持有 $B / N$ 字节，并向其余 $N - 1$ 颗目标 GPU 各发送 $B / N^2$ 字节，因此总通信耗时为：

$$T_\text{AllToAll comms} = \frac{B \cdot (N - 1)}{W \cdot N^2} \approx \frac{B}{W \cdot N}$$

对比一下 TPU：TPU 上 1D 环面 AllToAll 的代价是 $B / (4W)$。因此在单个 8 卡节点内，GPU 获得了 2 倍的理论加速（$B / 4W$ 对比 $B / 8W$）。

对于混合专家（Mixture of Experts，MoE）模型，我们经常需要执行*稀疏或不规则（Sparse / Ragged）AllToAll*：我们保证在输出维度上，$N$ 个分片中最多只有 $k$ 个是非零的，即 $T_\text{AllToAll} \rightarrow K[B, N]$ 且沿该轴最多只有 $k$ 个非零项。这样通信开销按 $k / N$ 的比例缩减，总计约为 $\min(k / N, 1) \cdot B / (W \cdot N)$。在 MoE 中，每个 token 往往近似独立随机地挑选专家，因此有一定概率落到同一分片从而实际命中的不同分片数少于 $k$，给出近似代价 $(N-1)/N \cdot \min(k/N, 1) \cdot B / (W \cdot N)$。<d-footnote>真实代价实际上是 $$(1 - \left(\frac{Z - 1}{Z}\right)^K) \cdot \frac{Z - 1}{Z}$$ 即掷 $K$ 次 $Z$ 面骰子所得不同面数的期望比例，但它与前面给出的近似值非常接近。详见附录。</d-footnote>

<b style="color: #c55404ff;">随堂测验 2 [AllToAll 耗时]：</b> 在一个单向带宽为 450 GB/s 的 8×H100 节点上，执行 AllToAll<sub>X->N</sub>(bf16[B<sub>X</sub>, N]) 需要多长时间？如果我们已知 8 个条目中只有 4 个非零，耗时又会如何变化？

{% details 点击查看解答 %}

**解答：** 注意这里 $B$ 是数组的 batch 维度，因此数组总字节数为 $V = 2 \cdot B \cdot N$。由上文公式可知，在稠密（Dense）情况下，通信耗时为 $V \cdot (N-1) / (W \cdot N^2)$，约等于 $V / (W \cdot N)$。如果我们已知只有 $\frac{1}{2}$ 的条目是非填充有效数据，那么实际发送量减半，耗时变为 $V \cdot (k/N) / (W \cdot N) = V / (2 \cdot W \cdot N)$，大致只有稠密情况的一半。

{% enddetails %}

<p class="takeaway"><strong>核心要点：</strong>在单个 GPU 节点内，对 $B$ 字节的数组执行 AllToAll 的耗时约为 $T_\text{comms} = (B \cdot (8 - 1)) / (8^2 \cdot W_\text{GPU egress}) \approx B / (8 \cdot W_\text{GPU egress})$。对于不规则（Top-$k$）AllToAll，耗时进一步降至 $(B \cdot k) / (64 \cdot W_\text{GPU egress})$。</p>

**实测数据：** 下图展示了在 8×H100 节点上实测的 AllReduce 带宽曲线。其中 Algo BW（算法带宽）是直接测得的吞吐（字节数 / 耗时），而 Bus BW（总线带宽）按 $2 \cdot W \cdot (8 - 1) / 8$ 换算得到，理论上反映实际物理链路带宽。你会发现，实测 Bus BW 最高确实能达到接近 370 GB/s——虽然低于 450 GB/s 的标称值，但已算比较接近；然而，要达到这一水平需要**单卡约 10 GB** 的超大消息。也就是说，虽然上述理论公式本身是对的，但在 GPU 上需要极大的张量才能逼近理论带宽。

{% include figure.liquid path="assets/gpu/gpu-all-reduce-bw.png" class="img-fluid" caption="<b>图：</b>关闭 SHARP 时，8×H100 节点内 AllReduce 吞吐量实测曲线。蓝色曲线为实测等效链路带宽（Bus BW），由实测值按 $2 * \text{bytes} * (N - 1) / (N * \text{runtime})$ 计算得出。注意即使面对高达 10 GB 的巨型数组，实测带宽仍与宣称的 450 GB/s 有明显差距。" %}

这是一个非常现实的工程难题，它给我们的理论推导增添了不少变数：例如，哪怕是对一个体量相当合理的张量做 AllReduce——比如 LLaMA-3 70B 的 MLP 激活（形状 `bf16[8192, 28672]`，在 8 路模型并行分片后为 `bf16[8192, 3584] = 58 MB`）——实测也只能跑出大约 150 GB/s，远不及 450 GB/s 的峰值。相比之下，TPU 在小得多的消息尺寸下就能打满峰值带宽（见附录 B）。

<p class="takeaway"><strong>核心要点：</strong>尽管 NVIDIA 宣称 H100 NVLink 带宽高达 450 GB/s，但在实践中很难超过 370 GB/s，因此在使用上述公式估算时应留出相应折扣。</p>

**网络内归约（In-Network Reductions）：** 从 Hopper 架构开始，NVIDIA 交换机支持名为 [SHARP（Scalable Hierarchical Aggregation and Reduction Protocol，可扩展分层聚合与归约协议）](https://developer.nvidia.com/blog/advancing-performance-with-nvidia-sharp-in-network-computing/) 的技术，实现了“网络内归约”。这意味着*网络交换机本身*可以直接执行加法等归约运算，并将归约结果多播（MultiCast）给多颗目标 GPU：

{% include figure.liquid path="assets/gpu/sharp-algorithm.png" class="img-fluid" caption="<b>图：</b>不启用 SHARP 时，AllReduce 的理论开销是 2 倍，因为数据必须两次经过每颗 GPU。而在实践中（基于 NCCL 2.27.5），启用 SHARP 带来的加速大约只有 30%。" %}

从理论上讲，SHARP 几乎将 AllReduce 的开销减半：每颗 GPU 只需把数据发往顶层交换机，由交换机直接完成归约并将结果广播回各颗 GPU，无需从每颗 GPU 出向发送两遍，同时也降低了网络延迟。

$$T_\text{SHARP AR comms} = \frac{\text{bytes}}{\text{GPU egress bandwidth}}$$

请注意，这个公式是**精确成立**的，并没有 $(N-1)/N$ 的折扣因子。原因在于：每颗 GPU 首先出向发送 $B \cdot (N - 1) / N$ 字节，随后接收其本地分片的部分归约结果（入向 $B / N$），在本地完成残余归约后再出向发送 $B / N$ 字节，最后接收完全归约好的其余分片（入向 $B \cdot (N - 1) / N$），合计正好入向与出向各传输 $B$ 字节。

然而在实践中，开启 SHARP 后的带宽提升大约只有 30%，远不如理论预测的 75%（注：相对于无 SHARP 的 $(N-1)/N$ 因子，2× 带宽的理论净增益约 75%）。这使得有效集合通信带宽只提升到了大约 480 GB/s，远远谈不上翻倍。

{% include figure.liquid path="assets/gpu/sharp-all-reduce-cost.png" class="img-fluid" caption="<b>图：</b>节点内开启与关闭 NVIDIA SHARP 时的 AllReduce 算法带宽（Algo BW）实测对比。峰值吞吐提升约为 30%，而理论上算法层面本应实现接近 75% 的提升。" %}

<p class="takeaway"><strong>核心要点：</strong>理论上，大多数 NVIDIA 交换机支持的 SHARP 技术应当把 $B$ 字节 AllReduce 的开销从约 $2 * B / W$ 降至 $B / W$。但在实际测试中，带宽仅提升约 30%。由于纯 AllReduce 在现代 LLM 训练中本身比较少见，这项特性在实践中的收益并不算特别突出。</p>

### 跨节点集合通信

当我们跨出单个节点进入集群尺度时，通信代价的分析会变得更微妙一些。在树状网络上执行归约时，你可以想象一个自底向上的过程：先在节点内部完成归约，再上升到 Leaf 层，最后到 Spine 层，每一层都运行常规的集合通信算法。对于 AllReduce 而言，这种分层方式能大幅减少总通信量——在节点内完成归约之后，每个节点只需向 Leaf 层上传 $B$ 字节，而不是 $B * N$ 字节。

**跨节点通信的代价有多大？** 在一阶近似下，由于横向扩展网络具有满对分带宽，*无论底层树形归约的具体实现细节如何*，执行一次 AllGather 或 ReduceScatter 的耗时大致等于缓冲区的总字节数除以**节点出向带宽**（在 H100 上为 400 GB/s）：

$$T_\text{AG or RS comms} = \frac{\text{bytes}}{W_\text{node egress}} \underset{H100}{=} \frac{\text{bytes}}{\text{400e9}}$$

其中 $W_\text{node egress}$ 在上述 H100 网络中通常为 400 GB/s（即每个节点出向的 8 条 400 Gbps IB 链路）。最直观的理解方式是想象在*集群中的全部节点*之间做一次环形归约：得益于胖树拓扑，我们总能在任意相邻节点间凑出满额的 $W_\text{node egress}$ 带宽，从而构造出一条涵盖所有节点的满带宽逻辑环来执行常规归约。节点内部的归约（几乎）永远不会成为瓶颈，因为它拥有更高的带宽和更低的延迟；不过严格来说，总耗时由两者中的较慢者决定：

$$T_\text{total} = \max(T_\text{comms at node}, T_\text{comms in scale-out network}) = \max\left[\frac{\text{bytes}}{W_\text{GPU egress}}, \frac{\text{bytes}}{W_\text{node egress}}\right]$$

{% details 点击查看更精确的推导过程 %}

更精确地说，我们实际上是在网络的每一层各自执行一次环形归约，且各层之间大都可以流水线重叠，因此总耗时为：

$$T_\text{AG or RS comms} = \text{bytes} \cdot max_\text{depth i}\left[\frac{D_i - 1}{D_i \cdot W_\text{link i}}\right]$$

其中 $D_i$ 是第 $i$ 层的度数（Degree，即第 $i$ 层每个父节点下的子节点数量），$W_\text{link i}$ 是连接每个子节点到第 $i$ 层的链路带宽。

利用这个公式，我们可以算出给定拓扑下的有效 AllGather/AllReduce 带宽为 $\min_{\text{depth } i}(D_i * W_\text{link i} / (D_i - 1))$。针对上述 1024 卡 H100 SuperPod：

* **Node 层：** 单个节点内有 8 颗 GPU，故 $D_\text{node} = 8$，单卡带宽 $W_{\text{link } i} = 450\text{ GB/s}$。因此该层 AG 带宽为 `450e9 * 8 / (8 - 1) = 514 GB/s`。
* **Leaf 层：** 单个 SU 内有 32 个节点，故 $D_\text{leaf} = 32$，每节点带宽 $W_{\text{link } i} = 400\text{ GB/s}$（8 条 400 Gbps IB 链路）。因此该层带宽为 `400e9 * 32 / (32 - 1) = 413 GB/s`。
* **Spine 层：** 整个 SuperPod 有 4 个 SU，故 $D_\text{spine} = 4$，每个 SU 上行带宽 $W_{\text{link } i} = 12.8\text{ TB/s}$（由前述 `8 * 16 * 2 * 400 Gbps` 链路提供）。该层带宽为 `12.8e12 * 4 / (4 - 1) = 17.1 TB/s`。

因此，整体的 AG 或 RS 有效带宽为 `min(514 GB/s, 413 GB/s, 17.1 TB/s) = 413 GB/s`，瓶颈落在 Leaf 层；也就是说，实际耗时 $T_\text{AG or RS comms} = B / \text{413 GB/s}$，哪怕在最高层级上也拥有约 413 GB/s 的有效归约带宽。如果开启了 SHARP 来做 AllReduce，由于没有 $(N - 1) / N$ 因子，等效带宽会略低一点（约 400 GB/s）。无论如何，450 GB/s 与 400 GB/s 作为工程近似值都已经足够准确。

{% enddetails %}

**其他集合通信原语：** 除非启用 SHARP，否则跨节点 AllReduce 的开销依然是上述的 2 倍（NVIDIA 同样提供支持 SHARP 的 IB 交换机，不过并非所有云厂商都部署了该特性）。而 **AllToAll** 一旦跨出节点，情况就会剧烈恶化——因为它不像 AllReduce 那样具有“可分层聚合”的性质。如果我们想在每颗 GPU 与所有其他 GPU 之间互发数据，就无法通过节点内归约来削减出向流量，而必须把所有跨节点数据都挤过节点出口。这意味着，如果一个 $N$ 路 AllToAll 跨越了 $M = N / 8$ 个节点，其通信耗时为：

$$T_\text{AllToAll comms} = \frac{B \cdot (M - 1)}{M^2 \cdot W_\text{node egress}} \approx \frac{B}{M \cdot W_\text{node egress}}$$

折算到单颗 GPU 上，有效带宽实际上只有 50 GB/s 而非 400 GB/s。仅仅是从单个 H100 节点内部扩展到跨越 2 个节点，AllToAll 耗时就会从 $B / (8 * \text{450e9})$ 恶化到 $B / (2 \cdot \text{400e9})$——性能骤降超过 4 倍！

下表汇总了 1024 卡 DGX H100 SuperPod 各层级的架构参数与集合通信带宽：

|   层级   | GPU 数量 | 度数（子节点数） | 交换机总带宽（全双工，TB/s） | 线缆总带宽（全双工，TB/s） | 集合通信带宽（GB/s） |
| :-------: | :------------: | :-----------------: | :----------------------------------: | :---------------------------------: | :-------------------------: |
|   Node（节点）    |       8        |          8          |                 6.4                  |                 3.6                 |             450             |
| Leaf (SU) |      256       |         32          |                 25.6                 |                12.8                 |             400             |
|   Spine（脊层）   |      1024      |          4          |                 51.2                 |                51.2                 |             400             |

这里我们用“集合通信带宽（Collective Bandwidth）”来表示单颗 GPU（节点内）或单个节点（跨节点）的有效出向带宽。从定义上看，它也等于 $\text{对分带宽} * 2 / N$（其中 $N$ 为该层级单元数）。

<p class="takeaway"><strong>核心要点：</strong>跨越节点层级后，对 $B$ 字节执行 AllGather 或 ReduceScatter 的耗时约为 $B / W_\text{node egress}$（在 H100 DGX SuperPod 上为 $B / \text{400e9}$）；除非开启 SHARP，AllReduce 代价为其 2 倍。整个横向扩展网络采用胖树拓扑，旨在保证任意节点对之间拥有恒定的满对分带宽。</p>

**当数组同时沿另一条轴分片时的归约开销：** 考虑下面这种归约操作的代价：

$$\text{AllReduce}_X(A[I_Y, J]\ \{ U_X \})$$

这里我们沿轴 $X$ 执行 AllReduce，而待归约数组本身已经沿另一条轴 $Y$ 做了分片。在 TPU 上，这类操作的总通信开销相比未分片情况会直接降低为原来的 $1 / Y$，因为每个轴分片需要发送的数据量只有原来的 $1 / Y$。但在 GPU 上，开销取决于哪条轴是“内层轴（Inner Axis）”（即先放进节点内还是跨节点），以及内层轴是否跨越了多个节点。假设 $Y$ 是内层轴，数组总大小为 $\text{bytes}$ 字节，那么总耗时确实会随 $Y$ 缩小，但**跨节点部分只有在 $Y$ 跨越多个节点时才会真正加速**：

$$T_\text{comms at node} = \frac{\text{bytes}}{W_\text{GPU egress}} \cdot \frac{1}{\min(Y, D_\text{node})}$$

$$T_\text{comms in scale-out network} = \frac{\text{bytes}}{W_\text{node egress}} \cdot \frac{D_\text{node}}{\max(D_\text{node}, Y)}$$

$$T_\text{total} = \max(T_\text{comms at node}, T_\text{comms in scale-out network})$$

其中 $N$ 为总 GPU 数量，$D_\text{node}$ 依然是单个节点内的 GPU 数量（即节点的度数）。不难看出：如果 $Y \le D_\text{node}$，我们在节点内部获得了加速，但由于横向扩展网络仍是瓶颈，整体耗时通常并不会缩短；而一旦 $Y > D_\text{node}$，随着 $Y$ 跨越的节点数增加，整体通信速度就会按跨越节点数成比例提升。

如果要精确刻画环形归约，对于树状网络上的 $\text{AllGather}_X(A_Y \{ U_X \})$（假设 $Y$ 为内层轴），一般性公式为：

$$T_\text{AR or RS comms} = \text{bytes} \cdot \max_{\text{depth } i}\left[\frac{D_i - 1}{D_i \cdot \max(Y, S_{i-1}) \cdot W_{\text{link } i}}\right]$$

其中 $S_i$ 是树中第 $i$ 层以下各子节点的规模之积（$M * N * \dots$）。这个公式本质上表达的是：内层轴跨越的 GPU 或节点越多，外层归约可同时调动的并行链路总带宽就越大——但前提是必须跨出对应层级的子单元边界。

**随堂测验 3 [沿双轴分片]：** 假设我们要在单个 SU（256 颗芯片）上执行 $\text{AllGather}_X(\text{bf16}[D_X, F_Y])$，其中 $Y$ 是内层轴。该操作的耗时作为 $D$、$F$ 和 $Y$ 的函数是多少？

{% details 点击查看解答 %}

**解答：** 我们可以分两种情况讨论：$Y \le 8$ 与 $Y > 8$。当 $Y \le 8$ 时，瓶颈依然卡在 Leaf 交换机（每个节点仍需为整个 $F$ 维度的全部 $Y$ 个分片汇总出向），因此耗时与通常一样，为 $T_\text{comms} = 2 * D * F * (32 - 1) / (32 * \text{400e9})$。而当 $Y > 8$ 时，由上述公式可得近似耗时为：

$$T_\text{comms} = \frac{2 \cdot D \cdot F \cdot 256}{Y \cdot \text{12.8e12}} = \frac{2DF}{Y \cdot \text{50GB/s}}$$

取 `D = 8192`、`F = 32,768`，绘图如下：

{% include figure.liquid path="assets/gpu/sharded-all-gather-cost.png" class="img-fluid" caption="<b>图：</b>随着内层轴 $Y$ 跨越越来越多节点，分片 AllGather 的理论通信耗时变化曲线。" %}

请注意，当我们恰好做 8 路模型并行（$Y = 8$）时，虽然把节点内归约的开销降低了 8 倍，但跨节点的总耗时却纹丝不动——也就是说，节点内 8 路分片虽然没有增加额外负担，但也并未帮我们提升外层集合通信的总带宽。

{% enddetails %}

<p class="takeaway"><strong>核心要点：</strong>当存在多条分片轴时，外层归约的通信开销会按<strong>内层轴所跨越的节点数量</strong>成比例缩减。</p>

### 测验 4：集合通信

**问题 1 [单个 SU 内的 AllGather]：** 仅考虑包含 $M$ 个节点、每节点 $N$ 颗 GPU 的单个 SU。在执行一次总大小为 $B$ 字节的 AllGather 时，节点级交换机精确地入向（Ingress）和出向（Egress）了多少字节？顶层（Leaf/Spine）交换机呢？

{% details 点击查看解答 %}

**解答：** 让我们分步拆解整个通信流：

1. 每颗 GPU 将自己持有的 $B / MN$ 字节发送给节点级交换机，因此节点内入向总量为 $N \cdot B / (MN) = B / M$ 字节。
2. 节点将这完整的 $B / M$ 字节全部上行出向发给上层交换机。
3. 节点从上层交换机入向接收其余 $M - 1$ 个节点发来的数据，共 $B * (M - 1) / M$ 字节。
4. 节点级交换机向本节点内的 $N$ 颗 GPU 各自出向发送其缺少的 $B - B / MN$ 字节，合计出向 $N * (B - B / MN) = NB - B / M$ 字节。

汇总起来，节点级交换机总共入向 $B$ 字节（来自本节点 $B/M$ + 上层 $B(M-1)/M$）、出向 $BN$ 字节（上行 $B/M$ + 下行 $NB - B/M$），因此受限于出向带宽，理论耗时为 $T_\text{AllGather} = BN / W_\text{node} = B / \text{450e9}$。

对于上层（SU 的 Leaf / 顶层）交换机，计算其实更简单：它从 $M$ 个节点各入向接收 $B / M$ 字节（总计入向 $B$ 字节），再向 $M$ 个节点各出向发送 $B(M - 1) / M$ 字节（总计出向 $B * (M - 1)$ 字节）。由于出向流量大得多，瓶颈时间就是 $T_\text{AllGather} = B \cdot (M - 1) / (M \cdot W_\text{node}) = B \cdot (M - 1) / (M \cdot \text{400e9})$。

{% enddetails %}

**问题 2 [单节点 SHARP AllReduce]：** 考虑一个包含 $N$ 颗 GPU 的单节点。使用 SHARP（网络内归约）执行总大小为 $B$ 字节的 AllReduce 时，节点级交换机精确地入向和出向了多少字节？

{% details 点击查看解答 %}

**解答：** 和上面一样，逐阶段统计：

1. 每颗 GPU 发送 $B * (N - 1) / N$ 字节给交换机，交换机合计入向 $N * B * (N - 1) / N = B * (N - 1)$ 字节。
2. 交换机对各分片执行部分求和累加，并将对应的 $B / N$ 字节发回给各自归属的 GPU，合计出向 $N * B / N = B$ 字节。
3. 每颗 GPU 在本地加上自己那份残余数据，再把完成的 $B / N$ 字节发回交换机，交换机合计入向 $N * B / N = B$ 字节。
4. 交换机汇齐所有归约完成的分片后执行多播，向每颗 GPU 发送其余 $N - 1$ 份分片即 $B * (N - 1) / N$ 字节，合计出向 $B * (N - 1) / N * N = B * (N - 1)$ 字节。

因此总计入向与出向均为 $B * (N - 1) + B = BN$ 字节。这严格印证了开启 SHARP 时的总耗时恰好就是 $B / W_\text{egress}$。

{% enddetails %}

**问题 3 [跨节点 SHARP AllReduce]：** 考虑一个在单个 $N$ 卡节点上分片的数组 `bf16[D_X, F_Y]`。执行 `AllReduce(bf16[D, F_Y] { U_X })` 需要多长时间？假设启用网络内归约。如果扩展到超过单个节点，情况又会如何不同？

{% details 点击查看解答 %}

**解答：** 我们可以直接沿用上一题的推导。大致来说：每颗 GPU 先出向发送 $B * (X - 1) / (XY)$ 字节，接着接收回 $B / (XY)$ 字节，再把同样大小发回交换机，最后交换机把 $B * (X - 1) / (XY)$ 字节发回每颗 GPU。总计交换机入向和出向流量都是 $NB / Y$ 字节，因此总耗时为 $T_\text{comms} = NB / (Y * N * W_\text{link}) = N * 2DF / (Y * N * W_\text{link}) = 2 * D * F / (Y * W_\text{link})$，总耗时确实随 $Y$ 成反比减小。

但如果跨越了单个节点，节点内部虽然仍按大致相同的流程归约，但当流量经由节点出口发往外部网络时，整个节点需要对外传输完整的 $B$ 字节（而不是 $B / Y$），因为不同的 $Y$ 分片彼此独立、不能合并归约，必须分别送出节点。

{% enddetails %}

**问题 4 [Spine 层级的 AllReduce 代价]：** 考虑与上题相同的设定，但此时 $Y = 256$（因此沿 $X$ 的 AllReduce 发生在 Spine 层级）。该 AllReduce 需要多长时间？同样可以假设启用了网络内归约。

{% details 点击查看解答 %}

**解答：** 这种设定让我们得以动用 Spine 层级极其恐怖的总带宽：4 个 SU 在 Spine 层共享 51.2 TB/s 的总带宽，即每个 SU 拥有 12.8 TB/s 的出向带宽。借助 SHARP，这次 AllReduce 最快只需 `2 * D * F / 12.8e12` 秒！

{% enddetails %}

**问题 5 [2 节点 AllGather 的精确代价]：** 精确计算在恰好 2 个节点上对 $B$ 字节执行 AllGather 的耗时。*请务必计算精确值而非近似值，并同时考虑节点内与跨节点两部分的开销。*

{% details 点击查看解答 %}

**解答：** 在节点内部，耗时为 $T_\text{comms} = B * 7 / (8 * \text{450e9}) = B / \text{514e9}$；而在跨节点（2 节点）层面，精确耗时为 $T_\text{comms} = B * (2 - 1) / (2 * \text{400e9}) = B / \text{800e9}$。惊人的是，此时真正的瓶颈反而落在节点内通信，而不是跨节点的 Leaf 交换机！这正是 DeepSeek-V3 等模型采用 2 路数据并行（2-way DP）的重要动机之一。

{% enddetails %}

## GPU 上 LLM 扩展的屋顶线模型

现在终于到了前面所有铺垫汇聚的高潮：理解大语言模型（LLM）在 GPU 集群上扩展的性能屋顶线（Roofline）。本节与[第 5 部分：TPU 训练并行化](../training)互为姊妹篇。与那章一样，我们的目标是对比不同并行策略下的计算时间 $T_\text{math}$ 与通信时间 $T_\text{comms}$，并精准定位何时出现 $T_\text{comms} > T_\text{math}$。同样，我们聚焦于核心的 MLP 模块：

$$\text{MLP}(x) \equiv x[B, D] *_D W_\text{in}[D, F] \cdot_F W_\text{out}[F, D]$$

其中 $B$ 是**以 token 计数的全局 batch size**（即 $B = \text{batch size} \cdot \text{sequence length}$）。

为了方便查阅，我们再次列出前文汇总的 GPU 与节点级有效出向带宽表：

|  节点类型  | 每节点 GPU 数 | 单 GPU 出向带宽 | 节点出向带宽 |
| :---------: | :-----------: | :------------------: | :-------------------: |
|    H100     |       8       |        450e9         |         400e9         |
|    B200     |       8       |        900e9         |         400e9         |
| GB200 NVL72 |      72       |        900e9         |        3600e9         |

**说明：** 单 GPU 出向带宽与节点出向带宽共同决定了 LLM 的通信屋顶线。下文我们将统一用 $W_\text{collective}$ 表示集合通信有效带宽——具体取单 GPU 带宽还是节点带宽，取决于该并行轴落在节点内部还是跨越了节点边界。

接下来，让我们仿照 TPU 章节的分析框架，依次考察**数据并行（Data Parallelism）、张量并行（Tensor Parallelism）、专家并行（Expert Parallelism）、流水线并行（Pipeline Parallelism）**及其组合的计算-通信屋顶线。本节余下部分的具体数值计算将以 H100 为例；GB200 NVL72 的屋顶线公式完全相同，只是由于节点出向带宽暴增，有时瓶颈反而会转移到节点内部。

### 数据并行

如前所述，纯数据并行（DP）与 ZeRO / FSDP 分片在反向传播中分别涉及梯度 AllReduce 或权重的 AllGather + 梯度 ReduceScatter。在不启用网络内归约的前提下，两者通信总量相同。因此，对于沿大小为 $X$ 的轴做纯数据并行或 FSDP，每层反向传播的计算与通信时间分别为：

$$T_\text{math} = \frac{2 \cdot 2 \cdot 2 \cdot BDF}{X \cdot C}$$

$$T_\text{comms} = \frac{2 \cdot 2 \cdot 2 \cdot DF}{W_\text{collective}}$$

因此，要保持算力受限（$T_\text{math} > T_\text{comms}$），必须满足 $B / (XC) > 1 / W_\text{collective}$，即：

$$\frac{B}{X} > \frac{C}{W_\text{collective}}$$

其中 $W_\text{collective}$ 视分片范围落在节点内还是跨节点，分别取单 GPU 出向带宽或节点出向带宽。代入 H100 参数可得：

* **在单节点内部：** 每颗 GPU 的 **token** 局部 batch size 需满足 $> \text{990e12} / \text{450e9} = 2200$。
* **在单个 SU 内或 Spine 层级（跨节点）：** 每颗 GPU 的 token batch size 需满足 $> \text{990e12} / \text{400e9} = 2475$。

这个门槛比 TPU 高了不少——在 TPU 上三轴全开时临界值仅为 850 tokens/芯片。举几个真实案例：LLaMA-3 在 16,000 颗 H100 上训练，如果只用数据并行，全局 batch size 至少需要达到 40M tokens（而他们实际使用的是 16M）。DeepSeek-V3 在 2048 颗 H800 上训练，由于 H800 的 NVLink 带宽被削减至 300 GB/s（而非 H100 的 450 GB/s），纯数据并行在单节点层面就需要 $\text{990e12} / \text{300e9} = 3300$ tokens/GPU，换算到 2048 卡约为 6.7M tokens（而他们实际早期使用 4M 左右，稳态另见后文）。

如果开启网络内归约（SHARP）并使用纯数据并行，理论上 AllReduce 带宽翻倍，上述两个阈值可以减半。但正如我们前文看到的，实测增益更接近 30%，勉强只够抵消实际系统难以跑满标称带宽的损耗。更何况，超大模型训练中极少能直接用纯数据并行，因此这项加成在实践中基本无关痛痒。

**MoE 模型：** 对于混合专家（MoE）模型，假设共有 $E$ 个专家、每个 token 激活 $k$ 个专家，此时计算与通信公式变为：

$$T_\text{math} = \frac{2 \cdot 2 \cdot 2 \cdot k \cdot BDF}{X \cdot C}$$

$$T_\text{comms} = \frac{2 \cdot 2 \cdot 2 \cdot EDF}{W_\text{collective}}$$

这使得保持算力受限所需的单卡 token batch size 暴涨了 $E / k$ 倍：

$$\frac{B}{X} > \frac{E}{k} \frac{C}{W_\text{collective}}$$

例如，对于开源的新 OpenAI OSS 模型（$k = 4$，$E = 128$），跨节点临界 batch size 会飙升至 `32 * 2475 = 79,200` tokens/GPU——这是一个高得近乎荒谬的数字。

**当 $X$ 很小时会发生什么？** 如果我们只做极小路数的跨节点数据并行（例如仅 2 节点数据并行），我们可以享受到 $(X - 1) / X$ 精确因子的红利：

$$T_\text{math} = \frac{2 \cdot 2 \cdot 2 \cdot BDF}{N * C}$$

$$T_\text{comms} = \frac{2 \cdot 2 \cdot 2 \cdot DF \cdot (X-1)}{X \cdot W_\text{collective}}$$

其中 $X$ 为节点数，$N = 8 \cdot X$ 为总 GPU 数。对于稠密模型，临界条件变为 $B / N > \alpha \cdot (X - 1) / X$——当 $X = 2$ 时即 $B / N > 1237$，直接减半！正因如此，你在实际超大集群配置中会频繁见到 2 路数据并行。

<p class="takeaway"><strong>核心要点：</strong>在理想通信重叠和算力利用率假设下，H100 或 B200 上运行数据并行或 ZeRO/FSDP 分片需要每 GPU 约 2500 tokens 的局部 batch size 才能进入算力受限区间。对于 MoE 模型，这一阈值会按总参数量与激活参数量之比 $E / k$ 成倍放大。而当数据并行路数很小时（如 2 路），临界 batch size 会明显下降。</p>

### 张量并行

张量并行（Tensor Parallelism，TP）需要在前向传播中对激活值执行一次 AllGather 和一次 ReduceScatter（反向亦然），并将它们与 MLP 的矩阵乘法计算重叠起来。也就是说，在前向传播中：

$$T_\text{math} = \frac{2\cdot 2 \cdot BDF}{Y \cdot C}$$

$$T_\text{comms} = \frac{2\cdot 2 \cdot BD}{W_\text{collective}}$$

要使计算能够盖住通信（$T_\text{math} > T_\text{comms}$），必须满足：

$$Y < \frac{F \cdot W_\text{collective}}{C}$$

在单节点内部，这给出 $Y < F / 2200$；跨越节点后，则收紧为 $Y < F / 2475$。对于像 LLaMA-3 这样 $F = 28000$ 的模型，理论上限大约是 11 路 TP（向下取整到节点规模就是 8 路，正好填满一个 8 卡节点）。与数据并行类似，如果我们恰好跨越 2 个节点（16 路 TP），由于跨节点有 $(2-1)/2$ 带来的额外 2 倍有效带宽红利，条件放宽为 $F > 2475 \cdot (Y - 8)$（注：由 2 节点精准因子与总卡数折算），理论上最多可支持到约 19 路模型并行，因此在工程上通常最多做到 16 路（2 节点）张量并行。

<p class="takeaway"><strong>核心要点：</strong>对于前馈隐藏维度为 $F$ 的模型，沿大小为 $Y$ 的轴做张量并行会在 $Y > F / 2475$ 时陷入通信受限，这在实践中通常把 TP 限制在单节点内部（8 路），最多扩展到 2 个节点（16 路）。</p>

### 专家并行

如前所述，混合专家（MoE）模型的总权重规模是激活参数的 $E / k$ 倍，这让数据并行变得异常艰难。为了缓解这一矛盾，我们可以沿专家维度切分权重，即 `W_in[E_Z, D, F]`。相应地，每个 MLP 模块需要引入两次 AllToAll 通信，将每个 token 的激活值路由发送给对应的专家（以及计算完成后发回原位）。

结合前文对跨节点稀疏 AllToAll 的分析，当专家并行轴 $Z$ 跨越多个节点时，执行 $\text{AllToAll}_{Z \to k}([B, D, k])$ 的通信量近似按 $(Z - 8)/Z \cdot \min(8 \cdot k / Z, 1)$ 缩放，因此纯专家并行（EP）的计算与通信耗时为：

$$T_\text{math} = \frac{4 \cdot B \cdot k \cdot D \cdot F}{Z \cdot C}$$

$$T_\text{comms} = \frac{4 \cdot B \cdot D \cdot (Z-8)}{W \cdot Z} \cdot \min\left(\frac{8 \cdot k}{Z}, 1\right)$$

令 $T_\text{math} > T_\text{comms}$ 并记 $\alpha = C / W$，我们会得到两种可行区间：要么 $k > Z / 8$ 且 $F > \alpha \cdot (Z - 8) / k$；要么 $Z \gg k$ 且 $F > 8 \cdot \alpha$。这清晰地勾勒出专家并行能够落地的两大工作域：一种是小规模专家并行（约 1–2 个节点）搭配较小的 $F$；另一种则是拥有足够大的 $F$（超过 $8\alpha$），此时 $Z$ 可以扩展到任意大（直至 $E$ 路全专家并行）！

这两种模式在工业界都真实存在：要么采用受限的跨节点小范围专家并行（例如 DeepSeek-V3，它的单专家 $F$ 很小，因此严格限制了每个 token 跨节点路由的范围），要么选用大 $F$ 的 MoE 架构，从而得以在大规模跨节点上将 EP 与 TP 并用。

<p class="takeaway"><strong>核心要点：</strong>若 $F < 8 * C / W_\text{node}$，专家并行通常只能跨越 1–2 个节点，通信代价与 TP 相近（略低）；而一旦 $F > 8 * C / W_\text{node}$，我们便可以以相对很低的通信开销实施大规模跨节点专家并行（最高可达 $E$ 路）。</p>

### 流水线并行

流水线并行（Pipeline Parallelism，PP）将模型的不同层切分到不同节点上，其通信开销极低——因为我们只需每隔若干层将一小批（Microbatch）激活值点对点传递给下一个阶段。历史上流水线并行一直饱受“流水线气泡（Pipeline Bubbles）”困扰，但随着新型零气泡流水线（Zero-Bubble Pipelining）调度算法的成熟，气泡通常已经可以被大幅消除。

流水线并行的总通信开销微乎其微：设有 $N_\text{MB}$ 个微批次（Microbatches）和 $N_\text{stages}$ 个流水线阶段，每一跳的通信时间为 $T_\text{comms per hop} = 2 \cdot B \cdot D / (W \cdot N_\text{MB})$，沿关键路径共有 $N_\text{MB} + N_\text{stages} - 2$ 跳，因此：

$$T_\text{total PP comms} = \frac{2BD}{W \cdot N_\text{MB}} \cdot (N_\text{MB} + N_\text{stages} - 2)$$

$$T_\text{per-layer comms} \approx 1.5 \cdot \frac{2BD}{W \cdot N_\text{layers}}$$

由于分母上除以了总层数 $N_\text{layers}$，这个开销比前述任何一种并行方式都要小几个数量级。换言之，单从通信量的角度看，流水线并行几乎是“免费的”。那为什么我们不干脆全都用流水线并行呢？主要有以下三个原因：

(1) **代码复杂度高：** 流水线并行不像其他并行方式那样能自然融入自动并行框架（如 XLA 的 GSPMD）。为了掩盖流水线气泡，它必须引入微批次（Microbatching），从根本上改变程序结构；而定制化的零气泡流水线调度更是把前向与反向传播交错编排得极其复杂，令这一问题雪上加霜。

(2) **流水线并行与数据并行 / FSDP 难以兼容：** 不轻易使用流水线并行的最大原因，或许是它与 FSDP 及数据并行格格不入。尤其是 ZeRO-3 权重分片在流水线下几乎行不通，因为它迫使你在**每一个**微批次上都重新 AllGather 权重，而单个微批次仅包含 $B / N_\text{microbatches}$ 个 token，根本不足以摊销权重 AllGather 的通信开销。此外，在反向传播阶段，*直到最后一个微批次流过某个阶段之后，我们才能对该阶段的梯度执行 AllReduce 或 ReduceScatter，这就留下了大段无法被计算掩盖的裸露通信时间。*

{% include figure.liquid path="assets/gpu/pipeline-bubble.png" class="img-fluid" caption="<b>图：</b>一个 2 阶段、2 微批次流水线调度示例。F 表示某阶段的前向传播，B 表示反向传播（耗时约为前向的 2 倍），G 表示数据并行的梯度 AllReduce——其耗时可能远长于单个微批次的计算时间。" %}

(3) **流水线气泡与阶段负载不均衡：** 从上面这个（较差的）朴素流水线调度图就能看出，稍有不慎就会产生大片气泡（即白白浪费的空闲算力）。上图中，第 2 阶段在步骤 0 闲置，第 1 阶段在步骤 2 到 3 期间闲置，第 2 阶段在最后一步再次闲置。虽然精心设计的调度可以显著缩减气泡，但多少仍会有残留。此外，激活值在阶段间传递位于关键路径上，还会引入额外的传输开销：

{% include figure.liquid path="assets/gpu/pipeline-transfer.png" class="img-fluid" caption="<b>图：</b>标出阶段间激活传输开销（红色块）的流水线示意图。传输延迟会使相邻阶段彼此错开，从而进一步放大流水线气泡开销。" %}

上述每个问题在工程上都有缓解方案，但实现起来都相当复杂且难以维护；即便如此，相较于其他并行策略，流水线并行依然是一项通信成本极低的利器。

**关于延迟的特别提醒：** 正如前文实测所揭示的，GPU 即使面对相当大的消息也往往难以跑满理论 AllReduce 带宽。这意味着即便理论上我们可以将专家并行的 AllToAll 扩展到很多节点，实践中实际带宽也可能连标称值的 50% 都跑不到。因此，在实际工程中我们依然会尽量把 TP 或 EP 控制在尽量少的节点范围内，以压低延迟与小包开销。

### 真实集群案例

**DeepSeek 是怎么做的？** 作为参考，[DeepSeek-V3](https://arxiv.org/abs/2412.19437) 在 2048 颗 H800 GPU 上训练，采用了如下并行配置：

* 64 路专家并行（EP），跨越 8 个节点
* 16 路流水线并行（PP）
* 2 路 ZeRO-1 数据并行（DP）

他们的稳态全局 batch size 为 `4096 * 15360 = 62,914,560` tokens，折合每 GPU 约 30k tokens。你可以看到这本身已经非常庞大，但他们的模型也极其稀疏（$k = 8$，$E = 256$），因此天然需要极大的 batch size。同时请注意，64 路 EP 叠加 16 路 PP 构成了总计 1024 路的模型并行，这意味着最外层的 2 路数据并行 AllReduce 发生在 Spine 层级（跨越了大量节点从而获得成倍汇总带宽），而且由于仅仅是 2 路，还能额外拿到 $2 / (2 - 1) = 2$ 倍的有效带宽红利！这极大地压缩了流水线末尾数据并行 AllReduce 的时间，使其能够顺利与最后几个流水线阶段重叠。

**LLaMA-3 是怎么做的？** LLaMA-3（405B）在 16k 颗 H100 GPU 上以 16M tokens 的全局 batch size 训练，折合每 GPU 约 1k tokens。他们采用了：

* 节点内 8 路张量并行（TP）
* 16 路流水线并行（PP）
* 128 路 ZeRO-1 数据并行（DP）

由于这是一个稠密模型，整体并行分析相对直观得多。其中 16 路 PP 让模型并行跨越了 16 个节点，从而将数据并行 AllReduce 的通信开销降低了 16 倍，成功把临界 batch size 压到了每卡 1k tokens 以下。

### GPU 上 LLM 扩展要点速览

让我们退后一步，把目前为止学到的核心结论浓缩成一份实战速查清单：

* **数据并行或 FSDP（ZeRO-1/3）需要每 GPU 约 2500 tokens 的局部 batch size** 才能保持算力受限；虽然理论上“网络内归约 + 纯 DP”可以略微降低该门槛，但在实践中意义不大。
* **张量并行在 8 路以内通常可以保持算力受限**，但超出这一规模后往往缺乏足够带宽，很快就会撞上通信墙。这基本把 TP 框定在单个 NVLink 域内（即普通 8 卡节点内，或者使用支持高达 72 颗 GPU 的 GB200 NVL72）。
* **任何跨越多个节点的模型并行轴都能成比例削减 FSDP/DP 的通信开销**，因此我们常常组合使用 PP + EP + TP 来让模型并行跨越尽可能多的节点，从而为外层数据并行“减负”。
* **如果你能驾驭零气泡流水线的代码复杂度，并且 batch size 足够大以避免末尾的数据并行瓶颈，那么流水线并行效果极佳。** 流水线并行通常会让 ZeRO-3 不可行（因为每个微批次都要重新 AllGather 权重），但你可以改用 ZeRO-1。

**从宏观视角看，这为我们总结出了一套在 GPU 集群上切分大模型的通用配方：**

* 对于相对较小的稠密模型，只要 batch size 够大，激进的 FSDP 就能表现得非常好，必要时辅以少量流水线并行或节点内张量并行即可。
* 对于超大规模稠密模型，“1–2 节点 TP + 多节点 PP + 纯 DP / ZeRO-1”的组合往往行之有效。
* 对于 MoE 模型，上述原则同样适用，但我们可以引入专家并行（EP），且通常优先于 TP。如果 $F > 8 * C / W_\text{node}$，我们可以大胆实施大规模跨节点 EP；否则通常只能把 EP 控制在约 2 个节点以内。

### 测验 5：LLM 屋顶线分析

**问题 1 [B200 屋顶线]：** 一套标准的 B200 DGX SuperPod（**不是 GB200 NVL72**）在节点内拥有 2 倍于 H100 的带宽（900 GB/s 出向），但在跨节点的横向扩展网络中带宽保持不变（仍为每节点 400 GB/s）（[来源](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-b200/latest/network-fabrics.html)）。B200 的峰值算力见前文表格。这会如何改变模型并行与数据并行的屋顶线？

{% details 点击查看解答 %}

**解答：** B200 的 bfloat16 峰值算力从 990 TFLOPs/s 跃升至 2250 TFLOPs/s，增幅达 2.25 倍。在节点内部，由于带宽也翻了 2 倍，因此节点内屋顶线大致维持不变：例如对于 TP，临界比值微升至 `2250e12 / 900e9 = 2500`，即上限为 $Y < F / 2500$，仅略微收紧（而且只要单节点还是 8 卡，节点内依然够用）。

但一旦跨出节点，由于跨节点带宽原地踏步，想保持算力受限反而变得**更难**了！例如对于跨节点数据并行，临界局部 batch size 会暴涨至 `2250e12 / 400e9 = 5625` tokens/GPU，因为芯片算力大幅增长，出口带宽却没有跟上。

而采用 72 卡大节点的 GB200 SuperPod 正是通过成倍扩充节点出向带宽扭转了这一局面（[来源](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/network-fabrics.html#compute-fabric-576)）。

{% enddetails %}

**问题 2 [如何切分 LLaMA-3 70B]：** 考虑以 bfloat16 权重配合 fp32 Adam 优化器状态训练 LLaMA-3 70B 模型。

1. 仅仅为了把模型权重和优化器状态装进显存，至少需要多少颗 H100？
2. 假设我们要在 4096 颗 H100 上训练 15T tokens，且实现了 45% 的 MFU（Model FLOPs Utilization，模型算力利用率）。完整训练需要多长时间？
3. LLaMA-3 70B 的前馈层维度 `F = 28,672`，训练 batch size 约为 4M tokens。在不陷入通信受限的前提下，我们最多能做多少路模型（张量）并行？配合纯数据并行，我们能在 4k 颗芯片上保持算力受限地训练吗？换成 ZeRO-3 呢？如果再引入 8 路流水线并行呢？*提示：请同时检查通信开销与单卡显存容量。*

{% details 点击查看解答 %}

**解答：**

1. 权重每参数占 2 字节（bf16），Adam 优化器状态（按一阶动量 + 二阶动量，若再算上 fp32 主权重另需 +4 字节，此处按原文口径仅计 2+8=10 字节）占 8 字节，合计至少需要 700 GB 显存。每颗 H100 拥有 80 GB 显存（HBM/DRAM），因此至少需要 9 颗 GPU，向上取整至少需要 2 个 8×H100 节点。当然这还没留空间给梯度和激活检查点，而且训练起来会慢到天荒地老，但这是一个硬性显存下界。
2. 训练总计算量为 `6 * 70e9 * 15e12 = 6.3e24 bf16 FLOPs`。每颗 H100 峰值算力为 `990e12` FLOPs/s，4096 颗卡在 45% MFU 下的有效吞吐为 `4096 * 990e12 * 0.45 ≈ 1.8e18 FLOPs/s`。因此总训练时间约为 `6.3e24 / 1.8e18 = 3.5e6` 秒，约合 **40 天**。
3. 在节点内部带宽为 450 GB/s，按精确的 $7/8$ 系数折算临界值为 `990e12 / 514e9` 或约 `1995`（原文取 `F / 1995 = 28672 / 1995 = 14.372`）。由于不到 16 路（无法完整支撑 2 节点而不触碰跨节点瓶颈），现实中我们最多做到 **8 路模型并行（节点内 TP）**。
   1. **8 路 TP + 512 路纯 DP：** 首先检查显存！模型权重和优化器仅被切分了 8 份，因此每卡需要存放 `700 GB / 8 = 87.5 GB`，直接超出了单卡 80 GB 显存上限，装不下——所以**不行**！
   2. **8 路 TP + 512 路 ZeRO-3：** 激进切分了所有权重和优化器状态，显存完全没问题。但此时每颗 GPU 的局部 batch size 仅为 `4e6 / 4096 = 976` tokens。这已经远低于纯 DP 的跨节点临界值（2475），而且 ZeRO-3 还必须在正向和反向搬运权重（开销更高），因此会严重通信受限——所以**也不行**。
   3. **8 路 TP + 8 路 PP + 64 路 DP/FSDP：** 引入 8 路流水线并行后，每个模型并行副本横跨了 8 个节点。如前文所述，这让 Leaf 层的跨节点 AllGather / AllReduce 有效带宽放大了 8 倍，从 400 GB/s 跃升至 `8 * 400 GB/s = 3200 GB/s`！对应的临界单卡 batch size 骤降至 `990e12 / 3200e9 = 309` tokens，远低于我们的 976 tokens——因此**完全可行**！剩下的就是把流水线并行高效地工程落地了。

{% enddetails %}

**问题 3 [Megatron-LM 超参数核算]：** 观察下面这张来自 [Megatron-LM 代码库](https://github.com/NVIDIA/Megatron-LM) 的图表，其中展示了他们引以为傲的高 MFU 指标。

{% include figure.liquid path="assets/gpu/megatron-hparams.png" class="img-fluid" %}

注意所有配置中的序列长度均为 4096。对于其中的 16B、70B 和 314B 模型，每颗 GPU 的 token batch size 分别是多少？假设数据并行位于最外层轴且使用 bfloat16 精度归约，判断每个配置在理论上处于算力受限还是通信受限状态，并思考是否存在更优的配置方案？

{% details 点击查看解答 %}

**解答：** 先算出各个配置下每颗 GPU 的局部 token batch size：

* **16B：** `192 * 4096 / 192 = 4096` tokens / GPU
* **70B：** `384 * 4096 / 768 = 2048` tokens / GPU
* **314B：** `1536 * 4096 / 3072 = 2048` tokens / GPU

你会发现，除了 16B 之外，其余两者都稳稳落在 2k tokens/GPU 附近——恰好紧挨着我们前文算出的 FSDP 临界阈值。基于跨节点归约，我们之前算出无额外模型并行跨节点加速时的阈值是约 2,475 tokens/GPU。但对于 70B 和 314B 模型，它们分别配置了 16 路和 64 路的模型并行（PP + TP），跨越了 2 个和 8 个节点，因此在外层归约上分别获得了 2 倍和 8 倍的有效吞吐提升！这意味着它们的真实算力受限门槛其实分别降到了大约 **1k** 和 **300** tokens/step——也就是说，这三个配置在理论上全都稳居算力受限区间。

{% enddetails %}

## 致谢与延伸阅读

本章的撰写离不开众多深谙 GPU 底层细节的专家的倾囊相助，包括：

* **Adam Paszke**，他耐心讲解了在 GPU 上编写高性能 kernel 的现实挑战。
* **Swapnil Patil**，他最先为我们系统梳理了 GPU 集群网络互联的工作原理。
* **Stas Bekman**，他犀利地指出 GPU 在真实世界中的实测表现往往与纸面宣称规格大相径庭。
* **Reiner Pope**，他帮助理清了 GPU 与 TPU 在硬件架构层面的深层对比。
* **Frédéric Bastien**，他对芯片级微架构部分给出了极为详尽的审校反馈。
* **Nouamane Tazi**，他在 GPU 上训练超大 LLM 的丰富实战经验大幅提升了屋顶线分析章节的质量。
* **Sanford Miller**，他帮助我理解了大规模 GPU 集群的组网方式，以及 NVIDIA 官方参考规格与实际生产部署之间的异同。

关于 GPU 架构与扩展的优秀资料浩如烟海，以下是我个人最推荐的精选清单：

* [SemiAnalysis：NVIDIA Tensor Core 演进史](https://semianalysis.com/2025/06/23/nvidia-tensor-core-evolution-from-volta-to-blackwell/)：一篇精彩绝伦的文章，详述 GPU 如何一步步从游戏图形引擎蜕变为 AI 专用加速器。
* [SemiAnalysis：Blackwell 性能与 TCO 深度分析](https://semianalysis.com/2024/04/10/nvidia-blackwell-perf-tco-analysis/)：了解新一代 NVIDIA GPU 架构与经济学逻辑的必读佳作。
* [H100 DGX SuperPod 参考架构手册](https://docs.nvidia.com/dgx-superpod-reference-architecture-dgx-h100.pdf)：读起来略显枯燥，但对理解大规模 GPU 集群如何组网极为有用；[这里](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/network-fabrics.html#compute-fabric-576)是对应的 GB200 系统网络架构文档。
* [Hot Chips 演讲：NVLink Switch 深度解析](https://hc34.hotchips.org/assets/program/conference/day2/Network%20and%20Switches/NVSwitch%20HotChips%202022%20r5.pdf)：非常有趣的演讲材料，深入介绍 NVLink、NCCL 集合通信，特别是 SHARP 网络内归约。
* [DeepSeek-V3 技术报告](https://arxiv.org/pdf/2412.19437)：一份极佳的超大规模半开源 LLM 训练技术报告，详述了团队如何敲定其集群切分与并行策略。
* [如何优化 CUDA 矩阵乘法（How to Optimize a CUDA Matmul）](https://siboehm.com/articles/22/CUDA-MMM)：一篇口碑极佳的博客，手把手讲解如何用 CUDA 写出高效矩阵乘法，重点关注 GPU 上的缓存局部性与访存合并。
* [HuggingFace Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)：一份面向 GPU 的大模型并行训练指南，也在很大程度上启发了本章的写作。
* [Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html)：一篇更偏 GPU 与 PyTorch 视角、从第一性原理出发的 LLM 屋顶线与性能工程经典教程。
* [Cornell 大学：理解 GPU 架构教程](https://cvw.cac.cornell.edu/gpu-architecture)：与本书风格相近的指南，更侧重于细致对比 GPU 与 CPU 的内部微架构差异。

## 附录 A：GB200 会带来哪些变化？ {#appendix-a-how-does-this-change-with-gb200}

Blackwell 架构引入了一系列重磅网络革新，包括将总 NVLink 带宽直接翻倍（达到 900 GB/s）的 NVLink 5。独立的 B200 节点仍延续与 H100 相同的 8 卡规模，但将 B200 GPU 与 Grace CPU 深度整合的 GB200 系统，则带来了规模大得多的 NVLink 域（NVL72 单域包含 72 颗 GPU，理论上甚至可扩展至 576 颗）。这种超大规模 NVLink 域也同步成倍放大了单个节点的出向带宽，从而显著压低了跨节点集合通信的代价。

{% include figure.liquid path="assets/gpu/b200-node.png" class="img-small" caption="<b>图：</b>GB200 NVL72 机柜单元结构示意图，内部由 18 颗 NVSwitch 交换机与 72 颗 GPU 组成全互联 NVLink 域。" %}

在单个节点内部，带宽翻倍（从 450 GB/s 升至 900 GB/s）本身对稠密屋顶线影响不大，因为每颗 GPU 的峰值 FLOPs/s 也同步翻了倍。不过，由于 NVLink 域扩大到 72 卡且带宽极高，大范围专家并行（EP）在域内变得轻松得多。

一旦跨越节点，变化就更加剧烈了。下图引自 NVIDIA 官方[GB200 SuperPod 网络文档](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/network-fabrics.html#compute-fabric-576)：

{% include figure.liquid path="assets/gpu/gb200-superpod.png" class="img-fluid" caption="<b>图：</b>包含 576 颗 GPU 的 GB200 DGX SuperPod 拓扑示意图。" %}

如你所见，单个节点（一个 NVL72 机柜）的出向带宽跃升至 `4 * 18 * 400 / 8 = 3.6 TB/s`，远超 H100 节点的 400 GB/s（提升 9 倍）。即便扣除单芯片算力翻倍的因素，跨节点屋顶线依然改善了大约 **4 倍**！此时我们甚至反过来要开始留意：瓶颈究竟在节点内部（900 GB/s），还是在跨节点横向扩展网络上了。

**Grace Hopper / Grace Blackwell：** NVIDIA 还推出了将若干颗 GPU 与自研 Grace CPU 紧密配对的 GH200 和 GB200 系统。例如，一块 GH200 包含 1 颗 H200 与 1 颗 Grace CPU，而一块 GB200 包含 2 颗 B200 与 1 颗 Grace CPU。这类系统的一大优势是 CPU 与 GPU 之间通过全带宽 NVLink 芯片间互联（称为 **NVLink-C2C**）直连，从而拥有极高的 CPU-GPU 带宽，非常适合将模型参数或优化器状态卸载（Offload）到宿主机大内存（Host RAM）中。换句话说，对于任意一颗 GPU 而言，访问宿主机内存的带宽几乎等同于访问另一颗 GPU 的 HBM。

## 附录 B：更多网络互联细节

下图展示了单颗 NVLink 4 交换机（NVSwitch Gen3）的底层结构：它共有 64 个 NVLink 4 端口（每个端口使用 2 条物理通道），核心是一个负责跨通道无阻塞交换的大型交叉开关（Crossbar）。相比之下，TPU 在 Pod 级互联中采用的是配备微镜、可动态重构拓扑的光学电路交换机（OCS）。

{% include figure.liquid path="assets/gpu/nvlink4.png" class="img-fluid" caption="<b>图：</b>单颗 NVLink 4 交换机的底层微架构视图。" %}

在网络拓扑的每一个层级，瓶颈都可能来自可用链路带宽或交换机总吞吐容量，我们逐层核对 H100 SuperPod：

* **Node（节点）层：** 节点内有 `4 * 1.6 TB/s = 6.4 TB/s` 的 NVSwitch 交换容量，但 8 颗 GPU 每颗只能向交换机出向发送 450 GB/s，因此节点内实际峰值全双工带宽为 `450e9 * 8 = 3.6 TB/s`。
* **SU / Leaf（叶）层：** 每个 SU 内有 8 台 Leaf 交换机，通过每节点各 1 条 400 Gbps InfiniBand 链路将 32 个节点全互联起来。节点侧上行总带宽为 `8 * 32 * 400 / 8 = 12.8 TB/s`，而 8 台 Leaf 交换机的下行半区总容量同样为 `8 * 1.6 TB/s = 12.8 TB/s`，两者严丝合缝。
* **Spine（脊）层：** 顶层有 16 台 Spine 交换机，通过每对 2 条 400 Gbps 链路连接到全部 32 台 Leaf 交换机，链路总带宽为 `32 * 16 * 400 * 2 / 8 = 51.2 TB/s`。与 Leaf 交换机不同，Spine 交换机的全部 64 个端口均朝下连接，因此每台交换机可转发 `64 * 400 / 8 = 3.2 TB/s` 流量，16 台合计 `16 * 3.2 TB/s = 51.2 TB/s`，再次精准匹配。

折算到单颗 GPU，这意味着在节点内拥有 450 GB/s 的 GPU 间带宽，而在 SU 和 Spine 跨节点层级则拥有每 GPU 50 GB/s 的带宽。

**GPU 实测 AllReduce 带宽：**

{% include figure.liquid path="assets/gpu/gpu-all-reduce-bw.png" class="img-fluid" caption="<b>图：</b>8×H100 节点内（关闭 SHARP）的 AllReduce 实测带宽曲线。" %}

作为对比，TPU v5p（单轴）的 AllReduce 实测带宽如下：

{% include figure.liquid path="assets/gpu/tpu-all-reduce-bw.png" class="img-fluid" caption="<b>图：</b>TPU v5p 4×4×4 集群沿单条轴执行 AllReduce 的实测带宽曲线。" %}

下面同样附上 GPU 与 TPU 的 AllGather 实测带宽对比：

{% include figure.liquid path="assets/gpu/gpu-all-gather-bw.png" class="img-fluid" caption="<b>图：</b>8×H100 节点内的 AllGather 实测带宽曲线。" %}

{% include figure.liquid path="assets/gpu/tpu-all-gather-bw.png" class="img-fluid" caption="<b>图：</b>TPU v5e 8×16 集群沿单条轴执行 AllGather 的实测带宽曲线。" %}

**关于 AllToAll 代价公式的补充说明：**

下图将稀疏/不规则 AllToAll 的近似公式 $\min(K / Z) * (Z - 1) / Z$ 与精确期望公式 $(1 - ((Z - 1) / Z) ** K) * (Z - 1) / Z$ 进行了对比。可以看到，除了 $Z$ 非常小的情况外，两者高度吻合。

{% include figure.liquid path="assets/gpu/all-to-all-approx.png" class="img-fluid" caption="<b>图：</b>随着分片数 $Z$ 增加，不规则（Ragged）AllToAll 通信开销近似公式与精确值的对比曲线。" %}
