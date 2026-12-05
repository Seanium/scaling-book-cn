---
title: "如何理解 GPU（How to Think About GPUs）"
---

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">① 芯片微架构：百级 SM 与 SIMT</div>
    <p>H100/B200 将算力拆分为 132–148 个独立 SM（四子分区），通过硬件 Warp 调度隐藏延迟，以更高通用性换取更复杂的缓存与性能推演。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">② 分层互联：NVLink 域 + IB 胖树</div>
    <p>节点内由 NVSwitch 提供 450–900 GB/s 全互联带宽；跨节点经 InfiniBand Fat-Tree 构成满对分网络，层级边界形成显著带宽落差。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">③ 集合通信：Ring、SHARP 与悬崖</div>
    <p>跨节点 AG/RS 受限于节点出向带宽（400 GB/s），SHARP 实测仅提速 ~30%，而跨节点 AllToAll 会因无法分层聚合遭遇 >4× 性能骤降。</p>
  </div>
  <div class="guide-card accent-blue">
    <div class="guide-card-title">④ LLM 屋顶线：多维并行组合</div>
    <p>H100 跨节点 DP 临界 batch size 达 2475 tokens/GPU；工业界通过 TP+PP+EP 跨节点模型并行放大外层有效带宽，并在 GB200 NVL72 上重塑瓶颈。</p>
  </div>
</div>

> **阅读前置**：本章建立在[第 2 部分：理解 TPU 架构](../tpus/)与[第 5 部分：训练并行化策略](../training/)的基础上，聚焦现代 NVIDIA 数据中心 GPU（V100 / A100 / H100 / H200 / B200 / GB200 NVL72）的硬件微架构、集群网络拓扑、集合通信代数与 LLM 并行屋顶线。

---

## <span class="step-badge">01</span> 芯片微架构：GPU 如何运转？

从系统抽象来看，现代 AI GPU（如 H100、B200）是由上百个专精于矩阵乘法的独立计算单元——**流式多处理器（Streaming Multiprocessor，SM）**——共享一块高带宽主显存（**HBM**）构成的大规模并行计算阵列：

{% include figure.liquid path="assets/gpu/gpu-diagram.png" class="img-fluid" link="true" caption="<b>图：</b>H100 或 B200 GPU 的抽象布局示意图。H100 拥有 132 个 SM，而 B200 拥有 148 个 SM。这里较广义地使用\"Warp 调度器（Warp Scheduler）\"同时指代一组 32 个 CUDA SIMD 核心<i>以及</i>向它们派发指令的调度器。注意其顶层结构与 TPU 的高度同构性。" %}

与 TPU 最多仅包含 2 个大型 TensorCore 不同，现代 GPU 将硅片拆分为超过 100 个细粒度 SM（H100 为 132 个，B200 为 148 个）。每个 SM 内部包含专用矩阵乘法单元（同样称为 **Tensor Core**<d-footnote>术语区分：GPU 的 Tensor Core 是 SM 子分区内部执行矩阵乘法的底层电路单元（对应 TPU 的 MXU）；而 TPU 的 TensorCore 则是包含 MXU、VPU 与 VMEM 在内的顶层计算核心（对应 GPU 的 SM）。</d-footnote>）、向量算术与调度单元（**Warp Scheduler + CUDA Cores**<d-footnote>严格来说，Warp Scheduler 是向一组 32 个 CUDA Core 派发指令的控制单元，本章广义地用它统称调度器及其所控制的整组向量 ALU。</d-footnote>）以及高速片上缓存（**SMEM**）。单个 SM 的峰值算力远小于一颗 TPU TensorCore，但每个 SM 几乎完全独立，使单卡能够同时执行上百个互不相关的 kernel。<d-footnote>尽管各 SM 在逻辑控制流上相互独立，但由于所有 SM 共享有限容量的 L2 缓存，在追求峰值带宽与命中率时，各 SM 仍需保持访存局部性的协同。</d-footnote>

### SM 内部结构：四象限子分区（Subpartitions）

{% include figure.liquid path="assets/gpu/blackwell-sm.png" class="img-small" link="true" caption="<b>图：</b>H100 SM 内部结构示意图（<a href='https://wccftech.com/nvidia-hopper-gh100-gpu-official-5nm-process-worlds-fastest-hpc-chip-80-billion-transistors-hbm3-memory/'>来源</a>），由 4 个完全相同的<i>子分区（Subpartition）</i>组成，各自配备 1 个 Tensor Core、1 个 Warp 调度器、寄存器堆（Register File）及多精度 CUDA Core。底部的\"L1 Data Cache\"即容量为 256 kB 的 SMEM 单元。B200 结构类似，但额外新增 256 kB Tensor Memory（TMEM）为巨型 Tensor Core 供数。" %}

每个 SM 被对称划分为 **4 个子分区（SM Subpartitions）**，每个子分区配备 `16,384` 个 32 位寄存器、1 个 Tensor Core 和 1 个 32 宽向量执行单元：

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>CUDA Cores（SIMT 向量 ALU）</h4>
    <ul>
      <li>每个子分区包含 <strong>32 个 fp32 CUDA Core</strong>（外加数量较少的 int32 / fp64 核心），对应 TPU 的 VPU，负责 ReLU、LayerNorm、逐元素运算与向量归约。</li>
      <li>每个 ALU 每周期执行 1 条算术指令（如 <code>f32.add</code>）；若执行 <strong>FMA（融合乘加）</strong> 指令，单周期计为 2 FLOPs，官方规格通常按 FMA 翻倍标称。<d-footnote>在 Tensor Core 诞生前，CUDA Core 是 GPU 图形光栅化与着色器（Shader）的主力；在消费级显卡上，它们仍负责核心渲染，Tensor Core 则承担 DLSS 超分辨率推理。</d-footnote></li>
      <li>H100 全卡 fp32 向量峰值（含 FMA）仅 <strong>66 TFLOPs/s</strong>，远低于 Tensor Core。</li>
    </ul>
  </div>
  <div markdown=1 class="compare-card">
    <h4>Tensor Core（专用矩阵乘法引擎）</h4>
    <ul>
      <li>贡献绝大部分 FLOPs/s：H100 上 bf16 算力高达 <strong>990 TFLOPs/s</strong>（约 CUDA Core 非 FMA 算力的 30×），fp8 进一步翻倍至 <strong>1980 TFLOPs/s</strong>。</li>
      <li>自 Volta 起持续扩容（<a href="https://semianalysis.com/2025/06/23/nvidia-tensor-core-evolution-from-volta-to-blackwell/">演进综述</a>）：从 Ampere 单 Warp 供数 → Hopper 整 SM（Warpgroup）供数 → Blackwell 双 SM 协同供数。<d-footnote>Blackwell 单条矩阵乘法指令的操作数与累加器规模已超出寄存器堆与 SMEM 的承载上限，因此架构层面专门引入了每 SM 256 kB 的 <strong>TMEM（Tensor Memory）</strong>。</d-footnote></li>
    </ul>
  </div>
</div>

<div markdown=1 class="formula-card">
<p class="box-label">逐步推导 · 单颗 Tensor Core 每周期矩阵算力</p>

将整颗芯片的 bf16 峰值算力按 `SM 数量 × 每 SM 4 个子分区 × 主频` 均摊，即可反推出单个 Tensor Core 每时钟周期的 FLOPs 吞吐<d-footnote>NVIDIA 未公开 Tensor Core 的底层电路微架构细节，此处基于公开频率与总算力做量级核算；相关数值在 <a href='https://forums.developer.nvidia.com/t/how-to-calculate-the-tensor-core-fp16-performance-of-h100/244727'>NVIDIA 开发者论坛</a>中得到印证。</d-footnote>：

$$\text{H100:}\quad \frac{990 \times 10^{12}\ \text{FLOPs/s}}{132\ \text{SM} \times 4\ \text{TC/SM} \times 1.76 \times 10^9\ \text{Hz}} \approx 1065 \approx 1024\ \text{FLOPs/TC/cycle} = 2 \times 8 \times 8 \times 8$$

$$\text{B200:}\quad \frac{2250 \times 10^{12}\ \text{FLOPs/s}}{148\ \text{SM} \times 4\ \text{TC/SM} \times 1.86 \times 10^9\ \text{Hz}} \approx 2044 \approx 2048\ \text{FLOPs/TC/cycle}$$

代际演进呈现严整的倍增规律：**V100 = 256 → A100 = 512 → H100 = 1024 → B200 ≈ 2048 FLOPs/TC/cycle**（H100 单个 TC 每周期大致等价于一次 $8 \times 8 \times 8$ bf16 矩阵乘）。

</div>

### SIMT 执行模型与硬件 Warp 调度

GPU 的 CUDA Core（自 Volta 起）采用 **SIMT（Single Instruction Multiple Threads，单指令多线程）** 而非 TPU 的纯 SIMD 模型：

* **独立指令指针与分支发散（Warp Divergence）**：同一 Warp（32 线程）内的所有物理 CUDA Core 在同一周期仍必须执行相同指令，但每个线程拥有独立的程序计数器与状态，可独立编址访问单个标量浮点数（TPU VPU 仅能操作连续向量块）。一旦同 Warp 内线程进入不同 `if/else` 分支，硬件会**串行执行两条路径并屏蔽非活跃通道**，造成隐性吞吐折损。
* **多 Warp 硬件上下文切换**：单个 SM 最多可同时驻留（Resident）**64 个 Warp**，每个 Warp 调度器每周期从中择一发射。当某个 Warp 因 HBM 访存而停顿时，调度器在零开销下切换至其他就绪 Warp，以高并发延迟隐藏（Latency Hiding）替代 TPU 依赖编译器的静态软件流水线。

{% include figure.liquid path="assets/gpu/warp-divergence.png" class="img-fluid" caption="<b>图：</b>同一 Warp 内发生分支发散（Warp Divergence）的执行时序示意图（<a href='https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf'>来源</a>）。空白槽位对应被掩码屏蔽、处于停顿（Stall）状态的物理 CUDA Core。" %}

### 显存与片上存储层级（Memory Hierarchy）

GPU 构建了四级存储体系（Blackwell 增至五级），按容量递增、带宽递减排列：

1. **寄存器堆（Register File）**：H100/B200 每个子分区含 `16,384` 个 32 位寄存器，故单 SM 寄存器总容量为：

   $$4\ \text{subpartitions} \times 16384\ \text{regs} \times 4\ \text{bytes} = 256\ \text{KiB/SM}$$

   单线程上限为 256 个寄存器；若每个线程均用满 256 个寄存器，则单 SM 最大驻留 Warp 数将从 64 骤降至：

   $$\frac{256 \times 1024\ \text{bytes}}{4\ \text{bytes/reg} \times 256\ \text{regs/thread} \times 32\ \text{threads/warp}} = 8\ \text{warps/SM}$$

2. **SMEM（L1 Cache / Shared Memory）与 TMEM**：每个 SM 拥有 256 kB 私有片上 SRAM（可由程序员显式配置为 Shared Memory 或由硬件管理为 L1 缓存），存放激活分块与 Tensor Core 输入。Blackwell 另为每个 SM 增配 256 kB 专供 Tensor Core 的 **TMEM**。
3. **L2 Cache**：所有 SM 共享一块约 50 MB（B200 为 126 MB）的 L2 缓存<d-footnote>物理实现上，H100 的 L2 被切分为两个 25 MB 半区，各直接服务一半 SM，两半区之间通过较低带宽的片上交叉总线互联。</d-footnote>。[实测表明](https://chipsandcheese.com/p/nvidias-h100-funny-l2-and-tons-of-bandwidth) H100 L2 单向带宽约 **5.5 TB/s**（全双工有效带宽接近 HBM 的 3×），但既远慢于 TPU VMEM（~40 TB/s），又**无法由程序员显式编址控制**，导致性能高度敏感于不可见的缓存驱逐与跨 SM 访存冲突（“超距作用”）。
4. **HBM（高带宽主显存，亦称 GMEM）**：存放权重、梯度、优化器状态与激活值。容量从 V100 的 32 GB 增长至 B200 的 192 GB；带宽从 H100 的 3.35 TB/s 跃升至 B200 规格书标称的 8.0 TB/s（部分口径最高 9 TB/s）。

### GPU 规格参数汇总

下表汇总历代 NVIDIA 数据中心 GPU 的核心配置（同代 SXM 与 PCIe 变体在 SM 数、主频和算力上略有差异；未列入未大规模量产的 B100<d-footnote>B100 仅短暂出货，据报道因热设计与功耗约束导致难以在不降频节流（Throttling）的情况下稳定触达标称峰值算力。</d-footnote>）：

|  GPU  | 架构代次 |   时钟频率（基础/加速）   | SM 数量/芯片 | SMEM 容量/SM | L2 缓存容量/芯片 | HBM 容量/芯片 |
| :---: | :--------: | :-------------: | :------: | :--------------: | :--------------: | :---------------: |
| V100  |   Volta    | 1.25GHz/1.38GHz |    80    |       96kB       |       6MB        |       32GB        |
| A100  |   Ampere   | 1.10GHz/1.41GHz |   108    |      192kB       |       40MB       |       80GB        |
| H100  |   Hopper   | 1.59GHz/1.98GHz |   132    |      256kB       |       50MB       |       80GB        |
| H200  |   Hopper   | 1.59GHz/1.98GHz |   132    |      256kB       |       50MB       |       141GB       |
| B200  | Blackwell  |        ?        |   148    |      256kB       |      126MB       |       192GB       |

> **片上 SRAM 补充**：上述各代 GPU 每 SM 均配置 **256 kB 寄存器堆**；Blackwell（B200）另为每 SM 新增 **256 kB TMEM**。

|  GPU  | 架构代次 | HBM 带宽/芯片 (B/s) | FLOPs/s/芯片 (bf16/fp16) | FLOPs/s/芯片 (fp8/int8) | FLOPs/s/芯片 (fp4) |
| :---: | :--------: | :---------: | :----------------------: | :---------------------: | :----------------: |
| V100  |   Volta    |   9.0e11    |            —             |            —            |         —          |
| A100  |   Ampere   |   2.0e12    |          3.1e14          |         6.2e14          |         —          |
| H100  |   Hopper   |   3.4e12    |          9.9e14          |         2.0e15          |         —          |
| H200  |   Hopper   |   4.8e12    |          9.9e14          |         2.0e15          |         —          |
| B200  | Blackwell  |   8.0e12    |          2.3e15          |         4.5e15          |       9.0e15       |

### 芯片层面的 GPU 与 TPU 对比

GPU 源于三维图形光栅化与通用着色器执行<d-footnote>图形渲染需要将数百万个三维三角形投影、光栅化为屏幕像素并混合多层半透明着色，要求硬件并发运行多种异构着色器且无单一绝对主导算子。这种通用基因至今仍深刻塑造着数据中心 GPU 的微架构。</d-footnote>，自 2010 年代起逐步向专用矩阵引擎收敛，但在架构粒度与控制哲学上仍与 TPU 存在本质分歧：

|              GPU              |     TPU     |              架构功能等价映射              |
| :---------------------------: | :---------: | :-----------------------------------: |
| Streaming Multiprocessor (SM) | Tensor Core | 包含矩阵/向量计算与局部存储的顶层核心“细胞” |
|        Warp Scheduler         |     VPU     |      SIMD / SIMT 向量算术与调度单元      |
|           CUDA Core           |   VPU ALU   |               单通道向量算术逻辑单元（ALU）                |
|        SMEM (L1 Cache)        |    VMEM     |       高速片上暂存内存 / 软件可控缓存       |
|          Tensor Core          |     MXU     |      专用高吞吐矩阵乘法引擎       |
|        HBM (又称 GMEM)         |     HBM     |  高带宽大容量片外主显存  |

将 **NVIDIA H100** 与 **Google TPU v5p** 置于同一标尺下逐项对比，模块化粒度的悬殊一目了然：

|              GPU 组件              |           TPU 组件            | H100 数量/容量 | TPU v5p 数量/容量 |
| :---------------------------: | :----------------------: | :----: | :-------: |
| SM（流式多处理器） |       Tensor Core        |  132   |     2     |
|        Warp 调度器         |        VPU 槽位（slots）         |  528   |     8     |
|        SMEM（L1 缓存）        |           VMEM           |  32MB  |   128MB   |
|           寄存器（Registers）           | 向量寄存器（VRegs） |  32MB  |   256kB   |
|          Tensor Core          |           MXU            |  528   |     8     |

<div class="interactive-widget" data-widget="gpu-vs-tpu"></div>

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>GPU：细粒度、强单卡、运行时动态调度</h4>
    <ul>
      <li><strong>高灵活性</strong>：528 个独立 32 宽向量单元与 132 个 SM，可直接并发发射数十个异构 kernel，对新算子与非规则负载更易“开箱即用”。</li>
      <li><strong>强单卡规格与更高单价</strong>：单颗 H200 算力接近 TPU v5p 的 2×、HBM 容量为 1.5×，但 Google Cloud 挂牌价约 $10/hr（对比 TPU v5p ~$4/hr）。</li>
      <li><strong>性能推演难度高</strong>：硬件接管 L2 缓存替换、访存合并（Coalescing）与 Warp 调度，隐性缓存抖动（Thrashing）容易拖垮实际利用率。</li>
    </ul>
  </div>
  <div markdown=1 class="compare-card">
    <h4>TPU：粗粒度、大 VMEM、编译器静态主导</h4>
    <ul>
      <li><strong>架构极简与高屋顶线贴合度</strong>：仅 1–2 个大型 TensorCore（共 8 个 8×128 VPU 槽位、8192 ALU），控制逻辑硅片开销极低，更易稳定跑近 Roofline。</li>
      <li><strong>超大高速 VMEM</strong>：128 MB VMEM 兼具容量（H100 SMEM 的 4×）与极高带宽（~40 TB/s），在 LLM 推理中可持续预取与驻留权重，获得显著延迟优势。</li>
      <li><strong>重编译器负担</strong>：单控制流线程要求 XLA 编译器显式完成全部 DMA 加载、MXU 与 VPU 的深度软件流水线排程。</li>
    </ul>
  </div>
</div>

### 测验 1：GPU 硬件

**问题 1 [CUDA Core 数量]：** 一颗 H100 有多少个 fp32 CUDA Core（ALU）？B200 呢？与一颗 TPU v5p 的独立 ALU 数量相比如何？

{% details 点击查看解答 %}

**解答：** 逐级相乘 `SM 数 × 每 SM 子分区数 × 每子分区 fp32 ALU 数`：

* **H100**：$132 \times 4 \times 32 = 16{,}896$ 个 fp32 CUDA Core。
* **B200**：$148 \times 4 \times 32 = 18{,}944$ 个 fp32 CUDA Core。
* **TPU v5p**：拥有 2 个 TensorCore（Megacore 模式下合并使用），每个 TensorCore 的 VPU 含 $(8, 128)$ 条通道（lanes），每通道配 4 个独立 ALU，总计：

  $$2 \times 4 \times 8 \times 128 = 8{,}192\ \text{ALU}$$

TPU v5p 的向量 ALU 总数约为 H100 的一半，两者时钟主频处于同一量级。

{% enddetails %}

**问题 2 [向量 FLOPs 计算]：** 单颗 H100 拥有 132 个 SM，基础时钟频率为 1.59 GHz（加速频率最高可达 1.98 GHz）。假设每个 ALU 每周期可以执行 1 次向量运算，那么每秒可以执行多少 fp32 向量 FLOPs？在加速频率下呢？与矩阵乘法 FLOPs 相比如何？

{% details 点击查看解答 %}

**解答：** 利用上题算出的 $16{,}896$ 个 CUDA Core：

* **基础频率（1.59 GHz）**：$16{,}896 \times 1.59 \times 10^9 = 26.9\ \text{TFLOPs/s}$。
* **加速频率（1.98 GHz）**：$16{,}896 \times 1.98 \times 10^9 = 33.5\ \text{TFLOPs/s}$。

该数值恰好是 NVIDIA [官方规格表](https://www.nvidia.com/en-us/data-center/h100/)标称值（67 TFLOPs/s）的一半，因为官方按每周期执行一条 FMA（融合乘加 = 2 FLOPs）计算，而实际向量算子并非总能配对成 FMA。对比 H100 的 990 TFLOPs/s bf16 矩阵算力，不计 FMA 时 Tensor Core 算力约为 CUDA Core 的 $990 / 33.5 \approx 30\times$。

{% enddetails %}

**问题 3 [GPU 矩阵乘法算术强度]：** H100 的峰值 fp16 矩阵乘法临界算术强度（Intensity）是多少？B200 呢？fp8 又如何？*这里的算术强度指矩阵乘法 FLOPs/s 与显存带宽的比值。*

{% details 点击查看解答 %}

**解答：** 临界算术强度（岭点）$I^* = C_{\text{peak}} / W_{\text{HBM}}$：

* **H100 (fp16/bf16)**：$990 \times 10^{12} / (3.35 \times 10^{12}) \approx \mathbf{295}\ \text{FLOPs/byte}$（与 TPU 的 ~240 十分接近）。
* **B200 (fp16/bf16)**：$2250 \times 10^{12} / (8.0 \times 10^{12}) \approx \mathbf{281}\ \text{FLOPs/byte}$。
  这意味着对于 fp16/bf16 权重（2 字节/参数），矩阵乘需要 $B \gtrsim 280\text{–}295$ 个 token 才能进入算力受限区间。
* **fp8 精度**：H100 与 B200 的 fp8 峰值算力均翻倍，临界算术强度相应翻倍至 **590**（H100）和 **562**（B200）FLOPs/byte；但由于 fp8 权重体积同时减半（1 字节/参数），矩阵乘的算术强度也翻倍（$\approx 2B$），因此进入算力受限所需的临界 batch size 仍基本维持在 ~280–295 不变。

{% enddetails %}

**问题 4 [矩阵乘法耗时]：** 利用问题 3 的结论，估算在单颗 B200 上执行一次 `fp16[64, 4096] * fp16[4096, 8192]` 矩阵乘法大概需要多长时间？如果是 `fp16[512, 4096] * fp16[4096, 8192]` 呢？

{% details 点击查看解答 %}

**解答：** 由问题 3，B200 fp16 的临界 batch size 为 281 tokens：

1. **$B = 64 < 281$（显存带宽受限）**：读写总字节数为 $2BD + 2DF + 2BF$：

   $$\text{Bytes} = 2(64 \cdot 4096 + 4096 \cdot 8192 + 64 \cdot 8192) \approx 69 \times 10^6\ \text{bytes}$$

   $$T_{\text{comms}} = \frac{69 \times 10^6}{8.0 \times 10^{12}} \approx \mathbf{8.6\ \mu\text{s}}$$

   计入实际 HBM 带宽利用率折损，实测耗时约 10–12 $\mu$s。
2. **$B = 512 > 281$（算力受限）**：总计算量为 $2BDF$：

   $$T_{\text{math}} = \frac{2 \times 512 \times 4096 \times 8192}{2.3 \times 10^{15}} \approx \mathbf{15\ \mu\text{s}}$$

   计入实际算力利用率，真实耗时接近 20 $\mu$s。

{% enddetails %}

**问题 5 [L1 缓存容量]：** 一颗 H100 的 L1/SMEM 总容量是多少？寄存器内存总容量呢？与 TPU 的 VMEM 容量相比如何？

{% details 点击查看解答 %}

**解答：** 每 SM 含 256 kB SMEM 与 256 kB 寄存器堆，乘以 132 个 SM：

* 全卡 SMEM 总容量：$132 \times 256\ \text{kB} \approx \mathbf{33\ MB}$。
* 全卡寄存器堆总容量：$132 \times 256\ \text{kB} \approx \mathbf{33\ MB}$。
* 两者合计约 **66 MB**，大约是现代 TPU ~120–128 MB VMEM 的一半；但 TPU 全芯片仅配 256 kB 向量寄存器，因为 TPU VMEM 延迟极低，向 VMEM 溢出/回填（Spill/Reload）开销远小于 GPU 寄存器向本地内存溢出。

{% enddetails %}

**问题 6 [推算 B200 时钟频率]：** NVIDIA 在[这份文档](https://resources.nvidia.com/en-us-blackwell-architecture)中报告 B200 可提供 80 TFLOPs/s 的 fp32 向量算力。已知每个 CUDA Core 在执行 FMA（融合乘加）指令时每周期可完成 2 FLOPs，请估算 B200 的峰值时钟频率。

{% details 点击查看解答 %}

**解答：** B200 拥有 $148 \times 4 \times 32 = 18{,}944$ 个 fp32 CUDA Core，按 FMA 每周期 2 FLOPs 计算，每周期全卡可执行 $18{,}944 \times 2 = 37{,}888$ FLOPs：

$$f_{\text{boost}} = \frac{80 \times 10^{12}\ \text{FLOPs/s}}{37{,}888\ \text{FLOPs/cycle}} \approx \mathbf{2.11\ GHz}$$

对于采用液冷散热的 B200 平台而言，2.1 GHz 是一个合理的高加速频率。

{% enddetails %}

**问题 7 [估算 H100 向量加法耗时]：** 利用上述数据，计算在单颗 H100 上将两个 `fp32[N]` 向量相加理论上需要多长时间。请分别计算 $T_\text{math}$ 和 $T_\text{comms}$，并求出该操作的算术强度。如果手头有机器，不妨在 PyTorch 或 JAX 中分别实测 `N = 1024` 和 `N = 1024 * 1024 * 1024` 的耗时，看看与理论值对比如何？

{% details 点击查看解答 %}

**解答：**

* **算术强度**：执行 $N$ 次浮点加法，需读入 $2 \times 4N = 8N$ 字节、写出 $4N$ 字节，总访存 $12N$ 字节，算术强度仅为：

  $$I = \frac{N}{12N} = \frac{1}{12}\ \text{FLOPs/byte}$$

* **硬件向量岭点**：加速频率下非 FMA 向量算力为 33.5 TFLOPs/s，HBM 带宽 3.35 TB/s，硬件岭点为 $33.5 / 3.35 = 10\ \text{FLOPs/byte}$<d-footnote>有趣的是，向量算力与 HBM 带宽之比在多代 GPU 上保持恒定（H100 为 33.5 / 3.35，B200 含 FMA 为 80 / 8）。</d-footnote>。当 $N = 1024$ 时，最多仅能打满 1024 个 CUDA Core（8 个 SM），有效算力缩水约 16×，但依然远高于显存带宽限制。
* **Roofline 耗时**：由于 $1/12 \ll 10$，操作严重受限于显存带宽（Memory-Bound）：

$$T = \max(T_\text{comms}, T_\text{math}) = \frac{12 \cdot N}{3.35 \times 10^{12}} \approx \frac{N}{2.8 \times 10^{11}}\ \text{s}$$

* **理论 vs 实测**：
  * $N = 65{,}536$：理论 0.23 $\mu$s，JAX 实测 ~1.5 $\mu$s（小张量被 kernel 启动固定延迟主导，Latency-Bound）。
  * $N = 1024^3 \approx 1.07 \times 10^9$：理论下界 3.84 ms，实测约 **4.1 ms**，与屋顶线高度吻合。

{% enddetails %}

---

## <span class="step-badge">02</span> GPU 网络互联 {#networking}

网络拓扑是 GPU 集群与 TPU Pod 差异最剧烈的维度：

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>TPU：2D / 3D Torus（直接近邻直连）</h4>
    <ul>
      <li>每颗芯片仅与固定数量的直接邻居相连（3D 环面 6 条链路，v5p 合计 540 GB/s 出向带宽）。</li>
      <li>无昂贵全局电交换机；每卡链路数恒定，可几乎无带宽衰减地平滑扩展至 8960+ 芯片大 Pod。</li>
      <li>约束：非相邻通信须多跳中继，要求规则、均匀的网格通信模式。</li>
    </ul>
  </div>
  <div markdown=1 class="compare-card">
    <h4>GPU：分层交换胖树（NVLink 域 + IB/Ethernet）</h4>
    <ul>
      <li><strong>节点内（Scale-Up）</strong>：8 颗（GB200 达 72 颗）GPU 通过 NVSwitch 全互联，任意两卡 1 跳直达。<d-footnote>术语说明：\"节点（Node）\"存在两层含义——（1）同一 NVLink 全互联域内的一组 GPU；（2）挂接在同一台 CPU 宿主机上的 GPU。B200 之前两者重合（均为 8 卡）；在 GB200 NVL72 中，NVLink 域达 72 卡而每台宿主机连 4/8 卡。本章统一用\"节点\"指代 <strong>NVLink 域</strong>。</d-footnote></li>
      <li><strong>跨节点（Scale-Out）</strong>：每卡绑定独立网卡（NIC），经 Leaf / Spine 多级 InfiniBand 或以太网交换机互联成 Scalable Unit（SU）与 SuperPod。</li>
      <li>特点：支持任意点对点非规则路由，但存在显著的节点内外带宽悬崖，且交换硬件成本随规模陡增。</li>
    </ul>
  </div>
</div>

{% include figure.liquid path="assets/gpu/superpod-diagram.png" class="img-fluid" caption="<b>图：</b>典型 H100 集群的两级网络架构示意图。每 8 颗 GPU 经 NVSwitch 组成节点（单卡出向 450 GB/s）；多节点经交换式 InfiniBand 网络互联（每节点出向 400 GB/s）。" %}

### 节点级互联（NVLink 域与 NVSwitch）

节点内部采用全互联（All-to-All）、低延迟、低协议开销的 **NVLink** 链路<d-footnote>NVLink 可类比为面向短距高带宽优化的专用直连总线——延迟极低、协议栈极薄，不面向广域丢包容错；InfiniBand 则更接近面向大规模数据中心设计的可靠交换网络。</d-footnote>，由节点内多颗高端口密度 **NVSwitch** 实现无阻塞全交换：

{% include figure.liquid path="assets/gpu/nvlink-nodes.png" class="img-fluid" caption="<b>图：</b>从 Pascal（P100）起的历代 GPU 节点（NVLink 域）互联拓扑演进。自 Volta（V100）起引入 NVSwitch 实现全互联；H100 节点通过 4 颗 NVSwitch 以每条 25 GB/s 的 18 条链路（按 5+4+4+5 分布）互连全部 8 颗 GPU。" %}

在 Hopper 架构（NVLink 4.0）中，每条 NVLink 具备 **25 GB/s 全双工**<d-footnote>全双工（Full-Duplex）指同时支持单向发送 25 GB/s 与单向接收 25 GB/s（合计双向 50 GB/s）；本章公式中的有效带宽均以单向出向（Unidirectional / Egress）带宽计量。</d-footnote>带宽，每颗 H100 拥有 18 条链路（按 `5 + 4 + 4 + 5` 接入 4 颗 NVSwitch），因此：

* **单卡节点内全双工出向带宽**：$18 \times 25\ \text{GB/s} = \mathbf{450\ GB/s}$。
* **节点内交换机总容量**：每颗 NVSwitch Gen3 具备 64 个 NVLink 端口，4 颗合计 $4 \times 64 \times 25\ \text{GB/s} = \mathbf{6.4\ TB/s}$。

下表总结历代节点内互联规格（Blackwell 同时列出标准 8 卡 B200 节点与 72 卡 GB200 NVL72 机柜）：

| NVLink 代次 | NVSwitch 代次 | GPU 架构代次 | 单条 NVLink 带宽（GB/s，全双工） | 每 GPU NVLink 端口数 | 节点内 GPU 间带宽（GB/s，全双工） | 节点规模（NVLink 域） | 每节点 NVSwitch 数量 |
| :--------: | :----------: | :------------: | :----------------------------------: | :----------------: | :------------------------------------------: | :-----------------------: | :-----------------: |
|  **3.0**   |   **2.0**    |     Ampere     |                  25                  |         12         |                     300                      |             8             |          6          |
|  **4.0**   |   **3.0**    |     Hopper     |                  25                  |         18         |                     450                      |             8             |          4          |
|  **5.0**   |   **4.0**    |   Blackwell    |                  50                  |         18         |                     900                      |           8/72            |        2/18         |

### 测验 2：GPU 节点

**问题 1 [H100 节点总带宽]：** 在一个配备 4 颗 NVSwitch 的 8×H100 节点中，每个节点总共拥有多少带宽？*提示：请同时考虑 NVLink 链路带宽和 NVSwitch 交换机带宽。*

{% details 点击查看解答 %}

**解答：** 分别核算交换机侧与 GPU 注入侧的上限，取较小值：

* **NVSwitch 交换总容量**：4 颗 NVSwitch Gen3（端口协议为 NVLink 4.0），每颗 64 端口 × 25 GB/s = 1.6 TB/s，总计 $4 \times 1.6 = 6.4\ \text{TB/s}$。
* **GPU 总出向注入带宽**：8 颗 H100 每颗最多向外注入 450 GB/s，总计 $8 \times 450\ \text{GB/s} = 3.6\ \text{TB/s}$。

因此节点实际峰值总带宽为 $\min(6.4, 3.6) = \mathbf{3.6\ TB/s}$（交换机具备充裕的冗余交换能力，瓶颈在 GPU 端口）。

{% enddetails %}

**问题 2 [对分带宽]：** 对分带宽（Bisection Bandwidth）定义为将网络均匀划分为两个相等半区时，跨越两个半区之间的最小可用带宽。请计算一个 8×H100 节点的对分带宽。*提示：对分带宽通常计入双向流量。*

{% details 点击查看解答 %}

**解答：** 任意均匀对分均将 8 颗 GPU 分为每侧 4 颗：

* 半区 A 向半区 B 最多同时发送 $4 \times 450 = 1.8\ \text{TB/s}$；
* 半区 B 向半区 A 同步发送 $4 \times 450 = 1.8\ \text{TB/s}$。

计入双向并发流量，对分带宽为 $1.8 + 1.8 = \mathbf{3.6\ TB/s}$（与 NVIDIA [Hot Chips 官方数据](https://hc34.hotchips.org/assets/program/conference/day2/Network%20and%20Switches/NVSwitch%20HotChips%202022%20r5.pdf)完全一致）。

{% enddetails %}

**问题 3 [AllGather 开销]：** 给定一个总大小为 $B$ 字节的数组，在 8×H100 节点上执行一次（吞吐量受限的）AllGather 需要多长时间？请针对 `bf16[D_X, F]`（其中 `D = 4096`，`F = 65,536`）算出具体时间。*回答此题前建议先阅读 TPU 集合通信[章节](../sharding/)。*

{% details 点击查看解答 %}

**解答：** 每颗 GPU 初始持有 $B/N$ 字节（$N = 8$），出向带宽 $W_{\text{uni}} = 450\ \text{GB/s}$。经 $N - 1$ 轮逻辑环传递，每轮每卡发送 $B/N$ 字节：

$$T_{\text{comms}} = (N - 1) \cdot \frac{B / N}{W_{\text{uni}}} = \frac{N - 1}{N} \cdot \frac{B}{W_{\text{uni}}} \approx \frac{B}{W_{\text{uni}}}$$

代入题目张量尺寸：$B = 4096 \times 65536 \times 2 = 5.369 \times 10^8\ \text{bytes}$（~537 MB）：

* **精确理论值**：$\frac{7}{8} \times \frac{536.9 \times 10^6}{450 \times 10^9} = \mathbf{1.04\ ms}$。
* **工程近似值**：$\frac{536.9 \times 10^6}{450 \times 10^9} = \mathbf{1.19\ ms}$。

由于真实系统存在启动延迟与协议损耗，实测时间通常接近 ~1.5 ms。

{% enddetails %}

### 超越单节点：跨节点胖树（Fat-Tree）网络

跨越单节点后，集群网络拓扑不再高度统一（例如 Meta LLaMA-3 采用三层以太网且顶层存在收敛比 Oversubscription）。我们以 NVIDIA 官方 [1024 卡 H100 DGX SuperPod 参考架构](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/network-fabrics.html)为基准剖析满对分横向扩展网络（Scale-Out Network）：

{% include figure.liquid path="assets/gpu/h100-superpod.png" class="img-fluid" caption="<b>图：</b>参考 1024 卡 H100 DGX SuperPod 拓扑图，由 128 个 8×H100 节点接入 InfiniBand 横向扩展网络构成。每 32 个节点（256 GPU）挂接在 8 台 Leaf IB 交换机下构成一个 Scalable Unit（SU），4 个 SU 再由 16 台 Spine IB 交换机全互联，保证全集群满对分带宽。" %}

* **单节点上行接入**：每个 8×H100 节点配 8 张 **400 Gbps（50 GB/s 全双工）NDR InfiniBand** CX7 网卡（每卡 1 张），节点总出向带宽为 $8 \times 50 = \mathbf{400\ GB/s}$。
* **可扩展单元（Scalable Unit，SU）**：每 32 个节点（256 GPU）通过每节点 8 条 NDR 线缆接入 **8 台 64 端口 Leaf IB 交换机**（每台交换机 32 个端口朝下连节点，32 个端口朝上连 Spine；单台总带宽 $64 \times 50 = 3.2\ \text{TB/s}$，是 NVSwitch 的 2×）。
* **1024 卡 SuperPod（Spine 层）**：4 个 SU（共 32 台 Leaf 交换机）与 **16 台 Spine IB 交换机**两两以 2 条 NDR 线缆全互联。全集群共部署 $512\ (\text{NVSwitch}) + 32\ (\text{Leaf}) + 16\ (\text{Spine}) = \mathbf{560}$ 台交换机。

<div markdown=1 class="intuition-box">
<p class="box-label">核心架构性质 · 满对分胖树（Full Bisection Fat-Tree）</p>

无论将集群中 128 个节点以何种方式均匀划分为两个半区，跨越分割面的任意节点对之间均可同时获得满额 **400 GB/s/节点** 的并发带宽。在算法层面，这意味着你可以在跨越任意数量节点的横向扩展网络上构造出一条满带宽逻辑环，使跨节点 AllGather / ReduceScatter 的理论带宽保持**近似恒定（400 GB/s）**，不随集群规模衰减。

</div>

| 层级 | GPU 数量 | 每单元交换机数 | 交换机类型 | 每单元总带宽（TB/s，全双工） | 单 GPU 对单 GPU 带宽（GB/s，全双工） | 胖树有效带宽（GB/s，全双工） |
| :---: | :------------: | :-------------------------: | :---------: | :------------------------------------------: | :--------------------------------------: | :---: |
| Node（节点）  |       8        |              4              |     NVL     |                     3.6                      |                   450                    | 450 |
| Leaf（叶层）  |      256       |              8              |     IB      |                     12.8                     |                    50                    | 400 |
| Spine（脊层） |      1024      |             16              |     IB      |                     51.2                     |                    50                    | 400 |

对比 TPU v5p：单颗 TPU v5p 拥有 6 条 90 GB/s 链路（合计 540 GB/s 出向），虽受限于 3D Torus 近邻拓扑，但在高维规则张量通信上具备更优的芯片间带宽密度与低成本大规模扩展能力（单 Pod 达 8960 芯片）。GPU 胖树则可通过追加交换层级无限扩容，但会同步抬升跳数延迟与交换设备造价。

<p markdown=1 class="takeaway"><strong>黄金法则：</strong>H100 节点内单卡有效胖树带宽为 <strong>450 GB/s</strong>，跨出节点后跌落为节点级 <strong>400 GB/s</strong>（折合单卡仅 50 GB/s）。这一量级鸿沟将主导后续所有集合通信与大模型并行策略的设计。</p>

<div class="interactive-widget" data-widget="nvlink-superpod"></div>

#### GB200 NVL72：重塑节点边界的 9× 跃迁

NVIDIA 新一代 **GB200 NVL72** 将单个 NVLink 域从 8 卡剧烈扩张至 **72 卡**（整机柜全互联），并将单卡 NVLink 5 带宽翻倍至 **900 GB/s**。更重要的是，整个 72 卡机柜的跨节点 InfiniBand 出口带宽按节点卡数同比例放大 9 倍：

{% include figure.liquid path="assets/gpu/gb200-superpod.png" class="img-fluid" caption="<b>图：</b>576 卡 GB200 DGX SuperPod 拓扑示意图。底层每个机柜（Rack）内含 72 颗全互联 GB200 GPU，以 3.6 TB/s 出向带宽接入跨机柜 InfiniBand 胖树。" %}

$$\text{GB200 NVL72 节点出向带宽} = \frac{4 \times 18 \times 400\ \text{Gbps}}{8\ \text{bits/byte}} = 72 \times 50\ \text{GB/s} = \mathbf{3.6\ TB/s} = 9 \times 400\ \text{GB/s}$$

这种设计带来一个颠覆性结果：跨节点集合通信的带宽（3600 GB/s）反而达到了节点内单卡带宽（900 GB/s）的 **4 倍**，系统瓶颈可能首次反转回节点内部（详见[附录 A](#appendix-a-how-does-this-change-with-gb200)）。

|  节点类型  | 每节点 GPU 数 | 单 GPU 出向带宽 (B/s) | 节点出向带宽 (B/s) |
| :---------: | :-----------: | :------------------: | :-------------------: |
|    H100     |       8       |        450e9         |         400e9         |
|    B200     |       8       |        900e9         |         400e9         |
| GB200 NVL72 |      72       |        900e9         |        3600e9         |

<p markdown=1 class="takeaway"><strong>核心要点：</strong>8 卡 B200 节点仅翻倍了节点内带宽而未提升跨节点出口带宽；唯有 <strong>GB200 NVL72</strong> 同时扩大了 NVLink 域规模（72 卡）与节点出向带宽（3.6 TB/s），从根本上改写了跨节点屋顶线。</p>

### 测验 3：超越单节点

**问题 1 [胖树拓扑验证]：** 根据上面的 DGX H100 拓扑图，计算整个 1024 卡 Pod 在节点层级上的对分带宽，并证明每一层的链路与交换机带宽都恰好被设计成保证满对分带宽。*提示：请务必同时核算链路带宽和交换机带宽。*

{% details 点击查看解答 %}

**解答：** 逐层双向验证“线缆总带宽”与“交换机半区端口容量”是否严丝合缝（每条 400 Gbps NDR = 50 GB/s）：

1. **节点上行（Node → Leaf）**：每个节点 8 条链路，提供 $8 \times 50 = 400\ \text{GB/s}$。单个 SU 共 32 节点，上行总带宽 $32 \times 400\ \text{GB/s} = \mathbf{12.8\ TB/s}$。
2. **Leaf 交换机（下行/上行对半）**：单 SU 有 8 台 64 端口 Leaf 交换机，每台 32 端口朝下、32 端口朝上，单侧容量 $8 \times 32 \times 50\ \text{GB/s} = \mathbf{12.8\ TB/s}$，分摊至 32 节点恰为 $400\ \text{GB/s/节点}$。
3. **Leaf → Spine 线缆**：单 SU 的 8 台 Leaf 各自以 2 条链路连向全部 16 台 Spine，线缆总带宽 $8 \times 16 \times 2 \times 50\ \text{GB/s} = \mathbf{12.8\ TB/s}$，分摊至 32 节点恰为 $400\ \text{GB/s/节点}$。
4. **Spine 交换机（全部 64 端口朝下）**：16 台 Spine 总转发容量 $16 \times 64 \times 50\ \text{GB/s} = \mathbf{51.2\ TB/s}$，分摊至全集群 128 节点（4 个 SU）仍恰为 $51.2\ \text{TB/s} / 128 = \mathbf{400\ GB/s/节点}$。

结论：128 节点的任意对分均可在两个方向各承载 $64 \times 400 = 25.6\ \text{TB/s}$，双向总对分带宽为 **51.2 TB/s**（即满额 400 GB/s/节点），每一层无任何超售瓶颈。

{% enddetails %}

**问题 2 [扩展到更大规模的 DGX Pod]：** 假设我们想在 2048 颗 GPU 而非 1024 颗上训练，改造上述 DGX 拓扑最简单/最合理的方法是什么？如果要扩展到 4096 颗呢？*提示：控制成本并紧盯交换机 64 端口上限，可参考[官方架构手册](https://docs.nvidia.com/dgx-superpod-reference-architecture-dgx-h100.pdf)。*

{% details 点击查看解答 %}

**解答：**

* **扩展至 2048 卡（8 个 SU）**：保持 32 节点/SU 结构不变，将 Spine 交换机数量翻倍至 **32 台**。由于每台 Leaf 仅有 32 个上行端口，此前连 16 台 Spine 用了“每对 2 条线缆”，此时只需改为**每台 Leaf 到每台 Spine 各连 1 条 400 Gbps 线缆**，恰好占满 32 个上行端口，且每台 Spine 接入 $8\ \text{SU} \times 8\ \text{Leaf/SU} \times 1 = 64$ 个端口——无需增加新交换层级即可严丝合缝构成满对分网络！
* **扩展至 4096 卡（16 个 SU）**：此时 Spine 端所需的下行端口数（$16 \times 8 = 128$）超过单台交换机 64 端口物理上限，必须引入第三级交换层——NVIDIA 称之为 **Core 交换机**：将每组集群通过 128 台 Spine 交换机汇聚，顶层配 64 台 Core 交换机，从而在保持 64 端口上限约束下维持满对分带宽。

{% enddetails %}

---

## <span class="step-badge">03</span> 集合通信在 GPU 上如何工作？

GPU 支持与 TPU 完全相同的四大集合通信原语（AllGather、ReduceScatter、AllReduce、AllToAll），通常由开源库 [NCCL](https://github.com/NVIDIA/nccl)（读作 “nickel”）或 [NVSHMEM](https://developer.nvidia.com/nvshmem) 实现。尽管 NCCL 会依据消息规模与拓扑自动在多种算法间切换（[参考讨论](https://github.com/NVIDIA/nccl/issues/1415#issuecomment-2310650081)），但在分层交换胖树上的理论最优代价遵循极其清晰的代数规律。

### 节点内集合通信（NVLink 域）

#### 1. AllGather / ReduceScatter / AllReduce

在节点内部，由于任意两卡间经 NVSwitch 直连且具备满额出向带宽 $W_{\text{GPU egress}}$，可将 $N$ 颗 GPU 任意排成一个 1D 逻辑环执行带宽最优算法（等价地，每卡将自己持有的 $B/N$ 字节发送给其余 $N-1$ 颗卡<d-footnote>两种视角总数据量完全一致：每卡出向发送 $(N-1) \cdot (B/N)$ 字节，全节点总发送量 $N \cdot (N-1) \cdot (B/N) = (N-1)B$ 字节。</d-footnote>）：

{% include figure.liquid path="assets/gpu/all-gather.gif" class="img-fluid" caption="<b>图：</b>带宽最优的 1D Ring AllGather 算法。对总大小为 $B$ 字节的数据，每颗 GPU 经由顶层 NVSwitch 发送 $X - 1$ 轮、每轮 $B / X$ 字节。" %}

<div markdown=1 class="formula-card">
<p class="box-label">逐步推导 · 节点内 AG / RS / AR 理论耗时</p>

1. **单跳耗时**：每颗 GPU 持有分片大小为 $B/N$ 字节，单卡出向带宽为 $W_{\text{GPU egress}}$，故每跳耗时 $T_{\text{hop}} = \frac{B}{N \cdot W_{\text{GPU egress}}}$。
2. **AllGather / ReduceScatter**（共需 $N - 1$ 跳）：

   $$T_{\text{AG or RS}} = (N - 1) \cdot T_{\text{hop}} = \frac{N - 1}{N} \cdot \frac{B}{W_{\text{GPU egress}}} \xrightarrow{N\ \text{较大}} \frac{B}{W_{\text{GPU egress}}}$$

3. **标准 AllReduce**（不启用 SHARP 时拆分为 1 次 RS + 1 次 AG，数据两度流经每卡出向链路）：

   $$T_{\text{AR}} = 2 \cdot \frac{N - 1}{N} \cdot \frac{B}{W_{\text{GPU egress}}} \approx \frac{2B}{W_{\text{GPU egress}}}$$

若消息极小、受延迟而非带宽主导，可改用 **Tree（树形）归约**：总跳数从 $N - 1$ 骤降至 $\log_2(N)$，而带宽理论下界保持不变。

</div>

<p markdown=1 class="takeaway"><strong>核心要点：</strong>单节点内对 $B$ 字节执行 AG/RS 耗时为 $\frac{N-1}{N}\frac{B}{W_{\text{GPU egress}}} \approx \frac{B}{W_{\text{GPU egress}}}$（H100 为 $B/\text{450e9}$，B200 为 $B/\text{900e9}$）；未启用 SHARP 时 AllReduce 耗时为其 2 倍。</p>

**随堂测验 1 [AllGather 耗时]：** 在一个全双工带宽为 450 GB/s 的 8×H100 节点上，执行 `AllGather(bf16[B_X, F])` 需要多长时间？设 $B = 1024$，$F = 16,384$。

{% details 点击查看解答 %}

**解答：** 张量总字节数 $V = 2 \cdot B \cdot F = 2 \times 1024 \times 16384 = 33.55\ \text{MB}$：

* **精确值**：$T = \frac{8 - 1}{8} \cdot \frac{33.55 \times 10^6}{450 \times 10^9} = \mathbf{65.2\ \mu\text{s}}$。
* **近似值**：$T \approx \frac{33.55 \times 10^6}{450 \times 10^9} = \mathbf{74.6\ \mu\text{s}}$。

{% enddetails %}

#### 2. 节点内 AllToAll（稠密 vs MoE 稀疏/不规则）

由于节点内全互联，每颗 GPU 直接向其余 $N - 1$ 颗目标 GPU 点对点发送各自所需的分片：

<div markdown=1 class="formula-card">
<p class="box-label">逐步推导 · 节点内稠密与 Top-k 稀疏 AllToAll</p>

1. **稠密 AllToAll**：总数据量 $B$ 字节均分在 $N$ 颗 GPU 上（每卡持有 $B/N$）；每卡内部又需均分给 $N$ 颗卡，其中发往本地的 $B/N^2$ 无需走网络，发往其余 $N-1$ 颗卡的数据量为 $(N-1) \cdot \frac{B}{N^2}$：

   $$T_{\text{AllToAll}}^{\text{dense}} = \frac{(N - 1) \cdot (B / N^2)}{W_{\text{GPU egress}}} = \frac{B \cdot (N - 1)}{W_{\text{GPU egress}} \cdot N^2} \approx \frac{B}{N \cdot W_{\text{GPU egress}}}$$

   对比 TPU 1D 环面 AllToAll 代价 $B / (4W)$：在 8 卡全互联节点内，GPU 拥有 $B / (8W)$ 的 **2× 拓扑加速**。

2. **MoE 稀疏/不规则（Ragged）AllToAll**：若沿输出分片轴 $N$ 仅激活 Top-$k$ 个专家，发送字节按有效路由比例缩减。当 token 近似独立均匀路由到 $N$ 个分片时，落到不同远端分片的近似缩放因子为 $\frac{N-1}{N}\min\left(\frac{k}{N}, 1\right)$<d-footnote>精确期望对应“掷 $k$ 次 $N$ 面骰子命中远端分片比例”：$\left(1 - \left(\frac{N-1}{N}\right)^k\right)\frac{N-1}{N}$，除极小 $N$ 外与 $\min(k/N, 1)\frac{N-1}{N}$ 高度吻合，详见附录 B。</d-footnote>，从而：

   $$T_{\text{AllToAll}}^{\text{sparse}} \approx \min\left(\frac{k}{N}, 1\right) \cdot \frac{B \cdot (N - 1)}{W_{\text{GPU egress}} \cdot N^2} \approx \frac{B \cdot k}{N^2 \cdot W_{\text{GPU egress}}}$$

</div>

**随堂测验 2 [AllToAll 耗时]：** 在一个单向带宽为 450 GB/s 的 8×H100 节点上，执行 $\text{AllToAll}_{X \to N}(\text{bf16}[B_X, N])$ 需要多长时间？如果我们已知 8 个条目中只有 4 个非零，耗时又会如何变化？

{% details 点击查看解答 %}

**解答：** 设 $V = 2 \cdot B \cdot N$ 为张量总字节数（注意 $B$ 是 batch 维而非字节数）：

* **稠密情况**：$T = \frac{V \cdot (N - 1)}{W \cdot N^2} \approx \frac{V}{W \cdot N} = \frac{2BN}{8 \cdot 450\text{e}9}$。
* **稀疏情况（$k = 4, N = 8$）**：仅一半条目非零，实际发包量减半：

  $$T \approx \frac{k}{N} \cdot \frac{V}{W \cdot N} = \frac{V}{2 \cdot W \cdot N}$$

  耗时缩减为稠密情况的一半。

{% enddetails %}

<p markdown=1 class="takeaway"><strong>核心要点：</strong>8 卡节点内 AllToAll 耗时约 $\frac{B}{8 \cdot W_{\text{GPU egress}}}$；Top-$k$ 稀疏 AllToAll 进一步降至 $\frac{B \cdot k}{64 \cdot W_{\text{GPU egress}}}$。</p>

#### 3. 理论 vs 实测：为什么需要 10 GB 才能接近峰值？

在 8×H100 上关闭 SHARP 实测 AllReduce 带宽时，业内常用两个指标区分观测吞吐与物理链路效率：

$$\text{Algo BW} = \frac{\text{bytes}}{T_{\text{runtime}}}, \qquad \text{Bus BW} = \text{Algo BW} \times 2 \cdot \frac{N - 1}{N}$$

{% include figure.liquid path="assets/gpu/gpu-all-reduce-bw.png" class="img-fluid" caption="<b>图：</b>关闭 SHARP 时，8×H100 节点内 AllReduce 实测带宽曲线。蓝色曲线为折算后的等效物理链路带宽（Bus BW）。即便张量高达 10 GB，Bus BW 仍仅触及 ~370 GB/s，显著低于 450 GB/s 标称值。" %}

* **小/中等张量严重欠饱和**：例如 LLaMA-3 70B 经 8 路 TP 分片后的激活张量 `bf16[8192, 3584]` 大小达 **58 MB**，但在 8×H100 上实测 Bus BW 仅约 **150 GB/s**（标称值的 1/3）；而 TPU 在小得多的消息尺寸下就能打满链路带宽（见附录 B）。
* **工程折扣法则**：即使在 10 GB 超大消息下，H100 节点内实测上限也仅约 **370 GB/s**（~82% 标称带宽）。

<p markdown=1 class="takeaway"><strong>核心要点：</strong>NVIDIA 标称 H100 NVLink 为 450 GB/s，但工程实测极难突破 370 GB/s，做系统容量规划时务必预留 18%–30% 的折扣余量。</p>

#### 4. SHARP 网络内归约（In-Network Reduction）

从 Hopper（NVSwitch Gen3）与对应 IB 交换机开始，NVIDIA 引入了 **[SHARP（Scalable Hierarchical Aggregation and Reduction Protocol）](https://developer.nvidia.com/blog/advancing-performance-with-nvidia-sharp-in-network-computing/)**，允许交换机芯片自身直接执行规约加法并向各 GPU 多播结果：

{% include figure.liquid path="assets/gpu/sharp-algorithm.png" class="img-fluid" caption="<b>图：</b>非 SHARP 与 SHARP AllReduce 数据通路对比。非 SHARP 需使数据两度经过每卡链路（2× 开销）；SHARP 由交换机直接执行在网规约并多播，理论上将带宽开销减半（实测 NCCL 2.27.5 约提速 30%）。" %}

<div markdown=1 class="formula-card">
<p class="box-label">逐步推导 · SHARP 精确 2× 带宽缩减（为何没有 (N-1)/N 折扣因子？）</p>

考虑节点内 $N$ 颗 GPU 对 $B$ 字节执行 SHARP AllReduce（每卡按均分负责 $B/N$ 字节的最终归约段）：

1. **阶段 1（出向）**：每卡向交换机发送其余 $N-1$ 份分片，单卡出向 $B \cdot \frac{N-1}{N}$。
2. **阶段 2（入向）**：交换机在网累加并把属于本卡的 $B/N$ 部分和发回，单卡入向 $\frac{B}{N}$。
3. **阶段 3（出向）**：每卡本地加上自己的残余分片后，将完成的 $B/N$ 发回交换机，单卡出向 $\frac{B}{N}$。
4. **阶段 4（入向）**：交换机多播其余 $N-1$ 份完成结果，单卡入向 $B \cdot \frac{N-1}{N}$。

**精确合计**：每卡总出向 $= B\frac{N-1}{N} + \frac{B}{N} = B$，总入向 $= \frac{B}{N} + B\frac{N-1}{N} = B$！因此：

$$T_{\text{SHARP AR}} = \frac{B}{W_{\text{GPU egress}}} \qquad \text{（精确公式，无 }\frac{N-1}{N}\text{ 系数）}$$

**理论加速比推导（以 $N=8$ 为例）**：对比无 SHARP 的环形 AllReduce（$T_{\text{Ring AR}} = 2 \cdot \frac{7}{8} \cdot \frac{B}{W} = 1.75 \frac{B}{W}$），SHARP 的理论吞吐净增益为：

$$\frac{T_{\text{Ring AR}}}{T_{\text{SHARP AR}}} = 2 \cdot \frac{N - 1}{N} = 2 \times \frac{7}{8} = 1.75\times \quad (\text{即 } +75\%)$$

</div>

然而在真实集群实测中，SHARP 仅带来约 **+30%** 的峰值 Algo BW 提升（推升至 ~480 GB/s），显著低于理论的 +75%：

{% include figure.liquid path="assets/gpu/sharp-all-reduce-cost.png" class="img-fluid" caption="<b>图：</b>8×H100 节点内开启与关闭 NVIDIA SHARP 的 AllReduce 算法带宽（Algo BW）实测对比。实测峰值增益仅约 30%，远低于理论的 75%。" %}

<p markdown=1 class="takeaway"><strong>核心要点：</strong>SHARP 理论上可将 AllReduce 代价从 $\approx 2B/W$ 降至精确的 $B/W$（8 卡理论提速 75%），但实测仅约 +30%；加之现代大模型训练多采用 FSDP（AG+RS）而非纯 AllReduce，其实际收益有限。</p>

---

### 跨节点集合通信（Scale-Out Fat-Tree）

跨节点执行归约采用**分层归约（Hierarchical Reduction）**策略：先在节点内经 NVLink 完成局部规约，再将缩减后的单份结果 $B$ 字节（而非 $N \cdot B$ 字节）送入 InfiniBand 横向扩展网络执行跨节点规约。

#### 1. 跨节点 AllGather / ReduceScatter 带宽模型

由于胖树网络具备满对分带宽 $W_{\text{node egress}}$（H100 为 400 GB/s），可在集群全部节点间构造满带宽逻辑环。节点内阶段与跨节点阶段可流水线重叠，总耗时取决于两者中的慢者：

$$T_{\text{total}} = \max\big(T_{\text{comms at node}},\ T_{\text{comms in scale-out}}\big) = \max\left[\frac{B}{W_{\text{GPU egress}}},\ \frac{B}{W_{\text{node egress}}}\right] \underset{\text{H100}}{=} \frac{B}{400 \times 10^9}$$

{% details 点击查看更精确的推导过程 %}

在多级交换树中，若每一层 $i$ 并行流水线执行环形归约，设第 $i$ 层每个父单元包含 $D_i$ 个子单元（度数），每个子单元到第 $i$ 层的上行带宽为 $W_{\text{link } i}$，则总耗时由瓶颈层决定：

$$T_{\text{AG or RS}} = B \cdot \max_{\text{depth } i}\left[\frac{D_i - 1}{D_i \cdot W_{\text{link } i}}\right]$$

逐层代入 1024 卡 H100 SuperPod 参数，计算每层的等效 AG/RS 带宽 $W_{\text{eff}, i} = \frac{D_i}{D_i - 1} W_{\text{link } i}$：

* **Node 层**：$D_{\text{node}} = 8$，$W_{\text{link}} = 450\ \text{GB/s}$ $\implies W_{\text{eff}} = \frac{8}{7} \times 450 = \mathbf{514\ GB/s}$。
* **Leaf 层（SU 内）**：$D_{\text{leaf}} = 32$ 节点，$W_{\text{link}} = 400\ \text{GB/s}$ $\implies W_{\text{eff}} = \frac{32}{31} \times 400 = \mathbf{413\ GB/s}$。
* **Spine 层（4 SU）**：$D_{\text{spine}} = 4$ SU，$W_{\text{link}} = 12.8\ \text{TB/s}$ $\implies W_{\text{eff}} = \frac{4}{3} \times 12.8 = \mathbf{17.1\ TB/s}$。

全局有效带宽为 $\min(514\ \text{GB/s},\ 413\ \text{GB/s},\ 17.1\ \text{TB/s}) = \mathbf{413\ GB/s}$，瓶颈严格落在 Leaf 层出口。若开启 SHARP 执行 AllReduce，因消除了 $(D_i - 1)/D_i$ 因子，Leaf 层等效带宽为精确的 **400 GB/s**。工程估算中直接采用 450 GB/s（节点内）与 400 GB/s（跨节点）已足够精确。

{% enddetails %}

#### 2. 跨节点 AllToAll 的性能悬崖

与 AllReduce/ReduceScatter 不同，**AllToAll 无法在节点内通过加法预先聚合压缩流量**——所有目的地址位于节点外的字节必须全部挤过 400 GB/s 的节点 IB 出口。

<div markdown=1 class="formula-card">
<p class="box-label">逐步推导 · 跨节点 AllToAll 带宽暴跌</p>

设 $N$ 路 AllToAll 跨越 $M = N / 8$ 个节点，张量总大小为 $B$ 字节：

1. 每个节点持有 $B/M$ 字节，其中 $\frac{1}{M}$ 发给本节点内 GPU（走 NVLink），其余 $\frac{M-1}{M}$ 必须经节点出口发往另外 $M-1$ 个节点。
2. 每个节点出向发送的总跨节点字节数为 $\frac{B}{M} \cdot \frac{M-1}{M} = \frac{B(M-1)}{M^2}$。
3. 除以节点出向带宽 $W_{\text{node egress}}$：

   $$T_{\text{AllToAll}}^{\text{cross-node}} = \frac{B \cdot (M - 1)}{M^2 \cdot W_{\text{node egress}}} \approx \frac{B}{M \cdot W_{\text{node egress}}}$$

**对比跨出节点前后的断崖式退化（H100）**：
* 1 节点（8 卡）：$T = \frac{7}{64} \cdot \frac{B}{450\ \text{GB/s}} \approx \frac{B}{4.11\ \text{TB/s}}$
* 2 节点（16 卡，$M=2$）：$T = \frac{1}{4} \cdot \frac{B}{400\ \text{GB/s}} = \frac{B}{1.60\ \text{TB/s}}$（按近似公式则是从 $\frac{B}{8 \times 450}$ 退化到 $\frac{B}{2 \times 400}$，**性能骤降 4.5×！**折合每卡仅 50 GB/s 跨节点带宽）。

</div>

下表汇总 1024 卡 DGX H100 SuperPod 各层级的集合通信带宽参数（集合通信带宽定义等价于 $\frac{2 \times \text{对分带宽}}{N_{\text{units}}}$）：

|   层级   | GPU 数量 | 度数（子节点数） | 交换机总带宽（全双工，TB/s） | 线缆总带宽（全双工，TB/s） | 集合通信带宽（GB/s） |
| :-------: | :------------: | :-----------------: | :----------------------------------: | :---------------------------------: | :-------------------------: |
|   Node（节点）    |       8        |          8          |                 6.4                  |                 3.6                 |             450             |
| Leaf (SU) |      256       |         32          |                 25.6                 |                12.8                 |             400             |
|   Spine（脊层）   |      1024      |          4          |                 51.2                 |                51.2                 |             400             |

<p markdown=1 class="takeaway"><strong>核心要点：</strong>跨节点对 $B$ 字节执行 AG/RS 的理论耗时为 $B / W_{\text{node egress}}$（H100 上为 $B/\text{400e9}$），未开启 SHARP 时 AllReduce 为其 2 倍；胖树拓扑保证任意节点对间拥有恒定的满对分带宽。</p>

#### 3. 双轴分片时的归约加速规律

考虑张量已沿内层轴 $Y$ 分片、现在沿外层轴 $X$ 执行归约的操作：

$$\text{AllReduce}_X\big(A[I_Y, J]\ \{ U_X \}\big)$$

在 TPU 上，此操作耗时直接缩小为原来的 $1/Y$。但在分层交换 GPU 集群上，**外层跨节点通信只有在内层轴 $Y$ 跨越多个节点（$Y > D_{\text{node}}$）时才会加速**！

<div markdown=1 class="formula-card">
<p class="box-label">逐步推导 · 双轴分片归约的层级瓶颈</p>

设张量总大小 $\text{bytes}$，单节点 GPU 数为 $D_{\text{node}}$（H100 为 8），$Y$ 放置在最内层：

* **节点内部分**：节点内至多容纳 $\min(Y, D_{\text{node}})$ 个不同的 $Y$ 分片并行归约，故每片大小缩减为 $\text{bytes} / \min(Y, D_{\text{node}})$：

  $$T_{\text{comms at node}} = \frac{\text{bytes}}{W_{\text{GPU egress}}} \cdot \frac{1}{\min(Y, D_{\text{node}})}$$

* **跨节点部分**：若 $Y \le D_{\text{node}}$，整个张量的全部 $Y$ 个分片都挤在同一个节点里，单节点仍需通过其 400 GB/s 出口发送完整的 $\text{bytes}$ 字节（**零加速**！）；仅当 $Y > D_{\text{node}}$ 时，张量被摊开到 $Y / D_{\text{node}}$ 个节点上，从而同时调动 $Y / D_{\text{node}}$ 个节点的 IB 出口并联传输：

  $$T_{\text{comms in scale-out}} = \frac{\text{bytes}}{W_{\text{node egress}}} \cdot \frac{D_{\text{node}}}{\max(D_{\text{node}}, Y)}$$

* **总耗时与多层级精确通式**（记 $S_{i-1}$ 为第 $i$ 层下单个子单元内的总 GPU 数）：

  $$T_{\text{total}} = \max\big(T_{\text{comms at node}},\ T_{\text{comms in scale-out}}\big)$$

  $$T_{\text{AG or RS}} = \text{bytes} \cdot \max_{\text{depth } i}\left[\frac{D_i - 1}{D_i \cdot \max(Y, S_{i-1}) \cdot W_{\text{link } i}}\right]$$

</div>

**随堂测验 3 [沿双轴分片]：** 假设我们要在单个 SU（256 颗芯片）上执行 $\text{AllGather}_X(\text{bf16}[D_X, F_Y])$，其中 $Y$ 是内层轴。该操作的耗时作为 $D$、$F$ 和 $Y$ 的函数是多少？

{% details 点击查看解答 %}

**解答：** 节点规模 $D_{\text{node}} = 8$，分两段讨论：

* **当 $Y \le 8$**：全部 $Y$ 分片落在单节点内，瓶颈卡死在单节点 400 GB/s Leaf 出口：

  $$T_{\text{comms}} = \frac{31}{32} \cdot \frac{2DF}{400 \times 10^9}$$

* **当 $Y > 8$**：内层轴跨越 $Y/8$ 个节点，并发调用 $Y/8$ 倍的 400 GB/s 节点出口带宽（等价于每卡 50 GB/s 乘以 $Y$）：

  $$T_{\text{comms}} = \frac{2DF \cdot 256}{Y \cdot 12.8 \times 10^{12}} = \frac{2DF}{Y \cdot 50\ \text{GB/s}}$$

取 `D = 8192`、`F = 32,768` 绘出耗时随 $Y$ 变化的折线图：

{% include figure.liquid path="assets/gpu/sharded-all-gather-cost.png" class="img-fluid" caption="<b>图：</b>随着内层轴 $Y$ 跨越的节点数增加，分片 AllGather 的理论通信耗时变化曲线。注意 $Y \le 8$ 区间处于水平平台期，跨出单节点后才开始按 $1/Y$ 线性下降。" %}

关键工程启示：单纯在节点内做 8 路模型并行（$Y = 8$）虽然将节点内归约加速了 8×，但并未缩短跨节点归约耗时；只有当模型并行跨越多个节点（$Y > 8$），外层数据并行才真正获得成倍的带宽红利。

{% enddetails %}

<p markdown=1 class="takeaway"><strong>黄金法则：</strong>在多维并行切分中，外层归约（如 DP/FSDP）的跨节点通信耗时严格按<strong>内层模型并行轴所跨越的节点数量</strong>成反比缩减。</p>

### 测验 4：集合通信

**问题 1 [单个 SU 内的 AllGather]：** 仅考虑包含 $M$ 个节点、每节点 $N$ 颗 GPU 的单个 SU。在执行一次总大小为 $B$ 字节的 AllGather 时，节点级交换机精确地入向（Ingress）和出向（Egress）了多少字节？顶层（Leaf/Spine）交换机呢？

{% details 点击查看解答 %}

**解答：** 分四步精确清点节点级 NVSwitch 的出入向字节数（每卡初始持有 $B/(MN)$）：

1. **GPU → 节点交换机（入向）**：$N$ 颗卡各发 $B/(MN)$，合计入向 $N \cdot \frac{B}{MN} = \frac{B}{M}$。
2. **节点交换机 → 上层交换机（出向）**：上行转发整节点的 $\frac{B}{M}$ 字节。
3. **上层交换机 → 节点交换机（入向）**：接收其余 $M-1$ 个节点的数据，共 $B \cdot \frac{M-1}{M}$。
4. **节点交换机 → GPU（出向）**：向本节点 $N$ 颗卡各自下发其缺失的 $B - \frac{B}{MN}$ 字节，合计出向 $N\left(B - \frac{B}{MN}\right) = NB - \frac{B}{M}$。

**节点交换机总计**：入向 $\frac{B}{M} + B\frac{M-1}{M} = B$，出向 $\frac{B}{M} + NB - \frac{B}{M} = BN$。受限于总出向，耗时 $T = \frac{BN}{N \cdot 450\text{e}9} = \frac{B}{450\text{e}9}$。

**上层（Leaf）交换机总计**：从 $M$ 个节点各收 $B/M$（总入向 $B$）；向 $M$ 个节点各发 $B(M-1)/M$（总出向 $B(M-1)$）。瓶颈在每个节点的 400 GB/s 链路，耗时：

$$T_{\text{AllGather}} = \frac{B \cdot (M - 1)}{M \cdot 400 \times 10^9}$$

{% enddetails %}

**问题 2 [单节点 SHARP AllReduce]：** 考虑一个包含 $N$ 颗 GPU 的单节点。使用 SHARP（网络内归约）执行总大小为 $B$ 字节的 AllReduce 时，节点级交换机精确地入向和出向了多少字节？

{% details 点击查看解答 %}

**解答：** 按 SHARP 四阶段逐项核算交换机侧流量：

1. **入向阶段 1**：$N$ 颗 GPU 各发 $B\frac{N-1}{N}$ $\implies$ 交换机入向 $B(N-1)$。
2. **出向阶段 2**：交换机将部分归约结果 $B/N$ 发回各卡 $\implies$ 交换机出向 $N \cdot \frac{B}{N} = B$。
3. **入向阶段 3**：各卡完成本地残余相加后发回 $B/N$ $\implies$ 交换机入向 $B$。
4. **出向阶段 4**：交换机多播其余 $N-1$ 份结果给每卡 $\implies$ 交换机出向 $N \cdot B\frac{N-1}{N} = B(N-1)$。

**精确总计**：交换机总入向 = 总出向 = $B(N-1) + B = \mathbf{BN}$ 字节。均摊到 $N$ 颗 GPU 的单卡带宽 $W_{\text{egress}}$，总耗时严格为 $T = \frac{BN}{N \cdot W_{\text{egress}}} = \frac{B}{W_{\text{egress}}}$。

{% enddetails %}

**问题 3 [跨节点 SHARP AllReduce]：** 考虑一个在单个 $N$ 卡节点上分片的数组 `bf16[D_X, F_Y]`。执行 `AllReduce(bf16[D, F_Y] { U_X })` 需要多长时间？假设启用网络内归约。如果扩展到超过单个节点，情况又会如何不同？

{% details 点击查看解答 %}

**解答：**

* **单节点内**：每个 $Y$ 分片独立执行 $X$ 路 SHARP AllReduce，分片大小为 $B/Y = 2DF/Y$。交换机总出入向流量为 $NB/Y$，因此耗时随 $Y$ 成反比缩减：

  $$T_{\text{comms}} = \frac{NB / Y}{N \cdot W_{\text{link}}} = \frac{2DF}{Y \cdot W_{\text{link}}}$$

* **跨越单节点（当 $Y \le N$）**：各 $Y$ 分片彼此独立、不能合并归约，全部 $Y$ 个分片仍需分别经由节点 IB 出口送出，因此节点对外必须发送完整的 $B = 2DF$ 字节（而非 $B/Y$），跨节点出口无加速。

{% enddetails %}

**问题 4 [Spine 层级的 AllReduce 代价]：** 考虑与上题相同的设定，但此时 $Y = 256$（因此沿 $X$ 的 AllReduce 发生在 Spine 层级）。该 AllReduce 需要多长时间？同样可以假设启用了网络内归约。

{% details 点击查看解答 %}

**解答：** 当内层轴 $Y = 256$ 完整铺满一整个 SU 时，外层沿 $X$ 的归约发生在 4 个 SU 之间的 Spine 层级。Spine 层为每个 SU 提供高达 **12.8 TB/s** 的上行出向带宽（4 SU 合计 51.2 TB/s），启用 SHARP 后最快耗时仅为：

$$T_{\text{comms}} = \frac{2DF}{12.8 \times 10^{12}}\ \text{s}$$

{% enddetails %}

**问题 5 [2 节点 AllGather 的精确代价]：** 精确计算在恰好 2 个节点上对 $B$ 字节执行 AllGather 的耗时。*请务必计算精确值而非近似值，并同时考虑节点内与跨节点两部分的开销。*

{% details 点击查看解答 %}

**解答：** 分别代入节点内（$N=8$）与跨节点（$M=2$）的精确公式：

* **节点内（NVLink）**：$T_{\text{node}} = \frac{8 - 1}{8} \cdot \frac{B}{450 \times 10^9} = \frac{B}{\mathbf{514\ GB/s}}$。
* **跨节点（2 节点 IB）**：$T_{\text{cross-node}} = \frac{2 - 1}{2} \cdot \frac{B}{400 \times 10^9} = \frac{B}{\mathbf{800\ GB/s}}$。

由于 $T_{\text{node}} > T_{\text{cross-node}}$，**瓶颈反而倒挂回节点内部**！这正是 DeepSeek-V3 等超大规模训练任务刻意选择 **2 路数据并行（2-way DP）** 的重要数学动因。

{% enddetails %}

---

## <span class="step-badge">04</span> GPU 上 LLM 扩展的屋顶线模型

本节是[第 5 部分：TPU 训练并行化](../training/)的 GPU 姊妹篇。我们围绕 Transformer 的核心计算大户——MLP 块——对比各并行维度下的计算耗时 $T_{\text{math}}$ 与通信耗时 $T_{\text{comms}}$，求解算力受限（$T_{\text{math}} > T_{\text{comms}}$）的精确临界条件：

$$\text{MLP}(x) \equiv x[B, D] *_D W_{\text{in}}[D, F] \cdot_F W_{\text{out}}[F, D]$$

其中 $B = \text{batch size} \times \text{sequence length}$ 表示**全局 token 数**，数据精度默认 bf16（2 字节/元素），单卡峰值算力记为 $C$，有效集合通信带宽记为 $W_{\text{collective}}$（节点内取单卡出向带宽，跨节点取节点出向带宽）。

#### 三代旗舰 GPU 通信与屋顶线速查表（bf16）

| 平台 | 每节点 GPU 数 | 峰值算力 $C$ (bf16) | 节点内 $W_{\text{GPU}}$ | 跨节点 $W_{\text{node}}$ | 节点内临界比 $C/W_{\text{GPU}}$ | 跨节点临界比 $C/W_{\text{node}}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **H100 (8×)** | 8 | 990 TFLOPs/s | 450 GB/s | 400 GB/s | **2200** | **2475** |
| **B200 (8×)** | 8 | 2250 TFLOPs/s | 900 GB/s | 400 GB/s | **2500** | **5625**（严重恶化） |
| **GB200 NVL72** | 72 | 2250 TFLOPs/s | 900 GB/s | 3600 GB/s | **2500** | **625**（瓶颈倒挂回节点内！） |

> 下文数值示例默认以 **H100** 为基准；公式对 B200 与 GB200 NVL72 完全通用，只需替换对应行的 $C$ 与 $W$。

---

### 数据并行（DP / ZeRO / FSDP）

无论是纯数据并行（反向梯度 AllReduce），还是 ZeRO-3 / FSDP（反向权重 AllGather + 梯度 ReduceScatter），在不启用 SHARP 时反向阶段的通信总量完全等价：

<div markdown=1 class="formula-card">
<p class="box-label">逐步推导 · 数据并行 / FSDP 临界局部 Batch Size</p>

沿大小为 $X$ 的数据并行轴切分全局 token 数 $B$，考察单层 MLP（含 $W_{\text{in}}[D, F]$ 与 $W_{\text{out}}[F, D]$ 共 $2DF$ 个参数）的反向传播：

1. **反向计算时间 $T_{\text{math}}$**：2 个权重矩阵 × 每矩阵反向计算量为前向的 2 倍（求激活梯度 $dX$ 与权重梯度 $dW$）× 每次乘加 2 FLOPs，均分到 $X$ 颗 GPU：

   $$T_{\text{math}} = \frac{2 \cdot 2 \cdot 2 \cdot BDF}{X \cdot C} = \frac{8BDF}{X \cdot C}$$

2. **反向通信时间 $T_{\text{comms}}$**：bf16 权重总大小 $2 \cdot (2DF) = 4DF$ 字节，执行 1 次 AllGather（权重）+ 1 次 ReduceScatter（梯度）共传输 $2 \times 4DF = 8DF$ 字节（与梯度 AllReduce 等价）：

   $$T_{\text{comms}} = \frac{2 \cdot 2 \cdot 2 \cdot DF}{W_{\text{collective}}} = \frac{8DF}{W_{\text{collective}}}$$

3. **令 $T_{\text{math}} > T_{\text{comms}}$，两边消去公共因子 $8DF$**：

   $$\frac{B}{X \cdot C} > \frac{1}{W_{\text{collective}}} \implies \mathbf{\frac{B}{X} > \frac{C}{W_{\text{collective}}}}$$

代入 **H100** 参数（$C = 990\ \text{TFLOPs/s}$）：
* **节点内（$W = 450\ \text{GB/s}$）**：每卡局部 batch size 需满足 $B/X > 990\text{e}12 / 450\text{e}9 = \mathbf{2200\ \text{tokens/GPU}}$。
* **跨节点 SU / Spine（$W = 400\ \text{GB/s}$）**：需满足 $B/X > 990\text{e}12 / 400\text{e}9 = \mathbf{2475\ \text{tokens/GPU}}$（远高于 TPU 三轴全开时的 850 tokens/芯片！）。

</div>

* **真实集群对照**：
  * **LLaMA-3（16,000 × H100）**：若仅用纯 DP，全局 batch size 须达 $16000 \times 2475 \approx \mathbf{40M\ tokens}$，而实际训练仅使用 **16M tokens**（必须靠跨节点模型并行摊薄）。
  * **DeepSeek-V3（2048 × H800）**：H800 的 NVLink 带宽被削减至 300 GB/s，节点内纯 DP 阈值即高达 $990\text{e}12 / 300\text{e}9 = \mathbf{3300\ \text{tokens/GPU}}$（2048 卡对应 ~6.7M tokens，远超其早期 4M batch）。
  * **SHARP 影响**：纯 DP 开启 SHARP 理论上使阈值减半，但实测 ~30% 提速仅勉强抵消实际带宽折损，且超大规模训练鲜用纯 DP，实践中几乎无关痛痒。

* **MoE 模型的 $E/k$ 倍恶化**：设每层共有 $E$ 个专家、每个 token 激活 $k$ 个专家，则计算量乘以 $k$，而待同步的全量权重/梯度乘以 $E$：

$$T_{\text{math}} = \frac{8 \cdot k \cdot BDF}{X \cdot C}, \qquad T_{\text{comms}} = \frac{8 \cdot E \cdot DF}{W_{\text{collective}}} \implies \mathbf{\frac{B}{X} > \frac{E}{k} \cdot \frac{C}{W_{\text{collective}}}}$$

  以 OpenAI 开源 OSS 模型（$k = 4, E = 128$）为例，跨节点阈值暴涨 32 倍至 $32 \times 2475 = \mathbf{79{,}200\ \text{tokens/GPU}}$，纯数据并行彻底不可行！

* **极小路数跨节点 DP 的精确红利（如 $X = 2$ 节点）**：保留精确因子 $\frac{X - 1}{X}$（设 $X$ 为节点数，总卡数 $N = 8X$，记 $\alpha = C / W_{\text{collective}}$）：

$$T_{\text{math}} = \frac{8BDF}{N \cdot C}, \qquad T_{\text{comms}} = \frac{8DF \cdot (X - 1)}{X \cdot W_{\text{collective}}} \implies \frac{B}{N} > \alpha \cdot \frac{X - 1}{X}$$

  当 $X = 2$ 时，临界局部 batch size 直接腰斩至 $2475 \times \frac{1}{2} = \mathbf{1237\ \text{tokens/GPU}}$——这是大型集群偏爱 2 路数据并行的重要原因。

<p markdown=1 class="takeaway"><strong>核心要点：</strong>H100 上 DP/FSDP 保持算力受限约需 <strong>~2500 tokens/GPU</strong>（8 卡 B200 跨节点升至 5625）；MoE 模型按 $E/k$ 成倍放大；极小路数（如 2 路）DP 可享 $(X-1)/X$ 显著折扣。</p>

---

### 张量并行（Tensor Parallelism，TP）

张量并行沿隐藏维 $F$ 切分 MLP 权重（大小为 $Y$），前向传播需执行 1 次输入激活 AllGather 与 1 次输出激活 ReduceScatter（反向对称）：

<div markdown=1 class="formula-card">
<p class="box-label">逐步推导 · 张量并行最大有效路数 $Y$</p>

1. **前向计算时间**：2 个矩阵乘共 $4BDF$ FLOPs 均分到 $Y$ 颗卡：

   $$T_{\text{math}} = \frac{2 \cdot 2 \cdot BDF}{Y \cdot C} = \frac{4BDF}{Y \cdot C}$$

2. **前向通信时间**：bf16 激活张量 $x[B, D]$ 占 $2BD$ 字节，AG + RS 合计传输 $4BD$ 字节：

   $$T_{\text{comms}} = \frac{2 \cdot 2 \cdot BD}{W_{\text{collective}}} = \frac{4BD}{W_{\text{collective}}}$$

3. **令 $T_{\text{math}} > T_{\text{comms}}$，两边消去公共因子 $4BD$**：

   $$\frac{F}{Y \cdot C} > \frac{1}{W_{\text{collective}}} \implies \mathbf{Y < \frac{F \cdot W_{\text{collective}}}{C}}$$

代入 **H100** 参数：
* **节点内**：$Y < F / 2200$；**跨节点**：$Y < F / 2475$。
* 以 LLaMA-3（$F = 28{,}000$）为例：理论上限 $28000 / 2475 \approx 11.3$ 路，工程上自然对齐单节点 **8 路 TP**。
* **跨越恰好 2 个节点（$Y = 16$）时的精确红利**：跨 2 节点集合通信享 $(2 - 1)/2 = 1/2$ 折减，折算跨节点通信量按跨出单节点的卡数 $(Y - 8)$ 缩减后条件放宽为 $F > 2475 \cdot (Y - 8)$（理论上界约 19 路），因此工程上至多扩展到 **16 路（2 节点）TP**。

</div>

<p markdown=1 class="takeaway"><strong>核心要点：</strong>前馈隐藏维为 $F$ 的模型沿 $Y$ 路做 TP 会在 $Y > F/2475$ 时撞上通信墙，实践中几乎总是将 TP 锁定在<strong>单个 NVLink 域内（8 路；GB200 NVL72 可大幅放宽）</strong>，极限不超过 2 节点（16 路）。</p>

---

### 专家并行（Expert Parallelism，EP）

为破解 MoE 数据并行的 $E/k$ 诅咒，可沿专家维度切分权重 `W_in[E_Z, D, F]`，代价是在每个 MLP 前后引入 2 次稀疏 **AllToAll**（将激活路由至目标专家及回传）：

<div markdown=1 class="formula-card">
<p class="box-label">逐步推导 · 跨节点专家并行的两大可行工作域</p>

当专家并行轴 $Z$ 跨越多个 8 卡节点时，结合前文跨节点稀疏 AllToAll 因子 $\frac{Z-8}{Z}\min\left(\frac{8k}{Z}, 1\right)$：

$$T_{\text{math}} = \frac{4 \cdot B \cdot k \cdot D \cdot F}{Z \cdot C}, \qquad T_{\text{comms}} = \frac{4 \cdot B \cdot D \cdot (Z - 8)}{W_{\text{node}} \cdot Z} \cdot \min\left(\frac{8 \cdot k}{Z}, 1\right)$$

令 $T_{\text{math}} > T_{\text{comms}}$，两边消去 $\frac{4BD}{Z}$ 并记 $\alpha = C / W_{\text{node}}$（H100 为 2475），整理得：

$$k \cdot F > \alpha \cdot (Z - 8) \cdot \min\left(\frac{8k}{Z}, 1\right)$$

按 $\min(\cdot)$ 的两支分类，清晰分出**两大工程工作域**：

1. **小规模跨节点域（$k > Z/8$，取 1）**：要求 $F > \alpha \cdot \frac{Z - 8}{k}$。当单专家 $F$ 较小时（如 DeepSeek-V3），必须将路由限制在 1–2 个或受限节点范围内，避免跨过多节点。
2. **大 $F$ 无上限扩展域（$Z \gg 8k$，取 $8k/Z$）**：两边消去 $k$ 并利用 $\frac{Z - 8}{Z} \le 1$，化简为与 $Z$ 无关的充分条件：

   $$F > 8\alpha \cdot \frac{Z - 8}{Z} \implies \mathbf{F > 8 \cdot \alpha = 8 \cdot \frac{C}{W_{\text{node}}}}$$

   一旦单专家 $F > 8\alpha$（H100 约 $19{,}800$），即可将 EP 扩展至任意大（直至 $Z = E$ 全专家并行）！

</div>

<p markdown=1 class="takeaway"><strong>核心要点：</strong>若 $F < 8 \cdot C/W_{\text{node}}$，EP 通常只能跨越 1–2 个节点（或如 DeepSeek-V3 显式限制单 token 跨节点路由数）；若 $F > 8 \cdot C/W_{\text{node}}$，则可低开销地实施大规模跨节点 EP 直至 $E$ 路。</p>

---

### 流水线并行（Pipeline Parallelism，PP）

流水线并行将模型按层切分到 $N_{\text{stages}}$ 个阶段，仅需每隔若干层点对点传递微批次（Microbatch）激活。设分为 $N_{\text{MB}}$ 个微批次，每跳传输 $2BD / N_{\text{MB}}$ 字节，沿关键路径共经历 $(N_{\text{MB}} + N_{\text{stages}} - 2)$ 跳：

$$T_{\text{total PP comms}} = \frac{2BD}{W \cdot N_{\text{MB}}} \cdot (N_{\text{MB}} + N_{\text{stages}} - 2), \qquad T_{\text{per-layer comms}} \approx 1.5 \cdot \frac{2BD}{W \cdot N_{\text{layers}}}$$

由于分母除以总层数 $N_{\text{layers}}$，流水线并行的纯通信量比 DP/TP/EP 小了数个数量级——几乎“免费”。但它在工程上伴随三大硬约束：

1. **高代码复杂度**：难以自然融入自动并行编译器（如 XLA GSPMD）；为压低气泡引入的微批次调度与零气泡（Zero-Bubble）前反向交错编排极其复杂。
2. **与 ZeRO-3 / DP 存在根本冲突**：ZeRO-3 要求在**每个**微批次都重新 AllGather 权重，而微批次仅含 $B / N_{\text{MB}}$ 个 token，无法摊销通信开销（因此 PP 通常搭配 ZeRO-1 而非 ZeRO-3）。更关键的是，某阶段必须等到**最后一个微批次的反向传播结束**后才能启动梯度 AllReduce，留下大片难以掩盖的裸露通信：

{% include figure.liquid path="assets/gpu/pipeline-bubble.png" class="img-fluid" caption="<b>图：</b>2 阶段、2 微批次的流水线调度示例。F 为前向，B 为反向（约 2× 前向），G 为数据并行梯度 AllReduce——其耗时可能远超单个微批次的计算时间。" %}

3. **气泡、负载不均与关键路径传输延迟**：阶段间激活传输位于关键路径上，会进一步错开相邻阶段、放大流水线气泡：

{% include figure.liquid path="assets/gpu/pipeline-transfer.png" class="img-fluid" caption="<b>图：</b>标出阶段间激活传输延迟（红色块）的流水线时序图。传输耗时直接转化为额外的流水线气泡。" %}

> **工程警示（小消息延迟）**：正如实测带宽曲线所揭示，GPU 对中小张量往往连 50% 的标称带宽都难以跑满。因此即使理论公式允许大跨度 TP 或 EP，生产系统仍倾向将 TP/EP 尽量收紧在最少节点内，以压低延迟与小包开销。

---

### 真实集群案例：DeepSeek-V3 vs LLaMA-3

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>DeepSeek-V3（2048 × H800，稀疏 MoE）</h4>
    <ul>
      <li><strong>并行配置</strong>：<strong>64 路 EP</strong>（跨 8 节点）× <strong>16 路 PP</strong> × <strong>2 路 ZeRO-1 DP</strong>（<a href="https://arxiv.org/abs/2412.19437">技术报告</a>）。</li>
      <li><strong>Batch Size</strong>：稳态 $4096 \times 15360 = 62.9\text{M}$ tokens（~30k tokens/GPU），以匹配极高稀疏度（$k=8, E=256$）。</li>
      <li><strong>带宽精妙之处</strong>：64 EP × 16 PP = <strong>1024 路跨节点模型并行</strong>，将外层 2 路 DP 推至 Spine 层汇总超高并行带宽，同时再吃满 2 路归约的 $2/(2-1) = 2\times$ 有效带宽红利，成功将末尾 DP AllReduce 与最后几个流水线阶段重叠。</li>
    </ul>
  </div>
  <div markdown=1 class="compare-card">
    <h4>LLaMA-3 405B（16,000 × H100，稠密）</h4>
    <ul>
      <li><strong>并行配置</strong>：<strong>8 路节点内 TP</strong> × <strong>16 路 PP</strong> × <strong>128 路 ZeRO-1 DP</strong>。</li>
      <li><strong>Batch Size</strong>：全局 16M tokens（折合仅 <strong>~1k tokens/GPU</strong>），远低于单节点跨界 DP 的 2475 阈值。</li>
      <li><strong>带宽精妙之处</strong>：16 路 PP 使每个模型副本横跨 <strong>16 个节点</strong>，将外层 128 路 DP 的跨节点通信开销直接削减 <strong>16 倍</strong>（临界阈值降至 $2475 / 16 \approx 155$ tokens/GPU），轻松落入算力受限区间。</li>
    </ul>
  </div>
</div>

### GPU 上 LLM 扩展要点速览

<div markdown=1 class="intuition-box">
<p class="box-label">实战切分总配方（Cheat Sheet）</p>

1. **DP / FSDP（ZeRO-1/3）**：单卡需 ~2500 tokens（H100）才能算力受限；SHARP 在实践中收效甚微。
2. **张量并行（TP）**：原则上控制在单 NVLink 域内（8 路；GB200 NVL72 可大幅扩展），最多 2 节点（16 路）。
3. **跨节点模型并行是外层 DP 的倍增器**：PP + EP + TP 跨越多少个节点，外层 DP/FSDP 的有效跨节点带宽就放大多少倍。
4. **流水线并行（PP）**：能驾驭零气泡调度且 batch 足够掩盖末尾 DP 时效果极佳；通常配 **ZeRO-1**（避免 ZeRO-3 逐微批次重拉权重）。

**三类模型推荐起点**：
* **中小稠密模型**（大 batch）：激进 FSDP + 必要时配少量节点内 TP 或 PP。
* **超大稠密模型**：`1–2 节点 TP + 多节点 PP + 纯 DP / ZeRO-1`。
* **MoE 模型**：优先使用 EP 而非 TP；$F > 8 C/W_{\text{node}}$ 时可大胆大跨度跨节点 EP，否则将 EP 约束在 ~2 节点或限制每 token 跨节点路由数。

</div>

---

### 测验 5：LLM 屋顶线分析

**问题 1 [B200 屋顶线]：** 一套标准的 B200 DGX SuperPod（**不是 GB200 NVL72**）在节点内拥有 2 倍于 H100 的带宽（900 GB/s 出向），但在跨节点的横向扩展网络中带宽保持不变（仍为每节点 400 GB/s）（[来源](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-b200/latest/network-fabrics.html)）。B200 的峰值算力见前文表格。这会如何改变模型并行与数据并行的屋顶线？

{% details 点击查看解答 %}

**解答：** B200 的 bf16 峰值算力跃升至 $C = 2250\ \text{TFLOPs/s}$（H100 的 2.27×）：

* **节点内（$W_{\text{GPU}} = 900\ \text{GB/s}$，同步翻倍）**：临界比微升至 $2250\text{e}12 / 900\text{e}9 = \mathbf{2500}$（对比 H100 的 2200）。节点内 TP 上限变为 $Y < F / 2500$，变化轻微，8 卡节点内仍游刃有余。
* **跨节点（$W_{\text{node}} = 400\ \text{GB/s}$，原地踏步）**：临界局部 batch size 骤增至：

  $$\frac{C}{W_{\text{node}}} = \frac{2250 \times 10^{12}}{400 \times 10^9} = \mathbf{5625\ \text{tokens/GPU}}$$

  跨节点保持算力受限的难度暴涨超过 2.25 倍！这正是 NVIDIA 推出 72 卡大节点、节点出口达 3.6 TB/s 的 **GB200 NVL72 SuperPod**（[参考架构](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/network-fabrics.html#compute-fabric-576)）来扭转跨节点瓶颈的根本原因。

{% enddetails %}

**问题 2 [如何切分 LLaMA-3 70B]：** 考虑以 bfloat16 权重配合 fp32 Adam 优化器状态训练 LLaMA-3 70B 模型。

1. 仅仅为了把模型权重和优化器状态装进显存，至少需要多少颗 H100？
2. 假设我们要在 4096 颗 H100 上训练 15T tokens，且实现了 45% 的 MFU（Model FLOPs Utilization，模型算力利用率）。完整训练需要多长时间？
3. LLaMA-3 70B 的前馈层维度 `F = 28,672`，训练 batch size 约为 4M tokens。在不陷入通信受限的前提下，我们最多能做多少路模型（张量）并行？配合纯数据并行，我们能在 4k 颗芯片上保持算力受限地训练吗？换成 ZeRO-3 呢？如果再引入 8 路流水线并行呢？*提示：请同时检查通信开销与单卡显存容量。*

{% details 点击查看解答 %}

**解答：**

1. **最低显存下界**：按原文口径，bf16 权重占 2 B/param + fp32 Adam 一二阶动量占 8 B/param = 10 B/param（若另计 fp32 主权重需再 +4 B/param），合计 $70 \times 10^9 \times 10 = \mathbf{700\ GB}$。单颗 H100 显存 80 GB，至少需 $\lceil 700 / 80 \rceil = \mathbf{9}$ 颗 H100（向上对齐至少 **2 个 8×H100 节点**；此为不含梯度与激活的硬下界）。
2. **端到端训练时间**：

   $$\text{Total FLOPs} = 6 \cdot N \cdot D = 6 \times 70 \times 10^9 \times 15 \times 10^{12} = 6.3 \times 10^{24}\ \text{FLOPs}$$

   $$\text{Effective Throughput} = 4096 \times 990 \times 10^{12} \times 0.45 \approx 1.82 \times 10^{18}\ \text{FLOPs/s}$$

   $$T_{\text{train}} = \frac{6.3 \times 10^{24}}{1.82 \times 10^{18}} \approx 3.46 \times 10^6\ \text{s} \approx \mathbf{40\ \text{天}}$$

3. **并行策略逐步筛查**：
   * **最大 TP 路数**：节点内精确等效带宽 $450 \times 8/7 \approx 514\ \text{GB/s}$，临界比约 1926（原文取 1995），对应 $Y < 28672 / 1995 \approx 14.37 < 16$，不足以撑满 2 节点，因此实际最多采用 **8 路节点内 TP**。
   * **方案 A（8 TP + 512 纯 DP）— 显存溢出 ❌**：权重与优化器仅切分 8 份，每卡需占 $700 / 8 = 87.5\ \text{GB} > 80\ \text{GB}$，直接 OOM。
   * **方案 B（8 TP + 512 ZeRO-3）— 严重通信受限 ❌**：显存过关，但每卡局部 batch size 仅 $4 \times 10^6 / 4096 = \mathbf{976\ \text{tokens/GPU}}$，远低于跨节点临界阈值 2475（且 ZeRO-3 还需额外在前向拉取权重）。
   * **方案 C（8 TP + 8 PP + 64 DP/FSDP）— 完全可行 ✅**：8 路 PP 使模型副本横跨 **8 个节点**，将外层 Leaf 跨节点有效带宽放大 8 倍至 $8 \times 400 = \mathbf{3200\ GB/s}$！此时临界局部 batch size 骤降至：

     $$\frac{990 \times 10^{12}}{3200 \times 10^9} = \mathbf{309\ \text{tokens/GPU}} \ll 976\ \text{tokens/GPU}$$

     显存与算力受限条件同时满足！

{% enddetails %}

**问题 3 [Megatron-LM 超参数核算]：** 观察下面这张来自 [Megatron-LM 代码库](https://github.com/NVIDIA/Megatron-LM)的图表，其中展示了他们引以为傲的高 MFU 指标。

{% include figure.liquid path="assets/gpu/megatron-hparams.png" class="img-fluid" %}

注意所有配置中的序列长度均为 4096。对于其中的 16B、70B 和 314B 模型，每颗 GPU 的 token batch size 分别是多少？假设数据并行位于最外层轴且使用 bfloat16 精度归约，判断每个配置在理论上处于算力受限还是通信受限状态，并思考是否存在更优的配置方案？

{% details 点击查看解答 %}

**解答：** 先按 `全局序列数 × 4096 / 总 GPU 数` 核算每卡局部 token batch size：

* **16B**：$192 \times 4096 / 192 = \mathbf{4096\ \text{tokens/GPU}}$
* **70B**：$384 \times 4096 / 768 = \mathbf{2048\ \text{tokens/GPU}}$
* **314B**：$1536 \times 4096 / 3072 = \mathbf{2048\ \text{tokens/GPU}}$

若忽略模型并行跨节点的带宽放大，70B 与 314B 的 2048 tokens/GPU 似乎略低于 2475 的跨节点门槛。但核查它们的模型并行配置（TP × PP）：

* **70B** 采用 **16 路模型并行**（跨越 2 节点）$\implies$ 外层有效带宽翻倍，临界门槛降至 $\sim 2475 / 2 \approx \mathbf{1237\ \text{tokens/GPU}}$（原文约 ~1k）；
* **314B** 采用 **64 路模型并行**（跨越 8 节点）$\implies$ 外层有效带宽放大 8 倍，临界门槛骤降至 $\sim 2475 / 8 \approx \mathbf{309\ \text{tokens/GPU}}$（原文约 ~300）。

因此 **16B、70B、314B 三个配置均稳居算力受限区间**（且 314B 仍有进一步降低 batch size 或减少流水线深度的空间）。

{% enddetails %}

---

## <span class="step-badge">05</span> 致谢与延伸阅读

本章的撰写凝聚了多位深耕 GPU 底层系统与大规模集群专家的宝贵贡献：

* **Adam Paszke**：详述在 GPU 上编写高性能 kernel 的底层微架构挑战。
* **Swapnil Patil**：系统梳理 GPU 集群网络拓扑与分层带宽分析框架。
* **Stas Bekman**：指出真实生产环境中 GPU 实测通信带宽与纸面规格的显著差距。
* **Reiner Pope**：提炼 GPU 与 TPU 在硬件微架构层面的核心对比。
* **Frédéric Bastien**：对芯片微架构细节进行了深入审校。
* **Nouamane Tazi**：结合超大模型 GPU 训练实战经验完善屋顶线章节。
* **Sanford Miller**：厘清 NVIDIA 参考拓扑与真实超大规模数据中心部署的异同。

精选延伸阅读：

* [SemiAnalysis：NVIDIA Tensor Core 演进史（Volta 至 Blackwell）](https://semianalysis.com/2025/06/23/nvidia-tensor-core-evolution-from-volta-to-blackwell/)
* [SemiAnalysis：Blackwell 性能与 TCO 深度分析](https://semianalysis.com/2024/04/10/nvidia-blackwell-perf-tco-analysis/)
* [H100 DGX SuperPod 参考架构手册](https://docs.nvidia.com/dgx-superpod-reference-architecture-dgx-h100.pdf) 与 [GB200 SuperPod 网络架构文档](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/network-fabrics.html#compute-fabric-576)
* [Hot Chips 演讲：NVLink Switch 与 SHARP 深度解析](https://hc34.hotchips.org/assets/program/conference/day2/Network%20and%20Switches/NVSwitch%20HotChips%202022%20r5.pdf)
* [DeepSeek-V3 技术报告](https://arxiv.org/pdf/2412.19437)
* [How to Optimize a CUDA Matmul（Simon Boehm）](https://siboehm.com/articles/22/CUDA-MMM)
* [HuggingFace Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)
* [Making Deep Learning Go Brrrr From First Principles（Horace He）](https://horace.io/brrr_intro.html)
* [Cornell 大学：理解 GPU 架构教程](https://cvw.cac.cornell.edu/gpu-architecture)

---

## <span class="step-badge">A</span> 附录 A：GB200 会带来哪些变化？ {#appendix-a-how-does-this-change-with-gb200}

Blackwell 架构引入了带宽翻倍至 **900 GB/s** 的 NVLink 5。虽然独立的 B200 仍维持 8 卡节点，但将 B200 GPU 与 Grace CPU 深度整合的 **GB200 NVL72** 将全互联 NVLink 域扩张至 **72 颗 GPU**（架构上可扩展至 576 颗），从而同步改写了节点内与跨节点两端的屋顶线：

{% include figure.liquid path="assets/gpu/b200-node.png" class="img-small" caption="<b>图：</b>GB200 NVL72 机柜单元结构示意图：由 18 颗 NVSwitch Gen4 与 72 颗 B200 GPU 构成全互联 NVLink 5 域。" %}

* **节点内（NVL72 域内）**：虽然单卡带宽（900 GB/s）与单卡算力（2250 TFLOPs/s）几乎同比例翻倍、稠密 TP/DP 屋顶线变化不大（临界比 ~2500），但 **72 卡全互联域**使大规模 **MoE 专家并行（EP）** 与大跨度推理张量并行完全留在高速 NVLink 域内，彻底绕开了跨节点 AllToAll 悬崖。
* **跨节点（SuperPod 横向扩展）**：参照 NVIDIA 官方 [GB200 SuperPod 网络文档](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/network-fabrics.html#compute-fabric-576)：

{% include figure.liquid path="assets/gpu/gb200-superpod.png" class="img-fluid" caption="<b>图：</b>576 卡 GB200 DGX SuperPod 拓扑示意图，由 8 个 NVL72 机柜经高速 InfiniBand 胖树互联而成。" %}

单个 NVL72 机柜的节点出向带宽达到 $4 \times 18 \times 400\ \text{Gbps} / 8 = \mathbf{3.6\ TB/s}$（H100 的 **9×**）。即使扣除芯片算力翻倍的因素，跨节点临界比仍剧降约 **4×**：

$$\text{跨节点临界比:}\quad \frac{2250\ \text{TFLOPs/s}}{3600\ \text{GB/s}} = \mathbf{625}\ \ll\ \text{节点内临界比:}\quad \frac{2250\ \text{TFLOPs/s}}{900\ \text{GB/s}} = \mathbf{2500}$$

这意味着在 GB200 NVL72 集群上执行跨机柜归约时，真正的瓶颈反而首次转移到了 **节点内部（900 GB/s）** 而非跨机柜 InfiniBand 网络！

* **Grace Hopper / Grace Blackwell 与 NVLink-C2C**：GH200（1 H200 + 1 Grace CPU）与 GB200（2 B200 + 1 Grace CPU）通过全带宽 **NVLink-C2C** 芯片间互联直连 CPU 与 GPU，使任意 GPU 访问宿主机大容量内存（Host RAM）的带宽接近访问另一颗 GPU 的 HBM，极为适合将超大模型参数或优化器状态卸载（Offload）至 CPU 内存。

---

## <span class="step-badge">B</span> 附录 B：更多网络互联细节

### NVSwitch Gen3 微架构与三层带宽精准验算

下图展示了单颗 NVSwitch Gen3（NVLink 4）的内部结构：64 个 NVLink 4 端口（每端口 2 条物理通道）接入核心无阻塞大型交叉开关（Crossbar）；对比 TPU Pod 采用的光学电路交换机（OCS，通过微镜阵列动态重构拓扑）。

{% include figure.liquid path="assets/gpu/nvlink4.png" class="img-fluid" caption="<b>图：</b>单颗 NVLink 4 交换机（NVSwitch Gen3）的底层交叉开关微架构示意图。" %}

对 1024 卡 H100 SuperPod 每一层的“交换容量 vs 线缆带宽”做精确核对：

* **Node 层**：NVSwitch 总容量 $4 \times 1.6 = 6.4\ \text{TB/s}$；8 卡总注入 $8 \times 450\ \text{GB/s} = \mathbf{3.6\ TB/s}$（瓶颈在 GPU 端口）。
* **SU / Leaf 层**：32 节点 × 8 条 400 Gbps 链路 = $32 \times 400\ \text{GB/s} = \mathbf{12.8\ TB/s}$；8 台 Leaf 交换机下行半区容量 $8 \times 1.6 = \mathbf{12.8\ TB/s}$（精准匹配）。
* **Spine 层**：32 Leaf × 16 Spine × 2 条 400 Gbps 链路 = $\mathbf{51.2\ TB/s}$；16 台 Spine 全部 64 端口朝下，总容量 $16 \times 3.2 = \mathbf{51.2\ TB/s}$（精准匹配）。

折算至单卡：节点内 450 GB/s，SU 与 Spine 跨节点层级每卡 50 GB/s。

### GPU vs TPU 实测集合通信带宽对照

下方四张实测曲线直观展示了 GPU 与 TPU 在小到超大消息尺寸下的带宽爬坡特性——TPU 在远小于 GPU 的张量尺寸下即可迅速饱和物理链路带宽：

{% include figure.liquid path="assets/gpu/gpu-all-reduce-bw.png" class="img-fluid" caption="<b>图：</b>8×H100 节点内（关闭 SHARP）的 AllReduce 实测带宽曲线。" %}

{% include figure.liquid path="assets/gpu/tpu-all-reduce-bw.png" class="img-fluid" caption="<b>图：</b>TPU v5p 4×4×4 集群沿单条轴执行 AllReduce 的实测带宽曲线。" %}

{% include figure.liquid path="assets/gpu/gpu-all-gather-bw.png" class="img-fluid" caption="<b>图：</b>8×H100 节点内的 AllGather 实测带宽曲线。" %}

{% include figure.liquid path="assets/gpu/tpu-all-gather-bw.png" class="img-fluid" caption="<b>图：</b>TPU v5e 8×16 集群沿单条轴执行 AllGather 的实测带宽曲线。" %}

### 不规则（Ragged）AllToAll 代价近似公式验证

下图将正文使用的稀疏 AllToAll 近似公式 $\min(K/Z, 1) \cdot \frac{Z - 1}{Z}$ 与精确期望公式 $\left(1 - \left(\frac{Z - 1}{Z}\right)^K\right) \cdot \frac{Z - 1}{Z}$ 进行数值对比。除 $Z$ 极小外，两条曲线几乎完全重合：

{% include figure.liquid path="assets/gpu/all-to-all-approx.png" class="img-fluid" caption="<b>图：</b>随分片数 $Z$ 增大，不规则（Ragged）AllToAll 通信代价近似公式与精确期望公式的吻合度对比曲线。" %}
