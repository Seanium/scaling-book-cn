---
title: "如何对 TPU 程序做性能剖析（How to Profile TPU Programs）"
---

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">① 端到端编译链路</div>
    <p>理清 JAX 代码如何经由 StableHLO、HLO、LLO 降级为 TPU 机器码，明确高层改写、布局优化与 Pallas 核函数各自的作用边界。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">② XProf 三大核心视图</div>
    <p>掌握 Trace Viewer 时间线、Graph Viewer 计算图与 Memory Profile 显存曲线的联动排查流程，并建立与 GPU Nsight/PyTorch Profiler 的映射。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">③ 读懂 HLO 与 Tiling</div>
    <p>逐字段拆解 XLA 融合算子签名，看懂物理轴序、两级分块填充 <code>T(8,128)(2,1)</code> 与内存空间标记 <code>S(0)/S(1)</code>。</p>
  </div>
  <div class="guide-card accent-blue">
    <div class="guide-card-title">④ 屋顶线实测闭环</div>
    <p>将实测 Matmul 与 ReduceScatter 耗时逐项对照硬件 Roofline 理论下界，定位 GSPMD 分片失误并用约束修复 MFU。</p>
  </div>
</div>

前面八章一直在用纸笔和[屋顶线模型](../roofline/)做理论推演。这种分析能帮你快速框定系统性能上限，但真实工程中的瓶颈往往藏在编译器细节里：XLA 是否正确融合了算子？是否插入了隐式重排拷贝？集合通信是否被算力掩盖？本章带你系统掌握 **JAX / TensorBoard Profiler（XProf）** 的实操诊断方法，把理论核算与真机剖析闭环打通。

---

## <span class="step-badge">01</span> 从宏观视角看 TPU 软件栈

Google 为 TPU 提供了多层抽象接口，从高层的 JAX/NumPy 风格 API，到中间表示 HLO，再到底层的自定义核函数框架 Pallas。绝大多数性能优化仍在 JAX 层完成，但必须理解编译器中间层的语义，才能看懂 Profiler 暴露出来的现象。

### 编译降级流水线（JAX $\rightarrow$ 机器码）

```text
JAX (Python / NumPy 风格)
   │  jax.jit 追踪 (Trace)
   ▼
StableHLO（平台无关的 ML 中间表示）
   │  XLA 优化 Pass（算子融合、内存布局、分片推导）
   ▼
HLO（High-Level Optimizer IR — Profiler 中看到的算子层）
   │  缓冲区调度、脉动阵列编排、DMA 搬运指令生成
   ▼
LLO（Low-Level Optimizer IR — 面向 TPU 硬件原语）
   │  代码生成
   ▼
TPU 机器码（加载至指令内存 IMEM 执行）
```

以一段极简的矩阵乘法 JAX 程序为例：

```py
import jax
import jax.numpy as jnp

def multiply(x, y):
  return jnp.einsum('bf,fd->db', x, y)

y = jax.jit(multiply)(jnp.ones((128, 256)), jnp.ones((256, 16), dtype=jnp.bfloat16))
```

调用 `jax.jit` 后，JAX 会先追踪该函数生成平台无关的 [StableHLO](https://openxla.org/stablehlo)，再由 XLA 降级为 **HLO（High-Level Optimizer IR）** 并执行算子融合（fusion）、内存布局（layout）与分片等优化 Pass。最终在性能剖析报告中看到的就是优化后的 HLO（类似 LLVM 的线性代数计算图）<d-footnote>要直接导出任意编译后函数的 HLO 文本，可运行 `jax.jit(f).lower(*args, **kwargs).compile().as_text()`。</d-footnote>：

```c
ENTRY %main.5 (Arg_0.1: f32[128,256], Arg_1.2: bf16[256,16]) -> f32[16,128] {
  %Arg_1.2 = bf16[256,16]{1,0} parameter(1), metadata={op_name="y"}
  %convert.3 = f32[256,16]{1,0} convert(bf16[256,16]{1,0} %Arg_1.2),
  %Arg_0.1 = f32[128,256]{1,0} parameter(0), metadata={op_name="x"}
  ROOT %dot.4 = f32[16,128]{1,0} dot(f32[256,16]{1,0} %convert.3, f32[128,256]{1,0} %Arg_0.1), lhs_contracting_dims={0}, rhs_contracting_dims={1},
}
```

其中真正执行矩阵乘法的指令非常直观：

```c
ROOT %dot.4 = f32[16,128]{1,0} dot(f32[256,16]{1,0} %convert.3, f32[128,256]{1,0} %Arg_0.1), lhs_contracting_dims={0}, rhs_contracting_dims={1}
```

它将两个 `f32` 矩阵分别沿第 0 维与第 1 维收缩相乘（`bf16` 输入先经 `%convert.3` 提升为 `f32`）。

随后，XLA 会把 HLO 进一步降级为 **LLO（Low-Level Optimizer IR）**。LLO 直接面向 TPU 硬件，包含把缓冲区送入脉动阵列（MXU）、取回结果，以及调度 HBM/VMEM 间 **DMA（直接内存访问）** 的底层原语。最终 LLO 编译为机器码，加载进 TPU 指令内存（IMEM）执行。

<div class="compare-grid">
<div markdown=1 class="compare-card">
#### 第一优先：JAX / HLO 层调优
- 排查分片策略（`with_sharding_constraint`）、Batch Size、精度类型与显式重排。
- 80% 以上的严重性能退化源于错误分片、意外类型转换或未掩盖的集合通信。
</div>
<div markdown=1 class="compare-card">
#### 逃生舱门：Pallas 自定义核函数
- 当 XLA 无法融合特定访存模式（如 FlashAttention、自定义量化解包）时，可使用 [Pallas](https://jax.readthedocs.io/en/latest/pallas/tpu/details.html) 直接编写贴近 TPU VMEM/DMA 的自定义 kernel。
</div>
</div>

---

## <span class="step-badge">02</span> JAX Profiler（XProf）与工具生态对照

JAX 内置了多用途性能剖析模块 `jax.profiler`（底层为 XProf），可在程序运行时捕获算子级时间线、HLO 计算图与显存分配曲线。只需用上下文管理器包裹待测代码（务必调用 `block_until_ready()` 等待异步计算完成），即可将追踪日志导出至目录并在 TensorBoard 中打开（详细分步文档见 [JAX 官方指南](https://docs.jax.dev/en/latest/profiling.html#tensorboard-profiling)）：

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

{% include figure.liquid path="assets/img/xprof-overview.png" class="img-fluid" caption="XProf / TensorBoard Profiler 功能总览：涵盖时间线、HLO 计算图、显存曲线与算子统计。" %}

### TPU XProf vs GPU 剖析工具速查对照

如果你此前更熟悉 GPU（NVIDIA）的性能调优生态，可以按下面这张对照表快速建立工具映射：

| 诊断目标 | TPU（JAX / XProf） | GPU（PyTorch Profiler / Nsight Systems） | 关注的核心指标 |
| :--- | :--- | :--- | :--- |
| **算子执行时间线** | **Trace Viewer**（或导出 Perfetto） | **Nsight Systems (`nsys`)** / Chrome Trace | MXU 忙碌率、算子间隙、通信重叠（Overlap）、Host 喂数延迟 |
| **计算图与融合检查** | **Graph Viewer** + `compile().as_text()` HLO Dump | `torch.compile` Inductor IR / Nsight Compute Kernel | 是否正确融合、`copy`/retile 开销、分片后局部张量形状 |
| **显存占用与 OOM 排查** | **Memory Profile & Memory Viewer** | PyTorch Memory Snapshot (`_record_memory_history`) | 峰值 HBM、参数 vs 激活值占比、空闲显存余量 |
| **自定义底层 Kernel** | **Pallas**（面向 VMEM/DMA） | **Triton** / **CUDA**（面向 SRAM/Tensor Core） | VMEM/SRAM 访存复用率、脉动阵列/Tensor Core 算术强度 |

TensorBoard Profiler 中最核心的三个标签页：
1. **Trace Viewer（时间线视图）**：按微秒级时间轴展示 TPU 核心、通信链路与宿主机上实际发生的一切。
2. **Graph Viewer（计算图视图）**：可视化 HLO 计算图，看清数据流、算子融合边界与张量分片关系。
3. **Memory Profile 与 Memory Viewer（内存剖析与内存视图）**：追踪程序全生命周期的 HBM 占用与峰值构成。

> **实操资源**：可直接打开[这份 Perfetto 链接](https://ui.perfetto.dev/#!/?s=fa9f13b487bde622707c1a503f9227c34594760a)在线浏览简易 Transformer 的 Trace Viewer，或运行[配套 Colab](https://colab.research.google.com/drive/1_6krERgtolH7hbUIo7ewAMLlbA4fqEF8?usp=sharing) 亲自生成完整的 TensorBoard 剖析日志。

---

## <span class="step-badge">03</span> Trace Viewer：时间线阅读与四大瓶颈诊断

**Trace Viewer 是整个 Profiler 中最有价值的诊断入口。** 下图展示了一个经过 `jax.named_scope` 标注的简易 Transformer 时间线：

{% include figure.liquid path="assets/img/trace-viewer.png" class="img-fluid" caption="Trace Viewer 示例：顶部 XLA Ops 行显示 TPU 实际执行的 HLO 算子，下方各行对应 Python / named_scope 调用层级。" %}

### 三步读懂 Trace Viewer

1. **看单核即可定位全局模式**：SPMD 模式下所有 TPU 核心执行的指令高度一致，通常先聚焦 `TPU:0` 即可。
2. **自顶向下对应层级**：最上方 **XLA Ops** 轨道是 TPU 硬件真实执行的 HLO 算子；下方嵌套轨道由 `jax.named_scope`、`jax.named_call` 和 Python 调用栈自动还原，用来快速定位单个 Transformer 层内的 **Attention** 与 **MLP** 边界。
3. **点击算子联动源码与 Graph Viewer**：选中任意 XLA 算子，底栏会显示其精确耗时、对应的 Python 源码行号，以及直达 **Graph Viewer** 的跳转链接。

<p markdown=1 class="takeaway"><strong>高效导航快捷键：</strong>Trace Viewer 采用 FPS 游戏式键位——按 <code>W</code> / <code>S</code> 缩放时间轴，按 <code>A</code> / <code>D</code> 左右平移。熟练使用这四个键能将排查效率提升数倍。</p>

### 交互实验室：XProf Trace 四大典型瓶颈模式

在真实调优中，90% 的性能异常在 Trace Viewer 上都会呈现出四种高度典型的视觉指纹。切换下方实验室中的场景，对比 **MXU 计算轨道**、**ICI 通信轨道**与 **Host 调度轨道**的形态差异：

<div class="interactive-widget" data-widget="xprof-trace-lab"></div>

<div class="intuition-box">
<div class="box-label">Trace 诊断速查清单（Diagnostic Checklist）</div>

- **MXU 轨道密集无缝 + ICI 与计算高度重叠**：健康的计算受限状态（高 MFU），继续压榨需看 Roofline 理论比值或更细粒度的算子融合。
- **MXU 出现大块空白，同期 ICI 轨道被长条 `AllReduce`/`AllGather` 占满**：**通信受限（ICI-bound）**。核查 TP 路数是否过高、是否漏加 `with_sharding_constraint` 触发额外通信，或改用 ReduceScatter / AllGather 异步重叠。
- **时间线布满密密麻麻的短碎块（`fusion` / `copy` / `norm`），算子单次耗时极短**：**HBM 带宽受限或布局重排开销**。检查局部 Batch Size 是否落入内存受限区、是否产生隐式 `copy` retile，或考虑算子融合 / 权重量化。
- **每步之间存在长段全局空白，仅 Host CPU 轨道忙碌**：**宿主机瓶颈（Host-bound）**。通常是数据加载 pipeline、Python 同步阻塞（循环内频繁调用 `block_until_ready()` 或 host-to-device 传输）导致 TPU 饥饿。

</div>

---

## <span class="step-badge">04</span> 解剖 HLO 算子语法与内存分块布局（Tiling）

看懂 Trace Viewer 里的单个色块，关键在于能直接读懂它的 HLO 算子签名。以下面这个 `fusion.3` 算子为例：

```c
%fusion.3 = bf16[32,32,4096]{2,1,0:T(8,128)(2,1)S(1)} fusion(bf16[32,32,8192]{2,1,0:T(8,128)(2,1)S(1)} %fusion.32), kind=kCustom, calls=%all-reduce-scatter.3
```

### HLO 算子五段式拆解

| 语法片段 | 字段含义 | 工程解读要点 |
| :--- | :--- | :--- |
| `%fusion.3` | **算子名称（Op Name）** | `dot` 或 `fusion` 是一组融合运算，**最多包含 1 次矩阵乘法**以及若干附带的逐点 VPU 运算；`kind=kCustom` + `calls=%all-reduce-scatter.3` 表明它封装了自定义集合通信。 |
| `bf16[32,32,4096]` | **输出数据类型与局部形状** | 输出为单芯片局部视角下的 `bf16`（2 字节/元素）张量，形状 `[32, 32, 4096]`。要得到全局形状需乘以对应分片轴的并行度。 |
| `{2,1,0:T(8,128)(2,1)}` | **物理布局与分块（Layout & Tiling）** | 冒号前 `2,1,0` 定义物理存储轴序；冒号后 `T(...)` 定义硬件分块尺寸与填充（padding）方式。 |
| `S(1)` | **内存空间（Memory Space）** | `S(0)`（常省略）= **HBM**；`S(1)` = **VMEM**（高速片上 SRAM）；`S(2)`、`S(3)` = 其他专用内存空间。 |
| `bf16[32,32,8192]{...} %fusion.32` | **输入参数（Arguments）** | 指明上游生产者算子（`%fusion.32`）及其精确形状与布局，用于追踪数据流与检查隐式布局转换。 |

### 深入理解分块布局（Tiling）与填充膨胀

先看一个简单的二维数组：`f32[3,5]{1,0:T(2,2)}`。它描述了一个逻辑形状为 `[3, 5]` 的 `float32` 张量在线性物理内存中的排布方式：

{% include figure.liquid path="assets/img/tiling.png" class="img-fluid" caption="f32[3,5]{1,0:T(2,2)} 的物理排布：以 (2, 2) 分块按行主序存储，数组被填充至 [4, 6]。" %}

- **物理轴序 `{1,0}`**：从左到右表示**最次要维（most minor，内存中相邻连续）$\rightarrow$ 最主要维（most major）**。从右向左读 `0, 1` 对应逻辑形状 `[3, 5]`，即标准行主序。
- **分块与填充 `T(2,2)`**：数据按 `(2, 2)` 的 tile 切分，每个 tile 内部按行主序排列：`(0,0) -> (0,1) -> (1,0) -> (1,1)`。由于 3 和 5 都不是 2 的整数倍，张量会被零填充（pad）到 `[4, 6]`，显存占用膨胀为：

$$\text{内存膨胀倍数} = \frac{4 \times 6}{3 \times 5} = 1.6\times$$

再回到真实 TPU 上的 `bf16` 张量：`bf16[32,32,8192]{2,1,0:T(8,128)(2,1)S(1)}`。这里出现了**两级分块** `T(8,128)(2,1)`：
- **外层 `T(8,128)`**：对齐 TPU VPU/MXU 的 $8 \times 128$ 向量寄存器几何尺寸（详见[第 2 部分：TPU 架构](../tpus/)）。
- **内层 `(2,1)`**：专门面向 `bf16`（2 字节），将沿次主要维相邻的 2 个 `bf16` 打包在一起，确保每次内存加载严格对齐 4 字节（32-bit word）边界。

下图以缩小版的 `bf16[4,8]{1,0:T(2,4)(2,1)}` 直观展示了两级分块（不同色块代表 `(2,4)` 外层分块，红框代表 `(2,1)` 内层打包）：

{% include figure.liquid path="assets/img/tiling2.png" class="img-fluid img-small" caption="bf16[4,8]{1,0:T(2,4)(2,1)} 的两级分块示意：色块为 (2,4) 大块，红框为保证 4 字节对齐的 (2,1) 打包单元。" %}

<p markdown=1 class="takeaway"><strong>工程警示（Retile 开销）：</strong>如果张量维度不是 8 或 128 的倍数，Padding 会浪费 HBM 容量与带宽；更隐蔽的是，若上下游算子对布局偏好冲突，XLA 会在图内插入 <code>copy</code> 算子执行重新分块（retile / re-layout），在 Trace Viewer 中表现为额外的带宽耗时。<d-footnote>JAX 提供了<a href="https://docs.jax.dev/en/latest/notebooks/layout.html">实验性自动布局特性</a>：将输入布局设为 `AUTO`，`jax.jit` 编译完成后会返回 XLA 偏好的首选布局；按此布局显式加载输入张量即可消除入口处的冗余重排拷贝。</d-footnote></p>

---

## <span class="step-badge">05</span> Graph Viewer：透视复杂融合算子

单个 HLO 文本有时会嵌套数十个子指令。点击 Trace Viewer 中某个 `fusion` 算子的跳转链接进入 **Graph Viewer**，就能以有向无环图（DAG）的形式清晰看到内部数据流、广播、归约和分片关系：

{% include figure.liquid path="assets/img/graph-viewer.png" class="img-fluid" caption="XLA Graph Viewer：将复杂的 fusion 算子展开为清晰的子运算数据流图，悬停节点可查看源码定义位置。" %}

养成把 **Trace Viewer（耗时异常块）$\rightarrow$ Graph Viewer（内部结构）$\rightarrow$ 源码行号（悬停查看）** 三者串联排查的习惯，能极大缩短定位冗余重排、意外全收集（AllGather）或精度降级的时间。

---

## <span class="step-badge">06</span> 端到端实战：将真实 Transformer 剖面核对到屋顶线

下面我们直接剖析[配套 Transformer Colab](https://colab.research.google.com/drive/1_6krERgtolH7hbUIo7ewAMLlbA4fqEF8?usp=sharing)（或[在线 Perfetto Trace](https://ui.perfetto.dev/#!/?s=fa9f13b487bde622707c1a503f9227c34594760a)）在 **8 核 TPU v2（$4 \times 2$ 拓扑）** 上捕获的真实剖面。代码中提前用 `jax.named_scope` 对各模块做了清晰标注：

{% include figure.liquid path="assets/img/transformer-xprof.png" class="img-fluid" caption="模拟 Transformer 的完整 XProf Trace 视图，通过 jax.named_scope 清晰区分出 Attention 与 FFW 等子模块。" %}

> **实验环境说明**：Google Colab 已停止免费提供 TPU v2-8 切片。如需在真实 8 核设备上复现，可使用目前仍免费提供的 [Kaggle](https://www.kaggle.com/) TPU，或在 GCP 按需申请 8 核切片。<d-footnote>若仅想在玩具规模下验证分片逻辑，可在 CPU 上模拟 8 设备（要求 `jax >= 0.4.27`）：运行 `import jax; jax.config.update("jax_num_cpu_devices", 8)` 后 `print(jax.devices())`。但 CPU 模拟无法反映真实硬件的屋顶线性能。</d-footnote>

### 案例 A：FFW 升维矩阵乘（算力屋顶线核对）

放大查看 FFW 模块，聚焦升维投影（up-projection）对应的融合矩阵乘：

{% include figure.liquid path="assets/img/transformer-ffw.png" class="img-fluid" caption="放大查看 FFW 模块：升维投影为融合 Matmul，末尾紧跟一个小型 ReduceScatter 通信算子。" %}

从算子详情可读出单芯片局部张量形状：`bf16[8, 1024, 8192]` $\times$ `bf16[8192, 16384]` $\rightarrow$ `bf16[8, 1024, 16384]`。结合该实验 **4 路数据并行（DP）$\times$ 2 路模型并行（MP）** 的分片配置，还原出全局矩阵乘为：

$$X\;\texttt{bf16[32, 1024, 8192]} \;\times\; W_{\text{in}}\;\texttt{bf16[8192, 32768]} \;\longrightarrow\; \text{Tmp}\;\texttt{bf16[32, 1024, 32768]}$$

<div class="formula-card">
<div class="box-label">屋顶线核对 #1：FFW 升维 Matmul（8 核 TPU v2，单核算力 $23\text{ TFLOP/s}$）</div>

1. **瓶颈判定**：单个 DP 分片承载 $8 \times 1024 = 8192$ 个 token，算术强度远高于 TPU v2 临界点，稳居**计算受限（compute-bound）**区间。
2. **理论耗时下界**：

$$T_{\text{math}} = \frac{2 \times 32 \times 1024 \times 8192 \times 32768}{23 \times 10^{12} \times 8} \approx 95.6\text{ ms}$$

3. **实测对照**：Profiler 显示实测耗时 **$96\text{ ms}$** —— 与 $95.6\text{ ms}$ 几乎严丝合缝，说明该算子的 FLOPs 利用率（MFU）接近硬件极限！

</div>

### 案例 B：FFW 末尾通信（ICI 带宽屋顶线核对）

紧接在第二个矩阵乘末尾，有一个容易被忽略的短小 fusion 算子。点开查看其 HLO 签名：

```c
%fusion.1 = bf16[8,1024,4096]{2,1,0:T(8,128)(2,1)} fusion(bf16[8,1024,8192]{2,1,0:T(8,128)(2,1)} %fusion.31), kind=kCustom, calls=%all-reduce-scatter.1
```

在 Graph Viewer 中可以确认，它本质上是一次 **ReduceScatter** 集合通信：

{% include figure.liquid path="assets/img/reduce-scatter-xprof.png" class="img-fluid" caption="FFW 末尾小型 fusion 在 Graph Viewer 中的结构：对应一次跨 2 路模型并行的 ReduceScatter 通信。" %}

<div class="formula-card">
<div class="box-label">屋顶线核对 #2：2 路 ReduceScatter（TPU v2 $4 \times 2$ 拓扑，单跳双向 ICI 带宽 $1.2 \times 10^{11}\text{ B/s}$）</div>

1. **单芯片局部数据量**：全局张量字节数为 $2 \times 32 \times 1024 \times 8192\text{ B}$；由于 Batch 轴做了 4 路分片，每个芯片持有的局部张量大小为：

$$\text{Shard Bytes} = 2 \times 8 \times 1024 \times 8192 = 128\text{ MB}$$

2. **理论通信耗时**（2 路 MP 沿 2 核轴只需跳 1 跳）：

$$T_{\text{comms}} \approx \frac{128\text{ MB}}{1.2 \times 10^{11}\text{ B/s}} \approx 1.1\text{ ms}$$

3. **实测对照**：Profiler 显示实测耗时 **$1.13\text{ ms}$** —— 通信效率同样贴紧 ICI 硬件屋顶线。

</div>

### 案例 C：Attention 模块与自检练习

切到注意力（Attention）区块，下图选中了 Q 投影算子：

{% include figure.liquid path="assets/img/attn-xprof.png" class="img-fluid" caption="Attention 模块的 XProf 视图：选中了按注意力头维度做 Megatron 分片的 Q 投影算子。" %}

该 Q 投影权重矩阵 $W_Q$ 的形状为 $[d_{\text{model}} = 8192,\; n_{\text{heads}} = 32,\; d_{\text{qkv}} = 256]$，并沿注意力头维度采用了 Megatron 张量并行分片。你可以套用案例 A 的方法，动手算出 Q/K/V 投影与输出投影的理论耗时，再与 Perfetto 中的实测数字逐一核对。

### 案例 D：Memory Profile（显存剖析与 OOM 排查）

排查完计算与通信，最后进入 **Memory Profile** 查看程序运行全过程的 HBM 占用时间曲线——这是定位 OOM 与评估可扩张 Batch Size 的核心工具：

{% include figure.liquid path="assets/img/memory-viewer.png" class="img-fluid" caption="Memory Profile 视图：清晰展示模型参数占用约 7.5 GB HBM，仍有约 8.5 GB 空闲余量可供增大 Batch 或激活缓存。" %}

从图中一眼就能读出关键决策信息：模型参数消耗约 **7.5 GB**，当前仍有约 **8.5 GB** 空闲 HBM——说明显存并非瓶颈，完全可以在片上塞入更大的 Batch Size 或更长的上下文序列以进一步推高算术强度。

---

## <span class="step-badge">07</span> 实战练习

完成下面两道经典实战题，检验你“脱离源码、仅凭 Profiler 反推计算与修复分片”的硬核能力。

### 问题 1：盲读 Trace 与 HLO，反推全局计算与分片

打开[这份 Colab](https://colab.research.google.com/drive/1LfLO3OTr-_MWFPxUN36KJ3cqH0BcAoli?usp=sharing) 及下方对应的性能剖析图。**先不要看源码**，仅凭剖析图回答：
1. 图中哪些地方显得可疑？究竟发生了什么计算？
2. 每个算子分别在执行什么操作？
3. 涉及的矩阵**全局真实形状**是多少？采用了怎样的分片策略？

{% include figure.liquid path="assets/img/all-reduce-profile.png" class="img-fluid" caption="问题 1 性能剖析截图：包含一次 reduce、两个大型 fusion 与一次 all-reduce。" %}

{% details 点击展开解答 %}

这段剖面实际执行的是连续两次矩阵乘法，源码如下：

```py
def matmul(w1, w2, x):
  return jnp.einsum('wf,bf->bw', w2, jnp.einsum('fw,bw->bf', w1, x))
```

在 Trace 图中依次出现了一次 `reduce`、两个大型 `fusion` 以及一次 `all-reduce`。查看第一个大型 `fusion` 的 HLO 签名：

```c
%fusion.1 = bf16[4096]{0:T(1024)(128)(2,1)} fusion(bf16[4096,8192]{1,0:T(8,128)(2,1)} %param.1, bf16[8192]{0:T(1024)(128)(2,1)} %reduce.6), kind=kLoop, calls=%fused_computation.1
```

**逐步反推**：
1. **单芯片局部形状**：从输入输出可见，局部执行的是 `bf16[8192] * bf16[4096, 8192] -> bf16[4096]`（沿 `8192` 维收缩）。
2. **并行路数**：观察末尾的 `AllReduce`，其属性包含 {% raw %}`replica_groups={{0,16,32,48,64,80,96,112}, ...}`{% endraw %}，每组有 8 个设备，表明这里采用了 **8 路模型并行**。
3. **全局真实形状**：将局部形状还原到 8 路并行全局维度，得到：

$$\texttt{bf16[8, 8192]} \;\times\; \texttt{bf16[32768, 8192]} \;\longrightarrow\; \texttt{bf16[8, 32768]}$$

{% enddetails %}

### 问题 2：定位并修复 GSPMD 分片性能退化

运行[前文提到的 Transformer Colab](https://colab.research.google.com/drive/1_6krERgtolH7hbUIo7ewAMLlbA4fqEF8?usp=sharing)（可在 [Kaggle](https://www.kaggle.com/) 或 GCP 8 核 TPU 切片上执行）：
1. 按笔记本说明测出仅依赖 GSPMD 自动切分的朴素版 Transformer 基准耗时。
2. 拆解每个模块的实测耗时与理论屋顶线耗时，查明 GSPMD 实际推导出的分片方案哪里出了问题。
3. 使用 `jax.lax.with_sharding_constraint` 约束编译器的中间张量分片，重新剖析并计算优化后达到的最高 MFU。

<div class="intuition-box">
<div class="box-label">参考基准与自检清单</div>

- **历史参考基准**：初始版本约 **184 ms / 层**，修复分片约束后可降至 **67 ms / 层**。
- **新版 XLA 说明**：自本题编写以来 XLA 编译器本身已有大幅改进，如今初始版本已能跑到约 **90 ms / 层**，优化后可再提速约 **10 ms / 层**（降至约 **80 ms / 层**），依然非常值得亲手实践。
- **纯读图自检**：优化完成后，只看最终的 Profiler 截图，试着独立回答：
  1. 采用了什么并行分片策略？
  2. 批次大小（batch size）、$d_{\text{model}}$ 和 $d_{\text{ff}}$ 分别是多少？
  3. Attention 与 MLP 模块各自占总耗时的多大比例？
  4. 在硬件屋顶线极限下，每个算子理应占据多大比例的耗时？

</div>

<h3 class="next-section">第 9 部分到此结束。想深入探索 JAX 分布式与分片编程实战，请前往第 10 部分：<a href="../jax-stuff/">用 JAX 编程 TPU</a>。</h3>
