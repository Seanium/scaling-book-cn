---
title: "关于屋顶线的一切（All About Rooflines）"
description: "交互精学版：从内存墙（Memory Wall）与 BLAS 层次直觉出发，逐步推导屋顶线方程、log-log 几何性质、单卡 bf16/W8A16 矩阵乘法临界条件（B > 240 / 120）与跨卡网络屋顶线（D > 8755）。"
---

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">① 耗时上下界（计算与通信重叠）</div>
    <p markdown=1>执行时间夹在 $T_\text{lower}=\max(T_\text{math}, T_\text{comms})$ 与 $T_\text{upper}=T_\text{math}+T_\text{comms}$ 之间，最坏相差不超过 **2 倍**。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">② 算术强度与内存墙判据</div>
    <p markdown=1>每搬运 1 字节完成的 FLOPs 数。高于芯片临界点（TPU v5e MXU 约 **240**）即越过内存墙进入**计算受限**，否则受限于带宽。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">③ 单卡矩阵乘法（$B > 240$）</div>
    <p markdown=1>BLAS-1 点积强度锁死在 $0.5$，而 BLAS-3 矩阵乘法借片上缓存复用权重令强度 $\approx B$：单副本 token 数 $> 240$ 即吃满算力。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">④ 跨卡网络法则（看 $D$ 不看 $B$）</div>
    <p markdown=1>多卡沿收缩维 $D$ 切分时，跨网传输部分和 $2BF$；$B$ 与 $F$ 在分子分母严格抵消，瓶颈只由 $D > 8755$ 决定。</p>
  </div>
</div>

## <span class="step-badge">01</span> 时间都去哪儿了？内存墙、算力与重叠上下界

让我们从一个最根本的系统性能问题开始：**为什么某个算子跑了 50ms，而不是 50s 或 5ms？** 在现代加速器上运行任意算法，性能最终只受限于三项硬件物理资源：**计算吞吐（FLOPs/s）**、**数据搬运带宽（Bytes/s）**，以及**显存容量（Bytes）**。

<div markdown=1 class="intuition-box">
<p class="box-label">系统架构直觉 · 内存墙（Memory Wall）与计算/访存失衡</p>

现代 AI 加速器的核心矛盾，是计算机体系结构中经典的**内存墙（Memory Wall）**：片上矩阵计算单元（MXU / Tensor Core）的算力以指数级跃升，而片外高带宽显存（HBM）与跨卡互连的带宽增速远落后于算力。

- 当数据供给跟不上计算流水线时，计算单元陷入空闲停顿（pipeline stall），算子处于**通信 / 带宽受限（communication / bandwidth-bound）**状态；
- 只有当片上数据复用足够充分、计算时间盖过数据搬运时间时，系统才越过内存墙进入**计算受限（compute-bound）**状态，硬件算力得以满载释放。
</div>

任何深度学习算子的耗时都可拆解为计算与通信两大部分：

<div class="compare-grid">
<div markdown=1 class="compare-card">
#### 1. 数学计算（Computation）
深度网络本质上是大规模矩阵乘法，由浮点乘法与加法（FLOPs）构成。计算耗时为：

$$T_\text{math} = \frac{\text{Computation FLOPs}}{\text{Accelerator FLOPs/s}}$$

- **NVIDIA H100**：约 `9.89e14` bf16<d-footnote>bf16 是 <a href="https://en.wikipedia.org/wiki/Bfloat16_floating-point_format">bfloat16</a> 的简称，它是机器学习中常用的一种 16 位浮点格式。</d-footnote> FLOPs/s → 执行 `1e12` FLOPs 耗时 `1e12 / 9.89e14 = 1.01ms`。
- **TPU v6e**：约 `9.1e14` bf16 FLOPs/s → 执行 `1e12` FLOPs 耗时 `1e12 / 9.1e14 = 1.1ms`。<d-footnote>H100 和 B200 在实际使用中通常只能达到标称峰值 FLOPs 的 80%–85% 左右，而 TPU 在正常使用下可以更接近 95%。此外，这些芯片的定价各不相同，此处的对比并未按成本进行归一化。</d-footnote>
</div>
<div markdown=1 class="compare-card">
#### 2. 芯片内通信（HBM 带宽）
*在单颗芯片内部*，张量需在主显存（HBM）<d-footnote>NVIDIA 也将其称为“显存带宽（memory bandwidth）”。</d-footnote>与计算核心之间往返搬运：
- **NVIDIA H100**：[约 3.35 TB/s](https://www.nvidia.com/en-us/data-center/h100/)
- **TPU v6e**：[约 1.6 TB/s](https://cloud.google.com/tpu/docs/v6e)

#### 3. 芯片间通信（网络带宽）
*在多颗芯片之间*，分片张量需通过 **ICI、DCN 或 PCIe** 等不同速率的互连总线传输。片内与片间通信时间统一写为：

$$T_\text{comms} = \frac{\text{Communication Bytes}}{\text{Network/Memory Bandwidth Bytes/s}}$$
</div>
</div>

### 异步流水线重叠带来的耗时上下界

现代加速器配备独立的 DMA 引擎与网络收发硬件，因此通常情况下（并非所有算子都能做到），单芯片内的矩阵计算可以与 HBM 访存及片间通信**异步重叠（overlap）**。由此得到任意算子运行时间的下界与上界：

<div markdown=1 class="formula-card">
<p class="box-label">核心公式 · 重叠下界、串行上界与 2× 紧致性证明</p>

$$T_\text{lower} = \max(T_\text{math},\; T_\text{comms}), \qquad T_\text{upper} = T_\text{math} + T_\text{comms}$$

**为什么以 $T_\text{lower}$ 为分析基准最多只偏离 2 倍？** 记 $M = \max(T_\text{math}, T_\text{comms})$，显然 $0 \le T_\text{math} \le M$ 且 $0 \le T_\text{comms} \le M$，两式相加即得：

$$T_\text{lower} = M \;\le\; T_\text{actual} \;\le\; T_\text{math} + T_\text{comms} \;\le\; 2M = 2\,T_\text{lower}$$

等号 $T_\text{upper} = 2 T_\text{lower}$ 仅在 $T_\text{math} = T_\text{comms}$（恰好位于临界平衡点）且完全无法重叠时取到。工程上通常以 $T_\text{lower}$ 作为优化目标——代数形式简洁，且通过双缓冲（double buffering）与通信异步化，实测耗时往往紧贴下界；需要更高精度时，再结合性能剖析（profiling）对非重叠段与固定开销建模。
</div>

拖动下方交互滑块，调节 $T_\text{math}$、$T_\text{comms}$ 与重叠比例，直观看清实际耗时如何被夹在 $T_\text{lower}$ 与 $T_\text{upper}$ 之间：

<div class="interactive-widget" data-widget="roofline-overlap"></div>

### 算术强度：用单一无量纲标尺判定瓶颈

在完美重叠假设下：
- 若 $T_\text{math} > T_\text{comms}$，硬件算力满载，称为**计算受限（compute-bound）**；
- 若 $T_\text{comms} > T_\text{math}$，计算单元等待数据，称为**通信受限（communication-bound）**<d-footnote>本书通篇将“通信受限（communication-bound）”、“comms-bound”、“访存受限（memory-bound）”和“带宽受限（bandwidth-bound）”作为同义词互换使用。</d-footnote>。

为了把“算法特性”与“硬件参数”解耦，我们定义**算术强度（Arithmetic Intensity，又称操作强度 Operational Intensity）**——每搬运 1 字节数据所执行的浮点运算次数（FLOPs/byte）：

<div markdown=1 class="formula-card">
<p class="box-label">核心公式 · 算术强度与硬件临界点逐步推导</p>

$$\text{Arithmetic Intensity} = \frac{\text{Computation FLOPs}}{\text{Communication Bytes}}$$

将 $T_\text{math} > T_\text{comms}$ 展开并移项，把算法相关的项集中到左侧，硬件规格集中到右侧：

$$\begin{aligned}
T_\text{math} > T_\text{comms}
&\iff \frac{\text{Computation FLOPs}}{\text{Accelerator FLOPs/s}} > \frac{\text{Communication Bytes}}{\text{Bandwidth Bytes/s}} \\[0.45em]
&\iff \frac{\text{Computation FLOPs}}{\text{Communication Bytes}} > \frac{\text{Accelerator FLOPs/s}}{\text{Bandwidth Bytes/s}} \\[0.45em]
&\iff \text{Intensity}(\text{Computation}) > \text{Intensity}(\text{Accelerator})
\end{aligned}$$

右侧的硬件比值 $I_\text{crit} = \text{Intensity}(\text{Accelerator}) = P_\text{peak} / \text{BW}$ 称为硬件的**峰值算术强度（临界算术强度，ridge point）**。
</div>

代入 **TPU v5e 的 MXU** 参数（峰值算力 `1.97e14` FLOPs/s，HBM 带宽 `8.2e11` Bytes/s）：

$$I_\text{crit}(\text{TPU v5e MXU}) = \frac{1.97 \times 10^{14}\ \text{FLOPs/s}}{8.2 \times 10^{11}\ \text{Bytes/s}} \approx \mathbf{240\ \text{FLOPs/byte}}$$

如果一个算子从 HBM 加载数据并在 MXU 上执行，只要算术强度低于 **240 FLOPs/byte**，就必然被 HBM 带宽卡住，无法释放峰值算力。

> **关键硬件细节（MXU vs VPU vs VMEM）：**
> 1. **MXU vs VPU**：上述 240 特指负责矩阵乘法的 **MXU（Matrix Multiply Unit）**。TPU 上还有负责逐元素（elementwise）和归约运算的 **VPU（Vector Processing Unit）**，其峰值算力低得多（例如 TPU v5p 的 VPU 每核约 `7e12` FLOPs/s，临界算术强度仅约 **3 FLOPs/byte**）。
> 2. **HBM vs VMEM**：上述 240 仅在数据从片外 **HBM** 加载时成立。正如[下一章](../tpus/)将详述的，如果能把参数或中间张量驻留在带宽高得多的片上 SRAM（**VMEM**）中，其有效屋顶线会大幅抬升。

### 反例剖析（BLAS-1）：为什么向量点积永远无法越过内存墙？

考虑两个 bf16 长度 $N$ 向量的点积 `x • y: bf16[N], bf16[N] → bf16[1]`：
- **访存字节数**：读取 $x$ 占 $2N$ 字节，读取 $y$ 占 $2N$ 字节，写回标量结果占 $2$ 字节，总计 $4N + 2$ 字节；
- **浮点运算数**：$N$ 次逐元素乘法加上 $N - 1$ 次求和加法，总计 $2N - 1$ FLOPs。

$$\text{Intensity}(\text{dot product}) = \frac{2N - 1}{4N + 2} = \frac{2 - 1/N}{4 + 2/N} \xrightarrow{N \to \infty} \mathbf{\frac{1}{2}\ \text{FLOPs/byte}}$$

<div markdown=1 class="intuition-box">
<p class="box-label">系统架构直觉 · BLAS 1 / 2 / 3 的算术强度阶梯</p>

数值线性代数把基础算子按数据复用度分为三级（BLAS Levels）：
- **BLAS-1（向量-向量，如点积）**：$O(N)$ 计算 / $O(N)$ 访存 → 每个元素读进寄存器只做 1 次乘加即丢弃（零复用），算术强度恒为常数 **$O(1)$**（此处为 $0.5$）。即便点积实际运行在临界点仅约 3 的 VPU 上，依然严重受限于带宽。
- **BLAS-2（矩阵-向量，即 $B = 1$ 的矩阵乘）**：$O(DF)$ 计算 / $O(DF)$ 访存 → 权重每个元素只用一次，算术强度仍为 **$O(1)$**（bf16 下约 $1$）。
- **BLAS-3（矩阵-矩阵，即 $B > 1$ 的批处理矩阵乘）**：$O(BDF)$ 计算 / $O(BD + DF + BF)$ 访存 → 借助片上缓存对权重进行 $B$ 次复用，算术强度跃升至 **$O(B)$**，从而一举跨过内存墙！
</div>

---

## <span class="step-badge">02</span> 屋顶线可视化：双对数坐标下的斜率、截距与双带宽平移

为了直观呈现带宽天花板与算力天花板的权衡，我们绘制**屋顶线图（Roofline Plot）**：横轴为算法的算术强度 $I$（FLOPs/byte），纵轴为硬件可达到的理论峰值吞吐 $P(I)$（FLOPs/s），且双轴均取对数刻度（**log-log**）。

<div markdown=1 class="formula-card">
<p class="box-label">逐步推导 · 屋顶线函数 $P(I)$ 与 log-log 几何性质</p>

**第 1 步：由 $T_\text{lower}$ 推导可实现吞吐 $P(I)$**

在完美重叠下，总耗时 $T_\text{lower} = \max(T_\text{math}, T_\text{comms})$，因此可实现的吞吐率（有效 FLOPs/s）为：

$$\begin{aligned}
P(I) &= \frac{\text{FLOPs}}{T_\text{lower}} = \frac{\text{FLOPs}}{\max\!\left(\dfrac{\text{FLOPs}}{P_\text{peak}},\; \dfrac{\text{Bytes}}{\text{BW}}\right)} \\[0.55em]
&= \min\!\left(\frac{\text{FLOPs}}{\text{FLOPs}/P_\text{peak}},\;\; \frac{\text{FLOPs}}{\text{Bytes}/\text{BW}}\right) = \min\!\big(P_\text{peak},\;\; \text{BW} \cdot I\big)
\end{aligned}$$

**第 2 步：两边取对数，解释“斜率 = 1”与“截距 = BW”**

对 $P(I) = \min(\text{BW} \cdot I,\; P_\text{peak})$ 两边取对数（$\log_{10}$ 或 $\ln$ 均可）：

$$\log P(I) = \min\!\Big(\underbrace{\mathbf{1} \cdot \log I + \log \text{BW}}_{\text{带宽受限斜线}},\;\; \underbrace{\log P_\text{peak}}_{\text{计算受限平顶}}\Big)$$

- **带宽受限区（$I < I_\text{crit} = P_\text{peak}/\text{BW}$）**：在 log-log 坐标系中是一条**斜率严格等于 1** 的直线；令 $I = 1\ \text{FLOPs/byte}$（即横坐标 $\log I = 0$），纵轴截距恰好是 $\log P(1) = \log \text{BW}$，也就是硬件带宽本身！
- **计算受限区（$I \ge I_\text{crit}$）**：进入斜率为 **0** 的水平直线 $\log P_\text{peak}$。到达拐点后，算力已经 100% 饱和，继续增加带宽或提高算术强度都不会再提升吞吐。

**第 3 步：双带宽屋顶线（Dual-Bandwidth Roofline）的平移规律**

若把可用带宽从 $\text{BW}_1$ 提升到 $\text{BW}_2$（例如从 HBM 迁入片上 VMEM，或升级显存/互连硬件），斜率仍为 1，整条带宽斜线**向上平移 $\log(\text{BW}_2 / \text{BW}_1)$**，拐点则从 $I_1 = P_\text{peak}/\text{BW}_1$ **向左移动**至 $I_2 = P_\text{peak}/\text{BW}_2$：
- **$I < I_2$（红色区）**：在两种带宽下均为带宽受限；
- **$I_2 \le I < I_1$（黄色区）**：仅在低带宽 $\text{BW}_1$ 下受限，升级到 $\text{BW}_2$ 后即跃升为计算受限；
- **$I \ge I_1$（绿色区）**：在两种带宽下均已触顶，带宽升级无增益。
</div>

{% include figure.liquid path="assets/img/roofline-improved.png" class="img-fluid" caption="<b>图 1：</b>双对数屋顶线图示例，展示两个不同算术强度的算法（Algo 1 和 Algo 2）在两种带宽（BW1 和 BW2）下的理论峰值吞吐。红色区域在两种带宽下均受限于带宽，浪费部分算力；黄色区域仅在较低带宽（BW1）下受限于带宽；绿色区域在所有带宽下均为计算受限——已跑满峰值 FLOPs/s，提升带宽或算术强度均不再带来收益。" %}

在下方交互双带宽屋顶线图中调节算法算术强度与两条带宽曲线，实时观察拐点左移与三色区域的切换：

<div class="interactive-widget" data-widget="roofline-dual-bw"></div>

因此，当算子落入带宽受限区（如 Algo 1）时，系统优化只有两条本质路径：
1. **沿横轴右移（提高算术强度 $I$）**：通过批处理、算子融合、权重量化提高每字节对应的计算量；
2. **沿纵轴抬坡（提高有效带宽 $\text{BW}$）**：利用更高层级的片上缓存（VMEM / SMEM / L2 Cache）减少 HBM 访问，或换用更高带宽硬件（BW1 → BW2）。

---

## <span class="step-badge">03</span> 矩阵乘法（BLAS-3）：逐步推导 $B > 240$ 黄金法则

现在考察深度学习最核心的算子——矩阵乘法 $X \cdot_D Y \to Z$，其中激活 $X \sim \text{bf16}[B, D]$，权重 $Y \sim \text{bf16}[D, F]$，输出 $Z \sim \text{bf16}[B, F]$。

<div markdown=1 class="formula-card">
<p class="box-label">逐步推导 · 为什么是 $2BDF$ FLOPs 与 $2BD + 2DF + 2BF$ Bytes？</p>

**第 1 步：精确统计 FLOPs**

输出矩阵 $Z$ 有 $B \times F$ 个标量元素。每个元素 $Z_{i,j} = \sum_{k=1}^{D} X_{i,k} Y_{k,j}$ 是一次长度为 $D$ 的向量内积，需要 $D$ 次乘法和 $D - 1$ 次加法，即 $2D - 1$ 次 FLOPs。因此总计算量为：

$$\text{Total FLOPs} = BF(2D - 1) = 2BDF - BF \approx \mathbf{2BDF}$$

（当 $D \gg 1$ 时，$BF$ 项微不足道；详见[第 4 部分](../transformers/)。<d-footnote>严格来说，我们执行的是 $BF \times (2D - 1)$ 次 FLOPs，来自 $BDF$ 次乘法和 $BF(D-1)$ 次加法，但 $2BDF$ 已经足够精确。</d-footnote>）

**第 2 步：精确统计 HBM 访存字节数**

在 bf16 格式下，每个标量元素占 **2 字节**：
- 从 HBM 读取激活矩阵 $X[B, D]$：$2BD$ 字节；
- 从 HBM 读取权重矩阵 $Y[D, F]$：$2DF$ 字节；
- 将输出矩阵 $Z[B, F]$ 写回 HBM：尽管 MXU 内部以 fp32 精度累加，但写回 HBM 前通常会向下转型为 bf16，占 $2BF$ 字节。<d-footnote>尽管矩阵乘法的累加结果在技术上是 float32，但我们在将其写回 HBM 之前通常会向下转换为 bfloat16。</d-footnote>

总访存量 $= 2BD + 2DF + 2BF$ 字节。

**第 3 步：精确算术强度与 $B \ll D, F$ 渐近化简**

将分子与分母同除以 $2DF$，结构瞬间清晰：

$$\text{Intensity}(\text{matmul}) = \frac{2BDF}{2BD + 2DF + 2BF} = \frac{BDF}{BD + DF + BF} = \frac{B}{1 + \dfrac{B}{F} + \dfrac{B}{D}}$$

在现代 Transformer 中，单副本本地 token 批次通常 $B < 1024$，而隐藏层维度 $D, F > 8000$，因此 $\frac{B}{D} \ll 1$ 且 $\frac{B}{F} \ll 1$，分母趋近于 $1$：

$$\text{Intensity}(\text{matmul}) \approx \mathbf{B}$$

**第 4 步：套入硬件临界强度**

代入 TPU v5e 的临界强度 $240\ \text{FLOPs/byte}$：

$$\text{Intensity}(\text{matmul}) > \text{Intensity}(\text{TPU}) \implies B > \frac{1.97 \times 10^{14}}{8.20 \times 10^{11}} \approx \mathbf{240}$$
</div>

<p markdown=1 class="takeaway"><strong>黄金法则（Takeaway）：</strong>在大多数 TPU 上，要让一次 bfloat16 矩阵乘法达到计算受限，<strong>单副本（per-replica）的 token 批次大小需要大于 240</strong>（对于 NVIDIA H100 等 GPU，临界值略高，接近 <strong>295–300</strong>）。</p>

使用下方矩阵乘法交互模拟器调节 $(B, D, F)$，观察分母中 $B/D + B/F$ 修正项何时可忽略、何时显著抬高临界批次：

<div class="interactive-widget" data-widget="roofline-matmul"></div>

### 工程落地必须牢记的 4 个关键细微之处

<div class="compare-grid">
<div markdown=1 class="compare-card">
#### ① $B$ 是 Token 总数，而非序列条数
绝大多数屋顶线只取决于参与同一次线性投影的 **token 总数**，而不区分它们来自同一条长序列还是多条短序列。<d-footnote>请注意，这里的批次大小<em>并非</em>通常意义下以“序列条数”计量的 batch size。事实证明，大多数屋顶线只取决于 token 总数，而不管这些 token 属于同一条序列还是不同序列。</d-footnote>

*例*：在 2048 张 GPU 上运行 512 条长度为 4096 的序列 → 全局批次大小是 `512 × 4096 = 2M tokens`，而分摊到每份副本的本地批次大小为 **1k tokens**（远高于 295，稳稳处于计算受限区）。
</div>
<div markdown=1 class="compare-card">
#### ② 为什么强调“单副本（per-replica）”？
如果通过模型并行（model sharding）用 $M$ 颗芯片共同切分同一份权重副本，则总可用算力（FLOPs/s）与总 HBM 带宽（Bytes/s）会**同步放大 $M$ 倍**，硬件临界算术强度 $P_\text{peak}/\text{BW}$ 保持不变。因此 $B > 240$ 是针对**每一份独立模型权重副本**成立的。
</div>
<div markdown=1 class="compare-card">
#### ③ 片上分块（Tiling / Cache Blocking）的影响
执行大矩阵乘法 $(m, k)\cdot(k, n)$ 时，硬件无法一次性把整个矩阵塞进片上高带宽缓存（VMEM / SMEM / TMEM），必须像经典 CPU Cache Blocking 一样[拆分成小分块（tiles）](https://docs.jax.dev/en/latest/pallas/tpu/matmul.html#your-first-matrix-multiplication-kernel) $(b_m, b_k, b_n)$。这会导致部分分块被多次从 HBM 重载，总访存不再严格为 $O(N^2)$。

记块数 $t_m = m/b_m,\; t_n = n/b_n,\; t_k = k/b_k$：
- 总 FLOPs $= 2\,t_m t_n t_k \cdot b_m b_n b_k$；
- 总字节数 $= 2\,t_m t_n \big(t_k(b_m b_k + b_k b_n) + b_m b_n\big)$；
- 忽略写回末项并约去 $2\,t_m t_n t_k b_k$，得分块算术强度 $\dfrac{b_m b_n}{b_m + b_n}$，与整矩阵公式结构一致——若分块过小，同样会跌回带宽受限！
</div>
<div markdown=1 class="compare-card">
#### ④ 量化存储 + 片上反量化（W8A16）
与分析型数据库将列存数据以 **Parquet 压缩格式**写入慢速磁盘、读入内存后再解压计算的原理如出一辙：若将权重以 **int8** 压缩存在 HBM 中，加载到片上 SRAM 后即时反量化为 bf16 计算（即 W8A16），权重流量减半而算力上限不变，**临界批次直接腰斩至 $B > 120$**（详见下方练习 2 与练习 3）。
</div>
</div>

---

## <span class="step-badge">04</span> 网络通信屋顶线：跨卡切分时，为什么 $B$ 抵消而 $D$ 主宰一切？

前面讨论的全部是**单芯片内部**的 HBM 带宽屋顶线。但在大规模分布式训练与推理中，决定系统能否线性扩展的，往往是**跨芯片网络通信屋顶线**——即权重或激活分片在多颗芯片上的分布式矩阵乘法（详见[第 3 部分：分片](../sharding/)）。

来看一个精简却极富代表性的 2 卡案例：把 $X \sim \text{bf16}[B, D]$ 与 $Y \sim \text{bf16}[D, F]$ **沿收缩维 $D$ 均匀切分**到 2 颗芯片上。按分块矩阵乘法恒等式：

$$Z = X \cdot_D Y = \underbrace{X_{:,\; 0:D/2} \cdot Y_{0:D/2,\; :}}_{Z_0 \text{（在 TPU 0 上计算）}} + \underbrace{X_{:,\; D/2:D} \cdot Y_{D/2:D,\; :}}_{Z_1 \text{（在 TPU 1 上计算）}}$$

两颗芯片各自算完本地半程矩阵乘后，只需把得到的**部分和（partial sums）** `Z0`、`Z1`（各占 $\text{bf16}[B, F]$）通过片间网络互相拷贝并相加。假设单卡峰值算力 `1.97e14` FLOPs/s，双向通信中每个方向的拷贝带宽为 `4.5e10` Bytes/s：

<div markdown=1 class="formula-card">
<p class="box-label">逐步推导 · 2 卡 $D$ 维切分的网络屋顶线（$B$ 与 $F$ 为何精确抵消）</p>

**第 1 步：单卡计算耗时 $T_\text{math}$**

每颗芯片执行的收缩维度减半为 $D/2$，本地计算量为 $2 \cdot B \cdot (D/2) \cdot F = BDF$ FLOPs（忽略两份部分和相加所需的微小 $BF$ 次加法<d-footnote>我们这里忽略了将两个部分和相加所需的 FLOPs（即额外的一次 BF 加法），因为这几乎可以忽略不计。</d-footnote>）：

$$T_\text{math} = \frac{2BDF}{2 \cdot \text{Accelerator FLOPs/s}} = \frac{BDF}{1.97 \times 10^{14}}$$

**第 2 步：跨芯片通信耗时 $T_\text{comms}$**

每颗芯片需要向外发送一份完整的部分和张量 $\text{bf16}[B, F]$，字节数为 $2BF$（全双工链路同时双向收发，故直接除以单向带宽）：

$$T_\text{comms} = \frac{2BF}{\text{Network Bandwidth}} = \frac{2BF}{4.5 \times 10^{10}}$$

**第 3 步：跨芯片算术强度与 $B, F$ 抵消**

计算“单卡 FLOPs”与“单卡跨网发送字节”之比，**$B$ 和 $F$ 在分子分母中同时约去**：

$$\text{Intensity}(\text{2-chip matmul}) = \frac{BDF}{2BF} = \frac{\cancel{B}\cdot D \cdot \cancel{F}}{2\cancel{B}\cancel{F}} = \frac{D}{2}$$

**第 4 步：令 $T_\text{math} > T_\text{comms}$，解出临界隐藏维 $D$**

$$\frac{D}{2} > \frac{1.97 \times 10^{14}}{4.5 \times 10^{10}} \approx 4377.8 \implies \mathbf{D > 8755}$$
</div>

<div markdown=1 class="intuition-box">
<p class="box-label">系统架构直觉 · 对比单卡 HBM 屋顶线与跨卡网络屋顶线</p>

为什么单卡看 $B$，而 2 卡 $D$ 维切分看 $D$？关键在于**哪一项张量穿越了瓶颈总线**：
- **单卡 HBM 瓶颈**：穿越 HBM 总线的主体是**权重 $Y[D, F]$**（$2DF$ 字节），它与批次 $B$ 无关。因此增大 $B$ 可以把权重加载摊薄到更多计算中，算术强度正比于 $B$。
- **跨卡网络瓶颈**：穿越片间网络的是**激活部分和 $Z_i[B, F]$**（$2BF$ 字节）。计算量 $BDF$ 与通信量 $2BF$ 对 $B$ 和 $F$ 都是**一次齐次**的——把 $B$ 扩大 10 倍，计算和网络通信同步扩大 10 倍，比值纹丝不动！唯一能在不增加网络传输量的前提下提高计算量的维度，就是本地乘加归约深度 $D$。
</div>

拖动下方交互面板中的 $B, D, F$，亲自验证无论怎么拉大 $B$，网络通信比都不会改善，唯有拉大 $D$ 才能越过 `8755` 门槛：

<div class="interactive-widget" data-widget="roofline-network"></div>

### 本章硬件规格与屋顶线临界值速查表

| 硬件 / 通信层级 | 峰值算力（bf16） | 带宽（Bytes/s） | 临界算术强度（FLOPs/byte） | 关键说明 |
| :--- | :--- | :--- | :--- | :--- |
| **TPU v5e（MXU / HBM）** | `1.97e14` FLOPs/s<br>（int8: `3.94e14`） | `8.2e11`<br>（0.82 TB/s） | **~240**<br>（int8: **480**） | 本章主要推导基准 |
| **TPU v6e（MXU / HBM）** | `9.1e14` FLOPs/s | `1.6e12`<br>（1.6 TB/s） | **~569** | `1e12` FLOPs 耗时约 1.1ms |
| **NVIDIA H100 SXM（HBM）** | `9.89e14` FLOPs/s<br>（密集，非稀疏） | `3.35e12`<br>（3.35 TB/s） | **~295** | 规格表标称 `1.979e15` 含 2:4 稀疏 |
| **TPU v5p（VPU / HBM）** | `~7e12` FLOPs/s（每核） | — | **~3** | 逐元素/点积单元，仍远大于 0.5 |
| **2 卡片间网络（ICI 示例）** | `1.97e14` FLOPs/s（单卡） | `4.5e10`<br>（45 GB/s 单向） | **~4377**<br>（对应 $D > 8755$） | 片间带宽约为 HBM 的 1/18 |

---

## <span class="step-badge">05</span> 几道经典练习题（附完整推导与代码）

全书统一使用简化的 einsum 记号 $A \cdot_D B$ 表示两个张量沿 $D$ 维做乘加收缩<d-footnote>在此处及全书中，我们都会使用记号 $A \cdot_D B$ 来表示该乘法是在 $D$ 维度上进行收缩（contraction）。这是一种对 einsum 记法的简化借用。</d-footnote>。

### 练习 1 · int8 矩阵乘法（全量化为何临界 $B$ 不变？）

假设我们要以 **int8 精度**（每个参数 1 字节）而非 bf16（2 字节）执行矩阵乘法 $X[B, D] \cdot_D Y[D, F] \to Z[B, F]$。已知 HBM 带宽为 `8.2e11` bytes/s，int8 峰值算力为 `3.94e14` OPs/s（约为 bf16 的 2 倍）。请回答：
1. 需要从显存加载多少字节？需要写回显存多少字节？
2. 总共执行了多少次操作（OPs）？
3. 算术强度是多少？临界批次大小有何变化？
4. $T_\text{math}$、$T_\text{comms}$ 以及运行时间的合理下界和上界分别是什么？

{% details 点击展开解答 %}

1. **HBM 读写字节数**：int8 每个标量占 1 字节，因此加载输入 $X$ 与权重 $Y$ 共需 $BD + DF$ 字节，写回输出 $Z$ 需 $BF$ 字节。
2. **总操作数（OPs）**：与数值精度无关，依然是 $2BDF$ 次 OPs（只是硬件执行 int8 OPs/s 的吞吐翻倍）。
3. **算术强度与临界 $B$**：

$$\text{Intensity}(\text{int8 matmul}) = \frac{2BDF}{BD + DF + BF} = \frac{2B}{1 + \dfrac{B}{F} + \dfrac{B}{D}}$$

在 $B \ll D, F$ 时，算术强度约等于 $2B$（是 bf16 的 2 倍）。与此同时，硬件在 int8 模式下的临界算术强度因峰值算力翻倍也涨为 2 倍：

$$I_\text{crit}(\text{int8}) = \frac{3.94 \times 10^{14}}{8.2 \times 10^{11}} \approx 480\ \text{OPs/byte}$$

因此判定条件变为：

$$2B > 480 \implies \mathbf{B > 240}$$

**核心洞察**：虽然字节数减半让算术强度翻倍，但峰值算力也同步翻倍，二者抵消导致**临界批次大小依然是 240**（不过一旦吃满算力，绝对吞吐比 bf16 快了整整 2 倍！）。

4. **耗时估算与上下界**：

$$T_\text{math} = \frac{2BDF}{3.94 \times 10^{14}}, \qquad T_\text{comms} = \frac{BD + DF + BF}{8.2 \times 10^{11}}$$

合理下界为 $T_\text{lower} = \max(T_\text{math}, T_\text{comms})$，合理上界为 $T_\text{upper} = T_\text{math} + T_\text{comms}$。

{% enddetails %}

---

### 练习 2 · W8A16 混合精度（int8 权重 + bf16 激活与计算）

在实践中，我们常采用非对称量化：将**权重压缩存为 int8**，但保持**激活值和实际计算为 bfloat16**，即执行 `bf16[B, D] * int8[D, F] -> bf16[B, F]`。假设 bf16 峰值算力为 `1.97e14` FLOPs/s，HBM 带宽为 `8.2e11` bytes/s，在多大的批次大小 $B$ 下会进入计算受限区？

{% details 点击展开解答 %}

**硬件执行机制（片上反量化，On-the-fly SRAM Dequantization）**：权重 $Y$ 以 int8（1 字节/元素）从 HBM 读入高速片上缓存（VMEM / SMEM / 寄存器），随后在片上即时反量化为 bf16 送入 MXU/Tensor Core 计算——就像分析引擎从磁盘读取压缩的 Parquet 列文件，进内存后再解压计算，从而用廉价的片上算力换取宝贵的片外带宽。

**逐步代数推导**：
- **总 FLOPs**：仍执行 $2BDF$ 次 bf16 FLOPs；
- **总 HBM 字节数**：读取激活 $2BD$ + 读取 int8 权重 $DF$ + 写回激活 $2BF$ = $2BD + DF + 2BF$。

分子分母同除以 $DF$，得到精确算术强度：

$$\text{Intensity}(\text{W8A16}) = \frac{2BDF}{2BD + DF + 2BF} = \frac{2B}{1 + \dfrac{2B}{F} + \dfrac{2B}{D}}$$

在 $B \ll D, F$ 假设下，算术强度约为 **$2B$**。但由于计算仍在 bf16 单元中以 `1.97e14` FLOPs/s 执行，硬件临界强度保持 **$240$** 不变：

$$2B > 240 \implies \mathbf{B > 120}$$

**临界批次直接减半！** 只需对权重做 int8 量化（实现成本低、精度损失小），即便不改用 int8 计算单元，也能在中小 batch 推理场景下把达到满算力所需的 batch size 砍半（当然，如果进一步改用 int8 计算单元，吞吐上限还能再翻一倍）。

{% enddetails %}

---

### 练习 3 · 精确屋顶线曲线（小矩阵为何近乎翻倍才登顶？）

沿用练习 2（W8A16，TPU v5e）的设定，分别针对 **$F = D = 4096$** 和 **$F = D = 1024$** 绘制峰值 FLOPs/s 随 $B$ 变化的屋顶线图。**请使用精确的字节加载量，不要做 $B \ll D, F$ 近似。**

拖动下方交互探针，先直观对比 $D = F = 4096$ 与 $D = F = 1024$ 何时触及 `197 TF/s` 平顶，再展开查看精确解析推导、原书图像与完整 Python 代码：

<div class="interactive-widget" data-widget="roofline-q3"></div>

{% details 点击展开解答 %}

**精确临界批次解析推导**：

将 $F = D$ 代入练习 2 得到的精确 W8A16 算术强度，令其大于 TPU v5e 的临界强度 $I_\text{crit} = 1.97\times 10^{14} / 8.2\times 10^{11} \approx 240.24$：

$$\frac{2B}{1 + \dfrac{4B}{D}} > 240.24 \iff 2B > 240.24 + \frac{960.98\,B}{D} \iff B\left(2 - \frac{960.98}{D}\right) > 240.24 \iff B > \frac{120.12}{1 - \dfrac{480.49}{D}}$$

代入两组维度：
- **$D = F = 4096$**：$B_\text{crit} = \dfrac{120.12}{1 - 480.49/4096} \approx \mathbf{136.1}$（比近似值 120 略高约 13%）；
- **$D = F = 1024$**：$B_\text{crit} = \dfrac{120.12}{1 - 480.49/1024} \approx \mathbf{226.3}$（由于激活读写项 $4BD$ 相对权重 $D^2$ 占比大幅上升，临界批次相比 120 **几乎翻倍**！）。

> **附加代数洞见**：从分母 $1 - 480.49/D$ 可以直接看出，如果方阵宽度小到 $D \le 480$，该矩阵在 W8A16 下即便把 $B \to \infty$，算术强度上限也只有 $D/2 \le 240$——**永远无法仅靠增大 $B$ 进入计算受限区**！

所求图像如下：

{% include figure.liquid path="assets/img/roofline-plot-q3.png" class="img-fluid img-small" caption="<b>图 2：</b>W8A16 混合精度在 TPU v5e 上的精确屋顶线图（F=D=4096 对比 F=D=1024）。两种规模最终都能达到 197 TF/s 峰值，但更大的 D/F 会早得多抵达平顶；当 D=F=1024 时，临界批次大小几乎翻倍。" %}

生成该图的完整 Python 代码如下：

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

---

### 练习 4 · 批量独立权重矩阵（失去跨样本复用会怎样？）

如果我们要执行 $\text{int8}[B, D] \cdot_D \text{int8}[B, D, F] \to \text{int8}[B, F]$——即批次中的**每个样本各自乘以一个不同的权重矩阵**（批处理矩阵-向量乘，Batched GEMV）。这项操作的算术强度是多少？

{% details 点击展开解答 %}

分别统计总操作数与总 HBM 通信量：
1. **总 OPs**：执行 $B$ 个相互独立的 $[D] \times [D, F]$ 矩阵-向量乘，总计算量与单次 $[B, D] \times [D, F]$ 矩阵乘法相同，依然为 $2BDF$（第 4 部分会进一步讨论）。
2. **总通信量**：每个样本都必须单独加载一套 $[D, F]$ 权重，通信量从 $DF$ 暴涨至 $BDF$，总字节数为 $BD + BDF + BF$。
3. **算术强度**：

$$\text{Intensity} = \frac{2BDF}{BD + BDF + BF} = \frac{2}{1 + \dfrac{1}{F} + \dfrac{1}{D}} \approx \mathbf{2}$$

由于分母由 $BDF$ 主导，批次大小 $B$ 再次被约去——算子实质上退化成了 $B$ 个独立的 **BLAS-2（矩阵-向量乘）**，算术强度恒定锁死在常数 **2**！这意味着一旦失去跨样本的权重复用（例如高稀疏度 MoE 或逐请求独立 LoRA/权重场景），无论怎么增大 batch size，系统都永远处于严重的带宽受限状态。

{% enddetails %}

---

### 练习 5 · NVIDIA H100 SXM 显存屋顶线与“稀疏算力陷阱”

查阅 [NVIDIA 官方提供的 H100 SXM 规格表](https://www.nvidia.com/en-us/data-center/h100/)，计算 bfloat16 矩阵乘法在多大的批次大小下会变成计算受限。

*注意：规格表上标注的 Tensor Core FLOPs 数值是真实密集算力的 2 倍，因为那需要开启结构化稀疏（structured sparsity）才能达到。*

{% details 点击展开解答 %}

查表并避开“稀疏标注陷阱”：
- 官方规格表标注的 bfloat16 Tensor Core 算力为 `1.979e15` FLOPs/s，但带星号注明 **"with sparsity（启用 2:4 结构化稀疏）"**。
- 不启用稀疏时的真实**密集（dense）**峰值算力为它的一半：**`9.89e14` FLOPs/s**。
- HBM3 显存带宽为 **3.35 TB/s** = `3.35e12` bytes/s。

因此 H100 SXM 的临界算术强度（即 bf16 矩阵乘法临界批次）为：

$$B_\text{crit} = \frac{9.89 \times 10^{14}\ \text{FLOPs/s}}{3.35 \times 10^{12}\ \text{Bytes/s}} \approx \mathbf{295}$$

与 TPU v5e 的 240 处于同一量级——日常性能估算只需牢记 **TPU v5e ≈ 240、H100 ≈ 295** 即可。

{% enddetails %}

---

<h3 markdown=1 class="next-section">第 1 部分到此结束！想了解真实的 TPU 硬件如何处理 FLOPs、VMEM 缓存与芯片间通信，请前往第 2 部分：[点击这里](../tpus/)。</h3>
