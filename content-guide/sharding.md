---
title: "分片矩阵及其乘法（Sharded Matrices and How to Multiply Them）"
---

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">① 命名轴分片代数</div>
    <p>用设备网格 <code>Mesh</code> + 下标记号 <code>A[I<sub>X</sub>, J<sub>Y</sub>]</code> 与未归约后缀 <code>{U<sub>X</sub>}</code>，严格刻画张量在多设备上的划分与复制状态。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">② 分片矩阵乘法 4 大情形与 Roofline 临界值</div>
    <p>根据收缩维是否分片及非收缩维是否共享硬件轴，将分片矩阵乘法划分为 4 类，并给出每类通信-计算平衡的显式代数阈值。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">③ 4 大集合通信原语的完整推导</div>
    <p>从单向/双向环与 2D/3D 环面拓扑出发，逐步推导 AllGather、ReduceScatter、AllReduce 与 AllToAll 的带宽与延迟解析公式。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">④ 伴随对偶性与集合矩阵乘法重叠</div>
    <p>用克罗内克积证明 AllGather 与 ReduceScatter 互为转置（反向传播导数），并拆解分块流水化重叠（Collective Matmul）机制。</p>
  </div>
</div>

<div markdown=1 class="intuition-box">
<p class="box-label">核心前提 · 为什么分布式扩展归结为“分片矩阵乘法”</p>

在成千上万张 TPU 或 GPU 上训练大语言模型（LLM）时，逻辑上执行的计算图与单卡训练**完全相同**。唯一的根本差异在于：**参数与激活张量无法装入单张加速器的 HBM**，必须按块切分到多张设备上——这一操作称为**分片（sharding）**或**划分（partitioning）**。<d-footnote>值得一提的是，我们有时也会单纯为了提升速度而选择并行化。即便模型能够装入更少数量的芯片，扩展到更多芯片依然能带来更高的 FLOPs/s。例如，在推理阶段，我们有时明明可以在更小的拓扑上放下模型，却依然选择扩展到更大的拓扑以降低延迟；同样地，在训练阶段，我们也经常扩展到更多芯片以缩短单步训练时间（step time）。</d-footnote>

由于 LLM 几乎全部算力都消耗在矩阵乘法上，分布式扩展的核心问题就精确归结为：**为张量选择分片方案，确定由此触发的跨设备集合通信，并定量比较计算时间 $T_{\text{math}}$ 与通信时间 $T_{\text{comms}}$**。
</div>

---

## <span class="step-badge">01</span> 命名轴分片代数：张量布局的形式化描述

先看一个二维数组 $\mathbf{A}[I, J]$ 在 4 张 TPU 上分片的示例：

{% include figure.liquid path="assets/img/sharding-example.png" class="img-fluid" caption="<b>图：</b>形状为 <b>A</b>[I, J] 的示例数组被分片到 4 台设备上。两个逻辑维度分别沿 2 台设备均匀切分，记为 <b>A</b>[I<sub>X</sub>, J<sub>Y</sub>]，每张 TPU 持有总内存的 1/4。" %}

分片后的数组同时具有两种形状定义：

* **全局 / 逻辑形状（Global / Logical Shape）**：整个数组未切分时的逻辑维度，例如 `(4, 128)`。
* **设备局部形状（Device Local Shape）**：单张 TPU 的 HBM 中实际存储的分片维度，例如 `(2, 64)`（占全局字节数的 $1/4$）。

### 统一的分片表示法：Mesh + Sharding

我们采用**命名轴表示法（named-axis notation）**精确描述任意维数组在多设备上的块划分。该表示法由两部分组成：

<div markdown=1 class="formula-card">
<p class="box-label">分片规范的严格定义</p>

1. **设备网格（Device Mesh）**：将物理加速器组织为 2D 或 3D 网格，并为每个物理轴赋予轴名（如 `X`、`Y`、`Z`）。上图对应的网格记为：
   `Mesh(devices=((0, 1), (2, 3)), axis_names=('X', 'Y'))`，简写为 `Mesh({'X': 2, 'Y': 2})`。
2. **分片方案（Sharding）**：将网格轴名称作为下标附加到数组的逻辑轴上。例如 $A[I_X, J_Y]$ 表示逻辑维 $I$ 沿网格轴 $X$ 切分、逻辑维 $J$ 沿网格轴 $Y$ 切分。

**单卡局部形状与全网内存占比：**

$$\text{Local Shape}\big(A[I_X, J_Y]\big) = \left(\frac{|I|}{|X|},\ \frac{|J|}{|Y|}\right), \qquad \text{单卡内存占比} = \frac{1}{|X| \cdot |Y|}$$

</div>

> **随堂测验 1 [跨单轴二维分片]**：考虑数组 `fp32[1024, 4096]`，分片为 $A[I_{XY}, J]$，设备网格为 `{'X': 8, 'Y': 2}`。每台设备持有多少数据？在 H100 上（单卡 HBM 带宽 `3.4e12` B/s）从 HBM 加载该数组需要多长时间？

{% details 点击展开解答 %}

$A[I_{XY}, J]$ 将第一维 $I$ 同时沿网格轴 $X$ 和 $Y$ 进行分片，因此单卡局部形状为：

$$\left(\frac{|I|}{|X| \cdot |Y|},\ |J|\right) = \left(\frac{1024}{8 \times 2},\ 4096\right) = \text{fp32}[64, 4096]$$

每个 `fp32` 元素占 4 字节，因此单卡持有的字节数为：

$$4 \times 64 \times 4096 = 1{,}048{,}576\ \text{B} = 1\ \text{MiB}$$

理论 HBM 加载耗时为：

$$T_{\text{HBM}} = \frac{1 \times 10^6\ \text{B}}{3.4 \times 10^{12}\ \text{B/s}} \approx 294\ \text{ns}$$

不过由于单卡数据量极小，实际执行时间往往会被核函数启动等固定系统开销主导。

{% enddetails %}

### 2×2 网格上的分片布局全览

观察一个二维数组映射到 4 台设备（2×2 网格）上的各种合法与非法分片方式：

{% include figure.liquid path="assets/img/sharding-colored1.png" class="img-fluid img-small" caption="<b>完全复制 $A[I, J]$：</b>不带任何分片下标，每台设备均保存完整数组的一份副本。" %}

{% include figure.liquid path="assets/img/sharding-colored2.png" class="img-fluid img-small" caption="<b>单轴分片与部分复制 $A[I_X, J]$：</b>逻辑维 $I$ 沿网格轴 $X$ 切分，逻辑维 $J$ 未切分；由于下标不含 $Y$，各分片沿网格轴 $Y$ 保持复制。" %}

{% include figure.liquid path="assets/img/sharding-colored3.png" class="img-fluid img-small" caption="<b>二维联合分片 $A[I_X, J_Y]$：</b>逻辑维 $I$ 沿 $X$ 切分、逻辑维 $J$ 沿 $Y$ 切分，每台设备持有互不重叠的 1/4 分片。" %}

{% include figure.liquid path="assets/img/sharding-colored4.png" class="img-fluid img-small" caption="<b>交换网格轴的二维分片 $A[I_Y, J_X]$：</b>互换 $X$、$Y$ 下标改变了数组分块在物理网格上的坐标映射。" %}

再看跨多网格轴切分单个逻辑轴的其余情形：

{% include figure.liquid path="assets/img/sharding-colored5.png" class="img-fluid" caption="<b>多网格轴合并分片：</b>$A[I_{XY}, J]$ 将 $X$ 与 $Y$ 展平为大小为 $|X|\cdot|Y|$ 的组合维度以切分 $I$。注意多个下标的顺序（如 $XY$ 与 $YX$）直接规定了划分在物理网格上的遍历次序。" %}

{% include figure.liquid path="assets/img/sharding-colored6.png" class="img-fluid img-small" caption="<b>被禁止的非法分片 $A[I_X, J_X]$：</b>同一硬件网格轴 $X$ 不能同时用于切分两个不同的逻辑维度。" %}

<p markdown=1 class="takeaway"><strong>分片合法性规则：</strong>在单个张量的分片规范中，每个物理网格轴最多只能出现一次。一旦轴 $X$ 被分配给某个逻辑维度，便不可再分配给该张量的其他逻辑维度（$A[I_X, J_X]$ 无效）。反之，未出现在下标中的所有网格轴均代表该张量沿对应轴<strong>完全复制（replicated）</strong>。</p>

> **随堂测验 2 [3D 网格的内存核算]**：设 **A** 为 `int8[128, 2048]`，分片为 $A[I_{XY}, J]$，设备网格为 `Mesh({'X': 2, 'Y': 8, 'Z': 2})`（共 32 台设备）。**A** 在每台设备上占用多少内存？在所有设备上总共占用多少内存？

{% details 点击展开解答 %}

1. **单卡内存**：逻辑维 $I$ 沿 $X, Y$ 合计进行 $|X|\cdot|Y| = 2 \times 8 = 16$ 路切分，局部形状为 `int8[128 / 16, 2048] = int8[8, 2048]`。由于 `int8` 每元素占 1 字节，单卡占用：
   $$8 \times 2048 \times 1\ \text{B} = 16{,}384\ \text{B} = 16\ \text{KiB}$$
2. **全网总内存**：网格轴 $Z$ 未出现在下标中，表示每个 $Z$ 平面内存储 1 份完整原始数组，全网共存储 $|Z| = 2$ 份完整副本：
   $$128 \times 2048 \times 2 = 524{,}288\ \text{B} = 512\ \text{KiB}$$
   交叉验证：$32\ \text{台设备} \times 16\ \text{KiB/设备} = 512\ \text{KiB}$。

{% enddetails %}

### 如何在代码中描述分片？JAX `NamedSharding` 预览

[第 10 部分](../jax-stuff)将系统介绍 JAX 分布式编程；这里提前展示其接口，可以看到它几乎与上述数学记号一一对应。你可以在[这个 Google Colab](https://colab.research.google.com/drive/15cxw66eABwZPG-V4QFmbLfiykPFf_gaP?usp=sharing) 中直接运行并对不同分片方案进行性能剖析（profile）：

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

在编程模型中，这些数组在接口层表现为普通全局张量：`B.shape` 返回全局形状 `(2048, 8192)`，需检查 `B.addressable_shards` 才能看到单卡局部形状（本例中 `A` 局部为 `[2, 1024]`，`B` 局部为 `[2048, 4096]`）。XLA 编译器会根据输入与输出分片规范自动插入必要的集合通信原语。

---

## <span class="step-badge">02</span> 分片数组上的计算：矩阵乘法的 4 大基本情形与 Roofline 临界值

在分片数组上执行运算时，通信需求取决于算子类型：

* **逐元素操作（Elementwise）**：输出元素的计算仅依赖同位置的本地元素，**通信量为 0**。
* **矩阵乘法（Matmul）**：需要在**收缩维度（contracting dimension，记为 $J$）**上执行跨元素乘加归约。一旦 $J$ 维度跨越多个设备，或者两个非收缩维度冲突于同一硬件轴，就必须引入跨设备集合通信。

{% details 分块矩阵乘法（Block Matrix Multiplication）的形式化视角 %}

将大矩阵按分片边界写成以子矩阵为元素的分块矩阵：

$$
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
$$

分块矩阵乘法直接服从标准矩阵乘法规则：

$$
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
$$

因此，分布式矩阵乘法可严格拆解为：通过网络搬运子矩阵分片、在本地执行子块矩阵乘法，以及对部分和分块执行跨设备累加。

{% enddetails %}

任意分片矩阵乘法 $A[I, J] \cdot_J B[J, K] \to C[I, K]$ 均可归纳为 **4 种基本情形**。先通过下方的交互速查器切换不同分片组合观察结论，再逐一进行代数分析与 Roofline 阈值推导：

<div class="interactive-widget" data-widget="sharding-cases"></div>

> 说明：上方交互速查器把单轴零通信（Case 1）与 2D 网格零通信（$A[I_X, J]\cdot B[J, K_Y]$）分开演示；在严格分类中，两者同属“收缩维均未分片且非收缩维不共享硬件轴”，而第 4 类则是“两个非收缩维沿同一硬件轴分片”的冲突情形。下面按严格分类逐一展开。

### 情形 1：两个乘数在收缩维度上均未分片 {#case-1-neither-multiplicand-has-a-sharded-contracting-dimension}

<div markdown=1 class="formula-card">
<p class="box-label">引理 · 零通信分片乘法</p>

只要收缩维度 $J$ 在两个输入上均**未分片**，且两者的非收缩维度不使用同一个网格轴，本地分片乘法便直接合法，**无需任何通信**，输出自然继承两边的分片下标：

$$
\begin{aligned}
\mathbf{A}[I, J] \cdot \mathbf{B}[J, K] &\rightarrow \mathbf{C}[I, K] \\
\mathbf{A}[I_X, J] \cdot \mathbf{B}[J, K] &\rightarrow \mathbf{C}[I_X, K] \\
\mathbf{A}[I, J] \cdot \mathbf{B}[J, K_Y] &\rightarrow \mathbf{C}[I, K_Y] \\
\mathbf{A}[I_X, J] \cdot \mathbf{B}[J, K_Y] &\rightarrow \mathbf{C}[I_X, K_Y]
\end{aligned}
$$

</div>

由于每台设备本地都持有完整的收缩维度 $J$，输出矩阵块 $C_{x,y} = A_{x,:} \cdot B_{:,y}$ 可在设备 $(x, y)$ 上完全独立算出。若下游额外要求输出完全复制（即 $C[I, K]$），则需在乘前对 $A$、$B$ 或乘后对 $C$ 执行一次 AllGather，选择总字节数最小的张量即可。

### 情形 2：其中一个乘数在收缩维度上分片 {#case-2-one-multiplicand-has-a-sharded-contracting-dimension}

考虑输入 $\mathbf{A}$ 沿收缩维度 $J$ 在轴 $X$ 上分片，而 $\mathbf{B}$ 未沿 $X$ 分片：

$$\mathbf{A}[I, J_X] \cdot \mathbf{B}[J, K] \rightarrow \mathbf{C}[I, K]$$

由于 $\mathbf{A}$ 的收缩维分散在 $|X|$ 台设备上，单台设备无法完成整条 $J$ 维内积。标准做法是先沿 $X$ 轴对 $\mathbf{A}$ 执行一次 **AllGather（全收集）**，移除收缩维下标 $X$，使每台设备恢复完整的 $\mathbf{A}[I, J]$，再执行本地矩阵乘法：

$$
\begin{aligned}
\textbf{AllGather}_X\big(\mathbf{A}[I, J_X]\big) &\rightarrow \mathbf{A}[I, J] \\
\mathbf{A}[I, J] \cdot \mathbf{B}[J, K] &\rightarrow \mathbf{C}[I, K]
\end{aligned}
$$

<p markdown=1 class="takeaway"><strong>情形 2 规则：</strong>当仅有一个乘数在收缩维度上分片（或两个乘数的收缩维度沿<em>不同</em>网格轴分片）时，标准执行方式是先对被分片的乘数执行 <strong>AllGather</strong>，消除收缩维分片后再做本地矩阵乘法。</p>

> **替代策略说明**：当 $\mathbf{B}$ 未沿 $X$ 分片时，也可只截取 $\mathbf{B}$ 的本地切片 $B[J_X, K]$ 先与 $A[I, J_X]$ 本地相乘，再对输出执行 **AllReduce**（这能将单卡 FLOPs 降至 $1/|X|$，但通信对象变为输出张量 $C$）。[问题 4](#some-problems-to-work) 与[问题 9](#some-problems-to-work) 给出了两种策略的精确代数对比。

### 情形 3：两个乘数在收缩维度上均分片 {#case-3-both-multiplicands-have-sharded-contracting-dimensions}

当两个乘数沿**同一个网格轴** $X$ 切分了收缩维度 $J$：

$$\mathbf{A}[I, J_X] \cdot \mathbf{B}[J_X, K] \rightarrow \mathbf{C}[I, K]$$

利用矩阵乘法与外积（outer product）的分解恒等式：

$$A \cdot B = \sum_{p=1}^{P} \underbrace{A_{:,p} \otimes B_{p,:}}_{\in \mathbb{R}^{I \times K}}$$

沿 $X$ 轴的第 $x$ 台设备恰好同时持有匹配的列块 $A_{:, x}$ 与行块 $B_{x, :}$。因此每台设备可以先做本地块矩阵乘法，得到完整乘积的一个**部分和（partial sum）**。我们引入后缀记号 **$\{U_X\}$**（沿 $X$ 轴**未归约，unreduced**）与本地乘号 $\cdot_{\text{LOCAL}}$ 来显式表示该中间态：

<div markdown=1 class="formula-card">
<p class="box-label">情形 3 的两步分解：本地部分和 + 跨轴归约</p>

$$
\begin{aligned}
\mathbf{A}[I, J_X] \cdot_{\text{LOCAL}} \mathbf{B}[J_X, K] &\rightarrow \mathbf{C}[I, K]\{U_X\} \\
\textbf{AllReduce}_X\big(\mathbf{C}[I, K]\{U_X\}\big) &\rightarrow \mathbf{C}[I, K]
\end{aligned}
$$

* 若下游接受分片输出（如 $C[I, K_X]$ 或 $C[I_X, K]$），则将第二步替换为 **$\textbf{ReduceScatter}_{X, K}$**，可消除尾部的 AllGather，使通信量严格减半。

</div>

### 情形 4：两个乘数的非收缩维度沿同一硬件轴分片 {#case-4-both-multiplicands-have-a-non-contracting-dimension-sharded-along-the-same-axis}

若直接套用情形 1，会遇到同一物理轴重复出现的非法输出：

$$\mathbf{A}[I_X, J] \cdot \mathbf{B}[J, K_X] \rightarrow \mathbf{C}[I_X, K_X] \qquad \text{（非法）}$$

**原因**：沿 $X$ 轴的第 $x$ 台设备仅持有行块 $A_x$ 和列块 $B_x$，本地相乘只能得到输出矩阵块 $C_{x,x}$（即主对角块）。所有非对角块 $C_{x, y}\ (x \neq y)$ 在任何设备上均未被计算，全局信息缺失。

**合法化方案**：必须先沿 $X$ 轴对其中一个乘数执行 AllGather，消除冲突轴。存在两种合法路径：

<div class="compare-grid">
<div markdown=1 class="compare-card">
#### 路径 A：先收集左乘数 $\mathbf{A}$

$$
\begin{aligned}
\textbf{AllGather}_X\big(\mathbf{A}[I_X, J]\big) &\rightarrow \mathbf{A}[I, J] \\
\mathbf{A}[I, J] \cdot \mathbf{B}[J, K_X] &\rightarrow \mathbf{C}[I, K_X]
\end{aligned}
$$

通信量正比于 $|I| \cdot |J|$，输出保持 $K$ 维分片。
</div>
<div markdown=1 class="compare-card">
#### 路径 B：先收集右乘数 $\mathbf{B}$

$$
\begin{aligned}
\textbf{AllGather}_X\big(\mathbf{B}[J, K_X]\big) &\rightarrow \mathbf{B}[J, K] \\
\mathbf{A}[I_X, J] \cdot \mathbf{B}[J, K] &\rightarrow \mathbf{C}[I_X, K]
\end{aligned}
$$

通信量正比于 $|J| \cdot |K|$，输出保持 $I$ 维分片。
</div>
</div>

### 显式推导：分片矩阵乘法的 Roofline 计算-通信平衡阈值

设精度为 `bfloat16`（2 字节/元素），单卡峰值算力为 $C$（FLOPs/s），单轴双向 ICI 带宽为 $W_{\text{ici}}$（B/s），定义芯片的 **ICI 算术强度临界值（通信屋脊拐点）**：

$$\alpha_{\text{ici}} \equiv \frac{C}{W_{\text{ici}}}$$

（例如 TPU v5e 的 $C = 1.97 \times 10^{14}$ FLOPs/s、$W_{\text{ici}} = 9 \times 10^{10}$ B/s，得 $\alpha_{\text{ici}} \approx 2190$；TPU v5p 约 $2550$。）在假设通信与计算可重叠、且通信处于带宽受限区间（见下节推导：$T_{\text{AG/RS}} = V/W_{\text{ici}}$，$T_{\text{AR}} = 2V/W_{\text{ici}}$）的条件下，我们逐步推导各情形处于**计算受限（$T_{\text{math}} > T_{\text{comms}}$）**的显式条件：

<div markdown=1 class="formula-card">
<p class="box-label">核心推导 · 情形 2 与情形 3 的 Roofline 临界条件（bf16）</p>

**1. 情形 2（完全复制计算的基准情形）：** $A[I, J_X] \cdot B[J, K] \to C[I, K]$（先 $\text{AllGather}_X(A)$）
* 单卡计算时间：$T_{\text{math}} = \dfrac{2IJK}{C}$
* 通信时间：$T_{\text{comms}} = \dfrac{2IJ}{W_{\text{ici}}}$
* 令 $T_{\text{math}} > T_{\text{comms}}$，两边消去 $2IJ$：
  $$\frac{2IJK}{C} > \frac{2IJ}{W_{\text{ici}}} \iff K > \frac{C}{W_{\text{ici}}} = \alpha_{\text{ici}}$$

**2. 情形 2（FSDP 常见变体：左矩阵同时沿 $X$ 切分非收缩维）：** $A[I_X, J] \cdot W[J_X, K] \to C[I_X, K]$（先 $\text{AllGather}_X(W)$）
* 单卡局部矩阵为 $[I/|X|, J] \cdot [J, K]$，故单卡计算时间：$T_{\text{math}} = \dfrac{2IJK}{|X| \cdot C}$
* AllGather 权重 $W$ 的通信时间：$T_{\text{comms}} = \dfrac{2JK}{W_{\text{ici}}}$
* 令 $T_{\text{math}} > T_{\text{comms}}$，两边消去 $2JK$：
  $$\frac{2IJK}{|X| \cdot C} > \frac{2JK}{W_{\text{ici}}} \iff \frac{I}{|X|} > \frac{C}{W_{\text{ici}}} = \alpha_{\text{ici}}$$
  即**单卡批次大小 $I/|X|$ 必须大于 $\alpha_{\text{ici}}$** 才能跑满算力！

**3. 情形 3（双边切收缩维）：** $A[I, J_X] \cdot B[J_X, K] \to C[I, K]$（或 $C[I, K_X]$）
* 单卡局部矩阵为 $[I, J/|X|] \cdot [J/|X|, K]$，故单卡计算时间：$T_{\text{math}} = \dfrac{2IJK}{|X| \cdot C}$
* **若采用 AllReduce**：$T_{\text{comms, AR}} = \dfrac{2 \cdot 2IK}{W_{\text{ici}}} = \dfrac{4IK}{W_{\text{ici}}}$。令 $T_{\text{math}} > T_{\text{comms, AR}}$，消去 $2IK$：
  $$\frac{J}{|X| \cdot C} > \frac{2}{W_{\text{ici}}} \iff \frac{J}{|X|} > 2\alpha_{\text{ici}} \iff |X| < \frac{J}{2\alpha_{\text{ici}}}$$
* **若采用 ReduceScatter（保持输出分片）**：$T_{\text{comms, RS}} = \dfrac{2IK}{W_{\text{ici}}}$。令 $T_{\text{math}} > T_{\text{comms, RS}}$，消去 $2IK$：
  $$\frac{J}{|X| \cdot C} > \frac{1}{W_{\text{ici}}} \iff \frac{J}{|X|} > \alpha_{\text{ici}} \iff |X| < \frac{J}{\alpha_{\text{ici}}}$$

注意：情形 3 的通信-计算临界条件**完全与批次 $I$ 和输出维 $K$ 无关**，仅取决于单卡收缩维大小 $J/|X|$；且用 ReduceScatter 替代 AllReduce 可将保持计算受限的最大并行度 $|X|$ 精确翻倍！

</div>

---

## <span class="step-badge">03</span> 深入拆解 4 大集合通信原语与环形/环面代价公式

前述四种分片乘法情形已经引出了 3 个核心 [MPI](https://en.wikipedia.org/wiki/Message_Passing_Interface) 通信原语（**AllGather**、**ReduceScatter**、**AllReduce**），再加上在混合专家模型（MoE）与重分片中高频使用的第 4 个原语 **AllToAll**，构成了分布式通信的完整原语集合。

为了彻底消除因子 2 的歧义，下文严格区分两个带宽符号：
* $W_{\text{uni}}$：**单向（unidirectional）**单链路带宽（例如 TPU v5e 为 $4.5 \times 10^{10}$ B/s）；
* $W_{\text{ici}} = 2 W_{\text{uni}}$：**双向（bidirectional）**单轴总带宽（例如 TPU v5e 完整环回轴为 $9.0 \times 10^{10}$ B/s）。

### 原语 ① AllGather（全收集）：移除一个分片下标

AllGather 沿指定网格轴收集全部分片并在每台设备上拼装出完整副本，记号上表现为移除对应下标：

$$\textbf{AllGather}_{XY}\big(A[I_{XY}, J]\big) \rightarrow A[I, J]$$

不必一次移除维度的全部下标（例如 $A[I_{XY}, J] \to A[I_Y, J]$ 仅沿 $X$ 轴收集）；同时 AllGather 也可用于消除非收缩维分片（如 $A[I_X, J] \cdot B[J, K] \to C[I, K]$ 可对 $A$ 或 $C$ 执行 AllGather）。

**硬件环形执行机制**：在由 $N = |X|$ 台设备构成的环形拓扑上（TPU 物理环，或 GPU 节点内构造的逻辑环），每台设备沿环将分片依次传给相邻设备，直至每台设备集齐全部 $N$ 个分片。<d-footnote>GPU 上的 AllGather 也可以采用同样的方式工作：将单个节点内的 GPU 逻辑上组成一个环，并按照该（任意选定的）环序依次传递数据块。</d-footnote>

{% include figure.liquid path="assets/img/all-gather.gif" class="img-fluid" caption="<b>图：</b>8 台 TPU 或 GPU 设备组成的双向环上执行 AllGather 的动画。每台设备起始仅持有总数组的 1/8，沿两个方向并行传递后，每台设备均获得完整副本。" %}

#### 逐步代数推导：单向环、双向环、开链与多轴并发

设张量总字节数为 $V$，该轴长度为 $N = |X|$，则初始时每台设备持有的分片大小为 $V / N$。

<div markdown=1 class="formula-card">
<p class="box-label">核心推导 · AllGather 环形通信时间（带宽受限区间）</p>

**1. 单向环（Unidirectional Ring）：**
* 每个分片需沿单一方向传递 $N - 1$ 跳，才能抵达除自身外的全部 $N - 1$ 台设备。
* 每跳在单向链路（带宽 $W_{\text{uni}}$）上传输 $V / N$ 字节，单跳耗时 $T_{\text{hop, uni}} = \dfrac{V}{N \cdot W_{\text{uni}}}$。
* 总耗时为：
  $$T_{\text{AG, uni}} = (N - 1) \cdot \frac{V}{N \cdot W_{\text{uni}}} = \frac{N - 1}{N} \cdot \frac{V}{W_{\text{uni}}}$$

**2. 双向环（Bidirectional Ring，具备首尾环回连接）：**
* **方式 A（切半双环视角，给出精确有限 $N$ 公式）**：把每个大小为 $V/N$ 的分片对半切分为两块（每块 $V/(2N)$ 字节），一块顺时针传递 $N-1$ 跳，另一块同时逆时针传递 $N-1$ 跳，两条方向链路完全并发：
  $$T_{\text{AG, bi}} = (N - 1) \cdot \frac{V / (2N)}{W_{\text{uni}}} = \frac{N - 1}{N} \cdot \frac{V}{2 W_{\text{uni}}} = \frac{N - 1}{N} \cdot \frac{V}{W_{\text{ici}}} \xrightarrow{N \gg 1} \frac{V}{W_{\text{ici}}}$$
* **方式 B（整块对向相遇视角，正文主推导）**：每跳在顺/逆两个方向各发送 $V/N$ 字节（合计 $2V/N$ 字节），使用双向总带宽 $W_{\text{ici}} = 2 W_{\text{uni}}$，<d-footnote>分子中的因子 2 来源于这里使用的是双向总带宽 $W_{\text{ici}}$：我们在两个方向上各发送 $V / N$ 字节，合计发送 $2V / N$ 字节。</d-footnote>只需传递 $\lfloor N/2 \rfloor \approx N/2$ 跳即可覆盖全环：
  $$T_{\text{hop}} = \frac{2 \cdot V}{N \cdot W_{\text{ici}}}, \qquad T_{\text{total}} = \frac{N}{2} \cdot T_{\text{hop}} = \frac{2 \cdot V \cdot N}{2 \cdot N \cdot W_{\text{ici}}} = \frac{V}{W_{\text{ici}}}$$

**3. 无环回的开链（Open Chain，无 wraparound）：**
* 若该物理轴首尾未相连（例如 TPU v5e 长度为 4 或 8 的轴），最边缘设备只有单侧出链（带宽 $W_{\text{uni}}$），必须单向送出并接收 $N - 1$ 个远端分片，耗时退化为单向情形：
  $$T_{\text{AG, open}} = (N - 1) \cdot \frac{V}{N \cdot W_{\text{uni}}} = \frac{N - 1}{N} \cdot \frac{2V}{W_{\text{ici}}}$$

**4. 多轴并发（$N_{\text{axes}}$ 个轴）+ 固有逐跳延迟 $T_{\min} \approx 1\ \mu\text{s}$ 的通用公式：**
$$T_{\text{total}} = \max \left[ \frac{T_{\min} \cdot \sum_{i} |X_i|}{2},\ \frac{V}{W_{\text{ici}} \cdot N_{\text{axes}}} \right]$$

其中 $\sum_i |X_i| / 2$ 为多维环面网格中最长通信路径的总跳数；同时沿 $N_{\text{axes}}$ 个独立硬件轴收集会将总聚合带宽精确放大 $N_{\text{axes}}$ 倍。

</div>

<p markdown=1 class="takeaway"><strong>核心结论：</strong>在带宽受限区间，分子分母中的设备数 $N = |X|$ 相互抵消——AllGather（以及 ReduceScatter、AllReduce）的耗时<strong>几乎与该轴上的设备数量无关</strong>，仅取决于张量总大小 $V$ 与可用带宽 $W_{\text{ici}} \cdot N_{\text{axes}}$。TPU 的近邻局部互联在集合通信吞吐上并不构成拓扑瓶颈。</p>

{% details 点击展开：ICI 延迟受限（Latency-Bound）区间推导与临界缓冲区大小 %}

设每跳的最小固定硬件延迟为 $T_{\min} \approx 1\ \mu\text{s}$，则单跳耗时与双向环总耗时为：

$$T_{\text{hop}} = \max \left[ T_{\min},\ \frac{2 \cdot V}{|X| \cdot W_{\text{ici}}} \right], \qquad T_{\text{total}} = \max \left[ \frac{T_{\min} \cdot |X|}{2},\ \frac{V}{W_{\text{ici}}} \right]$$

令两项相等，求得单卡分片大小 $V / |X|$ 的**带宽-延迟临界点**：

$$\frac{2 \cdot (V / |X|)}{W_{\text{ici}}} = T_{\min} \iff \frac{V}{|X|} = \frac{W_{\text{ici}}}{2} \cdot T_{\min} = W_{\text{uni}} \cdot T_{\min}$$

以 TPU v5e（$W_{\text{uni}} = 4.5 \times 10^{10}$ B/s，$T_{\min} = 10^{-6}$ s）为例，临界单卡分片大小为：

$$4.5 \times 10^{10} \times 10^{-6} = 45\ \text{kB}$$

当单卡分片小于 `45 kB`（如小批量推理采样解码）时，通信落入**延迟受限区间**，耗时变为 $\frac{|X|}{2} T_{\min}$，随设备数 $|X|$ 线性增长。

{% enddetails %}

以下是在 TPU v5e 8×16 切片（沿长度为 16、具备完整双向环回的轴）上的实测 AllGather 带宽数据：

{% include figure.liquid path="assets/img/all-gather-bandwidth.png" class="img-small" caption="<b>图：</b>TPU v5e 在执行 AllGather 时的实测带宽与反推单向链路带宽。橙色曲线（BW）为实际每秒完成的 AllGather 字节数，蓝色曲线为按公式反推的单向链路带宽。" %}

实测表明，TPU v5e 不仅能达到标称单向峰值带宽（`4.5e10 B/s`）的约 **95%**，而且总数组仅约 **10 MB**（按 16 路分片折算，每卡仅约 **625 kB**）即可打满峰值带宽——这一小消息饱和效率显著优于典型 GPU 集群。

> **随堂测验 3 [AllGather 耗时与开链实测验证]**：使用[第 2 部分](../tpus)的硬件参数，在二维网格 `{'X': 8, 'Y': 4}` 的 TPU v5e 上，对 `bfloat16` 数组执行 $\text{AllGather}_Y([E_Y, F]) \to [E, F]$：
> (1) $E = 2048, F = 8192$ 时耗时多久？
> (2) $E = 256, F = 256$ 时耗时多久？

{% details 点击展开解答 %}

1. **硬件参数**：TPU v5e 每个轴的单向 ICI 带宽 $W_{\text{uni}} = 4.5 \times 10^{10}$ B/s（完整环回时 $W_{\text{ici}} = 9.0 \times 10^{10}$ B/s）。
2. **第 (1) 问（$E = 2048, F = 8192$）**：
   * 全局数组大小 $V = 2048 \times 8192 \times 2 = 33.55\ \text{MB} \approx 34\ \text{MB}$；单卡分片 `bf16[512, 8192]` 大小为 $V/4 \approx 8.4\ \text{MB}$。
   * 若存在完整环回，公式给出 $T = 34\text{e6} / 9\text{e10} = 377\ \mu\text{s}$（远超 3 跳的 $3\ \mu\text{s}$ 延迟下界，处于带宽受限区间）。
   * **关键拓扑约束**：TPU v5e 仅在维度长度为 **16** 时才具备环回连接（wraparound）。此处 $|Y| = 4$ 是一条**开链**，边缘设备需单向传递 $N - 1 = 3$ 个分片，理论耗时为：
     $$T_{\text{open}} = 3 \times \frac{8.4 \times 10^6}{4.5 \times 10^{10}} = 560\ \mu\text{s}$$
   * 来自[该 Colab](https://colab.research.google.com/drive/15tDZMfNqm2vJjvSzw5VC9qtSwc5td-oV?usp=sharing) 的[**真实 Profile 结果**](https://imgur.com/a/RkvpRGQ)实测为 **$680\ \mu\text{s}$**，与理论值高度吻合。
3. **第 (2) 问（$E = 256, F = 256$）**：
   * 单卡分片 `bf16[64, 256]` 大小仅 $64 \times 256 \times 2 = 32\ \text{kB}$。
   * 单跳传输耗时 $32\text{e3} / 4.5\text{e10} = 0.71\ \mu\text{s} < 1\ \mu\text{s}$，已落入**延迟受限区间**。
   * 按 3 跳估算约为 $3 \times 1\ \mu\text{s} = 3\ \mu\text{s}$，[实测结果约为 **$8\ \mu\text{s}$**](https://imgur.com/a/HZLQmYs)。

{% enddetails %}

<p markdown=1 class="takeaway"><strong>逻辑轴与物理轴的映射：</strong>定义逻辑网格（如 <code>{'X': 16, 'Y': 4}</code>）时，单个逻辑网格轴不一定只对应单个物理硬件轴。例如将该逻辑网格映射到 4×4×4 的 TPU v5p 立方体上时，<code>X</code> 轴横跨 2 个物理硬件轴，因而自动获得 $N_{\text{axes}} = 2$ 倍的聚合 ICI 带宽。</p>

---

### 原语 ② & ③ ReduceScatter（归约散射）与 AllReduce（全归约）

**AllReduce** 接收带有未归约后缀 $\{U_Y\}$ 的部分和数组，沿 $Y$ 轴求和并使该轴上每台设备获得相同的完整结果：

$$\textbf{AllReduce}_Y\big(A[I_X, J]\{U_Y\}\big) \rightarrow A[I_X, J]$$

在环形拓扑上，**AllReduce 精确分解为一次 ReduceScatter 紧接一次 AllGather**：

$$
\begin{aligned}
\textbf{ReduceScatter}_{Y, J} &: A[I_X, J]\{U_Y\} \rightarrow A[I_X, J_Y] \\
\textbf{AllGather}_Y &: A[I_X, J_Y] \rightarrow A[I_X, J]
\end{aligned}
$$

**ReduceScatter** 的硬件执行与 AllGather 完全对称：各设备同样沿环分跳发送大小为 $V / N$ 的分片，唯一区别是在接收端对同一索引位置的分片执行就地累加（而非拼接保留）。

{% include figure.liquid path="assets/img/reduce-scatter.gif" class="img-fluid" caption="<b>图：</b>环形拓扑上执行 ReduceScatter 的动画。每跳传递的数据块大小与跳数均与 AllGather 相同，只在沿途对对应分片做加法归约，最终消除 {U<sub>X</sub>} 并将完整和切分到各设备上。" %}

忽略极快的本地 VPU 加法时间，ReduceScatter 与 AllGather 的网络传输量与跳数完全一致：

<div markdown=1 class="formula-card">
<p class="box-label">核心公式 · ReduceScatter 与 AllReduce 耗时（双向环，带宽受限）</p>

$$T_{\text{ReduceScatter}} = T_{\text{AllGather}} = \frac{N - 1}{N} \cdot \frac{V}{W_{\text{ici}}} \xrightarrow{N \gg 1} \frac{V}{W_{\text{ici}}}$$

$$T_{\text{AllReduce}} = T_{\text{ReduceScatter}} + T_{\text{AllGather}} = 2 \cdot \frac{N - 1}{N} \cdot \frac{V}{W_{\text{ici}}} \xrightarrow{N \gg 1} 2 \cdot \frac{V}{W_{\text{ici}}}$$

（其中 $W_{\text{ici}} = 2 W_{\text{uni}}$ 为双向 ICI 带宽，要求该轴存在完整环回连接。）

</div>

---

### 原语 ④ AllToAll（全对全交换）：分片维度的转置

在混合专家模型（MoE）或跨阶段重分片中，常需要将分片下标从一个逻辑维度转移到另一个逻辑维度，即**分片转置（sharded transposition）**：

$$\textbf{AllToAll}_{X, J}\big(A[I_X, J]\big) \rightarrow A[I, J_X]$$

{% include figure.liquid path="assets/img/all-to-all.gif" class="img-fluid" caption="<b>图：</b>环形拓扑上执行 AllToAll 的动画。每台设备仅需将各自发往特定目标设备的子分片传递至目的地，无需将整块数据广播到环上所有设备。" %}

#### 逐步代数推导：1D 环为何是 AllGather 的 $1/4$？2D / 3D 环面通式如何得到？

设全网数据总量为 $V$，设备总数为 $N$，因此每台设备持有 $V / N$ 字节。

<div markdown=1 class="formula-card">
<p class="box-label">核心推导 · AllToAll 的 1D / 2D / 3D 跳数法与对分带宽法</p>

**第一步：1D 环（$N$ 台设备，每设备将 $V/N$ 字节细分为 $N$ 个大小为 $V/N^2$ 的子块）**
* **单向环**：从某设备出发，发往目标 $k = 1, 2, \dots, N-1$ 的子块需依次走 $k$ 跳。流经每条单向链路的字节数为：
  $$\text{Bytes}_{\text{uni}} = \frac{V}{N^2} \sum_{k=1}^{N-1} k = \frac{V}{N^2} \cdot \frac{N(N - 1)}{2} = \frac{V}{2}\left(1 - \frac{1}{N}\right) \approx \frac{V}{2}$$
  故单向环耗时 $T_{\text{A2A, uni}} = \dfrac{V(N-1)}{2 N W_{\text{uni}}}$，已是单向 AllGather 的 $1/2$。
* **双向环（设 $N$ 为偶数，采用最短路径路由）**：<d-footnote>对于偶数长度的双向环，每台设备向右发送 $(N/2 + (N/2-1) + \ldots + 1)$ 个子块、向左发送 $((N/2-1) + \ldots + 1)$ 个子块，总计 $N^2/4$ 个子块，乘以每子块大小 $V/N^2$ 即得单设备总跳-字节量为 $V/4$。</d-footnote>
  * 顺时针方向承载距离 $k = 1, \dots, N/2$ 的子块，单条顺时针链路总流量为：
    $$\text{Bytes}_{\text{cw}} = \frac{V}{N^2} \sum_{k=1}^{N/2} k = \frac{V}{N^2} \cdot \frac{(N/2)(N/2 + 1)}{2} = \frac{V(N + 2)}{8N}$$
  * 逆时针方向承载距离 $k = 1, \dots, N/2 - 1$ 的子块，单条逆时针链路总流量为：
    $$\text{Bytes}_{\text{ccw}} = \frac{V}{N^2} \sum_{k=1}^{N/2 - 1} k = \frac{V}{N^2} \cdot \frac{(N/2 - 1)(N/2)}{2} = \frac{V(N - 2)}{8N}$$
  * 两条方向链路并发传输的总字节数为 $\text{Bytes}_{\text{cw}} + \text{Bytes}_{\text{ccw}} = \dfrac{V \cdot 2N}{8N} = \dfrac{V}{4}$（对称负载下每个方向各趋近于 $V / 8$）。除以双向总带宽 $W_{\text{ici}} = 2 W_{\text{uni}}$，立得：
    $$T_{\text{A2A, 1D}} = \frac{V / 4}{W_{\text{ici}}} = \frac{V}{4 \cdot W_{\text{ici}}} = \frac{V}{8 \cdot W_{\text{uni}}}$$
  * 与双向环 AllGather（$V / W_{\text{ici}}$）相比，精确缩小为 **$1/4$**！

**第二步：2D 环面（$A \times B$，$N = AB$）与 3D 环面（$A \times B \times C$，$N = ABC$）**
* 采用维度顺序路由，各物理轴上的通信并发执行、相互独立。
* 任选一个均匀随机目标节点 $(a', b', c')$，在长度为 $A$ 的双向环轴上，源与目标之间的平均最短跳数为 $\bar{h}_A = A / 4$。同理 $\bar{h}_B = B / 4$，$\bar{h}_C = C / 4$。
* 每台设备持有 $V / N$ 字节，因此单设备在各轴上注入的跳-字节量分别为：
  $$\text{Axis } A:\ \frac{V}{N} \cdot \frac{A}{4}, \qquad \text{Axis } B:\ \frac{V}{N} \cdot \frac{B}{4}, \qquad \text{Axis } C:\ \frac{V}{N} \cdot \frac{C}{4}$$
* 各轴双向链路带宽均为 $W_{\text{ici}}$，故各轴耗时分别为 $T_A = \dfrac{V A}{4 N W_{\text{ici}}}$、$T_B = \dfrac{V B}{4 N W_{\text{ici}}}$、$T_C = \dfrac{V C}{4 N W_{\text{ici}}}$。多轴并发执行，总耗时由最长轴决定：
  $$T_{\text{AllToAll (ND Torus)}} = \max(T_A, T_B, T_C, \dots) = \frac{V \cdot \max(A, B, C, \dots)}{4 \cdot N \cdot W_{\text{ici}}} = \frac{(V / N) \cdot \max(A, B, C, \dots)}{4 \cdot W_{\text{ici}}}$$

**第三步：对分带宽（Bisection Bandwidth）交叉验证**
* 垂直于最长轴 $L_{\max} = \max(A, B, C, \dots)$ 将环面一分为二。由于存在环回链路，切面横切 $2 \cdot (N / L_{\max})$ 条单向链路，跨切面总单向带宽为：
  $$W_{\text{bisection}} = 2 \cdot \frac{N}{L_{\max}} \cdot W_{\text{uni}} = \frac{N \cdot W_{\text{ici}}}{L_{\max}}$$
* 左半集群持有 $V / 2$ 字节，其中一半（即 $V / 4$ 字节）的目的地位于右半集群。因此：
  $$T_{\text{AllToAll}} = \frac{V / 4}{W_{\text{bisection}}} = \frac{V \cdot L_{\max}}{4 \cdot N \cdot W_{\text{ici}}}$$
  两种方法导出完全一致的闭式解！注意：在 2D 网格（如 $A \times B$ 且 $A \ge B$）上，公式化简为 $\dfrac{V}{4 B W_{\text{ici}}}$——通信耗时反而随较短轴 $B$ 的增大而成比例缩小。

</div>

通过下方交互实验室调整张量大小、芯片数 $N$ 与单向链路带宽（注意组件滑块中 `W_ici` 参数对应单向链路带宽 $W_{\text{uni}}$，因此组件内双向带宽为 `2 * W_ici`），直观验证四个原语在不同规模下的耗时变化：

<div class="interactive-widget" data-widget="sharding-collectives"></div>

---

## <span class="step-badge">04</span> 进阶洞察：ReduceScatter 的伴随对偶性与通信计算重叠

### ReduceScatter 是 AllGather 的反向传播导数

ReduceScatter 在自动微分层面具有基础性的代数地位：**作为线性算子，ReduceScatter 与 AllGather 互为转置（伴随算子 / 反向模式导数）**。

<div class="compare-grid">
<div markdown=1 class="compare-card">
#### 前向 AllGather → 反向 ReduceScatter

前向传播收集分片：
$$\textbf{AllGather}_X\big(A[I_X]\big) \rightarrow A[I]$$

反向传播时，各设备各自产生局部梯度 $A'[I]\{U_X\}$，必须归约并恢复分片布局：
$$\textbf{ReduceScatter}_X\big(A'[I]\{U_X\}\big) \rightarrow A'[I_X]$$
</div>
<div markdown=1 class="compare-card">
#### 前向 ReduceScatter → 反向 AllGather

前向传播归约并散射：
$$\textbf{ReduceScatter}_X\big(A[I]\{U_X\}\big) \rightarrow A[I_X]$$

反向传播时，分片梯度必须收集回完整副本：
$$\textbf{AllGather}_X\big(A'[I_X]\big) \rightarrow A'[I]$$
</div>
</div>

{% details 点击查看严格数学证明：用克罗内克积证明 AllGather 与 ReduceScatter 互为导数 %}

广播（broadcast）与归约（reduce）作为线性算子互为转置，而 AllGather 与 ReduceScatter 分别是它们与单位矩阵的[克罗内克积（Kronecker product）](https://en.wikipedia.org/wiki/Kronecker_product)。

给定向量 $x \in \mathbb{R}^n$ 与设备数 $p \in \mathbb{N}$，定义全 1 列向量 $u = (1, \ldots, 1)^T \in \mathbb{R}^p$：

$$
\begin{aligned}
\text{broadcast} &: \mathbb{R}^n \rightarrow \mathbb{R}^{pn}, \qquad \text{broadcast} = u \otimes \mathbf{I}_n \\
\text{reduce} &: \mathbb{R}^{pn} \rightarrow \mathbb{R}^n, \qquad \text{reduce} = u^T \otimes \mathbf{I}_n
\end{aligned}
$$

取具体例子 $n = 1, p = 2$：若 $x = (7)$，则：

$$\text{broadcast}(x) = \left(\begin{pmatrix} 1 \\ 1 \end{pmatrix} \otimes \begin{pmatrix} 1 \end{pmatrix}\right) (7) = \begin{pmatrix} 7 \\ 7 \end{pmatrix} \in \mathbb{R}^{pn}$$

若 $y = (8, 9)^T$，则：

$$\text{reduce}(y) = \left(\begin{pmatrix} 1 & 1 \end{pmatrix} \otimes \begin{pmatrix} 1 \end{pmatrix}\right) \begin{pmatrix} 8 \\ 9 \end{pmatrix} = (17) \in \mathbb{R}^n$$

由克罗内克积转置恒等式 $(A \otimes B)^T = A^T \otimes B^T$，立得 $\text{reduce} = \text{broadcast}^T$。

接着，将 $\mathbb{R}^{p^2 n}$ 视为 $\mathbb{R}^{p \times pn}$（$p$ 台设备各持有一个 $\mathbb{R}^{pn}$ 向量），可写出：

$$
\begin{aligned}
\text{AllGather} &: \mathbb{R}^{pn} \rightarrow \mathbb{R}^{p^2 n}, \qquad \text{AllGather} = \text{broadcast} \otimes \mathbf{I}_p \\
\text{ReduceScatter} &: \mathbb{R}^{p^2 n} \rightarrow \mathbb{R}^{pn}, \qquad \text{ReduceScatter} = \text{reduce} \otimes \mathbf{I}_p
\end{aligned}
$$

再次应用 $(A \otimes B)^T = A^T \otimes B^T$，即证：

$$\text{AllGather}^T = \text{ReduceScatter}, \qquad \text{ReduceScatter}^T = \text{AllGather}$$

在反向模式自动微分中，对任意线性算子 $y = Mx$，损失函数 $L$ 的梯度满足 $\dfrac{\partial L}{\partial x} = M^T \dfrac{\partial L}{\partial y}$。由此严格证毕：AllGather 的反向传播算子为 ReduceScatter，反之亦然。

{% enddetails %}

**工程意义：推迟 AllGather，用 ReduceScatter 直接省去一半通信**

由于 AllReduce = ReduceScatter + AllGather，在处理情形 3 时，如果后续层能够直接消费分片输出 $C[I, K_X]$（而非完整复制的 $C[I, K]$），我们完全可以省略尾部的 AllGather，只执行 ReduceScatter：

$$
\begin{aligned}
A[I, J_X] \cdot_{\text{LOCAL}} B[J_X, K] &\rightarrow C[I, K]\{U_X\} \\
\textbf{ReduceScatter}_{X, K}\big(C[I, K]\{U_X\}\big) &\rightarrow C[I, K_X]
\end{aligned}
$$

由于 ReduceScatter 会为张量引入一个新的分片下标，本例中既可沿 $I$ 维散射，也可沿 $K$ 维散射，因此使用下标 $\textbf{ReduceScatter}_{X, K}$ 显式指定目标逻辑维度（实际选择通常由上下游计算图唯一决定）。

---

### 如何将矩阵乘法的通信与计算重叠：集合矩阵乘法（Collective Matmul）

在[第 1 部分](../roofline)的 Roofline 模型中，理想总耗时取 $\max(T_{\text{math}}, T_{\text{comms}})$，其成立前提是集合通信能够与矩阵乘法计算**并行重叠（overlap）**。实现这一目标的标准算法是**集合矩阵乘法（Collective Matmul）**，最早由 [Wang 等人](https://dl.acm.org/doi/pdf/10.1145/3567955.3567959)提出：

{% include figure.liquid path="assets/img/ag_matmul.gif" class="img-fluid" caption="<b>图：</b>将单次分片矩阵-向量乘积与其产生的 AllReduce（情形 3）重叠执行的简化动画。完整的矩阵乘法可分解为多个分块矩阵-向量/子块乘积的流水化重叠。" %}

实现机制是将大矩阵沿批次维度或输入维度分块平铺（tiling）：当计算单元（MXU / Tensor Core）正在执行当前数据块的矩阵乘法时，DMA 与 ICI 链路同步在后台推进前一个已完成数据块的环形集合通信。[第 10 部分](../jax-stuff)将给出简洁的 JAX 实现，GPU 端实现可参考 [Mosaic Collective Matmul 文档](https://docs.jax.dev/en/latest/pallas/gpu/collective_matmul.html)。

---

## <span class="step-badge">05</span> 本章核心速查手册

{% include figure.liquid path="assets/img/all-collectives.png" class="img-fluid" caption="<b>图：</b>AllGather、ReduceScatter、AllReduce 与 AllToAll 四大集合通信原语的分片状态转换总览。" %}

* **分片表示**：由**设备网格（Mesh）**与**分片方案（Sharding）**共同定义。例如 $A[I_{XY}, J]$ 配合 `Mesh({'X': 4, 'Y': 8})` 表示第一维执行 32 路分片。
* **分片矩阵乘法 4 大规则**：
  1. 收缩维度均未分片且非收缩维不共享同一硬件轴 → **无需通信**；
  2. 仅一方在收缩维度上分片（或两方收缩维沿不同网格轴分片）→ 先 **AllGather** 再乘；
  3. 双方收缩维度沿同一网格轴分片 → 本地相乘得 $\{U_X\}$，再 **AllReduce** 或 **ReduceScatter**；
  4. 双方非收缩维度沿同一网格轴分片 → 必须先对其中一方执行 **AllGather**。
* **带宽受限区间的环形通信公式**：

$$T_{\text{comm per AllGather or ReduceScatter}} = \frac{\text{Data volume}}{W_{\text{ici}}} \cdot \frac{|X| - 1}{|X|} \xrightarrow{|X| \gg 1} \frac{\text{Data volume}}{W_{\text{ici}}\ (\text{bidirectional})}$$

| 操作（Operation） | 描述（Description） | 记号（Syntax） | 带宽受限运行时间（Runtime） |
| :---------------- | :--------------------------------------------------------------------------------------- | :---------------------------------- | :-------------------------------------------------- |
| **AllGather**     | 沿某轴收集分片数组的所有分片，移除一个下标。 | $[A_X, B] \to [A, B]$ | $\text{总字节数} / (W_{\text{ici}} \cdot N_{\text{axes}})$ |
| **ReduceScatter** | 沿某轴对部分和数组求和，并将其沿另一逻辑维度分片（移除 $\{U_X\}$，添加一个下标）。 | $[A, B]\{U_X\} \to [A_X, B]$ | 与 AllGather 相同 |
| **AllReduce**     | 沿某轴对部分和数组求和，移除 $\{U_Y\}$。等价于 ReduceScatter + AllGather。 | $[A_X, B]\{U_Y\} \to [A_X, B]$ | 2 × AllGather |
| **AllToAll**      | 沿某网格轴收集一个逻辑维度，同时将另一个逻辑维度沿该网格轴分片。 | $[A, B_X] \to [A_X, B]$ | 1D 双向环下为 AllGather / 4；ND 环面为 $\dfrac{V \max(A,B,\dots)}{4 N W_{\text{ici}}}$ |

---

## <span class="step-badge">06</span> 思考与练习（Q1–Q10） {#some-problems-to-work}

**问题 1 [带复制的分片]**：一个数组的分片为 $A[I_X, J, K, \ldots]$（即仅沿 $X$ 分片），设备网格为 `Mesh({'X': 4, 'Y': 8, 'Z': 2})`。请问 $A$ 在所有芯片上占用的总字节数，与单份完整数组大小的比值是多少？

{% details 点击展开解答 %}

数组仅沿长度为 4 的 $X$ 轴分片，单卡分片大小为 $\text{sizeof}(A) / 4$。由于数组沿未出现的 $Y$ 与 $Z$ 两轴复制，全网总内存为 $|Y| \cdot |Z| \cdot \text{sizeof}(A)$，因此比值为：

$$\frac{|Y| \cdot |Z| \cdot \text{sizeof}(A)}{\text{sizeof}(A)} = 8 \times 2 = 16$$

{% enddetails %}

**问题 2 [AllGather 与 AllReduce 耗时]**：在设备网格为 `Mesh({'X': 4, 'Y': 4, 'Z': 4})` 的 TPU v4p 4×4×4 切片上，设 $B = 1024$、$D = 4096$ 且数据类型为 `bfloat16`，执行以下操作各耗时多久？
1. $\text{AllGather}_X([B_X, D_Y])$
2. $\text{AllGather}_{XY}([B_X, D_Y])$
3. $\text{AllReduce}_Z([B_X, D_Y]\{U_Z\})$

{% details 点击展开解答 %}

4×4×4 完整立方体在全部三个物理轴上均具备环回链路，每轴双向 ICI 带宽 $W_{\text{ici}} = 9 \times 10^{10}$ B/s。全局数组大小 $V = 2BD = 2 \times 1024 \times 4096 = 8.39\ \text{MB}$。

1. **$\text{AllGather}_X([B_X, D_Y])$**：固定 $Y$ 轴上的任一分片，沿 $X$ 轴仅需收集 $V / |Y| = 2BD / 4$ 字节：
   $$T_1 = \frac{2BD}{|Y| \cdot W_{\text{ici}}} = \frac{2 \times 1024 \times 4096}{4 \times 9 \times 10^{10}} = 23.3\ \mu\text{s} \approx 23\ \mu\text{s}$$

2. **$\text{AllGather}_{XY}([B_X, D_Y])$**：沿两个轴并发收集完整数组 $2BD$ 字节，聚合带宽为 $2 W_{\text{ici}}$：
   $$T_2 = \frac{2BD}{2 \cdot W_{\text{ici}}} = \frac{2 \times 1024 \times 4096}{2 \times 9 \times 10^{10}} = 46.6\ \mu\text{s} \approx 46\ \mu\text{s}$$
   （远大于 4 跳的 $4\ \mu\text{s}$ 延迟下界，处于带宽受限区间。）

3. **$\text{AllReduce}_Z([B_X, D_Y]\{U_Z\})$**：每个部分和已被 $X, Y$ 切分为 $2BD / (|X|\cdot|Y|)$ 字节，AllReduce 代价为 AllGather 的 2 倍：
   $$T_3 = \frac{2 \cdot 2BD}{|X| \cdot |Y| \cdot W_{\text{ici}}} = \frac{4 \times 1024 \times 4096}{16 \times 9 \times 10^{10}} \approx 11.6\ \mu\text{s}$$

**进阶优化（利用闲置复制轴）**：第 (1) 问和第 (2) 问均非最优！因为数组沿闲置的 $Z$ 轴复制，每台设备可先执行零通信本地切片 $[B_X, D_Y] \to [B_{XZ}, D_Y]$，再执行 $\text{AllGather}_{XZ}$（或 $\text{AllGather}_{XYZ}$），调动空闲的 $Z$ 轴链路参与并发传输。这可将第 (1) 问降至 $23 / 2 = 11.5\ \mu\text{s}$，第 (2) 问降至 $46 \times (2/3) \approx 31\ \mu\text{s}$。

{% enddetails %}

**问题 3 [延迟受限的 AllGather]**：假设执行 $\text{AllGather}_X([B_X])$，但 $B = 128$ 极小。在设备网格为 `Mesh({'X': 4, 'Y': 4, 'Z': 4})` 的 TPU v4p 4×4×4 切片上（`bfloat16`），耗时多久？*提示：检查是否处于延迟受限区间。*

{% details 点击展开解答 %}

`bf16[128]` 总大小为 $128 \times 2 = 256$ B，每台设备仅持 $256 / 4 = 64$ B。在单向带宽 $W_{\text{uni}} = 4.5 \times 10^{10}$ B/s 下，单跳传输耗时仅 $64 / 4.5\text{e10} \approx 1.4\ \text{ns} \ll 1\ \mu\text{s}$，完全落入**延迟受限区间**。长度为 4 的轴带环回连接，双向环只需 $4 / 2 = 2$ 跳，因此总耗时估算约为 **$2\ \mu\text{s}$**。

{% enddetails %}

**问题 4 [矩阵乘法策略对比]**：计算 $X[B, D] \cdot_D Y[D_X, F] \to Z[B, F]$ 有两种方案：
* **策略 1（情形 2 标准方案）**：先 $\text{AllGather}_X(Y[D_X, F])$，再对完全复制的矩阵相乘；
* **策略 2（替代方案）**：直接对局部切片执行本地乘法 $X[B, D_X] \cdot_D Y[D_X, F] \to Z[B, F]\{U_X\}$，再执行 $\text{AllReduce}_X(Z[B, F]\{U_X\})$。

两种策略各自执行了多少 FLOPs 和多少通信？何时哪一种更优？

{% details 点击展开解答 %}

设单卡算力为 $C$，双向 ICI 带宽为 $W_{\text{ici}}$，典型比值 $\alpha_{\text{ici}} = C / W_{\text{ici}} \approx 2550$，精度为 `bf16`（2 B/元素）。

1. **策略 1（先 AllGather $Y$ 再全量计算）**：
   * 通信：$2DF$ 字节，耗时 $T_{\text{comms, 1}} = \dfrac{2DF}{W_{\text{ici}}}$；
   * 计算：每卡执行完整 $2BDF$ FLOPs，耗时 $T_{\text{math, 1}} = \dfrac{2BDF}{C}$；
   * 总耗时：
     $$T_{\text{Strategy 1}} = \max\left(\frac{2BDF}{C},\ \frac{2DF}{W_{\text{ici}}}\right)$$
   * 通信受限条件：$\dfrac{2DF}{W_{\text{ici}}} > \dfrac{2BDF}{C} \iff B < \dfrac{C}{W_{\text{ici}}} \approx 2550$。

2. **策略 2（切片本地计算再 AllReduce $Z$）**：
   * 计算：每卡 FLOPs 减为 $1/|X|$，耗时 $T_{\text{math, 2}} = \dfrac{2BDF}{|X| \cdot C}$；
   * 通信：对 $2BF$ 字节的 $Z$ 执行 AllReduce（2 倍因子），耗时 $T_{\text{comms, 2}} = \dfrac{4BF}{W_{\text{ici}}}$；
   * 总耗时：
     $$T_{\text{Strategy 2}} = \max\left(\frac{2BDF}{|X| \cdot C},\ \frac{4BF}{W_{\text{ici}}}\right)$$
   * 计算受限条件：$\dfrac{2BDF}{|X| \cdot C} > \dfrac{4BF}{W_{\text{ici}}} \iff \dfrac{D}{2|X|} > \dfrac{C}{W_{\text{ici}}} \approx 2550 \iff |X| < \dfrac{D}{5100}$。对于 $D \approx 8192$ 需 $|X| < 2$，因此**策略 2 几乎总是通信受限**（$T_{\text{Strategy 2}} = \dfrac{4BF}{W_{\text{ici}}}$）。

3. **分情况对比胜负**：
   * **当 $B < 2550$（两者均通信受限）**：
     $$T_{\text{comms, 2}} < T_{\text{comms, 1}} \iff \frac{4BF}{W_{\text{ici}}} < \frac{2DF}{W_{\text{ici}}} \iff D > 2B$$
     当 $D > 2B$（且 $2B < 5100$）时策略 2 更快。
   * **当 $B > 2550$（策略 1 计算受限，策略 2 通信受限）**：
     $$T_{\text{comms, 2}} < T_{\text{math, 1}} \iff \frac{4BF}{W_{\text{ici}}} < \frac{2BDF}{C} \iff D > 2 \cdot \frac{C}{W_{\text{ici}}} \approx 5100$$
     对大模型而言通常成立，因此策略 2 反而更快！

4. **为什么实践中不总使用策略 2？** 在真实的 FSDP 等并行训练（见[第 5 部分](../training)）中，权重虽沿数据并行轴 $X$ 分片，但激活矩阵 $X$ **同时已经沿 $X$ 轴按批次维度分片**（即 $X[B_X, D]$），并非此处假设的完全复制激活 $X[B, D]$，因此本题这种孤立场景在实践中较少出现。

{% enddetails %}

**问题 5 [最小延迟]**：在 TPU v4p 4×4×4 上以最低延迟计算 $A[I, J] \cdot_J B[J, K] \to C[I, K]$。输入可任意分片，但最终输出必须完全复制。应如何分片输入？总 FLOPs 和通信时间分别是多少？

{% details 点击展开（部分）解答 %}

最有可能胜出的 4 种候选方案：
1. $A[I_{XYZ}, J] \cdot B[J, K]$ + 末尾执行 `AllGather`
2. $A[I, J] \cdot B[J, K_{XYZ}]$ + 末尾执行 `AllGather`
3. $A[I, J_{XYZ}] \cdot B[J_{XYZ}, K]$ + 末尾执行 `AllReduce`
4. $A[I, J] \cdot B[J, K]$（完全复制，无通信但算力不并行）

除方案 (4) 外，方案 (1)、(2)、(3) 的单卡计算时间均为 $\dfrac{2IJK}{64 \cdot C}$，差异完全取决于末尾通信开销：方案 (1) 与 (2) 末尾均为一次 3 轴 AllGather（耗时 $\dfrac{2IK}{3 W_{\text{ici}}}$），是方案 (3) 末尾 AllReduce（$\dfrac{4IK}{3 W_{\text{ici}}}$）的一半。因此 **方案 (1) 与方案 (2) 同等最优**。

{% enddetails %}

**问题 6**：假设在 TPU v5e 4×4 上执行 $A[I_X, J_Y] \cdot_J B[J_Y, K] \to C[I_X, K]$。需要执行什么通信操作？通信与计算各耗时多少？
* 如果是 $A[I_X, J] \cdot_J B[J_X, K_Y] \to C[I_X, K_Y]$ 呢？（训练标准配置：数据并行 + 张量并行 + ZeRO 分片）
* 如果是 $A[I_X, J] \cdot_J B[J, K_Y] \to C[I_X, K_Y]$ 呢？（推理标准配置：纯张量并行 + 数据并行）

**问题 7 [Transformer FFN 显存受限最优分片]**：典型 Transformer 前馈块含两个权重矩阵 $W_{\text{in}}[D, F]$ 和 $W_{\text{out}}[F, D]$（$F \gg D$），计算为 $In[B, D] \cdot W_{\text{in}}[D, F] \cdot W_{\text{out}}[F, D]$。取 $D = 8192$、$F = 32768$、$B = 128$（全 `bfloat16`），在 TPU v5e 2×2 切片上运行，**每张 TPU 仅剩 300 MB 可用显存**。应如何分片 $In$、$W_{\text{in}}$、$W_{\text{out}}$ 和 $Out$ 才能在不超过显存上限的前提下使总耗时最小？*提示：输出无需完全复制，但应与输入分片相同以便堆叠多层。*

{% details 点击展开（部分）解答 %}

**显存核算**：单个权重矩阵占用 $2 \times 8192 \times 32768 = 536.9\ \text{MB}$（两个权重合计超过 1 GB），而激活张量 `In` 仅占 $2 \times 128 \times 8192 = 2.1\ \text{MB}$。由于单卡仅有 300 MB 空闲显存，权重必须沿全部 4 张卡分片（每卡各持 134 MB）：

1. **FSDP 方案**：$In[B_X, D] \cdot W_{\text{in}}[D_{XY}, F] \cdot W_{\text{out}}[F, D_{XY}] \to Out[B_X, D]$
2. **张量并行（TP）方案**：$In[B, D_{XY}] \cdot W_{\text{in}}[D, F_{XY}] \cdot W_{\text{out}}[F_{XY}, D] \to Out[B, D_{XY}]$

因为 $B = 128$ 远小于 $D, F$，方案 1 必须在两层乘法前分别对 537 MB 的权重矩阵执行 AllGather，通信极其昂贵；而方案 2 仅需在开头对 2.1 MB 的小激活做一次 AllGather，在末尾对 2.1 MB 的部分和做一次 ReduceScatter（比 AllReduce 更便宜）。具体数值计算留作练习完成。

{% enddetails %}

**问题 8 [编程挑战]**：以第 01 节代码为模板，分配分片数组并使用 `pmap` 或 `shard_map` 对 4 个核心通信原语（`jax.lax.all_gather`、`jax.lax.psum`、`jax.lax.psum_scatter` 与 `jax.lax.all_to_all`）分别进行基准测试（benchmark），核对各函数的语义与实测耗时。

**问题 9 [情形 2 的替代策略与通信开销比]**：针对 $A[I, J_X] *_J B[J, K] \to C[I, K]$，考虑如下两步替代算法：
1. $C[I, K]\{U_X\} = A[I, J_X] \cdot B[J_X, K]$
2. $C[I, K] = \text{AllReduce}(C[I, K]\{U_X\})$

请回答：
1. 对矩阵 $A[N, M]$ 与 $B[M, K]$（$A$ 以 $A[I, J_X]$ 分片在 $N_D$ 台设备上），用显式下标写出该算法，说明每台设备执行的计算。
2. 若允许最终输出保持分片（沿 $N$ 维或 $K$ 维均可），上述算法如何修改？
3. 仅比较通信代价，第 (2) 问版本与“先对 $A$ 执行 AllGather 再做矩阵乘法”的通信开销之比是多少？

{% details 点击展开解答 %}

1. 每台设备先计算外积部分和 $O[N, K]$：$o_{kj} = \sum_{i \in \mathcal{I}_d} a_{ki} b_{ij}$，其中索引集合 $\mathcal{I}_d$ 仅覆盖驻留于第 $d$ 台设备上的收缩维下标（例如 $M = 16, N_D = 4$ 时，设备 0 遍历 `{0, 1, 2, 3}`、设备 1 遍历 `{4, 5, 6, 7}`、设备 2 遍历 `{8, 9, 10, 11}`、设备 3 遍历 `{12, 13, 14, 15}`）。随后对各设备上的 $O[N, K]$ 部分和执行 `AllReduce` 得到完整 $O[N, K]$。
2. 将第 2 步的 `AllReduce` 替换为 `ReduceScatter`，可直接输出 $[N_X, K]$ 或 $[N, K_X]$，通信代价减半。
3. 在带宽受限区间内，AllGather 与 ReduceScatter 的耗时公式同为 $V / W_{\text{ici}}$，直接正比于所操作完整矩阵的字节数：
   * “先 AllGather $A$ 再相乘”：通信量 $\propto NM$；
   * “先局部乘再 ReduceScatter $O$”：通信量 $\propto NK$。
   * 两者通信开销之比为 $\dfrac{NM}{NK} = \dfrac{M}{K}$。

{% enddetails %}

**问题 10 [AllToAll 的 4 倍加速因子完整推导]**：在吞吐受限区间内，双向环上 AllToAll 的耗时比 AllGather / ReduceScatter 低 4 倍。请分 6 步推导该因子并分析单向链路的差异：
1. **单向环 AllGather / ReduceScatter**：$D$ 台设备成环，对 $N \times N$ 矩阵 $A[I_X, J]$（设 $D \mid N$）执行操作，计算流经**单条** ICI 链路的标量总数。
2. **单向环 AllToAll**：与 AllGather 有何不同？计算流经单条 ICI 链路的标量总数。
3. 计算 (1) 与 (2) 的比值，并解释该因子的数学来源。
4. 引入双向通信后，AllGather 总耗时如何变化？
5. 引入双向通信后，AllToAll 总耗时如何变化？
6. 综合说明为什么双向环上 AllGather 与 AllToAll 的耗时之比为 4。

{% details 点击展开完整 6 步解答 %}

1. **单向环 AllGather / ReduceScatter**：每步每台设备向近邻发送一整条分片（含 $\dfrac{N}{D} \times N = \dfrac{N^2}{D}$ 个标量），共执行 $D - 1$ 步。流经单条 ICI 链路的标量总数为：
   $$\frac{N^2}{D} \cdot (D - 1) = N^2 \left(1 - \frac{1}{D}\right) \xrightarrow{D \gg 1} N^2$$

2. **单向环 AllToAll**：与 AllGather 不同，单台设备的分片无需发送给所有其他设备。以 $D = 4$ 的设备 0 为例，将其分片细分为 4 个大小为 $N^2 / D^2$ 的子块 $[A, B, C, D]$：$A$ 原地保留；第 1 步发 $B, C, D$（3 块）给设备 1；第 2 步转发 $C, D$（2 块）给设备 2；第 3 步转发 $D$（1 块）给设备 3。推广至一般 $D$，流经单条 ICI 链路的标量总数为：
   $$\frac{N^2}{D^2} \sum_{k=1}^{D-1} k = \frac{N^2}{D^2} \cdot \frac{D(D - 1)}{2} = \frac{N^2}{2}\left(1 - \frac{1}{D}\right) \xrightarrow{D \gg 1} \frac{N^2}{2}$$

3. **单向比值**：比值为 $\dfrac{1}{2}$。其来源是等差数列求和与常数求和的比值：AllGather 每跳都传 $D$ 个子块，总计 $\sum_{k=1}^{D-1} D \approx D^2$；而 AllToAll 每过一跳卸下目的地为当前节点的 1 个子块，总计 $\sum_{k=1}^{D-1} k = \dfrac{D(D-1)}{2} \approx \dfrac{D^2}{2}$。

4. **双向环对 AllGather 的加速**：每条分片可沿两个方向同时传递，单条链路承载的标量数减半，总耗时降为单向情形的 **$1/2$**（即 **2 倍**加速）。

5. **双向环对 AllToAll 的加速**：将分片分为左右两半分别向较近方向路由，最大跳数由 $D - 1$ 缩短为 $\lfloor D / 2 \rfloor$。单条方向链路上的子块跳数求和变为：
   $$\sum_{k=1}^{D/2} k = \frac{(D/2)(D/2 + 1)}{2} \xrightarrow{D \gg 1} \frac{D^2}{8}$$
   与单向情形的 $\dfrac{D^2}{2}$ 相比，单链路流量降至 **$1/4$**（获得 **4 倍**加速）。

6. **4 倍差距的最终合成**：在单向环下，AllToAll 本已比 AllGather 快 **2 倍**；切换为双向环后，AllGather 提速 2 倍，而 AllToAll 提速 **4 倍**（额外再赚得 2 倍）。两者相乘得双向环下的总耗时比为 $2 \times \dfrac{4}{2} = \mathbf{4}$。

{% enddetails %}

<h3 class="next-section">第 3 部分到此结束！点击<a href="../transformers/">这里</a>继续阅读第 4 部分（Transformer 数学）！</h3>
