---
title: "Part 4：你必须懂的 Transformer 数学"
---

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">① 6ND 训练算力法则</div>
    <p>单个矩阵乘法的前向传播消耗 $2NPM$ FLOPs，反向传播计算参数与激活梯度消耗 $4NPM$ FLOPs；全模型汇总后，每 token 训练消耗约 $6P$ FLOPs。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">② T &gt; 8D 计算拐点</div>
    <p>MLP 与线性投影在常规上下文中占据算力主导。按标准配置推导，仅当序列长度满足 $T &gt; 8D$ 时，点积注意力的二次方 FLOPs 才会反超矩阵乘法。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">③ KV Cache 与 GQA/MQA</div>
    <p>推理阶段 KV Cache 的张量形状为 $[2, S, L, K, H]$，总字节数为 $2BSLKH \cdot b_{\text{kv}}$。通过 GQA/MQA 降低 KV 头数 $K \ll N$，可按比例 $G = N/K$ 线性压缩显存。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">④ MoE、重计算与 FlashAttention</div>
    <p>MoE 将总参数量与单 token 激活量解耦；梯度检查点以额外 $2P$ 重算 FLOPs 换取 $20\times$ 激活显存缩减；FlashAttention 借由在线 Softmax 重缩放消除 $O(S^2)$ HBM 读写。</p>
  </div>
</div>

> **本章导读**：本章从底层的点积与张量缩并出发，逐行推导现代解码器 Transformer 的参数量、前向/反向 FLOPs（$6ND$ 法则）、注意力与 MLP 的算力交叉点（$T > 8D$）、KV Cache 显存公式，以及 MoE、梯度检查点与 FlashAttention 在线 Softmax 的精确代数形式。

---

## <span class="step-badge">01</span> 点积、张量缩并与 6ND 推导

现代神经网络的绝大多数浮点运算（FLOPs）都表现为**张量缩并（Tensor Contraction）**。我们先定义向量 $x, y$ 与矩阵 $A, B$ 的形状：

$$
\def \red#1{\textcolor{red}{#1}}
\def \green#1{\textcolor{green}{#1}}
\def \blue#1{\textcolor{blue}{#1}}
\def \purple#1{\textcolor{purple}{#1}}
\def \orange#1{\textcolor{orange}{#1}}
\def \gray#1{\textcolor{gray}{#1}}

\begin{array}{cc}
\textrm{array}  & \textrm{shape} \\ \hline
x               & \textrm{[P]}   \\
y               & \textrm{[P]}   \\
A               & \textrm{[N, P]} \\
B               & \textrm{[P, M]} \\
\hline
\end{array}
$$

从一维到高维，FLOPs 的计数遵循统一规则：
- **点积** $x \cdot y = \sum_{p=1}^P x_p y_p$：执行 $P$ 次乘法与 $P$ 次加法（严格为 $P-1$ 次加法，大维度下忽略 $-1$），总计 **$2P$ FLOPs**。
- **矩阵-向量乘法** $Ax$：对 $A$ 的 $N$ 行分别与 $x$ 做长度为 $P$ 的点积，总计 **$2NP$ FLOPs**。
- **矩阵-矩阵乘法** $AB$：对 $B$ 的 $M$ 列分别执行矩阵-向量乘法，总计 **$2NPM$ FLOPs**。
- **一般张量缩并**：对任意高维张量 $C$ 与 $D$，若部分轴为<span style="color:red">**缩并维度（Contracting）**</span>、部分轴为<span style="color:blue">**批处理维度（Batching）**</span>（例如 $C[\blue{GH}IJ\red{KL}] \cdot D[\blue{GH}MN\red{KL}]$），则总 FLOPs 等于所有出现过的维度长度乘积的 **2 倍**，其中批处理维度与缩并维度**仅各计一次**（上例为 $2\blue{GH}IJMN\red{KL}$）。若不存在缩并维度（仅为逐元素相乘），则没有系数 2。<d-footnote><b>缩并维度（Contracting dimensions）</b>是指运算过程中会被求和消去的轴（同时出现在两个输入中，但不会出现在输出中），例如矩阵乘法中的内维。<b>批处理维度（Batching dimensions）</b>是指同时出现在两个输入中并原样保留到输出的共享轴；它们用于索引彼此独立的子问题，因此在统计 FLOPs 时不会重复相乘。用 einsum 的语言来说：同时出现在两个输入和输出中的标签是批处理维度；同时出现在两个输入但未出现在输出中的标签是缩并维度。</d-footnote>

$$
\begin{array}{ccc}
\textrm{Operation} & \textrm{FLOPs} & \textrm{Data (elements)} \\
\hline
x \cdot y  & 2P   & 2P      \\
A x        & 2NP  & NP + P  \\
AB         & 2NPM & NP + PM \\
[c_0,\dots,c_N] \cdot [d_0,\dots,d_N] &
2 \prod c_i \times \prod_{\substack{d_j \notin \blue{BATCH} \\ d_j \notin \red{CONTRACT}}} d_j
&
  \prod c_i + \prod d_j \\
\hline
\end{array}
$$

<div markdown=1 class="intuition-box">
<header class="box-label">核心直觉 · 立方计算与平方访存</header>

当矩阵维度均为 $N$ 时，矩阵乘法 $AB$ 的计算量按 $2N^3 = O(N^3)$ 增长，而输入数据量按 $2N^2 = O(N^2)$ 增长，二者的比值（算术强度）随维度线性增大：

$$\text{Arithmetic Intensity} = \frac{2N^3}{2N^2 \cdot b} = \frac{N}{b} \propto O(N)$$

这意味着随着模型宽度与批量规模扩大，矩阵乘法越容易达到硬件算力上限（Compute-Saturated）。这是主流大模型架构以矩阵乘法为核心的根本硬件原因。

</div>

{% include figure.liquid path="assets/img/matmul-flops.gif" class="img-fluid" caption="<b>图：</b>张量缩并 FLOPs 计算示意——将所有独立维度的长度相乘并乘以系数 2（乘加运算），缩并维度与批处理维度各计一次。" %}

### 逐步推导：为什么训练算力是前向的 3 倍（$2P + 4P = 6P$）？

设输入激活矩阵为 $A \in \mathbb{R}^{N \times P}$（$N$ 为当前批次的 token 总数），权重矩阵为 $B \in \mathbb{R}^{P \times M}$（参数量 $P_{\text{param}} = PM$），线性层输出为 $C = AB \in \mathbb{R}^{N \times M}$。在反向传播到达本层时，已知损失函数 $L$ 对输出的梯度 $\frac{\partial L}{\partial C} \in \mathbb{R}^{N \times M}$。

<div markdown=1 class="formula-card">
<header class="box-label">逐步推导 · 单线性层前向 + 反向完整 FLOPs 核算</header>

**步骤 1 — 前向传播（Forward Pass）**

$$C[N, M] = A[N, \red{P}] \cdot B[\red{P}, M] \implies \text{FLOPs}_{\text{fwd}} = 2NPM$$

**步骤 2 — 反向传播之一：求权重梯度 $\frac{\partial L}{\partial B}$（用于更新参数 $B$）**

由矩阵微积分链式法则，将 $A$ 转置为 $A^T[P, N]$ 并沿维度 $N$ 缩并：

$$\frac{\partial L}{\partial B}[P, M] = A^T[P, \red{N}] \cdot \left(\frac{\partial L}{\partial C}\right)[\red{N}, M] \implies \text{FLOPs}_{\nabla B} = 2PNM = 2NPM$$

**步骤 3 — 反向传播之二：求激活梯度 $\frac{\partial L}{\partial A}$（用于继续向前一层反传）**

将 $B$ 转置为 $B^T[M, P]$ 并沿维度 $M$ 缩并：

$$\frac{\partial L}{\partial A}[N, P] = \left(\frac{\partial L}{\partial C}\right)[N, \red{M}] \cdot B^T[\red{M}, P] \implies \text{FLOPs}_{\nabla A} = 2NMP = 2NPM$$

**步骤 4 — 汇总训练总算力**

$$\begin{align*}
\text{FLOPs}_{\text{train}} &= \underbrace{2NPM}_{\text{Forward}} + \underbrace{(2NPM + 2NPM)}_{\text{Backward} = 4NPM} \\
&= 6NPM = 6 \cdot \underbrace{N}_{\text{tokens}} \cdot \underbrace{(PM)}_{\text{params } P_{\text{param}}}
\end{align*}$$

按单 token 计：前向传播为 **$2P_{\text{param}}$ FLOPs/token**，反向传播为 **$4P_{\text{param}}$ FLOPs/token**，训练总计精确为 **$6P_{\text{param}}$ FLOPs/token**。

</div>

---

## <span class="step-badge">02</span> Transformer 架构与单字母维度约定

我们不再从头介绍 Transformer 原理（如需回顾可参阅 [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) 与[原始 Transformer 论文](https://arxiv.org/abs/1706.03762)），而是直接建立全书通用的**单字母张量维度符号体系**：

| 符号 | 维度定义 | 典型量级参考（LLaMA-3 70B） |
| :--- | :--- | :--- |
| **$B$** | 批次大小（Batch Size，序列条数） | $1 \sim 1024+$ |
| **$T$ / $S$** | Query 序列长度 / Key-Value 序列长度（自注意力中 $T=S$，解码步 $T=1$） | $4\text{K} \sim 128\text{K}$ |
| **$D$** | 模型隐藏维度（$d_{\text{model}}$） | $8192$ |
| **$F$** | MLP 隐层宽度（$d_{\text{ff}}$，典型值为 $3.5D \sim 4D$） | $28672$ |
| **$N$ / $K$** | Query 头数 / Key-Value 头数（GQA 要求 $K \mid N$，分组比 $G = N/K$） | $N=64,\; K=8,\; G=8$ |
| **$H$** | 单个注意力头的维度（通常满足 $NH = D$） | $128$ |
| **$L$** | Transformer 层数 | $80$ |
| **$V$** | 词表大小（Vocabulary Size） | $32\text{K} \sim 128\text{K}$ |

下图给出了标准解码器（Decoder）Transformer 单层从上到下的完整张量形状变换：

{% include figure.liquid path="assets/img/transformer-diagram.png" class="img-fluid" caption="<b>图：</b>标准 Transformer 单层的数据流与张量形状。红色标注缩并维度，蓝色标注批处理维度。每个算子的左上方为输入形状、右上方为权重形状、下方为输出形状（例如门控 einsum 的输入形状为 BTD，权重形状为 DF）。" %}

现代 LLM 相对原始架构有三个关键设计变体，直接影响参数量与访存账本：

<div class="compare-grid">
<div markdown=1 class="compare-card">
#### ① 门控 einsum（SwiGLU / GLU）<d-cite key="glu"></d-cite>
将升维投影拆为两个并行矩阵 $W_{\text{In1}}, W_{\text{In2}} \in \mathbb{R}^{D \times F}$，经激活函数后逐元素相乘实现[门控机制](https://arxiv.org/abs/2002.05202)。
- **单层 MLP 参数**：$3DF$（经典双矩阵 MLP 为 $2DF$，工程上常放大 $F$ 以保持总参数量一致）。
- **应用**：LLaMA、DeepSeek 等现代模型的主流选择。
</div>
<div markdown=1 class="compare-card">
#### ② MHA / GQA / MQA 注意力头配置
- **MHA**：$K = N$，每个 Q 头对应独立的 K、V 头。
- **[MQA](https://arxiv.org/abs/1911.02150)** <d-cite key="mqa"></d-cite>：$K = 1$，所有 $N$ 个 Q 头共享 1 组 K、V。
- **[GQA / GMQA](https://arxiv.org/abs/2305.13245)** <d-cite key="gmqa"></d-cite>：$K$ 整除 $N$，每 $G = N/K$ 个 Q 头共享 1 组 K、V。
- *注*：自注意力满足 $T = S$；交叉注意力中 $T$ 与 $S$ 可以不同。
</div>
<div markdown=1 class="compare-card">
#### ③ Pre-Norm 与 Post-Norm
- **Pre-Norm**（上图结构，如 LLaMA-3）：LayerNorm 位于残差分支内部，写作 `x + attn(norm(x))`，梯度流更稳定。
- **Post-Norm**（原始论文）：LayerNorm 位于残差相加之后，写作 `norm(x + attn(x))`。
</div>
</div>

---

## <span class="step-badge">03</span> 逐层参数量、FLOPs 与 $T > 8D$ 拐点推导

下面先逐项核算 **Transformer 单层**的参数量与**训练 FLOPs**（单次前向推理 FLOPs 严格为训练 FLOPs 的 $1/3$）。

### 1. MLP 块

包含两次升维矩阵乘法、一次逐元素门控组合（$O(BTF)$，一阶近似可忽略）以及一次降维输出矩阵乘法：

$$
\begin{array}{ccc}
\textrm{operation} & \textrm{train FLOPs} & \textrm{params} \\
\hline \\
A[B,T,\red{D}] \cdot W_{in1}[\red{D}, F] & 6BTDF & DF \\[10pt]
A[B,T,\red{D}] \cdot W_{in2}[\red{D}, F] & 6BTDF & DF \\[10pt]
\sigma\left(A_{in1}\right)[B,T, F] * A_{in2}[B,T, F] & \gray{O(BTF)} & - \\[10pt]
A[B,T,\red{F}] \cdot W_{out}[\red{F}, D] & 6BTDF & DF \\[10pt]
\hline \\
\textbf{单层 MLP 合计} & \approx 18BTDF & 3DF
\end{array}
$$

### 2. 注意力层（QKVO 投影 + 点积注意力）

对于通用的分组查询注意力（GQA，假设 $Q, K, V$ 共享单头维度 $H$），先核算四个线性投影矩阵乘法：

$$
\begin{array}{ccc}
\textrm{operation} & \textrm{train FLOPs} & \textrm{params} \\
\hline \\
A[B,T,\red{D}] \cdot W_{Q}[\red{D}, N, H] & 6BTDNH & DNH \\[10pt]
A[B,T,\red{D}] \cdot W_{K}[\red{D}, K, H] & 6BTDKH & DKH \\[10pt]
A[B,T,\red{D}] \cdot W_{V}[\red{D}, K, H] & 6BTDKH & DKH \\[10pt]
A[B,T,\red{N}, \red{H}] \cdot W_{O}[\red{N}, \red{H}, D] & 6BTDNH & DNH \\[10pt]
\hline \\
\textbf{QKVO 投影合计} & 12BTD(N+K)H & 2D(N+K)H
\end{array}
$$

再核算无参数的**点积注意力（Dot-Product Attention）**。利用 $N = KG$，将 $Q$ 视图写为 $[B, T, K, G, H]$，沿批处理维度 $\blue{B}, \blue{K}$ 并行执行 $Q \cdot K^T$、沿 $S$ 维的 Softmax 以及概率矩阵与 $V$ 的乘积：

$$
\begin{array}{cc}
\textrm{operation} & \textrm{train FLOPs} \\
\hline \\[3pt]
Q[\blue{B}, T, \blue{K}, G, \red{H}] \cdot K[\blue{B}, S, \blue{K}, \red{H}]
& 6BTSKGH = 6BTSNH  \\[3pt]
\textrm{softmax}_S \;\; L[B, T, S, K, G] & \gray{O(BTSKG) = O(BTSN)} \\[3pt]
S[\blue{B}, T, \red{S}, \blue{K}, G] \cdot V[\blue{B}, \red{S}, \blue{K}, H]
& 6BTSKGH = 6BTSNH \\[3pt]
\hline \\
\textbf{点积注意力合计} & \approx 12BTSNH = 12BT^2NH \\
\end{array}
$$

> **注 [因果掩码 Causal Masking]**：现代解码器模型采用因果掩码（仅计算下三角位置 $j \le i$），使点积注意力的理论有效 FLOPs **减半**（从 $12BT^2NH$ 降至 $6BT^2NH$）。但在实际执行中，必须使用跳过上三角计算的专用注意力核函数，而非朴素的稠密 einsum，才能真正兑现这一半的计算量缩减。

### 3. 其他运算（LayerNorm 与反嵌入）

每层通常包含 2 个 LayerNorm（分别在 Attention 与 MLP 之前），开销为 $O(BTD)$；模型末端存在全模型仅执行一次的反嵌入（Unembedding）线性投影：

$$
\begin{array}{ccc}
\textsf{operation} & \textsf{train FLOPs} & \textsf{params} \\
\hline \\
2 \times \textrm{layernorm}_D \;\; A[B,T,\red{D}] & \gray{O\left(BTD\right)} & \gray{2D} \\[10pt]
A[B,T,\red{D}] \cdot W_{unembed}[\red{D}, V] & 6BTDV & DV \\
\end{array}
$$

### 4. 汇总：全模型 6ND 法则与 $T > 8D$ 拐点逐步推导

当上下文较短、可忽略点积注意力项时，将 $L$ 层所有矩阵乘法的训练 FLOPs 相加并提取公因式 $6BT$：

<div markdown=1 class="formula-card">
<header class="box-label">逐步推导 · 稠密 Transformer 的 6ND 法则</header>

$$\begin{align*}
\text{Train FLOPs}_{\text{matmuls}} &= \bigl(18BTDF + 12BTD(N+K)H\bigr) L \\
&= 6BT \cdot \bigl(3DF + 2D(N+K)H\bigr) L \\
&= 6 \cdot \underbrace{(BT)}_{\text{num tokens}} \cdot \underbrace{\bigl(3DF + 2D(N+K)H\bigr)L}_{\text{layer parameter count } N_{\text{param}}}
\end{align*}$$

加上末端反嵌入层：$6BTDV = 6 \cdot (BT) \cdot (DV)$，依然精确满足 $6 \cdot \text{num tokens} \cdot \text{parameter count}$。

</div>

现在纳入点积注意力，精确推导**点积注意力 FLOPs 反超所有矩阵乘法 FLOPs 的序列长度临界点**。取标准 MHA 配置：$F = 4D$、$NH = D$、$K = N$、自注意力 $S = T$：

<div markdown=1 class="formula-card">
<header class="box-label">逐步推导 · 注意力与线性层 FLOPs 交叉点（T &gt; 8D）</header>

**步骤 1 — 展开单层线性矩阵乘法总 FLOPs（含 MLP 与 QKVO 投影）**

- MLP 块（代入 $F = 4D$）：$18BTDF = 18BTD(4D) = 72BTD^2$
- QKVO 投影（代入 $K = N$ 与 $NH = D$）：$12BTD(N+K)H = 24BTDNH = 24BTD^2$
- 线性层合计：$72BTD^2 + 24BTD^2 = 96BTD^2$

**步骤 2 — 展开单层点积注意力 FLOPs（代入 $S = T$ 与 $NH = D$）**

$$\text{Attention FLOPs} = 12BT^2NH = 12BT^2D$$

**步骤 3 — 求比值并化简**

$$\frac{\textrm{Attention FLOPs}}{\textrm{Matmul FLOPs}} = \frac{12BT^2D}{96BTD^2} = \frac{12 \cdot T}{96 \cdot D} = \frac{T}{8D}$$

令比值大于 $1$，即得临界条件：

$$\frac{T}{8D} > 1 \iff \mathbf{T > 8D}$$

*延伸验证*：① 若使用 GQA（$K \ll N$），QKVO 投影从 $24BTD^2$ 降至接近 $12BTD^2$，分母变为 $\approx 84BTD^2$，临界点略降至 $T > 7D$；② 若因果掩码通过专用核函数将有效点积注意力减半为 $6BT^2D$，则比值变为 $\frac{T}{16D}$，临界点进一步推迟至 $T > 16D$。

</div>

<div markdown=1 class="intuition-box">
<header class="box-label">核心直觉 · 宽度越大，二次方注意力占比越低</header>

上述比值 $\frac{T}{8D}$ 表明：随着模型宽度 $D$ 增大，线性层 FLOPs 按 $O(D^2)$ 增长，而点积注意力仅按 $O(D)$ 增长，因此大模型中注意力的相对占比反而更低：
- 当 $D \approx 8192$ 时，临界长度在 **$T \approx 64\text{K}$ tokens**；
- 当模型较小（如 Gemma-27B，$D = 4608$）时，临界长度下降至 **$T \approx 37\text{K}$ tokens**。<d-footnote>请注意，一些现代开源模型引入了局部注意力（Local Attention）或其他优化手段，降低了注意力开销，从而改变了这一屋顶线比例。</d-footnote>

至于长上下文带来的显存与访存瓶颈，将在[附录 A](#appendix-a-how-does-flash-attention-work)通过 FlashAttention 展开分析。

</div>

### 标准 MHA Transformer 单层账本汇总表

设采用标准 MHA（批次 $B$、词表 $V$、序列长度 $T$、模型维度 $D = d_{\text{model}}$、前馈维度 $F = d_{\text{ff}}$）：

| 组件（Component） | 单层参数量（Params per layer） | 单层训练 FLOPs（Training FLOPs per layer） |
| :--- | :--- | :--- |
| **MLP（SwiGLU 三矩阵）** | $3DF$ | $18BTDF$ |
| **Attention（MHA）** | $4DNH$ | $24BTDNH + 12BT^2NH$ |
| **其他（LayerNorm）** | $2D$ | $O(BTD)$ |
| **词表（Vocab，全模型总计）** | $DV$（非逐层） | $12BTDV$ |

---

## <span class="step-badge">04</span> 推理阶段的 KV Cache 核算与交互计算器

如[第 7 章](../inference)将详细分析的，LLM 推理分为两个计算特征截然不同的阶段：

<div class="compare-grid">
<div markdown=1 class="compare-card">
#### 预填充（Prefill）
一次性并行处理完整输入 Prompt（$T = S$），计算每一层的 Key 与 Value 投影张量并写入 **KV Cache** 以供后续复用。该阶段算术强度高，通常处于算力受限区。
</div>
<div markdown=1 class="compare-card">
#### 生成（Generation / Decode）
将多个请求的 KV Cache 组织为批次，每步仅对单个新 token（$T = 1$）执行前向传播并读取全部历史 KV。该阶段算术强度极低，高度受限于 HBM 容量与带宽。
</div>
</div>

### 逐步推导：KV Cache 显存占用公式

<div markdown=1 class="formula-card">
<header class="box-label">逐步推导 · KV Cache 张量维度与字节数</header>

1. **单层、单条序列**：注意力层需缓存长度为 $S$ 的历史 Key 张量 $[S, K, H]$ 与 Value 张量 $[S, K, H]$，合计 $2 \cdot S \cdot K \cdot H$ 个元素。
2. **全模型（$L$ 层）单条序列**：沿层维度堆叠，KV Cache 形状为 **$[2, S, L, K, H]$**，元素总数为 $2SLKH$。
3. **批次大小 $B$、每元素占 $b_{\text{kv}}$ 字节**（bf16 取 $b_{\text{kv}} = 2$，int8/fp8 取 $b_{\text{kv}} = 1$）：

$$\text{KV Cache Bytes} = 2 \cdot B \cdot S \cdot L \cdot K \cdot H \cdot b_{\text{kv}}$$

**数值算例**：设中大型 MHA 模型满足 $S = 8192 = 2^{13}$、$L = 64 = 2^6$、$KH = NH = D = 8192 = 2^{13}$，采用 int8 存储（$b_{\text{kv}} = 1$），则**单条序列（$B=1$）**的 KV Cache 体积为：

$$2^1 \times 2^{13} \times 2^6 \times 2^{13} = 2^{33}\text{ Bytes} = 8 \times 2^{30}\text{ Bytes} = \mathbf{8\text{ GiB}}$$

若改为 bf16 存储，单条序列即高达 **16 GiB**。利用 GQA/MQA 将 KV 头数设为 $K = N / G$（$K \ll N$），KV Cache 显存体积严格按分组因子 $G$ 等比例缩小（例如 LLaMA-3 70B 中 $N=64, K=8 \Rightarrow G = 8\times$ 压缩）。

</div>

在下方交互计算器中切换 LLaMA-3 8B / 70B / 405B，调节序列长度 $S$、并发批次 $B$ 与 KV 精度，直接观察参数显存、KV Cache 显存与 Attention FLOPs 占比的量化变化：

<div class="interactive-widget" data-widget="transformer-math"></div>

---

## <span class="step-badge">05</span> 进阶架构数学：混合专家（MoE）与梯度检查点

### 1. 稀疏性与混合专家模型（MoE）<d-cite key="moe"></d-cite>

在一阶近似下，**MoE 模型等价于将标准 Transformer 每层的单个稠密 MLP 替换为 $E$ 个独立 MLP（专家）**，并由门控路由器对每个 token 动态选择激活其中的 $k$ 个专家（满足 $k \ll E$）。

- **稀疏度（Sparsity）**：定义为 $E / k$，工程中常取 $8 \sim 64$（例如 [DeepSeek-V3](https://arxiv.org/pdf/2412.19437) 等效于 $E = 256,\; k = 8$，稀疏度为 $32$）。
- **参数与算力解耦**：相比单个专家，MoE 层的总参数量扩大了 $O(E)$ 倍（$3EDF$），而单 token 实际触发的激活参数与 FLOPs 仅乘以 $k$（单层训练约 $18kBTDF$）。
- **新增通信开销**：MoE 在专家层前后各引入一次 `AllToAll` 集体通信，分别用于将 token 发送至目标专家所在设备以及将专家输出路由回原设备。<d-footnote>严格来说，只有当我们沿着与专家并行相同的网格轴进行数据分片或序列分片时，才会触发这种通信。</d-footnote> 如[Part 3](../sharding)所推导的，在单条双向环形互联轴上，一次 `AllToAll` 的通信代价仅为同数据量 `AllGather` 的 **1/4**。

{% include figure.liquid path="assets/img/moe.png" class="img-fluid img-small" caption="<b>图：</b>含 $n$ 个专家的 MoE 层结构。门控路由器将每个 token 路由至 $k$ 个专家，并对这 $k$ 个 MLP 的输出加权求和。总参数量是单个专家的 $n$ 倍，单 token 仅激活其中的 $k$ 个专家。<a href=\"https://deepgram.com/learn/mixture-of-experts-ml-model-guide\">图片来源</a>。" %}

### 2. 梯度检查点（Gradient Checkpointing / Rematerialization）

反向传播本质上是以显存换算力的动态规划算法：为了避免从头重算带来的 $O(n_{\text{layers}}^2)$ FLOPs，它选择消耗 **$O(n_{\text{layers}})$ 显存**保存前向传播的中间激活值。

例如，对于复合函数 $f(x) = \exp(g(x))$，其导数为：

$$\frac{df}{dx} = \exp\bigl(g(x)\bigr) \cdot \frac{dg}{dx}$$

若要在反向传播中避免任何重算，前向时就必须同时保存 $g(x)$ 与 $\exp(g(x))$。清点 Transformer 单层的所有中间节点，每层约需保存 **20 份**形状为 $[B, T, D]$ 的激活张量。以全局批次 token 数 $B \cdot T = 4\text{M}$、$L = 64$ 层、$D = 8192$、bf16（2 字节）核算全量激活显存：

$$\text{Activation Bytes} = 2 \times 20 \times (4 \times 10^6) \times 8192 \times 64 \approx 8.39 \times 10^{13}\text{ Bytes} \approx \mathbf{84\text{ TB}}$$

为控制显存占用，工程中通过**重物化（Rematerialization）**只保留部分检查点，其余中间值在反向传播时重新前向计算（在 JAX 中使用 [`jax.remat` / `jax.checkpoint`](https://jax.readthedocs.io/en/latest/_autosummary/jax.checkpoint.html) 控制）：

<div class="compare-grid">
<div markdown=1 class="compare-card">
#### 策略 A：块级重计算（Block Remat）
- **保存内容**：每层仅保存 **1 份**输入激活检查点。
- **显存开销**：上述算例从 $84\text{ TB}$ 降至 $84 / 20 = \mathbf{4.2\text{ TB}}$（压缩 $20\times$）。
- **算力开销**：反向时需重算完整前向传播（额外 $+2P$ FLOPs/token），总训练算力由 $6 \cdot P \cdot N_{\text{tok}}$ 增至约 **$8 \cdot P \cdot N_{\text{tok}}$**（$+33\%$）。
</div>
<div markdown=1 class="compare-card">
#### 策略 B：仅保存大矩阵乘法输出（Big Matmuls Only）
- **保存内容**：仅保留每层 7 个主矩阵乘法（Q、K、V、O 与 3 个 MLP）的输出激活。
- **显存开销**：将每层约 **20 份**激活缩减至接近 **7 份**（压缩近 $3\times$）。
- **算力开销**：反向传播中完全避免重算任何大矩阵乘法，仅重算激活函数、LayerNorm 及注意力内部运算。
</div>
</div>

---

## <span class="step-badge">06</span> 附录 A：FlashAttention 是如何工作的？ {#appendix-a-how-does-flash-attention-work}

传统观点认为，点积注意力的 $QK^T$ 矩阵形状为 $[B, T, S, N]$，导致 FLOPs 与显存均随序列长度呈 $O(S^2)$ 增长，从而阻碍长上下文扩展。这一判断存在两项关键修正：

1. **计算量修正**：前文已证明，仅当 $T > 8D$ 时注意力 FLOPs 才占据主导；在训练中，分片后的单层注意力矩阵容量相比 HBM 中的模型权重与激活检查点往往并不算大。
2. **访存与显存修正**：计算精确注意力输出**根本不需要在 HBM 中物化（Materialize）完整的 $T \times S$ 注意力矩阵**。通过分块维护局部统计量，任意时刻仅需常量级片上内存，即可大幅削减 HBM 容量与带宽开销。

在进入公式推导前，可以通过下方交互实验对比 MHA / GQA / MQA 的 KV Cache 显存，以及朴素 $O(S^2)$ 注意力与 FlashAttention 的单层 HBM 访存量差异：

<div class="interactive-widget" data-widget="gqa-flash-lab"></div>

### 逐步推导：在线 Softmax 分块递推与精确重缩放

这一思想最早由 [Rabe 等人（2021）](https://arxiv.org/abs/2112.05682)提出，随后在 [FlashAttention](https://arxiv.org/abs/2205.14135)（Dao 等人，2022）中被转化为面向 SRAM/VMEM 的高效硬件算法。其核心是**沿 K/V 序列维度分块（Chunk / Tile）**，在片上内存中仅维护三个滑动统计量：

1. **$M$**：沿序列持续更新的 $q \cdot k$ **滑动最大值（Running Max）**
2. **$O$**：沿序列持续更新的**注意力 Softmax 输出**
3. **$L$**：**滑动归一化分母** $\sum_i \exp(q \cdot k_i - M)$

回顾带最大值平移项（用于数值稳定）的标准注意力表达式：

$$\text{Attn}(Q, K, V) = \sum_i \frac{\exp(Q \cdot K_i - \max_j Q \cdot K_j)\, V_i}{\sum_l \exp(Q \cdot K_l - \max_j Q \cdot K_j)}$$

由于 $\exp(a_i + b) = \exp(b)\exp(a_i)$，分子分母同乘或同除 $\exp(-M)$ 不改变最终结果。下面给出两段连续分块精确合并的完整代数推导：

<div markdown=1 class="formula-card">
<header class="box-label">逐步推导 · 两块在线 Softmax 分母 $L$ 与输出 $O$ 的精确合并</header>

设 Key/Value 序列被划分为两段连续分块 $(K^1, V^1)$ 与 $(K^2, V^2)$，记打分 $x_i = Q \cdot K_i$。两块各自的局部最大值、局部分母和与局部输出定义为：

$$M^1 = \max_{j \in \mathcal{B}_1} x_j, \qquad L^1 = \sum_{i \in \mathcal{B}_1} \exp(x_i - M^1), \qquad O^1 = \frac{1}{L^1} \sum_{i \in \mathcal{B}_1} \exp(x_i - M^1) V_i$$

$$M^2 = \max_{j \in \mathcal{B}_2} x_j, \qquad L^2 = \sum_{i \in \mathcal{B}_2} \exp(x_i - M^2), \qquad O^2 = \frac{1}{L^2} \sum_{i \in \mathcal{B}_2} \exp(x_i - M^2) V_i$$

**步骤 1 — 更新全局最大值**

$$M^{\text{new}} = \max(M^1, M^2)$$

**步骤 2 — 推导全局归一化分母 $L^{\text{combined}}$**

利用恒等式 $\exp(x_i - M^{\text{new}}) = \exp(M^1 - M^{\text{new}}) \exp(x_i - M^1)$（对分块 2 同理）：

$$\begin{align*}
L^{\text{combined}} &= \sum_{i \in \mathcal{B}_1} \exp(x_i - M^{\text{new}}) + \sum_{i \in \mathcal{B}_2} \exp(x_i - M^{\text{new}}) \\
&= \exp(M^1 - M^{\text{new}}) \sum_{i \in \mathcal{B}_1} \exp(x_i - M^1) + \exp(M^2 - M^{\text{new}}) \sum_{i \in \mathcal{B}_2} \exp(x_i - M^2) \\
&= \exp\bigl(M^1 - \max(M^1, M^2)\bigr) \cdot L^1 + \exp\bigl(M^2 - \max(M^1, M^2)\bigr) \cdot L^2
\end{align*}$$

**步骤 3 — 推导全局注意力输出 $O^{\text{combined}}$**

将相同的指数重缩放因子应用于分子，并代入 $\sum_{i \in \mathcal{B}_m} \exp(x_i - M^m) V_i = L^m O^m$：

$$\begin{align*}
O^{\text{combined}} &= \frac{\sum_{i \in \mathcal{B}_1} \exp(x_i - M^{\text{new}}) V_i + \sum_{i \in \mathcal{B}_2} \exp(x_i - M^{\text{new}}) V_i}{L^{\text{combined}}} \\
&= \frac{\exp(M^1 - M^{\text{new}}) \cdot L^1 O^1 + \exp(M^2 - M^{\text{new}}) \cdot L^2 O^2}{L^{\text{combined}}}
\end{align*}$$

由此可见，合并任意长度分块只需常量级状态 $(M, L, O)$，且结果在数学上与全序列 Softmax **严格等价**。

</div>

{% include figure.liquid path="assets/img/flash-algo.png" class="img-fluid" caption="<b>图：</b>FlashAttention 原论文中的完整分块前向算法——将 Q 分块常驻片上 SRAM（TPU 中对应 VMEM），外层循环流式加载 K/V 分块，在线更新统计量与输出，避免将 $T \times S$ 注意力矩阵写回 HBM。" %}

从硬件视角来看，该算法允许将一小块 $Q$ 与滑动统计量 $(M, L, O)$ 全程保留在片上 **VMEM / SRAM** 中，每次迭代仅从 HBM 流式读入对应 K/V 分块，从而显著提高算术强度并彻底消除中间 $T \times S$ 矩阵的 HBM 读写。

### 反向传播（VJP）的纯局部化恒等式

在训练阶段，FlashAttention 的反向传播（向量-雅可比积 VJP）同样必须避免沿完整序列长度做全局归约。定义 Softmax 概率矩阵：

$$S_{ij} = \frac{e^{\tau q_i \cdot k_j}}{\sum_l e^{\tau q_i \cdot k_l}}$$

已知上游传入梯度 $dO$ 与前向值矩阵 $V$，先求概率矩阵的梯度 $dS$：

$$dS_{ij} = dO_{id} \cdot_d V_{jd} = \sum_d dO_{id} V_{jd}$$

根据 Softmax 的雅可比矩阵求导法则，传回打分矩阵 $q_i \cdot k_j$ 的梯度为：

$$d(q_i \cdot k_j) = \bigl(dS_{ij} - S_{ij} \cdot_j dS_{ij}\bigr) S_{ij}$$

表面上看，标量项 $D_i \equiv S_{ij} \cdot_j dS_{ij}$ 需要沿庞大的 Key **序列长度**维度 $j$ 求和，似乎破坏了分块局部性。通过交换求和次序，我们可以将其精确改写为沿特征**深度**维度 $d$ 的纯局部点积：

<div markdown=1 class="formula-card">
<header class="box-label">逐步推导 · 消除序列维度全局依赖的反向传播恒等式</header>

$$\begin{align*}
S_{ij} \cdot_j dS_{ij} &= \sum_j S_{ij} \, dS_{ij} \\
&= \sum_j \frac{e^{\tau q_i \cdot k_j}}{\sum_k e^{\tau q_i \cdot k_k}} \sum_d dO_{id} V_{jd} \\
&= \sum_d dO_{id} \underbrace{\left(\sum_j \frac{e^{\tau q_i \cdot k_j}}{\sum_k e^{\tau q_i \cdot k_k}} V_{jd}\right)}_{=\, O_{id}\text{（即前向输出）}} \\
&= \sum_d dO_{id} O_{id} = dO_{id} \cdot_d O_{id}
\end{align*}$$

</div>

由于 $O_{id}$ 与 $dO_{id}$ 均已就绪，项 $D_i = dO_{id} \cdot_d O_{id}$ 可在分块循环之前仅沿特征维 $d$ 一次性预计算完成。这使得反向传播（VJP）完全以序列分块**局部化**的方式执行，也为**环形注意力（Ring Attention）**等超长上下文分布式序列并行方案奠定了数学基础。

---

## <span class="step-badge">07</span> 本节核心要点

<p markdown=1 class="takeaway"><strong>要点 1（参数与算力主导）：</strong>在标准架构中，MLP 块（$3DF$ 参数、$18BTDF$ 训练 FLOPs）主导模型参数量；只要满足 $T < 8D$，MLP 与线性投影也主导总计算量，且训练总 FLOPs 可准确近似为 $6 \cdot \text{num\_params} \cdot \text{num\_tokens}$。</p>

<p markdown=1 class="takeaway"><strong>要点 2（KV Cache 与 GQA）：</strong>推理阶段单条序列的 KV Cache 元素量为 $2SLKH$（$K$ 为 KV 头数）。通过 GQA/MQA 降低 $K$ 或引入低秩压缩（如 MLA），是长上下文与高并发部署的核心显存优化手段。</p>

<p markdown=1 class="takeaway"><strong>要点 3（扩展性三项关键机制）：</strong>MoE 通过稀疏路由将容量放大 $O(E)$ 倍同时保持单 token 算力与 $k$ 成正比；梯度检查点将激活显存压缩 $3\times \sim 20\times$；FlashAttention 借由在线 Softmax 重缩放与 VJP 局部化恒等式，消除前反向的 $O(S^2)$ HBM 访存。</p>

---

## <span class="step-badge">08</span> 课后练习题（Q1–Q8）

**问题 1**：一个配置为 $D=4096$、$F=4 \cdot D$、$V=32{,}000$、$L=64$ 的模型共有多少参数？其中注意力参数占比多少？每个 token 的 KV Cache 占用多大空间？*假设满足 $N \cdot H = D$，采用标准多头注意力（MHA）且 KV 以 int8 存储。*

{% details 点击展开解答 %}

1. **总参数量**：计入每层的 MLP（$3DF$）、MHA（$4DNH$）、两个 LayerNorm（$2D$），以及全模型的输入 Embedding 与输出 Unembedding 两个词表矩阵（$2DV$）：

$$\begin{align*}
N_{\text{param}} &\approx L \cdot (3DF + 4DNH + 2D) + 2DV \\
&= 64 \cdot \bigl(3 \cdot 4096 \cdot 16384 + 4 \cdot 4096^2 + 2 \cdot 4096\bigr) + 2 \cdot 4096 \cdot 32000 \\
&\approx 16 \times 10^9 \text{（约 16B 参数）}
\end{align*}$$

2. **注意力参数占比**（以单层主要权重计，$NH = D$、$F = 4D$）：

$$\frac{4DNH}{4DNH + 3DF} = \frac{4D^2}{4D^2 + 12D^2} = \frac{1}{4} = 25\%$$

3. **单 token 的 int8 KV Cache 体积**（$b_{\text{kv}} = 1$、$K = N$）：

$$2 \cdot L \cdot N \cdot H \cdot 1 = 2 \times 64 \times 4096 = 524{,}288\text{ Bytes} = \mathbf{512\text{ KiB / token}}$$

{% enddetails %}

**问题 2**：在网格 `{'X': 4, 'Y': 8, 'Z': 4}` 上执行分片矩阵乘法 $A[B_X, D_Y] *_D W[D_Y, F]$，全集群总共需要执行多少 FLOPs？每颗 TPU 芯片上执行了多少 FLOPs？

{% details 点击展开解答 %}

- 该矩阵乘法的“理论”单份总 FLOPs 为 $2BDF$。
- 由于输入与权重均未沿 `Z` 轴分片（而是在 `Z` 轴上完整复制了 $Z$ 份），集群在 `Z` 轴上执行了 $Z$ 倍重复计算，因此**全集群总 FLOPs** 为：

$$2 \cdot B \cdot D \cdot F \cdot Z$$

- 计算沿 `X` 与 `Y` 轴均匀切分，因此**每颗芯片执行**的 FLOPs 为：

$$\frac{2 \cdot B \cdot D \cdot F}{X \cdot Y}$$

{% enddetails %}

**问题 3**：执行张量缩并 $A[I,J,K,L] * B[I,J,M,N,O] \rightarrow C[K,L,M,N,O]$ 需要多少 FLOPs？

{% details 点击展开解答 %}

识别各维度角色：$I, J$ 同时出现在两个输入中且未出现在输出中，为**缩并维度**；$K, L, M, N, O$ 为非缩并自由维度；不存在同时出现在两输入与输出中的批处理维度。根据张量缩并规则，总 FLOPs 为所有出现过的维度长度乘积的 2 倍：

$$2 \cdot I \cdot J \cdot K \cdot L \cdot M \cdot N \cdot O$$

（若存在共享的批处理轴，该轴在乘积中只需计一次。）

{% enddetails %}

**问题 4**：分组多查询注意力（GMQA，忽略 Q/K/V/O 投影层）的算术强度（Arithmetic Intensity）是多少？*请给出关于 Q 序列长度 $T$、KV 序列长度 $S$ 以及分组因子 $G$ 的函数表达式。* 在什么上下文长度下注意力会进入算力受限（FLOPs-bound）区？给定 TPU 的 HBM 带宽，分析随着上下文长度增长，注意力相对 FFW（MLP）块的有效相对开销如何变化。*提示：假设使用高效的注意力实现，不产生多余的 HBM 读写；分别考虑 $T = S$ 和 $T \ll S$ 两种极限情形。*

{% details 点击展开解答 %}

在 bf16（2 Bytes/elem）精度与高效实现（如 FlashAttention，不把 $T \times S$ 矩阵写回 HBM）下，GMQA 的运算序列为：

$$Q[B,T,N,H] \xrightarrow{\text{reshape}} Q[B, T, K, G, H] \cdot K[B, S, K, H] \to O[B, T, S, K, G]$$

$$U = \operatorname{softmax}_S\bigl(O[B, T, S, K, G]\bigr)$$

$$U[B, T, S, K, G] \cdot V[B, S, K, H] \to X[B, T, K, G, H]$$

1. **HBM 总访存字节数**（读 $Q$、写 $X$、读 $K$、读 $V$，利用 $N = KG$）：

$$\text{Bytes} = 2 \cdot (2BTNH) + 2 \cdot (2BSKH) = 4BTKGH + 4BSKH = 4BHK(TG + S)$$

2. **总计算量（两次矩阵乘法）**：

$$\text{FLOPs} = 2BTSKGH + 2BTSKGH + O(BTSN) \approx 4BTSKGH$$

3. **算术强度表达式**：

$$\text{AI}(T, S, G) = \frac{4BTSKGH}{4BHK(TG + S)} = \frac{TSG}{TG + S}$$

4. **两种极限情形分析**：
   - **预填充 / 训练（$S = T$）**：$\text{AI} = \frac{T^2 G}{T(G+1)} = \frac{TG}{G+1} = O(T)$。在无序列分片时，对照 TPU 约 $240\text{ FLOPs/byte}$ 的算力-带宽拐点，大约在 $S \approx 240$（具体随 $G$ 略变）即可进入算力受限区；进入算力受限区后，注意力相对 FFW 的耗时比与前文 FLOPs 比值 $\frac{T}{8D}$ 一致，随序列长度线性增长。
   - **生成 / 解码（$T = 1 \ll S$）**：$\text{AI} = \frac{SG}{G + S} \xrightarrow{S \to \infty} G$。由于常见模型的分组因子 $G$ 远小于硬件拐点（如 $G = 8 \ll 240$），生成阶段的自注意力**永远处于访存带宽受限区**；不过增大 $G$ 会成比例提高算术强度，使解码注意力更接近算力受限。

{% enddetails %}

**问题 5**：在什么序列长度下，点积自注意力的 FLOPs 恰好等于 QKVO 四个投影矩阵的 FLOPs？

{% details 点击展开解答 %}

以标准 MHA（$K = N$）为例，令单层 QKVO 投影训练 FLOPs 与点积注意力训练 FLOPs 相等：

$$24BTDNH = 12BT^2NH$$

两边消去 $12BTNH$，直接解得：

$$T = 2D$$

例如当 $D = 4096$ 时，临界序列长度为 **$T = 8192$**。这表明在常规上下文长度下，QKVO 四个线性投影矩阵的 FLOPs 依然高于点积注意力本身。

{% enddetails %}

**问题 6**：假设我们在前向传播中仅保存 Transformer 单层中 7 个主矩阵乘法（Q、K、V、O 以及 3 个 FFW/MLP 矩阵）的输出。那么在反向传播时，需要“重物化（Rematerialize）”多少额外的 FLOPs？

{% details 点击展开解答 %}

保存上述 7 个主矩阵乘法的输出后，所有大权重矩阵乘法在反向传播中都无需重算；为了求得 $\frac{\partial L}{\partial W_O}$，唯一必须重物化的较大矩阵计算是注意力内部的前向两次乘积：

$$QK^{\top} \quad \text{与} \quad \operatorname{softmax}(QK^{\top})V$$

二者均为沿 $B$ 与 $N$ 批处理的矩阵乘法，单次前向计算量各为 $2BT^2NH$，因此总计增加的额外重算 FLOPs 为：

$$4 \, B \, T^2 \, N \, H$$

其余需重算的逐元素/归一化小算子开销为：
1. 计算 $\frac{\partial L}{\partial W_{\text{In1}}}$ 与 $\frac{\partial L}{\partial W_{\text{In2}}}$ 所需的 $O(BTD)$（LayerNorm）。
2. 计算 $\frac{\partial L}{\partial W_{\text{Out}}}$ 所需的 $O(BTF)$（门控激活函数）。

{% enddetails %}

**问题 7**：DeepSeek-V3 报告称其在 14.8T tokens 上消耗了 279 万（2.79M）H800 GPU 小时进行训练（[论文来源](https://arxiv.org/pdf/2412.19437v1)）。已知其每 token 激活参数量为 37B，请大致估算他们实现了多高的硬件算力利用率（MFU）？*提示：注意他们使用的是不含结构化稀疏的 FP8 算力。*

{% details 点击展开解答 %}

1. **单卡稠密 FP8 峰值算力**：查阅 [H800 规格表](https://lenovopress.lenovo.com/lp1814.pdf)，启用结构化稀疏时 FP8 峰值为 `3,026 TFLOPs/s`，不含稀疏的稠密 FP8 峰值取其一半，即 `1.513e15 FLOPs/s`。
2. **总硬件算力供给**：

$$\text{Hardware FLOPs} = 2.79 \times 10^6 \times 1.513 \times 10^{15} \times 3600 \approx 1.52 \times 10^{25}\text{ FLOPs}$$

3. **有效模型计算量**（套用 $6ND$ 法则，代入激活参数量 $37\text{B}$）：

$$\text{Model FLOPs} = 6 \times 37 \times 10^9 \times 14.8 \times 10^{12} \approx 3.3 \times 10^{24}\text{ FLOPs}$$

4. **MFU 计算**：

$$\text{MFU} = \frac{3.3 \times 10^{24}}{1.52 \times 10^{25}} \approx \mathbf{21.7}\%$$

{% enddetails %}

**问题 8**：混合专家（MoE）模型包含 $E$ 份标准稠密 MLP 块的副本，每个 token 会激活其中的 $k$ 个专家。在 TPU v5e 上，如果权重以 int8 存储（配合 bfloat16 算力），需要多大的 token 批次大小（Batch Size）才能让 MoE 层进入算力受限（Compute-Bound）区？对于拥有 $E=256$ 个路由专家且 $k=8$ 的 DeepSeek-V3，这个数字是多少？

{% details 点击展开解答 %}

1. **权重读取量**：$E$ 份专家的单个权重矩阵均以 int8（1 Byte/elem）存储，从 HBM 加载全部 $E$ 份权重需读取 $E \cdot D \cdot F$ 字节。
2. **有效计算量**：批次中 $B$ 个 token 各激活 $k$ 个专家，单个权重矩阵执行的前向总计算量为 $2 \cdot k \cdot B \cdot D \cdot F$ FLOPs。
3. **算力受限阈值**：令算术强度大于 TPU v5e 约 $240\text{ FLOPs/byte}$ 的硬件拐点：

$$\frac{2 \cdot k \cdot BDF}{EDF} > 240 \implies \frac{2kB}{E} > 240 \implies \mathbf{B > 120 \cdot \frac{E}{k}}$$

代入 DeepSeek-V3 的路由参数（$E = 256,\; k = 8$）：

$$B > 120 \times \frac{256}{8} = \mathbf{3840}$$

在推理生成阶段，要达到 3840 的单步并发 token 批次相当困难，因此稀疏 MoE 层在低并发解码时极易处于 HBM 带宽受限状态。

{% enddetails %}

<h3 class="next-section">Part 4 到此结束！接下来进入 Part 5，学习如何并行化训练 Transformer：<a href="../training">点击这里 →</a></h3>
