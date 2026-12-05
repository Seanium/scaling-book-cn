---
title: "如何并行化训练 Transformer（How to Parallelize a Transformer for Training）"
---

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">① 强扩展与通信屋顶线</div>
    <p>集群扩展的本质是用单卡矩阵算力 $T_{\text{math}}$ 掩盖片间集合通信 $T_{\text{comms}}$，并结合激活重计算管理 AdamW 显存压力。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">② DP 与 FSDP（ZeRO-3）</div>
    <p>FSDP 将 AllReduce 拆为 AllGather + ReduceScatter，彻底消除参数与优化器冗余，且计算受限阈值仍为 $B/X > C/W_{\text{ici}}$（TPU v5p 为 2550）。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">③ TP 与混合 FSDP + TP</div>
    <p>张量并行上限 $Y < M_Y F / 2550$ 与批次无关；与 FSDP 联用并取最优配比 $X_{\text{opt}}$，可将单卡批次下限压低 8 倍至约 100 tokens。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">④ 流水线并行与跨 Pod 扩展</div>
    <p>流水线按层切分并借助 1F1B / DualPipe 压制气泡；跨 Pod 走数据中心网络（DCN）时，单 Pod 批次需超过 73k tokens。</p>
  </div>
</div>

## <span class="step-badge">01</span> 强扩展的本质与 Transformer 简化建模

在分布式训练中，**强扩展（strong scaling）**意味着：当你把集群芯片数量扩大 $N$ 倍时，训练吞吐量也能线性扩大 $N$ 倍。

如果把单颗加速器的性能看作 **HBM 显存带宽与 MXU 算力（FLOPs）之间的屋顶线博弈**，那么集群层面的强扩展就是将其抬升了一个存储层级——变成了**片间互连带宽（ICI / NVLink / DCN）与单卡矩阵算力之间的重叠博弈**。增加芯片数 $N$ 会同时带来两重压力：集合通信负载上升，而每颗芯片分摊到的本地 FLOPs 反而减少。正如[第 3 节](../sharding/)所示，一旦 `AllGather` 或 `ReduceScatter` 无法被有效计算掩盖，系统就会从**计算受限（compute-bound）**跌入**通信受限（communication-bound）**。

<div class="intuition-box">
<div class="box-label">显存边界：AdamW 显存核算与激活重计算（Rematerialization）</div>

在分析通信瓶颈之前，先明确训练显存的两大开销：

1. **静态显存（参数 + AdamW 优化器状态）**：以 bf16 存储参数（2 字节/参数），以 fp32 存储 Adam 的一阶矩 $m$ 和二阶矩 $v$（共 8 字节/参数）<d-footnote>Adam 需要存储参数、一阶矩累加器和二阶矩累加器。由于参数采用 bfloat16，优化器状态采用 float32，每个参数需要占用 `2 + 8 = 10` 字节。（在部分需要独立保留 fp32 主权重的混合精度框架中，总开销会升至 12–16 字节/参数，但量级规律完全一致。）</d-footnote>，每个参数至少占用 **10 字节**。
2. **动态显存（中间激活值）**：反向传播需要前向激活值来计算权重梯度。在预训练阶段，通过**激活检查点 / 重计算（activation checkpointing / rematerialization）**——即只保留关键层边界的激活，反向时按需重算中间张量——配合足够规模的芯片集群，显存容量通常不再是第一瓶颈。

因此，本章聚焦稠密（dense）Transformer 的**片间通信屋顶线**<d-footnote>本章暂不展开面向 MoE 模型的专家并行（Expert Parallelism，它会大幅扩展设计空间），而是聚焦稠密 Transformer 这一核心基础情形。同时假设单卡批次足够大，使片内 HBM 到 MXU 的搬运能完全与计算重叠。</d-footnote>。

</div>

为了用最简洁的代数刻画所有并行策略，我们先统一符号体系：

| 符号 | 模型参数含义 | 符号 | 硬件与拓扑参数含义 |
| :--- | :--- | :--- | :--- |
| $D$ | $d_{\text{model}}$（隐藏层 / 残差流维度） | $C$ | 单颗芯片算力（FLOPs/s） |
| $F$ | $d_{\text{ff}}$（前馈网络隐藏维度） | $W$ | 双向网络带宽（如 $W_{\text{ici}}$ 或 $W_{\text{dcn}}$） |
| $B$ | **全局**批次总 token 数（非单卡量） | $X$ | 网格轴 $X$ 上的芯片数（通常用于 DP / FSDP） |
| $T$ | 序列长度（Sequence length） | $Y$ | 网格轴 $Y$ 上的芯片数（通常用于 TP） |
| $L$ | Transformer 总层数 | $Z$ | 网格轴 $Z$ 上的芯片数（通常用于 PP） |

正如[第 4 节](../transformers/)所推导，对于大模型而言，在常规上下文长度（约 32k 以内）下，MLP（FFW）占据了绝大部分 FLOPs 与参数。为了抓住通信瓶颈的本质，本章**将每层 Transformer 近似为一个两矩阵堆叠的 MLP 模块**（暂时省略门控矩阵与注意力机制）：

{% include figure.liquid path="assets/img/transformer-layer.png" class="img-fluid" caption="<b>图：</b>简化的 Transformer 层结构。每个前馈网络（FFW）模块被抽象为两个连续矩阵乘法：升维投影 <b>W<sub>in</sub></b>（<code>bf16[D, F]</code>）和降维投影 <b>W<sub>out</sub></b>（<code>bf16[F, D]</code>），输入激活为 <b>In</b>（<code>bf16[B, D]</code>）。" %}

{% details 展开查看：未并行化的基准 Transformer 前向与反向算法 %}

<div markdown=1 class="algorithm">

**前向传播（Forward pass）：** 需要计算 Loss[B]

1.  Tmp[B, F] = In[B, D] \*<sub>D</sub> W<sub>in</sub>[D, F]
2.  Out[B, D] = Tmp[B, F] \*<sub>F</sub> W<sub>out</sub>[F, D]
3.  Loss[B] = ...

**反向传播（Backward pass）：** 需要计算 dW<sub>out</sub>[F, D], dW<sub>in</sub>[D, F]

1.  dOut[B, D] = ...
2.  dW<sub>out</sub>[F, D] = Tmp[B, F] \*<sub>B</sub> dOut[B, D]
3.  dTmp[B, F] = dOut[B, D] \*<sub>D</sub> W<sub>out</sub>[F, D]
4.  dW<sub>in</sub>[D, F] = In[B, D] \*<sub>B</sub> dTmp[B, F]
5.  dIn[B, D] = dTmp[B, F] \*<sub>F</sub> W<sub>in</sub>[D, F] (*传回前一层*)

</div>

记住这 2 次前向矩阵乘法 + 4 次反向矩阵乘法——后文所有并行策略的通信开销，都是把张量分片标注套入这 6 步算出来的。

{% enddetails %}

全书讨论的 **4 种核心训练并行策略**，完全可以由 `In`、`W_in`、`W_out` 和 `Out` 四个张量的分片方式唯一定义：

1. **纯数据并行（Pure DP）**：激活按批次维 $B$ 分片，权重与优化器状态全量复制；仅反向传播通信。

$$\text{In}[B_X, D] \cdot_D W_{\text{in}}[D, F] \cdot_F W_{\text{out}}[F, D] \rightarrow \text{Out}[B_X, D]$$

2. **全分片数据并行（FSDP / ZeRO-3）**：激活、权重与优化器状态全部沿轴 $X$ 分片；前向即时 `AllGather` 权重，反向 `ReduceScatter` 梯度。

$$\text{In}[B_X, D] \cdot_D W_{\text{in}}[D_X, F] \cdot_F W_{\text{out}}[F, D_X] \rightarrow \text{Out}[B_X, D]$$

3. **张量并行（TP / Megatron-LM）**：激活沿 $D$ 分片，权重沿 $F$ 分片；每层 MLP 前后对激活执行 `AllGather` 与 `ReduceScatter`，可与 FSDP 正交组合。

$$\text{In}[B, D_Y] \cdot_D W_{\text{in}}[D, F_Y] \cdot_F W_{\text{out}}[F_Y, D] \rightarrow \text{Out}[B, D_Y]$$

4. **流水线并行（PP）**：权重沿层维 $L$ 分片到轴 $Z$，激活以微批次（microbatch）形式逐跳传递（略微滥用记号）：

$$\text{In}[L_Z, B, D][i] \cdot_D W_{\text{in}}[L_Z, D, F][i] \cdot_F W_{\text{out}}[L_Z, F, D][i] \rightarrow \text{Out}[L_Z, B, D][i]$$

---

## <span class="step-badge">02</span> 纯数据并行（Pure DP）与上下文并行

**分片定义：** $\text{In}[B_X, D] \cdot_D W_{\text{in}}[D, F] \cdot_F W_{\text{out}}[F, D] \rightarrow \text{Out}[B_X, D]$

当整个模型加上优化器状态能轻松装进单颗芯片的 HBM（且单卡批次 $>240$ tokens 以保持片内计算受限）时，纯数据并行是最简单高效的方案。前向传播完全零通信；反向传播在每步结束前，对各卡的本地权重梯度执行 `AllReduce` 求平均，然后各自同步更新权重。

{% include figure.liquid path="assets/img/data-parallelism.png" class="img-fluid" caption="<b>图：</b>纯数据并行前向传播示意图。激活值（左侧）沿批次维度分片，而权重矩阵在每颗 TPU 上完整复制，因此总权重显存占用放大为 $N$ 倍，换来前向传播零通信。" %}

{% details 展开查看：纯数据并行完整前向与反向算法（简记 dL/dOut 为 dOut） %}

<div markdown=1 class="algorithm">

**纯数据并行算法：**

**前向传播：** 需要计算 Loss[B<sub>X</sub>]

1.  Tmp[B<sub>X</sub>, F] = In[B<sub>X</sub>, D] \*<sub>D</sub> W<sub>in</sub>[D, F]
2.  Out[B<sub>X</sub>, D] = Tmp[B<sub>X</sub>, F] \*<sub>F</sub> W<sub>out</sub>[F, D]
3.  Loss[B<sub>X</sub>] = ...

**反向传播：** 需要计算 dW<sub>out</sub>[F, D], dW<sub>in</sub>[D, F]

1.  dOut[B<sub>X</sub>, D] = ...
2.  dW<sub>out</sub>[F, D] {U<sub>X</sub>} = Tmp[B<sub>X</sub>, F] \*<sub>B</sub> dOut[B<sub>X</sub>, D]
3.  dW<sub>out</sub>[F, D] = **AllReduce**(dW<sub>out</sub>[F, D] {U<sub>X</sub>}) (*不在关键路径上，可异步执行*)
4.  dTmp[B<sub>X</sub>, F] = dOut[B<sub>X</sub>, D] \*<sub>D</sub> W<sub>out</sub>[F, D]
5.  dW<sub>in</sub>[D, F] {U<sub>X</sub>} = In[B<sub>X</sub>, D] \*<sub>B</sub> dTmp[B<sub>X</sub>, F]
6.  dW<sub>in</sub>[D, F] = **AllReduce**(dW<sub>in</sub>[D, F] {U<sub>X</sub>}) (*不在关键路径上，可异步执行*)
7.  dIn[B<sub>X</sub>, D] = dTmp[B<sub>X</sub>, F] \*<sub>F</sub> W<sub>in</sub>[D, F] (*供前一层使用*)

</div>

注：虽然全局损失形式上是 **AllReduce**(Loss[B<sub>X</sub>])，但反向传播真正需要跨卡同步的只有权重梯度 `dW_out` 和 `dW_in`。

{% enddetails %}

工程上，纯 DP 有一个非常优良的调度性质：反向传播中的梯度 `AllReduce` **不在计算关键路径（critical path）上**——算出 `dW_out` 后可以立刻发起异步 `AllReduce`，同时 MXU 继续计算 `dTmp` 和前一层的激活梯度，二者天然易于重叠。

**那为什么大模型不能只用纯 DP？** 因为每颗芯片都要存完整的一份参数 + Adam 优化器状态。按 10 字节/参数估算，单卡能装下的最大参数量仅为 $\text{HBM} / 10$：在拥有 96GB HBM 的 TPU v5p 上，哪怕批次只有 1 token、完全不计激活检查点，纯 DP 最多也只能塞下 **~9B 参数**的模型。

<p markdown=1 class="takeaway"><strong>显存上限：</strong>使用 Adam 优化器与纯数据并行时，单卡最大模型规模约为 $\text{num\_params} = \text{HBM per device} / 10$（TPU v5p 上仅约 9B 参数）<d-footnote>该估算尚未计入激活检查点显存，仅代表批次大小为 1 token 时的理论绝对上限。</d-footnote>。要训练十亿级以上的真正大模型，必须对参数和优化器状态分片。</p>

### 纯 DP 的通信瓶颈推导

由于前向零通信，我们只需分析单层反向传播的计算时间 $T_{\text{math}}$ 与通信时间 $T_{\text{comms}}$（设沿 ICI 的 1D 网格轴切分 $X$ 路<d-footnote>假设并行切分位于 ICI 域内，对应网络带宽为双向带宽 $W_{\text{ici}}$。</d-footnote>）：

<div class="formula-card">
<div class="box-label">逐步推导 · 纯 DP 何时进入通信受限？</div>

1. **反向传播通信耗时 $T_{\text{comms}}$**：
   - 每层有 **2** 个权重矩阵（$W_{\text{in}}, W_{\text{out}}$），每个矩阵含 $DF$ 个 bf16 参数，即 **$2DF$ 字节**。
   - 根据[第 3 节](../sharding/)，在 1D 环上对总量为 $\text{bytes}$ 的张量执行一次 `AllReduce`，耗时为 $2 \cdot \text{bytes} / W_{\text{ici}}$。
   - 因此，单层 2 次权重梯度 `AllReduce` 的总通信时间为：

$$T_{\text{comms}} = \underbrace{2}_{\text{两个权重矩阵}} \times \underbrace{\frac{2 \cdot (2DF)}{W_{\text{ici}}}}_{\text{单次 AllReduce}} = \frac{8DF}{W_{\text{ici}}}$$

2. **反向传播计算耗时 $T_{\text{math}}$**：
   - 反向传播包含 **4** 次矩阵乘法（`dW_out`, `dTmp`, `dW_in`, `dIn`），每次涉及的本地批次为 $B/X$，计算量为 $2 \cdot (B/X) \cdot D \cdot F$ FLOPs。
   - 单层反向总计算时间为：

$$T_{\text{math}} = \underbrace{4}_{\text{4 次反向 Matmul}} \times \frac{2(B/X)DF}{C} = \frac{8BDF}{X \cdot C}$$

3. **重叠执行与计算受限条件**：
   - 重叠执行后，单层耗时 $T \approx \max(T_{\text{math}}, T_{\text{comms}}) = 8DF \cdot \max\!\left(\frac{B}{XC}, \frac{1}{W_{\text{ici}}}\right)$。
   - 令 $T_{\text{math}} > T_{\text{comms}}$，两边约去公因子 $8DF$：

$$\frac{8BDF}{X \cdot C} > \frac{8DF}{W_{\text{ici}}} \;\Longrightarrow\; \frac{B}{X \cdot C} > \frac{1}{W_{\text{ici}}} \;\Longrightarrow\; \frac{B}{X} > \frac{C}{W_{\text{ici}}}$$

</div>

结论极其对称：单卡计算受限要求 $B > C/W_{\text{hbm}} \approx 240$；而纯 DP 集群计算受限要求**单卡批次大小 $B/X$ 大于 ICI 互连的算术强度 $C/W_{\text{ici}}$**——根源同样是计算量随批次线性增长，而通信量（权重大小）与批次无关。

代入 **TPU v5p** 真实参数（$C = 4.59 \times 10^{14}\text{ FLOPs/s}$，单轴双向 ICI 带宽 $W_{\text{ici}} = 2 \times 90\text{ GB/s} = 1.8 \times 10^{11}\text{ B/s}$）：
- **1D ICI 轴**（$M_X = 1$）：$B/X > 4.59\times 10^{14} / 1.8\times 10^{11} \approx \mathbf{2{,}550}$ tokens/卡。
- **3D ICI 全轴**（$M_X = 3$）：当某种并行策略横跨 $M_X$ 条硬件网格轴时，可用聚合链路带宽放大约 $M_X$ 倍，集合通信耗时按 $\propto 1/M_X$ 缩减！因此单卡批次下限降至 $2550 / 3 = \mathbf{850}$ tokens/卡——即使跑满整个 8,960 芯片的 TPU v5p Pod，也只需 7.6M tokens 批次即可保持计算受限。

<div class="intuition-box">
<div class="box-label">工程延伸 · 上下文并行（Context Parallelism）与 Ring Attention</div>

注意本章中的 $B$ 始终是**以 token 为单位**的全局批次大小（$\text{sequence\_batch} \times T$）。对 MLP 层而言，所有 token 彼此独立——切分样本维度（Data Parallelism）与切分序列维度（**Context / Sequence Parallelism**）在数学和通信上完全等价。

唯一对序列边界敏感的是注意力层（Attention），因为每个 Query 需要访问同一序列中的全部 Key/Value。工程上（如 Megatron-LM / PyTorch Context Parallelism）通过 **Ring Attention** 解决：把序列按块切分到多张卡，在芯片环上循环传递 KV（或 Q）块，同时用当前本地块上的 FlashAttention 计算去重叠下一次环形通信，从而将长上下文（128k–1M）的显存与计算无缝并入数据并行维度。

</div>

---

## <span class="step-badge">03</span> 全分片数据并行（FSDP / ZeRO-1, 2, 3）

**分片定义：** $\text{In}[B_X, D] \cdot_D W_{\text{in}}[D_X, F] \cdot_F W_{\text{out}}[F, D_X] \rightarrow \text{Out}[B_X, D]$

**全分片数据并行（FSDP / ZeRO 分片）**<d-cite key="zero"></d-cite>解决的正是纯 DP 的两大冗余：所有芯片重复存储 $N$ 份相同的权重与优化器状态，且在每个训练步末重复执行 $N$ 次完全相同的 Adam 参数更新。

从系统存储层次视角看，FSDP 相当于把集群所有芯片的 HBM 池化成一个分布式参数存储池，在算到某一层之前，像硬件预取器（prefetcher）一样提前通过 `AllGather` 将该层权重加载到当前芯片，算完立即释放，显存峰值仅增加单层权重。

{% include figure.liquid path="assets/img/fsdp.png" class="img-fluid" caption="<b>图：</b>FSDP 沿数据并行轴 $X$ 对 $W_{\text{in}}$ 的收缩维和 $W_{\text{out}}$ 的输出维分片（优化器状态同步沿 $X$ 分片）。由于激活值（左侧）未沿收缩维分片，矩阵乘法前必须对权重执行 <code>AllGather</code> 收集完整矩阵。" %}

回顾[第 3 节](../sharding/)的核心恒等式：**$\text{AllReduce} \equiv \text{ReduceScatter} + \text{AllGather}$**。这正是 DeepSpeed ZeRO 与 PyTorch FSDP2 实现“零冗余且零额外通信”的数学密码：

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>ZeRO-1 / ZeRO-2（梯度与优化器分片）</h4>
    - **ZeRO-1**：只对 fp32 优化器状态分片（单卡静态显存从 10B 降至 $2 + 8/X$ 字节/参数）。
    - **ZeRO-2**：进一步对梯度分片，反向把 `AllReduce` 拆成 `ReduceScatter` 同步梯度，各卡仅更新自己的优化器分片，再用 `AllGather` 广播更新后的权重。
  </div>
  <div markdown=1 class="compare-card">
    <h4>ZeRO-3 / FSDP / PyTorch FSDP2（全分片）</h4>
    - 将**权重、梯度、优化器状态**全部按轴 $X$ 切分，单卡静态显存降至 **$10/X$ 字节/参数**。
    - 前向按层预取 `AllGather(W)`，用完即弃；反向 `ReduceScatter(dW)` + 预取 `AllGather(W)`。在 PyTorch FSDP2 中，通过 `DTensor` 按单个参数张量独立管理分片与异步预取，显著降低内存碎片。
  </div>
</div>

{% details 展开查看：FSDP（ZeRO-3）完整前向与反向算法 %}

<div markdown=1 class="algorithm">

**全分片数据并行（FSDP）：**

**前向传播：** 需要计算 Loss[B<sub>X</sub>]

1.  W<sub>in</sub>[D, F] = **AllGather**(W<sub>in</sub>[D<sub>X</sub>, F]) (*不在关键路径上，可在前一层计算时预取*)
2.  Tmp[B<sub>X</sub>, F] = In[B<sub>X</sub>, D] \*<sub>D</sub> W<sub>in</sub>[D, F] (*用完后即可丢弃 W<sub>in</sub>[D, F]*)
3.  W<sub>out</sub>[F, D] = **AllGather**(W<sub>out</sub>[F, D<sub>X</sub>]) (*不在关键路径上，可在前一层计算时预取*)
4.  Out[B<sub>X</sub>, D] = Tmp[B<sub>X</sub>, F] \*<sub>F</sub> W<sub>out</sub>[F, D]
5.  Loss[B<sub>X</sub>] = ...

**反向传播：** 需要计算 dW<sub>out</sub>[F, D<sub>X</sub>], dW<sub>in</sub>[D<sub>X</sub>, F]

1.  dOut[B<sub>X</sub>, D] = ...
2.  dW<sub>out</sub>[F, D] {U<sub>X</sub>} = Tmp[B<sub>X</sub>, F] \*<sub>B</sub> dOut[B<sub>X</sub>, D]
3.  dW<sub>out</sub>[F, D<sub>X</sub>] = **ReduceScatter**(dW<sub>out</sub>[F, D] {U<sub>X</sub>}) (*不在关键路径上，可异步执行*)
4.  W<sub>out</sub>[F, D] = **AllGather**(W<sub>out</sub>[F, D<sub>X</sub>]) (*可提前预取*)
5.  dTmp[B<sub>X</sub>, F] = dOut[B<sub>X</sub>, D] \*<sub>D</sub> W<sub>out</sub>[F, D] (*用完后即可丢弃 W<sub>out</sub>[F, D]*)
6.  dW<sub>in</sub>[D, F] {U<sub>X</sub>} = In[B<sub>X</sub>, D] \*<sub>B</sub> dTmp[B<sub>X</sub>, F]
7.  dW<sub>in</sub>[D<sub>X</sub>, F] = **ReduceScatter**(dW<sub>in</sub>[D, F] {U<sub>X</sub>}) (*不在关键路径上，可异步执行*)
8.  W<sub>in</sub>[D, F] = **AllGather**(W<sub>in</sub>[D<sub>X</sub>, F]) (*可提前预取*)
9.  dIn[B<sub>X</sub>, D] = dTmp[B<sub>X</sub>, F] \*<sub>F</sub> W<sub>in</sub>[D, F] (*供前一层使用，用完即弃 W<sub>in</sub>[D, F]*)

</div>

{% enddetails %}

### FSDP 的通信瓶颈推导：为什么“几乎免费”？

虽然 FSDP 在前向传播中新增了两次权重 `AllGather`，且反向传播里为了重用权重又要 `AllGather` 一次<d-footnote>严格来说，FSDP 前向新增了纯 DP 没有的通信，总通信量从纯 DP 的 $8DF$ 变为前向 $4DF$ + 反向 $8DF$ = $12DF$；但由于前向与反向的计算量也分别是 $4BDF/X$ 和 $8BDF/X$，两个阶段的计算通信比完全一致，因此整体的通信屋顶线阈值保持不变。</d-footnote>，但拆开每一步的算术强度，你会发现它的屋顶线和纯 DP **一模一样**：

<div class="formula-card">
<div class="box-label">逐步推导 · FSDP 的计算通信比（前向 & 反向一致）</div>

1. **前向传播（2 次 Matmul + 2 次权重 AllGather）**：
   - 计算时间：每次矩阵乘法为 $2(B/X)DF$ FLOPs，共 2 次：

     $$T_{\text{math}}^{\text{fwd}} = \frac{2 \times 2(B/X)DF}{C} = \frac{4BDF}{X \cdot C}$$

   - 通信时间：`AllGather` 耗时为 `AllReduce` 的一半，即 $\text{bytes}/W_{\text{ici}}$；每个矩阵 $2DF$ 字节，共 2 次：

     $$T_{\text{comms}}^{\text{fwd}} = \frac{2 \times 2DF}{W_{\text{ici}}} = \frac{4DF}{W_{\text{ici}}}$$

   - 重叠执行耗时 $T^{\text{fwd}} \approx 4DF \cdot \max\!\left(\frac{B}{XC}, \frac{1}{W_{\text{ici}}}\right)$。令 $T_{\text{math}}^{\text{fwd}} > T_{\text{comms}}^{\text{fwd}}$，两边约去 $4DF$：

     $$\frac{B}{X \cdot C} > \frac{1}{W_{\text{ici}}} \;\Longrightarrow\; \frac{B}{X} > \frac{C}{W_{\text{ici}}}$$

2. **反向传播交叉验证（4 次 Matmul + 2 次 ReduceScatter + 2 次 AllGather）**：
   - 计算时间：$T_{\text{math}}^{\text{bwd}} = \frac{8BDF}{X \cdot C}$（恰好是前向的 2 倍）。
   - 通信时间：2 次 `ReduceScatter`（$4DF / W_{\text{ici}}$）+ 2 次 `AllGather`（$4DF / W_{\text{ici}}$）$= \frac{8DF}{W_{\text{ici}}}$（同样恰好是前向的 2 倍！）。
   - 比值完全不变：若横跨 $M_X$ 条网格轴，临界条件统一为：

$$\frac{B}{X} > \frac{C}{M_X \cdot W_{\text{ici}}} = \frac{2550}{M_X}\;\;(\text{TPU v5p, bf16})$$

</div>

<p markdown=1 class="takeaway"><strong>黄金法则（FSDP）：</strong>在 TPU v5p 上，只要单卡批次满足 $B/X > 2550 / M_X$，你就可以无痛将纯 DP 升级为 FSDP（ZeRO-3），在不触及通信瓶颈的前提下彻底解放参数与优化器显存。</p>

**真实大规模训练算一笔账：**
- **DeepSeek-V2**（全球批次 $B \approx 40\text{M}$ tokens）：在 3D ICI 网格（$M_X=3$，门槛 850 tokens/卡）下，仅靠 FSDP 就能线性扩展到 $40\text{M} / 850 \approx \mathbf{47{,}000}$ 颗芯片（约 5 个 TPU v5p Pod）。
- **LLaMA-3 70B**（15T tokens 总算力约 $6 \times 70\text{B} \times 15\text{T} = 6.3 \times 10^{24}$ FLOPs，批次 $B = 16\text{M}$ tokens）：可拆到 $16\text{M} / 850 \approx \mathbf{18{,}823}$ 颗芯片（约 2 个 8,960 芯片 Pod）。按单卡 $4.59\times 10^{14}$ FLOPs/s、50% MFU 计算，**全程仅需约 17 天**！

<div class="intuition-box">
<div class="box-label">反直觉陷阱 · 临界批次大小（Critical Batch Size）</div>

在芯片数 $N$ 固定时，**全局批次 $B$ 越小，反而越容易陷入通信受限**。理论上只要无限放大 $B$，纯 FSDP 就能扩到无限多张卡；但在优化动力学中，一旦批次超过**临界批次大小**，梯度噪声过低会导致样本效率边际递减甚至训练发散。因此，真实的超大规模训练工程问题几乎总是：**在缩放定律锁定的较小全局批次 $B$ 下，如何把 $N$ 颗芯片喂饱？** 这迫使我们引入张量并行。

</div>

---

## <span class="step-badge">04</span> 张量并行（Tensor Parallelism / Megatron-LM）

**分片定义：** $\text{In}[B, D_Y] \cdot_D W_{\text{in}}[D, F_Y] \cdot_F W_{\text{out}}[F_Y, D] \rightarrow \text{Out}[B, D_Y]$

FSDP 搬运的是**权重**，通信量正比于 $DF$；**张量并行（TP，亦称 1D 模型并行 / Megatron 分片）**<d-cite key="megatron"></d-cite>则反其道而行之——沿前馈层隐藏维度 $F$ 切分权重、沿 $D$ 切分激活，在芯片间搬运**激活值**，通信量正比于 $BD$。当激活体积小于权重体积时，搬运激活比搬运权重更便宜。

{% include figure.liquid path="assets/img/model-parallelism.png" class="img-fluid" caption="<b>图：</b>基础张量并行示意图。激活值 <b>A</b>[B, D<sub>Y</sub>] 仅沿 Y 轴切分（沿 X 轴复制），权重 <b>B</b>[D, F<sub>Y</sub>] 沿输出维切分。由于只有左侧矩阵沿收缩维 $D$ 分片，计算 <b>C</b>[B, F<sub>Y</sub>] 之前需先对 <b>A</b> 执行 <code>AllGather</code>。" %}

**Megatron-LM 的经典双矩阵配对技巧：** 如果对每一层矩阵都独立切分，每次矩阵乘法后都要做一次 `AllReduce`。Megatron 分片巧妙地将 `W_in` 按**列分片**（`[D, F_Y]`）、将 `W_out` 按**行分片**（`[F_Y, D]`）：
1. 前半段 `In[B, D] * W_in[D, F_Y] -> Tmp[B, F_Y]`：中间激活天然沿 $F$ 分片，逐元素非线性激活（GeLU / SwiGLU）直接在本地零通信完成！
2. 后半段 `Tmp[B, F_Y] * W_out[F_Y, D] -> Out[B, D]{U_Y}`：仅在最后执行一次 `ReduceScatter`，直接得到 `Out[B, D_Y]`，正好衔接下一层所需的输入分片！

整层 MLP 的通信因此被压缩为**前向 1 次 `AllGather` + 1 次 `ReduceScatter`**（注意：二者均位于**关键路径**上，若不做细粒度流水/融合优化，会直接阻塞后续矩阵乘法）。

{% details 展开查看：张量并行完整前向与反向算法 %}

<div markdown=1 class="algorithm">

**张量并行（Tensor Parallelism）：**

**前向传播：** 需要计算 Loss[B]

1.  In[B, D] = **AllGather**(In[B, D<sub>Y</sub>]) *(在关键路径上)*
2.  Tmp[B, F<sub>Y</sub>] = In[B, D] \*<sub>D</sub> W<sub>in</sub>[D, F<sub>Y</sub>] *(未沿收缩维分片，无需通信)*
3.  Out[B, D] {U<sub>Y</sub>} = Tmp[B, F<sub>Y</sub>] \*<sub>F</sub> W<sub>out</sub>[F<sub>Y</sub>, D]
4.  Out[B, D<sub>Y</sub>] = **ReduceScatter**(Out[B, D] {U<sub>Y</sub>}) *(在关键路径上)*
5.  Loss[B] = ...

**反向传播：** 需要计算 dW<sub>out</sub>[F<sub>Y</sub>, D], dW<sub>in</sub>[D, F<sub>Y</sub>]

1.  dOut[B, D<sub>Y</sub>] = ...
2.  dOut[B, D] = **AllGather**(dOut[B, D<sub>Y</sub>]) *(在关键路径上)*
3.  dW<sub>out</sub>[F<sub>Y</sub>, D] = Tmp[B, F<sub>Y</sub>] \*<sub>B</sub> dOut[B, D]
4.  dTmp[B, F<sub>Y</sub>] = dOut[B, D] \*<sub>D</sub> W<sub>out</sub>[F<sub>Y</sub>, D] *(此处可丢弃 dOut[B, D])*
5.  In[B, D] = **AllGather**(In[B, D<sub>Y</sub>]) *(可复用前向第 1 步结果以跳过)*
6.  dW<sub>in</sub>[D, F<sub>Y</sub>] = In[B, D] \*<sub>B</sub> dTmp[B, F<sub>Y</sub>]
7.  dIn[B, D] {U<sub>Y</sub>} = dTmp[B, F<sub>Y</sub>] \*<sub>F</sub> W<sub>in</sub>[D, F<sub>Y</sub>] *(供前一层使用)*
8.  dIn[B, D<sub>Y</sub>] = **ReduceScatter**(dIn[B, D] {U<sub>Y</sub>}) *(在关键路径上)*

</div>

{% enddetails %}

### 张量并行的通信上限推导

<div class="formula-card">
<div class="box-label">逐步推导 · 为什么 TP 上限与批次大小 B 无关？</div>

1. **前向计算耗时 $T_{\text{math}}$**：2 次矩阵乘法，每次本地维度缩小为 $F/Y$，计算量为 $2BD(F/Y)$：

   $$T_{\text{math}} = \frac{4BDF}{Y \cdot C}$$

2. **前向通信耗时 $T_{\text{comms}}$**：1 次 `AllGather`（激活张量 `[B, D]`，bf16 占 $2BD$ 字节）+ 1 次 `ReduceScatter`（同样 $2BD$ 字节）：

   $$T_{\text{comms}} = \frac{2BD + 2BD}{W_{\text{ici}}} = \frac{4BD}{W_{\text{ici}}}$$

3. **令 $T_{\text{math}} > T_{\text{comms}}$，两边直接约去 $4BD$**（批次 $B$ 和维度 $D$ 全部消掉！）：

$$\frac{4BDF}{Y \cdot C} > \frac{4BD}{W_{\text{ici}}} \;\Longrightarrow\; \frac{F}{Y \cdot C} > \frac{1}{W_{\text{ici}}} \;\Longrightarrow\; F > Y \cdot \frac{C}{W_{\text{ici}}}$$

若张量并行跨越 $M_Y$ 条硬件网格轴，通信时间缩小为 $1/M_Y$，得到 TP 并行度硬上限：

$$Y < M_Y \cdot \frac{F}{C / W_{\text{ici}}} = M_Y \cdot \frac{F}{2550}\;\;(\text{TPU v5p})$$

</div>

**关键推论：该上限与计算精度完全无关！** 例如在 TPU v5p 上从 bf16 切换至 int8，峰值算力 $C$ 翻倍使 $C/W_{\text{ici}}$ 从 2550 升至 5100，但同时每个激活元素的通信字节数从 2B 减半至 1B，公式分子分母中的因子 2 精确抵消。

**真实模型验证：**
- **LLaMA-3 70B**（$D=8192, F \approx 30{,}000$）：单轴 $F/2550 \approx 11.8$。8 路 TP（要求 $F \gtrsim 20\text{k}$）游刃有余，但 16 路 TP 就会撞上通信墙。
- **Gemma 7B**（$F \approx 50{,}000$）：单轴 $F/2550 \approx 19.6$，因此可以顺畅扩展到 16 路 TP。

<p markdown=1 class="takeaway"><strong>黄金法则（TP）：</strong>当 $Y > M_Y \cdot F / 2550$ 时，张量并行就会变成通信受限。对于主流大模型，单轴 TP 的有效天花板通常落在 <strong>8–16 路</strong>，且不受批次大小影响。</p>

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>Pure DP / FSDP（搬运权重）</h4>
    - **通信对象**：权重 $W$ / 梯度 $dW$（$\propto DF$）。
    - **调度特性**：不在关键路径上，支持前向预取 + 反向异步归约。
    - **瓶颈阈值**：受限于**单卡批次** $B/X > 2550 / M_X$。
  </div>
  <div markdown=1 class="compare-card">
    <h4>Tensor Parallelism（搬运激活）</h4>
    - **通信对象**：隐藏层激活 $In, Out$（$\propto BD$）。
    - **调度特性**：位于关键路径上，对链路延迟与带宽敏感。
    - **瓶颈阈值**：受限于**模型宽度** $Y < M_Y \cdot F / 2550$，与 $B$ 无关。
  </div>
</div>

---

## <span class="step-badge">05</span> 混合 FSDP + TP 与最优切分公式 $X_{\text{opt}}$

**分片定义：** $\text{In}[B_X, D_Y] \cdot_D W_{\text{in}}[D_X, F_Y] \cdot_F W_{\text{out}}[F_Y, D_X] \rightarrow \text{Out}[B_X, D_Y]$

既然 FSDP 搬运权重、TP 搬运激活，把二者在正交的两条网格轴（$X$ 轴做 FSDP、$Y$ 轴做 TP，总芯片数 $N = X \cdot Y$）上叠加，就会产生绝妙的**双向减负效应**：
- **FSDP 帮 TP 减负**：激活已被 $X$ 路切分，TP 的 $\mathbf{AllGather}_Y([B_X, D_Y])$ 通信量缩小为原来的 **$1/X$**。
- **TP 帮 FSDP 减负**：权重已被 $Y$ 路切分，FSDP 的 $\mathbf{AllGather}_X([D_X, F_Y])$ 通信量缩小为原来的 **$1/Y$**。

{% include figure.liquid path="assets/img/mixed-fsdp-model-parallelism.png" class="img-fluid" caption="<b>图：</b>混合 FSDP + 张量并行示意图。权重矩阵同时沿两维正交切分，集群内没有任何模型参数的冗余复制。" %}

{% details 展开查看：混合 FSDP + 张量并行完整前向与反向算法 %}

<div markdown=1 class="algorithm">

**前向传播：** 需要计算 Loss[B]

1.  In[B<sub>X</sub>, D] = **AllGather**<sub>Y</sub>(In[B<sub>X</sub>, D<sub>Y</sub>]) *(在关键路径上)*
2.  W<sub>in</sub>[D, F<sub>Y</sub>] = **AllGather**<sub>X</sub>(W<sub>in</sub>[D<sub>X</sub>, F<sub>Y</sub>]) *(可提前预取)*
3.  Tmp[B<sub>X</sub>, F<sub>Y</sub>] = In[B<sub>X</sub>, D] \*<sub>D</sub> W<sub>in</sub>[D, F<sub>Y</sub>]
4.  W<sub>out</sub>[F<sub>Y</sub>, D] = **AllGather**<sub>X</sub>(W<sub>out</sub>[F<sub>Y</sub>, D<sub>X</sub>]) *(可提前预取)*
5.  Out[B<sub>X</sub>, D] {U<sub>Y</sub>} = Tmp[B<sub>X</sub>, F<sub>Y</sub>] \*<sub>F</sub> W<sub>out</sub>[F<sub>Y</sub>, D]
6.  Out[B<sub>X</sub>, D<sub>Y</sub>] = **ReduceScatter**<sub>Y</sub>(Out[B<sub>X</sub>, D] {U<sub>Y</sub>}) *(在关键路径上)*
7.  Loss[B<sub>X</sub>] = ...

**反向传播：** 需要计算 dW<sub>out</sub>[F<sub>Y</sub>, D<sub>X</sub>], dW<sub>in</sub>[D<sub>X</sub>, F<sub>Y</sub>]

1.  dOut[B<sub>X</sub>, D<sub>Y</sub>] = ...
2.  dOut[B<sub>X</sub>, D] = **AllGather**<sub>Y</sub>(dOut[B<sub>X</sub>, D<sub>Y</sub>]) *(在关键路径上)*
3.  dW<sub>out</sub>[F<sub>Y</sub>, D] {U<sub>X</sub>} = Tmp[B<sub>X</sub>, F<sub>Y</sub>] \*<sub>B</sub> dOut[B<sub>X</sub>, D]
4.  dW<sub>out</sub>[F<sub>Y</sub>, D<sub>X</sub>] = **ReduceScatter**<sub>X</sub>(dW<sub>out</sub>[F<sub>Y</sub>, D] {U<sub>X</sub>})
5.  W<sub>out</sub>[F<sub>Y</sub>, D] = **AllGather**<sub>X</sub>(W<sub>out</sub>[F<sub>Y</sub>, D<sub>X</sub>]) *(可提前预取)*
6.  dTmp[B<sub>X</sub>, F<sub>Y</sub>] = dOut[B<sub>X</sub>, D] \*<sub>D</sub> W<sub>out</sub>[F<sub>Y</sub>, D] *(此处可丢弃 dOut[B, D])*
7.  In[B<sub>X</sub>, D] = **AllGather**<sub>Y</sub>(In[B<sub>X</sub>, D<sub>Y</sub>]) *(不在关键路径上 + 可与上一层第 2 步共享)*
8.  dW<sub>in</sub>[D, F<sub>Y</sub>] {U<sub>X</sub>} = In[B<sub>X</sub>, D] \*<sub>B</sub> dTmp[B<sub>X</sub>, F<sub>Y</sub>]
9.  dW<sub>in</sub>[D<sub>X</sub>, F<sub>Y</sub>] = **ReduceScatter**<sub>X</sub>(dW<sub>in</sub>[D, F<sub>Y</sub>] {U<sub>X</sub>})
10. W<sub>in</sub>[D, F<sub>Y</sub>] = **AllGather**<sub>X</sub>(W<sub>in</sub>[D<sub>X</sub>, F<sub>Y</sub>]) *(可提前预取)*
11. dIn[B<sub>X</sub>, D] {U<sub>Y</sub>} = dTmp[B<sub>X</sub>, F<sub>Y</sub>] \*<sub>F</sub> W<sub>in</sub>[D, F<sub>Y</sub>] *(供前一层使用)*
12. dIn[B<sub>X</sub>, D<sub>Y</sub>] = **ReduceScatter**<sub>Y</sub>(dIn[B<sub>X</sub>, D] {U<sub>Y</sub>}) *(在关键路径上)*

</div>

虽然通信步骤变多了，但因为每一步都在更细的分片上执行，每次 `AllGather` 和 `ReduceScatter` 的实际数据量都大幅缩水。

{% enddetails %}

动手体验一下四种并行策略在不同批次大小、模型宽度和芯片规模下的显存占用与通信瓶颈切换吧：

<div class="interactive-widget" data-widget="training-parallelism"></div>

### 完整代数推导：最优配比 $X_{\text{opt}}$ 与最低单卡批次

给定总芯片数 $N = X \cdot Y$，FSDP 占用 $M_X$ 条硬件轴、TP 占用 $M_Y$ 条硬件轴（对 3D Torus 有 $M_X + M_Y = 3$）。如何分配 $X$ 和 $Y$ 才能把通信时间压到最低？

<div class="formula-card">
<div class="box-label">逐步推导 · 第一步：求通信最小化的最优切分 $X_{\text{opt}}$</div>

1. **写出前向三个时间项**（前向单位 FLOP 通信比最高，作为屋顶线基准）：

$$T_{\text{FSDP comms}} = \frac{4DF}{Y \cdot W_{\text{ici}} \cdot M_X}, \qquad T_{\text{TP comms}} = \frac{4BD}{X \cdot W_{\text{ici}} \cdot M_Y}, \qquad T_{\text{math}} = \frac{4BDF}{N \cdot C}$$

2. **假设 $X$、$Y$ 轴通信可完全重叠**（允许 $X, Y$ 暂取连续正实数），总通信时间为二者较大值。将 $Y = N / X$ 代入 $T_{\text{FSDP comms}}$，统一写成关于 $X$ 的函数：

$$T_{\text{comms}}(X) = \max\!\left(T_{\text{FSDP comms}}, T_{\text{TP comms}}\right) = \frac{4D}{W_{\text{ici}}} \max\!\left(\frac{F \cdot X}{N \cdot M_X},\; \frac{B}{X \cdot M_Y}\right)$$

3. **求极小值点**：$T_{\text{math}}$ 与 $(X, Y)$ 分配无关，只需最小化 $T_{\text{comms}}(X)$。由于第一项随 $X$ 严格单调递增、第二项随 $X$ 严格单调递减，二者的最大值必然在**两项精确相等**处取得全局最小值：

$$\frac{F \cdot X_{\text{opt}}}{N \cdot M_X} = \frac{B}{X_{\text{opt}} \cdot M_Y}$$

两边同乘 $X_{\text{opt}} \cdot N \cdot M_X / F$，直接解得：

$$X_{\text{opt}}^2 = \frac{B}{F} \frac{M_X}{M_Y} N \;\Longrightarrow\; X_{\text{opt}} = \sqrt{\frac{B}{F} \frac{M_X}{M_Y} N}, \qquad Y_{\text{opt}} = \frac{N}{X_{\text{opt}}} = \sqrt{\frac{F}{B} \frac{M_Y}{M_X} N}$$

</div>

**代入实战数字：** 取 $N = 64$（$4 \times 4 \times 4$ 芯片切片）、$B = 48{,}000$、$F = 32{,}768$（假设 $M_X = M_Y$），算得 $X_{\text{opt}} \approx \sqrt{\frac{48000}{32768} \times 64} \approx 13.9$，因此选择最接近的 2 的幂次 **$X = 16$（FSDP）、$Y = 4$（TP）**。

<div class="formula-card">
<div class="box-label">逐步推导 · 第二步：为什么单卡最低批次暴降到 $2550^2 / (2F) \approx 100$？</div>

令 $\alpha \equiv C / W_{\text{ici}}$ 表示单轴 ICI 的算术强度（TPU v5p 为 2550）。系统处于计算受限的条件是 $T_{\text{comms}}(X_{\text{opt}}) < T_{\text{math}}$：

1. **将 $X_{\text{opt}}$ 代回 $T_{\text{FSDP comms}}$**（此时与 $T_{\text{TP comms}}$ 相等）：

$$T_{\text{comms}}(X_{\text{opt}}) = \frac{4DF}{N \cdot W_{\text{ici}} \cdot M_X} \cdot \sqrt{\frac{B}{F} \frac{M_X}{M_Y} N} = \frac{4D}{W_{\text{ici}}} \sqrt{\frac{B \cdot F}{M_X \cdot M_Y \cdot N}}$$

2. **计算算力时间与通信时间之比**（约去公因子 $4D$，并用 $W_{\text{ici}} / C = 1/\alpha$ 替换）：

$$\frac{T_{\text{math}}}{T_{\text{comms}}} = \frac{\dfrac{4BDF}{N \cdot C}}{\dfrac{4D}{W_{\text{ici}}} \sqrt{\dfrac{BF}{M_X M_Y N}}} = \frac{1}{\alpha} \cdot \frac{BF}{N} \cdot \sqrt{\frac{M_X M_Y N}{BF}} = \frac{\sqrt{BF}\sqrt{M_X M_Y}}{\alpha \sqrt{N}}$$

注意这个美妙的标度律：计算时间 $\propto B$，而最优混合通信时间仅 $\propto \sqrt{B}$，因此算通比按 $\sqrt{B}$ 增长！

3. **令 $T_{\text{math}} / T_{\text{comms}} > 1$，两边平方整理**：

$$\frac{B \cdot F \cdot M_X M_Y}{\alpha^2 \cdot N} > 1 \;\Longrightarrow\; \frac{B}{N} > \frac{\alpha^2}{M_X M_Y F}$$

4. **代入 TPU v5p 3D Torus 数值**：$M_X + M_Y = 3 \implies M_X M_Y = 1 \times 2 = 2$，$\alpha = 2550$，$F = 32{,}768$：

$$\frac{B}{N} > \frac{2550^2}{2 \times 32{,}768} = \frac{6{,}502{,}500}{65{,}536} \approx \mathbf{99.2\text{ tokens/芯片}}$$

</div>

<p markdown=1 class="takeaway"><strong>黄金法则（混合 FSDP + TP）：</strong>最优 FSDP 路数为 $X_{\text{opt}} = \sqrt{\frac{B}{F}\frac{M_X}{M_Y}N}$，它将计算受限的单卡最小批次门槛从纯 3D FSDP 的 <strong>850 tokens/卡</strong> 压缩到了 $\frac{2550^2}{2F} \approx \mathbf{100\text{ tokens/卡}}$——整整降低了 <strong>8 倍</strong>！</p>

下面两张图从两个视角验证了这一理论推导：

{% include figure.liquid path="assets/img/mixed-fsdp-comms-2.png" class="img-fluid" caption="<b>图：</b>在 $F=30\text{k}$ 的 TPU v5p $4 \times 4 \times 4$ 切片上，不同策略的 FLOPs 与通信耗时比。纯 TP 与批次大小 $B$ 无关（水平线）；理想混合 FSDP + TP 按 $\sqrt{B}$ 增长；纯 FSDP 按 $B$ 线性增长。在单卡批次 100–850 的中等区间内，唯有混合 FSDP + TP 能保持比值 $>1$。" %}

{% include figure.liquid path="assets/img/math-comms-time.png" class="img-fluid" caption="<b>图：</b>TPU v5p $16 \times 16 \times 16$（4096 芯片）切片上各并行策略的通信耗时对比。黑色虚线代表矩阵乘法 FLOPs 耗时，位于黑线上方的曲线即通信受限。批次低于约 $4\text{e}5\text{–}6\text{e}5$ 时全部策略进入通信受限，与理论公式 $4096 \times 2550^2 / (2 \times 8192 \times 4) = 4\text{e}5$ 高度吻合。" %}

拖动下方交互式屋顶线图表的滑块，亲自观察不同 FSDP/TP 切分比例下，计算线与通信线如何相交（最佳切分 `FSDP=512, TP=8` 在约 `4e5` 处跨过拐点；任何更高 TP 配置在所有批次下均受限于通信，更低 TP 则需要更大批次）：

<figure class="plotly-embed">
  <iframe src="{{ 'assets/plotly/training-roofline.html' | relative_url }}" title="MLP roofline for mixed FSDP/TP" loading="lazy" scrolling="no"></iframe>
  <figcaption><b>图：</b>基于推导公式 $T_{\text{FSDP comms}}$、$T_{\text{TP comms}}$ 与 $T_{\text{math}}$ 绘制的 TPU v5p $16 \times 16 \times 16$（$D=8192, F=32768$）前向 MLP 屋顶线。拖动滑块切换 FSDP/TP 比例，阴影区域对应通信受限区间。</figcaption>
</figure>

---

## <span class="step-badge">06</span> 流水线并行（Pipeline Parallelism：1F1B、交错与 DualPipe）

前面三种策略都是在**单层内部**切分批次或张量维度；**流水线并行（PP）**则沿**网络深度（层维度 $L$）**将模型切分到 $P$（即网格轴 $Z$）个阶段（stage）上，权重形状写作 $W_{\text{in}}[L_Z, D_X, F_Y]$。

**标准 4 步执行流：**
1. 输入数据送入 Stage 0（TPU 0），各 Stage 仅持有自己负责的连续若干层权重。
2. Stage 0 计算完本地层后，将边界激活通过点对点（P2P）通信发往 Stage 1，逐跳流向最后一个 Stage。
3. 最后一个 Stage 计算损失与激活梯度 $\partial L / \partial x_L$。
4. 反向传播按相反顺序，在每个 Stage 计算权重梯度 $\partial L / \partial W_i$ 与输入梯度 $\partial L / \partial x_{i-1}$，并仅将 $\partial L / \partial x_{i-1}$ 传回上一个 Stage。

{% details 展开查看：可直接运行的 JAX 流水线并行教学伪代码 %}

这段代码可在 Cloud TPU VM 上直接运行（仅用于展示跨设备激活/梯度接力机制，未包含微批次调度优化）：

```python
batch_size = 32
d_model = 128
d_ff = 4 * d_model

num_layers = len(jax.devices())

key = jax.random.PRNGKey(0)

# 假设每一层只是一次简单的矩阵乘法。
x = jax.random.normal(key, (batch_size, d_model))
weights = jax.random.normal(key, (num_layers, d_model, d_model))

def layer_fn(x, weight):
  return x @ weight

# 假设层数等于流水线阶段数：num_layers == num_pipeline_stages
intermediates = [x]
for i in range(num_layers):
  x = layer_fn(x, weights[i])
  intermediates.append(x)

  if i != num_layers - 1:
    x = jax.device_put(x, jax.devices()[i+1])

def loss_fn(batch):
  return jnp.mean(batch ** 2)  # 构造一个虚拟的损失函数

loss, dx = jax.value_and_grad(loss_fn)(x)

for i in range(num_layers - 1, -1, -1):
  _, f_vjp = jax.vjp(layer_fn, intermediates[i], weights[i])
  dx, dw = f_vjp(dx)  # 计算向量-雅可比积 dx @ J(L)(x[i], W[i])
  weights[i] = weights[i] - 0.01 * dw  # 更新权重

  if i != 0:
    dx = jax.device_put(dx, jax.devices()[i-1])
```

{% enddetails %}

**为什么 GPU 集群高度依赖 PP，而 TPU 上相对没那么不可或缺？** 因为 PP 只需在相邻 Stage 间做极小数据量的单跳点对点激活传输，对跨节点带宽要求极低——在 NVLink 局限于单机 8 卡、跨机带宽明显跌落的 GPU 集群上，PP 是跨机扩展模型规模的必选项；而 TPU 单个 Pod 内部就能用高带宽 3D Torus ICI 全互连数千颗芯片，往往靠 FSDP + TP 即可解决。

### 流水线气泡（Pipeline Bubble）与三大调度演进

观察上方朴素伪代码会发现一个严重的硬件利用率问题：Stage 0 算完前向后必须空等整条链路跑完前向和反向，才能执行自己的反向更新。就像 CPU 指令流水线的**装填/排空停顿（fill/drain stalls）**一样，这些算力空转时段被称为**流水线气泡（pipeline bubble）**。现代分布式框架通过三代调度技术将其逐步压缩至接近于零：

<div class="compare-grid">
  <div markdown=1 class="compare-card">
    <h4>1. 微批次 + 1F1B（One-Forward-One-Backward）</h4>
    将全局批次切为 $M$ 个微批次（microbatch）连续注入 $P$ 个阶段，气泡占比降至 $\frac{P-1}{M + P - 1}$（工程上通常要求 $M \ge 4P$ 将气泡压到 20% 以下）。相比 GPipe 先做完所有前向再做反向，**1F1B** 在稳态阶段交替执行“1 次前向 + 1 次反向”，把单卡峰值在途激活显存从 $O(M)$ 降至 $O(P)$。
  </div>
  <div markdown=1 class="compare-card">
    <h4>2. 交错 1F1B（Interleaved 1F1B / Megatron-LM）</h4>
    让每个物理设备持有 $v$ 个非连续的虚拟流水线块（virtual stages，例如卡 0 负责第 1、5 层而非第 1、2 层），气泡时间直接再缩小为原来的 $1/v$，代价是点对点激活通信次数增加 $v$ 倍。
  </div>
  <div markdown=1 class="compare-card">
    <h4>3. 零气泡调度与 DeepSeek-V3 DualPipe</h4>
    反向传播天然可拆分为两步矩阵乘法：依赖链上的激活梯度 **$dL/dx$（$W_i @ \partial L / \partial x_{i+1}$）**，以及完全脱离关键路径的权重梯度 **$dL/dW$（$\partial L / \partial x_{i+1} @ x_i$）**。优先调度 $dL/dx$ 打通反向依赖，把 $dL/dW$ 填入原本的空闲气泡槽；**DeepSeek-V3 DualPipe**<d-cite key="DeepSeek3"></d-cite>进一步采用双向注入流水线，将前向、反向与通信高度交错重叠，实现近零气泡。
  </div>
</div>

{% include figure.liquid path="assets/img/deepseek-pipeline.png" class="img-fluid" caption="<b>图：</b>DeepSeek-V3 的流水线调度方案（摘自其<a href=\"https://arxiv.org/pdf/2412.19437\">技术报告</a>）。橙色为前向矩阵乘法，绿色为反向激活梯度 $dL/dx$ 矩阵乘法，蓝色为反向权重梯度 $dL/dW$ 矩阵乘法。通过优先执行 $dL/dx$ 并用 $dL/dW$ 填补空隙，有效消除了算力空转。" %}

使用下方计算器，联动调优 **混合 FSDP×TP 的最优切分 $X_{\text{opt}}$** 与 **流水线气泡占比 $(P-1)/(M+P-1)$**：

<div class="interactive-widget" data-widget="training-opt-split"></div>

---

## <span class="step-badge">07</span> 跨 Pod 扩展：跨越数据中心网络（DCN）

单个 TPU v5p SuperPod 的最大规模是 **8,960 颗芯片**（2,240 台宿主机）。当训练规模需要突破单 Pod 上限时，通信必须穿过宿主机网卡（NIC），经由以太网构成的**数据中心网络（DCN）**连接多个 Pod。正如[第 2 节：TPU 架构](../tpus/)所述，每台 TPU v5p 宿主机约有 200Gbps（25GB/s）全双工 DCN 带宽，折合每颗 TPU 约 **$W_{\text{dcn}} = 6.25\text{ GB/s}$** 单向出站（egress）带宽。

标准分层拓扑极其清晰：**Pod 内部**走高带宽 ICI（采用 FSDP + TP），**Pod 之间**走 DCN（采用纯数据并行，对梯度执行跨 Pod 环形 `AllReduce`）。

<div class="formula-card">
<div class="box-label">逐步推导 · 跨 Pod 扩展的单 Pod 最小批次门槛</div>

设集群总芯片数为 $N$，单个 ICI 切片（Pod）含 $M$ 颗芯片，则总切片数为 $N / M$。

1. **反向传播计算时间**（单芯片视角）：

   $$T_{\text{math}} = \frac{8BDF}{N \cdot C}$$

2. **跨 Pod DCN 环形 AllReduce 时间**：关键差异在于——切片内每多 1 颗芯片，就多出对应比例的宿主机和网卡（NIC）！因此整个切片的聚合 DCN 出站带宽随 $M$ 线性扩大为 $M \cdot W_{\text{dcn}}$：

   $$T_{\text{comms}} = \frac{8DF}{M \cdot W_{\text{dcn}}}$$

3. **令 $T_{\text{math}} > T_{\text{comms}}$，两边约去 $8DF$ 并移项**：

$$\frac{B}{N \cdot C} > \frac{1}{M \cdot W_{\text{dcn}}} \;\Longrightarrow\; \frac{B}{N / M} > \frac{C}{W_{\text{dcn}}} \;\Longrightarrow\; \frac{B}{\text{slice}} > \frac{C}{W_{\text{dcn}}}$$

代入 TPU v5p 数值（$C = 4.59 \times 10^{14}$，$W_{\text{dcn}} = 6.25 \times 10^9$）：

$$\frac{B}{\text{slice}} > \frac{4.59 \times 10^{14}}{6.25 \times 10^9} = \mathbf{73{,}440\text{ tokens/切片}}$$

</div>

**实战验证：在 TPU v5p 上以 $B = 2\text{M}$ tokens 训练 LLaMA-3 70B（$F \approx 30{,}000$）：**
- **单用 TP**：最多做到 $Y = M_Y \cdot 30000 / 2550 \approx 11 \cdot M_Y$ 路。
- **单用 3D FSDP**：要求 $B/N > 2550/3 = 850$，2M 批次最多只能喂饱 $\approx 2{,}400$ 颗芯片（仅占单 Pod 的四分之一）。
- **混合 FSDP + TP**：单卡门槛压至 $2550^2 / (2 \times 30000) = \mathbf{108}$ tokens/卡，理论上可扩展到 $2\text{M} / 108 \approx \mathbf{18\text{k}}$ 颗芯片！
- **跨 2 个 Pod 落地配方**：若 $B = 1\text{M}$，单 Pod 内直接配 `FSDP=1024, TP=8`；当 $B = 2\text{M}$ 时，用 DCN 连起 2 个 Pod（约 18k 芯片），**单 Pod 批次高达 1M tokens**（远超 73,440 门槛，DCN 完全不成为瓶颈），单芯片批次为 111 tokens（刚好站稳在 108 下界之上）。

<p markdown=1 class="takeaway"><strong>黄金法则（多 Pod DCN）：</strong>只要每个 Pod 分摊的批次达到约 <strong>73k tokens</strong> 以上，在 Pod 之间叠加纯数据并行跨越 DCN 扩展就是顺畅且计算受限的。</p>

---

## <span class="step-badge">08</span> 核心速查表：TPU 训练并行策略总览

| 策略（Strategy） | 核心分片与通信机制 |
| :--- | :--- |
| **纯数据并行（DP）** | 激活沿批次维分片，权重与优化器状态完整复制；反向对梯度执行异步 `AllReduce`。 |
| **全分片数据并行（FSDP）** | 激活、权重、优化器状态均沿轴 $X$ 分片；权重前向/反向即时预取 `AllGather`，梯度通过 `ReduceScatter` 同步。 |
| **张量并行（TP / Megatron）** | 激活沿 $d_{\text{model}}$ 分片，权重沿 $d_{\text{ff}}$ 分片；`W_in` 前 `AllGather` 激活，`W_out` 后 `ReduceScatter` 输出。 |
| **混合 FSDP + TP** | 正交组合上述两者：FSDP 收集的已是 TP 切分后的权重分片，TP 收集的已是 FSDP 切分后的激活分片。 |

**四大策略分片公式对照：**

$$\small
\begin{array}{cc}
\text{Strategy} & \text{Formula}\\
\hline
\text{DP} & \text{In}[B_X, D] \cdot_D W_{\text{in}}[D, F] \cdot_F W_{\text{out}}[F, D] \rightarrow \text{Out}[B_X, D] \\
\text{FSDP} & \text{In}[B_X, D] \cdot_D W_{\text{in}}[D_X, F] \cdot_F W_{\text{out}}[F, D_X] \rightarrow \text{Out}[B_X, D] \\
\text{TP} & \text{In}[B, D_Y] \cdot_D W_{\text{in}}[D, F_Y] \cdot_F W_{\text{out}}[F_Y, D] \rightarrow \text{Out}[B, D_Y] \\
\text{TP + FSDP}  & \text{In}[B_X, D_Y] \cdot_D W_{\text{in}}[D_X, F_Y] \cdot_F W_{\text{out}}[F_Y, D_X] \rightarrow \text{Out}[B_X, D_Y] \\
\hline
\end{array}$$

**单层计算量与通信量精确汇总**（$X$ 为 FSDP 路数，$Y$ 为 TP 路数，忽略门控 einsum）：

$$\small
\begin{array}{ccc}
\text{Strategy} & \text{Compute per layer (FLOPs)} & \text{Comms per layer (bytes, fwd + bwd)} \\
\hline
\text{DP} & 4BDF/X + 8BDF/X & 0 + 8DF \\
\text{FSDP} & 4BDF/X + 8BDF/X & 4DF + 8DF \\
\text{TP} & 4BDF/Y + 8BDF/Y & 4BD + 4BD \\
\text{FSDP + TP} & 4BDF/(XY) + 8BDF/(XY) & (4BD/X + 4DF/Y) + (8BD/X + 8DF/Y) \\
\hline
\end{array}$$

**工程决策速记清单：**
- **显存红线**：AdamW 参数 + 优化器占 `10 bytes/param`，单卡纯 DP 难以超过 ~9B 参数，生产训练默认直接上 FSDP。
- **DP / FSDP 临界点**：单卡批次 $< C/W$（ICI 约 **2,550** / $M_X$，DCN 约 **71,000–73,440** / Pod）即通信受限。
- **TP 临界点**：$|Y| > M_Y F / 2550$ 即通信受限（主流模型约 **8–16 路**），与批次大小无关。
- **混合 FSDP + TP 临界点**：单卡最低批次降至 $2550^2 / (2F) \approx \mathbf{100\text{ tokens}}$，是中小批次大规模集群训练的核心利器。
- **总心法**：大批次或小模型用“Pod 内 FSDP + 跨 DCN 数据并行”即可轻松搞定；真正考验系统工程功底的，是在有限临界批次下压榨数万颗芯片的中间地带。

---

## <span class="step-badge">09</span> 实战演练：LLaMA-2 13B 综合计算题

以下三道题以 **LLaMA-2 13B** 为基准模型（采用独立词嵌入与输出矩阵，以及三矩阵门控 MLP 模块）：

| 超参数 | $L$ | $D$ | $F$ | $N$（Q 头数） | $K$（KV 头数） | $H$（头维度） | $V$（词表） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **数值** | 40 | 5,120 | 13,824 | 40 | 40 | 128 | 32,000 |

**问题 1：** 计算 LLaMA-2 13B 的总参数量。*提示：如[第 4 节](../transformers/)所述，LLaMA 的门控 FFW 包含 2 个升维投影矩阵与 1 个降维投影矩阵（共 3 个 $DF$ 矩阵），其分片与通信模式与 $W_{\text{in}}$ 一致。*

{% details 点击展开解答 %}

- **FFW 参数量**：$3LDF = 3 \times 40 \times 5{,}120 \times 13{,}824 \approx \mathbf{8.5 \times 10^9}$
- **注意力参数量**：$4DNHL = 4 \times 5{,}120 \times 40 \times 128 \times 40 \approx \mathbf{4.2 \times 10^9}$
- **词嵌入 + 输出投影参数量**：$2VD = 2 \times 32{,}000 \times 5{,}120 \approx \mathbf{0.33 \times 10^9}$
- **总计**：$8.5 + 4.2 + 0.33 = \mathbf{13.0\text{B}}$ 参数。

{% enddetails %}

**问题 2：** 以全球批次 $B = 16\text{M}$ tokens 和 Adam 优化器训练（暂不考虑并行分片），bf16 参数 + fp32 优化器状态，且每层在 3 个大型 FFW 矩阵乘法后做激活检查点。参数、优化器状态与激活值分别占多少显存？

{% details 点击展开解答 %}

1. **参数 + 优化器状态**：

   $$(2 + 4 + 4) \times 13 \times 10^9 = \mathbf{130\text{ GB}}$$

2. **激活检查点显存**：
   - 每层前 2 次升维矩阵乘法后的激活形状为 $[B, F]$，最后 1 次降维矩阵乘法后的激活形状为 $[B, D]$。
   - 在 bf16（2 字节/元素）下，全部 $L$ 层的激活检查点总显存为：

     $$2 \cdot L \cdot (BD + 2BF) = 2LB(D + 2F)$$

   - 代入 $L=40, B=16\times 10^6, D=5{,}120, F=13{,}824 \approx 2.7D$：

     $$2 \times 40 \times 16\times 10^6 \times 5{,}120 \times (1 + 2 \times 2.7) \approx 4.2 \times 10^{13}\text{ B} = \mathbf{42\text{ TB}}$$

   - 其余小激活张量的显存可忽略不计。

{% enddetails %}

**问题 3：** 在一块 **TPU v5p $16 \times 16 \times 16$** 切片上，以序列长度 $32\text{k}$、总批次 $B = 3\text{M}$ tokens 训练 LLaMA-2 13B（同样为 bf16 权重 + fp32 优化器状态）：
1. 能否使用纯数据并行？为什么？
2. 能否在不进入通信受限的前提下使用纯 FSDP？纯 FSDP 下单卡占用多少显存（同样在 3 个 FFW 矩阵后做检查点）？
3. 能否使用混合 FSDP + TP？如果可以，最优的 $X$ 和 $Y$ 应取多少？单卡显存是多少？仅按屋顶线 FLOPs（忽略注意力），在 40% MFU 下每个训练步耗时多久？

{% details 点击展开解答 %}

先列出基础数字：序列批次大小 $= 3\text{M} / 32\text{k} \approx 96$；切片总芯片数 $N = 16^3 = 4{,}096$ 颗，总 HBM 容量 $= 4{,}096 \times 96\text{ GB} \approx \mathbf{393\text{ TB}}$。

1. **纯数据并行：不行。**
   单卡需完整存放参数 + 优化器状态约 **130 GB**，直接超过单颗 TPU v5p 的 96 GB HBM 容量（OOM）。

2. **纯 FSDP：显存充裕，但会通信受限（不行）。**
   - **显存核算**：将问题 2 的批次由 16M 替换为 3M，总激活检查点显存为 $42\text{ TB} \times (3/16) \approx 7.86\text{ TB}$，加上 $0.13\text{ TB}$ 参数与优化器状态，总计约 **$8\text{ TB}$**。均摊到 4,096 颗芯片上每卡仅占 **$8\text{ TB} / 4096 \approx 1.95\text{ GB}$**，远低于 96 GB。
   - **通信核算**：3 条网格轴全用于 FSDP 时，单卡保持计算受限需 $B/N > 850$，即全局最小批次为 $850 \times 4096 = \mathbf{3.48\text{M}}$ tokens $> 3\text{M}$ tokens，因此会进入通信受限区间。

3. **混合 FSDP + TP：可行！**
   - **门槛验证**：单卡最低批次门槛为：

     $$\frac{2550^2}{2F} = \frac{6{,}502{,}500}{2 \times 13{,}824} \approx \mathbf{235\text{ tokens/卡}}$$

     当前单卡批次为 $3\times 10^6 / 4096 \approx \mathbf{732} > 235$，完全处于计算受限区间！
   - **最优配比**（3D 网格上取 $M_X = 2, M_Y = 1$）：

     $$X_{\text{opt}} = \sqrt{\frac{B}{F}\frac{M_X}{M_Y}N} = \sqrt{\frac{3\times 10^6 \times 2 \times 4096}{13{,}824}} \approx 1333$$

     取最接近的 2 的幂次：**$X = 1024$（FSDP）**、**$Y = 4$（TP）**。
   - **显存与单步耗时**：单卡总显存与第 (2) 问相同（约 **1.95 GB**）。按 $6BN_{\text{params}}$ 计算单步总 FLOPs，在 40% MFU 下每步耗时：

     $$T_{\text{step}} = \frac{6 \times (3\times 10^6) \times (13\times 10^9)}{4096 \times 4.6\times 10^{14} \times 0.4} \approx \mathbf{300\text{ ms}}$$

{% enddetails %}

<h3 markdown=1 class="next-section">第 5 部分到此结束！想看如何把整套数学工具实战落地到真实 LLaMA 3 集群训练中，请[点击进入第 6 部分：实战训练 LLaMA 3](../applied-training/)！</h3>

---

## <span class="step-badge">10</span> 附录 A：从矩阵求导法则机械推导反向通信

如何不靠死记硬背，就能精确推导出任意并行策略在反向传播中需要的集合通信？只需回到单矩阵乘法 $Y = X \cdot A$ 的基本矩阵求导恒等式：

$$\frac{dL}{dA} = X^T \left(\frac{dL}{dY}\right), \qquad \frac{dL}{dX} = \left(\frac{dL}{dY}\right) A^T$$

将其直接套用到两步前向公式 `Out[B, D] = In[B, D] *_D W_in[D, F] *_F W_out[F, D]`（令 `Tmp = In * W_in`），即可写出反向传播的 4 个纯数学恒等式（尚未涉及任何分片）：

<div markdown=1 class="algorithm">

1. dW<sub>out</sub>[F, D] = Tmp[B, F] \*<sub>B</sub> dOut[B, D]
2. dTmp[B, F] = dOut[B, D] \*<sub>D</sub> W<sub>out</sub>[F, D]
3. dW<sub>in</sub>[D, F] = In[B, D] \*<sub>B</sub> dTmp[B, F]
4. dIn[B, D] = dTmp[B, F] \*<sub>F</sub> W<sub>in</sub>[D, F]

</div>

**机械推导步骤：**
1. 把你选定的并行策略所规定的所有张量分片下标（`In`, `Tmp`, `W_in`, `W_out`, `Out`）直接填入上述 4 个公式（记住：**梯度张量的目标分片与原张量完全相同**，例如 `dOut` 与 `Out` 同分片、`dW_in` 与 `W_in` 同分片）。
2. 对每一行套用[第 3 节](../sharding/)的分片矩阵乘法通信规则（收缩维单侧分片 $\to$ `AllGather`；收缩维双侧同轴分片 $\to$ 局部乘法后接 `ReduceScatter` 或 `AllReduce`），所有反向集合通信便会水到渠成地唯一确定。
