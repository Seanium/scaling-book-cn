---
title: "关于 Transformer 推理的一切（All About Transformer Inference）"
---

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">① 双相本质：Prefill vs Decode</div>
    <p>推理是披着同一模型外衣的两类异构负载：<strong>Prefill</strong> 并行处理整段提示词、天然计算受限；<strong>Decode</strong> 逐 token 串行生成、长期受限于 HBM 带宽。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">② KV Cache 显存与带宽墙</div>
    <p>每条请求维护独立 KV 缓存，在批次维度<strong>零复用</strong>。当 KV 搬运量追平权重时，继续增大 Batch 的吞吐收益迅速饱和，必须依靠 GQA、量化与分页管理破局。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">③ 解码专属分布式分片</div>
    <p>Decode 禁用 FSDP、纯 DP 与序列并行，只能走<strong>深度张量并行</strong>（可突破 FLOPs-ICI 拐点以换取低延迟），并在芯片数超过 KV 头数时对 KV 做头+批次二维分片。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">④ 现代推理引擎系统工程</div>
    <p>通过 <strong>Continuous Batching</strong> 消除空槽、<strong>Prefill/Decode 分离</strong>解除尾延迟阻塞、<strong>Prefix Trie</strong> 复用公共前缀，并用 <strong>Speculative Decoding</strong> 榨干闲置算力。</p>
  </div>
</div>

> **本章导航**：本精学版按“计算物理约束 → 屋顶线公式推导 → 显存与延迟建模 → KV 与量化压缩 → 多卡分片 → 推理引擎调度 → 实战习题与附录”的工程逻辑重构全章，完整保留全部 19 张原书图解、核心公式、数据表、8 道精解与 4 篇深度附录，并补全原书跳过的逐步代数推导与现代推理系统（W8A16/W4A16、vLLM PagedAttention、PD 分离、Medusa/EAGLE）底层机制。

---

## <span class="step-badge">01</span> 推理的本质：从朴素采样到 Prefill / Decode 双相架构

训练关注损失函数下降与固定集群下的吞吐量；而模型上线推理的核心任务是**自回归采样（autoregressive sampling）**：输入前缀序列，模型输出下一个 token 的对数概率分布 $\log p(\text{next token}_i \mid \text{previous tokens})$，采样得到新 token 后拼接到末尾并循环往复，直到输出 `<EOS>` 或触发长度上限。<d-footnote>从历史来看，你可以在完全不碰推理代码的情况下完成相当惊人数量的 Transformer 研究——基于打分的多选题基准评测甚至不需要正经实现 KV 缓存或生成循环就能高效运行。这意味着，尤其是在科研代码库中，推理路径上往往存在大量触手可及的优化空间。</d-footnote>

### 为什么必须引入 KV 缓存？复杂度拆解

如果不保存任何中间状态，每生成一个新 token 都把当前长度为 $i$ 的整条前缀重新跑一遍前向传播，就是**朴素采样（naive inference）**：

{% include figure.liquid path="assets/img/naive-inference.png" class="img-fluid" caption="<b>图 1：</b>对 Transformer 进行朴素采样。蓝色 logits 给出下一个 token 的概率分布。由于每步都重算整个前缀，生成 $n$ 个 token 的总复杂度急剧膨胀。" %}

让我们把复杂度账本展开算清（假设生成总长度为 $n$）：

- **朴素采样（无 KV Cache）**：在第 $i$ 步，FFW 需处理全部 $i$ 个 token（耗时 $O(i)$），因果自注意力需计算 $i \times i$ 矩阵（耗时 $O(i^2)$）。累加 $i = 1 \dots n$：

$$
\text{FFW 总量} = \sum_{i=1}^{n} O(i) = O(n^2), \qquad \text{Attention 总量} = \sum_{i=1}^{n} O(i^2) = O(n^3)
$$

- **引入 KV 缓存（KV Cache）**：在因果点积注意力中，历史 token 的键（Key）和值（Value）投影只依赖其自身及更早位置，不会因后续新 token 而改变。只要把每个历史 token 的 $K, V$ 投影缓存在 HBM 中，第 $i$ 步只需对**当前这 1 个新 token** 执行 FFW 与 QKV 投影（$O(1)$），再让新查询向量 $q_i$ 与缓存中的 $i$ 个历史 $K, V$ 做点积（$O(i)$）。累加 $i = 1 \dots n$：

$$
\text{FFW 总量} = \sum_{i=1}^{n} O(1) = O(n), \qquad \text{Attention 总量} = \sum_{i=1}^{n} O(i) = O(n^2)
$$

借助 KV Cache，FFW 与 Attention 复杂度各自整整降低了一个数量级。由此，Transformer 推理自然分裂为两个特征截然不同的阶段：

<div class="compare-grid">
<div markdown=1 class="compare-card">
#### 阶段一：预填充（Prefill）

- **输入**：完整提示词（长度 $S_{\text{in}}$ 通常数百至数万 token）。
- **执行**：一次性并行前向计算所有提示词 token，将各层产生的 $K, V$ 投影写入 **KV Cache**，并输出末尾 token 的 logits。
- **性能指标**：决定**首字延迟（TTFT, Time To First Token）**。
- **硬件特征**：高并发矩阵乘（GEMM），**计算受限（Compute-Bound）**。
</div>
<div markdown=1 class="compare-card">
#### 阶段二：生成 / 解码（Generation / Decode）

- **输入**：上一步采样的 **1 个新 token** + 已有 KV Cache。
- **执行**：单步前向计算新 token 的 $Q, K, V$，对历史 KV Cache 执行注意力计算，将新 $K, V$ 追加至缓存并产出下一步 logits；循环直至 `<EOS>`。
- **性能指标**：决定**单 token 延迟（TPOT / Per-Token Latency）**。
- **硬件特征**：极瘦矩阵-向量乘（GEMV/瘦 GEMM），**显存带宽受限（Memory-Bound）**。
</div>
</div>

{% include figure.liquid path="assets/img/cached-inference.png" class="img-fluid" caption="<b>图 2：</b>带 KV 缓存的高效 Transformer 采样。<b style=\"color: red;\">预填充（Prefill）</b>并行处理提示词并填充 KV 缓存；<b style=\"color: blue;\">生成（Generation）</b>每步仅送入 1 个新 token，复用历史 KV 缓存并将新投影追加写回，使 FFW 总复杂度降至 $O(n)$。" %}

### 推理系统的三维优化目标：吞吐、TTFT 与 TPOT

与训练“单芯片吞吐量越大越好”不同，推理引入了严格的**延迟（Latency）**维度。不同业务场景位于帕累托前沿的不同位置：

| 业务负载类型 | 核心优化目标 | 典型批处理策略 | 工程约束特征 |
| :--- | :--- | :--- | :--- |
| **离线批量推理**（评测打分、合成数据） | 最小化单 token 摊销成本（最大化单卡吞吐） | 极大 Batch，充分拉满 MFU | 对 TTFT 和单条 TPOT 几乎不敏感 |
| **在线对话 / 流式 API**（ChatGPT / Gemini） | 低 TTFT + TPOT 快于人类阅读速度 + 规模化低成本 | 动态 Continuous Batching + PD 分离 | 需在延迟 SLA 内尽量提高有效并发 |
| **端侧本地推理**（笔记本运行 `llama.cpp`） | 极致单请求低延迟（TPOT 越小越好） | $B = 1$（单用户） | 严格受限于本地内存带宽与容量，重度依赖 4-bit 量化 |

下面的交互模拟器直观展示了同一 70B 模型在 **Prefill** 与 **Decode** 阶段的算术强度与耗时悬殊差异——试着拖动输入长度 $S_{\text{in}}$ 与并发 Batch $B$，观察两个阶段瓶颈如何分化：

<div class="interactive-widget" data-widget="prefill-vs-decode"></div>

### 更细粒度地解剖一次前向传播

训练阶段往往只需把 Transformer 粗略看成一摞 FFW 块；但在推理中，FLOPs 更少、合批更难、延迟更苛刻、KV Cache 权重更大，我们必须精确拆分单次前向的三大算子族<d-footnote>你在本章中会反复体会到一点：推理比训练严苛得多。我们的 FLOPs 往往少得多，凑大批次（batching）的机会更少，对延迟的敏感度高得多，而且 KV 缓存还极大地增加了推理的复杂性。</d-footnote>：

1. **线性投影运算（Linear Ops）**：MLP（$W_{\text{in}}, W_{\text{out}}$，SwiGLU 为 gate/up/down 三矩阵）与注意力投影（$W_Q, W_K, W_V, W_O$）。执行模式：从 HBM 读权重与激活 → 矩阵乘 → 写回输出激活。
2. **点积注意力（Dot-Product Attention）**：从 HBM 读取查询 $Q$ 与历史 $K, V$ 缓存 → 执行 $QK^T$、Softmax 与 $AV$ → 写回注意力输出。
3. **逐元素与控制算子**：LayerNorm / RMSNorm、激活函数、RoPE 位置编码、KV 追加写入与 Token 采样。这类算子 FLOPs 极低，主要依赖算子融合（operator fusion）避免额外 HBM 往返。

---

## <span class="step-badge">02</span> 线性层与注意力的屋顶线：为什么 Prefill 吃算力、Decode 卡带宽？

本节我们用[第 1 部分](../roofline/)的屋顶线模型，对**线性层**和**点积注意力**做逐行代数推导，精确定位单卡内部的性能墙。

### 2.1 线性层的算术强度与临界批次大小 $B_{\text{crit}}$

考虑任意一个线性层：输入激活 $X \in \mathbb{R}^{B \times D}$（单元素字节数 $b_a$），权重 $W \in \mathbb{R}^{D \times F}$（单元素字节数 $b_w$），输出 $Y \in \mathbb{R}^{B \times F}$（字节数 $b_a$）。这里 $B$ 表示**本次前向传播中每个模型副本同时处理的 token 总数**（Prefill 中 $B = B_{\text{req}} \cdot S_{\text{in}}$；Decode 中 $B = B_{\text{req}} \cdot 1$）。

**第一步：写出计算时间与访存时间**

- 矩阵乘法总浮点运算量（乘加各算 1 FLOP）：$\text{FLOPs} = 2BDF$。
- HBM 读写总字节数（读 $X$、读 $W$、写 $Y$）：$\text{Bytes} = b_a BD + b_w DF + b_a BF$。
- 设硬件有效算力为 $C$（FLOPs/s），HBM 带宽为 $W_{\text{hbm}}$（Bytes/s）：

$$
T_{\text{math}} = \frac{2BDF}{C}, \qquad T_{\text{comms}} = \frac{b_a BD + b_w DF + b_a BF}{W_{\text{hbm}}}
$$

（对于全 bf16 运算，$b_a = b_w = 2$，即 $T_{\text{comms}} = \frac{2BD + 2DF + 2BF}{W_{\text{hbm}}}$。）

**第二步：计算精确算术强度并化简**

因为加速器可重叠（overlap）计算与 HBM 读取，达到计算受限的条件是 $T_{\text{math}} \ge T_{\text{comms}}$，等价于算子算术强度不低于硬件算存比 $\alpha_{\text{hbm}} = C / W_{\text{hbm}}$：

$$
I_{\text{linear}} = \frac{2BDF}{b_a BD + b_w DF + b_a BF} = \frac{2B}{b_w + b_a \frac{B}{F} + b_a \frac{B}{D}} \ge \frac{C}{W_{\text{hbm}}} = \alpha_{\text{hbm}}
$$

在典型大模型推理中，$D, F \gtrsim 4096 \sim 16384$，而解码批次 $B$ 通常仅数十到数百，因此 $B/F \ll 1$ 且 $B/D \ll 1$，激活搬运项相对权重搬运项可忽略（$b_a BD + b_w DF + b_a BF \approx b_w DF$）：

$$
I_{\text{linear}} \approx \frac{2B}{b_w} \ge \frac{C}{W_{\text{hbm}}} \implies B \ge \frac{b_w}{2} \cdot \frac{C}{W_{\text{hbm}}}
$$

以 TPU v5e 的全 bf16（$b_w = 2, C = 1.97 \times 10^{14}\text{ FLOPs/s}, W_{\text{hbm}} = 8.20 \times 10^{11}\text{ Bytes/s}$）为例：

$$
\alpha_{\text{hbm}}^{\text{v5e, bf16}} = \frac{1.97 \times 10^{14}}{8.20 \times 10^{11}} \approx 240 \implies B_{\text{crit}} = 240
$$

将通用量化方案纳入考量：令 $\beta = \text{bits per param} / \text{bits per activation}$（同时注意 $C$ 应取**实际执行矩阵乘的硬件精度峰值算力**），可得广义临界批次公式：

<div markdown=1 class="formula-card">
<p class="box-label">核心公式 · 线性层计算受限临界批次</p>

$$
B_{\text{crit}} = \beta \cdot \alpha_{\text{hbm}} = \left(\frac{\text{bits per param}}{\text{bits per activation}}\right) \cdot \frac{C_{\text{act}}}{W_{\text{hbm}}}
$$

- **bf16 权重 × bf16 激活**（W16A16）：TPU v5e 上 $B_{\text{crit}} = 1 \times 240 = \mathbf{240}$；H100 上约为 $\mathbf{280\text{–}295}$。
- **int8 权重 × bf16 激活**（W8A16）：权重字节减半，算力仍走 bf16 MXU，$B_{\text{crit}} = \frac{1}{2} \times 240 = \mathbf{120}$。
- **int4 权重 × bf16 激活**（W4A16）：权重字节降为 $1/4$，$B_{\text{crit}} = \frac{1}{4} \times 240 = \mathbf{60}$。
- **int8 权重 × int8 激活**（W8A8）：权重字节减半，但 TPU v5e 的 int8 峰值算力翻倍至 $394\text{–}400\text{ TOPs/s}$，$\alpha_{\text{hbm}}$ 同步翻倍，$B_{\text{crit}}$ 回到 $\mathbf{240}$！
</div>

<div markdown=1 class="intuition-box">
<p class="box-label">底层架构延伸 · W8A16/W4A16 片上实时反量化 vs 训练期 FP8</p>

为什么**训练与 Prefill** 偏爱 **FP8（W8A8）**，而**低延迟 Decode** 更偏爱 **W8A16 / W4A16（Weight-Only Quantization）**？核心在于算子所处的 Roofline 区域与片上存储层级：

1. **片上实时反量化流水线（On-the-fly Dequantization）**：在 W4A16 / W8A16 融合核函数（如 Marlin、AWQ、TPU Pallas/XLA 融合算子）中，压缩后的 int4/int8 权重及反量化缩放因子（scale/zero-point）经由窄窄的 **HBM 总线**搬入片上 **SRAM / VMEM / 寄存器**；紧接着在寄存器/VPU 内直接反量化为 bf16/fp16，并**不经 HBM 写回**，立刻送入 Tensor Core / MXU 与 bf16 激活执行矩阵乘。
2. **Decode（Memory-Bound）只缺带宽，不缺 FLOPs**：当 $B \ll B_{\text{crit}}$ 时，MXU / Tensor Core 大量周期处于空转。W4A16 直接把 HBM 权重搬运量砍成 $1/4$，延迟直接缩短近 $4\times$，同时激活值保留高精度 bf16，彻底规避了 LLM 激活离群值（activation outliers）量化带来的精度损失。
3. **Training / Prefill（Compute-Bound）只缺 FLOPs**：此时 $B \gg B_{\text{crit}}$，HBM 权重加载时间早已被计算掩盖，W4A16 无法提升峰值算力；唯有 **FP8（W8A8）** 能触发硬件 $2\times$ 的低精度矩阵乘单元，真正抬高算力屋顶。
</div>

<p markdown=1 class="takeaway"><strong>Prefill vs Decode 线性层铁律：</strong>在 <strong>Prefill</strong> 中，单条提示词长度几乎总是远超 $B_{\text{crit}}$（240–280），线性层天然计算受限——直接最大化 MFU 即可同时优化吞吐与 TTFT，无需为短提示词强行合批。而在 <strong>Decode</strong> 中，每条请求每步只贡献 1 个 token，必须维持超过 240 条并发请求才能吃满 bf16 算力，这在在线低延迟服务中极难达成。</p>

---

### 2.2 点积注意力与 KV Cache 的算术强度

转向自注意力模块时，瓶颈机制发生质变。以纯多头注意力（MHA）中单层单头（或将所有头合并维度记为 $D = N \cdot H$）的 **FlashAttention** 融合算子为例<d-footnote>这里我们做了不少简化，忽略了 softmax、掩码（mask）等非矩阵乘法 FLOPs。它们理应与主计算或 HBM 读取相互重叠，但在某些代际的 TPU 上做到这一点并不容易。虽然这些细节不会改变“KV 缓存通常是访存受限”的核心结论，但实际工程中仍值得留意。</d-footnote>：

1. 从 HBM 读取查询张量 $Q \in \text{bf16}[B, T, D]$ $\longrightarrow 2BTD\text{ Bytes}$
2. 从 HBM 读取 KV 缓存 $K, V \in \text{bf16}[B, S, D]$ $\longrightarrow 2 \times 2BSD = 4BSD\text{ Bytes}$
3. 计算 $QK^T$（FlashAttention 在片上 SRAM/VMEM 完成在线 Softmax，**不将 $[B, S, T]$ 分数矩阵写回 HBM**）$\longrightarrow 2BSTD\text{ FLOPs}$
4. 计算 $AV$ $\longrightarrow 2BSTD\text{ FLOPs}$
5. 将输出张量 $O \in \text{bf16}[B, T, D]$ 写回 HBM $\longrightarrow 2BTD\text{ Bytes}$

**将总 FLOPs 除以总 HBM 读写字节数，逐步化简：**

<div markdown=1 class="formula-card">
<p class="box-label">核心公式 · 点积注意力算术强度（MHA）</p>

$$
I_{\text{MHA}} = \frac{2BSTD + 2BSTD}{2BTD + 4BSD + 2BTD} = \frac{4BSTD}{4BSD + 4BTD} = \frac{ST}{S + T}
$$

- **预填充阶段（$S = T$）**：

$$
I_{\text{prefill}} = \frac{T^2}{2T} = \frac{T}{2} = \Theta(T)
$$

只要提示词长度 $T \ge 2\alpha_{\text{hbm}}$（TPU v5e 上约为 $480$ tokens），Prefill 注意力即进入**计算受限**区间！

- **生成阶段（$T = 1, S \gg 1$）**：

$$
I_{\text{decode}} = \frac{S \cdot 1}{S + 1} \approx 1 \quad (\ll \alpha_{\text{hbm}} = 240)
$$

分子分母中的批次 $B$ 与维度 $D$ **完全约去**！无论你把 Batch 拉到多大，MHA 解码注意力的算术强度恒定锁死在 $\approx 1\text{ FLOP/Byte}$。
</div>

<div markdown=1 class="intuition-box">
<p class="box-label">核心直觉 · 为什么增大 Batch 救不了 Decode Attention？</p>

从线性代数视角看，线性层是**共享权重矩阵乘**（$B$ 条请求的激活共享同一份 $W \in \mathbb{R}^{D \times F}$，每加载 1 字节权重可服务 $B$ 个 token，算术强度随 $B$ 线性增长）；而 Decode Attention 等价于**批次独立权重的矩阵乘（Unique-Weight Matmul）**——第 $b$ 条请求的查询向量 $q_b$ 只能乘以属于它自己的历史 $K_b, V_b$，批次之间**零数据复用**！

因此，Batch 翻倍，KV Cache 读取字节数同步翻倍，算术强度纹丝不动。唯一能打破这堵墙的方法是在**同一条请求的多个 Query 头之间共享 KV**——也就是 **GQA / MQA**！若每组 $G = N / K$ 个 Query 头共享 1 个 KV 头，则 $K, V$ 字节数缩小 $G$ 倍，Decode Attention 算术强度从 $\approx 1$ 提升至 $\approx G$（例如 LLaMA 3 中 $G=8$，虽仍远低于 240、依然访存受限，但 HBM 带宽消耗直降 $8\times$！）。
</div>

<p markdown=1 class="takeaway"><strong>黄金法则：</strong>Prefill 阶段，只要序列长度大于 ~480 tokens，注意力与线性层双双处于计算受限；而在 Decode 阶段，注意力<strong>永远处于 HBM 带宽受限</strong>。</p>

**什么时候增大 Batch 会撞上吞吐收益递减墙？**
随着 $B$ 增大，线性层的权重读取成本被摊薄到 $1/B$，而 KV 缓存读取成本按 $B$ 线性增长。当**单步总 KV 访存量与模型参数总量相当**时，系统从“权重带宽主导”切换为“KV 带宽主导”，总吞吐逼近天花板 $W_{\text{hbm}} / \text{Bytes}_{\text{KV}}$：

$$
B_{\text{sat}} \approx \frac{\text{Parameter Bytes}}{\text{KV Cache Bytes per seq}} \sim \frac{\text{线性层参数字节 } (\propto 2DF)}{\text{KV 缓存字节 } (\propto 2SHK)} \approx \frac{F}{S} \quad (\text{MHA 下 } HK \approx D)
$$

若启用 $G = N/K$ 的 GQA，这一拐点可同步放大至 $\sim G \cdot F / S$。

---

### 2.3 LLM 延迟与吞吐量的理论上下界

综合线性层（可被算力或带宽限制）与注意力（解码期恒受带宽限制），我们得到整章最重要的三组屋顶线估算公式：

<div markdown=1 class="formula-card">
<p class="box-label">核心公式 · Decode 单步延迟与吞吐理论边界</p>

**① 小批次（全内存带宽受限）单步延迟下界：**

$$
\text{Theoretical Min Step Time} = \frac{\text{Batch Size} \times \text{KV Cache Size} + \text{Parameter Size}}{\text{Total Memory Bandwidth}}
$$

**② 小批次理论最大吞吐量（Tokens/s）：**

$$
\text{Theoretical Max Tokens/s} = \frac{\text{Batch Size}}{\text{Min Step Time}} = \frac{\text{Batch Size} \times \text{Total Memory Bandwidth}}{\text{Batch Size} \times \text{KV Cache Size} + \text{Parameter Size}}
$$

**③ 通用单步耗时公式（涵盖大 Batch 下 MLP 转为计算受限）：**

$$
\text{Theoretical Step Time (General)} = \underbrace{\frac{\text{Batch Size} \times \text{KV Cache Size}}{\text{Total Memory Bandwidth}}}_{\text{Attention（永远带宽受限）}} + \underbrace{\max\left(\frac{2 \times \text{Batch Size} \times \text{Parameter Count}}{\text{Total FLOPs/s}}, \frac{\text{Parameter Size}}{\text{Total Memory Bandwidth}}\right)}_{\text{MLP / 线性层（可计算受限）}}
$$
</div>

> **随堂测验**：假设在 TPU v5e 4×4 切片（16 颗芯片）上部署一个 30B 参数的稠密模型，采用 **int8 权重 + bf16 FLOPs（W8A16）** 执行生成，上下文长度 8192，每 token 的 KV 缓存为 100 kB。求 $B=4$ 和 $B=256$ 时的单步延迟理论下界？

{% details 点击查看解答。 %}

**第一步：核算集群硬件规格与数据体量**

- 集群总 HBM 带宽：$16 \times 8.2 \times 10^{11} = 1.312 \times 10^{13}\text{ Bytes/s}$（$13.12\text{ TB/s}$）。
- 集群总 bf16 算力：$16 \times 1.97 \times 10^{14} = 3.152 \times 10^{15}\text{ FLOPs/s}$（$3.152\text{ PFLOPs/s}$）。
- 模型参数大小（int8，1 B/param）：$30 \times 10^9\text{ Bytes} = 30\text{ GB}$。
- 单条序列 KV Cache 大小：$100 \times 10^3 \times 8192 \approx 8.192 \times 10^8\text{ Bytes} \approx 819\text{ MB}$。
- W8A16 临界批次：$B_{\text{crit}} = 240 / 2 = 120$。

**第二步：计算 $B = 4$（$4 < 120$，全带宽受限）**

$$
T_{\text{step}}(B=4) = \frac{4 \times 819 \times 10^6 + 30 \times 10^9}{16 \times 8.2 \times 10^{11}} = \frac{33.28 \times 10^9}{1.312 \times 10^{13}} \approx \mathbf{2.54\text{ ms}}
$$

**第三步：计算 $B = 256$（$256 > 120$，MLP 转为计算受限，Attention 仍带宽受限）**

$$
T_{\text{attn}} = \frac{256 \times 819 \times 10^6}{16 \times 8.2 \times 10^{11}} \approx 15.98\text{ ms}, \qquad T_{\text{mlp}} = \frac{2 \times 256 \times 30 \times 10^9}{16 \times 1.97 \times 10^{14}} \approx 4.87\text{ ms}
$$

$$
T_{\text{step}}(B=256) = 15.98 + 4.87 \approx \mathbf{20.85\text{ ms} \approx 21\text{ ms}}
$$

注意：在 $B=256$ 时，KV Cache 读取耗时（16 ms）已超过 MLP 计算耗时（4.9 ms）的 3 倍！

{% enddetails %}

上述公式勾勒出一条清晰的**吞吐量-延迟帕累托前沿（Pareto Frontier）**：Batch 越小延迟越低但成本越高；Batch 越大成本越低但延迟越高。下图出自 Google DeepMind 的经典推理论文 ESTI<d-cite key="esti"></d-cite>：

{% include figure.liquid path="assets/img/latency-cost.png" class="img-fluid" caption="<b>图 3：</b>PaLM 系列模型的成本（吞吐量倒数）与延迟帕累托前沿。芯片数（C）与批次大小（B）共同沿前沿移动；例外是绿点（PaLM 540B, C:32 B:16），因 HBM 容量不足无法容纳更大 Batch 导致吞吐受损。注意吞吐在 $B > 240$ 后趋平；int8 权重优化了前沿，但未提高最大 bf16 吞吐上限。" %}

<p markdown=1 class="takeaway"><strong>黄金法则：</strong>追求生成吞吐时，尽量将单模型副本批次推至临界值 $B_{\text{crit}}$（120 或 240），必要时扩大拓扑换取 HBM 容量；追求极低延迟时，缩小 Batch 或增加模型分片路数，以吞吐换时间。</p>

{% details 从硬件角度来看，这一结论还有一些需要注意的细微之处。点击查看补充说明。 %}

以上屋顶线模型是理想化的理论边界。真实系统中的拐点往往更平滑，主要原因有三：

1. **计算与 HBM 读取无法 100% 重叠**：编译器（如 XLA）调度并非绝对完美，尤其在细碎算子边界存在微小的流水气泡。
2. **分片模型中的 ICI 通信重叠受限**：在多卡张量并行下，XLA 常常难以把矩阵乘里的 ICI 集合通信与 FLOPs 完全重叠，因此线性层往往在 $\text{BS} > 32$ 附近就开始显现额外延迟惩罚。
3. **正因重叠不完美**：即使超过理论 $B_{\text{crit}}$，继续适度增大 Batch 仍可能榨出少量额外吞吐，但上述公式仍是最精准的一阶决策依据。

{% enddetails %}

---

## <span class="step-badge">03</span> 显存账本与 LLaMA 2-13B 延迟-吞吐建模

算清带宽与 FLOPs 后，我们必须核对**显存容量账本**。以 **LLaMA 2-13B** 为基准，逐项清点推理显存占用：

| 超参数 | 符号与含义 | 数值 |
| :--- | :--- | ---: |
| 层数 | $L$ (`num_layers`) | 40 |
| 隐藏维度 | $D$ (`d_model`) | 5,120 |
| FFW 中间维度 | $F$ (`ffw_dimension`) | 13,824 |
| Query 头数 | $N$ (`num_heads`) | 40 |
| KV 头数 | $K$ (`num_kv_heads`) | 40 |
| 单头维度 | $H$ (`qkv_dim`) | 128 |
| 词表大小 | $V$ (`num_embeddings`) | 32,000 |

**1. 模型参数清点（总计 13.0B）**

| 参数项 | 计算公式 | 元素数量 |
| :--- | :--- | :--- |
| **FFW 参数** | $D^2 \times \text{ffw\_multiplier} \times 3\text{（SwiGLU gate/up/down）} \times L$ | $5120 \times 5120 \times 2.7 \times 3 \times 40 = \mathbf{8.5 \times 10^9}$ |
| **注意力参数** | $[2(W_Q, W_O) \cdot D \cdot N \cdot H + 2(W_K, W_V) \cdot D \cdot K \cdot H] \times L$ | $(2 \cdot 5120 \cdot 40 \cdot 128 + 2 \cdot 5120 \cdot 40 \cdot 128) \times 40 = \mathbf{4.2 \times 10^9}$ |
| **词表参数** | $2\text{（输入/输出词嵌入）} \times V \times D$ | $2 \times 32000 \times 5120 = \mathbf{0.3 \times 10^9}$ |

<div class="compare-grid">
<div markdown=1 class="compare-card">
#### 训练显存结构（TB 级重压）

- bf16 权重 + fp32 主权重 + AdamW 一/二阶矩 + 梯度 $\approx 16\text{ B/param} \approx \mathbf{208\text{ GB}}$（仅 bf16 权重+fp32 优化器亦达 ~100 GB）。
- 反向传播所需激活值与梯度检查点动辄达到**数 TB**。
</div>
<div markdown=1 class="compare-card">
#### 推理显存结构（权重 + KV 双主导）

- **无优化器、无梯度**：bf16 权重仅占 **26 GB**（量化后更小）。
- **激活显存几乎可忽略**<d-footnote>尤其得益于 Flash Attention，它避免了将巨大的注意力矩阵实体化到显存中。</d-footnote>：预填充 8k token 单层激活仅 $8192 \times 5120 \times 2\text{ B} \approx \mathbf{80\text{ MB}}$，且超长上下文可分块预填充（chunked prefill）。
- **真正的显存黑洞**：随 Batch 与序列长度双线性膨胀的 **KV Cache**。
</div>
</div>

**2. KV Cache 显存公式**

<div markdown=1 class="formula-card">
<p class="box-label">核心公式 · 单条序列 KV 缓存体积</p>

$$
\text{KV Cache Size} = 2 \cdot b_{\text{kv}} \cdot L \cdot K \cdot H \cdot T
$$

其中系数 $2$ 对应 Key 和 Value 两个张量，$b_{\text{kv}}$ 为每元素字节数（bf16 取 2，int8/fp8 取 1）。代入 LLaMA 2-13B（$T = 8192$，bf16）：

$$
8192\,(T) \times 40\,(K) \times 128\,(H) \times 40\,(L) \times 2\text{ B} \times 2 = \mathbf{6.7\text{ GB / 序列}}
$$

**只需 4 条 8k 序列，KV Cache（26.8 GB）就反超整个模型权重（26 GB）！**
</div>

### LLaMA 2-13B 在 8×TPU v5e 上的定量对比：MHA vs 1:5 GQA

8 颗 TPU v5e 的硬件总预算为：**128 GiB HBM**、**6.5 TiB/s 聚合带宽**（0.82 TiB/s × 8）、**1600 TFLOPs/s 算力**。在 $S=8192$、bf16 精度下，对比原生 MHA（$K=40$）与采用 1:5 [GQA/GMQA](#tricks-for-improving-generation-throughput-and-latency)（保持参数量不变，$K=8$，KV 缓存缩小 5 倍）的理论极限：

**场景 A：原生 MHA（$K=40$，单条 KV = 6.7 GiB）**

| 批次大小（Batch Size） | 1 | 8 | 16 | 32 | 64 | 240 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| KV 缓存显存 (GiB) | 6.7 | 53.6 | 107.2 | 214.4 | 428.8 | 1608 |
| 总显存 (GiB) | 32.7 | 79.6 | 133.2 *(OOM)* | 240.4 *(OOM)* | 454.8 *(OOM)* | 1634 *(OOM)* |
| 理论单步耗时 (ms) | 4.98 | 12.13 | 20.30 | 36.65 | 69.33 | 249.09 |
| 理论吞吐量 (tokens/s) | 200.61 | 659.30 | 787.99 | 873.21 | 923.13 | 963.53 |

**场景 B：1:5 GQA（$K=8$，单条 KV = 1.34 GiB，缩小 5×）**

| 批次大小（Batch Size） | 1 | 8 | 16 | 32 | 64 | 240 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| KV 缓存显存 (GiB) | 1.34 | 10.72 | 21.44 | 42.88 | 85.76 | 321.6 |
| 总显存 (GiB) | 27.34 | 36.72 | 47.44 | 68.88 | **111.76** *(可装下!)* | 347.6 |
| 理论单步耗时 (ms) | 4.17 | 5.60 | 7.23 | 10.50 | 17.04 | 52.99 |
| 理论吞吐量 (tokens/s) | 239.94 | 1,429.19 | 2,212.48 | 3,047.62 | **3,756.62** | **4,529.34** |

**对比洞察**：在 MHA 下，128 GiB HBM 连 $B=16$ 都装不下；且即使不考虑 OOM，吞吐从 $B=16$（788 tok/s）翻 15 倍到 $B=240$（964 tok/s）仅多赚 22%（完全被 KV 带宽墙锁死！）。而把 KV 缩小 5 倍后，128 GiB 显存轻松容纳 $B=64$，延迟、最大批次与极限吞吐（**4,529 tok/s，提升 4.7×**）全面跃升！正因如此，现代模型如 LLaMA-3 8B 标配了 32 Q 头 + 8 KV 头的 GQA（[配置来源](https://huggingface.co/MaziyarPanahi/Llama-3-13B-Instruct-v0.1/blob/dfdeb40bdb2c149dfa399ea2be0d56eb120f0831/config.json)）。

<p markdown=1 class="takeaway"><strong>核心要点：</strong>除了模型参数，KV Cache 体积对推理性能（最大并发、单步延迟与吞吐天花板）起决定性作用。必须综合运用架构级与运行时优化死死压低 KV 开销。</p>

现在你可以亲自动手调试 **LLaMA 3-70B** 在 8×TPU v5e 上的精度（bf16 / int8 / int4）、并发 Batch 与上下文长度，亲眼验证权重带宽、KV 带宽与 128 GB OOM 红线之间的动态博弈：

<div class="interactive-widget" data-widget="inference-sim"></div>

---

## <span class="step-badge">04</span> 提升生成阶段吞吐量与延迟的核心技巧 {#tricks-for-improving-generation-throughput-and-latency}

自原始 Transformer 论文（[Attention is All You Need](https://arxiv.org/abs/1706.03762)）提出以来，业界沉淀了五大直击 KV Cache 与带宽瓶颈的优化武器，涵盖**模型架构改造**与**运行时系统优化**两个层面：

### 4.1 分组多查询注意力（GQA / GMQA / MQA）

减少 KV 头数 $K$，令每组 $G = N/K$ 个 Query 头共享同一组 $K, V$ 头（极限 $K=1$ 即 MQA）。这带来双重红利：

1. **KV 缓存体积与带宽同步缩小 $G\times$**，而模型质量几乎无损。
2. **解码注意力算术强度提高 $G\times$**（由 $\approx 1$ 升至 $\approx G$，详见[第 4 部分](../transformers/)习题 4）。

{% include figure.liquid path="assets/img/gmqa.png" class="img-fluid" caption="<b>图 4：</b>MHA（1:1）、GQA/GMQA（多 Q 头分组共享 KV）与 MQA（所有 Q 头共享单 KV 头）结构对比。" %}

### 4.2 局部注意力交替（Local / Sliding Window）与跨层 KV 共享

- **交替局部注意力（Local Attention）**：部分层仅关注最近固定窗口长度 $W$（掩码呈对角带状），使这些层的 KV Cache 上限被封顶在 $W$。当上下文 $S \gg W$ 时，将局部层与全局层交替混排可大幅削减总 KV 占用与带宽读取。
- **跨层共享 KV（Cross-Layer KV Sharing）**：多个相邻层复用同一份 KV 缓存。需要注意一个关键硬件细节：跨层共享确实能**减少 HBM 容量占用**（支撑更大 Batch、更多前缀缓存与更低网络传输量），但在执行相邻层计算时，如果片上 SRAM 装不下整条长 KV，仍需多次从 HBM 重读，**因此未必直接降低单步延迟**。

{% include figure.liquid path="assets/img/kv-sharing.png" class="img-fluid" caption="<b>图 5：</b><b>左图：</b>标准多层全全局注意力。<b>右图：</b>全局/局部窗口交替并结合相邻层 KV 共享的架构设计。来源：<a href=\"https://research.character.ai/optimizing-inference/?ref=blog.character.ai\">Character.ai 博客</a>。" %}

### 4.3 权重量化与 KV 缓存量化（Quantization）

推理对数值精度的容忍度远高于训练，即便未做量化感知训练（QAT），训练后量化（PTQ）将权重与 KV 压至 int8、fp8 乃至 int4 通常也能保持优异效果。量化同时撬动三大杠杆：

- **带宽翻倍**：权重与 KV 字节数减半/减至 $1/4$，带宽受限期的单步延迟同步缩短。
- **降低算力拐点**：W8A16 / W4A16 将 $B_{\text{crit}}$ 从 240 压低至 120 / 60，中小批次即可逼近算力屋顶。
- **释放 HBM 容量**：腾出显存装下更高并发 Batch 与更长上下文。

### 4.4 不规则读取与分页注意力（Ragged Reads & PagedAttention）

静态预分配最大长度（如一律按 8k 分配）会造成惊人的显存碎片与无效读取。运行时优化分为两级：

- **不规则 HBM 读取（Ragged Reads）**：定制 FlashAttention 核函数，按每条序列实际有效长度动态索引，跳过所有 padding 区域的 HBM 读取。
- **分页注意力（PagedAttention）**<d-cite key="paged"></d-cite>：以 **vLLM** 为代表，将操作系统的**虚拟内存分页机制**引入 KV Cache 管理——将每条序列的逻辑 KV 空间切分为固定大小（如 16 tokens）的块（Block/Page），通过**块表（Block Table）**映射到物理 HBM 中不连续的空闲页帧。
  - **零内部/外部碎片**：显存按需逐页动态分配，平均碎片率从静态分配的 $>60\%$ 骤降至 $<4\%$。
  - **写时复制（Copy-on-Write）**：共享系统提示词或多路束搜索（Beam Search）可直接复用同一批物理 KV 页，仅在分支分叉时拷贝单页。
  - **架构无关**：纯运行时优化，无需重训模型。

{% include figure.liquid path="assets/img/paged-attention.png" class="img-fluid img-small" caption="<b>图 6：</b>生成阶段，单个新 token（\"forth\"）通过页表索引对物理不连续的多个 KV 页执行注意力计算，彻底消除填充浪费。摘自 <a href=\"https://arxiv.org/pdf/2309.06180\">PagedAttention 论文</a>。" %}

<p markdown=1 class="takeaway"><strong>宏观视野：</strong>将 GQA + 局部/跨层共享 + 量化 + PagedAttention 组合叠加，可将 KV 缓存开销相对经典 MHA Transformer 压缩<strong>一个数量级以上</strong>，直接带来推理成本的数量级下降。</p>

---

## <span class="step-badge">05</span> 在多张加速器上分布式执行推理

当模型权重或并发 KV Cache 超出单卡 HBM，或需要聚合多卡带宽压低延迟时，必须跨多卡分布式推理。沿用[第 5 部分](../training/)的记法，Prefill 与 Decode 的并行策略截然不同。

### 5.1 预填充（Prefill）的分片策略

从屋顶线角度看，**Prefill 等同于单次前向训练**——几乎所有训练并行策略（Megatron 张量并行、序列并行、流水线并行甚至 FSDP）都完全适用，唯一区别是要把算出的 $K, V$ 留存下来。

**单序列 Prefill 通用分片法则：**

1. **先用张量并行（TP / Megatron）**：沿隐藏维 $F$ 与注意力头维 $N$ 分片，一直扩展到触发 ICI 通信墙（单轴约为 $F / 2200$，通常 4–8 路），并借助集合矩阵乘（Collective Matmul）重叠通信与计算。
2. **超限后叠加密集序列并行（Sequence Parallelism）**：沿序列维 $S$ 切分，用 **Ring Attention** 重叠跨卡 KV 传递与局部注意力计算；长上下文下通信开销占比极低。

<p markdown=1 class="takeaway"><strong>Prefill 分片铁律：</strong>先张量并行直至触及 ICI 拐点（4–8 路），超长上下文再加序列并行。</p>

---

### 5.2 生成（Decode）的分片策略

Decode 面临小 Batch + 严延迟 SLA + 重带宽瓶颈三重夹击，直接判了三种训练常用策略的“死刑”：

<div class="compare-grid">
<div markdown=1 class="compare-card">
#### 三种禁用策略

1. **严禁 FSDP**：从 HBM 读权重已经卡带宽，通过比 HBM 慢一个数量级的 ICI 每步 AllGather 权重是灾难性的。<d-footnote>训练结束后忘了把 FSDP 关掉，是导致推理性能暴跌一个数量级的常见低级失误。</d-footnote> **铁律：永远搬运极小的激活，绝不搬运庞大的权重与 KV！**
2. **无需模型内 Data Parallel**：DP 在每卡复制完整权重，不降低单请求延迟，严格劣于直接部署多个独立小规模副本。<d-footnote>这里的意思是，用较小的批次大小启动多个独立的模型服务实例。在模型层面做数据并行严格更差。</d-footnote>
3. **无序列维可切**：Decode 步 $T=1$，无法对输入激活做序列并行。
</div>
<div markdown=1 class="compare-card">
#### 唯一正解：深度张量并行（Model Parallelism）

- 沿隐藏维 $F$ 对 MLP 权重 $W_{\text{in}}, W_{\text{out}}$ 做 Megatron 分片；沿头维对 $W_Q, W_O$ 分片（$W_K, W_V$ 体积很小，当分片路数超过 $K$ 时直接复制比强行切分更划算）。
- **核心惊喜**：在训练中，TP 路数受限于 **FLOPs-ICI 拐点**（4–8 路）；但在带宽受限的 Decode 中，**我们可以大幅突破 8 路限制**，持续加卡以聚合更多 HBM 带宽压低单步延迟！
</div>
</div>

#### 推导：Decode 阶段张量并行的真正 ICI 上限

在内存带宽受限的 Decode 阶段，FLOPs 早已不是瓶颈，我们只需确保 **ICI 激活通信时间不超过 HBM 权重加载时间**（$T_{\text{ICI comms}} \le T_{\text{HBM comms}}$）。考虑一层 MLP 的 $W_{\text{in}}[D, F_Y]$（$Y$ 路分片，bf16）：

- **单卡 HBM 加载权重耗时**：读取 $[D, F/Y]$ 共 $2DF / Y$ 字节，耗时：

$$
T_{\text{HBM comms}} = \frac{2DF}{Y \cdot W_{\text{hbm}}}
$$

- **跨 $Y$ 卡 ICI AllReduce 激活耗时**：输出激活 $[B, D]$ 共 $2BD$ 字节；双向环 AllReduce 通信量 $= 2 \times \frac{2BD}{2} = 2BD$ 字节/单向链路（按有效带宽 $W_{\text{ici}}$ 计）：

$$
T_{\text{ICI comms}} = \frac{2BD}{W_{\text{ici}}}
$$

令 $T_{\text{ICI comms}} > T_{\text{HBM comms}}$ 求解通信开始反超带宽的临界分片路数 $Y_{\max}$：

<div markdown=1 class="formula-card">
<p class="box-label">核心公式 · Decode 深度张量并行上限</p>

$$
\frac{2BD}{W_{\text{ici}}} > \frac{2DF}{Y \cdot W_{\text{hbm}}} \iff \frac{W_{\text{hbm}}}{W_{\text{ici}}} > \frac{F}{Y \cdot B} \iff Y > \frac{F}{B \cdot \beta}, \qquad \beta = \frac{W_{\text{hbm}}}{W_{\text{ici}}}
$$

在 TPU v5e / v6e 上，$\beta = W_{\text{hbm}} / W_{\text{ici}} \approx 8$。以 $F = 16{,}384, B = 32$ 为例：

$$
Y_{\max} = \frac{16{,}384}{32 \times 8} = \mathbf{64\text{ 路模型并行！}}
$$

这意味着小 Batch 解码下，最多可横向扩展至 **64 路张量并行**持续榨取聚合 HBM 带宽降低延迟，而单卡吞吐几乎无损（前提是 KV Cache 也能完整 64 路切分）。
</div>

---

### 5.3 对 KV 缓存进行多维分片

既然 KV Cache 是注意力延迟的首要来源，我们绝不能在卡间复制 KV 缓存。但 GQA 模型的 KV 头数 $K$ 很小（例如 $K=8$），纯按头维分片最多只能切 $K$ 路！当模型并行总路数 $Y \cdot Z > K$ 时，如何把 KV Cache 继续打散到全部芯片？

1. **头维 + 批次维二维混合分片（$\text{KV}[2, B_Z, S, K_Y, H]$）**：先沿头维切满 $Y = K$ 路，再将剩余轴 $Z$ 用来沿 **Batch 维度**切分 KV 缓存！为此，每层注意力只需在激活上插入两次轻量级 **AllToAll**——计算前将 $Q$ 从模型分片重排为批次分片，计算后再将 $O$ 重排回模型分片。

{% include figure.liquid path="assets/img/esta-figure.png" class="img-fluid" caption="<b>图 7：</b>注意力分片对比：(a) 纯头维模型分片下的 MHA；(b) GQA/MQA 下对 KV Cache 实行头+批次混合分片，利用两次轻量级激活 AllToAll 在模型分片与批次分片间无痛切换。" %}

{% details 点击查看完整算法！ %}

下面给出沿 $Y$（KV 头维）与 $Z$（批次/Q 头组内维）两轴并行计算的完整注意力算法。令 $M = N / K$ 为每组 KV 头对应的 Q 头数（注意这里 $K$ 既作键张量名，下标 $K_Y$ 也表示 KV 头维度）：

<div markdown=1 class="algorithm">

1. X[B, D] = ...（来自上一层的未分片激活）
2. K[B<sub>Z</sub>, S, K<sub>Y</sub>, H], V[B<sub>Z</sub>, S, K<sub>Y</sub>, H] = ...（已有的 KV 缓存，按批次 $Z$ 与头 $Y$ 二维分片）
3. Q[B, N<sub>YZ</sub>, H] = X[B, D] \* W<sub>Q</sub>[D, N<sub>YZ</sub>, H]
4. Q[B<sub>Z</sub>, N<sub>Y</sub>, H] = **AllToAll**<sub>Z->B</sub>(Q[B, N<sub>YZ</sub>, H])
5. Q[B<sub>Z</sub>, K<sub>Y</sub>, M, H] = **Reshape**(Q[B<sub>Z</sub>, N<sub>Y</sub>, H])
6. O[B<sub>Z</sub>, S, K<sub>Y</sub>, M] = Q[B<sub>Z</sub>, K<sub>Y</sub>, M, H] \*<sub>H</sub> K[B<sub>Z</sub>, S, K<sub>Y</sub>, H]
7. O[B<sub>Z</sub>, S, K<sub>Y</sub>, M] = **Softmax**<sub>S</sub>(O[B<sub>Z</sub>, S, K<sub>Y</sub>, M])
8. O[B<sub>Z</sub>, K<sub>Y</sub>, M, H] = O[B<sub>Z</sub>, S, K<sub>Y</sub>, M] \*<sub>S</sub> V[B<sub>Z</sub>, S, K<sub>Y</sub>, H]
9. O[B, K<sub>Y</sub>, M<sub>Z</sub>, H] = **AllToAll**<sub>Z->M</sub>(O[B<sub>Z</sub>, K<sub>Y</sub>, M, H])
10. O[B, N<sub>YZ</sub>, H] = **Reshape**(O[B, K<sub>Y</sub>, M<sub>Z</sub>, H])
11. X[B, D] {U<sub>YZ</sub>} = W<sub>O</sub>[N<sub>YZ</sub>, H, D] \*<sub>N,H</sub> O[B, N<sub>YZ</sub>, H]
12. X[B, D] = **AllReduce**(X[B, D] {U<sub>YZ</sub>})

这套流程用两次针对极小激活张量 $Q, O$ 的 AllToAll，换来了整个庞大 KV 缓存的 100% 分布式本地驻留与全集群聚合 HBM 带宽！

</div>

{% enddetails %}

2. **序列维分片（Sequence Sharding for KV）**：当并发 Batch 极小（甚至 $B=1$）但上下文极长（如 128k–1M）时，批次维无从切分，此时可沿序列维 $S$ 切分 KV 缓存：先对极小的 $Q$ 向量做一次 AllGather，各卡并行对本地序列段算局部注意力与局部 log-sum-exp（在线 Softmax 统计量），最后跨卡做一次轻量级的 FlashDecoding / FlashAttention 在线归约即可合并出精确结果。

<p markdown=1 class="takeaway"><strong>Decode 分片铁律：</strong>唯一选择是张量并行变体——搬运小激活，不动大权重与大 KV。大 Batch 做到 $F/\alpha$，小 Batch 可深度扩展至 $F/(B\beta)$；分片超 $K$ 时叠加 KV 批次分片（大 Batch）或 KV 序列分片（长上下文）。</p>

---

## <span class="step-badge">06</span> 设计现代高吞吐、低延迟推理引擎

单算子优化到位后，必须通过系统级的**推理引擎（Serving Engine）**把 Prefill 与 Decode 编排到真实并发流量中，让系统精准锚定在延迟-吞吐帕累托前沿的目标工作点。

### 6.1 三代服务架构的演进

#### 第一代：静态整批预填充 + 整批解码（Static Batching）

攒齐一批请求 → 统一跑整批 Prefill → 循环整批 Decode，直到批内最长请求结束：

{% include figure.liquid path="assets/img/batched-prefill.png" class="img-fluid" caption="<b>图 8：</b>最简单的静态批处理引擎：请求攒批后交替执行整批 Prefill 与整批 Decode，直至所有请求结束。" %}

这种架构仅适合单用户端侧（`llama.cpp`）或早期原型，上线后会暴露**四大致命硬伤**：

1. **TTFT 与吞吐死锁耦合**：Prefill 与 Decode 被迫共用同一 Batch Size——Batch 大则 TTFT 暴涨，Batch 小则 Decode 吞吐崩盘。
2. **尾延迟拖累空槽浪费**：短请求提前生成 `<EOS>` 后无法释放槽位，必须干等批内最长请求跑完。
3. **Prefill 严重 Padding 浪费**：批内提示词长短不一，按最大长度补齐白白烧掉大量算力（XLA 等静态图编译器难以跳过无效 FLOPs）。
4. **分片拓扑冲突**：Prefill 与 Decode 驻留在同一切片上，被迫共用同一套并行策略（或浪费双倍显存存两份权重），两头不讨好。

#### 第二代：交错式架构（Interleaved Prefill & Decode）

让 Prefill 以 **$B=1$ 独立运行**（单请求本就足够算力受限且零 Padding 浪费），在时间轴上与高并发 Decode 交替调度：

{% include figure.liquid path="assets/img/interleaving.png" class="img-fluid" caption="<b>图 9：</b>交错式调度架构：Decode 维持大 Batch，空出槽位时立即插队执行 $B=1$ 的 Prefill 补位。" %}

交错式架构在**离线高吞吐批量生成**中表现极佳，但在**在线交互场景**存在严重的**队头阻塞（Head-of-Line Blocking）**：每当新用户 B 触发一次数百毫秒的长上下文 Prefill，整张卡的算力被占满，正在流畅输出的活跃用户 A 瞬间卡顿停顿，造成 TPOT 剧烈抖动（业界常配合 Chunked Prefill 缓解，但仍无法根除资源争抢与分片冲突）。

#### 第三代：预填充与解码分离架构（Prefill / Decode Disaggregation）

既然 Prefill（算力密集、低 TP 路数、无长驻 KV）和 Decode（带宽密集、高 TP 路数、海量长驻 KV）本质上是两种完全不同的工作负载，终极解法是把它们彻底拆分到**两组独立集群**：Prefill 节点算完 KV Cache 后通过高速网络（ICI / RDMA / InfiniBand）推送给 Decode 节点，由 Decode 节点合批持续吐字（如 JetStream、Splitwise、DistServe、Mooncake 所采用）：

{% include figure.liquid path="assets/img/disaggregation.png" class="img-fluid" caption="<b>图 10：</b>Prefill/Decode 分离式服务架构：Prefill 集群专注低 TTFT 并通过高速网络传递 KV Cache，Decode 集群专注高并发、低抖动连续解码。" %}

<div class="compare-grid">
<div markdown=1 class="compare-card">
#### 分离架构的三大核心红利

1. **大规模低抖动 SLA**：新请求到来立刻在专用 Prefill 节点执行，彻底隔离对正在解码用户的 TPOT 干扰；两类节点池可按实际输入/输出长度比**独立弹性扩缩容**。
2. **拓扑与分片极致特化**：Prefill 节点配小 TP（如 4 路）高算力机型，Decode 节点配高 TP（如 16–64 路）高 HBM 带宽机型，各取最优。
3. **释放 Prefill 显存做前缀缓存**：Prefill 节点无需常驻任何正在解码请求的 KV，海量空闲 HBM 可全部投入 Prefix Cache！
</div>
<div markdown=1 class="compare-card">
#### 唯一新代价：KV 跨节点传输

- KV Cache 需经片间/机间网络从 Prefill 传至 Decode。
- 算一笔传输账：LLaMA 3-70B（GQA $K=8$, int8）8k 上下文 KV 约 $8192 \times 160\text{ kB} \approx 1.3\text{ GB}$；在 400 Gbps RDMA（50 GB/s）或高速 DCN/ICI 上仅需 **~26 ms**，完全可被分层流水线传输（layer-wise async transfer）掩盖。
- 这也再次凸显了 **GQA + KV 量化**对系统通信的双重价值。
</div>
</div>

<p markdown=1 class="takeaway"><strong>在线服务架构铁律：</strong>对延迟敏感且高吞吐的生产服务，应采用 <strong>Prefill/Decode 分离</strong>：Prefill 以 $B=1$ 专用运行，Decode 高并发合批执行。</p>

---

### 6.2 连续批处理（Continuous Batching / Iteration-Level Scheduling）

针对静态批处理中“短请求等长请求”的空槽浪费，现代推理引擎全部采用**迭代级连续批处理（Continuous Batching）**。

**量化收益推导**：设批次大小为 $B$，批内请求的输出长度分别为 $L_1, \dots, L_B$，均值为 $\bar{L}$，最大值为 $L_{\max}$。

- **静态批处理**：必须等待所有请求完成，总消耗槽位步数为 $B \cdot L_{\max}$，有效生成 token 数为 $B \cdot \bar{L}$，槽位有效利用率仅为：

$$
\eta_{\text{static}} = \frac{\sum_{i=1}^{B} L_i}{B \cdot L_{\max}} = \frac{\bar{L}}{L_{\max}}
$$

- **连续批处理**：在**每一个 Decode 步结束后**立即检查 `<EOS>`，一旦某槽位释放，调度器（Orchestrator）立刻将排队中的新请求插入该槽位，使槽位利用率趋近 $\eta_{\text{cont}} \to 100\%$，理论有效吞吐加速比达：

$$
\text{Throughput Speedup} \approx \frac{L_{\max}}{\bar{L}}
$$

在真实对话分布中（例如 $\bar{L} = 150, L_{\max} = 1024$），连续批处理单靠消除尾部空槽即可带来 **$5\times \sim 7\times$ 的实测吞吐跃升**！

引擎实现上只需编译两个独立函数并由调度器编排：
- `prefill(tokens)`：处理变长输入，将新 KV 写入固定容量（最大批大小 × 最大上下文或总页数）的 KV 缓冲池。
- `generate(kv_buffer)`：为缓冲池中所有活跃槽位同步推进 1 个 token，流式返回并即时回收结束槽位。

{% include figure.liquid path="assets/img/continuous-batching.gif" class="img-fluid" caption="<b>图 11：</b>连续批处理（Continuous Batching）动态调度示意：一旦某条序列生成完毕，新请求立刻无缝填充空闲槽位，彻底消除长尾气泡。" %}

---

### 6.3 前缀缓存（Prefix Caching / RadixAttention）

既然 Prefill 已处于算力受限，硬件压榨空间见顶，降低成本的最强路径就是**少做重复 Prefill**。由于自回归因果掩码的严格前缀决定性，`["I", "like", "dogs"]` 与 `["I", "like", "cats"]` 在前两个 token 处的 KV Cache 逐比特完全一致——复用前缀缓存可瞬间省去 2/3 算力！

这在两类高频业务中威力惊人：
1. **多轮对话（Chatbots）**：每轮追问都在完整历史后严格追加，复用历史 KV 可跳过整段多轮上下文重算。
2. **系统提示词 / 少样本提示 / Agent 工具定义**：海量请求共享数千 token 的固定前置 prompt，一次计算、全局零成本复用。

**系统落地三大关键设计：**

- **分层存储（HBM + Host DRAM）**：除用尽 Prefill 节点空闲 HBM 外，还可利用宿主机的海量 CPU DRAM 作为二级缓存（例如一台 8×TPU v5e 宿主机拥有 128 GiB HBM 与约 **450 GiB Host DRAM**）。Host DRAM 带宽虽远不足以直接跑 Decode，但异步回加载前缀缓存仍远快于重新 Prefill。
- **亲和性路由（Affinity Routing / Prefix-Aware Routing）**：由于缓存驻留在特定副本本地，网关必须将同一会话或相同前缀的请求路由到同一实例（需在缓存命中率与集群负载均衡间做权衡）。
- **LRU 前缀树（Prefix Trie / Radix Tree）**：天然以树状结构组织共享前缀页（与 PagedAttention 物理页无缝融合），并按 LRU 策略淘汰冷前缀。

{% include figure.liquid path="assets/img/prefix-caching-trie.png" class="img-fluid" caption="<b>图 12：</b>基于 LRU 前缀树（Trie）的 KV 前缀缓存：公共前缀在树根与中间节点仅存储一份物理 KV，大幅节省显存与重复计算。来源：<a href=\"https://research.character.ai/optimizing-inference/?ref=blog.character.ai\">Character.ai 博客</a>。" %}

---

### 6.4 工业级开源参考：Google JetStream

Google 开源的 [JetStream](https://github.com/google/JetStream)（以及 [PyTorch 版本](https://github.com/google/jetstream-pytorch)）完整落地了上述架构：单个控制器编排分离部署在不同 TPU Slice 上的 Prefill 引擎与 Generate 引擎，内部由三条异步流水线程驱动：

- **[prefill 线程](https://github.com/AI-Hypercomputer/JetStream/blob/c0f83127c16d7861cacc560303a28404c6cbb24c/jetstream/core/orchestrator.py#L499)**：接收请求并执行预填充。
- **[transfer 线程](https://github.com/AI-Hypercomputer/JetStream/blob/c0f83127c16d7861cacc560303a28404c6cbb24c/jetstream/core/orchestrator.py#L592)**：异步协调将 KV Cache 从 Prefill Slice 传输至 Generate Slice。
- **[generate 线程](https://github.com/AI-Hypercomputer/JetStream/blob/c0f83127c16d7861cacc560303a28404c6cbb24c/jetstream/core/orchestrator.py#L629)**：持续执行连续批处理解码并流式输出。

任何大语言模型只需实现极简的三方法 [Engine API](https://github.com/google/JetStream/blob/445f1aa8e857d0a09d72618e365daf80723bdf4c/jetstream/engine/engine_api.py#L138) 即可接入：
1. `prefill`：输入 token 序列 $\to$ 输出单条 KV Cache。
2. `insert`：将新 KV Cache 写入生成引擎批次缓冲区的空闲槽位。
3. `generate`：推进整批活跃 KV Cache 生成一步，并追加单步新 KV。

---

## <span class="step-badge">07</span> 实战练习题（Worked Problems）

以下 7 道经典工程计算题均基于一个改进版 LLaMA 架构（采用 SwiGLU 与 4:1 GQA），请先独立演算再展开对答案：

| 超参数 | $L$ | $D$ | $F$ | $N$ | $K$ | $H$ | $V$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **数值** | 64 | 4,096 | 16,384 | 32 | 8 | 256 | 32,128 |

**问题 1：** 该模型总参数量是多少？在 int8 精度下，每 token 的 KV 缓存占多少字节？（假设输入与输出词嵌入矩阵共享权重。）

{% details 点击查看解答。 %}

**第一步：逐模块计算参数量**

- **SwiGLU MLP 参数**（gate / up / down 三矩阵）：$L \cdot 3DF = 64 \times 3 \times 4096 \times 16384 = 12.885 \times 10^9$
- **注意力参数**（$W_Q, W_O$ 各 $D \cdot NH$，$W_K, W_V$ 各 $D \cdot KH$）：$L \cdot 2DH(N + K) = 64 \times 2 \times 4096 \times 256 \times (32 + 8) = 5.369 \times 10^9$
- **词表嵌入参数**（输入输出共享，仅计 1 份）：$D \cdot V = 4096 \times 32128 = 0.132 \times 10^9$

合并总公式并代入：

$$
P = L D \left[3F + 2H(N + K)\right] + DV = 64 \times 4096 \times (49152 + 20480) + 4096 \times 32128 \approx \mathbf{18.4 \times 10^9\text{（18.4B）}}
$$

**第二步：计算 int8（$b_{\text{kv}} = 1$）下每 token 的 KV 缓存大小**

$$
\text{KV / token} = 2 \cdot b_{\text{kv}} \cdot L \cdot K \cdot H = 2 \times 1 \times 64 \times 8 \times 256 = 262{,}144\text{ Bytes} \approx \mathbf{262\text{ kB / token}}
$$

{% enddetails %}

---

**问题 2：** 在一块 **TPU v5e 4×4 切片**（16 颗芯片，每颗 16 GB HBM）上以全 int8 部署该模型，假设 KV Cache 可完美分片且支持 **128k** 上下文，最多能容纳多大 Batch？如果把 KV 头数降为 $K=1$（MQA）呢？

{% details 点击查看解答。 %}

**第一步：计算总 HBM 与单条 128k 序列 KV 占用**

- 切片总 HBM 容量：$16 \times 16\text{ GB} = 256\text{ GB}$。
- 扣除 int8 模型权重（18.4 GB）后的可用 KV 显存：$256 - 18.4 = 237.6\text{ GB}$。
- 单条 128k 序列 KV 体积：$262\text{ kB} \times 128 \times 10^3 \approx 33.54\text{ GB}$。

**第二步：求最大批次大小**

$$
B_{\max}(K=8) = \left\lfloor \frac{256\text{ GB} - 18.4\text{ GB}}{33.54\text{ GB}} \right\rfloor = \left\lfloor 7.08 \right\rfloor = \mathbf{7}
$$

若将 $K$ 从 8 降至 1（MQA），单条 KV 体积缩小 8 倍至 $4.19\text{ GB}$，最大批次同步放大 8 倍：

$$
B_{\max}(K=1) = \left\lfloor \frac{237.6}{4.19} \right\rfloor \approx \mathbf{56}
$$

{% enddetails %}

---

**问题 3：** 若上述 18.4B int8 参数均匀分片在 TPU v5e 4×4 切片上，将全量参数从 HBM 读入 MXU 的理论最短耗时是多少？（即 Decode 单步延迟的权重下界。）

{% details 点击查看解答。 %}

16 颗 TPU v5e 的聚合 HBM 带宽为 $16 \times 8.2 \times 10^{11} = 1.312 \times 10^{13}\text{ Bytes/s}$。全量加载 $18.4 \times 10^9\text{ Bytes}$ 参数耗时为：

$$
T_{\text{weight}} = \frac{18.4 \times 10^9}{16 \times 8.2 \times 10^{11}} \approx \mathbf{1.40\text{ ms}}
$$

{% enddetails %}

---

**问题 4：** 假设要在 TPU v5e 4×4 切片上用 **int8 FLOPs + int8 参数/激活（W8A8）** 部署该模型，Prefill 与 Decode 应如何设计分片方案？并估算你的方案下 Decode 单步延迟。

> **思考拆解提示**：① 4×4 TPU v5e 为 2D Torus，拥有 $X=4, Y=4$ 两条独立 ICI 环轴（单向 $45\text{ GB/s/轴}$）；② 检验 int8 下张量并行的 FLOPs-ICI 拐点与小 Batch 下的 $Y_{\max} = F/(B\beta)$；③ 因为总芯片数 $16 > K=8$，Decode 需对 KV Cache 实行 **8 路头分片 + 2 路批次分片**（或长上下文下 2 路序列分片），并别忘了叠加 64 层的 ICI 通信与 KV 读取耗时！

---

**问题 5（MoE 混合专家推理建模）：** 将上述稠密模型改造为 MoE：每层 FFW 复制为 $E=16$ 个专家，每个 token 路由至其中 $k=2$ 个专家并加权求和。求：
1. 总参数量与激活参数量（单 token 实际调用的参数量）？
2. 在 TPU v5e（bf16）上达到计算受限所需的临界批次大小？
3. 每 token 的 KV 缓存大小？
4. 处理 $T$ 个 token 一次前向传播的 FLOPs？

{% details 点击查看解答。 %}

**(1) 总参数量 vs 激活参数量**

- **总参数量**：每层 FFW 膨胀 $E=16$ 倍（$3EDF$），注意力与词表不变：

$$
P_{\text{total}} = 64 \times 4096 \times \left[3 \times 16 \times 16384 + 2 \times 256 \times (32 + 8)\right] + 4096 \times 32128 \approx \mathbf{212 \times 10^9\text{（212B，约增 12×）}}
$$

- **激活参数量**：每 token 仅激活 $k=2$ 个专家：

$$
P_{\text{active}} = 64 \times 4096 \times \left[3 \times 2 \times 16384 + 2 \times 256 \times (32 + 8)\right] + 4096 \times 32128 \approx \mathbf{31.2 \times 10^9\text{（31.2B，增幅不到 2×）}}
$$

**(2) HBM 屋顶线临界批次大小**

在每一步解码中（假设负载均衡，所有 $E$ 个专家均至少被命中 1 次），仍需从 HBM 加载全部 $E$ 份专家权重，但每个 token 仅贡献 $k$ 份专家的 FLOPs。因此每个权重字节分摊到的计算量缩小了 $E/k$ 倍，临界批次放大 $E/k$ 倍：

$$
B_{\text{crit}}^{\text{MoE}} \approx B_{\text{crit}}^{\text{dense}} \cdot \frac{E}{k} = 240 \times \frac{16}{2} = \mathbf{1{,}920\text{ tokens}}
$$

*(这也是 MoE 模型在在线推理中比稠密模型难吃满算力得多的根本数学原因！)*

**(3) 每 token KV 缓存大小**

MoE 仅修改 FFW，未触动注意力结构，因此 KV 缓存**完全不变**（int8 下仍为 **262 kB / token**）。

**(4) 前向 FLOPs**

由激活参数量决定：

$$
\text{FLOPs}(T) \approx 2 \cdot P_{\text{active}} \cdot T = 2 \times 31.2 \times 10^9 \cdot T = \mathbf{62.4 \times 10^9 \cdot T}
$$

{% enddetails %}

---

**问题 6（MoE 专家分片）：** 对上述 MoE 执行专家并行（Expert Sharding），第一层 FFW 权重 `[E, D, F]` 切分为 `[E_Z, D_X, F_Y]`（`X` 仅用于训练期 FSDP）。在 TPU v5e 上推理时：
1. 在 $Y=8, Z=16$ 的 TPU v5e 8×16 切片（128 卡）上，HBM 权重加载时间是多少？每卡还剩多少空闲 HBM？（分别按 int8 与 bf16 思考。）
2. 能够装下这个 212B MoE 模型的最小 TPU v5e 切片规模是多大？

> **核对提示**：128 卡 TPU v5e 总 HBM = $2048\text{ GB}$、聚合带宽 = $104.96\text{ TB/s}$；在 int8 下 212B 权重每卡仅占 $212 / 128 \approx 1.66\text{ GB}$（剩余 ~14.34 GB/卡），HBM 权重读取仅需 **~2.0 ms**；最小能装下 212 GB（int8）的标准 2D 切片为 **16 卡（4×4, 256 GB）**（bf16 424 GB 则需 **32 卡 4×8, 512 GB**）。

---

**问题 7 [2D 权重驻留分片]：** 推导 [ESTI 论文](https://arxiv.org/pdf/2211.05102) 提出的**二维权重驻留分片（2D Weight-Stationary Sharding）**（详见附录 B）的 $T_{\text{math}}$ 与 $T_{\text{comms}}$，并证明它在什么芯片规模下严格优于沿 3 轴展开的 1D Megatron 模型并行？

核心思路：同时沿 $D$ 轴（跨 $X$ 卡）和 $F$ 轴（跨 $YZ$ 卡）把权重矩阵切成近似正方形，使通信量随芯片总数 $N$ 按 $1/\sqrt{N}$ 持续下降：

<div markdown=1 class="algorithm">

1. In[B, D<sub>X</sub>] = **AllGather**<sub>YZ</sub>(In[B, D<sub>XYZ</sub>])
2. Tmp[B, F<sub>YZ</sub>] {U<sub>X</sub>} = In[B, D<sub>X</sub>] \*<sub>D</sub> W<sub>in</sub>[D<sub>X</sub>, F<sub>YZ</sub>]
3. Tmp[B, F<sub>YZ</sub>] = **AllReduce**<sub>X</sub>(Tmp[B, F<sub>YZ</sub>] {U<sub>X</sub>})
4. Out[B, D<sub>X</sub>] {U<sub>YZ</sub>} = Tmp[B, F<sub>YZ</sub>] \*<sub>F</sub> W<sub>out</sub>[F<sub>YZ</sub>, D<sub>X</sub>]
5. Out[B, D<sub>XYZ</sub>] = **ReduceScatter**<sub>YZ</sub>(Out[B, D<sub>X</sub>] {U<sub>YZ</sub>})

</div>

{% details 点击查看解答！ %}

**第一步：写出 $T_{\text{math}}$ 与 $T_{\text{2D comms}}$**

总芯片数 $N = X \cdot Y \cdot Z$，所有计算依然完全均匀分片，因此：

$$
T_{\text{math}} = \frac{4BDF}{N \cdot C}
$$

逐行核算 3 次集合通信的字节数与有效双向环带宽（设激活为 bf16，2 B/elem；沿 $YZ$ 双轴通信拥有 $2 \times 2 W_{\text{ici}}$ 带宽，沿 $X$ 单轴为 $2 W_{\text{ici}}$ 带宽，AllReduce 代价为 AllGather 的 2 倍）：

1. 第 1 步 `AllGather_{YZ}`：汇聚张量 `In[B, D_X]`，大小 $\frac{2BD}{X}$ 字节，走 $YZ$ 两轴（$2 \times$ 带宽）：$\frac{2BD / X}{2 \cdot W_{\text{ici}}} = \frac{BD}{X \cdot W_{\text{ici}}}$（注：按原书单向基准记作 $\frac{2BD}{2X \cdot W_{\text{ici}}}$）。
2. 第 3 步 `AllReduce_{X}`：归约张量 `Tmp[B, F_{YZ}]`，大小 $\frac{2BF}{YZ}$ 字节，AllReduce 系数 $2\times$，走 $X$ 单轴：$\frac{4BF}{YZ \cdot W_{\text{ici}}}$。
3. 第 5 步 `ReduceScatter_{YZ}`：规约散播 `Out[B, D_X]`，对称于第 1 步：$\frac{2BD}{2X \cdot W_{\text{ici}}}$。

三项相加得总通信时间：

$$
T_{\text{2D comms}} = \frac{2BD}{2X \cdot W_{\text{ici}}} + \frac{4BF}{YZ \cdot W_{\text{ici}}} + \frac{2BD}{2X \cdot W_{\text{ici}}} = \frac{2BD}{X \cdot W_{\text{ici}}} + \frac{4BF}{YZ \cdot W_{\text{ici}}}
$$

**第二步：完整微积分 / 均值不等式求解最优切分 $(X^*, (YZ)^*)$**

设 $u = X$，则 $YZ = N / u$；记 $r = F / D$（例如 LLaMA-2 取 $r = 4$）。代入上式：

$$
T_{\text{2D comms}}(u) = \frac{2BD}{W_{\text{ici}}} \left( \frac{1}{u} + \frac{2r \cdot u}{N} \right)
$$

对 $u$ 求导并令导数为零（等价于用均值不等式使两项相等）：

$$
\frac{d}{du}\left( \frac{1}{u} + \frac{2r \cdot u}{N} \right) = -\frac{1}{u^2} + \frac{2r}{N} = 0 \implies u^* = X = \sqrt{\frac{N}{2r}}, \qquad (YZ)^* = \frac{N}{u^*} = \sqrt{2rN}
$$

将 $X, YZ$ 回代，得到最小通信耗时：

$$
T_{\text{2D comms}}^* = \frac{2BD}{W_{\text{ici}}} \cdot 2\sqrt{\frac{2r}{N}} = \frac{\sqrt{32 r}\, BD}{\sqrt{N} \cdot W_{\text{ici}}}
$$

当 $r = F/D = 4$ 时，$X = \sqrt{N/8}$，$YZ = \sqrt{8N}$，最小通信耗时为：

$$
T_{\text{2D comms}}^* = \frac{\sqrt{128}\, BD}{\sqrt{N} \cdot W_{\text{ici}}} \approx \frac{11.31\, BD}{\sqrt{N} \cdot W_{\text{ici}}}
$$

**第三步：与 3 轴 1D Megatron 模型并行对比**

常规 1D 模型并行跨 3 条轴做 AllGather + ReduceScatter，通信耗时恒定为 $T_{\text{1D comms}} = \frac{4BD}{3 \cdot W_{\text{ici}}}$（不随 $N$ 衰减）。求解 2D 分片严格更优的条件：

$$
\frac{4BD}{3 \cdot W_{\text{ici}}} > \frac{\sqrt{32 (F/D)}\, BD}{\sqrt{N} \cdot W_{\text{ici}}} \iff \sqrt{N} > \frac{3}{4}\sqrt{32 \cdot \frac{F}{D}} \iff N > 32 \cdot \left(\frac{F}{D}\right) \cdot \left(\frac{3}{4}\right)^2
$$

代入 $F/D = 4$：

$$
N > 128 \times \frac{9}{16} = \mathbf{72\text{ 颗芯片}}
$$

**核心洞察**：常规 1D 张量并行在 ~20 路左右即撞上常数通信墙；而 2D 权重驻留分片即使落入通信受限区，**总通信耗时仍以 $1/\sqrt{N}$ 随芯片总数持续衰减**！只要超过 72 卡，继续堆卡就能持续换取更低的 Decode 延迟。

{% enddetails %}

---

## <span class="step-badge">08</span> 附录 A–D：实测验证、高维分片、延迟墙与投机采样

### 附录 A：“批次大小 > 240”法则在现实中有多准？

前文推导的 $B_{\text{crit}} = 240$ 忽略了一项硬件细节：当 TPU 处于跨卡通信等未打满 HBM 带宽的窗口期时，它可以提前**预取（prefetch）**下一层权重。但整体趋势有多贴近理论？

在[原书 Colab 实测](https://colab.sandbox.google.com/drive/1_6krERgtolH7hbUIo7ewAMLlbA4fqEF8?usp=sharing)中，作者对一个单层 Transformer（$d_{\text{model}} = 8192, d_{\text{ff}} = 32768$，每层 2 次矩阵乘，约 600M 参数并做 4 路分片，理论最小延迟 $\approx 365\,\mu\text{s}$）扫描不同 Batch Size，得到如下实测曲线：

{% include figure.liquid path="assets/img/batch-scaling-latency.png" class="img-fluid img-small" caption="<b>图 13：</b>实测单层耗时（µs）随 Batch Size 变化曲线。在 $B \approx 240$ 之前，耗时处于近乎平坦的带宽受限平台；越过 240 后转为标准的线性增长（计算受限）。" %}

{% include figure.liquid path="assets/img/batch-scaling-throughput.png" class="img-fluid img-small" caption="<b>图 14：</b>实测吞吐量（tokens/µs）曲线：清晰印证了吞吐一路线性攀升至每个数据并行分片约 $B = 240$ 处才彻底饱和。" %}

---

### 附录 B：二维权重驻留分片（2D Weight Stationary Sharding）

在 TPU 的 2D/3D Torus 网格上，当芯片总数非常大时，标准 1D Megatron 仅沿隐藏维 $F$ 切分，会导致单个分片内的 $F/N$ 远小于 $E$（即 $d_{\text{model}}$），权重块变成极度扁长条，激活通信变得极不经济。[ESTI 论文](https://arxiv.org/pdf/2211.05102) 提出的**二维权重驻留分片**同时切分 $F$ 维和归约维 $E$，让每张卡持有的权重子块保持接近正方形：

{% include figure.liquid path="assets/img/2d-weight-stationary.png" class="img-fluid img-small" caption="<b>图 15：</b>1D 权重驻留（纯 Megatron，仅切 $F$ 维）与 2D 权重驻留（同时切 $F$ 维与 $E$ 维，第一层前沿 $yz$ 做 AllGather、层间沿 $x$ 做 ReduceScatter/AllReduce）的结构对比。" %}

1. **一维权重驻留（1D Megatron）**：激活经 AllGather 后完全复制，权重仅沿 $F$ 切分。
2. **二维权重驻留（2D Weight Stationary）**：权重沿 $F$（$yz$ 轴）与 $E$（$x$ 轴）二维分片，激活沿 $E$ 切分。第一层前先沿 $yz$ 轴 AllGather，层内再沿 $x$ 轴做归约，将大通信拆为两条正交短通信（具体数学收益见问题 7）。
3. **推广至注意力层**：传统 Megatron 沿 $n_{\text{heads}}$ 切分存在硬上限，将 2D 分片思想迁移到注意力层（同步切分 $n_{\text{heads}}$ 与 $d_{\text{model}}$），即可突破头数上限继续横向扩展。

---

### 附录 C：延迟受限的通信（Latency-Bound Communications）

回顾[第 3 部分](../sharding/)，在 $|X|$ 颗芯片的 1D 双向环上（单向链路带宽 $W_{\text{ICI}}$，单跳物理延迟 $T_{\min}$），对总大小为 $B_{\text{bytes}}$ 的张量执行一次 AllGather 的总耗时为：

$$
T_{\text{total}} = \max\left(\frac{T_{\min} \cdot |X|}{2}, \frac{B_{\text{bytes}}}{W_{\text{ICI}}}\right)
$$

当张量很大时，系统落在右侧的**带宽受限区**，加卡时数据量与总带宽同步增长，墙钟时间几乎恒定：

{% include figure.liquid path="assets/img/all-gather.gif" class="img-fluid" caption="<b>图 16：</b>1D 环上的 AllGather 执行过程。当每跳载荷足够大时耗时由带宽主导；但小批次推理中载荷极小，总耗时退化为逐跳累加的物理延迟。" %}

**逐步推导小批次推理何时撞上“通信延迟墙”：**

在 TPU 上，相邻芯片单跳固定延迟约为 $T_{\min} \approx 1\,\mu\text{s}$，单向 ICI 带宽 $W_{\text{ICI}} = 4.5 \times 10^{10}\text{ Bytes/s}$。在一个 $Y$ 路环上，每跳实际传输的分片大小为 $\text{total\_bytes} / Y$。当每跳带宽传输时间小于 $1\,\mu\text{s}$ 时，通信立刻落入**延迟受限区间**：

$$
\frac{\text{total\_bytes} / Y}{W_{\text{ICI}}} < 1\,\mu\text{s} \iff \frac{\text{total\_bytes}}{Y} < 4.5 \times 10^{10} \times 10^{-6} = \mathbf{45\text{ kB / 分片}}
$$

- 对于 **8 路 Megatron 分片**（$Y=8$）：触发门槛为 $\text{total\_bytes} < 8 \times 45\text{ kB} = \mathbf{360\text{ kB}}$。
- 这在真实解码中极易触发！例如 $B=16, D=8192$、int8 激活的张量总大小仅为 $16 \times 8192 = \mathbf{131\text{ kB}} < 360\text{ kB}$，早已深陷延迟受限区！
- 一般地，对 int8 激活（$\text{total\_bytes} = BD$），沿 $Y$ 轴分片触发延迟墙的条件为：

$$
\frac{BD}{Y} < 45{,}000 \iff Y > \frac{BD}{45{,}000}
$$

<p markdown=1 class="takeaway"><strong>核心要点：</strong>当每分片载荷低于 $W_{\text{ICI}} \cdot T_{\min}$（TPU 上约 45 kB）——即 int8 模型并行路数 $Y > BD / 45{,}000$ 时，集合通信进入延迟受限区。这与计算屋顶线完全同构：本质都是在为过小的操作支付不可摊薄的固定硬件开销。</p>

---

### 附录 D：投机采样（Speculative Sampling / Decoding）

在低 Batch 强延迟敏感场景下，突破单个 token 串行壁垒的终极武器是**投机采样（Speculative Sampling）**<d-cite key="spec1"></d-cite><d-cite key="spec2"></d-cite>。标准自回归每次前向只能吐出 1 个 token，却白白空转了绝大部分 MXU/Tensor Core 算力：

{% include figure.liquid path="assets/img/spec-sampling1.png" class="img-fluid" caption="<b>图 17：</b>标准自回归采样：每生成 1 个 token 必须经历一次完整的大模型 HBM 权重加载，延迟受限于串行依赖。" %}

投机采样反其道而行之：**“小模型连猜 $\gamma$ 步 + 大模型一次并行验真”**。以贪心解码（greedy decoding）为例：

{% include figure.liquid path="assets/img/spec-sampling2.png" class="img-fluid" caption="<b>图 18：</b>投机采样流程：廉价草稿模型快速串行生成 $K$（或 $\gamma$）个候选 token，目标大模型通过<strong>单次并行前向传播</strong>同时验证全部候选位置。" %}

1. **快速起草（Draft）**：用极小模型（或 n-gram、语料检索、主模型外挂草稿头）连续预测 $\gamma$ 个候选 token。
2. **并行验真（Verify）**：将这 $\gamma$ 个草稿 token 拼成一个长度 $\gamma+1$ 的小批次，送入目标大模型执行**单次前向传播**，一次性产出全部位置的真实 logits。
3. **最长正确前缀接受**：逐位核对，保留最长连续匹配前缀，在首个出错处替换为大模型的正确 token；若 $\gamma$ 个全中，还能直接从末尾 logit **免费多白嫖 1 个奖励 token**！

**为什么能“既加速、又严格无损”？完整数学推导如下：**

<div markdown=1 class="formula-card">
<p class="box-label">核心推导 · 投机采样期望加速比与无损分布证明</p>

**① 期望单轮产出 token 数与墙钟加速比**

设每个草稿 token 的平均接受率为 $\alpha \in (0, 1)$，单轮起草 $\gamma$ 步，草稿单步延迟与目标单步延迟之比为 $c = T_{\text{draft}} / T_{\text{target}}$。
- 接受恰好 $j$ 个草稿（$0 \le j < \gamma$）的概率为 $\alpha^j(1-\alpha)$，加上修正位共得 $j+1$ 个 token；全部接受概率为 $\alpha^\gamma$，加上奖励位共得 $\gamma+1$ 个 token。
- 利用等比数列求和，单轮期望产出 token 数为：

$$
\mathbb{E}[\text{tokens}] = \sum_{j=0}^{\gamma-1} (j+1)\alpha^j(1-\alpha) + (\gamma+1)\alpha^\gamma = \sum_{j=0}^{\gamma} \alpha^j = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}
$$

- 因为 Decode 处于带宽受限区（$B \cdot (\gamma+1) \le B_{\text{crit}}$），大模型一次并行验证 $\gamma+1$ 个 token 的耗时与单步几乎相同：$T_{\text{verify}}(\gamma+1) \approx T_{\text{target}}$。单轮总耗时 $\approx (\gamma c + 1) T_{\text{target}}$，因此**期望端到端加速比**为：

$$
\text{Expected Speedup} = \frac{\mathbb{E}[\text{tokens}] \cdot T_{\text{target}}}{\gamma T_{\text{draft}} + T_{\text{verify}}(\gamma+1)} \approx \frac{1 - \alpha^{\gamma+1}}{(1 - \alpha)(\gamma c + 1)}
$$

*算一笔实账*：取 $\alpha = 0.8, \gamma = 4, c = 0.05 \implies \mathbb{E}[\text{tokens}] = (1 - 0.8^5)/0.2 = 3.36$，单轮耗时 $1.2\,T_{\text{target}}$，实得 **$2.8\times$ 延迟加速**！且在长上下文下，多个生成步共享了一次庞大的 KV Cache 读取，**甚至能同步提升系统吞吐量**！

**② 非贪心（随机）采样下的严格无损证明**

设目标模型概率分布为 $p(x)$，草稿模型分布为 $q(x)$。受 Metropolis-Hastings 启发，采出草稿 $x \sim q$ 后，以概率 $\min\!\left(1, \frac{p(x)}{q(x)}\right)$ 接受；若拒绝，则从归一化残差分布 $p'(x) = \frac{\max(0, p(x) - q(x))}{\sum_y \max(0, p(y) - q(y))}$ 重采样。

注意到拒绝总概率恰好等于残差归一化常数：

$$
P(\text{reject}) = 1 - \sum_y q(y)\min\!\left(1, \frac{p(y)}{q(y)}\right) = 1 - \sum_y \min(p(y), q(y)) = \sum_y \max(0, p(y) - q(y))
$$

因此任意 token $x$ 的最终边际输出概率为：

$$
P(\text{output } x) = q(x)\min\!\left(1, \frac{p(x)}{q(x)}\right) + P(\text{reject}) \cdot \frac{\max(0, p(x) - q(x))}{P(\text{reject})} = \min(q(x), p(x)) + \max(0, p(x) - q(x)) = \mathbf{p(x)}
$$

输出分布与直接调用大模型**数学上 100% 严格等价**（参见同步独立发表的两篇开创论文：[Leviathan et al.](https://arxiv.org/abs/2211.17192) 与 [Chen et al.](https://arxiv.org/abs/2302.01318)）！
</div>

#### 从独立小模型到现代“内嵌草稿头”架构

传统做法需维护同族小模型（如 LLaMA-2 2B 配合 70B），不仅经常缺货、需独立管理两套 KV Cache，还易因分布偏差拉低接受率 $\alpha$。现代生产系统普遍转向**自起草（Self-Drafting）**架构：

- **Medusa**<d-cite key="medusa"></d-cite>：在主模型末层隐藏状态上并联外挂多个轻量预测头，一次性并行预测未来 $k$ 步候选并用树注意力（Tree Attention）一次验真。
- **EAGLE**<d-cite key="eagle"></d-cite>：直接以主模型倒数第二层连续隐状态 + 偏移 token 嵌入作为输入，用极轻量的单层自回归头在特征空间连推多步，特征信息远比离散 token 丰富，大幅推高接受率 $\alpha$。
- **DeepSeek-V3 MTP（Multi-Token Prediction）**<d-cite key="DeepSeek3"></d-cite>：在预训练阶段即原生训练多 token 预测模块，既提升了表征质量，推理时又可直接作为零适配成本的高精度内置草稿器！

{% include figure.liquid path="assets/img/spec-sampling3.png" class="img-fluid" caption="<b>图 19：</b>Chinchilla 70B 搭配 4B 草稿模型时的实测延迟与接受率。自然语言摘要（XSum）最优前瞻步数约 3–4 步；高确定性的代码生成（HumanEval）接受率极高，可从更激进的投机步数中获得巨额加速。" %}

<p markdown=1 class="takeaway"><strong>黄金法则：</strong>投机采样通过将 Decode 步里“闲置的 FLOPs”转化为并行验真算力，成为压低单 token 延迟的强力杠杆；在受限于小 Batch 或长上下文 KV 带宽的场景下，甚至能实现<strong>延迟与吞吐双赢</strong>。</p>

<h3 class="next-section">第 7 部分到此结束！准备好把这些公式全部套用到真实模型上了吗？前往 <a href="../applied-inference/">第 8 部分：在 TPU 上实战部署 LLaMA 3-70B →</a></h3>
