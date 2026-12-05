---
title: "如何理解 TPU（How to Think About TPUs）"
---

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">① 单芯片 = 矩阵乘法超级工厂</div>
    <p>核心是 <strong>TensorCore</strong>（MXU 脉动阵列 + VPU 向量单元 + VMEM 片上极速 SRAM）与紧贴其侧的大容量 <strong>HBM</strong>，靠流水线重叠持续喂饱算力。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">② 四级带宽金字塔</div>
    <p><strong>VMEM ≫ HBM ≫ ICI ≫ PCIe &gt; DCN</strong>。系统优化的第一法则，是让高频数据尽量停留在更靠近 MXU 的高速层级中。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">③ 2D/3D Torus 芯片直连网</div>
    <p>芯片间靠 <strong>ICI</strong> 直连 4 或 6 个邻居，配合可重构光开关 <strong>OCS</strong> 拼出万卡级 Superpod——省去昂贵交换机，按常数端口优雅扩展。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">④ 硬件铁律与 Roofline 估算</div>
    <p>矩阵维度须对齐 <strong>128/256</strong> 防 Padding 浪费；低精度算力翻倍；掌握全代际规格表后，30 秒即可心算集群瓶颈与延迟下界。</p>
  </div>
</div>

<p class="announce">正在学习 GPU 集群？强烈推荐搭配阅读专门解析 NVIDIA GPU 与 NVLink 的<a href="../gpus">第 12 节</a>！</p>

## <span class="step-badge">01</span> 单颗 TPU 芯片长什么样？

剥开所有复杂的工程细节，**一颗 TPU 本质上就是一台专为矩阵乘法打造的超级计算核心（TensorCore），旁边紧贴着一座大容量高速显存仓库（HBM，High-Bandwidth Memory）**<d-cite key="tpu_paper"></d-cite>。

{% include figure.liquid path="assets/img/tpu-chip.png" class="img-fluid" caption="<b>图：</b>TPU 芯片的核心组成。左侧灰色区域为 TensorCore，内部包含矩阵乘法单元（MXU）、向量处理单元（VPU）和片上向量内存（VMEM）；右侧则是大容量高带宽显存（HBM）。" %}

先动手点一点下面的芯片解剖图，把五大核心模块的分工刻进脑海里：

<div class="interactive-widget" data-widget="tpu-internals"></div>

### TensorCore 内部三大件 + HBM

* **MXU（Matrix Multiply Unit，矩阵乘法单元）——算力心脏**：依托二维**脉动阵列（Systolic Array）**（详见<a href="#appendix-b-how-does-a-systolic-array-work">附录 B</a>），在最新一代 [TPU7x](https://cloud.google.com/tpu/docs/tpu7x#system_architecture) 上，单个 MXU 每 `4` 个时钟周期就能完成一次 `bf16[8,256] @ bf16[256,256] -> f32[8,256]` 矩阵乘法。
  * 在 `2.2 GHz` 主频下，单个 MXU 提供约 `5.8e14` bf16 FLOPs/s 算力。每颗 TPU7x 芯片有 **2 个 TensorCore**，每个核心含 **2 个 MXU**，单芯片 bf16 总算力高达 **`2.3e15` FLOPs/s**（单核 `1.15e15` FLOPs/s）。
  * 切换低精度算力直接翻倍：单颗 TPU7x 可执行高达 **`4.6e15` fp8 OPs/s**。
* **VPU（Vector Processing Unit，向量处理单元）——通用数学工兵**：负责 ReLU 等激活函数、逐元素加减乘除以及求和/取最大值等归约（Reduction）操作（详见<a href="#appendix-a-more-on-tpu-internals">附录 A</a>）。
* **VMEM（Vector Memory，向量内存）——紧贴算力的片上暂存器**：位于 TensorCore 内部的超高速 SRAM Scratchpad。它类似 CPU 的 L1/L2 缓存，但容量更大且**由编译器/程序员显式控制**。在 TPU7x 上每芯片有 `128 MiB` VMEM（对比 `192 GiB` HBM）。**HBM 中的任何数据都必须先搬进 VMEM，TensorCore 才能计算。**
* **HBM（High-Bandwidth Memory，高带宽显存）——主数据仓库**：容量在几十到数百 GiB 量级（TPU7x 为 [192 GiB](https://cloud.google.com/tpu/docs/tpu7x#system_architecture)）。计算时张量从 HBM 流式读入 VMEM 再送进 MXU，结果反向写回。HBM ↔ VMEM 带宽（TPU7x 约 `7 TB/s`）直接决定了**显存受限（Memory-Bound）**算子的速度上限。
* *（图中右侧的 SMEM 与标量单元 Scalar Unit 负责取指与控制流，我们留在<a href="#appendix-a-more-on-tpu-internals">附录 A</a> 拆解。）*

<div markdown=1 class="intuition-box">
<header class="box-label">核心直觉 · 为什么 TPU 算矩阵乘法快到离谱？</header>

因为矩阵乘法是极少数能用 **$O(n^2)$ 字节的数据搬运**，换取 **$O(n^3)$ 次计算量** 的神仙算子<d-footnote>正是 $O(n^3)$ 算力与 $O(n^2)$ 访存的悬殊比例，让 TPU 脉动阵列极易冲进算力受限（Compute-Bound）区，而不必像通用标量处理器那样被内存带宽死死卡住脖子。</d-footnote>！把 9216 颗 TPU7x 芯片拼成一个完整 Superpod，bf16 总算力高达 **21 exaFLOPs/s**——这已是地球上最强大的超级计算机量级，而 Google 拥有许多个这样的 Pod。
</div>

### 流水线重叠（Pipelining）：永不让 MXU 空转

TPU 上的一切操作都是**深度流水线化（Pipelined）且相互重叠（Overlapped）**的。执行矩阵乘法 $X \cdot A \to Y$ 时，硬件不会傻等整个大矩阵搬完再算，而是把 $X$ 和 $A$ 切成小块：

1. DMA 把下一块数据从 **HBM → VMEM** 持续流式搬运；
2. 同时，**MXU** 正在把当前已在 VMEM 中的 `8×256` 激活块与 `256×256` 权重块相乘；
3. 同时，算完的结果块正从 **VMEM → HBM** 写回。

下图直观展示了这一流水线在逐元素乘法（Elementwise Product）上的流动过程：

{% include figure.liquid path="assets/img/pointwise-product.gif" caption="<b>图：</b>TPU 从 HBM 流式加载数据并执行逐元素乘法的流水线动画。数据按块（Chunk）连续涌入 VMEM → 向量寄存器（VREG）→ VPU，算完一块立刻回写，无需等待整个张量处理完毕。" %}

矩阵乘法的过程完全一致，只是计算站点换成了 MXU，且同一个权重块会被反复复用于多个激活块。一旦 HBM → VMEM 的供货速度赶不上 MXU/VPU 的消耗速度，计算单元就会“断粮停工”，系统落入**带宽受限（Bandwidth-Bound）**区。

<p markdown=1 class="takeaway"><strong>黄金法则：</strong>把 TPU 想象成一台极简高速流水线——数据从 HBM 搬进 VMEM，再送进脉动阵列（单 MXU 每秒可执行约 290 万亿次乘加，即 $5.8 \times 10^{14}$ FLOPs/s）。决定算法能否跑满硬件的，归根结底是 <strong>HBM ↔ VMEM</strong> 与 <strong>VMEM ↔ MXU</strong> 这两级带宽。</p>

### VMEM 带来的“算术强度红利”

虽然 VMEM 容量极小，但它的带宽高得吓人——**在 TPU7x 上，VMEM 带宽约为 HBM 带宽的 7 倍**（较早世代甚至超过 20 倍）。结合[第 1 节](../roofline)的屋顶线理论：

<div markdown=1 class="formula-card">
<header class="box-label">核心推论 · 驻留 VMEM 如何拯救小 Batch 算子</header>

如果一个算子能把输入/权重直接塞进 VMEM 读写，它的临界算术强度（拐点）会直接降低约 **7 倍**（对应 VMEM / HBM 带宽倍数）。这意味着：
* 矩阵乘法在**小得多的 Batch Size** 下就能进入算力受限（Compute-Bound）区；
* 原本算术强度很低的算子也能高效运行，唯一挑战就是 VMEM 太小，装不下大张量<d-footnote>工程上常用 <strong>VMEM 预取（Prefetching）</strong> 技巧：例如在 Transformer 执行 Attention 时，提前把接下来的 FFN 权重悄悄加载进 VMEM。只要分片后权重够小，就能把原本受限于显存带宽的权重读取开销完全藏在计算背后。</d-footnote>。
</div>

{% include figure.liquid path="assets/img/tpu-bandwidth.png" class="img-fluid" caption="<b>图：</b>TPU 芯片内部带宽层级示意。数据越靠近 MXU（如 VMEM），带宽越充沛但容量越小；越远离核心（HBM、PCIe），容量越大但带宽断崖式下跌。" %}

### 单芯片多核（MegaCore）与托盘 / CPU 主机（PCIe）

理解了单核，再往上放大一级看**芯片与服务器主机**的封装关系：

<div class="compare-grid">
<div markdown=1 class="compare-card">
#### 单芯片有几个 TensorCore？
* **MegaCore 时代（v4 / v5p / v6 逻辑双核）**：两颗 TensorCore 共享同一块 HBM，软件视角合并为**一颗算力翻倍的超大逻辑核心**。
* **TPU7x**：取消 MegaCore 合并，改为在两个独立核心间架设高带宽直连链路。
* **TPU v3 及更早**：双核各自拥有独立显存，视为两颗独立加速器。
* **推理专用芯片（v5e / v6e）**：每颗芯片仅配 **1 个 TensorCore**，极致性价比。
</div>
<div markdown=1 class="compare-card">
#### 芯片如何挂载到 CPU 主机？
* 芯片通常以 **4 颗为一组**排布在**托盘（Tray）**上，通过 **PCIe** 连到一台 CPU 主机（Host）。这就是我们在 Colab 或单台 TPU-VM 上最常见的形态<d-footnote>在 Cloud TPU VM 环境下，每个托盘作为一台独立虚拟机（VM）暴露出来，因此单台 VM 上可见的依然是 4 个核心。</d-footnote>。
* **TPU7x**：单主机 1 个托盘（4 芯片 × 2 核 = **8 核心**）。
* **推理芯片（v5e / v6e）**：单主机挂 **2 个托盘**（8 芯片 × 1 核 = **8 核心**）。
</div>
</div>

{% include figure.liquid path="assets/img/cores.png" class="img-fluid img-small" caption="<b>图：</b>单颗 TPU 芯片上的单核配置与双核（MegaCore）共享 HBM 配置对比。" %}

{% include figure.liquid path="assets/img/pcie.png" class="img-fluid" caption="<b>图：</b>4 颗 TPU 芯片组成一个托盘，经由 PCIe 总线连接到宿主机 CPU 与 Host DRAM。" %}

<div markdown=1 class="intuition-box">
<header class="box-label">性能警报 · PCIe 是条极窄的独木桥</header>

CPU Host DRAM 与 TPU HBM 之间的 PCIe 带宽非常有限。以 TPU v4 为例，单向 PCIe 带宽仅 **`16 GB/s`**，比 HBM 慢了将近 **100 倍**！你可以把冷数据或超大权重卸载（Offload）到主机内存，但千万别指望它能高频高速地喂给 MXU。
</div>

---

## <span class="step-badge">02</span> 从单卡到万卡 Pod：TPU 互联网络（ICI、OCS 与 DCN）

单颗芯片再快，也装不下动辄千亿、万亿参数的大模型。TPU 真正的独门绝技，在于它把数千颗芯片连成一台巨型超级计算机的方式——**片间直连网络 ICI（Inter-Chip Interconnects）**。

### 2D Torus vs 3D Torus：不经过 CPU 的芯片直连

在同一个 Pod 内，芯片之间**不经过宿主机 CPU**，而是用物理链路直接与最近邻握手相连，且边缘首尾回绕形成**环面（Torus）**：

<div class="compare-grid">
<div markdown=1 class="compare-card">
#### 2D Torus（面向推理：v5e / v6e Trillium）
* 每颗芯片直连 **4 个最近邻**（上下左右）。
* 最大 Pod 为固定的 **`16×16`（256 芯片）** 2D 环面，不含可重构光开关。
* 只要某条轴长度达到 **16**，该轴就自动拥有环绕链路（例如 `8×16` 在长轴上有环绕，短轴没有）。
</div>
<div markdown=1 class="compare-card">
#### 3D Torus（面向训练：v4p / v5p / TPU7x）
* 每颗芯片直连 **6 个最近邻**（三维空间的上下左右前后），提供更高的聚合通信带宽。
* 以 **`4×4×4` 立方体**为基本积木，通过可重构光学电路交换机（OCS）拼接成任意 $4n \times 4m \times 4k$ 拓扑。
* **TPU7x Superpod** 最大可扩展至 **`9,216` 颗芯片**！
</div>
</div>

{% include figure.liquid path="assets/img/ici-wraparound.png" class="img-fluid img-small" caption="<b>图：</b>ICI 环绕链路（Wraparound Link）示意。将边缘节点首尾相连形成环面（Torus），可消除边界阻塞并大幅缩短通信跳数。" %}

<div markdown=1 class="formula-card">
<header class="box-label">拓扑增益 · 环绕与扭曲环面如何加速通信</header>

* **普通环面（Torus）**：将长度为 $N$ 的轴上任意两节点间的最大跳数直接**减半**：

$$\text{Max Hops}: \quad N \;\longrightarrow\; \frac{N}{2}$$

* **扭曲环面（Twisted Torus）**：像莫比乌斯带（Möbius Strip）一样把环面边缘错位缠绕连接，进一步缩短节点间的**平均通信跳数**。
</div>

### OCS 可重构光交换机与“小切片避坑指南”

在 TPU v4p / v5p / TPU7x 机架中，每 `4×4×4` 颗芯片构成一个完整立方体，立方体边界接入共享的**光学电路交换机（Optical Circuit Switch，OCS）**<d-footnote>OCS（可重构光学电路交换机）本质上是带宽与 ICI 完全相同的光学直连开关。它不仅能将多个 `4×4×4` 立方体动态拼装为任意 $4n \times 4m \times 4k$ 形状的 3D 拓扑，还能在集群扩容的同时保留首尾环绕链路（Wraparound Link），并支持动态绕开故障机柜。</d-footnote>（见[光学环绕链路论文](https://arxiv.org/pdf/2208.10041)）。

{% include figure.liquid path="assets/img/tpu-rack.png" class="img-fluid" caption="<b>图：</b>由多个 4×4×4 芯片立方体经由可重构光学环绕链路（OCS）组装而成的超大规模 3D Torus TPU Pod 机架。" %}

申请云上 TPU 切片（Slice）时，有一个极易踩坑的性能细节——**并非所有小切片都带环绕链路！**

* **3D 训练芯片（v4p / v5p / TPU7x）**：由于 OCS 只部署在完整 `4×4×4` 立方体的边界上，申请更小的切片（如 `2×2×1`、`2×2×2` 甚至 `2×2×4`<d-footnote>特别提醒：`2×2×4` 拓扑在任何轴上都<strong>没有</strong>环绕连接，因为光学交换机仅位于完整的 `4×4×4` 立方体边界。而 2D 推理芯片（如 TPU v6e）不使用 OCS，因此其 `8×16` 切片在长度为 16 的长轴上<em>确实</em>具备环绕连接。</d-footnote>）**没有任何环绕连接**。失去环绕链路后，环形通信只能走单向折返，**大多数集合通信耗时直接翻倍**！只有 `4×4×4` 或 `4×4×8` 等完整立方体整数倍才享有完整环绕。
* **2D 推理芯片（v5e / v6e）**：最大只能申请到 `16×16`，任何长度 `< 16` 的维度都没有环绕连接。

{% include figure.liquid path="assets/img/subslices.png" class="img-fluid" caption="<b>图：</b>不同规模 3D TPU 子切片（Sub-slice）示意。只有达到完整 4×4×4 立方体边界的维度，才能通过 OCS 获得环绕链路。" %}

{% include figure.liquid path="assets/img/more-subslices.png" class="img-fluid" caption="<b>图：</b>2D Torus（如 TPU v5e / v6e）上的子切片示意。凡长度小于 16 的维度均无环绕连接，跨 Pod 扩展须依赖数据中心网络（DCN）。" %}

### TPU 最近邻直连 vs GPU 分层交换机

这是 TPU 与 NVIDIA GPU 集群设计哲学最核心的分水岭（更多细节见[GPU 网络章节](../gpus#networking)）：

<div class="compare-grid">
<div markdown=1 class="compare-card">
#### TPU：最近邻直连（2D/3D Torus）
* **通信路径**：物理直连最近 4/6 个邻居，远距离通信须经中间芯片逐跳转发。
* **核心优势**：**无需昂贵的 NVLink/InfiniBand 交换机芯片**，成本大幅降低、布线极简；每颗芯片的链路数和端口带宽是常数，可轻松平滑扩展至近万卡超大规模！
* **代价**：算法与分片排布必须高度尊重物理拓扑（好在深度学习的集合通信极其规整）。
</div>
<div markdown=1 class="compare-card">
#### GPU：分层全互联交换机（Fat-Tree / NVSwitch）
* **通信路径**：单域内全互联（H100 为 8 卡，B200 NVL72 可达 72 卡），跨节点经 $O(\log N)$ 跳交换机近似实现**任意点对点**直达。
* **核心优势**：任意两张卡间跳数极少，对不规则通信（如稀疏专家路由）更宽容。
* **代价**：高基数光/电交换机造价高昂，规模扩大时网络成本与布线复杂度非线性攀升。
</div>
</div>

### TPU7x 实测带宽层级与多切片训练（Multi-slice）

就算 ICI 已经很快，它在带宽金字塔上仍远低于片内 HBM。以单颗 [TPU7x](https://cloud.google.com/tpu/docs/tpu7x#system_architecture) 为例，感受一下数量级的落差：

* **HBM 带宽**：`7.4e12` bytes/s（`7,380 GB/s`）—— *片内高速公路*
* **ICI 总双向带宽**：`1.2e12` bytes/s（`1,200 GB/s`，3 个轴向各 `400 GB/s`）<d-footnote>TPU 的 ICI 实测有效带宽会随具体集合通信算子略有波动，日常屋顶线估算直接使用本节表格中的标称值即可，无需过度纠结细节。</d-footnote>—— *比 HBM 慢约 6 倍*
* **DCN 出站带宽**：`1.25e10` bytes/s（`12.5 GB/s`）—— *比 ICI 慢将近 100 倍！*

当我们需要突破单个 ICI 切片（Slice）的上限（例如跨多个 Pod 联合训练）时，就进入了**多切片训练（Multi-slice Training）**。不同切片之间通过标准的**数据中心网络（DCN）**相连。由于 DCN 是**主机到主机（Host-to-Host）**网络，一份张量要跨切片送达另一颗 TPU，必须经历一段漫长的接力：

$$\text{源 TPU HBM} \xrightarrow{\text{PCIe}} \text{源 CPU 主机} \xrightarrow{\text{NIC 出站}} \text{DCN 网络} \xrightarrow{\text{NIC 入站}} \text{目标 CPU 主机} \xrightarrow{\text{PCIe}} \text{目标 TPU HBM}$$

因此，在跨切片并行（如跨 Slice 做数据并行梯度同步）时，必须尽量压缩 DCN 通信量，并与计算高度重叠。

---

## <span class="step-badge">03</span> TPU 核心心法与全代际硬件规格速查

在翻开规格表之前，先把下面这 **6 条 TPU 性能铁律** 装进工具箱：

<div markdown=1 class="intuition-box">
<header class="box-label">六条必背的 TPU 系统心法</header>

1. **极简心智模型**：把 TPU 看成一台矩阵乘法发动机，外接极快的 HBM、较快的 ICI 和较慢的 DCN。
2. **带宽从快到慢排序**：**VMEM ≫ HBM ≫ ICI ≫ PCIe > DCN**（HBM 连核心与显存；ICI 连 4/6 个最近邻芯片；PCIe 连 CPU 主机与托盘；DCN 连不同 CPU 主机）。
3. **最近邻逐跳转发**：切片内无中央交换机，相距较远的芯片通信必须途经中间芯片逐跳接力。
4. **维度对齐（Padding）铁律**：为了填满 MXU 脉动阵列，**权重矩阵的两个维度都必须填充（Pad）到 256 的倍数**（TPU v6e 之前的代际为 **128** 的倍数；注意较小的那个轴同样会被自动补齐到 256，切忌设出像 `130` 这样白白浪费近半算力的维度！）。
5. **低精度算力暴涨**：TPU v6e 的 `int8` / `int4` 矩阵乘算力分别是 `bf16` 的 **2 倍 / 4 倍**；TPU7x 的 `fp8` 是 `bf16` 的 **2 倍**。但 VPU 向量运算仍跑在 `fp32` 或 `bf16`（v6e 之前仅支持 `fp32`）。
6. **流量匹配带宽**：防止通信拖垮 MXU 的终极准则——**让每条通道上传输的数据量，严格与其带宽成正比**。
</div>

### 表 1：各代 TPU 核心算力、显存与 Pod 规模速查

| 型号 | Pod 规模 | 单主机拓扑 | 单芯片 HBM 容量 | 单芯片 HBM 带宽 (bytes/s) | 单芯片算力 (bf16 FLOPs/s) | 单芯片算力 (int8/fp8 OPs/s) |
| :----------------------------------------- | :------: | :-------: | :---------------: | :-------------------: | :-----------------: | :-----------------: |
| <span class="nowrap-header">TPU v3</span>  |  32x32   |    4x2    |       32GiB       |        9.0e11         |       1.4e14        |       1.4e14        |
| <span class="nowrap-header">TPU v4p</span> | 16x16x16 |   2x2x1   |       32GiB       |        1.2e12         |       2.75e14       |       2.75e14       |
| <span class="nowrap-header">TPU v5p</span> | 16x20x28 |   2x2x1   |       96GiB       |        2.8e12         |       4.59e14       |       9.18e14       |
| <span class="nowrap-header">TPU v5e</span> |  16x16   |    4x2    |       16GiB       |        8.2e11         |       1.97e14       |       3.94e14       |
| <span class="nowrap-header">TPU v6e</span> |  16x16   |    4x2    |       32GiB       |        1.6e12         |       9.20e14       |       1.84e15       |
| <span class="nowrap-header">TPU7x</span>   | 4x4x576  |   2x2x1   |      192GiB       |        7.4e12         |       2.31e15       |       4.61e15 (fp8) |

> 注：“单主机拓扑（Host size）”表示单台 CPU 主机直连的 TPU 芯片排布（如 TPU v5e 为 `4x2` 共 8 颗芯片）。更多最新世代细节可参阅 [TPU7x 官方文档](https://docs.cloud.google.com/tpu/docs/tpu7x)。

### 表 2：各代 TPU 片间互联（ICI）与主机/跨切片带宽

| 型号 | 单链路单向 ICI 带宽 (one-way, bytes/s) | 单链路双向 ICI 带宽 (bidi, bytes/s) |
| :---------- | :----------------------------: | :-------------------------: |
| **TPU v3**  |             1.0e11             |           2.0e11            |
| **TPU v4p** |             4.5e10             |           9.0e10            |
| **TPU v5p** |             9.0e10             |           1.8e11            |
| **TPU v5e** |             4.5e10             |           9.0e10            |
| **TPU v6e** |             9.0e10             |           1.8e11            |
| **TPU7x**   |             9.0e10             |           1.8e11            |

* **单向 vs 双向**：单向（One-way）对应物理硬件定义；双向（Bidi）指单条链路双方向合计带宽（等价于沿有完整环绕的某一轴同时利用左右两条链路发出的总速率<d-footnote>所谓双向（Bidi / Bidirectional）带宽，既可以理解为单条链路双方向合计传输速率，也等价于在某条具备完整环绕的轴上，单颗 TPU 同时经由左右两条邻居链路向外发送的总速率（推理芯片需该轴长为 16，训练芯片 v*p 需为 4 的倍数）。在下一章推导环形集合通信公式时，双向带宽会高频出现。</d-footnote>）。
* **PCIe 带宽**：通常约 **`1.6e10` bytes/s** 每芯片（TPU v6e 为 **`3.2e10` bytes/s**）。
* **DCN 带宽**：通常约 **`6.25e9` bytes/s** 每芯片（TPU v6e 和 TPU7x 为 **`12.5e9` bytes/s**，TPU v5e 为 **`3.125e9` bytes/s**）。

拖动下面的交互计算器，亲手感受不同 TPU 代际与 Slice 规模下的聚合算力、显存总量与 Roofline 拐点：

<div class="interactive-widget" data-widget="tpu-mesh"></div>

---

## <span class="step-badge">04</span> 实战估算演练：用硬件参数秒算 Roofline

背下表格毫无意义，真正厉害的是用这几个数字在 30 秒内算出任何训练/推理任务的理论极限。先自己动笔算算看，再点击展开对照标准解答！

**问题 1 [估算大语言模型采样延迟下界]：** 假设你想对一个 `bf16` 精度、参数量为 `200B` 的大语言模型做采样推理，模型切分在 `32` 颗 **TPU v6e** 芯片上。将全部参数从 HBM 读进脉动阵列最少需要多长时间？*提示：查表 1 中的 TPU v6e 规格。*

{% details 点击展开解答 %}

1. **总读取字节数**：`2 bytes × 200e9 = 400e9` bytes，均匀分摊到 32 颗芯片上，每颗芯片需读取 **`12.5e9` bytes**。
2. **读取耗时**：单颗 TPU v6e 的 HBM 带宽为 `1.6e12` bytes/s，因此加载耗时为：

$$T_{\text{load}} = \frac{12.5 \times 10^9}{1.6 \times 10^{12}} \approx 7.8\text{ ms}$$

**工程洞察**：这个数字就是该模型单步解码延迟（TPOT）的**物理下界**！因为每生成一个 Token 都必须把全部模型权重从 HBM 扫一遍，单步耗时绝不可能低于 `7.8 ms`。在低 Batch Size 场景下，实测延迟往往非常贴近这个下界。

{% enddetails %}

**问题 2 [TPU Pod 规模核算]：** 考察一个完整的 **TPU v5e Pod**，它总共有多少台 CPU 主机？多少个 TensorCore？整个 Pod 的总 `bf16` FLOPs/s 和总 HBM 容量各是多少？请对一个完整的 **TPU v5p Pod** 重复上述计算。

{% details 点击展开解答 %}

* **完整 TPU v5e Pod（`16×16` = 256 芯片）**：
  * **CPU 主机数**：单主机 `4×2 = 8` 芯片 $\Rightarrow 256 / 8 =$ **32 台**。
  * **TensorCore 总数**：每芯片 1 核 $\Rightarrow$ **256 个核心**。
  * **总 bf16 算力**：$256 \times 1.97 \times 10^{14} \approx$ **`5.1e16` FLOPs/s**（51 PFLOPs/s）。
  * **总 HBM 显存**：$256 \times 16\text{ GiB} =$ **4 TiB**。

* **完整 TPU v5p Pod（`16×20×28` = 8,960 芯片）**：
  * **CPU 主机数**：单主机 `2×2×1 = 4` 芯片 $\Rightarrow 8960 / 4 =$ **2,240 台**。
  * **TensorCore 总数**：每芯片 2 核 $\Rightarrow 8960 \times 2 =$ **17,920 个核心**。
  * **总 bf16 算力**：$8960 \times 4.59 \times 10^{14} \approx$ **`4.1e18` FLOPs/s**（4.1 EFLOPs/s）。
  * **总 HBM 显存**：$8960 \times 96\text{ GiB} =$ **840 TiB**。

{% enddetails %}

**问题 3 [PCIe 场景下的算术强度阈值]：** 假设你被迫把大权重矩阵 $A \in \text{bf16}[D, F]$ 与激活值 $x \in \text{bf16}[B, D]$ 放在主机 DRAM 中，通过 PCIe 送进单颗 **TPU v6e** 相乘。已知 $B \ll D$、$F = 4D$，且 PCIe 带宽按 `1.6e10` bytes/s 计。为了依然保持算力受限（FLOPs-bound），最小批量大小 $B$ 必须达到多少？

{% details 点击展开解答 %}

1. **计算耗时**：总浮点运算量为 $2BDF$，单颗 TPU v6e 算力为 `9.2e14` FLOPs/s：

$$T_{\text{math}} = \frac{2BDF}{9.2 \times 10^{14}}$$

2. **PCIe 搬运耗时**：读入 $2DF + 2BD$ 字节并写回 $2BF$ 字节：

$$T_{\text{comms}} = \frac{2(BD + DF + BF)}{1.6 \times 10^{10}}$$

3. **令 $T_{\text{math}} > T_{\text{comms}}$ 并代入 $B \ll D$、$F = 4D$**（此时 $DF$ 项占主导）：

$$\frac{8BD^2}{9.2 \times 10^{14}} > \frac{8D^2}{1.6 \times 10^{10}} \;\Longrightarrow\; B > \frac{9.2 \times 10^{14}}{1.6 \times 10^{10}} \simeq 57{,}500$$

**震撼结论**：要想盖住慢如蜗牛的 PCIe 权重搬运，Batch Size 必须飙到近 **6 万**！这也从侧面解释了为什么平时绝不能在推理或训练步中把权重留在 Host DRAM 里现取现算。

{% enddetails %}

**问题 4 [通用矩阵乘法延迟分析：HBM vs VMEM]：** 在单颗 **TPU v5e** 芯片上，将 `int8[16384, 4096]` 的权重矩阵与 `int8[B, 4096]` 的激活矩阵相乘（$B$ 未知）：
1. 作为 $B$ 的函数，这次矩阵乘法耗时多久？临界 $B$ 是多少？
2. 如果数据直接驻留在 **VMEM** 中运行（假设 VMEM 带宽是 HBM 的 22 倍），结果又如何？

{% details 点击展开解答 %}

**(1) 从 HBM 加载运行：**
* **计算耗时**：总操作数 $2 \times 4096 \times 16384 \times B = 1.34 \times 10^8 B$，TPU v5e 的 `int8` 算力为 `3.94e14` OPs/s：
  $T_{\text{math}} = \frac{1.3 \times 10^8 \cdot B}{3.94 \times 10^{14}}$ 秒。
* **访存耗时**：读入 $16384 \times 4096 + 4096 B$ 字节，写回 $16384 B$ 字节，TPU v5e HBM 带宽 `8.2e11` B/s：
  $T_{\text{comms}} = \frac{6.7 \times 10^7 + 2 \times 10^4 \cdot B}{8.2 \times 10^{11}}$ 秒。
* **总耗时（完全重叠下）**：

$$T_{\text{total}} = \max\{T_{\text{math}}, T_{\text{comms}}\} = \max\left\{\frac{1.3 \times 10^{8} \cdot B}{3.94 \times 10^{14}},\; \frac{6.7 \times 10^{7} + 2 \times 10^{4} \cdot B}{8.2 \times 10^{11}}\right\}$$

解不等式 $T_{\text{comms}} < T_{\text{math}}$ 得 **`B > 267`** 进入算力受限区。（比[第 1 节](../roofline)的简化估算 `240` 略大，因为这里精确计入了激活值读写开销。）

**(2) 直接在 VMEM 中运行：**
将通信分母从 `8.2e11` 提升 22 倍至 `1.80e13` B/s，临界批量直接骤降至 **`B > 11`**！考虑到工程上无法把 100% VMEM 带宽独享给权重加载，实际拐点大约在 **`B ≈ 20`**。

{% enddetails %}

**问题 5 [ICI 带宽与跳数延迟]：** 在一个 `4×4` 的 **TPU v5e** 切片上，将张量 `bf16[8, 128, 8192]` 从角落的 `TPU{0,0}` 发送到对角的 `TPU{3,3}`。已知单跳延迟为 $1\,\mu\text{s}$：
1. 第一个字节最快多久到达？
2. 整个张量传输完成总耗时多久？

{% details 点击展开解答 %}

1. **拓扑与链路判断**：TPU v5e 是 2D 拓扑，`4×4` 切片两轴长度都小于 16，因此**没有环绕链路**。角落芯片 `TPU{0,0}` 有 **2 个发送端口**（向右、向下），对角 `TPU{3,3}` 同样有 **2 个接收端口**。
2. **首字节到达时间（Latency）**：无环绕时，从 $(0,0)$ 到 $(3,3)$ 的曼哈顿距离为 $(3-0)+(3-0) = 6$ 跳，故首字节耗时 **`6 µs`**。
3. **带宽传输耗时**：总字节数为 `2 × 8 × 128 × 8192 = 1.68e7` bytes（约 `1.7e7` bytes）。两条路径并行（一半向右、一半向下），单向有效聚合带宽为 `2 × 4.5e10 = 9.0e10` bytes/s，带宽耗时为 `1.7e7 / 9e10 ≈ 188 µs`。
4. **总耗时**：最后一个字节发完后仍需跨过 6 跳，因此总时间为 **`188 + 6 = 194 µs`**（带宽项与延迟项相加，此时带宽项占绝对主导）。

{% enddetails %}

**问题 6 [综合挑战题 · 全链路四级带宽大考]：** 设有一个巨型矩阵 $\mathbf{A} \in \text{int8}[128\times 1024,\, 128\times 1024]$，均匀分片存放在 `4×4` **TPU v5e** 切片各芯片对应的主机 DRAM 中。现在你要把完整矩阵汇聚到 `TPU{0,0}`，并与向量 `bf16[8, 128 * 1024]` 相乘。整个端到端过程耗时多久？

{% details 点击展开解答 %}

**第一步：选定数据搬运路线！**
矩阵总大小约 `16 GB`。TPU v5e 单主机管理 `4×2 = 8` 颗芯片，因此 `4×4` 切片包含 **2 台 CPU 主机**，每台主机各存 `8 GB`。两条候选路线：
* ❌ 路线 A：先走 DCN 汇到主机 0，再走 PCIe 进 `TPU{0,0}` —— DCN 慢且浪费并行度！
* ✅ 路线 B：**16 条 PCIe 链路并发加载**各自 `1 GB` 分片到 16 颗 TPU，再通过 **ICI 汇聚**到 `TPU{0,0}`，最后本地 HBM 读入 MXU 相乘！

{% include figure.liquid path="assets/img/challenge-problem.png" class="img-fluid img-small" caption="<b>图：</b>4×4 TPU v5e 切片的物理连接示意。跨主机芯片之间依然由高速 ICI 直连；为简洁起见图中仅画了一条 PCIe 链路，实际每颗芯片都有独立的 PCIe 直连各自 CPU 主机。" %}

**第二步：逐段拆解四级耗时：**

1. **PCIe 并行加载**：16 条 PCIe 链路同时传输总共 `16 GB`（每链路 `1 GB`，带宽 `1.6e10` B/s）：

   $$T_{\text{PCIe}} = \frac{10^9}{1.6 \times 10^{10}} \approx \mathbf{63\text{ ms}}$$

2. **ICI 汇聚到 `TPU{0,0}`**：`TPU{0,0}` 位于无环绕 2D 网格的角落，只有 **2 条**入站 ICI 链路（每条单向 `4.5e10` B/s），需接收来自其余 15 颗芯片的 `15 GB` 数据：

   $$T_{\text{ICI}} \ge \frac{15 \times 10^9}{2 \times 4.5 \times 10^{10}} \approx \mathbf{167\text{ ms}}$$

   （由于流量高度不对称，实际可能略慢，但通常在 2 倍以内；第 3 节会看到完整 AllGather 耗时也差不多是这个量级。）

3. **HBM → MXU 加载**：读入 `16 GB` 权重（激活向量仅 `2 MB` 可忽略），HBM 带宽 `8.2e11` B/s：

   $$T_{\text{HBM}} = \frac{16 \times 10^9}{8.2 \times 10^{11}} \approx \mathbf{20\text{ ms}}$$

4. **MXU 矩阵乘计算**：总计算量为：

   $$2 \times 8 \times (128 \times 1024)^2 \approx 2.7 \times 10^{11}\text{ FLOPs}$$

   单芯片 `bf16` 算力 `1.97e14` FLOPs/s，故计算耗时仅 **`1.4 ms`**！

**第三步：汇总流水线瓶颈**
所有阶段串行累加是上界（约 `251 ms`）；但在 TPU 深度流水线重叠下，最慢的 **ICI 汇聚（`167 ms`）** 决定下界。考虑到不完美重叠，实际总耗时大概率落在 **`~200 ms`** 左右。

{% enddetails %}

<h3 class="next-section">第 2 部分主干到此完成！准备好把大矩阵拆到多颗 TPU 上高效并行了吗？直接进入 <a href="../sharding">第 3 部分：分片矩阵及其乘法</a>，或继续下翻深度拆解 TPU 微架构与脉动阵列！</h3>

---

## <span class="step-badge">05</span> 深度附录：芯片底层微架构与脉动阵列

### 附录 A：深入了解 TPU 内部架构 {#appendix-a-more-on-tpu-internals}

下面我们掀开 TensorCore 的顶盖，看看 VPU、向量寄存器与标量控制核是如何协同工作的（除非特别注明，以下规格均以 **TPU7x** 为准）。

#### 1. VPU（向量处理单元）与 VREG（向量寄存器）

VPU 是 TPU 的通用向量算术核心，由一个**二维 SIMD 向量引擎**和一组紧贴计算的**向量寄存器（VREGs）**构成：

* **VREG 规格与带宽约束**：
  * 每个 TPU7x 核心拥有 **64 个** 32 位 VREG（TPU v4 为 32 个），形状与 VPU 对齐为 `(8, 128)`，单核总容量为 `64 × 8 × 128 × 4 = 256 kB`（双核芯片翻倍）。
  * **读写端口上限**：TPU7x 每周期最多从 VMEM 读 3 个、写 2 个 VREG，但**总操作数不得超过 4**，因此只允许 `3 读 + 1 写` 或 `2 读 + 2 写`。
  * **数据打包（Packing）**：`float32` 场景下每个 32 位字存 1 个元素；低精度（如 `bf16`）可将多个元素**打包**塞进同一个 32 位字，大幅提升 VMEM/VREG 利用率。
* **VPU 二维阵列 `(8, 128)`**：
  * 长度为 `128` 的轴叫**通道轴（Lane Axis）**，长度为 `8` 的轴叫**子通道轴（Sublane Axis）**。
  * 在 TPU7x 上，每个 `(lane, sublane)` 网格点都塞进了 **4 个独立浮点 ALU**！每个 ALU 单周期即可发射大多数算术指令（延迟 2 周期）。一条典型指令形如 `{v2 = vadd.8x128.f32 v0, v1}`。
  * 所有通道与子通道严格按 **SIMD** 执行同一条指令流，但那 4 个 ALU 可以各自干不同活（例如同一周期并行执行 1 条 `vadd` + 1 条 `vsub`）。TPU v6e 和 TPU7x 还支持直接对打包的 `bf16` VREG 做逐元素算术。

**随堂小测 [计算 VPU 吞吐量]：** 已知 TPU7x 主频约 `2.2 GHz`，结合上述结构算出单核 VPU 的峰值向量算力（FLOPs/s），并与同核心的 MXU 算力比一比！

{% details 点击展开解答 %}

每个时钟周期，单核在 `8 × 128` 个位置上可并行驱动 **4 个** ALU：
* **`float32` 峰值**：`8 × 128 × 4 × 2.2e9 ≈ 9.0e12 FLOPs/s`（9 TFLOPs/s）。
* **`bfloat16` 峰值**：因打包后单 VREG 元素数翻倍，达 **`1.8e13 FLOPs/s`**（18 TFLOPs/s）。

**残酷对比**：单核 MXU 的 `bf16` 算力高达 `1.15e15`（约 `1.2e15`）FLOPs/s——**VPU 比 MXU 慢了整整约 64 倍**！这就是为什么大模型里哪怕计算量看似很小的 LayerNorm、Softmax 或逐元素操作，一旦写得不好也很容易把 VPU 跑满拖累全局。

{% enddetails %}

#### 2. 归约（Reduction）与 GPU 类比

<div class="compare-grid">
<div markdown=1 class="compare-card">
#### 沿 Sublane（长度 8）归约：极快！
VPU 支持**通道内混洗（Intra-lane Shuffle）**，仅需 ~1 个周期就能沿长度 8 的轴循环移位。依次移位 4、2、1 位加三次 `vadd`，瞬间完成归约！
</div>
<div markdown=1 class="compare-card">
#### 跨 Lane（长度 128）归约：昂贵！
跨通道通信必须动用独立的 **XLU（Cross Lane Unit，跨通道单元）**，速度较慢且硬件开销显著更高。
</div>
</div>

> **给 NVIDIA GPU 读者的精准映射**（详见 [GPU 章节](../gpus)）：
> * VPU 中的单个 ALU $\approx$ GPU 中的一个 **CUDA Core**；
> * 单个 VPU 通道（Lane）$\approx$ 一个 **Warp 调度器（Warp Scheduler）**（一组 32 个同步执行 SIMD 的 CUDA Core）；
> * 通道内归约轻松自如（类似 Warp Shuffle），但跨通道交换数据就像跨 Warp 通信，必须绕道 VMEM / XLU / SMEM，代价高得多。

#### 3. 标量核心（Scalar Core）：以一敌万的大脑

标量核心是单线程控制单元，负责取指派发、发起 HBM ↔ VMEM DMA 请求以及处理标量元数据。因为它是**单线程**的，每核心每周期最多只能发起 **1 条 DMA 请求**。

看看这个惊人的杠杆比：**区区 1 个标量核心，同时调度着 4,096 个 VPU ALU + 2 个 MXU + 2 个 XLU + 多个 DMA 引擎！** 极致的“算力 / 控制逻辑”占比，正是 TPU 超高能效比的秘密武器，代价则是它不擅长处理复杂的数据依赖分支与不规则动态向量化。

---

### 附录 B：脉动阵列（Systolic Array）是如何工作的？ {#appendix-b-how-does-a-systolic-array-work}

MXU 为什么能每秒狂飙数百万亿次乘加，还不把片上内存带宽撑爆？秘诀全在**脉动阵列（Systolic Array）**——数据像血液随着心脏节拍一样，在二维 ALU 网格里逐拍接力泵送，**读进一次，复用上百次**！

先点击下面的交互步进器，一拍一拍观察 **4×4 权重驻留脉动阵列** 的对角线计算波前（Wavefront）：

<div class="interactive-widget" data-widget="systolic-sim"></div>

#### 真实规模与吞吐公式

* TPU MXU 的真实核心是一个 **`256×256`（= 65,536 个乘加 ALU）** 的二维网格（TPU v6e 之前为 `128×128`）。
* 当流水线完全填满后，它每 **`4` 个时钟周期**<d-footnote>MXU 可以每 4 个周期加载 8 行 `f32` 输入并自动转为 `bf16`，或每 8 个周期加载 16 行 `bf16` 输入。无论哪种模式，平均吞吐都是每 4 个周期吃进 8 行 `bf16` 输入。</d-footnote>（v6e 之前为每 8 个周期）就能吐出一次完整的块状矩阵乘法<d-footnote>记法说明：将一个 `8×256` 的 bfloat16 矩阵与一个 `256×256` 的 bfloat16 矩阵相乘，并将累加结果以 float32 精度存入 `8×256` 输出矩阵。</d-footnote>：

$$\text{bf16}[8, 256] \;@\;\text{bf16}[256, 256] \;\longrightarrow\; \text{f32}[8, 256]$$

* **数据流向**：权重矩阵 $\mathbf{W}$（`256×256`，右操作数 RHS）自顶向下预先注入网格；激活值 $\mathbf{X}$（`8×256`，左操作数 LHS）从左侧错峰流向右方。每一拍，每个网格点把重叠的绿色（激活）与蓝色（权重）相乘，加上从上方传下来的部分和（Residual），再把新累加和传给正下方邻居。

下面四组经典动画与示意图，帮你把流水线的每一个瞬间彻底看穿：

{% include figure.liquid path="assets/img/systolic-array.gif" caption="<b>图 1：</b>权重（蓝色 RHS）先沿对角线载入，随后激活（绿色 LHS）错峰从左侧流入。每帧所有重叠单元同时执行乘加，并将部分和向下传递一格。" %}

{% include figure.liquid path="assets/img/systolic-array2.gif" class="img-small" caption="<b>图 2：</b>更完整的运行动画——可以看到累加完毕的输出矩阵元素如何源源不断地从阵列底部流式吐出。" %}

{% include figure.liquid path="assets/img/systolic-array-pipelining.png" class="img-fluid" caption="<b>图 3：</b>连续多个 RHS 与 LHS 分块之间的无缝流水线衔接。熬过最开头的初始流水线气泡（Pipeline Bubble）后，后续矩阵块无缝接棒，算力利用率拉满。" %}

{% include figure.liquid path="assets/img/systolic-array-bad.gif" class="img-small" caption="<b>图 4：</b>一个简化的 <code>bf16[2, 3] × bf16[3, 3]</code> 旋转视角动画（此处结果改为向右流出），有助于从另一角度直观体会输入与累加和的错峰节拍。" %}

<p markdown=1 class="takeaway"><strong>多 MXU 分块铁律：</strong>尽管流水线能把初始气泡摊薄到忽略不计，但矩阵维度仍必须大于 MXU 阵列尺寸（`256×256` 或旧代 `128×128`）。自 TPU v3 起，每个核心往往拥有多个 MXU（<strong>TPU v3 / v6e / TPU7x 为 2 个；TPU v4 / v5 为 4 个</strong>），因此分块（Tiling）尺寸应大于 <code>256（旧代 128）× MXU 数量</code>，才能让所有脉动阵列火力全开！</p>

想看更多生动动画？推荐两份极佳的延伸视觉资料：
* [YouTube：脉动阵列三维运行动画演示](https://www.youtube.com/watch?v=sJltBQ4MOHA)
* [博客：Domain-Specific Architectures — Google TPU 固定权重脉动阵列图解](https://fleetwood.dev/posts/domain-specific-architectures#google-tpu)
