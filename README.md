# 如何扩展你的模型（How To Scale Your Model · 中文交互精读版）

在线阅读（GitHub Pages）：**[https://seanium.github.io/scaling-book-cn/](https://seanium.github.io/scaling-book-cn/)**

本项目是 Google DeepMind 开源经典教材 [**How To Scale Your Model**](https://jax-ml.github.io/scaling-book/)（Austin et al., 2025）的**全书完整中文易读与交互增强版**。

## 特性亮点

- **全 13 章 100% 完整保留**：涵盖 Part 0（首页导言）至 Part 12（GPU 深度解析），不删减任何章节、段落、公式、数据表格、代码与课后习题。
- **原书全部视觉资产完整收录**：
  - 100 张高清插图与通信动画 GIF（`assets/img/`、`assets/gpu/`），支持点击放大预览
  - 3 张原书 Plotly 交互式图表（`assets/plotly/`）
  - 466+ 个 LaTeX 公式（MathJax 3 完整渲染）
  - 75 条可点击行内展开注释（Footnotes）与 17 处 BibTeX 参考文献引用
  - 99 道可折叠互动习题解析（Pop Quiz & Worked Problems）
- **11 个原创交互式学习模拟器**：
  - 全书知识依赖路线图（Part 0）
  - 计算与通信重叠时间轴、双带宽对数/线性屋顶线、Matmul 精确 vs 近似模拟器、2 卡网络切分模拟器（Part 1）
  - TPU 代际规格与 Slice 算力/带宽计算器（Part 2）
  - 集合通信（AllGather / ReduceScatter / AllReduce / AllToAll）代价模拟器（Part 3）
  - Transformer 参数量、FLOPs 与 KV Cache 计算器（Part 4）
  - 训练并行策略（DP / FSDP / TP / 混合）显存与通信对比器（Part 5 & 6）
  - LLaMA 3-70B 推理延迟（TPOT）与吞吐模拟器（Part 7 & 8）
  - JAX `NamedSharding` 2×4 Mesh 分片可视化器（Part 10）
  - NVIDIA GPU vs Google TPU 屋顶线指标对比器（Part 12）
- **现代阅读体验**：深色/浅色主题切换、三栏响应式排版（全书目录 + 正文 + 页内 TOC）、阅读进度条与代码一键复制。

## 本地构建与校验

```bash
npm install
npm run audit   # 校验全部 13 章与上游原书的图表/公式/习题/注释 100% 对齐
npm run build   # 构建完整静态站点至 docs/
```

## 原著与许可

原著版权归 Google DeepMind（Jacob Austin, Sholto Douglas, Roy Frostig, Anselm Levskaya, Charlie Chen, Sharad Vikram, Federico Lebron, Peter Choy, Vinay Ramasesh, Albert Webson, Reiner Pope）所有，原仓库见 [jax-ml/scaling-book](https://github.com/jax-ml/scaling-book)。
