# 如何扩展你的模型（How To Scale Your Model · 双版本中文交互精读站）

本项目是 Google DeepMind 开源经典教材 [**How To Scale Your Model**](https://jax-ml.github.io/scaling-book/)（Austin et al., 2025）的**双版本中文学习网站**，顶部导航栏支持在任意章节一键切换：

- ✨ **交互精学版（推荐入门与精读）**：**[https://seanium.github.io/scaling-book-cn/guide/](https://seanium.github.io/scaling-book-cn/guide/)**
  - 重构为高信噪比、卡片分层、步进编号（`01`–`08`）的现代可视化教材，少啰嗦、直击本质；
  - 完整保留原书全部插图/动画 GIF、Plotly 图表、核心数据表与课后习题，并**逐行展开原书跳过的关键公式推导**；
  - 嵌入 **28 个章节定制交互式模拟器**（屋顶线双带宽/对数-线性切换、4×4 脉动阵列时钟步进、4 种分片矩阵乘判定器、GQA & FlashAttention 访存模拟、FSDP×TP 最优配比与流水线气泡、LLaMA 3 训练工期规划、Prefill vs Decode 对比、XProf Trace 诊断实验室、JAX 三种分片范式、NVIDIA NVLink/SHARP 集群对比、全书公式闪卡自测等）。
- 📖 **完整逐字译文版（对照原书逐段精译）**：**[https://seanium.github.io/scaling-book-cn/](https://seanium.github.io/scaling-book-cn/)**
  - 完整保留 Part 0 至 Part 12 全部 13 章原文段落、100 张原图/动画、3 张 Plotly 交互图、99 道折叠习题、75 条注释与 17 处 BibTeX 参考文献。

## 本地构建与校验

```bash
npm install
npm run audit   # 校验完整译文版 13 章与上游原书 100% 对齐
npm run build   # 一键构建双版本共 26 页静态站点至 docs/
```

## 原著与许可

原著版权归 Google DeepMind（Jacob Austin 等人）所有，原仓库见 [jax-ml/scaling-book](https://github.com/jax-ml/scaling-book)。
