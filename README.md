# How To Scale Your Model 中文版

Google DeepMind 开源教材 [How To Scale Your Model](https://jax-ml.github.io/scaling-book/)（Austin et al., 2025）的中文版，涵盖 Part 0 至 Part 12 全部章节。

## 在线阅读

- 交互精读版：https://seanium.github.io/scaling-book-cn/guide/
- 完整译文版：https://seanium.github.io/scaling-book-cn/

页面顶部支持在同一章节的两个版本之间直接切换。

## 两个版本的区别

- **交互精读版（`/guide/`）**：保留原书全部图表、数据表、公式与课后习题，按知识点重新组织排版，展开原书跳步的公式推导，并内置交互式计算与可视化组件。
- **完整译文版（`/`）**：对应原书逐段完整翻译，保留全部原文注释与参考文献。

## 目录结构

- `content/`：完整译文版 Markdown 源文件
- `content-guide/`：交互精读版 Markdown 源文件
- `site-src/`：页面样式与交互组件脚本
- `build.mjs` / `audit.mjs`：静态站点构建与完整性检查脚本
- `docs/`：静态构建输出（GitHub Pages 发布目录）

## 本地构建

```bash
npm install
npm run build
npm run audit
```

## 原著

原著来自 Google DeepMind，仓库地址：[jax-ml/scaling-book](https://github.com/jax-ml/scaling-book)。
