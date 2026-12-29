<!-- Generated with python -B tools/infra.py docs. Edit tools/README.template.md and infra.json. -->
<div align="center">

[![${name} · AI 推理工程技能集](assets/cover.svg)]($pages/)

[![CI]($repo/actions/workflows/check.yml/badge.svg?branch=$branch)]($repo/actions/workflows/check.yml)　**$count 项技能** · **$case_count 个案例**

[一键安装](#一键安装) · [技能速查](#技能速查) · [模型图解](#模型图解) · [每日巡检](#每日巡检) · [更新](CHANGELOG.md)

</div>

用 Codex 从源码读懂模型，用实测日志核对性能预测。只想看模型结构？[直接打开交互图解 ↗]($pages/)，无需安装。

## 一键安装

把下面这句话发给 Codex。

```text
帮我安装 $repo
```

Codex 会检查环境、安装技能、按授权配置插件并汇报验证结果。[高级安装与配置](docs/operations.md#一键安装)

## 模型图解

点击模型名进入结构总图。也可浏览[全部交互案例 ↗]($pages/)或在 [GitHub 阅读](read/README.md)。

| 交互案例 | 从一个问题开始 |
|:---|:---|
$reports

## 技能速查

每项技能都能独立使用。也可以在同一个窗口串起多个步骤，共用已核实的模型版本、输入形状和硬件配置。

| 技能 | 可以直接这样问 | 你会得到 |
|:---|:---|:---|
$skills

开发计划 · $roadmap（规划中）

<details>
<summary><b>组合示例</b>　HunyuanImage 从文本切到图像时，为什么第一步更慢？</summary>

> 请结合源码和我给的 Trace，对比去噪首步与后续步骤。只用已有数据，不启动实验。

先查文本阶段留下的 KV 能否复用，再按相同的输入和计时范围比较计算、访存与通信开销。分别列出源码依据、预测值和实测值。缺少逐步计时就标明缺口，避免把算子耗时之和当成端到端时延。

```mermaid
flowchart LR
  Q["按任务选择，可组合"]
$graph
```

公开图解只展示模型结构和执行路径。日志、预测、实测和私人配置保留在本地。

</details>

## 每日巡检

默认使用北京时间。每项任务可单独启停、调整时间和接收窗口。由客户端[配置调度](docs/operations.md#独立巡检)。

| 功能 | 默认时间 | 汇报内容 |
|:---|:---|:---|
$tasks

通用问题可在发现时修复，巡检再复核效果。新增功能同步维护首页，验证后从主端发布到 GitHub。[查看维护流程](docs/operations.md#同步首页)
