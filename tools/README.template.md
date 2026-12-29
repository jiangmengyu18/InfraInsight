<!-- Generated with python -B tools/infra.py docs. Edit tools/README.template.md and infra.json. -->
<div align="center">

[![${name} · AI 推理工程技能集](assets/cover.svg)]($pages/)

[![CI]($repo/actions/workflows/check.yml/badge.svg?branch=$branch)]($repo/actions/workflows/check.yml)　**$count 项技能** · **$case_count 个案例**

[一键安装](#一键安装) · [技能速查](#技能速查) · [模型图解](#模型图解) · [每日巡检](#每日巡检) · [更新](CHANGELOG.md)

</div>

用 Codex 从源码读懂模型，用实测日志核对性能预测。只想看模型结构？[直接打开交互图解 ↗]($pages/)，无需安装。

## 一键安装

**推荐 · 把下面这段话发给 Codex**

```text
请安装或复用 GitHub 仓库
$owner/$name
按 docs/operations.md 的一键安装流程
安装全部技能，合并规则，保留已有配置。
检查并补齐 MindIE-Agent 和 CANNBot。
恢复已授权的巡检，按需获取 msModeling。
逐项汇报验证结果和待配置项。
```

**安装后**，保留仓库，重新加载技能。在新窗口试一句「列出已安装的 $name 技能，只检查本地入口，不连接服务器」。

<details>
<summary><b>终端一键安装</b>　Windows · Linux · macOS</summary>

准备 Git、Python 3.11+，在打算长期保留仓库的目录执行。选对应系统的一行即可。

**Windows PowerShell**

```powershell
git clone $repo.git; if ($$LASTEXITCODE -eq 0) { python -B ./$name/tools/infra.py setup }
```

**Linux / macOS**

```bash
git clone $repo.git && python3 -B ./$name/tools/infra.py setup
```

已有仓库时，在仓库根目录运行 `python -B tools/infra.py setup`，Linux 和 macOS 用 `python3`。只装一项可追加 `--skill model-architecture`，多项可重复追加。部分安装保留原有全局规则。

终端会验证技能、建立链接，全量安装还会合并全局规则。缺少 PyYAML 时使用独立环境安装。看到「本地安装完成」后，可将上方指令发给 Codex 继续核验插件、恢复已授权的调度。

[环境要求与常见问题](docs/operations.md#安装排障) · [更新与卸载](docs/operations.md#安装与迁移)

</details>

<details>
<summary><b>安装范围</b>　外部插件与硬件支持</summary>

$deps

Agent 会先检查现有安装，只在客户端兼容、来源可信且获授权时补齐缺项。读取已有日志、统计权重和离线验证无需下载 msModeling。设备巡检与保活目前适配昇腾，A2、A3、A5 分别核实。

</details>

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
