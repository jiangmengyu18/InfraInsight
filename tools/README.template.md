<!-- Generated with python -B tools/infra.py docs. Edit tools/README.template.md and infra.json. -->
<div align="center">

[![${name} · AI 推理工程技能集](assets/cover.svg)]($pages/)

[![CI]($repo/actions/workflows/check.yml/badge.svg?branch=$branch)]($repo/actions/workflows/check.yml)　**$count 项技能** · **$case_count 个案例**

[在线图解]($pages/) · [技能](#技能速查) · [安装](#安装到-codex) · [巡检](#每日巡检) · [更新](CHANGELOG.md)

</div>

**想看懂一个模型？** [打开案例](#模型图解)，沿源码看张量怎么流动、缓存何时复用，无需安装。

**想分析自己的模型？** 把下面这句话发给 Codex，安装后就能从源码追到实测日志。

> 克隆 GitHub 仓库 `$owner/$name`，核对环境，保留已有配置，安装缺失的技能并离线验证，列出未验证项。

## 模型图解

**Vidu S3 生成第二段视频时，能看到多少历史？** 看第二张图的 Hist V C1 和 Hist A C1，上一段的视频和音频已进入历史缓存。彩色格表示本次 Attention 可以读取对应的 Key，灰格表示不读取。

| 第一个 Chunk | 第二个 Chunk |
|:---:|:---:|
| [![Vidu S3 首段的注意力掩码](assets/masks/vi-attn-mask-2.svg)]($pages/reports/Vidu-S3.html#mask) | [![Vidu S3 后续段的注意力掩码](assets/masks/vi-attn-mask-4.svg)]($pages/reports/Vidu-S3.html#mask) |

[切换执行阶段 ↗]($pages/reports/Vidu-S3.html#mask)　·　[在 GitHub 阅读](read/README.md)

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

## 安装到 Codex

准备 Git 和 Python 3.11+。完整离线验证需要 PyYAML。只读在线图解无需安装技能或插件。

<details>
<summary><b>手动安装</b>　先预览，再建立技能目录链接</summary>

```bash
git clone $repo.git
cd $name
python -B tools/infra.py install
python -B tools/infra.py install --apply
python -m pip install PyYAML
python -B tools/infra.py verify
```

只装部分技能时，在两条安装命令后都追加 `--skill model-architecture` 等参数，多选可重复使用。保留这份克隆，重新加载技能。已有独立安装时先对比，安装器不会覆盖。

[迁移与卸载](docs/operations.md#安装与迁移) · [验证与回滚](docs/operations.md#验证与发布)

</details>

<details>
<summary><b>按需接入</b>　外部工具与硬件支持</summary>

$deps

源码解析、权重统计和已有日志对账可离线完成。设备巡检与保活目前适配昇腾。A2、A3、A5 分别核实目标 SoC、工具版本和指令支持。其他设备使用已验证的通用功能。

</details>

## 每日巡检

默认使用北京时间。每项任务可单独启停、调整时间和接收窗口。安装技能后，仍需在客户端[配置调度](docs/operations.md#独立巡检)。

| 功能 | 默认时间 | 汇报内容 |
|:---|:---|:---|
$tasks

通用问题可在发现时修复，巡检再复核效果。新增功能同步维护首页，验证后从主端发布到 GitHub。[查看维护流程](docs/operations.md#同步首页)
