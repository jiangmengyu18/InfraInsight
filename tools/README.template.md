<!-- Generated with python -B tools/infra.py docs. Edit tools/README.template.md and infra.json. -->
<div align="center">

[![${name} · AI 推理工程技能集](assets/cover.svg)]($pages/)

[![CI]($repo/actions/workflows/check.yml/badge.svg?branch=$branch)]($repo/actions/workflows/check.yml)　**$count 项技能** · **$case_count 个案例**

[一键安装](#一键安装) · [技能速查](#技能速查) · [模型图解](#模型图解) · [每日巡检](#每日巡检) · [最近更新](#最近更新)

</div>

## 一键安装

把下面这句话发给 Codex。

```text
帮我安装 $repo
```

Codex 会检查环境、安装技能、按授权配置插件并汇报验证结果。[高级安装与配置](docs/operations.md#一键安装)

## 技能速查

每项技能可单独使用，也可在同一窗口组合使用。

| 技能 | 可以直接这样问 | 你会得到 |
|:---|:---|:---|
$skills

开发计划 · $roadmap（规划中）

## 模型图解

从源码看模型架构、张量形状和执行路径。点击模型名打开交互式结构总图，无需安装。

[在线浏览全部模型图解 ↗]($pages/)

| 交互案例 | 从一个问题开始 |
|:---|:---|
$reports

## 每日巡检

默认使用北京时间。每项任务可单独启停、调整时间和接收窗口。由客户端[配置调度](docs/operations.md#独立巡检)。

| 功能 | 默认时间 | 汇报内容 |
|:---|:---|:---|
$tasks

## 最近更新

$updates

[查看完整更新记录 →](CHANGELOG.md)
