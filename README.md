<!-- Generated with python -B tools/infra.py docs. Edit tools/README.template.md and infra.json. -->
<div align="center">

[![InfraInsight · AI 推理工程技能集](assets/cover.svg)](https://jiangmengyu18.github.io/InfraInsight/)

[![CI](https://github.com/jiangmengyu18/InfraInsight/actions/workflows/check.yml/badge.svg?branch=main)](https://github.com/jiangmengyu18/InfraInsight/actions/workflows/check.yml)　**5 项技能** · **5 个案例**

[一键安装](#一键安装) · [技能速查](#技能速查) · [模型图解](#模型图解) · [每日巡检](#每日巡检) · [更新](CHANGELOG.md)

</div>

用 Codex 从源码读懂模型，用实测日志核对性能预测。只想看模型结构？[直接打开交互图解 ↗](https://jiangmengyu18.github.io/InfraInsight/)，无需安装。

## 一键安装

**推荐 · 把下面这段话发给 Codex**

```text
请安装或复用 GitHub 仓库
jiangmengyu18/InfraInsight
按 docs/operations.md 的一键安装流程
安装全部技能，合并规则，保留已有配置。
检查并补齐 MindIE-Agent 和 CANNBot。
恢复已授权的巡检，按需获取 msModeling。
逐项汇报验证结果和待配置项。
```

**安装后**，保留仓库，重新加载技能。在新窗口试一句「列出已安装的 InfraInsight 技能，只检查本地入口，不连接服务器」。

<details>
<summary><b>终端一键安装</b>　Windows · Linux · macOS</summary>

准备 Git、Python 3.11+，在打算长期保留仓库的目录执行。选对应系统的一行即可。

**Windows PowerShell**

```powershell
git clone https://github.com/jiangmengyu18/InfraInsight.git; if ($LASTEXITCODE -eq 0) { python -B ./InfraInsight/tools/infra.py setup }
```

**Linux / macOS**

```bash
git clone https://github.com/jiangmengyu18/InfraInsight.git && python3 -B ./InfraInsight/tools/infra.py setup
```

已有仓库时，在仓库根目录运行 `python -B tools/infra.py setup`，Linux 和 macOS 用 `python3`。只装一项可追加 `--skill model-architecture`，多项可重复追加。部分安装保留原有全局规则。

终端会验证技能、建立链接，全量安装还会合并全局规则。缺少 PyYAML 时使用独立环境安装。看到「本地安装完成」后，可将上方指令发给 Codex 继续核验插件、恢复已授权的调度。

[环境要求与常见问题](docs/operations.md#安装排障) · [更新与卸载](docs/operations.md#安装与迁移)

</details>

<details>
<summary><b>安装范围</b>　外部插件与硬件支持</summary>

- [MindIE-Agent](https://gitcode.com/Ascend/MindIE-Agent)　在已授权的昇腾环境执行远程任务、记录实验
- [CANNBot](https://gitcode.com/cann/cannbot)　开发、排查和优化昇腾算子，保留 Ascend910 和 Ascend950 两套配置
- [msModeling](https://gitcode.com/Ascend/msmodeling)　首次调用 TensorCast 时按需获取，后续使用前同步源码

Agent 会先检查现有安装，只在客户端兼容、来源可信且获授权时补齐缺项。读取已有日志、统计权重和离线验证无需下载 msModeling。设备巡检与保活目前适配昇腾，A2、A3、A5 分别核实。

</details>

## 模型图解

点击模型名进入结构总图。也可浏览[全部交互案例 ↗](https://jiangmengyu18.github.io/InfraInsight/)或在 [GitHub 阅读](read/README.md)。

| 交互案例 | 从一个问题开始 |
|:---|:---|
| [HunyuanImage 3.0](https://jiangmengyu18.github.io/InfraInsight/reports/HunyuanImage-3.0.html#hy-series) | 从 AR 切到 DiT，哪些文本和 KV 会留给图像生成？ |
| [LingBot-World v2](https://jiangmengyu18.github.io/InfraInsight/reports/LingBot-World-v2.html#lb-series) | 滑动窗口前进时，哪些 Clean KV 会被写回？ |
| [MAGI-2](https://jiangmengyu18.github.io/InfraInsight/reports/MAGI-2.html#mg-series) | 音频与视频怎样联合生成？两路 CFG 如何隔离？ |
| [MiniCPM-o 5.5](https://jiangmengyu18.github.io/InfraInsight/reports/MiniCPM-o-5.5.html#cp-series) | 实时对话何时从听切到说？工具调用发生在哪一步？ |
| [Vidu S3](https://jiangmengyu18.github.io/InfraInsight/reports/Vidu-S3.html#vi-series) | 切换 Chunk，比较 Avatar 和 Editing 对 KV 的复用。 |

## 技能速查

每项技能都能独立使用。也可以在同一个窗口串起多个步骤，共用已核实的模型版本、输入形状和硬件配置。

| 技能 | 可以直接这样问 | 你会得到 |
|:---|:---|:---|
| [模型结构分析](.agents/skills/model-architecture/SKILL.md) | Vidu S3 生成下一段视频时，哪些 KV 会被复用？ | 分阶段执行图、张量形状和缓存读写路径 |
| [模型建模](.agents/skills/inference-modeling/SKILL.md) | 用这份 Trace 核对预测时延，哪个 Rank 在等通信？ | 各 Rank 的耗时、预测与实测差异、缺失的证据 |
| [服务器管理](.agents/skills/server-management/SKILL.md) | 哪台机器有连续四张空闲卡？只查询。 | 空闲卡组、占用情况、本人容器和工作目录 |
| [AI 前沿追踪](.agents/skills/ai-frontier/SKILL.md) | 今天有哪些 GPU 推理算子值得在 NPU 上验证？ | 原始链接、测试条件和适用硬件 |
| [Agent 插件管理](.agents/skills/codex-plugin-maintenance/SKILL.md) | 检查插件更新，哪些已安装，哪些现在能调用？ | 升级结果、可用性验证和待处理冲突 |

开发计划 · [模型性能优化](roadmap/model-optimization/README.md)（规划中）

<details>
<summary><b>组合示例</b>　HunyuanImage 从文本切到图像时，为什么第一步更慢？</summary>

> 请结合源码和我给的 Trace，对比去噪首步与后续步骤。只用已有数据，不启动实验。

先查文本阶段留下的 KV 能否复用，再按相同的输入和计时范围比较计算、访存与通信开销。分别列出源码依据、预测值和实测值。缺少逐步计时就标明缺口，避免把算子耗时之和当成端到端时延。

```mermaid
flowchart LR
  Q["按任务选择，可组合"]
  Q --> S0["模型结构分析"]
  Q --> S1["模型建模"]
  Q --> S2["服务器管理"]
  Q --> S3["AI 前沿追踪"]
  Q --> S4["Agent 插件管理"]
```

公开图解只展示模型结构和执行路径。日志、预测、实测和私人配置保留在本地。

</details>

## 每日巡检

默认使用北京时间。每项任务可单独启停、调整时间和接收窗口。由客户端[配置调度](docs/operations.md#独立巡检)。

| 功能 | 默认时间 | 汇报内容 |
|:---|:---|:---|
| Agent 插件管理 | 00:00 | 复核新增反馈，升级并验证插件，检查首页同步 |
| 服务器管理 | 00:00 | 核实占用、容器和保活进程。新机首次保活须手动启动 |
| AI 前沿追踪 | 08:00、13:00、17:00 | 优先核实 Codex 额度恢复动态，跟踪推理技术，末轮汇总 |

通用问题可在发现时修复，巡检再复核效果。新增功能同步维护首页，验证后从主端发布到 GitHub。[查看维护流程](docs/operations.md#同步首页)
