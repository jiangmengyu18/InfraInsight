<!-- Generated with python -B tools/infra.py docs. Edit tools/README.template.md and infra.json. -->
<div align="center">

[![InfraInsight · AI 推理工程技能集](assets/cover.svg)](https://jiangmengyu18.github.io/InfraInsight/)

[![CI](https://github.com/jiangmengyu18/InfraInsight/actions/workflows/check.yml/badge.svg?branch=main)](https://github.com/jiangmengyu18/InfraInsight/actions/workflows/check.yml)　**5 项技能** · **5 个案例**

[在线图解](https://jiangmengyu18.github.io/InfraInsight/) · [技能](#技能速查) · [安装](#安装到-codex) · [巡检](#每日巡检) · [更新](CHANGELOG.md)

</div>

**想看懂一个模型？** [打开案例](#模型图解)，沿源码看张量怎么流动、缓存何时复用，无需安装。

**想分析自己的模型？** 把下面这句话发给 Codex，安装后就能从源码追到实测日志。

> 克隆 GitHub 仓库 `jiangmengyu18/InfraInsight`，核对环境，保留已有配置，安装缺失的技能并离线验证，列出未验证项。

## 模型图解

**Vidu S3 生成第二段视频时，能看到多少历史？** 看第二张图的 Hist V C1 和 Hist A C1，上一段的视频和音频已进入历史缓存。彩色格表示本次 Attention 可以读取对应的 Key，灰格表示不读取。

| 第一个 Chunk | 第二个 Chunk |
|:---:|:---:|
| [![Vidu S3 首段的注意力掩码](assets/masks/vi-attn-mask-2.svg)](https://jiangmengyu18.github.io/InfraInsight/reports/Vidu-S3.html#mask) | [![Vidu S3 后续段的注意力掩码](assets/masks/vi-attn-mask-4.svg)](https://jiangmengyu18.github.io/InfraInsight/reports/Vidu-S3.html#mask) |

[切换执行阶段 ↗](https://jiangmengyu18.github.io/InfraInsight/reports/Vidu-S3.html#mask)　·　[在 GitHub 阅读](read/README.md)

| 交互案例 | 从一个问题开始 |
|:---|:---|
| [HunyuanImage 3.0](https://jiangmengyu18.github.io/InfraInsight/reports/HunyuanImage-3.0.html#mask) | 从 AR 切到 DiT，哪些文本和 KV 会留给图像生成？ |
| [LingBot-World v2](https://jiangmengyu18.github.io/InfraInsight/reports/LingBot-World-v2.html#mask) | 滑动窗口前进时，哪些 Clean KV 会被写回？ |
| [MAGI-2](https://jiangmengyu18.github.io/InfraInsight/reports/MAGI-2.html#mask) | 音频与视频怎样联合生成？两路 CFG 如何隔离？ |
| [MiniCPM-o 5.5](https://jiangmengyu18.github.io/InfraInsight/reports/MiniCPM-o-5.5.html#timeline) | 实时对话何时从听切到说？工具调用发生在哪一步？ |
| [Vidu S3](https://jiangmengyu18.github.io/InfraInsight/reports/Vidu-S3.html#mask) | 切换 Chunk，比较 Avatar 和 Editing 对 KV 的复用。 |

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

## 安装到 Codex

准备 Git 和 Python 3.11+。完整离线验证需要 PyYAML。只读在线图解无需安装技能或插件。

<details>
<summary><b>手动安装</b>　先预览，再建立技能目录链接</summary>

```bash
git clone https://github.com/jiangmengyu18/InfraInsight.git
cd InfraInsight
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

- [MindIE-Agent](https://gitcode.com/Ascend/MindIE-Agent)　在已授权的昇腾环境远程执行任务、记录实验
- [CANNBot](https://gitcode.com/cann/cannbot)　开发、排查和优化昇腾算子
- [msModeling](https://gitcode.com/Ascend/msmodeling)　用 TensorCast 预测推理时延、建模通信并校准参数

源码解析、权重统计和已有日志对账可离线完成。设备巡检与保活目前适配昇腾。A2、A3、A5 分别核实目标 SoC、工具版本和指令支持。其他设备使用已验证的通用功能。

</details>

## 每日巡检

默认使用北京时间。每项任务可单独启停、调整时间和接收窗口。安装技能后，仍需在客户端[配置调度](docs/operations.md#独立巡检)。

| 功能 | 默认时间 | 汇报内容 |
|:---|:---|:---|
| Agent 插件管理 | 00:00 | 复核新增反馈，升级并验证插件，检查首页同步 |
| 服务器管理 | 00:00 | 核实占用、容器和保活进程。新机首次保活须手动启动 |
| AI 前沿追踪 | 08:00、13:00、17:00 | 优先核实 Codex 额度恢复动态，跟踪推理技术，末轮汇总 |

通用问题可在发现时修复，巡检再复核效果。新增功能同步维护首页，验证后从主端发布到 GitHub。[查看维护流程](docs/operations.md#同步首页)
