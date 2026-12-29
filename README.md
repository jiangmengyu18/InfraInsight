<!-- Generated with python -B tools/infra.py docs. Edit tools/README.template.md and infra.json. -->
<div align="center">

[![InfraInsight · AI 推理工程技能集](assets/cover.svg)](https://jiangmengyu18.github.io/InfraInsight/)

[![CI](https://github.com/jiangmengyu18/InfraInsight/actions/workflows/check.yml/badge.svg?branch=main)](https://github.com/jiangmengyu18/InfraInsight/actions/workflows/check.yml)　**5 项技能** · **5 个案例**

[一键安装](#一键安装) · [技能速查](#技能速查) · [模型图解](#模型图解) · [每日巡检](#每日巡检) · [最近更新](#最近更新)

</div>

## 一键安装

把下面这句话发给 Codex。

```text
帮我安装 https://github.com/jiangmengyu18/InfraInsight
```

Codex 会检查环境、安装技能、按授权配置插件并汇报验证结果。[高级安装与配置](docs/operations.md#一键安装)

## 技能速查

每项技能可单独使用，也可在同一窗口组合使用。

| 技能 | 可以直接这样问 | 你会得到 |
|:---|:---|:---|
| [模型结构分析](.agents/skills/model-architecture/SKILL.md) | Vidu S3 生成下一段视频时，哪些 KV 会被复用？ | 分阶段执行图、张量形状和缓存读写路径 |
| [模型建模](.agents/skills/inference-modeling/SKILL.md) | 用这份 Trace 核对预测时延，哪个 Rank 在等通信？ | 各 Rank 的耗时、预测与实测差异、缺失的证据 |
| [服务器管理](.agents/skills/server-management/SKILL.md) | 哪台机器有连续四张空闲卡？只查询。 | 空闲卡组、占用情况、本人容器和工作目录 |
| [AI 前沿追踪](.agents/skills/ai-frontier/SKILL.md) | 今天有哪些 GPU 推理算子值得在 NPU 上验证？ | 原始链接、测试条件和适用硬件 |
| [Agent 插件管理](.agents/skills/codex-plugin-maintenance/SKILL.md) | 检查插件更新，最近有哪些误调或重复调用？ | 插件可用性、已验证的改进和待复核项 |

开发计划 · [模型性能优化](roadmap/model-optimization/README.md)（规划中）

## 模型图解

从源码看模型架构、张量形状和执行路径。点击模型名打开交互式结构总图，无需安装。

[在线浏览全部模型图解 ↗](https://jiangmengyu18.github.io/InfraInsight/)

| 交互案例 | 从一个问题开始 |
|:---|:---|
| [HunyuanImage 3.0](https://jiangmengyu18.github.io/InfraInsight/reports/HunyuanImage-3.0.html#hy-series) | 从 AR 切到 DiT，哪些文本和 KV 会留给图像生成？ |
| [LingBot-World v2](https://jiangmengyu18.github.io/InfraInsight/reports/LingBot-World-v2.html#lb-series) | 滑动窗口前进时，哪些 Clean KV 会被写回？ |
| [MAGI-2](https://jiangmengyu18.github.io/InfraInsight/reports/MAGI-2.html#mg-series) | 首帧与参考素材如何进入同一序列？16 个 MoE Head 怎样选专家？ |
| [MiniCPM-o 5.5](https://jiangmengyu18.github.io/InfraInsight/reports/MiniCPM-o-5.5.html#cp-series) | 实时对话何时从听切到说？工具调用发生在哪一步？ |
| [Vidu S3](https://jiangmengyu18.github.io/InfraInsight/reports/Vidu-S3.html#vi-series) | 切换 Chunk，比较 Avatar 和 Editing 对 KV 的复用。 |

## 每日巡检

默认使用北京时间。每项任务可单独启停、调整时间和接收窗口。由客户端[配置调度](docs/operations.md#独立巡检)。

| 功能 | 默认时间 | 汇报内容 |
|:---|:---|:---|
| Agent 插件管理 | 00:00 | 复核增量反馈和修复效果，升级插件，验证自主改进 |
| 服务器管理 | 00:00 | 核实占用、容器和保活进程。新机首次保活须手动启动 |
| AI 前沿追踪 | 08:00、13:00、17:00 | 优先核实 Codex 额度恢复动态，跟踪推理技术，末轮汇总 |

## 最近更新

<!-- updates: 2026-12-29 -->

| 日期 | 功能 | 更新内容 |
|:---|:---|:---|
| 2026-12-29 | 模型图解 | 更新 MAGI-2 正式版，核对 482B 权重、16 步音视频联合生成和三类输入的可见范围。 |
| 2026-12-29 | 一键安装 | 向 Codex 发送一句指令即可安装全部技能，保留已有配置。 |
| 2026-12-29 | Agent 插件管理 | 巡检主动排查误调和重复调用，跟踪修复效果。新功能须通过自主优化检查。 |
| 2026-12-29 | 模型建模 | 只在使用 TensorCast 时获取 msModeling，分析已有日志无需下载源码。 |
| 2026-12-29 | AI 前沿追踪 | 支持分时追踪 GPU 和 NPU 推理进展，优先核实 Codex 额度恢复动态。 |
| 2026-12-29 | 服务器管理 | 多人可按系统权限共管保活服务，个人工作目录和容器偏好分别保留。 |
| 2026-12-28 | 服务器管理 | 容器重启后可按授权恢复模型的只读挂载，默认关闭。 |
| 2026-12-27 | Agent 插件管理 | CANNBot 新增分布式性能分析和 CATLASS Python 通信算子工作流。 |

[查看完整更新记录 →](CHANGELOG.md)
