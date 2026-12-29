<div align="center">

# InfraInsight

**从模型结构到推理性能，沿源码、预测和实测定位瓶颈。**

[在线阅读](https://jiangmengyu18.github.io/InfraInsight/) · [快速开始](#快速开始) · [模型案例](#模型案例) · [维护与迁移](docs/operations.md)

</div>

在任意窗口用自然语言组合已安装的 Skill。可以只读一张架构图，也可以从源码追到某次 Attention 调用，再用相同输入和硬件配置核对建模结果。

<!-- skills:start -->
| 功能 | 使用示例 |
|---|---|
| [Agent 插件管理](.agents/skills/codex-plugin-maintenance/SKILL.md) | 检查插件更新，找出最近重复调用的工具。 |
| [服务器管理](.agents/skills/server-management/SKILL.md) | 只读查看可用设备和本人容器，不启动服务。 |
| [模型结构分析](.agents/skills/model-architecture/SKILL.md) | 沿源码解释 Vidu-S3 的 KV Cache，按阶段画出每次 Attention 的 Mask。 |
| [模型建模](.agents/skills/inference-modeling/SKILL.md) | 按 Rank 汇总实测数据，解释通信建模与实际时延的差异。 |
| [AI 前沿追踪](.agents/skills/ai-frontier/SKILL.md) | 查 Codex 额度恢复信息，汇总 GPU 和 NPU 推理新进展。 |
| [模型性能优化](roadmap/model-optimization/README.md) | 规划中，仅占位。 |
<!-- skills:end -->

## 能力协同

```mermaid
flowchart LR
  A[自然语言任务] --> B[插件管理与路由]
  B --> C[服务器管理]
  B --> D[模型结构分析]
  B --> E[模型建模]
  D -->|形状与调用次数| E
  C -->|目标环境| E
  D --> F[在线结构案例]
  E --> G[本地预测与实测对账]
```

## 模型案例

| 在线报告 | 推荐从这里看 |
|---|---|
| [HunyuanImage-3.0](https://jiangmengyu18.github.io/InfraInsight/reports/HunyuanImage-3.0.html#mask) | 对照 AR Prefill、Decode 与 DiT，追踪文本和 KV 如何交接 |
| [MiniCPM-o 5.5](https://jiangmengyu18.github.io/InfraInsight/reports/MiniCPM-o-5.5.html#timeline) | 沿实时会话跟踪 Listen、Speak、工具调用与语音生成 |
| [Vidu-S3](https://jiangmengyu18.github.io/InfraInsight/reports/Vidu-S3.html#mask) | 切换 Chunk，比较 Avatar 与 Editing 的分路 KV |
| [MAGI-2](https://jiangmengyu18.github.io/InfraInsight/reports/MAGI-2.html#mask) | 查看音视频联合生成、MoE 和双路 CFG 隔离 |
| [LingBot-World v2](https://jiangmengyu18.github.io/InfraInsight/reports/LingBot-World-v2.html#mask) | 推演 Clean KV 写回和滑动窗口 |

点击架构图里的 Attention 节点，按阶段切换 Token 级 Mask。每次调用独立展示，序列顺序与源码一致。

## 快速开始

只看报告可直接打开上面的链接。使用 Codex 时，可将下面这句话发给 Agent。

> 克隆 https://github.com/jiangmengyu18/InfraInsight ，检查现有 Skill 和可用环境，安装缺失功能，执行离线验证。保留已有配置，列出还未验证的功能。

也可在本地执行以下命令。先预览，再创建指向仓库的技能目录链接，保留这份克隆。

```bash
git clone https://github.com/jiangmengyu18/InfraInsight.git
cd InfraInsight
python -B tools/infra.py install
python -B tools/infra.py install --apply
python -B tools/infra.py verify
```

按需安装可追加 `--skill model-architecture` 等参数，多选时重复该参数。重新加载技能后即可使用。已有独立安装时先对比并迁移，安装器不会覆盖。环境准备、卸载及每日任务见[操作指南](docs/operations.md)。

## 一次任务如何组合能力

> 对照 HunyuanImage 的首步和稳态，解释时延差异。只用已有数据，不启动实验。

1. 结构分析提取各阶段的形状、调用次数和缓存变化。
2. 建模在指定目标设备上估算计算、访存与通信开销。
3. 实测分析按相同输入和计时范围对账，分别标注预测值、实测值和缺失证据。算子耗时之和不能直接替代端到端时延。

## 按需使用的外部工具

| 工具 | 何时使用 |
|---|---|
| MindIE-Agent | 在已授权的昇腾环境执行远程任务、记录实验 |
| CANNBot | 分析和优化昇腾算子 |
| [msModeling / TensorCast](https://gitcode.com/Ascend/msmodeling) | 推理性能预测、通信建模与校准 |

## 硬件与验证范围

源码解析、权重统计、日志汇总和对账计算可以离线运行。设备巡检和保活目前提供昇腾适配。A2、A3、A5 按具体目标、工具版本及指令支持分别核验。尚未验证的组合不推断为可用。其他平台可使用通用分析功能，专用服务适配待扩展。

## 更新与反馈

插件管理和服务器管理默认分别于北京时间 00:00 巡检。AI 前沿追踪每天 08:00、13:00、17:00 增量汇报，优先核对 Codex 额度恢复，末轮附当日小结。每项任务可单独调整时间、启停和接收窗口，可共用窗口。详见[独立巡检](docs/operations.md#独立巡检)。外部代码仓仅在使用时同步，通用改进验证后发布，私人数据留在本地。

## 最新动态

整合服务器管理、模型建模与插件管理。在线案例仅展示模型结构和执行路径，预测和实测结果保存在本地。

| 更新日期 | 模型 | 分析内容 |
| :--- | :--- | :--- |
| 2026-12-26 | [MiniCPM-o 5.5](https://jiangmengyu18.github.io/InfraInsight/reports/MiniCPM-o-5.5.html) | 基于 vLLM 与 Omni 两个 PR 分析混合层、Canvas M-RoPE 和流式语音，权重规格待核验 |
| 2026-12-24 | 分阶段 FA Mask | [HunyuanImage-3.0](https://jiangmengyu18.github.io/InfraInsight/reports/HunyuanImage-3.0.html#mask) 的 AR 与 DiT、[Vidu-S3](https://jiangmengyu18.github.io/InfraInsight/reports/Vidu-S3.html#mask) 的分路 KV、[MAGI-2](https://jiangmengyu18.github.io/InfraInsight/reports/MAGI-2.html#mask) 的 CFG 隔离、[LingBot-World v2](https://jiangmengyu18.github.io/InfraInsight/reports/LingBot-World-v2.html#mask) 的滑动窗口。点击架构图中的 Attention 节点，按执行阶段切换 Token 矩阵 |
| 2026-12-18 | [MAGI-2](https://jiangmengyu18.github.io/InfraInsight/reports/MAGI-2.html) | Preview 音视频联合生成、4 路 mHC、12 头 Multi-Head MoE 与双路 CFG |
| 2026-12-18 | [LingBot-World v2](https://jiangmengyu18.github.io/InfraInsight/reports/LingBot-World-v2.html) | 相机轨迹控制、4 步 DMD、Clean KV 写回及 18 个 Latent Frame 的窗口推演 |
| 2026-12-18 | [Vidu S3](https://jiangmengyu18.github.io/InfraInsight/reports/Vidu-S3.html) | 统一图表张量名，前置核心权重，对比 Avatar 与 Editing 的跨 Chunk KV Cache |
| 2026-12-18 | [HunyuanImage 3.0](https://jiangmengyu18.github.io/InfraInsight/reports/HunyuanImage-3.0.html) | 补充 AR Prefill、逐 token Decode及 AR → DiT 文本与 KV 交接，按图核对核心权重 |
