# 项目更新

## 重要更新

| 日期 | 功能 | 更新内容 |
|:---|:---|:---|
| 2026-12-30 | Agent 插件管理 | 远程精选插件交由客户端更新，巡检只在实际使用受影响时提醒。 |
| 2026-12-29 | 模型图解 | 更新 MAGI-2 正式版，核对 482B 权重、16 步音视频联合生成和三类输入的可见范围。 |
| 2026-12-29 | 一键安装 | 向 Codex 发送一句指令即可安装全部技能，保留已有配置。 |
| 2026-12-29 | Agent 插件管理 | 巡检主动排查误调和重复调用，跟踪修复效果。新功能须通过自主优化检查。 |
| 2026-12-29 | 模型建模 | 只在使用 TensorCast 时获取 msModeling，分析已有日志无需下载源码。 |
| 2026-12-29 | AI 前沿追踪 | 支持分时追踪 GPU 和 NPU 推理进展，优先核实 Codex 额度恢复动态。 |
| 2026-12-29 | 服务器管理 | 多人可按系统权限共管保活服务，个人工作目录和容器偏好分别保留。 |
| 2026-12-28 | 服务器管理 | 容器重启后可按授权恢复模型的只读挂载，默认关闭。 |
| 2026-12-27 | Agent 插件管理 | CANNBot 新增分布式性能分析和 CATLASS Python 通信算子工作流。 |
| 2026-12-26 | 模型图解 | 新增 MiniCPM-o 5.5，沿时间线查看听说切换、工具调用和流式语音生成。 |
| 2026-12-25 | 跨窗口协作 | 同一客户端可复用已核实的分析结果，并按文件协调并行修改。 |
| 2026-12-25 | 模型建模 | 合并性能预测与实测分析，线上图解只展示模型结构和执行路径。 |

## 维护记录

- 2026-12-29　新增 PyPTO 框架排障入口。插件巡检检查技能和案例是否漏登，并复核新增功能的反馈、指标、回退条件与回归用例。
- [插件维护版本记录](.agents/skills/codex-plugin-maintenance/CHANGELOG.md)
- 2026-12-29　[高级安装与配置](docs/operations.md#一键安装)收录各平台终端命令、依赖和排障步骤。增加首次安装、重复执行与选择安装测试。
- 2026-12-29　首页从技能清单、报告、巡检配置和重要更新生成。新增一致性检查，图解入口直达结构总图。
- 2026-12-29　插件管理、服务器管理和前沿追踪支持独立调度。

## 模型案例

整合服务器管理、模型建模与插件管理。在线案例仅展示模型结构和执行路径，预测和实测结果保存在本地。

| 更新日期 | 模型 | 分析内容 |
| :--- | :--- | :--- |
| 2026-12-26 | [MiniCPM-o 5.5](reports/MiniCPM-o-5.5.html) | 基于 vLLM 与 Omni 两个 PR 分析混合层、Canvas M-RoPE 和流式语音，权重规格待核验 |
| 2026-12-24 | 分阶段 FA Mask | [HunyuanImage-3.0](reports/HunyuanImage-3.0.html#mask) 的 AR 与 DiT、[Vidu-S3](reports/Vidu-S3.html#mask) 的分路 KV、MAGI-2 Preview 的 CFG 隔离、[LingBot-World v2](reports/LingBot-World-v2.html#mask) 的滑动窗口。点击架构图中的 Attention 节点，按执行阶段切换 Token 矩阵 |
| 2026-12-18 | MAGI-2 Preview | 音视频联合生成、4 路 mHC、12 头 Multi-Head MoE 与双路 CFG |
| 2026-12-18 | [LingBot-World v2](reports/LingBot-World-v2.html) | 相机轨迹控制、4 步 DMD、Clean KV 写回及 18 个 Latent Frame 的窗口推演 |
| 2026-12-18 | [Vidu S3](reports/Vidu-S3.html) | 统一图表张量名，前置核心权重，对比 Avatar 与 Editing 的跨 Chunk KV Cache |
| 2026-12-18 | [HunyuanImage 3.0](reports/HunyuanImage-3.0.html) | 补充 AR Prefill、逐 token Decode及 AR → DiT 文本与 KV 交接，按图核对核心权重 |
