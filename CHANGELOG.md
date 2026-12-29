# 项目更新

- 首页安装简化为一句话，终端命令、依赖与排障移至[高级安装与配置](docs/operations.md#一键安装)。
- 新增 Agent 与终端一键安装指南、按需获取 msModeling 的工具，以及安装与重复执行测试。首页模型图解只列案例和阅读入口。
- 首页按技能清单、模型报告和巡检配置生成。新增文档一致性检查和交互图解入口。
- 增加 AI 前沿追踪，支持各功能独立调度。
- [插件维护记录](.agents/skills/codex-plugin-maintenance/CHANGELOG.md)

## 模型案例

整合服务器管理、模型建模与插件管理。在线案例仅展示模型结构和执行路径，预测和实测结果保存在本地。

| 更新日期 | 模型 | 分析内容 |
| :--- | :--- | :--- |
| 2026-12-26 | [MiniCPM-o 5.5](reports/MiniCPM-o-5.5.html) | 基于 vLLM 与 Omni 两个 PR 分析混合层、Canvas M-RoPE 和流式语音，权重规格待核验 |
| 2026-12-24 | 分阶段 FA Mask | [HunyuanImage-3.0](reports/HunyuanImage-3.0.html#mask) 的 AR 与 DiT、[Vidu-S3](reports/Vidu-S3.html#mask) 的分路 KV、[MAGI-2](reports/MAGI-2.html#mask) 的 CFG 隔离、[LingBot-World v2](reports/LingBot-World-v2.html#mask) 的滑动窗口。点击架构图中的 Attention 节点，按执行阶段切换 Token 矩阵 |
| 2026-12-18 | [MAGI-2](reports/MAGI-2.html) | Preview 音视频联合生成、4 路 mHC、12 头 Multi-Head MoE 与双路 CFG |
| 2026-12-18 | [LingBot-World v2](reports/LingBot-World-v2.html) | 相机轨迹控制、4 步 DMD、Clean KV 写回及 18 个 Latent Frame 的窗口推演 |
| 2026-12-18 | [Vidu S3](reports/Vidu-S3.html) | 统一图表张量名，前置核心权重，对比 Avatar 与 Editing 的跨 Chunk KV Cache |
| 2026-12-18 | [HunyuanImage 3.0](reports/HunyuanImage-3.0.html) | 补充 AR Prefill、逐 token Decode及 AR → DiT 文本与 KV 交接，按图核对核心权重 |
