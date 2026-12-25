<div align="center">

# InfraInsight

生成模型架构与推理分析

沿 Mermaid 架构图查看张量形状、权重布局、并行通信与 KV Cache，结合昇腾实测评估优化收益。

**[在线阅读 · jiangmengyu18.github.io/InfraInsight](https://jiangmengyu18.github.io/InfraInsight/)**

</div>

## 最新动态

| 更新日期 | 模型 | 分析内容 |
| :--- | :--- | :--- |
| 2026-12-24 | 分阶段 FA Mask | [HunyuanImage-3.0](https://jiangmengyu18.github.io/InfraInsight/reports/HunyuanImage-3.0.html#mask) 的 AR 与 DiT、[Vidu-S3](https://jiangmengyu18.github.io/InfraInsight/reports/Vidu-S3.html#mask) 的分路 KV、[MAGI-2](https://jiangmengyu18.github.io/InfraInsight/reports/MAGI-2.html#mask) 的 CFG 隔离、[LingBot-World v2](https://jiangmengyu18.github.io/InfraInsight/reports/LingBot-World-v2.html#mask) 的滑动窗口。点击架构图中的 Attention 节点，按执行阶段切换 Token 矩阵 |
| 2026-12-18 | [MAGI-2](https://jiangmengyu18.github.io/InfraInsight/reports/MAGI-2.html) | Preview 音视频联合生成、4 路 mHC、12 头 Multi-Head MoE 与双路 CFG |
| 2026-12-18 | [LingBot-World v2](https://jiangmengyu18.github.io/InfraInsight/reports/LingBot-World-v2.html) | 相机轨迹控制、4 步 DMD、Clean KV 写回及 18 个 Latent Frame 的窗口推演 |
| 2026-12-18 | [Vidu S3](https://jiangmengyu18.github.io/InfraInsight/reports/Vidu-S3.html) | 统一图表张量名，前置核心权重，对比 Avatar 与 Editing 的跨 Chunk KV Cache |
| 2026-12-18 | [HunyuanImage 3.0](https://jiangmengyu18.github.io/InfraInsight/reports/HunyuanImage-3.0.html) | 补充 AR Prefill、逐 token Decode及 AR → DiT 文本与 KV 交接，按图核对核心权重 |
