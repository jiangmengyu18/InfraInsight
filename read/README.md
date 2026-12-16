# InfraInsight · 模型架构与推理

选择模型进入报告。点击结构图可查看原图，图下附有 Mermaid 源码。

## [HunyuanImage 3.0 Instruct-Distil →](HunyuanImage-3.0-Instruct-Distil.md)

从 4096 个图像 token 追踪 32 层 MoE、SP4 与 VAE 解码。逐步查看 Cache-DiT 如何在 8 步调度中减少 62 次层计算。

## [Vidu S3 Avatar Pro →](Vidu-S3-Avatar-Pro.md)

从一张肖像到 25 帧视频，追踪三路注意力、29 层主干、KV 写入和四卡并行。对照首窗、后续窗口与历史上限。
