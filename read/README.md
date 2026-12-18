# InfraInsight · 模型架构与推理

选择模型进入报告。点击结构图可查看原图，图下附有 Mermaid 源码。

## [HunyuanImage 3.0 →](HunyuanImage-3.0.md)

HunyuanImage 3.0 采用统一的 MoE Backbone，AR 生成文本，DiT 生成图像。前缀匹配时，DiT 可复用 AR 的 KV Cache。Instruct-Distil 推荐使用 8 步去噪。

## [Vidu S3 →](Vidu-S3.md)

Vidu S3 按 Chunk 自回归生成视频，跨 Chunk 复用 KV Cache。Backbone 在低分辨率下去噪，Refiner 提升空间分辨率，LightVAE 逐 Chunk 解码并流式输出。
