# InfraInsight · 模型结构分析

选择模型进入报告。点击结构图可查看原图，图下附有 Mermaid 源码。

## [HunyuanImage 3.0 →](HunyuanImage-3.0.md)

HunyuanImage 3.0 采用统一的 MoE Backbone，AR 生成文本，DiT 生成图像。前缀匹配时，DiT 可复用 AR 的 KV Cache。Instruct-Distil 推荐使用 8 步去噪。

## [LingBot-World v2 →](LingBot-World-v2.md)

LingBot-World v2 根据首张图像、文本与相机轨迹生成可交互视频。每个 AR Block 生成 3 个 Latent Frame，执行 4 次 DMD 更新，默认另做一次 t=0 前向，把干净结果写入 KV Cache。

## [MAGI-2 →](MAGI-2.md)

MAGI-2 Preview 在同一条序列里联合预测视频与音频。4 路 mHC 保留残差状态，12 个 MoE Head 分别路由。一次请求生成 10 秒视频和双声道音频。

## [MiniCPM-o 5.5 →](MiniCPM-o-5.5.md)

MiniCPM-o 5.5 以 35B-A3B MoE 处理交错的语音、画面和文本。每个 Unit 决定 Listen 或 Speak，Talker 与 Code2Wav 将可朗读内容逐段合成为 24 kHz 语音。

## [Vidu S3 →](Vidu-S3.md)

Vidu S3 按 Chunk 自回归生成视频，跨 Chunk 复用 KV Cache。Backbone 在低分辨率下去噪，Refiner 提升空间分辨率，LightVAE 逐 Chunk 解码并流式输出。
