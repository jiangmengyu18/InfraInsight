[← 全部报告](README.md)

# Vidu S3

Vidu S3 按 Chunk 自回归生成视频，跨 Chunk 复用 KV Cache。Backbone 在低分辨率下去噪，Refiner 提升空间分辨率，LightVAE 逐 Chunk 解码并流式输出。

| 核心规格 | 配置 | 说明 |
| --- | --- | --- |
| [Pro 参数量](#weight-summary) | **132.79B / 125.02B** | Avatar / Editing |
| [Pro Backbone](#layer-spec) | **1 Dense + 28 MoE** | 29 Layers |
| [Pro MoE · 每层](#moe) | **Top-K = 8** | 256 Routed Experts · 0 Shared Experts |
| [Mini Backbone](#mini) | **24 Dense** | 24 Layers |

## 目录

- [0. 模型介绍与系列规格](#spec)
  - [0.1　视频与音频输出规格](#output-spec)
- [1. 整体架构与张量流](#path)
  - [1.1　模型整体架构](#architecture)
    - [1.1.1　Backbone 与 Refiner · 层数与专家规格](#layer-spec)
  - [1.2　模型参数与分模块权重分析](#core-weights)
    - [1.2.1　系列模型参数量与权重大小](#weight-summary)
    - [1.2.2　权重布局与逐层明细](#weights)
    - [1.2.3　Backbone 权重 Shape](#core-pro)
    - [1.2.4　Attention 权重 Shape](#attention-weights)
    - [1.2.5　MoE 路由与专家权重 Shape](#backbone-weights)
    - [1.2.6　Refiner 权重 Shape](#core-other)
    - [1.2.7　VAE 权重 Shape 与卷积参数](#video-vae)
  - [1.3　符号与数值对照 · 5 秒 Avatar Pro](#shape-example)
  - [1.4　流式与离线调度](#schedule)
  - [1.5　Avatar Pro · First Chunk 与 Subsequent Chunk](#avatar-stream)
    - [1.5.1　条件张量与投影](#projections)
    - [1.5.2　First Chunk 与 Subsequent Chunk 的张量布局](#tensor-layout)
  - [1.6　Editing Pro · First Chunk 与 Subsequent Chunk](#editing-stream)
  - [1.7　流式调度 · Refiner、解码与 AnchorLatent 更新](#refine-stream)
    - [1.7.1　有效 Video Frame 裁剪与 RGB24 输出](#frame-output)
- [2. 核心模块与推理机制](#modules)
  - [2.1　条件编码与视频编解码](#condition)
    - [2.1.1　T5Gemma 与文本投影](#text-projection)
    - [2.1.2　DAC 与 Wav2Vec2](#audio-encoding)
    - [2.1.3　Wan2.2 与 LightVAE](#video-codecs)
  - [2.2　Avatar Pro · Backbone](#block)
    - [2.2.1　PortraitPrefill · 肖像与条件写入](#portrait-prefill)
    - [2.2.2　DecodeChunk · 速度预测与 Euler 更新](#decode-chunk)
    - [2.2.3　First Chunk · CleanForward 与固定前缀写回](#steps)
    - [2.2.4　Subsequent Chunk · 音视频历史与滑动窗口](#kv-window)
    - [2.2.5　Chunk 索引 · 源码推演](#avatar-chunks)
    - [2.2.6　MoEBlock.avatar · 单层残差与 FFN](#moe-block)
    - [2.2.7　MoEAttention.avatar · 音视频分支与 FA Mask](#mask)
    - [2.2.8　RoPE · 视频三轴与音频时间轴](#positions)
    - [2.2.9　MoE · 专家路由与 TP4](#moe)
  - [2.3　Editing Pro · Backbone](#editing)
    - [2.3.1　Static Prefill · 静态条件与 FA Mask](#mask-edit)
    - [2.3.2　EditChunk · 两次前向与 FA Mask](#mask-target-pro)
    - [2.3.3　MoEBlock.editing · Target 与 Source 的残差和 FFN](#edit-moe-block)
    - [2.3.4　目标 KV 写回与滑动窗口](#edit-history)
    - [2.3.5　Chunk 索引 · 源码推演](#edit-chunks)
  - [2.4　Mini · 24 层 Dense Backbone](#mini)
    - [2.4.1　Avatar Mini · Conditions 与 Video FA Mask](#mask-mini)
    - [2.4.2　Editing Mini · Target 与 Source FA Mask](#mask-target-mini)
    - [2.4.3　Dense FFN](#mini-ffn)
  - [2.5　Refiner · Avatar 与 Editing](#refine)
    - [2.5.1　Refiner Forward · 单步更新与跨 Chunk 复用](#refine-forward)
    - [2.5.2　RefinerBlock · 视频分支与可选音频分支](#refiner-block)
    - [2.5.3　Joint Attention 与 FA Mask](#mask-refiner)
  - [2.6　Avatar 与 Editing · 推理机制对比](#inference-comparison)
- [3. 并行与数据流](#partition)
  - [3.1　并行策略与通信分析](#parallel-communication)
- [4. 参考资料](#refs)

<a name="spec"></a>

## 0. 模型介绍与系列规格

<p>Vidu S3 按 Chunk 自回归生成视频，每个 Chunk 内执行扩散去噪。<b>Avatar</b> 根据肖像、驱动音频和提示词生成有声人物视频。<b>Editing</b> 按编辑指令和 Reference Image 修改 Source Video，输出编辑后的视频画面。两种任务的输出帧率均为 24 fps。</p>


<div><table><thead><tr><th>任务 / 版本</th><th>Backbone 与量化</th><th>每个 Chunk 去噪</th><th>输入</th><th>输出</th></tr></thead><tbody>
<tr><td>Avatar Mini</td><td>Dense INT8</td><td>3 步</td><td>肖像、驱动音频、提示词</td><td>人物视频与同步音频</td></tr>
<tr><td>Avatar Pro</td><td>MoE W4A8</td><td>3 步</td><td>肖像、驱动音频、提示词</td><td>人物视频与同步音频</td></tr>
<tr><td>Editing Mini</td><td>Dense INT8</td><td>2 步</td><td>Source Video、编辑指令、1–2 张 Reference Image</td><td>编辑后的视频，无音轨</td></tr>
<tr><td>Editing Pro</td><td>MoE W4A8</td><td>2 步</td><td>Source Video、编辑指令、1–2 张 Reference Image</td><td>编辑后的视频，无音轨</td></tr>
</tbody></table></div>
<p>视频 Latent 为 48 通道与 4096 隐藏宽度。Avatar 和 Editing 分别加载独立的 Refiner 权重。</p>




<a name="output-spec"></a>

<h3>0.1　视频与音频输出规格</h3>




<p><b>流式输出</b>　每个 Chunk 返回 <code>payload.video</code>，形状为 <code>[f,H,W,3]</code>，依次为本次交付的 Video Frame 数、输出高度、输出宽度和 RGB 通道。像素类型为 uint8，范围 0–255。H、W 由分辨率预设和画幅比例决定。<code>frame_start</code> 从 0 起计，<code>num_frames</code> 为本次有效 Video Frame 数 f。</p>


<div><table><thead><tr><th>任务</th><th>First Chunk</th><th>Subsequent Chunk</th><th>整段 Video Frame 数</th><th>音频输出</th></tr></thead><tbody>
<tr><td><a href="#avatar-chunks">Avatar</a></td><td>13 个 Video Frame，含首个肖像 Video Frame</td><td>每次 12 个 Video Frame</td><td>1 + 12N，N 为 Chunk 数</td><td>同步返回驱动音频切片，48 kHz</td></tr>
<tr><td><a href="#edit-chunks">Editing</a></td><td>1 个 Video Frame</td><td>每次最多 4 个 Video Frame</td><td>默认覆盖 Source Video 全长，也可只编辑前若干个 Video Frame。末尾补齐的 Video Frame 不交付</td><td>不返回音频</td></tr>
</tbody></table></div>
<p>Avatar 的 <code>payload.audio</code> 为 <code>[2000f,C]</code>，C 为输入声道数（1 或 2）。每个 Video Frame 对应 48000 ÷ 24 = 2000 个采样点，输入波形开头补 2000 个静音采样点，与首个肖像 Video Frame 对齐。<a href="#frame-output">查看视频解码、裁剪与轴序转换</a>。</p>


<p><b>离线输出</b>　请求完成后，<code>video[0]</code> 返回整段 MP4 字节。Avatar 的音频已封装在 MP4 中，Editing 只封装视频。Avatar Pro 示例为 25 个 Video Frame、768 × 768、24 fps，视频编码 H.264，音轨为 48 kHz AAC。其他三个变体的输出规格依据源码整理。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L1102-L1140">流式 Video Frame 与音频切片</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L182-L190">离线返回值</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L883-L908">MP4 封装</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L1295-L1379">任务与 Video Frame 数约束</a></div>

<a name="path"></a>

## 1. 整体架构与张量流

<a name="architecture"></a>

<h3>1.1　模型整体架构</h3>






<a name="vi-series"></a>

**图 01　Vidu S3 · 任务入口与 Backbone 选择**

流式推理按 Chunk 返回 RGB Video Frame。Avatar 的 First Chunk 保留肖像，Editing 的 First Chunk 生成首个 Video Frame。Subsequent Chunk 复用各自的历史状态。

下层与关联图　[AvatarPro · 展开 → Avatar Pro · First Chunk 与 Subsequent Chunk 的流式推理](#vi-overview) · [EditingPro · 展开 → Editing Pro · First Chunk 与 Subsequent Chunk 的流式推理](#vi-editing) · [DenseFFN · 展开 → DenseFFN · Mini 视频分支的 SwiGLU](#vi-mini)

[![图 01　Vidu S3 · 任务入口与 Backbone 选择](../assets/graphs/vi-series.svg)](../assets/graphs/vi-series.svg)

S 是输入音频采样点数，N 在 Editing 分支表示请求的 Source Video 的 Video Frame 数。图中输出是单次流式返回的 RGB 数组 [Video Frame 数,高,宽,通道]，fa 和 fe 分别是两种任务的本次有效 Video Frame 数。Mini 栏单独以 N 表示本卡 FFN 行数。

[Mermaid 源码](../assets/graphs/vi-series.mmd)

<p>Video Frame 指输入或解码后的 RGB 画面，Latent Frame 指压缩空间的一个时间位置。编解码器内部的两类张量均按 [B,C,时间,高,宽] 排列。Avatar 每个 Chunk 生成 3 个 Latent Frame，First Chunk 额外保留 1 个肖像 Latent Frame。Editing 每次新增 1 个 Latent Frame。n 表示送入解码器的 Latent Frame 数，f 表示解码 Video Frame 数，Ad 表示 Refiner 音频长度。</p>

<div><table>
<tr><th>任务</th><th>输入与条件</th><th>主体张量与步数</th><th>输出节奏</th></tr>
<tr><td>Avatar</td><td>肖像 [1,3,1,H,W]，主体音频 [1,2,24000N]，token IDs [1,L]</td><td>[1,48,3,h,w]，1 → 0.953125 → 0.75 → 0</td><td>输出 Video Frame 数 F = 1 + 12N，24 fps</td></tr>
<tr><td>Editing</td><td>SourceRGB [1,3,N,Hs,Ws]，N 为 Video Frame 数，1–2 张 Reference Image 和指令</td><td>每个 Chunk [1,48,1,h,w]，1 → 0.75 → 0</td><td>First Chunk 输出 1 个 Video Frame，每个 Subsequent Chunk 最多新增 4 个 Video Frame</td></tr></table></div>


<a name="layer-spec"></a>

<h4>1.1.1　Backbone 与 Refiner · 层数与专家规格</h4>



返回关联图　[图 12 TopK](#vi-moe) · [图 17 视频 / GatedMLP / 音频 / GatedMLP](#vi-refblock)


<div><table>
<tr><th>Backbone</th><th>层数与 FFN</th><th>宽度与头</th><th>量化与并行</th></tr>
<tr><td>Mini</td><td>24 层 Dense，门控中间宽度 10880</td><td>4096，32 × 128</td><td>INT8，支持单卡或 CP4</td></tr>
<tr><td>Pro</td><td>第 0 层 Dense 24576，第 1–28 层视频 MoE</td><td>4096，32 × 128</td><td>W4A8，TP4 每卡 8 个头</td></tr>
<tr><td>Pro 路由</td><td>256 Routed Experts · Top-K = 8 · 0 Shared Experts</td><td>投影 4096 → 4096 → 256</td><td>每卡计算部分打分，归并后选择专家</td></tr>
<tr><td>Pro 专家</td><td>两次线性，GELU，逻辑中间宽度 1920</td><td>TP4 原始 480，量化对齐 512</td><td>每卡持有所有专家的一部分</td></tr>
<tr><td>Refiner</td><td>24 层 Dense，GatedMLP 中间 10880</td><td>4096，32 × 128</td><td>INT8，CP4</td></tr>
</table></div>


<a name="core-weights"></a>

<h3>1.2　模型参数与分模块权重分析</h3>






<a name="weight-summary"></a>

<h4>1.2.1　系列模型参数量与权重大小</h4>




<div><table>
<tr><th>模型 / 模块</th><th>参数量</th><th>原始文件（精度 / 分片数 / 张量数 / 权重大小）</th><th>量化文件（精度 / 分片数 / 张量数 / 权重大小）</th></tr>
<tr><td>T5Gemma</td><td>20.33B</td><td>BF16 / 9 / 1180 / 37.87 GiB</td><td>—</td></tr>
<tr><td>LightVAE</td><td>0.07B</td><td>FP32 / 1 / 220 / 0.26 GiB</td><td>—</td></tr>
<tr><td>Avatar Pro</td><td>132.79B</td><td>BF16 / 56 / 823 / 247.37 GiB</td><td>W4A8 / 12 / 1858 / 82.80 GiB</td></tr>
<tr><td>Avatar Mini</td><td>19.21B</td><td>BF16 / 5 / 614 / 35.78 GiB</td><td>INT8 / 4 / 852 / 24.49 GiB</td></tr>
<tr><td>Avatar Refiner</td><td>12.93B</td><td>—</td><td>INT8 / 3 / 662 / 15.60 GiB</td></tr>
<tr><td>Avatar · Wav2Vec2</td><td>0.09B</td><td>FP32 / 1 / 212 / 0.35 GiB</td><td>—</td></tr>
<tr><td>Avatar · DAC</td><td>0.13B</td><td>FP32 / 1 / 240 / 0.49 GiB</td><td>—</td></tr>
<tr><td>Editing Pro</td><td>125.02B</td><td>BF16 / 56 / 559 / 232.90 GiB</td><td>W4A8 / 12 / 1246 / 76.10 GiB</td></tr>
<tr><td>Editing Mini</td><td>12.77B</td><td>BF16 / 4 / 395 / 23.79 GiB</td><td>INT8 / 3 / 537 / 16.78 GiB</td></tr>
<tr><td>Editing Refiner</td><td>6.50B</td><td>—</td><td>INT8 / 2 / 371 / 7.89 GiB</td></tr>
</table></div>
<p><a href="#video-vae">Wan2.2 教师文件</a>含原解码器，共 2.63 GiB。T5Gemma 和 DAC 按完整文件统计。Refiner 按 INT8 权重和偏置计参数量，排除独立量化 scale。</p>




<a name="weights"></a>

<h4>1.2.2　权重布局与逐层明细</h4>



[在线查询完整权重](https://jiangmengyu18.github.io/InfraInsight/reports/Vidu-S3.html#weights)




<a name="core-pro"></a>

<h4>1.2.3　Backbone 权重 Shape</h4>



返回关联图　[图 05 patch_embed](#vi-prefill) · [图 06 patch_embed](#vi-decode) · [图 09 DenseMLP](#vi-block) · [图 13 patch_embed](#vi-static)


<p>Avatar 与 Editing 分别加载 Backbone 与 Refiner。数量按单个检查点计算。音频分支仅用于 Avatar。Pro 第 0 层 DenseMLP 的 FC1 和 FC2 在 Avatar 中按四份存储，Editing 保留全局矩阵。</p>


<p>线性层逻辑 Shape 为 [输出维,输入维]。文件列依次为物理 Shape、类型和单张量大小。星号匹配编号。</p>



<div><table><thead><tr><th>图中算子</th><th>检查点权重名</th><th>逻辑 Shape</th><th>原始文件</th><th>量化文件</th><th>数量</th></tr></thead><tbody>
<tr><td>Pro · <a href="#vi-decode">patch_embed</a></td><td><code>patch_embed.*.weight</code></td><td>[4096,48]</td><td colspan="2">[4096,48] · BF16 · 384 KiB</td><td>1</td></tr>
<tr><td>Avatar Pro · <a href="#vi-decode">a_embed</a></td><td><code>a_embed.*.weight</code></td><td>[4096,832]</td><td colspan="2">[4096,832] · BF16 · 6.5 MiB</td><td>1</td></tr>
<tr><td>Pro · <a href="#vi-prefill">c_embed</a></td><td><code>c_embed.y_proj.weight</code></td><td>[4096,3584]</td><td colspan="2">[4096,3584] · BF16 · 28 MiB</td><td>1</td></tr>
<tr><td>Pro · <a href="#vi-decode">FinalLayer</a></td><td><code>final_layer.linear.weight</code></td><td>[48,4096]</td><td colspan="2">[48,4096] · BF16 · 384 KiB</td><td>1</td></tr>
<tr><td>Avatar Pro · <a href="#vi-block">DenseMLP</a></td><td><code>vidu_blocks.*.x_mlp.linear_fc1.weight</code></td><td>[24576,4096]</td><td>[4,6144,4096] · BF16 · 192 MiB</td><td>[4,6144,2048] · U8 · 48 MiB</td><td>1</td></tr>
<tr><td>Editing Pro · <a href="#edit-moe-block">DenseMLP</a></td><td><code>vidu_blocks.*.x_mlp.linear_fc1.weight</code></td><td>[24576,4096]</td><td>[24576,4096] · BF16 · 192 MiB</td><td>[24576,2048] · U8 · 48 MiB</td><td>1</td></tr>
<tr><td>Avatar Pro · <a href="#vi-block">DenseMLP</a></td><td><code>vidu_blocks.*.x_mlp.linear_fc2.weight</code></td><td>[4096,24576]</td><td>[4,4096,6144] · BF16 · 192 MiB</td><td>[4,4096,3072] · U8 · 48 MiB</td><td>1</td></tr>
<tr><td>Editing Pro · <a href="#edit-moe-block">DenseMLP</a></td><td><code>vidu_blocks.*.x_mlp.linear_fc2.weight</code></td><td>[4096,24576]</td><td>[4096,24576] · BF16 · 192 MiB</td><td>[4096,12288] · U8 · 48 MiB</td><td>1</td></tr>
<tr><td>Mini · <a href="#vi-mini">Int8Linear</a></td><td><code>vidu_blocks.*.x_mlp.linear_fc1.weight</code></td><td>[21760,4096]</td><td>[21760,4096] · BF16 · 170 MiB</td><td>[21760,4096] · I8 · 85 MiB</td><td>24</td></tr>
</tbody></table></div>



<a name="attention-weights"></a>

<h4>1.2.4　Attention 权重 Shape</h4>



返回关联图　[图 10 x_qkv / a_qkv](#vi-attn)


<p>x_qkv 与 a_qkv 的首轴对应四个分片。文本输出投影 c_proj 在 Avatar Pro 中按四份存储，Editing Pro 使用全局矩阵。W4A8 将两个 4 bit 权重打包为一个 U8。</p>



<div><table><thead><tr><th>图中算子</th><th>检查点权重名</th><th>逻辑 Shape</th><th>原始文件</th><th>量化文件</th><th>数量</th></tr></thead><tbody>
<tr><td>Pro · <a href="#vi-attn">x_qkv</a></td><td><code>vidu_blocks.*.self_attention.x_qkv.weight</code></td><td>[12288,4096]</td><td>[4,3072,4096] · BF16 · 96 MiB</td><td>[4,3072,2048] · U8 · 24 MiB</td><td>29</td></tr>
<tr><td>Avatar Pro · <a href="#vi-attn">a_qkv</a></td><td><code>vidu_blocks.*.self_attention.a_qkv.weight</code></td><td>[12288,4096]</td><td>[4,3072,4096] · BF16 · 96 MiB</td><td>[4,3072,2048] · U8 · 24 MiB</td><td>29</td></tr>
<tr><td>Pro · <a href="#vi-attn">x_proj</a></td><td><code>vidu_blocks.*.self_attention.x_proj.weight</code></td><td>[4096,4096]</td><td>[4096,4096] · BF16 · 32 MiB</td><td>[4096,2048] · U8 · 8 MiB</td><td>29</td></tr>
</tbody></table></div>



<a name="backbone-weights"></a>

<h4>1.2.5　MoE 路由与专家权重 Shape</h4>



返回关联图　[图 12 FC1 / GroupedLinear / FC2 / GroupedLinear / 路由投影 / Linear / 专家打分 / Linear](#vi-moe)


<p>每层有 256 个 Routed Experts，Top-K = 8，无 Shared Expert。中间维 1920 按四卡切分，每卡 480，量化前补齐至 512。原始与量化文件中矩阵末两轴顺序相反。表中大小不含 group_scale、channel_scale 和 inv_smooth。FC1 的 group_scale 为 U8 [4,256,512,256]，另占 128 MiB。</p>



<div><table><thead><tr><th>图中算子</th><th>检查点权重名</th><th>逻辑 Shape</th><th>原始文件</th><th>量化文件</th><th>数量</th></tr></thead><tbody>
<tr><td>Pro · <a href="#vi-moe">Linear</a></td><td><code>vidu_blocks.*.x_mlp.router.proj.weight</code></td><td>[4096,4096]</td><td colspan="2">[4,1024,4096] · BF16 · 32 MiB</td><td>28</td></tr>
<tr><td>Pro · <a href="#vi-moe">Linear</a></td><td><code>vidu_blocks.*.x_mlp.router.gate.weight</code></td><td>[256,4096]</td><td colspan="2">[4,256,1024] · BF16 · 2 MiB</td><td>28</td></tr>
<tr><td>Pro · <a href="#vi-moe">GroupedLinear</a></td><td><code>vidu_blocks.*.x_mlp.experts.linear_fc1.weight</code></td><td>[256,1920,4096]</td><td>[4,256,4096,480] · BF16 · 3,840 MiB</td><td>[4,256,512,2048] · U8 · 1,024 MiB</td><td>28</td></tr>
<tr><td>Pro · <a href="#vi-moe">GroupedLinear</a></td><td><code>vidu_blocks.*.x_mlp.experts.linear_fc2.weight</code></td><td>[256,4096,1920]</td><td>[4,256,480,4096] · BF16 · 3,840 MiB</td><td>[4,256,4096,256] · U8 · 1,024 MiB</td><td>28</td></tr>
</tbody></table></div>



<a name="core-other"></a>

<h4>1.2.6　Refiner 权重 Shape</h4>



返回关联图　[图 16 patch_embed](#vi-refine)


<p>Refiner 使用 24 层视频分支。Avatar 另有 a_embed，仅读取 DAC 特征。</p>



<div><table><thead><tr><th>图中算子</th><th>检查点权重名</th><th>逻辑 Shape</th><th>文件 Shape · 类型 · 大小</th><th>数量</th></tr></thead><tbody>
<tr><td>Refiner · <a href="#vi-refine">patch_embed</a></td><td><code>patch_embed.*.weight</code></td><td>[4096,48]</td><td>[4096,48] · BF16 · 384 KiB</td><td>1</td></tr>
<tr><td>Avatar Refiner · <a href="#vi-refine">a_embed</a></td><td><code>a_embed.*.weight</code></td><td>[4096,64]</td><td>[4096,64] · BF16 · 512 KiB</td><td>1</td></tr>
<tr><td>Refiner · <a href="#vi-joint">QKVLinear</a></td><td><code>vidu_blocks.*.self_attention.x_qkv.weight</code></td><td>[12288,4096]</td><td>[12288,4096] · I8 · 48 MiB</td><td>24</td></tr>
<tr><td>Refiner · <a href="#vi-refblock">GatedMLP</a></td><td><code>vidu_blocks.*.x_mlp.linear_fc1.weight</code></td><td>[21760,4096]</td><td>[21760,4096] · I8 · 85 MiB</td><td>24</td></tr>
<tr><td>Refiner · <a href="#vi-refblock">GatedMLP</a></td><td><code>vidu_blocks.*.x_mlp.linear_fc2.weight</code></td><td>[4096,10880]</td><td>[4096,10880] · I8 · 42.5 MiB</td><td>24</td></tr>
<tr><td>Refiner · <a href="#vi-refine">FinalLayer</a></td><td><code>final_layer.linear.weight</code></td><td>[48,4096]</td><td>[48,4096] · BF16 · 384 KiB</td><td>1</td></tr>
</tbody></table></div>



<a name="video-vae"></a>

<h4>1.2.7　VAE 权重 Shape 与卷积参数</h4>





<div><table>
<tr><th>参数</th><th>Wan2.2 编码端</th><th>LightVAE 解码端</th></tr>
<tr><td>基础通道与倍数</td><td>160 × [1,2,4,4]</td><td>64 × [1,2,4,4]，逆序恢复</td></tr>
<tr><td>结构</td><td>配置 num_res_blocks = 2，patch = 2</td><td>保留 Feature Cache，逐 Chunk 解码</td></tr>
<tr><td>时间与空间</td><td>时间压缩 4，空间各 16，时间下采样 [否,是,是]</td><td>First Chunk 1 + 3 × 4，Subsequent Chunk 3 × 4</td></tr>
<tr><td>入口卷积</td><td>F32 [160,12,3,3,3]</td><td>F32 [256,48,3,3,3]</td></tr>
<tr><td>出口卷积</td><td>F32 [96,640,3,3,3]</td><td>F32 [12,64,3,3,3]</td></tr>
<tr><td>物理通道含义</td><td>RGB 经 2 × 2 空间重排得到 12 通道，96 = 2 × 48</td><td>48 通道 Latent，末端 12 通道还原 RGB</td></tr>
</table></div>
<p>教师编码器的 encoder.* 项合计 149,627,776 个元素。卷积形状通过只读加载教师文件的 meta 张量与学生文件头核对。<a href="#weights">完整查询</a>仅覆盖 safetensors。</p>





<a name="shape-example"></a>

<h3>1.3　符号与数值对照 · 5 秒 Avatar Pro</h3>



<p>以下为 544 × 960 低分辨率画布的推演，方便对照 24 × 24 的示例网格。取文本有效长度 T = 512，无额外 Reference Image。5 秒主体另带 1 个肖像 Video Frame，1088 是裁剪前画布高度。全程累计形状用于核算 Latent Frame 数和 Video Frame 数，实际逐 Chunk 解码。</p>

<div><table>
<tr><th>张量与阶段</th><th>符号 shape</th><th>代入和计算</th><th>具体 shape</th></tr>
<tr><td>LowRGB · 低分辨率</td><td>[B,3,1,H,W]</td><td>H = 544，W = 960，B = 1</td><td>[1,3,1,544,960]</td></tr>
<tr><td>PortraitLatent · 肖像</td><td>[B,48,1,h,w]</td><td>h = 544/16 = 34，w = 960/16 = 60</td><td>[1,48,1,34,60]</td></tr>
<tr><td>Waveform · 主体</td><td>[B,2,24000N]</td><td>5 秒 × 2 Chunk/s = 10 个 Chunk</td><td>[1,2,240000]</td></tr>
<tr><td>Conditioning · 全程音频特征</td><td>[B,64+768,8+25N]</td><td>8 + 25 × 10 = 258，沿通道拼接</td><td>[1,832,258]</td></tr>
<tr><td>NoisyLatent · 单个 Chunk 噪声</td><td>[B,48,3,h,w]</td><td>3 个新 Latent Frame</td><td>[1,48,3,34,60]</td></tr>
<tr><td>VideoTokens · 全局视频投影</td><td>[3hw,D]</td><td>3 × 34 × 60 = 6120，48 → 4096</td><td>[6120,4096]</td></tr>
<tr><td>VideoTokens · TP4 每卡</td><td>[3hw/4,D]</td><td>6120 / 4 = 1530 行</td><td>[1530,4096]</td></tr>
<tr><td>VideoHeads · 每卡</td><td>[3hw,Hq/4,3,d]</td><td>先收齐行，32 / 4 = 8 头</td><td>[6120,8,3,128]</td></tr>
<tr><td>VideoContext · 满历史</td><td>[2,Kv,8,128]</td><td>Kv = (19 + 3) × 2040 + (8 + 6 × 25 + 25) + 512</td><td>[2,45575,8,128]</td></tr>
<tr><td>VelocityRows → Velocity · 速度</td><td>[3hw,48]</td><td>按时间、高、宽重排</td><td>[1,48,3,34,60]</td></tr>
<tr><td>RefinerInput · 补前缀后</td><td>[1,48,4,2h,2w]</td><td>Subsequent Chunk 1 个历史 Latent Frame + 3 个新增 Latent Frame，空间放大 2 倍</td><td>[1,48,4,68,120]</td></tr>
<tr><td>RefVideoTokens · CP4 每卡</td><td>[1,4×2h×2w/4,D]</td><td>32640 / 4 = 8160 行</td><td>[1,8160,4096]</td></tr>
<tr><td>RefinedLatent · 累计交付</td><td>[1,48,1+3N,2h,2w]</td><td>First Chunk 4 + 9 × 3 = 31 个 Latent Frame</td><td>[1,48,31,68,120]</td></tr>
<tr><td>ChunkRGB · 解码累计</td><td>[1,3,1+12N,2H,2W]</td><td>First Chunk 13 + 9 × 12 = 121 个 Video Frame</td><td>[1,3,121,1088,1920]</td></tr></table></div>


<a name="schedule"></a>

<h3>1.4　流式与离线调度</h3>



返回关联图　[图 02 pending_window](#vi-overview) · [图 03 pending_window](#vi-editing)


<p>主图按 Step Execution 展示。框架的一次 <code>denoise_step</code> 完成当前 Chunk 的全部 Backbone 采样，<code>post_decode</code> 随后调用 Refiner 和 LightVAE，返回当前 Chunk。框架设置 <code>chunk_num_steps = 1</code>，Avatar 内部仍执行三次速度预测，Editing 执行两次。</p>


<p><code>pending_window</code> 只暂存当前 Chunk 的 LowLatent [1,48,n,h,w]。denoise_step 写入，post_decode 取出后清空并交给 RefineWindow。48 为潜空间通道数，h、w 是低分辨率潜网格的高和宽。Avatar First Chunk 的 n = 4（1 个肖像 Latent Frame + 3 个生成 Latent Frame），Subsequent Chunk 的 n = 3。Editing 每次 n = 1。</p>


<div><table><tr><th>执行边界</th><th>流式 · Step Execution</th><th>离线 · Omni.generate</th></tr>
<tr><td>First Chunk</td><td>Backbone → Refiner → VAE 解码 → 返回首批 Video Frame</td><td>Backbone → LowLatent 暂存 CPU</td></tr>
<tr><td>Subsequent Chunk</td><td>读取会话状态 → Backbone → Refiner → VAE 解码 → 返回当前 Video Frame</td><td>逐 Chunk 运行 Backbone，继续暂存 LowLatent</td></tr>
<tr><td>收尾</td><td>Last Chunk 标记 finished，跳过末个 Video Frame 重编码</td><td>Backbone 全部完成后释放 Backbone，依次调用 Refiner 和 LightVAE，再写入 MP4</td></tr>
<tr><td>状态与驻留</td><td>绑定会话分页 KV。CPU offload 模式按阶段切换模型</td><td>常规路径在 Backbone 内部维护历史，按阶段加载与释放模型</td></tr>
</table></div>
<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L874-L887">离线入口 · 874–887</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L924-L963">离线循环 · 924–963</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L1035-L1072">流式初始化 · 1035–1072</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L1081-L1144">流式逐 Chunk 输出 · 1081–1144</a></div>


<a name="avatar-stream"></a>

<h3>1.5　Avatar Pro · First Chunk 与 Subsequent Chunk</h3>





<a name="vi-overview"></a>

**图 02　Avatar Pro · First Chunk 与 Subsequent Chunk 的流式推理**

First Chunk 执行 PortraitPrefill、三步去噪与 CleanForward。Subsequent Chunk 仅执行三步去噪。每个 Chunk 完成 Refiner 前向和解码后立即返回本次生成的 Video Frame。

上层　[Vidu S3 · 任务入口与 Backbone 选择 / AvatarPro](#vi-series)

下层与关联图　[PortraitPrefill · 展开 → PortraitPrefill · 肖像前向与每层 KV Cache 写入](#vi-prefill) · [DecodeChunk · 展开 → DecodeChunk · 单次速度预测与 Euler 更新](#vi-decode) · [CleanForward · 展开 → CleanForward · First Chunk 在 t = 0 重算并提交 KV](#vi-clean) · [RefineWindow · 展开 → RefineWindow · 逐 Chunk 调用 Refiner 与更新 AnchorLatent](#vi-finish)

正文与表格　[低分辨率 / WanEncoder → 2.1.3　Wan2.2 与 LightVAE](#video-codecs) · [高分辨率 / WanEncoder → 2.1.3　Wan2.2 与 LightVAE](#video-codecs) · [Conditioning → 2.1.2　DAC 与 Wav2Vec2](#audio-encoding) · [TextEncoder → 2.1.1　T5Gemma 与文本投影](#text-projection) · [pending_window → 1.4　流式与离线调度](#schedule) · [RGB24 → 1.7.1　有效 Video Frame 裁剪与 RGB24 输出](#frame-output)

[![图 02　Avatar Pro · First Chunk 与 Subsequent Chunk 的流式推理](../assets/graphs/vi-overview.svg)](../assets/graphs/vi-overview.svg)

<span>黑色实线为常规路径　<b>蓝色虚线为 First Chunk</b>　<b>橙色虚线为 Subsequent Chunk</b>　<b>绿色虚线表示状态传递</b></span><br>固定提示词下，DecodeChunk 跨 Chunk 复用 PortraitPrefill 写入的 CaptionCache 和 CleanForward 提交的固定音视频 KV。以 TP4、h = w = 24、固定提示词为例。A = 8 + 25N，N 为 Chunk 总数。First Chunk 的 PortraitPrefill 与 <a href="#vi-clean">CleanForward</a> 各执行一次。Subsequent Chunk 还会读取<a href="#vi-history">滑动历史</a>。First Chunk 的 n = 4、f = 13，Subsequent Chunk 的 n = 3、f = 12。fa 为裁剪后的有效 Video Frame 数。

[Mermaid 源码](../assets/graphs/vi-overview.mmd)


<p><b>First Chunk（i = 1）</b>　请求初始化时一次性编码双尺度肖像、固定提示词和整段音频。低分辨率 PortraitLatent 用于 Prefill 并拼回首个 Latent Frame，高分辨率 AnchorLatent 用于首次调用 Refiner。Prefill 读取音频 [0, 8)，First Chunk 去噪和 Refiner 读取 [8, 33)。</p>


<p><b>Subsequent Chunk（i ≥ 2）</b>　跳过原始肖像和提示词编码，Backbone 复用 CaptionCache，Refiner 读取<a href="#vi-finish">上一 Chunk 的末个 Video Frame 编码得到的 AnchorLatent</a>。从全程音频特征切取 [8 + 25(i − 1), 8 + 25i)，Backbone 拼接 DAC 与 Wav2Vec2，Refiner 只读取同区间的 DAC。</p>


<p>First Chunk 的三次预测不提交中间 KV，<a href="#vi-clean">CleanForward</a> 仅重算 KV Cache。将 PortraitLatent 拼到 BodyLatent 前，得到 LowLatent。Subsequent Chunk 直接交接 BodyLatent（3 个 Latent Frame）。<a href="#vi-finish">RefineWindow</a> 处理完成后按 Video Frame 打包 uint8 RGB，音频随对应的视频区间返回。Last Chunk 跳过 AnchorLatent 回写。</p>




<a name="projections"></a>

<h4>1.5.1　条件张量与投影</h4>




<div><table><tr><th>输入</th><th>本例形状与投影</th><th>下游</th></tr><tr><td>PortraitRGB</td><td>低分辨率 [1,48,1,24,24]，高分辨率 [1,48,1,48,48]</td><td>低分辨率的 PortraitLatent 送入 PortraitPrefill，高分辨率的 AnchorLatent 用于 First Chunk Refiner</td></tr><tr><td>Waveform</td><td>DAC [1,64,A]，Wav2Vec2 [1,768,A]</td><td>Backbone 按通道拼接 832 → 4096，Refiner 仅接收 DAC。TP4 每卡 a_qkv 将 [25,4096] 投影为 [25,3072]，分别为 Q、K、V 分配 8 个 128 维头</td></tr><tr><td>PromptIDs</td><td>去掉 mask 后 [T,3584] → [T,4096]</td><td>按层写入文本 K/V。4096 是配置容量，T 取实际有效长度</td></tr></table></div>
<p>视频 Latent 轴序为 B、C、F、H、W。输入及输出形状来自运行日志，投影与调用次数由固定版本源码推导。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L773-L874">pipeline_vidu_s3.py · 773–874</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L875-L967">pipeline_vidu_s3.py · 875–967</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L619-L667">moe_backbone.py · 619–667</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/conditioning.py#L364-L396">conditioning.py · 364–396</a></div><div><table><tr><th>符号 / 组件</th><th>逻辑规格</th><th>规格与计算</th></tr>
<tr><td>N · F</td><td> Chunk 数 · 输出 Video Frame 数</td><td>N 由音频时长决定，F = 1 + 12N</td></tr>
<tr><td>D · H · d</td><td>宽度 · 头数 · 头维</td><td>4096 = 32 × 128</td></tr>
<tr><td>T · A</td><td>有效文本行 · 音频位置</td><td>T 由掩码决定，A = 8 + 25N</td></tr>
<tr><td>视频网格</td><td>低分辨率 → 高分辨率</td><td>384² → 768²，Latent 24² → 48²</td></tr>
<tr><td>Backbone · Refiner</td><td>29 层 · 24 层</td><td>Backbone (3N + 2) × 29，Refiner N × 24</td></tr></table></div>


<a name="tensor-layout"></a>

<h4>1.5.2　First Chunk 与 Subsequent Chunk 的张量布局</h4>



返回关联图　[图 06 FinalLayer](#vi-decode)


<p>模型内部视频轴序为 [B,C,F,H,W]。线性层按 [输出维,输入维] 写逻辑权重。T 代表本次实际保留的文本长度。以下为 384 预设、方图下的逻辑形状，另标出发生分片的位置。</p>


<div><table>
<tr><th>模块 · 层数</th><th>输入 shape</th><th>输出 shape</th><th>核算</th></tr>
<tr><td>WanEncoder · Wan2.2</td><td>LowRGB [1,3,1,384,384] 和 HighRGB [1,3,1,768,768]</td><td>PortraitLatent [1,48,1,24,24] 和 AnchorLatent [1,48,1,48,48]</td><td>低分辨率用于 PortraitPrefill，高分辨率锚定 First Chunk Refiner</td></tr>
<tr><td>TextEncoder · T5Gemma 42 层</td><td>PromptIDs [1,L] 与掩码</td><td>TextFeatures [T,3584]</td><td>16 个 Q 头、8 个 KV 头、头维 256，FFN 14336。后续由 c_embed 投影到 4096 维</td></tr>
<tr><td>Conditioning · DAC 与 Wav2Vec2</td><td>Waveform [1,2,S]，另加起始静音</td><td>PrefillAudioFeatures [1,832,8]、ChunkAudioFeatures [1,832,25]、RefinerDAC [1,64,25]</td><td>Wav2Vec2 共 12 层。两路按时间对齐，Backbone 按通道拼接，Refiner 只取 DAC</td></tr>
<tr><td>patch_embed</td><td>LocalVideoRows [432,48]</td><td>VideoTokens [432,4096]</td><td>NoisyLatent [1,48,3,24,24] 展平为 VideoRows [1728,48] 后按 TP4 切分</td></tr>
<tr><td>MoEBlock.avatar ×29</td><td>VideoTokens [432,4096]、AudioTokens [Na,4096] 和各层 KV</td><td>VideoStates [432,4096]、AudioStates [Na,4096]</td><td>FinalLayer 只读取末层 VideoStates，投影后汇聚并恢复 Velocity [1,48,3,24,24]</td></tr>
<tr><td>Refiner · 24 层</td><td>LowLatent [1,48,n,24,24]、AnchorLatent 与 RefinerDAC</td><td>RefinedLatent [1,48,n,48,48]</td><td>First Chunk 的 n = 4，Subsequent Chunk 的 n = 3。Subsequent Chunk 内部补 1 个 Latent Frame PreviousLR，计算完成后裁掉该位置</td></tr>
<tr><td>LightVAE</td><td>RefinedLatent [1,48,n,48,48]</td><td>ChunkRGB [1,3,f,768,768]</td><td>First Chunk 将 4 个 Latent Frame 解码为 13 个 Video Frame，Subsequent Chunk 将 3 个 Latent Frame 解码为 12 个 Video Frame</td></tr>
<tr><td>RGB24 · AvatarRGB</td><td>ChunkRGB [1,3,f,768,768]</td><td>AvatarRGB [fa,768,768,3]</td><td>24 fps，按有效 Video Frame 区间返回配音</td></tr>
</table></div>


<a name="editing-stream"></a>

<h3>1.6　Editing Pro · First Chunk 与 Subsequent Chunk</h3>




<p>First Chunk 构造静态条件并生成首个 Video Frame。Subsequent Chunk 各生成最多 4 个 Video Frame，Last Chunk 裁掉多余的 Video Frame。每次调度只处理一个源 Latent Frame，完成 Refiner 前向和解码后再处理下一个。下图依据源码推演。</p>




<a name="vi-editing"></a>

**图 03　Editing Pro · First Chunk 与 Subsequent Chunk 的流式推理**

First Chunk 预计算 Reference Image 和文本 KV。每个 Chunk 选择对应源 Latent Frame，执行两步预测并调用一次 Refiner，解码后仅返回有效 Video Frame。

上层　[Vidu S3 · 任务入口与 Backbone 选择 / EditingPro](#vi-series)

下层与关联图　[prefill_editing · 展开 → prefill_editing · 静态条件预计算](#vi-static) · [EditChunk · 展开 → EditChunk · 两次前向与目标 KV 写回](#vi-editstep) · [RefineWindow · 展开 → RefineWindow · 逐 Chunk 调用 Refiner 与更新 AnchorLatent](#vi-finish)

正文与表格　[Source Video / WanEncoder → 2.1.3　Wan2.2 与 LightVAE](#video-codecs) · [Reference Image / WanEncoder → 2.1.3　Wan2.2 与 LightVAE](#video-codecs) · [TextEncoder → 2.1.1　T5Gemma 与文本投影](#text-projection) · [pending_window → 1.4　流式与离线调度](#schedule) · [RGB24 → 1.7.1　有效 Video Frame 裁剪与 RGB24 输出](#frame-output) · [RepeatLastFrame → 2.1.3　Wan2.2 与 LightVAE](#video-codecs)

[![图 03　Editing Pro · First Chunk 与 Subsequent Chunk 的流式推理](../assets/graphs/vi-editing.svg)](../assets/graphs/vi-editing.svg)

<span>黑色实线为常规路径　<b>蓝色虚线为 First Chunk</b>　<b>橙色虚线为 Subsequent Chunk</b>　<b>绿色虚线表示状态传递</b></span><br>prefill_editing 将 Reference Image 与指令写入 EditRefKV、EditTextKV，所有 EditChunk 复用这两组静态 KV。Source Video 编码前补齐到至少 9 个 Video Frame，补齐后的 Video Frame 数满足 Np = 1 + 4k。编码后的源 Latent Frame 数 F = 1 + (Np − 1) / 4。流式实际调用次数为 1 + ceil((N − 1) / 4)，短视频可少于 F。每张 Reference Image 独立缩放，R 是全部 Reference Image token 数。fe 是当前 Chunk 的有效输出 Video Frame 数。

[Mermaid 源码](../assets/graphs/vi-editing.mmd)

<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L830-L854">Source Video 与 Reference Image · 830–854</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L1537-L1567">Video Frame 补齐与双尺度肖像 · 1537–1567</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L957-L1007">逐 Chunk Backbone 调度 · 957–1007</a></div>
<div><table><tr><th>调用位置</th><th>Avatar Pro</th><th>Editing Pro</th></tr>
<tr><td>首次条件构造</td><td>肖像在 t = 0 前向，写入视频、音频和 CaptionCache</td><td>First Chunk 使用 Prefill 模式，内部预计算 Reference Image 和文本 KV，同一次请求继续两步去噪</td></tr>
<tr><td>每个 Chunk 的 Latent 输入</td><td>3 个噪声 Latent Frame，按音频时间段取条件</td><td>1 个目标噪声 Latent Frame 和对应的 1 个源 Latent Frame</td></tr>
<tr><td>每个 Chunk 采样</td><td>1 → 0.953125 → 0.75 → 0</td><td>1 → 0.75 → 0</td></tr>
<tr><td>KV Cache 更新</td><td>First Chunk 额外执行 CleanForward，Subsequent Chunk 在最后一步提交。历史上限 19 个 Latent Frame</td><td>第二步只覆盖目标 KV，无额外干净前向。历史上限 7 个 Latent Frame</td></tr>
<tr><td>Attention</td><td>视频和音频 Query 分别读取不同范围的 KV</td><td>源 Query 只读当前源 Latent Frame，目标 Query 读取历史、目标、源、参考与文本</td></tr>
</table></div>


<a name="refine-stream"></a>

<h3>1.7　流式调度 · Refiner、解码与 AnchorLatent 更新</h3>






<a name="vi-finish"></a>

**图 04　RefineWindow · 逐 Chunk 调用 Refiner 与更新 AnchorLatent**

每个 Chunk 调用一次 Refiner，立刻解码。Non-final Chunk 选取最后一个 Video Frame 并重新编码，交给下一 Chunk。Editing First Chunk 跳过 AnchorLatent 和 PreviousLR，全程跳过音频。

上层　[Avatar Pro · First Chunk 与 Subsequent Chunk 的流式推理 / RefineWindow](#vi-overview) · [Editing Pro · First Chunk 与 Subsequent Chunk 的流式推理 / RefineWindow](#vi-editing)

下层与关联图　[Refiner · 展开 → Refiner · 单步更新与前缀处理](#vi-refine)

正文与表格　[LightVAE → 2.1.3　Wan2.2 与 LightVAE](#video-codecs) · [WanEncoder → 2.1.3　Wan2.2 与 LightVAE](#video-codecs) · [RefinerDAC → 2.1.2　DAC 与 Wav2Vec2](#audio-encoding)

[![图 04　RefineWindow · 逐 Chunk 调用 Refiner 与更新 AnchorLatent](../assets/graphs/vi-finish.svg)](../assets/graphs/vi-finish.svg)

<span>黑色实线为常规路径　<b>蓝色虚线为 First Chunk</b>　<b>橙色虚线为 Subsequent Chunk</b>　<b>绿色虚线表示状态传递</b></span><br>Non-final Chunk 从 LightVAE 输出中选取 LastRGB，交给 WanEncoder 编码为下一 Chunk 的 AnchorLatent。蓝线仅在 Avatar First Chunk 使用。Editing First Chunk 没有 AnchorLatent。Last Chunk 跳过回写。PreviousLR 是上一 Chunk 低分辨率的末个 Latent Frame，独立保存在 Refiner 内部。n 为当前 Chunk 交付的 Latent Frame 数，f 为裁剪前的解码 Video Frame 数。

[Mermaid 源码](../assets/graphs/vi-finish.mmd)


<div><table><tr><th>任务与 Chunk 类型</th><th>LowLatent 的 Latent Frame 数 n</th><th>AnchorLatent 来源</th><th>Refiner 序列的 Latent Frame 数 m = p + b</th><th>音频 Ad</th><th>解码 Video Frame 数 f</th></tr>
<tr><td>Avatar First Chunk</td><td>4</td><td>原始肖像高分辨率编码</td><td>1 + 3</td><td>25</td><td>13</td></tr>
<tr><td>Avatar Subsequent Chunk</td><td>3</td><td>上一 Chunk 的末个 Video Frame 重新编码</td><td>1 + 3</td><td>2 + 25</td><td>12</td></tr>
<tr><td>Editing First Chunk</td><td>1</td><td>无，Reference Image 只用于 Backbone</td><td>0 + 1</td><td>无</td><td>1</td></tr>
<tr><td>Editing Subsequent Chunk</td><td>1</td><td>上一 Chunk 的末个 Video Frame 重新编码</td><td>1 + 1</td><td>无</td><td>4，Last Chunk 按需裁剪</td></tr>
</table></div><div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L924-L963">离线循环 · 924–963</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L1009-L1033">AnchorLatent 回写与裁剪 · 1009–1033</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/dense_refiner.py#L182-L240">前缀与单步修正 · 182–240</a></div>


<a name="frame-output"></a>

<h4>1.7.1　有效 Video Frame 裁剪与 RGB24 输出</h4>



返回关联图　[图 02 RGB24](#vi-overview) · [图 03 RGB24](#vi-editing)


<p>LightVAE 输出 ChunkRGB [1,3,f,32h,32w]，轴序是批次、RGB 通道、Video Frame 数、高、宽。Avatar First Chunk 的 f = 13，Subsequent Chunk 的 f = 12。Editing First Chunk 的 f = 1，Subsequent Chunk 的 f = 4。按请求剩余 Video Frame 数裁剪到 fa 或 fe 个 Video Frame，去掉单样本批次轴，再将通道移到末轴。RGB24 以 uint8 交付 AvatarRGB [fa,768,768,3]（方图示例）或 EditedRGB [fe,32h,32w,3]。Last Chunk 可短于解码长度。</p>

<a name="modules"></a>

## 2. 核心模块与推理机制

<a name="condition"></a>

<h3>2.1　条件编码与视频编解码</h3>





<div><table><tr><th>模块</th><th>输入与输出</th><th>调用位置</th></tr>
<tr><td>WanEncoder · 肖像</td><td>384² → PortraitLatent [1,48,1,24,24]<br>768² → AnchorLatent [1,48,1,48,48]</td><td>同一肖像按两种分辨率编码，分别送入 First Chunk Backbone 和 Refiner</td></tr>
<tr><td>WanEncoder · Editing</td><td>PaddedRGB → SourceLatent [1,48,F,h,w]<br>RefRGB → ReferenceLatent [1,48,1,hr,wr]</td><td>Source Video 用因果编码。Reference Image 逐张编码，仅供静态 KV 构造</td></tr>
<tr><td>WanEncoder · 跨 Chunk</td><td>LastRGB [1,3,1,32h,32w] → AnchorLatent [1,48,1,2h,2w]</td><td>Non-final Chunk 解码后选取末个 Video Frame，下一 Chunk Refiner 时复用</td></tr>
<tr><td>TextEncoder</td><td>PromptIDs [1,L] → TextFeatures [T,3584]</td><td>Avatar PortraitPrefill 或提示词更新，Editing 使用静态指令</td></tr>
<tr><td>Conditioning</td><td>Waveform [1,2,S] → 64 维 DAC 与 768 维 Wav2Vec2</td><td>仅 Avatar，Backbone 读取两路，Refiner 仅读 DAC</td></tr>
<tr><td>LightVAE</td><td>RefinedLatent [1,48,n,2h,2w] → ChunkRGB [1,3,f,32h,32w]</td><td>每个 Chunk 经过 Refiner 后立即解码。保留 Feature Cache，Last Chunk 按请求 Video Frame 数裁剪</td></tr></table></div>


<a name="text-projection"></a>

<h4>2.1.1　T5Gemma 与文本投影</h4>



返回关联图　[图 02 TextEncoder](#vi-overview) · [图 03 TextEncoder](#vi-editing) · [图 05 c_embed](#vi-prefill) · [图 13 c_embed](#vi-static)

<p>TextEncoder 接收 PromptIDs [1,L] 和对应掩码，L 为输入序列长度。T5Gemma-9B 编码后按掩码保留 T 个有效位置，输出 TextFeatures [T,3584]，每行是一个文本位置的上下文表示。Backbone c_embed 将每行投影到 4096 维，Avatar TP4 每卡处理 Nt 行，Editing 将 [T,4096] 用于静态条件 Prefill。提示词不变时，后续前向可以直接读取每层文本 K/V。文本生成解码器不参与此路径。</p>




<a name="audio-encoding"></a>

<h4>2.1.2　DAC 与 Wav2Vec2</h4>



返回关联图　[图 02 Conditioning](#vi-overview) · [图 04 RefinerDAC](#vi-finish) · [图 05 a_embed](#vi-prefill) · [图 06 a_embed](#vi-decode) · [图 07 ChunkAudioFeatures](#vi-clean) · [图 16 a_embed](#vi-refine)

<p>输入 Waveform [1,2,S] 为一条双声道波形，S 是每声道采样点数。DAC 对头部和主体分别编码，主体分段带 5 个 token 的重叠上下文。Wav2Vec2 处理拼接后的波形并转置。</p>


<p>DAC [1,64,A] 提供声学特征，Wav2Vec2 [1,768,A] 提供语音上下文。最后一轴是对齐的音频位置，A = 8 + 25N，N 为 Chunk 数。Backbone 切出同一时间区间后沿通道拼接为 832 维。Refiner 仅取 64 维 DAC。</p>


<div><table><tr><th>音频张量</th><th>Shape</th><th>数据来源</th><th>传入位置</th></tr>
<tr><td>PrefillAudioFeatures</td><td>[1,832,8]</td><td>起始 [0,8)，建立肖像对应的音频 KV</td><td><a href="#vi-prefill">PortraitPrefill</a> → PrefillAudioTokens</td></tr>
<tr><td>ChunkAudioFeatures</td><td>[1,832,25]</td><td>第 i 个 Chunk（从 1 计）的 [8 + 25(i − 1), 8 + 25i)，为三次去噪提供同一语音条件</td><td><a href="#vi-decode">DecodeChunk</a> → <a href="#vi-block">AudioTokens</a> → <a href="#vi-attn">AudioAttnIn</a></td></tr>
<tr><td>RefinerDAC</td><td>[1,64,25]</td><td>与 Backbone 取同一时间区间。Subsequent Chunk 在当前 25 行之前拼接上一 Chunk 的末尾 2 行，得到 27 个位置</td><td><a href="#vi-refine">Refiner</a> → <a href="#vi-refblock">RefAudioTokens</a> → <a href="#vi-joint">RefAudioAttnIn</a></td></tr>
</table></div>
<p>Backbone 将 [1,832,8] 或 [1,832,25] 转为按位置排列的行，TP4 切分后由 a_embed 将 832 维投影到 4096 维。每卡 Prefill 得到 [2,4096]，去噪得到 [Na,4096]，四卡 Na 合计 25。Refiner 将 [1,64,Ad] 转置为 [1,Ad,64]，投影得到 [1,Ad,4096]，First Chunk 的 Ad = 25，Subsequent Chunk 为 27。</p>




<a name="video-codecs"></a>

<h4>2.1.3　Wan2.2 与 LightVAE</h4>



返回关联图　[图 02 低分辨率 / WanEncoder / 高分辨率 / WanEncoder](#vi-overview) · [图 03 Source Video / WanEncoder / Reference Image / WanEncoder / RepeatLastFrame](#vi-editing) · [图 04 LightVAE / WanEncoder](#vi-finish)

<p>WanEncoder 将 RGB [1,3,F,H,W] 编码成 [1,48,1+(F−1)/4,H/16,W/16]，这里 F 为输入 Video Frame 数，取 1 或补齐后的 1 + 4k，编码后得到 1 + (F − 1) / 4 个 Latent Frame。单张肖像在 384² 和 768² 下分别对应 [1,48,1,24,24] 和 [1,48,1,48,48]，前者用于 Backbone，后者用于首次调用 Refiner。Editing 的 Source Video 先重复末个 Video Frame 补齐至至少 9 个 Video Frame，Reference Image 独立编码。Subsequent Chunk 的 AnchorLatent 只编码上一 Chunk 的最后一个 Video Frame。</p>


<p>LightVAE 将 RefinedLatent [1,48,n,2h,2w] 解码为 ChunkRGB [1,3,f,32h,32w]。First Chunk 的 f = 1 + 4(n−1)，Subsequent Chunk 的 f = 4n。解码器使用裁剪后的 LightVAE，基础通道 64。两者装入同一视频编解码对象。逐 Chunk 解码保留因果卷积状态。Chunk 间重编码末个 Video Frame 时，保存并恢复 Feature Cache，避免下一 Chunk 重新起算。</p>




<p><a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/vae.py#L245-L261">Latent 归一化</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/vae.py#L335-L379">逐 Chunk 解码</a></p>


<a name="avatar-inference"></a>


<a name="block"></a>

<h3>2.2　Avatar Pro · Backbone</h3>




<p>从肖像写入历史开始，沿每个 Chunk 的预测、提交和淘汰追踪 KV。<a href="#moe-block">MoEBlock</a> 展开每次前向的单层计算。</p>




<a name="portrait-prefill"></a>

<h4>2.2.1　PortraitPrefill · 肖像与条件写入</h4>






<a name="vi-prefill"></a>

**图 05　PortraitPrefill · 肖像前向与每层 KV Cache 写入**

t = 0 时，肖像的 576 个空间位置、起始 8 个音频位置和 T 个文本位置分别建立每层 KV Cache。TP4 的 KV 轴序为 [2,位置数,8,128]，第一轴区分 K 和 V，末两轴是每卡头数与头维。肖像本身保留为首个 Video Frame。

上层　[Avatar Pro · First Chunk 与 Subsequent Chunk 的流式推理 / PortraitPrefill](#vi-overview)

正文与表格　[patch_embed → 1.2.3　Backbone 权重 Shape](#core-pro) · [a_embed → 2.1.2　DAC 与 Wav2Vec2](#audio-encoding) · [c_embed → 2.1.1　T5Gemma 与文本投影](#text-projection)

[![图 05　PortraitPrefill · 肖像前向与每层 KV Cache 写入](../assets/graphs/vi-prefill.svg)](../assets/graphs/vi-prefill.svg)

TP4 将 576 个视频位置和 8 个音频位置分别切为每卡 144 行和 2 行。Nt 为本卡文本行数。各层写入旋转前的 K 和原始 V，CaptionCache 保存归一化后的 K 和原始 V。首维 2 表示成对的 K、V。这里仅追踪 KV Cache 输出。

[Mermaid 源码](../assets/graphs/vi-prefill.mmd)

<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L998-L1009">肖像入口 · 998–1009</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L214-L272">肖像前向 · 214–272</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L381-L405">提交 KV · 381–405</a></div>


<a name="decode-chunk"></a>

<h4>2.2.2　DecodeChunk · 速度预测与 Euler 更新</h4>






<a name="vi-decode"></a>

**图 06　DecodeChunk · 单次速度预测与 Euler 更新**

每个 Chunk 固定使用当前音频特征，依次在 t = 1、0.953125、0.75 预测速度。First Chunk 另在 t = 0 重算固定前缀，Subsequent Chunk 在第三次预测时直接提交。

上层　[Avatar Pro · First Chunk 与 Subsequent Chunk 的流式推理 / DecodeChunk](#vi-overview)

下层与关联图　[MoEBlock.avatar · 展开 → MoEBlock.avatar · Chunk 的单层残差](#vi-block) · [VideoHistory · KV Cache 来源 → VideoHistory · Subsequent Chunk 的音视频 KV 淘汰](#vi-history)

正文与表格　[patch_embed → 1.2.3　Backbone 权重 Shape](#core-pro) · [a_embed → 2.1.2　DAC 与 Wav2Vec2](#audio-encoding) · [FinalLayer → 1.5.2　First Chunk 与 Subsequent Chunk 的张量布局](#tensor-layout)

[![图 06　DecodeChunk · 单次速度预测与 Euler 更新](../assets/graphs/vi-decode.svg)](../assets/graphs/vi-decode.svg)

TP4 每卡 432 行视频和 Na 行音频，四卡的 Na 合计为 25。Kh、Ka0 是读入的历史视频和音频行数，First Chunk 分别为 576、8。图示提示词不变且 CaptionCache 命中。

[Mermaid 源码](../assets/graphs/vi-decode.mmd)

<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L283-L326">去噪与写回 · 283–326</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L503-L517">逐层调用 · 503–517</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L578-L586">输出汇聚 · 578–586</a></div>


<a name="steps"></a>

<h4>2.2.3　First Chunk · CleanForward 与固定前缀写回</h4>




<p><b>为什么还需要一次前向？</b> 第三次预测读取 t = 0.75 的视频状态，Euler 更新后才得到 t = 0 的 BodyLatent。固定前缀需要最终视频对应的 KV。默认策略在 First Chunk 额外执行一次 <code>forward_with_context(..., timestep=0.0, commit=True)</code>，重新生成 29 层的音视频 KV。</p>




<a name="vi-clean"></a>

**图 07　CleanForward · First Chunk 在 t = 0 重算并提交 KV**

第三次 Euler 更新得到 BodyLatent 后，以相同音频和条件再运行一次 29 层 Backbone。只提交各层 KV，速度输出丢弃，BodyLatent 原样进入 Refiner 路径。

上层　[Avatar Pro · First Chunk 与 Subsequent Chunk 的流式推理 / CleanForward](#vi-overview)

正文与表格　[ChunkAudioFeatures → 2.1.2　DAC 与 Wav2Vec2](#audio-encoding)

[![图 07　CleanForward · First Chunk 在 t = 0 重算并提交 KV](../assets/graphs/vi-clean.svg)](../assets/graphs/vi-clean.svg)

VideoHistory 与 AudioHistory 在此图的输入侧仅含肖像与起始音频，输出侧追加 CleanVideoKV 和 CleanAudioKV，成为固定前缀。每层保存旋转前的 K 和原始 V。图示两次逻辑追加，分页实现将音视频放在同一个 Chunk 中提交。UnusedVelocity 不参与 Euler 更新，输出 Video Frame 数不变。

[Mermaid 源码](../assets/graphs/vi-clean.mmd)


<div><table><tr><th>调用</th><th>输入</th><th>提交内容</th></tr>
<tr><td>First Chunk · PortraitPrefill</td><td>t = 0 的肖像</td><td>视频 576 行、音频 8 行，另建文本 KV</td></tr>
<tr><td>First Chunk · 三步去噪</td><td>t = 1、0.953125、0.75</td><td>仅更新视频，不提交当前 Chunk 的中间 KV</td></tr>
<tr><td>First Chunk · CleanForward</td><td>t = 0 的 BodyLatent（3 个 Latent Frame）</td><td>追加视频 1728 行、音频 25 行，固定前缀合计 2304 行和 33 行</td></tr>
<tr><td>Subsequent Chunk · 三步去噪</td><td>同样三次预测</td><td>第三次预测时提交 t = 0.75 的 KV，随后更新视频至 t = 0。跳过 CleanForward</td></tr></table></div>
<p>上述条件对应 Avatar 默认固定前缀 4 个 Latent Frame，即 1 个肖像 Latent Frame 和 3 个生成 Latent Frame。自定义固定前缀长度时，额外前向覆盖落入该前缀的生成 Chunk。Editing 不执行 CleanForward。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L259-L328">Prefill、去噪与额外前向 · 259–328</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L387-L411">提交历史 · 387–411</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L1039-L1051">原始 K 与 V · 1039–1051</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/kv_history.py#L11-L46">分页窗口 · 11–46</a></div>


<a name="kv-window"></a>

<h4>2.2.4　Subsequent Chunk · 音视频历史与滑动窗口</h4>






<a name="vi-history"></a>

**图 08　VideoHistory · Subsequent Chunk 的音视频 KV 淘汰**

First Chunk 写入固定前缀。Subsequent Chunk 的第三次预测在 t = 0.75 提交当前音视频 KV，超过上限后同步淘汰最早的非固定 Chunk。

上层　[DecodeChunk · 单次速度预测与 Euler 更新 / VideoHistory](#vi-decode)

[![图 08　VideoHistory · Subsequent Chunk 的音视频 KV 淘汰](../assets/graphs/vi-history.svg)](../assets/graphs/vi-history.svg)

<span>黑色实线为常规路径　<b>橙色虚线为 Subsequent Chunk</b>　<b>绿色虚线表示状态传递</b></span><br>裁剪后的 NextVideoHistory 与 NextAudioHistory 分别作为下一 Chunk 的 VideoRollingKV 和 AudioRollingKV。SinkVideoKV、SinkAudioKV 是 CleanForward 提交后的固定前缀。滚动区保留最近 5 个非固定 Chunk，KrNext = min(Kr + 1728, 8640)，KaNext = min(Ka + 25, 125)。历史视频长度 Kh = 2304 + Kr，音频长度 Ka0 = 33 + Ka，上限分别为 10944 和 158。当前 25 行音频额外参与 Attention，连同历史最多 183 行。

[Mermaid 源码](../assets/graphs/vi-history.mmd)


<details><summary>展开核算满历史的 K/V 长度</summary><p>写回后最多保留 视频分支的 19 个 Latent Frame 的 KV。以 60 × 34 网格和 T = 512 为例，查询包含 3 × 2040 行，历史加当前共 22 × 2040 行。音频历史为 8 + 6 × 25，当前另有 25。最终视频 K/V 长度为 44,880 + 183 + 512 = <b>45,575</b>。只计算 19 × 2040 + 183 + 512 会漏掉当前 6,120 行。这是大画布推演，未在本次短视频中跑满。</p>

</details>




<a name="avatar-chunks"></a>

<h4>2.2.5　Chunk 索引 · 源码推演</h4>




<p>默认配置下，First Chunk 共 5 次 Backbone 前向，Subsequent Chunk 各 3 次。下方按固定提示词、无额外 Reference Image 推演。</p>


<p>First Chunk 的视频 K/V 长度为 2337 + T。Subsequent Chunk 从 4090 + T 增至 12855 + T。First Chunk 额外执行 PortraitPrefill 和 CleanForward。</p>


<p>Euler 时间序列为 <code>1 → 0.953125 → 0.75 → 0</code>，更新式为 <code>x ← x + (t′ − t)v</code>。固定保留的 Sink KV 覆盖肖像和首批 3 个生成 Latent Frame。滑动窗口最多保留后续 15 个 Latent Frame，达到上限后按 Chunk 淘汰最早的 3 个 Latent Frame。</p>


<div>完整 Chunk 示例　N = (F − 1) / 12　 ·　Backbone 前向 = 3N + 2　 ·　25 个 Video Frame 对应 8 次 × 29 层 = 232 次层调用 / rank</div>
<p>单一提示词、默认 KV Cache 策略下，37 个 Video Frame 会得到 5 + 3 + 3 = 11 次前向。KV Cache 按层保存未旋转的视频和音频 K，以及对应 V，读取历史时重新施加位置编码。离线列表 KV Cache 与可选的分页历史有独立的写入分支。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L957-L1009">pipeline_vidu_s3.py · 957–1009</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L249-L328">moe_backbone.py · 249–328</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L397-L411">moe_backbone.py · 397–411</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L519-L529">moe_backbone.py · 519–529</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/kv_history.py#L10-L28">kv_history.py · 10–28</a></div>
<a name="residual-block"></a>


<a name="moe-block"></a>

<h4>2.2.6　MoEBlock.avatar · 单层残差与 FFN</h4>




<p><a href="#vi-decode">DecodeChunk</a> 每次前向依次调用 29 层 <code>MoEBlock.avatar</code>。每层先通过 <a href="#mask">MoEAttention.avatar</a> 更新 Video 和 Audio 残差，再分别执行 FFN。Video 走 <code>x_mlp</code>，Block 0 为 DenseMLP，Block 1–28 为 <a href="#vi-moe">MoE</a>。Audio 始终走独立的 Dense <code>a_mlp</code>。<a href="#edit-moe-block">Editing Pro</a> 复用同一 Block 类，单独处理 Target 和 Source。</p>




<a name="vi-block"></a>

**图 09　MoEBlock.avatar · Chunk 的单层残差**

29 层逐层更新视频和音频表示。TP4 每卡的 VideoTokens → VideoStates 保持 [432,4096]，AudioTokens → AudioStates 保持 [Na,4096]。行数对应本卡位置数，末层仅视频表示送入 FinalLayer。

上层　[DecodeChunk · 单次速度预测与 Euler 更新 / MoEBlock.avatar](#vi-decode)

下层与关联图　[MoEAttention.avatar · 展开 → MoEAttention.avatar · 视频与音频 Query](#vi-attn) · [MoE · 展开 → MoE · 路由、专家计算与 ReduceScatter](#vi-moe)

正文与表格　[DenseMLP → 1.2.3　Backbone 权重 Shape](#core-pro)

[![图 09　MoEBlock.avatar · Chunk 的单层残差](../assets/graphs/vi-block.svg)](../assets/graphs/vi-block.svg)

TP4 每卡视频 432 行，音频 Na 行。视频第 0 层使用 DenseMLP，第 1–28 层使用 MoE。音频始终调用 a_mlp。历史 K 在 Attention 内部按新坐标旋转，文本 KV 直接复用。图中省略可选参考支路。

[Mermaid 源码](../assets/graphs/vi-block.mmd)

<p>Attention 和 FFN 都采用 RMSNorm、缩放、子层计算、输出归一化、门控和残差相加的顺序。文本 KV 命中时跳过文本投影。</p>


<a name="attention"></a>
<span></span><span></span><span></span>


<a name="mask"></a>

<h4>2.2.7　MoEAttention.avatar · 音视频分支与 FA Mask</h4>



返回关联图　[图 10 VideoQuery / attend / RotAudioQ / attend](#vi-attn)




<a name="vi-attn"></a>

**图 10　MoEAttention.avatar · 视频与音频 Query**

调制后的视频 [432,4096] 和音频 [Na,4096] 分别生成 Query。可见的 K/V 数量决定上下文长度，返回的 VideoAttnOut 和 AudioAttnOut 仍与各自输入同形，供残差相加。

上层　[MoEBlock.avatar · Chunk 的单层残差 / MoEAttention.avatar](#vi-block)

下层与关联图　[VideoQ / apply_rotary · 展开 → apply_rotary · 视频三轴与音频时间轴](#vi-rope) · [VideoK / apply_rotary · 展开 → apply_rotary · 视频三轴与音频时间轴](#vi-rope) · [AudioQ / apply_rotary · 展开 → apply_rotary · 视频三轴与音频时间轴](#vi-rope) · [AudioK / apply_rotary · 展开 → apply_rotary · 视频三轴与音频时间轴](#vi-rope)

正文与表格　[x_qkv → 1.2.4　Attention 权重 Shape](#attention-weights) · [a_qkv → 1.2.4　Attention 权重 Shape](#attention-weights) · [VideoQuery / attend → 2.2.7　MoEAttention.avatar · 音视频分支与 FA Mask](#mask) · [RotAudioQ / attend → 2.2.7　MoEAttention.avatar · 音视频分支与 FA Mask](#mask)

[![图 10　MoEAttention.avatar · 视频与音频 Query](../assets/graphs/vi-attn.svg)](../assets/graphs/vi-attn.svg)

TP4 每卡 8 头。VideoContext 按历史视频、历史音频、参考、当前视频、当前音频、文本拼接，Kv = Kh + Ka0 + R + 1728 + 25 + T。音频 KV 只拼接历史音频、当前音频、文本，Ka = Ka0 + 25 + T。两路共用历史音频、当前音频和文本 KV。Stack 表示 K/V 配对的逻辑视图。

[Mermaid 源码](../assets/graphs/vi-attn.mmd)

<p><b>音频 Query 在哪里计算？</b> 每层的 <code>MoEBlock.avatar</code> 将调制后的视频和音频一起传给 <code>self_attention.avatar</code>。在 <code>MoEAttention.avatar</code> 内，<code>a_qkv</code> 生成 AudioQ、AudioK、AudioV。视频预测读取 RotAudioK、AudioV。随后 <code>attend</code> 使用 RotAudioQ，只读取音频和文本，结果经 <code>a_proj</code> 和 ReduceScatter 返回 AudioAttnOut，再进入本层音频残差与 <code>a_mlp</code>。这里没有独立的 AudioAttention 类。Refiner 则将音视频 Query 拼接后执行 Joint Attention。</p>

<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L1239-L1272">调用与残差 · 1239–1272</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L960-L1009">音视频投影 · 960–1009</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L1039-L1051">两次 attend 与文本条件 · 1039–1051</a></div>


<a href="#vi-attn">↑ 返回架构图</a>

<details><summary>PortraitPrefill</summary>
<p><b>FA 1　VideoQuery</b> <code>[576,8,128]</code>　<b>VideoContext</b> <code>[584 + T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　PortraitLatent → PrefillAudioTokens → CaptionCache</p>


<p><b>FA 2　RotAudioQ</b> <code>[8,8,128]</code>　<b>AudioContext</b> <code>[8 + T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　PrefillAudioTokens → CaptionCache</p>


<p><b>FA 3　Text Query</b> <code>[T,8,128]</code>　<b>CaptionCache</b> <code>[T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　CaptionCache</p>


<p>t = 0。肖像与起始音频写入历史，提示词建立 CaptionCache。 文本缓存未命中，非末层计算文本 Query。</p>


<p>虚线划分独立 FA，各自执行 Softmax。灰格表示该调用未读取对应 Key。</p>


<a href="../assets/masks/vi-attn-mask-1.svg"><img src="../assets/masks/vi-attn-mask-1.svg" alt="Avatar Pro · Attention · PortraitPrefill · 示例 7 × 7"></a>
<p><b>Portrait</b> = PortraitLatent　·　<b>Audio</b> = PrefillAudioTokens　·　<b>Text</b> = CaptionCache　·　<b>Video Q</b> = VideoQuery　·　<b>Audio Q</b> = RotAudioQ　·　<b>Text Q</b> = Text Query</p>


</details>



<details><summary>First Chunk · C1</summary>
<p><b>FA 1　VideoQuery</b> <code>[1728,8,128]</code>　<b>VideoContext</b> <code>[2337 + T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　PastVideoKV · Portrait → PastAudioKV · Prefill → ChunkVideoKV · C1 → ChunkAudioKV · C1 → CaptionCache</p>


<p><b>FA 2　RotAudioQ</b> <code>[25,8,128]</code>　<b>AudioContext</b> <code>[33 + T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　PastAudioKV · Prefill → ChunkAudioKV · C1 → CaptionCache</p>


<p>t = 1、0.953125、0.75。三次预测读取同一肖像历史，暂不提交视频。</p>


<p>虚线划分独立 FA，各自执行 Softmax。灰格表示该调用未读取对应 Key。</p>


<a href="../assets/masks/vi-attn-mask-2.svg"><img src="../assets/masks/vi-attn-mask-2.svg" alt="Avatar Pro · Attention · First Chunk · C1 · 示例 12 × 19"></a>
<p><b>Hist V</b> = PastVideoKV　·　<b>Hist A</b> = PastAudioKV　·　<b>Video</b> = ChunkVideoKV　·　<b>Audio</b> = ChunkAudioKV　·　<b>Text</b> = CaptionCache　·　<b>Video Q</b> = VideoQuery　·　<b>Audio Q</b> = RotAudioQ</p>


</details>



<details><summary>CleanForward</summary>
<p><b>FA 1　VideoQuery</b> <code>[1728,8,128]</code>　<b>VideoContext</b> <code>[2337 + T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　PastVideoKV · Portrait → PastAudioKV · Prefill → ChunkVideoKV · C1 → ChunkAudioKV · C1 → CaptionCache</p>


<p><b>FA 2　RotAudioQ</b> <code>[25,8,128]</code>　<b>AudioContext</b> <code>[33 + T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　PastAudioKV · Prefill → ChunkAudioKV · C1 → CaptionCache</p>


<p>t = 0。使用最终 BodyLatent 重算视频 KV，连同音频固定为前缀。</p>


<p>虚线划分独立 FA，各自执行 Softmax。灰格表示该调用未读取对应 Key。</p>


<a href="../assets/masks/vi-attn-mask-3.svg"><img src="../assets/masks/vi-attn-mask-3.svg" alt="Avatar Pro · Attention · CleanForward · 示例 12 × 19"></a>
<p><b>Hist V</b> = PastVideoKV　·　<b>Hist A</b> = PastAudioKV　·　<b>Video</b> = ChunkVideoKV　·　<b>Audio</b> = ChunkAudioKV　·　<b>Text</b> = CaptionCache　·　<b>Video Q</b> = VideoQuery　·　<b>Audio Q</b> = RotAudioQ</p>


</details>



<details><summary>Subsequent Chunk · C2</summary>
<p><b>FA 1　VideoQuery</b> <code>[1728,8,128]</code>　<b>VideoContext</b> <code>[4090 + T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　PastVideoKV · Portrait → PastVideoKV · C1 → PastAudioKV · Prefill → PastAudioKV · C1 → ChunkVideoKV · C2 → ChunkAudioKV · C2 → CaptionCache</p>


<p><b>FA 2　RotAudioQ</b> <code>[25,8,128]</code>　<b>AudioContext</b> <code>[58 + T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　PastAudioKV · Prefill → PastAudioKV · C1 → ChunkAudioKV · C2 → CaptionCache</p>


<p>末次预测提交 t = 0.75 的 KV，随后更新视频至 t = 0。</p>


<p>虚线划分独立 FA，各自执行 Softmax。灰格表示该调用未读取对应 Key。</p>


<a href="../assets/masks/vi-attn-mask-4.svg"><img src="../assets/masks/vi-attn-mask-4.svg" alt="Avatar Pro · Attention · Subsequent Chunk · C2 · 示例 12 × 31"></a>
<p><b>Hist V</b> = PastVideoKV　·　<b>Hist A</b> = PastAudioKV　·　<b>Video</b> = ChunkVideoKV　·　<b>Audio</b> = ChunkAudioKV　·　<b>Text</b> = CaptionCache　·　<b>Video Q</b> = VideoQuery　·　<b>Audio Q</b> = RotAudioQ</p>


</details>



<details><summary>C2 · 更新提示词</summary>
<p><b>FA 1　VideoQuery</b> <code>[1728,8,128]</code>　<b>VideoContext</b> <code>[4090 + T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　PastVideoKV · Portrait → PastVideoKV · C1 → PastAudioKV · Prefill → PastAudioKV · C1 → ChunkVideoKV · C2 → ChunkAudioKV · C2 → CaptionCache</p>


<p><b>FA 2　RotAudioQ</b> <code>[25,8,128]</code>　<b>AudioContext</b> <code>[58 + T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　PastAudioKV · Prefill → PastAudioKV · C1 → ChunkAudioKV · C2 → CaptionCache</p>


<p><b>FA 3　Text Query</b> <code>[T,8,128]</code>　<b>CaptionCache</b> <code>[T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　CaptionCache</p>


<p>末次预测提交 t = 0.75 的 KV，随后更新视频至 t = 0。 文本缓存未命中，非末层计算文本 Query。</p>


<p>虚线划分独立 FA，各自执行 Softmax。灰格表示该调用未读取对应 Key。</p>


<a href="../assets/masks/vi-attn-mask-5.svg"><img src="../assets/masks/vi-attn-mask-5.svg" alt="Avatar Pro · Attention · C2 · 更新提示词 · 示例 14 × 31"></a>
<p><b>Hist V</b> = PastVideoKV　·　<b>Hist A</b> = PastAudioKV　·　<b>Video</b> = ChunkVideoKV　·　<b>Audio</b> = ChunkAudioKV　·　<b>Text</b> = CaptionCache　·　<b>Video Q</b> = VideoQuery　·　<b>Audio Q</b> = RotAudioQ　·　<b>Text Q</b> = Text Query</p>


</details>



<details><summary>C2 · Reference Image</summary>
<p><b>FA 1　Reference Query</b> <code>[R,8,128]</code>　<b>ReferenceKV</b> <code>[R,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　ReferenceKV</p>


<p><b>FA 2　VideoQuery</b> <code>[1728,8,128]</code>　<b>VideoContext</b> <code>[4090 + R + T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　PastVideoKV · Portrait → PastVideoKV · C1 → PastAudioKV · Prefill → PastAudioKV · C1 → ReferenceKV → ChunkVideoKV · C2 → ChunkAudioKV · C2 → CaptionCache</p>


<p><b>FA 3　RotAudioQ</b> <code>[25,8,128]</code>　<b>AudioContext</b> <code>[58 + T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　PastAudioKV · Prefill → PastAudioKV · C1 → ChunkAudioKV · C2 → CaptionCache</p>


<p>一张 Reference Image，构建 ReferenceKV。 额外输入一张 Reference Image。ReferenceKV 仅加入视频路径，音频仍按原顺序读取。 末次预测提交 t = 0.75 的 KV，随后更新视频至 t = 0。</p>


<p>虚线划分独立 FA，各自执行 Softmax。灰格表示该调用未读取对应 Key。</p>


<a href="../assets/masks/vi-attn-mask-6.svg"><img src="../assets/masks/vi-attn-mask-6.svg" alt="Avatar Pro · Attention · C2 · Reference Image · 示例 15 × 34"></a>
<p><b>Hist V</b> = PastVideoKV　·　<b>Hist A</b> = PastAudioKV　·　<b>Ref</b> = ReferenceKV　·　<b>Video</b> = ChunkVideoKV　·　<b>Audio</b> = ChunkAudioKV　·　<b>Text</b> = CaptionCache　·　<b>Ref Q</b> = Reference Query　·　<b>Video Q</b> = VideoQuery　·　<b>Audio Q</b> = RotAudioQ</p>


</details>



<details><summary>满历史 · C7</summary>
<p><b>FA 1　VideoQuery</b> <code>[1728,8,128]</code>　<b>VideoContext</b> <code>[12855 + T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　PastVideoKV · Portrait → PastVideoKV · C1 → PastVideoKV · C2 → PastVideoKV · C3 → PastVideoKV · C4 → PastVideoKV · C5 → PastVideoKV · C6 → PastAudioKV · Prefill → PastAudioKV · C1 → PastAudioKV · C2 → PastAudioKV · C3 → PastAudioKV · C4 → PastAudioKV · C5 → PastAudioKV · C6 → ChunkVideoKV · C7 → ChunkAudioKV · C7 → CaptionCache</p>


<p><b>FA 2　RotAudioQ</b> <code>[25,8,128]</code>　<b>AudioContext</b> <code>[183 + T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　PastAudioKV · Prefill → PastAudioKV · C1 → PastAudioKV · C2 → PastAudioKV · C3 → PastAudioKV · C4 → PastAudioKV · C5 → PastAudioKV · C6 → ChunkAudioKV · C7 → CaptionCache</p>


<p>读取固定前缀和 C2–C6。提交 C7 后淘汰 C2。</p>


<p>虚线划分独立 FA，各自执行 Softmax。灰格表示该调用未读取对应 Key。</p>


<a href="../assets/masks/vi-attn-mask-7.svg"><img src="../assets/masks/vi-attn-mask-7.svg" alt="Avatar Pro · Attention · 满历史 · C7 · 示例 12 × 91"></a>
<p><b>Hist V</b> = PastVideoKV　·　<b>Hist A</b> = PastAudioKV　·　<b>Video</b> = ChunkVideoKV　·　<b>Audio</b> = ChunkAudioKV　·　<b>Text</b> = CaptionCache　·　<b>Video Q</b> = VideoQuery　·　<b>Audio Q</b> = RotAudioQ</p>


</details>



<details><summary>首次淘汰后 · C8</summary>
<p><b>FA 1　VideoQuery</b> <code>[1728,8,128]</code>　<b>VideoContext</b> <code>[12855 + T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　PastVideoKV · Portrait → PastVideoKV · C1 → PastVideoKV · C3 → PastVideoKV · C4 → PastVideoKV · C5 → PastVideoKV · C6 → PastVideoKV · C7 → PastAudioKV · Prefill → PastAudioKV · C1 → PastAudioKV · C3 → PastAudioKV · C4 → PastAudioKV · C5 → PastAudioKV · C6 → PastAudioKV · C7 → ChunkVideoKV · C8 → ChunkAudioKV · C8 → CaptionCache</p>


<p><b>FA 2　RotAudioQ</b> <code>[25,8,128]</code>　<b>AudioContext</b> <code>[183 + T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　PastAudioKV · Prefill → PastAudioKV · C1 → PastAudioKV · C3 → PastAudioKV · C4 → PastAudioKV · C5 → PastAudioKV · C6 → PastAudioKV · C7 → ChunkAudioKV · C8 → CaptionCache</p>


<p>保留肖像、C1 和 C3–C7。视频和音频历史均无 C2。</p>


<p>虚线划分独立 FA，各自执行 Softmax。灰格表示该调用未读取对应 Key。</p>


<a href="../assets/masks/vi-attn-mask-8.svg"><img src="../assets/masks/vi-attn-mask-8.svg" alt="Avatar Pro · Attention · 首次淘汰后 · C8 · 示例 12 × 91"></a>
<p><b>Hist V</b> = PastVideoKV　·　<b>Hist A</b> = PastAudioKV　·　<b>Video</b> = ChunkVideoKV　·　<b>Audio</b> = ChunkAudioKV　·　<b>Text</b> = CaptionCache　·　<b>Video Q</b> = VideoQuery　·　<b>Audio Q</b> = RotAudioQ</p>


</details>




<p>纵轴为 Query，横轴为 Key。可见格按 Key 类型着色，灰格不可见，数字为组内 Token 编号。每格代表一对示例 Token。Shape 按实际序列标注，图中序列按组压缩。长图可横向滚动，点击查看原图。</p>


<p>以下按 TP4 每卡 8 头展示非末层。每个 Latent Frame 的 576 个位置缩为 3 格，深线分隔相邻 Latent Frame。Prefill 与当前 Chunk 的 8、25 个音频位置分别缩为 2、3 格，文本用 2 格表示。按调用顺序合并 Query 行，Key 列按各分支的相对顺序对齐。对照<a href="#vi-history">历史淘汰</a>和<a href="#vi-clean">CleanForward</a>。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L989-L1051">Avatar 的 K/V 拼接与分路调用</a></div>
<a name="qk-position"></a>


<a name="positions"></a>

<h4>2.2.8　RoPE · 视频三轴与音频时间轴</h4>






<a name="vi-rope"></a>

**图 11　apply_rotary · 视频三轴与音频时间轴**

每卡旋转视频 Q/K [1728,8,128] 和音频 Q/K [25,8,128]。首轴是位置，旋转后位置数、头数和头维保持不变。视频身份向量在调用方相加。

上层　[MoEAttention.avatar · 视频与音频 Query / VideoQ / apply_rotary](#vi-attn) · [MoEAttention.avatar · 视频与音频 Query / VideoK / apply_rotary](#vi-attn) · [MoEAttention.avatar · 视频与音频 Query / AudioQ / apply_rotary](#vi-attn) · [MoEAttention.avatar · 视频与音频 Query / AudioK / apply_rotary](#vi-attn)

[![图 11　apply_rotary · 视频三轴与音频时间轴](../assets/graphs/vi-rope.svg)](../assets/graphs/vi-rope.svg)

每头 128 维。视频按时间、高度和宽度分成 32、48、48 维，音频使用独立时间坐标。V 不旋转。

[Mermaid 源码](../assets/graphs/vi-rope.mmd)

<p>视频 Q/K 按头归一化，旋转后再加身份向量。KV Cache 保存旋转前的 K，窗口滚动后按新位置重新旋转。Editing 对参考和源片段另施加 Segment RoPE。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L433-L482">moe_backbone.py · 433–482</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L958-L1051">moe_backbone.py · 958–1051</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/kernels/rope.py#L321-L355">kernels/rope.py · 321–355</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/utils.py#L188-L206">utils.py · 188–206</a></div>


<a name="moe"></a>

<h4>2.2.9　MoE · 专家路由与 TP4</h4>






<a name="vi-moe"></a>

**图 12　MoE · 路由、专家计算与 ReduceScatter**

仅在 MoEBlock.avatar 第 1–28 层的第二条残差路径执行。每卡输入和输出均为 [432,4096]，第 0 层绕过该分支。

上层　[MoEBlock.avatar · Chunk 的单层残差 / MoE](#vi-block)

正文与表格　[TopK → 1.1.1　Backbone 与 Refiner · 层数与专家规格](#layer-spec) · [FC1 / GroupedLinear → 1.2.5　MoE 路由与专家权重 Shape](#backbone-weights) · [FC2 / GroupedLinear → 1.2.5　MoE 路由与专家权重 Shape](#backbone-weights) · [路由投影 / Linear → 1.2.5　MoE 路由与专家权重 Shape](#backbone-weights) · [专家打分 / Linear → 1.2.5　MoE 路由与专家权重 Shape](#backbone-weights)

[![图 12　MoE · 路由、专家计算与 ReduceScatter](../assets/graphs/vi-moe.svg)](../assets/graphs/vi-moe.svg)

TP4 每卡 432 行。13824 为 1728 × 8 次逻辑分派，图中不含专家计算的额外对齐行。

[Mermaid 源码](../assets/graphs/vi-moe.mmd)


<p>视频每层先经过调制与 Attention 残差，再进入调制后的 FFN 和第二次残差。Block 0 的视频 FFN 是宽度 24,576 的 Dense，Block 1–28 各有 256 个 Routed Experts，Top-K = 8，无 Shared Expert。音频 FFN 和保留的文本 FFN 使用宽度 16,320 的普通 MLP。</p>



<p>路由先对合并后的 256 路 RouterLogits 做 sigmoid。专家偏置只用于 Top-K 选取，计算混合权重时取原始分数，并对选中的 8 项重新归一化。一次 1,728 行的视频调用产生 13,824 条专家分派，实际各专家负载取决于输入。</p>


<div><table><tr><th>位置</th><th>TP4 计算</th><th>容易说明之处</th></tr><tr><td>Attention</td><td>32 头 ÷ 4 = 每卡 8 头，头维 128</td><td>视频输出通过 heads_to_sequence 交换后投影</td></tr><tr><td>专家 FFN</td><td>逻辑宽度 1920，按 4 × 128 对齐为 2048，每卡 512</td><td>256 个专家各自切片，不等同于每卡独占 64 个专家</td></tr><tr><td>集合通信</td><td>Attention、条件流、Router 和专家输出分别通信</td><td>每层固定两次通信不足以描述这条路径</td></tr></table></div>
<p>按一次乘加计 2 FLOPs，First Chunk 的 28 个 MoE 层在一次前向中，仅专家两次线性投影的逻辑计算量为 4 × 1728 × 8 × 4096 × 1920 × 28 ≈ 12.18 TFLOP。未计补齐、Attention、条件流、路由和通信。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L734-L795">moe_backbone.py · 734–795</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L835-L868">moe_backbone.py · 835–868</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L1160-L1206">moe_backbone.py · 1160–1206</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L1236-L1277">moe_backbone.py · 1236–1277</a></div>


<a name="editing"></a>

<h3>2.3　Editing Pro · Backbone</h3>




<p>沿用<a href="#edit-chunks">Chunk 索引</a>中的单张 Reference Image 示例。M = hw = R = 576，T = 128。目标、源和参考网格各缩为 3 格，文本缩为 2 格。切换前向阶段可见哪些位置仅保留 K/V。</p>


<a name="edit-conditions"></a>
<span></span>


<a name="mask-edit"></a>

<h4>2.3.1　Static Prefill · 静态条件与 FA Mask</h4>



返回关联图　[图 13 Reference / MoEBlock.prefill_editing](#vi-static)




<a name="vi-static"></a>

**图 13　prefill_editing · 静态条件预计算**

Reference Image 网格展平为 R 行，每个位置 48 维。Reference Image 和文本分别投影后，每层产生 EditRefKV [2,R,8,128] 与 EditTextKV [2,T,8,128]。两组静态条件均不含源 Latent Frame。

上层　[Editing Pro · First Chunk 与 Subsequent Chunk 的流式推理 / prefill_editing](#vi-editing)

正文与表格　[c_embed → 2.1.1　T5Gemma 与文本投影](#text-projection) · [patch_embed → 1.2.3　Backbone 权重 Shape](#core-pro) · [Reference / MoEBlock.prefill_editing → 2.3.1　Static Prefill · 静态条件与 FA Mask](#mask-edit)

[![图 13　prefill_editing · 静态条件预计算](../assets/graphs/vi-static.svg)](../assets/graphs/vi-static.svg)

R 为所有 Reference Image 网格行数之和。层内先汇聚 32 头，参考 Q/K 先做空间旋转再做段旋转。末端按 head_start 保留本卡 8 头，分层存入 static_conditions。

[Mermaid 源码](../assets/graphs/vi-static.mmd)

<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L530-L551">静态条件构造 · 530–551</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L1053-L1103">逐卡保存条件 · 1053–1103</a></div><p>指定 Omni 版本要求 Source Video 和 1–2 张 Reference Image。每张 Reference Image 独立保持宽高比，表示为 [1,48,1,hr,wr]。设源 Latent Frame 网格长度 M = h×w，参考总长度 R = Σ(hr×wr)，文本长度 T，历史目标长度 Kh。图中 F 表示编码后的源 Latent Frame 数。</p>




<a href="#vi-static">↑ 返回架构图</a>

<details><summary>Static Prefill</summary>
<p><b>FA 1　Reference Query</b> <code>[576,32,128]</code>　<b>EditRefKV / EditTextKV</b> <code>[704,32,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　EditRefKV → EditTextKV</p>


<p><b>FA 2　Text Query</b> <code>[128,32,128]</code>　<b>EditTextKV</b> <code>[128,32,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　EditTextKV</p>


<p>Pro 和 Mini 的非末层均以 32 头计算，按头分片保存 KV。Pro 末层仅保存 KV，不执行这两次 FA。 非末层的文本只读指令。</p>


<p>虚线划分独立 FA，各自执行 Softmax。灰格表示该调用未读取对应 Key。</p>


<a href="../assets/masks/vi-static-mask-edit-1.svg"><img src="../assets/masks/vi-static-mask-edit-1.svg" alt="Editing · Static Prefill · Static Prefill · 示例 5 × 5"></a>
<p><b>Ref</b> = EditRefKV　·　<b>Text</b> = EditTextKV　·　<b>Ref Q</b> = Reference Query　·　<b>Text Q</b> = Text Query</p>


</details>



<details><summary>Mini · Block 23</summary>
<p><b>Reference Query</b> <code>[576,32,128]</code>　<b>EditRefKV / EditTextKV</b> <code>[704,32,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　EditRefKV → EditTextKV</p>


<p>Mini 末层仅 Reference Query 执行 FA，仍读取 EditRefKV 和 EditTextKV。</p>


<a href="../assets/masks/vi-static-mask-edit-2.svg"><img src="../assets/masks/vi-static-mask-edit-2.svg" alt="Editing · Static Prefill · Mini · Block 23 · 示例 3 × 5"></a>
<p><b>Ref</b> = EditRefKV　·　<b>Text</b> = EditTextKV　·　<b>Ref Q</b> = Reference Query</p>


</details>




<a name="edit-forward"></a>
<span></span>


<a name="mask-target-pro"></a>

<h4>2.3.2　EditChunk · 两次前向与 FA Mask</h4>



返回关联图　[图 14 Target / FirstForward / Target / SecondForward](#vi-editstep)


<p>两次前向通过 ChunkKVWorkspace 传递 SourceKV，层内计算见 <a href="#edit-moe-block">MoEBlock.editing</a>。</p>




<a name="vi-editstep"></a>

**图 14　EditChunk · 两次前向与目标 KV 写回**

第一步联合处理源 Latent Frame 与目标噪声。第二步保留源 Latent Frame KV，仅更新目标。LowLatent [1,48,1,h,w] 是送往 Refiner 的1 个目标 Latent Frame，NextEditHistory 是下一次预测使用的历史。

上层　[Editing Pro · First Chunk 与 Subsequent Chunk 的流式推理 / EditChunk](#vi-editing)

正文与表格　[Target / FirstForward → 2.3.2　EditChunk · 两次前向与 FA Mask](#mask-target-pro) · [Target / SecondForward → 2.3.2　EditChunk · 两次前向与 FA Mask](#mask-target-pro)

[![图 14　EditChunk · 两次前向与目标 KV 写回](../assets/graphs/vi-editstep.svg)](../assets/graphs/vi-editstep.svg)

<span>黑色实线为常规路径　<b>橙色虚线为 Subsequent Chunk</b>　<b>绿色虚线表示状态传递</b></span><br>SecondForward 提交 TargetKV，追加到历史并裁剪成 NextEditHistory，供下一 Chunk 读取。两次前向各执行 29 层。第二次前向替换目标槽位，保留当前源 Latent Frame 和静态条件。每卡 8 头，ChunkKVWorkspace 的长度 K = Kh + 2hw + R + T，顺序为历史、目标、源、参考、文本。First Chunk Kh = 0，之后保留首个目标 Latent Frame 和最近 6 个 Latent Frame，Kn = min(Kh + hw, 7hw)。<a href="#edit-chunks">逐 Chunk 查看工作区与历史变化 ↓</a>

[Mermaid 源码](../assets/graphs/vi-editstep.mmd)


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L282-L325">两次前向 · 282–325</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L1104-L1157">源 Latent Frame 与目标 Attention · 1104–1157</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L588-L597">目标历史提交 · 588–597</a></div>
<div><table><tr><th>ChunkKVWorkspace · 每层区间</th><th>FirstForward · t = 1</th><th>SecondForward · t = 0.75</th></tr>
<tr><td>EditHistory [0, Kh)</td><td>取自上一 Chunk 提交的目标历史，First Chunk 为空</td><td>复用</td></tr>
<tr><td>TargetKV [Kh, Kh + hw)</td><td>从当前噪声投影</td><td>用更新后的目标覆盖该区间，提交新历史</td></tr>
<tr><td>SourceFrame 的 KV [Kh + hw, Kh + 2hw)</td><td>从当前 Chunk 源 Latent Frame 投影并施加源段位置编码</td><td>复用，不再传入源 Latent Frame</td></tr>
<tr><td>EditRefKV 与 EditTextKV · R + T 行</td><td>依次写入 Reference Image 和静态文本 KV</td><td>复用</td></tr></table></div>


<a href="#vi-editstep">↑ 返回架构图</a>

<details><summary>First Chunk · C1 · FirstForward</summary>
<p><b>FA 1　Target Query</b> <code>[576,8,128]</code>　<b>ChunkKVWorkspace</b> <code>[1856,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　TargetKV · C1 → SourceKV · C1 → EditRefKV → EditTextKV</p>


<p><b>FA 2　Source Query</b> <code>[576,8,128]</code>　<b>SourceKV</b> <code>[576,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　SourceKV · C1</p>


<p>t = 1。写入当前 SourceKV 与 TargetKV，暂不提交。 仅当前 SourceFrame 参与 Self-Attention，与 Target 分开归一化。Pro 末层省略此调用。</p>


<p>虚线划分独立 FA，各自执行 Softmax。灰格表示该调用未读取对应 Key。</p>


<a href="../assets/masks/vi-editstep-mask-target-pro-1.svg"><img src="../assets/masks/vi-editstep-mask-target-pro-1.svg" alt="Editing Pro · Target 与 Source · First Chunk · C1 · FirstForward · 示例 6 × 11"></a>
<p><b>Target</b> = TargetKV　·　<b>Source</b> = SourceKV　·　<b>Ref</b> = EditRefKV　·　<b>Text</b> = EditTextKV　·　<b>Target Q</b> = Target Query　·　<b>Source Q</b> = Source Query</p>


</details>



<details><summary>First Chunk · C1 · SecondForward</summary>
<p><b>Target Query</b> <code>[576,8,128]</code>　<b>ChunkKVWorkspace</b> <code>[1856,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　TargetKV · C1 → SourceKV · C1 → EditRefKV → EditTextKV</p>


<p>t = 0.75。复用 SourceKV，更新并提交 TargetKV。 Source 不再产生 Query。Target FA 仍保留 SourceKV 列。</p>


<a href="../assets/masks/vi-editstep-mask-target-pro-2.svg"><img src="../assets/masks/vi-editstep-mask-target-pro-2.svg" alt="Editing Pro · Target 与 Source · First Chunk · C1 · SecondForward · 示例 3 × 11"></a>
<p><b>Target</b> = TargetKV　·　<b>Source</b> = SourceKV　·　<b>Ref</b> = EditRefKV　·　<b>Text</b> = EditTextKV　·　<b>Target Q</b> = Target Query</p>


</details>



<details><summary>Subsequent Chunk · C2 · FirstForward</summary>
<p><b>FA 1　Target Query</b> <code>[576,8,128]</code>　<b>ChunkKVWorkspace</b> <code>[2432,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　EditHistory · C1 → TargetKV · C2 → SourceKV · C2 → EditRefKV → EditTextKV</p>


<p><b>FA 2　Source Query</b> <code>[576,8,128]</code>　<b>SourceKV</b> <code>[576,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　SourceKV · C2</p>


<p>t = 1。写入当前 SourceKV 与 TargetKV，暂不提交。 仅当前 SourceFrame 参与 Self-Attention，与 Target 分开归一化。Pro 末层省略此调用。</p>


<p>虚线划分独立 FA，各自执行 Softmax。灰格表示该调用未读取对应 Key。</p>


<a href="../assets/masks/vi-editstep-mask-target-pro-3.svg"><img src="../assets/masks/vi-editstep-mask-target-pro-3.svg" alt="Editing Pro · Target 与 Source · Subsequent Chunk · C2 · FirstForward · 示例 6 × 14"></a>
<p><b>Hist</b> = EditHistory　·　<b>Target</b> = TargetKV　·　<b>Source</b> = SourceKV　·　<b>Ref</b> = EditRefKV　·　<b>Text</b> = EditTextKV　·　<b>Target Q</b> = Target Query　·　<b>Source Q</b> = Source Query</p>


</details>



<details><summary>Subsequent Chunk · C2 · SecondForward</summary>
<p><b>Target Query</b> <code>[576,8,128]</code>　<b>ChunkKVWorkspace</b> <code>[2432,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　EditHistory · C1 → TargetKV · C2 → SourceKV · C2 → EditRefKV → EditTextKV</p>


<p>t = 0.75。复用 SourceKV，更新并提交 TargetKV。 Source 不再产生 Query。Target FA 仍保留 SourceKV 列。</p>


<a href="../assets/masks/vi-editstep-mask-target-pro-4.svg"><img src="../assets/masks/vi-editstep-mask-target-pro-4.svg" alt="Editing Pro · Target 与 Source · Subsequent Chunk · C2 · SecondForward · 示例 3 × 14"></a>
<p><b>Hist</b> = EditHistory　·　<b>Target</b> = TargetKV　·　<b>Source</b> = SourceKV　·　<b>Ref</b> = EditRefKV　·　<b>Text</b> = EditTextKV　·　<b>Target Q</b> = Target Query</p>


</details>



<details><summary>满历史 · C8 · FirstForward</summary>
<p><b>FA 1　Target Query</b> <code>[576,8,128]</code>　<b>ChunkKVWorkspace</b> <code>[5888,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　EditHistory · C1 → EditHistory · C2 → EditHistory · C3 → EditHistory · C4 → EditHistory · C5 → EditHistory · C6 → EditHistory · C7 → TargetKV · C8 → SourceKV · C8 → EditRefKV → EditTextKV</p>


<p><b>FA 2　Source Query</b> <code>[576,8,128]</code>　<b>SourceKV</b> <code>[576,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　SourceKV · C8</p>


<p>t = 1。写入当前 SourceKV 与 TargetKV，暂不提交。 仅当前 SourceFrame 参与 Self-Attention，与 Target 分开归一化。Pro 末层省略此调用。</p>


<p>虚线划分独立 FA，各自执行 Softmax。灰格表示该调用未读取对应 Key。</p>


<a href="../assets/masks/vi-editstep-mask-target-pro-5.svg"><img src="../assets/masks/vi-editstep-mask-target-pro-5.svg" alt="Editing Pro · Target 与 Source · 满历史 · C8 · FirstForward · 示例 6 × 32"></a>
<p><b>Hist</b> = EditHistory　·　<b>Target</b> = TargetKV　·　<b>Source</b> = SourceKV　·　<b>Ref</b> = EditRefKV　·　<b>Text</b> = EditTextKV　·　<b>Target Q</b> = Target Query　·　<b>Source Q</b> = Source Query</p>


</details>



<details><summary>满历史 · C8 · SecondForward</summary>
<p><b>Target Query</b> <code>[576,8,128]</code>　<b>ChunkKVWorkspace</b> <code>[5888,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　EditHistory · C1 → EditHistory · C2 → EditHistory · C3 → EditHistory · C4 → EditHistory · C5 → EditHistory · C6 → EditHistory · C7 → TargetKV · C8 → SourceKV · C8 → EditRefKV → EditTextKV</p>


<p>t = 0.75。复用 SourceKV，更新并提交 TargetKV。提交后淘汰 C2。 Source 不再产生 Query。Target FA 仍保留 SourceKV 列。</p>


<a href="../assets/masks/vi-editstep-mask-target-pro-6.svg"><img src="../assets/masks/vi-editstep-mask-target-pro-6.svg" alt="Editing Pro · Target 与 Source · 满历史 · C8 · SecondForward · 示例 3 × 32"></a>
<p><b>Hist</b> = EditHistory　·　<b>Target</b> = TargetKV　·　<b>Source</b> = SourceKV　·　<b>Ref</b> = EditRefKV　·　<b>Text</b> = EditTextKV　·　<b>Target Q</b> = Target Query</p>


</details>



<details><summary>首次淘汰后 · C9 · FirstForward</summary>
<p><b>FA 1　Target Query</b> <code>[576,8,128]</code>　<b>ChunkKVWorkspace</b> <code>[5888,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　EditHistory · C1 → EditHistory · C3 → EditHistory · C4 → EditHistory · C5 → EditHistory · C6 → EditHistory · C7 → EditHistory · C8 → TargetKV · C9 → SourceKV · C9 → EditRefKV → EditTextKV</p>


<p><b>FA 2　Source Query</b> <code>[576,8,128]</code>　<b>SourceKV</b> <code>[576,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　SourceKV · C9</p>


<p>t = 1。写入当前 SourceKV 与 TargetKV，暂不提交。 仅当前 SourceFrame 参与 Self-Attention，与 Target 分开归一化。Pro 末层省略此调用。</p>


<p>虚线划分独立 FA，各自执行 Softmax。灰格表示该调用未读取对应 Key。</p>


<a href="../assets/masks/vi-editstep-mask-target-pro-7.svg"><img src="../assets/masks/vi-editstep-mask-target-pro-7.svg" alt="Editing Pro · Target 与 Source · 首次淘汰后 · C9 · FirstForward · 示例 6 × 32"></a>
<p><b>Hist</b> = EditHistory　·　<b>Target</b> = TargetKV　·　<b>Source</b> = SourceKV　·　<b>Ref</b> = EditRefKV　·　<b>Text</b> = EditTextKV　·　<b>Target Q</b> = Target Query　·　<b>Source Q</b> = Source Query</p>


</details>



<details><summary>首次淘汰后 · C9 · SecondForward</summary>
<p><b>Target Query</b> <code>[576,8,128]</code>　<b>ChunkKVWorkspace</b> <code>[5888,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　EditHistory · C1 → EditHistory · C3 → EditHistory · C4 → EditHistory · C5 → EditHistory · C6 → EditHistory · C7 → EditHistory · C8 → TargetKV · C9 → SourceKV · C9 → EditRefKV → EditTextKV</p>


<p>t = 0.75。复用 SourceKV，更新并提交 TargetKV。 Source 不再产生 Query。Target FA 仍保留 SourceKV 列。</p>


<a href="../assets/masks/vi-editstep-mask-target-pro-8.svg"><img src="../assets/masks/vi-editstep-mask-target-pro-8.svg" alt="Editing Pro · Target 与 Source · 首次淘汰后 · C9 · SecondForward · 示例 3 × 32"></a>
<p><b>Hist</b> = EditHistory　·　<b>Target</b> = TargetKV　·　<b>Source</b> = SourceKV　·　<b>Ref</b> = EditRefKV　·　<b>Text</b> = EditTextKV　·　<b>Target Q</b> = Target Query</p>


</details>






<a name="edit-moe-block"></a>

<h4>2.3.3　MoEBlock.editing · Target 与 Source 的残差和 FFN</h4>




<p><a href="#mask-edit">Static Prefill</a> 调用 <code>MoEBlock.prefill_editing</code>，将每层的 EditRefKV 和 EditTextKV 写入缓存。Block 0–27 在每卡保留完整的 Reference 序列，Reference 走 <code>x_mlp</code>，MoE 专家输出通过 AllReduce 合并。Text 走 Dense <code>c_mlp</code>。Block 28 只生成静态 KV。</p>


<p><a href="#vi-editstep">EditChunk</a> 的两次前向均调用 29 层 <code>MoEBlock.editing</code>。每层先按 <a href="#mask-target-pro">FA Mask</a> 计算 Attention，再将输出经 RMSNorm 和门控加回各自的残差。Target 的调制参数随 Timestep 变化，Source 使用固定参数。Block 0 的 <code>x_mlp</code> 为 DenseMLP，Block 1–28 使用 256 个 Routed Experts，Top-K = 8。Editing 没有 Audio 分支。</p>


<p>以 TP4、h = w = 24 为例，每个 Latent Frame 有 576 个 token。下表按单层、单次前向统计。<a href="#vi-moe">专家路由图</a>中的 1,728 行对应 Avatar 的 3 个 Latent Frame，Editing 的行数随前向和层号变化。</p>


<div><table>
<thead><tr><th>执行阶段</th><th>每卡 FFN 输入与残差更新</th><th>Router 输入行数（全局）</th><th>参与专家计算的 token 数 × Top-K</th></tr></thead>
<tbody>
<tr><td>FirstForward · t = 1<br>Block 1–27</td><td>Target 和 Source 各 [144,4096]，按行拼成 [288,4096]。FFN 输出拆回两组，各自更新残差。</td><td>1,152</td><td>1,152 × 8 = 9,216</td></tr>
<tr><td>SecondForward · t = 0.75<br>Block 1–27</td><td>Target [144,4096] 复用 SourceKV。<code>editing_targets</code> 为每卡的 Source 位置填零，路由后只取 Target 的权重和专家索引，输出 [144,4096]。</td><td>1,152，含 576 行零占位</td><td>576 × 8 = 4,608</td></tr>
<tr><td>两次前向各自的 Block 28</td><td>仅 Target [144,4096] 进入 FFN，直接调用 <code>x_mlp</code>，输出 [144,4096]。无需 Source 占位。</td><td>576</td><td>576 × 8 = 4,608</td></tr>
</tbody></table></div>
<p>Block 0 沿用相同的分支选择。FirstForward 拼接 Target 与 Source，SecondForward 仅输入 Target。DenseMLP 不执行路由。跨 Chunk 仅追加 SecondForward 的 <a href="#edit-history">TargetKV</a>。</p>




<a name="edit-history"></a>

<h4>2.3.4　目标 KV 写回与滑动窗口</h4>




<p>目标 Q 长度为 M，ChunkKVWorkspace（源码 workspace）的长度 K = Kh + 2M + R + T。Kh 只统计进入当前 Chunk 前的 EditHistory。FirstForward 输出 FirstVelocity，EulerStep 得到 MidLatent。SecondForward 原地更新 TargetKV 并输出 SecondVelocity，源 Latent Frame 仍参与 Attention。TargetKV 追加后形成 PendingEditKV，裁剪后得到 NextEditHistory。提交后仅保留 C1 与最近 6 个非固定目标 Latent Frame 的 KV，Reference Image 和指令的 K/V 分别保存在 EditRefKV 和 EditTextKV。</p>




<a name="edit-chunks"></a>

<h4>2.3.5　Chunk 索引 · 源码推演</h4>




<p>以 31 个 Video Frame 的 Source Video 为例，补齐至 33 个 Video Frame 后编码为 9 个源 Latent Frame，每个 Chunk 读取 1 个源 Latent Frame。设源网格与一张 Reference Image 均为 24 × 24，M = hw = R = 576，T = 128。以下为 TP4 每层、每卡的逻辑形状。</p>


<div>
<p>仅 C1 执行静态条件 Prefill。每个 Chunk 都有两次 Backbone 预测（1 → 0.75 → 0），随后调用一次 Refiner（0.5 → 0）。全程共 18 次 Backbone 预测，无 CleanForward。</p>


<div><table><thead><tr><th>Chunk</th><th>读入目标历史</th><th>ChunkKVWorkspace 长度 K</th><th>淘汰</th><th>写回后目标历史</th><th>输出 Video Frame 编号</th></tr></thead><tbody>
<tr><td>C1</td><td>空</td><td>1856</td><td>无</td><td>C1</td><td>1</td></tr>
<tr><td>C2</td><td>C1</td><td>2432</td><td>无</td><td>C1 C2</td><td>2–5</td></tr>
<tr><td>C3</td><td>C1 C2</td><td>3008</td><td>无</td><td>C1 C2 C3</td><td>6–9</td></tr>
<tr><td>C4</td><td>C1 C2 C3</td><td>3584</td><td>无</td><td>C1 C2 C3 C4</td><td>10–13</td></tr>
<tr><td>C5</td><td>C1 C2 C3 C4</td><td>4160</td><td>无</td><td>C1 C2 C3 C4 C5</td><td>14–17</td></tr>
<tr><td>C6</td><td>C1 C2 C3 C4 C5</td><td>4736</td><td>无</td><td>C1 C2 C3 C4 C5 C6</td><td>18–21</td></tr>
<tr><td>C7</td><td>C1 C2 C3 C4 C5 C6</td><td>5312</td><td>无</td><td>C1 C2 C3 C4 C5 C6 C7</td><td>22–25</td></tr>
<tr><td>C8</td><td>C1 C2 C3 C4 C5 C6 C7</td><td>5888</td><td>C2</td><td>C1 C3 C4 C5 C6 C7 C8</td><td>26–29</td></tr>
<tr><td>C9</td><td>C1 C3 C4 C5 C6 C7 C8</td><td>5888</td><td>C3</td><td>C1 C4 C5 C6 C7 C8 C9</td><td>30–31</td></tr>
</tbody></table></div></div>
<p>First Chunk 输出 1 个 Video Frame，每个 Subsequent Chunk 最多输出 4 个 Video Frame。C9 解码的最后 2 个 Video Frame 属于补齐部分，裁剪后交付第 30–31 个 Video Frame。</p>


<a name="variants"></a>


<a name="mini"></a>

<h3>2.4　Mini · 24 层 Dense Backbone</h3>




<p>Avatar Mini 和 Editing Mini 的视频分支均采用 <a href="#mini-ffn">Dense FFN</a>。以下以 CP4 为例，视频 Attention 每卡处理 8 个头。两条路径的条件计算时机和跨 Chunk 状态不同。</p>


<span></span><span></span>


<a name="mask-mini"></a>

<h4>2.4.1　Avatar Mini · Conditions 与 Video FA Mask</h4>




<p><b>Conditions</b>　每个 Chunk 在去噪前计算一次音频和文本条件，复用 CaptionCache 时省略文本 Query。历史音频参与条件计算，VideoQuery 只读取当前 Chunk 的音频条件。<a href="#moe-block">Avatar Pro</a> 在每次去噪前向中逐层更新 Audio 残差。</p>


<a name="mask-mini-audio"></a>


<a href="#mini">↑ 返回Mini</a>

<details><summary>PortraitPrefill</summary>
<p><b>FA 1　Text Query</b> <code>[T,8,128]</code>　<b>CaptionCache</b> <code>[T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　CaptionCache</p>


<p><b>FA 2　RotAudioQ</b> <code>[8,8,128]</code>　<b>AudioContext</b> <code>[8 + T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　PrefillAudioTokens → CaptionCache</p>


<p>文本缓存未命中，非末层计算文本 Query。 进入本 Chunk 时计算一次音频条件。各次视频预测复用该条件，CleanForward 不再执行音频 FA。</p>


<p>虚线划分独立 FA，各自执行 Softmax。灰格表示该调用未读取对应 Key。</p>


<a href="../assets/masks/mini-mask-mini-audio-1.svg"><img src="../assets/masks/mini-mask-mini-audio-1.svg" alt="Avatar Mini · Conditions · PortraitPrefill · 示例 4 × 4"></a>
<p><b>Audio</b> = PrefillAudioTokens　·　<b>Text</b> = CaptionCache　·　<b>Text Q</b> = Text Query　·　<b>Audio Q</b> = RotAudioQ</p>


</details>



<details><summary>First Chunk · C1</summary>
<p><b>RotAudioQ</b> <code>[25,8,128]</code>　<b>AudioContext</b> <code>[33 + T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　PastAudioKV · Prefill → ChunkAudioKV · C1 → CaptionCache</p>


<p>进入本 Chunk 时计算一次音频条件。各次视频预测复用该条件，CleanForward 不再执行音频 FA。</p>


<a href="../assets/masks/mini-mask-mini-audio-2.svg"><img src="../assets/masks/mini-mask-mini-audio-2.svg" alt="Avatar Mini · Conditions · First Chunk · C1 · 示例 3 × 7"></a>
<p><b>Hist A</b> = PastAudioKV　·　<b>Audio</b> = ChunkAudioKV　·　<b>Text</b> = CaptionCache　·　<b>Audio Q</b> = RotAudioQ</p>


</details>



<details><summary>Subsequent Chunk · C2</summary>
<p><b>RotAudioQ</b> <code>[25,8,128]</code>　<b>AudioContext</b> <code>[58 + T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　PastAudioKV · Prefill → PastAudioKV · C1 → ChunkAudioKV · C2 → CaptionCache</p>


<p>进入本 Chunk 时计算一次音频条件。各次视频预测复用该条件，CleanForward 不再执行音频 FA。</p>


<a href="../assets/masks/mini-mask-mini-audio-3.svg"><img src="../assets/masks/mini-mask-mini-audio-3.svg" alt="Avatar Mini · Conditions · Subsequent Chunk · C2 · 示例 3 × 10"></a>
<p><b>Hist A</b> = PastAudioKV　·　<b>Audio</b> = ChunkAudioKV　·　<b>Text</b> = CaptionCache　·　<b>Audio Q</b> = RotAudioQ</p>


</details>



<details><summary>C2 · 更新提示词</summary>
<p><b>FA 1　Text Query</b> <code>[T,8,128]</code>　<b>CaptionCache</b> <code>[T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　CaptionCache</p>


<p><b>FA 2　RotAudioQ</b> <code>[25,8,128]</code>　<b>AudioContext</b> <code>[58 + T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　PastAudioKV · Prefill → PastAudioKV · C1 → ChunkAudioKV · C2 → CaptionCache</p>


<p>文本缓存未命中，非末层计算文本 Query。 进入本 Chunk 时计算一次音频条件。各次视频预测复用该条件，CleanForward 不再执行音频 FA。</p>


<p>虚线划分独立 FA，各自执行 Softmax。灰格表示该调用未读取对应 Key。</p>


<a href="../assets/masks/mini-mask-mini-audio-4.svg"><img src="../assets/masks/mini-mask-mini-audio-4.svg" alt="Avatar Mini · Conditions · C2 · 更新提示词 · 示例 5 × 10"></a>
<p><b>Hist A</b> = PastAudioKV　·　<b>Audio</b> = ChunkAudioKV　·　<b>Text</b> = CaptionCache　·　<b>Text Q</b> = Text Query　·　<b>Audio Q</b> = RotAudioQ</p>


</details>



<details><summary>C2 · Reference Image</summary>
<p><b>FA 1　RotAudioQ</b> <code>[25,8,128]</code>　<b>AudioContext</b> <code>[58 + T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　PastAudioKV · Prefill → PastAudioKV · C1 → ChunkAudioKV · C2 → CaptionCache</p>


<p><b>FA 2　Reference Query</b> <code>[R,8,128]</code>　<b>ReferenceKV</b> <code>[R,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　ReferenceKV</p>


<p>进入本 Chunk 时计算一次音频条件。各次视频预测复用该条件，CleanForward 不再执行音频 FA。 一张 Reference Image，构建 ReferenceKV。</p>


<p>虚线划分独立 FA，各自执行 Softmax。灰格表示该调用未读取对应 Key。</p>


<a href="../assets/masks/mini-mask-mini-audio-5.svg"><img src="../assets/masks/mini-mask-mini-audio-5.svg" alt="Avatar Mini · Conditions · C2 · Reference Image · 示例 6 × 13"></a>
<p><b>Hist A</b> = PastAudioKV　·　<b>Audio</b> = ChunkAudioKV　·　<b>Text</b> = CaptionCache　·　<b>Ref</b> = ReferenceKV　·　<b>Audio Q</b> = RotAudioQ　·　<b>Ref Q</b> = Reference Query</p>


</details>



<details><summary>满历史 · C7</summary>
<p><b>RotAudioQ</b> <code>[25,8,128]</code>　<b>AudioContext</b> <code>[183 + T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　PastAudioKV · Prefill → PastAudioKV · C1 → PastAudioKV · C2 → PastAudioKV · C3 → PastAudioKV · C4 → PastAudioKV · C5 → PastAudioKV · C6 → ChunkAudioKV · C7 → CaptionCache</p>


<p>进入本 Chunk 时计算一次音频条件。各次视频预测复用该条件，CleanForward 不再执行音频 FA。提交后淘汰 C2。</p>


<a href="../assets/masks/mini-mask-mini-audio-6.svg"><img src="../assets/masks/mini-mask-mini-audio-6.svg" alt="Avatar Mini · Conditions · 满历史 · C7 · 示例 3 × 25"></a>
<p><b>Hist A</b> = PastAudioKV　·　<b>Audio</b> = ChunkAudioKV　·　<b>Text</b> = CaptionCache　·　<b>Audio Q</b> = RotAudioQ</p>


</details>



<details><summary>首次淘汰后 · C8</summary>
<p><b>RotAudioQ</b> <code>[25,8,128]</code>　<b>AudioContext</b> <code>[183 + T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　PastAudioKV · Prefill → PastAudioKV · C1 → PastAudioKV · C3 → PastAudioKV · C4 → PastAudioKV · C5 → PastAudioKV · C6 → PastAudioKV · C7 → ChunkAudioKV · C8 → CaptionCache</p>


<p>进入本 Chunk 时计算一次音频条件。各次视频预测复用该条件，CleanForward 不再执行音频 FA。</p>


<a href="../assets/masks/mini-mask-mini-audio-7.svg"><img src="../assets/masks/mini-mask-mini-audio-7.svg" alt="Avatar Mini · Conditions · 首次淘汰后 · C8 · 示例 3 × 25"></a>
<p><b>Hist A</b> = PastAudioKV　·　<b>Audio</b> = ChunkAudioKV　·　<b>Text</b> = CaptionCache　·　<b>Audio Q</b> = RotAudioQ</p>


</details>




<p><b>Video FA</b>　视频分支在每次预测中使用本 Chunk 的条件。</p>




<a href="#mini">↑ 返回Mini</a>

<details><summary>PortraitPrefill</summary>
<p><b>VideoQuery</b> <code>[576,8,128]</code>　<b>VideoContext</b> <code>[584 + T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　PortraitLatent → PrefillAudioTokens → CaptionCache</p>


<p>t = 0。肖像与起始音频写入历史，提示词建立 CaptionCache。</p>


<a href="../assets/masks/mini-mask-mini-1.svg"><img src="../assets/masks/mini-mask-mini-1.svg" alt="Avatar Mini · Video FA · PortraitPrefill · 示例 3 × 7"></a>
<p><b>Portrait</b> = PortraitLatent　·　<b>Audio</b> = PrefillAudioTokens　·　<b>Text</b> = CaptionCache　·　<b>Video Q</b> = VideoQuery</p>


</details>



<details><summary>First Chunk · C1</summary>
<p><b>VideoQuery</b> <code>[1728,8,128]</code>　<b>VideoContext</b> <code>[2329 + T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　PastVideoKV · Portrait → ChunkVideoKV · C1 → ChunkAudioKV · C1 → CaptionCache</p>


<p>t = 1、0.953125、0.75。三次预测读取同一肖像历史，暂不提交视频。</p>


<a href="../assets/masks/mini-mask-mini-2.svg"><img src="../assets/masks/mini-mask-mini-2.svg" alt="Avatar Mini · Video FA · First Chunk · C1 · 示例 9 × 17"></a>
<p><b>Hist V</b> = PastVideoKV　·　<b>Video</b> = ChunkVideoKV　·　<b>Audio</b> = ChunkAudioKV　·　<b>Text</b> = CaptionCache　·　<b>Video Q</b> = VideoQuery</p>


</details>



<details><summary>CleanForward</summary>
<p><b>VideoQuery</b> <code>[1728,8,128]</code>　<b>VideoContext</b> <code>[2329 + T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　PastVideoKV · Portrait → ChunkVideoKV · C1 → ChunkAudioKV · C1 → CaptionCache</p>


<p>t = 0。使用最终 BodyLatent 重算视频 KV，连同音频固定为前缀。</p>


<a href="../assets/masks/mini-mask-mini-3.svg"><img src="../assets/masks/mini-mask-mini-3.svg" alt="Avatar Mini · Video FA · CleanForward · 示例 9 × 17"></a>
<p><b>Hist V</b> = PastVideoKV　·　<b>Video</b> = ChunkVideoKV　·　<b>Audio</b> = ChunkAudioKV　·　<b>Text</b> = CaptionCache　·　<b>Video Q</b> = VideoQuery</p>


</details>



<details><summary>Subsequent Chunk · C2</summary>
<p><b>VideoQuery</b> <code>[1728,8,128]</code>　<b>VideoContext</b> <code>[4057 + T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　PastVideoKV · Portrait → PastVideoKV · C1 → ChunkVideoKV · C2 → ChunkAudioKV · C2 → CaptionCache</p>


<p>末次预测提交 t = 0.75 的 KV，随后更新视频至 t = 0。</p>


<a href="../assets/masks/mini-mask-mini-4.svg"><img src="../assets/masks/mini-mask-mini-4.svg" alt="Avatar Mini · Video FA · Subsequent Chunk · C2 · 示例 9 × 26"></a>
<p><b>Hist V</b> = PastVideoKV　·　<b>Video</b> = ChunkVideoKV　·　<b>Audio</b> = ChunkAudioKV　·　<b>Text</b> = CaptionCache　·　<b>Video Q</b> = VideoQuery</p>


</details>



<details><summary>C2 · Reference Image</summary>
<p><b>VideoQuery</b> <code>[1728,8,128]</code>　<b>VideoContext</b> <code>[4057 + R + T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　ReferenceKV → PastVideoKV · Portrait → PastVideoKV · C1 → ChunkVideoKV · C2 → ChunkAudioKV · C2 → CaptionCache</p>


<p>额外输入一张 Reference Image。ReferenceKV 仅加入视频路径，音频仍按原顺序读取。</p>


<a href="../assets/masks/mini-mask-mini-5.svg"><img src="../assets/masks/mini-mask-mini-5.svg" alt="Avatar Mini · Video FA · C2 · Reference Image · 示例 9 × 29"></a>
<p><b>Ref</b> = ReferenceKV　·　<b>Hist V</b> = PastVideoKV　·　<b>Video</b> = ChunkVideoKV　·　<b>Audio</b> = ChunkAudioKV　·　<b>Text</b> = CaptionCache　·　<b>Video Q</b> = VideoQuery</p>


</details>



<details><summary>满历史 · C7</summary>
<p><b>VideoQuery</b> <code>[1728,8,128]</code>　<b>VideoContext</b> <code>[12697 + T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　PastVideoKV · Portrait → PastVideoKV · C1 → PastVideoKV · C2 → PastVideoKV · C3 → PastVideoKV · C4 → PastVideoKV · C5 → PastVideoKV · C6 → ChunkVideoKV · C7 → ChunkAudioKV · C7 → CaptionCache</p>


<p>读取固定前缀和 C2–C6。提交 C7 后淘汰 C2。</p>


<a href="../assets/masks/mini-mask-mini-6.svg"><img src="../assets/masks/mini-mask-mini-6.svg" alt="Avatar Mini · Video FA · 满历史 · C7 · 示例 9 × 71"></a>
<p><b>Hist V</b> = PastVideoKV　·　<b>Video</b> = ChunkVideoKV　·　<b>Audio</b> = ChunkAudioKV　·　<b>Text</b> = CaptionCache　·　<b>Video Q</b> = VideoQuery</p>


</details>



<details><summary>首次淘汰后 · C8</summary>
<p><b>VideoQuery</b> <code>[1728,8,128]</code>　<b>VideoContext</b> <code>[12697 + T,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　PastVideoKV · Portrait → PastVideoKV · C1 → PastVideoKV · C3 → PastVideoKV · C4 → PastVideoKV · C5 → PastVideoKV · C6 → PastVideoKV · C7 → ChunkVideoKV · C8 → ChunkAudioKV · C8 → CaptionCache</p>


<p>保留肖像、C1 和 C3–C7。视频和音频历史均无 C2。</p>


<a href="../assets/masks/mini-mask-mini-7.svg"><img src="../assets/masks/mini-mask-mini-7.svg" alt="Avatar Mini · Video FA · 首次淘汰后 · C8 · 示例 9 × 71"></a>
<p><b>Hist V</b> = PastVideoKV　·　<b>Video</b> = ChunkVideoKV　·　<b>Audio</b> = ChunkAudioKV　·　<b>Text</b> = CaptionCache　·　<b>Video Q</b> = VideoQuery</p>


</details>






<a name="mask-target-mini"></a>

<h4>2.4.2　Editing Mini · Target 与 Source FA Mask</h4>




<p>Editing 在 First Chunk 前执行一次 <a href="#mask-edit">Static Prefill</a>。Mini 与 Pro 的非末层都先用 32 头计算 Reference Query 和 Text Query，再按头分片保存 EditRefKV 与 EditTextKV。图中的 MoEBlock ×29 对应 Pro。每个 Chunk 的 FirstForward 计算 SourceKV，SecondForward 复用 SourceKV，只更新 Target，跨 Chunk 仅追加 TargetKV。　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/dense_backbone.py#L1167-L1192">Mini 静态条件</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L1079-L1098">Pro 静态条件</a></p>


<div><table>
<tr><th>执行位置</th><th>Editing Mini · 24 层</th><th><a href="#edit-moe-block">Editing Pro · 29 层</a></th></tr>
<tr><td>Static Prefill 末层</td><td>保留 Reference Query，省略 Text Query 的 FA</td><td>仅保存静态 KV，省略两次 FA</td></tr>
<tr><td>FirstForward · Source Query</td><td>Block 0–23 均对 SourceKV 做 Self-Attention</td><td>Block 0–27 执行，Block 28 只提供 SourceKV</td></tr>
<tr><td>Target Query 的 Key 顺序</td><td>EditHistory → EditRefKV → EditTextKV → TargetKV → SourceKV</td><td>EditHistory → TargetKV → SourceKV → EditRefKV → EditTextKV</td></tr>
<tr><td>SecondForward · FFN</td><td>仅 Target 进入 Dense FFN</td><td>Block 1–27 为 Source 保留路由占位，仅 Target 进入专家计算</td></tr>
</table></div>



<a href="#mini">↑ 返回Mini</a>

<details><summary>First Chunk · C1 · FirstForward</summary>
<p><b>FA 1　Target Query</b> <code>[576,8,128]</code>　<b>Target K/V</b> <code>[1856,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　EditRefKV → EditTextKV → TargetKV · C1 → SourceKV · C1</p>


<p><b>FA 2　Source Query</b> <code>[576,8,128]</code>　<b>SourceKV</b> <code>[576,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　SourceKV · C1</p>


<p>t = 1。写入当前 SourceKV 与 TargetKV，暂不提交。 仅当前 SourceFrame 参与 Self-Attention，与 Target 分开归一化。Pro 末层省略此调用。</p>


<p>虚线划分独立 FA，各自执行 Softmax。灰格表示该调用未读取对应 Key。</p>


<a href="../assets/masks/mini-mask-target-mini-1.svg"><img src="../assets/masks/mini-mask-target-mini-1.svg" alt="Editing Mini · Target 与 Source · First Chunk · C1 · FirstForward · 示例 6 × 11"></a>
<p><b>Ref</b> = EditRefKV　·　<b>Text</b> = EditTextKV　·　<b>Target</b> = TargetKV　·　<b>Source</b> = SourceKV　·　<b>Target Q</b> = Target Query　·　<b>Source Q</b> = Source Query</p>


</details>



<details><summary>First Chunk · C1 · SecondForward</summary>
<p><b>Target Query</b> <code>[576,8,128]</code>　<b>Target K/V</b> <code>[1856,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　EditRefKV → EditTextKV → TargetKV · C1 → SourceKV · C1</p>


<p>t = 0.75。复用 SourceKV，更新并提交 TargetKV。 Source 不再产生 Query。Target FA 仍保留 SourceKV 列。</p>


<a href="../assets/masks/mini-mask-target-mini-2.svg"><img src="../assets/masks/mini-mask-target-mini-2.svg" alt="Editing Mini · Target 与 Source · First Chunk · C1 · SecondForward · 示例 3 × 11"></a>
<p><b>Ref</b> = EditRefKV　·　<b>Text</b> = EditTextKV　·　<b>Target</b> = TargetKV　·　<b>Source</b> = SourceKV　·　<b>Target Q</b> = Target Query</p>


</details>



<details><summary>Subsequent Chunk · C2 · FirstForward</summary>
<p><b>FA 1　Target Query</b> <code>[576,8,128]</code>　<b>Target K/V</b> <code>[2432,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　EditHistory · C1 → EditRefKV → EditTextKV → TargetKV · C2 → SourceKV · C2</p>


<p><b>FA 2　Source Query</b> <code>[576,8,128]</code>　<b>SourceKV</b> <code>[576,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　SourceKV · C2</p>


<p>t = 1。写入当前 SourceKV 与 TargetKV，暂不提交。 仅当前 SourceFrame 参与 Self-Attention，与 Target 分开归一化。Pro 末层省略此调用。</p>


<p>虚线划分独立 FA，各自执行 Softmax。灰格表示该调用未读取对应 Key。</p>


<a href="../assets/masks/mini-mask-target-mini-3.svg"><img src="../assets/masks/mini-mask-target-mini-3.svg" alt="Editing Mini · Target 与 Source · Subsequent Chunk · C2 · FirstForward · 示例 6 × 14"></a>
<p><b>Hist</b> = EditHistory　·　<b>Ref</b> = EditRefKV　·　<b>Text</b> = EditTextKV　·　<b>Target</b> = TargetKV　·　<b>Source</b> = SourceKV　·　<b>Target Q</b> = Target Query　·　<b>Source Q</b> = Source Query</p>


</details>



<details><summary>Subsequent Chunk · C2 · SecondForward</summary>
<p><b>Target Query</b> <code>[576,8,128]</code>　<b>Target K/V</b> <code>[2432,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　EditHistory · C1 → EditRefKV → EditTextKV → TargetKV · C2 → SourceKV · C2</p>


<p>t = 0.75。复用 SourceKV，更新并提交 TargetKV。 Source 不再产生 Query。Target FA 仍保留 SourceKV 列。</p>


<a href="../assets/masks/mini-mask-target-mini-4.svg"><img src="../assets/masks/mini-mask-target-mini-4.svg" alt="Editing Mini · Target 与 Source · Subsequent Chunk · C2 · SecondForward · 示例 3 × 14"></a>
<p><b>Hist</b> = EditHistory　·　<b>Ref</b> = EditRefKV　·　<b>Text</b> = EditTextKV　·　<b>Target</b> = TargetKV　·　<b>Source</b> = SourceKV　·　<b>Target Q</b> = Target Query</p>


</details>



<details><summary>满历史 · C8 · FirstForward</summary>
<p><b>FA 1　Target Query</b> <code>[576,8,128]</code>　<b>Target K/V</b> <code>[5888,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　EditHistory · C1 → EditHistory · C2 → EditHistory · C3 → EditHistory · C4 → EditHistory · C5 → EditHistory · C6 → EditHistory · C7 → EditRefKV → EditTextKV → TargetKV · C8 → SourceKV · C8</p>


<p><b>FA 2　Source Query</b> <code>[576,8,128]</code>　<b>SourceKV</b> <code>[576,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　SourceKV · C8</p>


<p>t = 1。写入当前 SourceKV 与 TargetKV，暂不提交。 仅当前 SourceFrame 参与 Self-Attention，与 Target 分开归一化。Pro 末层省略此调用。</p>


<p>虚线划分独立 FA，各自执行 Softmax。灰格表示该调用未读取对应 Key。</p>


<a href="../assets/masks/mini-mask-target-mini-5.svg"><img src="../assets/masks/mini-mask-target-mini-5.svg" alt="Editing Mini · Target 与 Source · 满历史 · C8 · FirstForward · 示例 6 × 32"></a>
<p><b>Hist</b> = EditHistory　·　<b>Ref</b> = EditRefKV　·　<b>Text</b> = EditTextKV　·　<b>Target</b> = TargetKV　·　<b>Source</b> = SourceKV　·　<b>Target Q</b> = Target Query　·　<b>Source Q</b> = Source Query</p>


</details>



<details><summary>满历史 · C8 · SecondForward</summary>
<p><b>Target Query</b> <code>[576,8,128]</code>　<b>Target K/V</b> <code>[5888,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　EditHistory · C1 → EditHistory · C2 → EditHistory · C3 → EditHistory · C4 → EditHistory · C5 → EditHistory · C6 → EditHistory · C7 → EditRefKV → EditTextKV → TargetKV · C8 → SourceKV · C8</p>


<p>t = 0.75。复用 SourceKV，更新并提交 TargetKV。提交后淘汰 C2。 Source 不再产生 Query。Target FA 仍保留 SourceKV 列。</p>


<a href="../assets/masks/mini-mask-target-mini-6.svg"><img src="../assets/masks/mini-mask-target-mini-6.svg" alt="Editing Mini · Target 与 Source · 满历史 · C8 · SecondForward · 示例 3 × 32"></a>
<p><b>Hist</b> = EditHistory　·　<b>Ref</b> = EditRefKV　·　<b>Text</b> = EditTextKV　·　<b>Target</b> = TargetKV　·　<b>Source</b> = SourceKV　·　<b>Target Q</b> = Target Query</p>


</details>



<details><summary>首次淘汰后 · C9 · FirstForward</summary>
<p><b>FA 1　Target Query</b> <code>[576,8,128]</code>　<b>Target K/V</b> <code>[5888,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　EditHistory · C1 → EditHistory · C3 → EditHistory · C4 → EditHistory · C5 → EditHistory · C6 → EditHistory · C7 → EditHistory · C8 → EditRefKV → EditTextKV → TargetKV · C9 → SourceKV · C9</p>


<p><b>FA 2　Source Query</b> <code>[576,8,128]</code>　<b>SourceKV</b> <code>[576,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　SourceKV · C9</p>


<p>t = 1。写入当前 SourceKV 与 TargetKV，暂不提交。 仅当前 SourceFrame 参与 Self-Attention，与 Target 分开归一化。Pro 末层省略此调用。</p>


<p>虚线划分独立 FA，各自执行 Softmax。灰格表示该调用未读取对应 Key。</p>


<a href="../assets/masks/mini-mask-target-mini-7.svg"><img src="../assets/masks/mini-mask-target-mini-7.svg" alt="Editing Mini · Target 与 Source · 首次淘汰后 · C9 · FirstForward · 示例 6 × 32"></a>
<p><b>Hist</b> = EditHistory　·　<b>Ref</b> = EditRefKV　·　<b>Text</b> = EditTextKV　·　<b>Target</b> = TargetKV　·　<b>Source</b> = SourceKV　·　<b>Target Q</b> = Target Query　·　<b>Source Q</b> = Source Query</p>


</details>



<details><summary>首次淘汰后 · C9 · SecondForward</summary>
<p><b>Target Query</b> <code>[576,8,128]</code>　<b>Target K/V</b> <code>[5888,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　EditHistory · C1 → EditHistory · C3 → EditHistory · C4 → EditHistory · C5 → EditHistory · C6 → EditHistory · C7 → EditHistory · C8 → EditRefKV → EditTextKV → TargetKV · C9 → SourceKV · C9</p>


<p>t = 0.75。复用 SourceKV，更新并提交 TargetKV。 Source 不再产生 Query。Target FA 仍保留 SourceKV 列。</p>


<a href="../assets/masks/mini-mask-target-mini-8.svg"><img src="../assets/masks/mini-mask-target-mini-8.svg" alt="Editing Mini · Target 与 Source · 首次淘汰后 · C9 · SecondForward · 示例 3 × 32"></a>
<p><b>Hist</b> = EditHistory　·　<b>Ref</b> = EditRefKV　·　<b>Text</b> = EditTextKV　·　<b>Target</b> = TargetKV　·　<b>Source</b> = SourceKV　·　<b>Target Q</b> = Target Query</p>


</details>




<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/dense_backbone.py#L997-L1036">条件分支</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/dense_backbone.py#L1152-L1165">视频分支</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/dense_backbone.py#L1229-L1240">Editing</a></div>


<a name="mini-ffn"></a>

<h4>2.4.3　Dense FFN</h4>







<a name="vi-mini"></a>

**图 15　DenseFFN · Mini 视频分支的 SwiGLU**

Mini 的 24 层均使用稠密 FFN。MiniFFNIn 与 MiniFFNOut 同为 [N,4096]，这里 N 指本次送入 FFN 的视频位置数。门控变换后与输入残差相加。

上层　[Vidu S3 · 任务入口与 Backbone 选择 / DenseFFN](#vi-series)

[![图 15　DenseFFN · Mini 视频分支的 SwiGLU](../assets/graphs/vi-mini.svg)](../assets/graphs/vi-mini.svg)

N 为单卡 FFN 的输入行数。门控和内容按末维等分，逐元素乘积保留 10880 维。

[Mermaid 源码](../assets/graphs/vi-mini.mmd)

<p>令 N 为进入本次线性层的本地视频行数。每行宽 4096。两种 Mini 的 FC1 都是 [21760,4096]，一分为二得到 [N,10880] 的门控和内容，SiLU 后相乘，再经 [4096,10880] 回到残差宽度。没有专家分派。以 1728 个主体视频位置为例，CP4 均匀切分时每卡 432 行，单卡保留 1728 行。</p>




<a name="refine"></a>

<h3>2.5　Refiner · Avatar 与 Editing</h3>






<a name="refine-forward"></a>

<h4>2.5.1　Refiner Forward · 单步更新与跨 Chunk 复用</h4>






<a name="vi-refine"></a>

**图 16　Refiner · 单步更新与前缀处理**

只有 Avatar 拼接 DAC 尾部。Editing First Chunk 没有前缀，Subsequent Chunk 复用上一 Chunk 最后一个 Video Frame 重编码得到的 AnchorLatent。

上层　[RefineWindow · 逐 Chunk 调用 Refiner 与更新 AnchorLatent / Refiner](#vi-finish)

下层与关联图　[RefinerBlock · 展开 → RefinerBlock · 共享视频分支与可选音频分支](#vi-refblock)

正文与表格　[a_embed → 2.1.2　DAC 与 Wav2Vec2](#audio-encoding) · [patch_embed → 1.2.6　Refiner 权重 Shape](#core-other)

[![图 16　Refiner · 单步更新与前缀处理](../assets/graphs/vi-refine.svg)](../assets/graphs/vi-refine.svg)

<span>黑色实线为常规路径　<b>蓝色虚线为 First Chunk</b>　<b>橙色虚线为 Subsequent Chunk</b>　<b>绿色虚线表示状态传递</b></span><br>p = 1 时，AnchorLatent 覆盖上采样结果的首位，并作为 Refiner 输入的干净前缀。Avatar First Chunk 使用原始肖像编码，Subsequent Chunk 使用上一 Chunk 的末个 Video Frame 编码。i 从 1 开始。p 表示是否有 AnchorLatent，b 是本次新增 Latent Frame 数，m = p + b。没有前缀或尾部时跳过对应拼接。仅 Avatar First Chunk 在交付时保留 AnchorLatent。Sv = m × 2h × 2w，Sl 是 CP4 本卡行数。Ad 是拼接历史 DAC 后的行数。

[Mermaid 源码](../assets/graphs/vi-refine.mmd)

<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/dense_refiner.py#L268-L305">视频分片与音频投影 · 268–305</a></div>
<p>以 Avatar Pro 为例，Backbone 使用 TP 组，Refiner 单独传入 world 作为 CP 组。每卡处理一部分序列。Refiner 为 24 层 Dense INT8，隐藏维 4096，32 头，FFN 宽度 10880。学习式上采样将高宽分别放大两倍，在新增 Latent Frame 混入一半噪声，然后以 t = 0.5 做一次速度修正。</p>


<div><table><tr><th>Avatar Chunk</th><th>Refiner 输入与前缀</th><th>输出 Latent</th><th>实际解码</th></tr><tr><td>First Chunk</td><td>1 个肖像 Latent Frame + 3 个生成 Latent Frame，首位用高分辨率肖像覆盖，25 个 DAC token</td><td>[1,48,4,48,48]</td><td>13 个 Video Frame</td></tr><tr><td>Subsequent Chunk</td><td>1 个历史 Latent Frame + 3 个生成 Latent Frame，复用 2 个 DAC token 再接 25 个</td><td>[1,48,3,48,48]</td><td>12 个 Video Frame</td></tr></table></div>


<a name="refiner-block"></a>

<h4>2.5.2　RefinerBlock · 视频分支与可选音频分支</h4>






<a name="vi-refblock"></a>

**图 17　RefinerBlock · 共享视频分支与可选音频分支**

每层将视频 [1,Sl,4096] 和可选的音频 [1,Ad,4096] 更新为同形状的残差状态。Sl 是本卡视频位置数，Ad 是音频上下文长度。Editing 只更新视频。

上层　[Refiner · 单步更新与前缀处理 / RefinerBlock](#vi-refine)

下层与关联图　[RefinerAttention · 展开 → RefinerAttention · 视频 Self-Attention 与音视频 Joint Attention](#vi-joint)

正文与表格　[视频 / GatedMLP → 1.1.1　Backbone 与 Refiner · 层数与专家规格](#layer-spec) · [音频 / GatedMLP → 1.1.1　Backbone 与 Refiner · 层数与专家规格](#layer-spec)

[![图 17　RefinerBlock · 共享视频分支与可选音频分支](../assets/graphs/vi-refblock.svg)](../assets/graphs/vi-refblock.svg)

Sv 为 Refiner 视频位置总数，Sl = Sv / 4。以 h = w = 24 为例，Avatar 的 Sl = 2304，Editing First Chunk Sl = 576、Subsequent Chunk 的 Sl = 1152。视频与音频 FFN 独立，Editing 跳过全部 RefAudio 节点。

[Mermaid 源码](../assets/graphs/vi-refblock.mmd)


<p><a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/dense_refiner.py#L576-L596">RefinerBlock.forward</a></p>




<a name="mask-refiner"></a>

<h4>2.5.3　Joint Attention 与 FA Mask</h4>



返回关联图　[图 18 Refiner / Attention](#vi-joint)




<a name="vi-joint"></a>

**图 18　RefinerAttention · 视频 Self-Attention 与音视频 Joint Attention**

Avatar 将 Sv 个视频位置与 Ad 个音频位置拼接做 Joint Attention，再按原顺序拆分，恢复本卡视频 [1,Sl,4096] 和音频 [1,Ad,4096]。Editing 只处理视频位置。

上层　[RefinerBlock · 共享视频分支与可选音频分支 / RefinerAttention](#vi-refblock)

正文与表格　[Refiner / Attention → 2.5.3　Joint Attention 与 FA Mask](#mask-refiner)

[![图 18　RefinerAttention · 视频 Self-Attention 与音视频 Joint Attention](../assets/graphs/vi-joint.svg)](../assets/graphs/vi-joint.svg)

CP4 每卡 8 头。Sv = 4mhw，Sl = Sv / 4。Avatar 的 Ad First Chunk 为 25、Subsequent Chunk 为 27。Editing 的 Attention 序列长度仅为 Sv，支路不存在，不计算虚拟音频 token。

[Mermaid 源码](../assets/graphs/vi-joint.mmd)


<p>Avatar Refiner 块将两路 Q、K、V 分别沿 token 轴拼接，只调用一次 Joint Attention，再按视频与音频长度拆回。视频换回序列分片，音频汇聚各卡头。Q/K 归一化与旋转的中间计算保留 FP32，随后转回输入精度。</p>


<p>每个 Non-final Chunk 结束后，VAE 将最后一个 Video Frame 重新编码为下一次 Refiner 的高分辨率参考。Refiner 另外保留低分辨率的末个 Latent Frame，作为上采样前缀。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L516-L563">pipeline_vidu_s3.py · 516–563</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L1010-L1033">pipeline_vidu_s3.py · 1010–1033</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/dense_refiner.py#L187-L239">dense_refiner.py · 187–239</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/dense_refiner.py#L282-L305">dense_refiner.py · 282–305</a></div>


<a href="#vi-joint">↑ 返回架构图</a>

<details><summary>Avatar · First Chunk</summary>
<p><b>JointQK · Q</b> <code>[1,8,9241,128]</code>　<b>JointQK · K / JointV</b> <code>[1,8,9241,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　AnchorLatent → RefVideoAttnIn · C1 → RefAudioAttnIn · C1</p>


<p>AnchorLatent 来自高分辨率肖像。视频后拼接 25 行音频。音视频联合归一化。</p>


<a href="../assets/masks/vi-joint-mask-refiner-1.svg"><img src="../assets/masks/vi-joint-mask-refiner-1.svg" alt="Refiner · Joint Attention · Avatar · First Chunk · 示例 28 × 28"></a>
<p><b>Anchor</b> = AnchorLatent　·　<b>Video</b> = RefVideoAttnIn　·　<b>Audio</b> = RefAudioAttnIn</p>


</details>



<details><summary>Avatar · Subsequent Chunk</summary>
<p><b>JointQK · Q</b> <code>[1,8,9243,128]</code>　<b>JointQK · K / JointV</b> <code>[1,8,9243,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　AnchorLatent → RefVideoAttnIn · C2 → RefinerDAC · C1 tail → RefAudioAttnIn · C2</p>


<p>AnchorLatent 取上一 Chunk 末个 Video Frame 的编码。先拼入上一 Chunk 的 2 行 DAC，再拼当前 25 行。音视频联合归一化。</p>


<a href="../assets/masks/vi-joint-mask-refiner-2.svg"><img src="../assets/masks/vi-joint-mask-refiner-2.svg" alt="Refiner · Joint Attention · Avatar · Subsequent Chunk · 示例 30 × 30"></a>
<p><b>Anchor</b> = AnchorLatent　·　<b>Video</b> = RefVideoAttnIn　·　<b>DAC</b> = RefinerDAC　·　<b>Audio</b> = RefAudioAttnIn</p>


</details>



<details><summary>Editing · First Chunk</summary>
<p><b>JointQK · Q</b> <code>[1,8,2304,128]</code>　<b>JointQK · K / JointV</b> <code>[1,8,2304,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　RefVideoAttnIn · C1</p>


<p>First Chunk 没有 AnchorLatent。仅视频参与 Attention。</p>


<a href="../assets/masks/vi-joint-mask-refiner-3.svg"><img src="../assets/masks/vi-joint-mask-refiner-3.svg" alt="Refiner · Joint Attention · Editing · First Chunk · 示例 6 × 6"></a>
<p><b>Video</b> = RefVideoAttnIn</p>


</details>



<details><summary>Editing · Subsequent Chunk</summary>
<p><b>JointQK · Q</b> <code>[1,8,4608,128]</code>　<b>JointQK · K / JointV</b> <code>[1,8,4608,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　AnchorLatent → RefVideoAttnIn · C2</p>


<p>AnchorLatent 取上一 Chunk 末个 Video Frame 的编码。仅视频参与 Attention。</p>


<a href="../assets/masks/vi-joint-mask-refiner-4.svg"><img src="../assets/masks/vi-joint-mask-refiner-4.svg" alt="Refiner · Joint Attention · Editing · Subsequent Chunk · 示例 12 × 12"></a>
<p><b>Anchor</b> = AnchorLatent　·　<b>Video</b> = RefVideoAttnIn</p>


</details>




<p>CP4，h = w = 24。每个高分辨率 Latent Frame 的 2304 个位置缩为 6 格，25 行 RefinerDAC 缩为 4 格。上一 Chunk 末尾 2 行 DAC 保留 2 格。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/dense_refiner.py#L504-L516">联合与拆分</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/dense_refiner.py#L204-L221">Anchor 和 DAC 顺序</a></div>


<a name="inference-comparison"></a>

<h3>2.6　Avatar 与 Editing · 推理机制对比</h3>




<p>下表采用 Pro 默认配置。Timestep 指生成目标 K/V 时 Backbone 读取的 Latent 时间。两种任务都在 Euler 更新到 t = 0 后将结果交给 Refiner。</p>


<div><table><thead><tr><th>推理阶段</th><th><a href="#avatar-inference">Avatar Pro</a></th><th><a href="#editing">Editing Pro</a></th></tr></thead><tbody>
<tr><td>First Chunk Prefill</td><td>肖像、起始音频和文本</td><td>Reference Image 和文本。当前源 Latent Frame 在第一次去噪时处理</td></tr>
<tr><td>每个 Chunk Backbone 去噪</td><td>3 步，1 → 0.953125 → 0.75 → 0</td><td>2 步，1 → 0.75 → 0，第二次前向复用源 Latent Frame KV</td></tr>
<tr><td>固定前缀</td><td>肖像和 First Chunk 的 3 个生成 Latent Frame。<a href="#steps">CleanForward</a> 在 t = 0 重算生成部分的 KV</td><td>First Chunk 的 1 个目标 Latent Frame 对应的 KV，取自 t = 0.75 的第二次前向，无 CleanForward</td></tr>
<tr><td>Subsequent Chunk 写回</td><td>t = 0.75 的音视频 KV，滚动保留最近 5 个非固定 Chunk</td><td>t = 0.75 的目标 Latent Frame KV，滚动保留最近 6 个非固定 Chunk</td></tr>
<tr><td>读入历史上限</td><td>视频分支的 19 个 Latent Frame，158 个音频位置</td><td>7 个目标 Latent Frame。源 Latent Frame、Reference Image 和文本不计入历史</td></tr>
<tr><td>Refiner 与交付</td><td>First Chunk 使用肖像编码得到的 AnchorLatent，输出 13 个 Video Frame，Subsequent Chunk 最多 12 个 Video Frame</td><td>First Chunk 无 AnchorLatent，输出 1 个 Video Frame，Subsequent Chunk 最多 4 个 Video Frame</td></tr>
<tr><td>逐 Chunk 推演</td><td><a href="#avatar-chunks">查看音视频历史与调用次数</a></td><td><a href="#edit-chunks">查看工作区与目标历史淘汰</a></td></tr>
</tbody></table></div>

<a name="partition"></a>

## 3. 并行与数据流

<a name="parallel-communication"></a>

<h3>3.1　并行策略与通信分析</h3>




<p>Backbone 采用 TP4，Refiner 采用 CP4。下表给出单卡通信前后的逻辑形状。</p>


<div><table><tr><th>调用位置</th><th>集合通信</th><th>单卡张量变化</th></tr>
<tr><td><a href="#vi-attn">Backbone 视频 Attention</a></td><td>AllGather → Attention → AllToAll</td><td>输入 [432,4096] 汇聚为 [1728,4096]。Attention 输出从 [1728,8,128] 转为 [432,32,128]</td></tr>
<tr><td><a href="#vi-attn">Backbone 音频 Attention</a></td><td>AllGather 与 ReduceScatter</td><td>按位置汇聚到 [25,4096]，输出投影的局部结果归并并切回 [Na,4096]</td></tr>
<tr><td><a href="#vi-moe">视频 MoE</a></td><td>AllGather、AllReduce、ReduceScatter</td><td>汇聚 1728 行，归并 [1728,256] 路由分数。专家输出归并后每卡保留 [432,4096]</td></tr>
<tr><td><a href="#vi-joint">Refiner Joint Attention</a></td><td>视频 AllToAll，音频 AllGather</td><td>视频从 Sl 行、32 头切到 Sv 行、8 头，计算后逆向交换。Avatar 额外汇聚音频头</td></tr></table></div>

<a name="refs"></a>

## 4. 参考资料

<p><a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L5">四个变体</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/conditioning.py#L364">条件编码</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/layers.py#L297">W4 打包</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L1160">Backbone 结构</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/dense_refiner.py#L216">单步更新</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/vae.py#L179">因果编解码</a></p>

<p><a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/dense_backbone.py#L475-L568">Mini 编辑分块</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/dense_backbone.py#L791-L813">两步循环</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/dense_backbone.py#L1194-L1244">Mini 可见域</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L1114-L1158">Pro 可见域</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/dense_refiner.py#L187-L239">Refiner 前缀</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/kv_history.py#L9-L12">KV Cache 上限</a></p>
