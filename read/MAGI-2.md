[← 全部报告](README.md)

# MAGI-2

MAGI-2 在同一序列中联合生成视频与双声道音频。482B 模型每个 token 约激活 27B 参数，16 步直接生成 540p 或 720p 视频。

| 核心规格 | 配置 | 说明 |
| --- | --- | --- |
| [Transformer](#weight-summary) | **482B / 27B** | 总参数量 / 每个 token 激活量 |
| [40 Layers](#layers) | **4 + 36** | 4 层 Dense · 36 层 MultiHeadMoE |
| [每个 MoE Head](#routing) | **256 · Top-K 8** | 16 个头 · 每层 4096 个 Routed Experts |
| [Shared Experts](#experts) | **1 + 3** | 全局 1 个 · 3 个模态各 1 个 |

## 目录

- [0. 模型介绍与系列规格](#spec)
- [1. 整体架构与张量流](#path)
  - [1.1　Magi2VideoPipeline · 输入条件与音视频交付](#architecture)
  - [1.2　模型参数与分模块权重分析](#core-weights)
    - [1.2.1　参数量与文件大小](#weight-summary)
    - [1.2.2　权重布局与逐层明细](#weights)
    - [1.2.3　PreAdapter 与 PostAdapter](#adapters)
    - [1.2.4　Attention 与 mHC 投影](#projection)
    - [1.2.5　MultiHeadMoE · 专家与分头投影](#experts)
  - [1.3　Video Frame、Latent Frame 与音频长度](#lengths)
  - [1.4　Magi2Sequence · 单路打包与 Shape 核算](#pack)
  - [1.5　16 步采样 · 视频和音频的独立时间表](#guidance)
- [2. Transformer 与核心算子](#modules)
  - [2.1　Magi2Transformer · 三模态投影与 40 层分工](#layers)
  - [2.2　mHC · 四路残差混合](#mhc)
  - [2.3　Attention · 64 个 Query 头与 8 个 KV 头](#visibility)
    - [2.3.1　FourierRoPE · 四轴位置与媒体时钟](#rope)
    - [2.3.2　FA Mask · 三类任务与可选局部窗口](#mask)
  - [2.4　MultiHeadMoE · 分头投影与三路相加](#routing)
- [3. 输入条件与媒体解码](#variants)
  - [3.1　QwenTextEncoder · 文本与媒体占位](#conditioning)
  - [3.2　I2V · 固定首个 Latent Frame](#first)
  - [3.3　R2V · 参考组与模态顺序](#reference)
  - [3.4　TurboVAED · 视频解码与尾部对齐](#decoders)
    - [3.4.1　EAR VAE · 双声道音频](#ear)
- [4. 并行与数据流](#partition)
  - [4.1　Ulysses 与专家分片](#parallel)
  - [4.2　NPU · Routed Experts 算子路径](#npu)
- [5. 参考资料与核对范围](#refs)

<a name="spec"></a>

## 0. 模型介绍与系列规格

<p>本文分析 sand-ai/MAGI-2，沿 vLLM-Omni 的 <code>Magi2VideoPipeline</code> 跟踪一次生成，结合 SandAI 官方实现核对算子和权重。三种输入共用一套 Transformer、双时间调度和解码器。默认单路推理，不构造负提示分支，不执行 CFG。</p>


<div><table>
<tr><th>任务</th><th>输入条件</th><th>如何进入 Transformer</th><th>输出</th></tr>
<tr><td><a href="#conditioning">T2V</a></td><td>Prompt</td><td>文本位于目标视频和音频之后</td><td>VideoRGB [Fo,H,W,3] 与 StereoAudio [A×1024,2]</td></tr>
<tr><td><a href="#first">I2V</a></td><td>Prompt + FirstRGB</td><td>FirstLatent 固定目标网格第 0 个 Latent Frame</td><td>首帧计入 Fo</td></tr>
<tr><td><a href="#reference">R2V</a></td><td>Prompt + RefImage、视频或音频</td><td>ReferenceRows 追加到文本之后，参考组还参与提示编码</td><td>只解码生成区，参考素材不拼入输出</td></tr>
</table></div>
<p>Omni 默认 10 秒、25 fps、720p、16∶9，默认时长上限 30 秒。帧率支持 12.5 和 25 fps。16∶9 下 540p 桶实际为 896 × 512，720p 为 1280 × 720。Fo 表示最终 Video Frame 数，A 表示目标音频 Latent 行数。下文 W × H 指像素宽高，张量内空间轴按 H、W 排列。</p>


<p>源码定位　<a href="https://github.com/vllm-project/vllm-omni/blob/333718286ecb36263a1c7ffa0e6025b67a9cdf5c/vllm_omni/diffusion/models/magi2/pipeline.py#L464-L479">正式版入口</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/333718286ecb36263a1c7ffa0e6025b67a9cdf5c/vllm_omni/diffusion/models/magi2/configuration.py#L99-L171">尺寸和时长</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/333718286ecb36263a1c7ffa0e6025b67a9cdf5c/vllm_omni/diffusion/models/magi2/pipeline.py#L1348-L1390">请求解析</a> · <a href="https://github.com/SandAI-org/MAGI-2/blob/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c/configs/magi2.json">官方配置</a></p>

<a name="path"></a>

## 1. 整体架构与张量流

<a name="architecture"></a>

<h3>1.1　Magi2VideoPipeline · 输入条件与音视频交付</h3>






<a name="mg-series"></a>

**图 01　MAGI-2 · 三类输入与音视频输出**

T2V 沿文本路径进入采样器。I2V 在目标网格内固定首帧。R2V 将参考内容作为额外条件。

下层与关联图　[Magi2Sampler · 展开 → Magi2Sampler · 单步预测与两条 Euler 更新](#mg-overview) · [ReferenceEncoder · 展开 → ReferenceEncoder · 按媒体类型整理条件](#mg-references)

正文与表格　[QwenTextEncoder → 3.1　QwenTextEncoder · 文本与媒体占位](#conditioning) · [WanEncoder → 3.2　I2V · 固定首个 Latent Frame](#first) · [TurboVAED → 3.4　TurboVAED · 视频解码与尾部对齐](#decoders) · [EARDecoder → 3.4.1　EAR VAE · 双声道音频](#ear) · [AppendTail → 1.3　Video Frame、Latent Frame 与音频长度](#lengths)

[![图 01　MAGI-2 · 三类输入与音视频输出](../assets/graphs/mg-series.svg)](../assets/graphs/mg-series.svg)

T2V 沿文本路径进入采样器。I2V 在目标网格内固定首帧。R2V 将参考内容作为额外条件。

[Mermaid 源码](../assets/graphs/mg-series.mmd)


<p>PromptIDs 表示按模板打包的文本输入，T0 为编码器输入长度。QwenTextEncoder 还接收参考组的图像或视频内容，截取用户提示区间后得到 T 行。FirstRGB 和 References 是可选输入。采样器输出的是整段 VideoLatent 和 AudioLatent。VAE 内部分块不会让 DiT 改为逐 Chunk 生成。</p>




<a name="core-weights"></a>

<h3>1.2　模型参数与分模块权重分析</h3>






<a name="weight-summary"></a>

<h4>1.2.1　参数量与文件大小</h4>




<div><table>
<tr><th>模型 / 模块</th><th>参数量</th><th>原始文件（精度 / 分片数 / 张量数 / 权重大小）</th><th>量化文件（精度 / 分片数 / 张量数 / 权重大小）</th></tr>
<tr><td>MAGI-2 Transformer</td><td>482.26B</td><td>BF16 + F32 / 41 / 856 / 898.81 GiB</td><td>—</td></tr>
<tr><td>Qwen3.5-27B</td><td>27.78B</td><td>BF16 + F32 / 11 / 1199 / 51.75 GiB</td><td>—</td></tr>
<tr><td>TurboVAED</td><td>0.11B</td><td>F32 / 1 / 80 / 0.40 GiB</td><td>—</td></tr>
</table></div>
<p>仅 Transformer 计入官方 482B 规模。41 个分片的 856 个张量合计 482,259,460,480 个存储元素，包含归一化参数和路由偏置等辅助项。约 27B 是官方单 token 激活口径。Qwen3.5-27B 按完整文件统计。另有独立的音频统计文件，mean 与 std 均为 FP32 [64]。</p>


<p>Wan2.2_VAE.pth 为 2,818,839,170 字节，ear_vae_44k.pyt 为 591,453,838 字节。这两个文件仅核对发布清单，未解析内部权重。下方查询覆盖 Transformer、Qwen3.5-27B 与 TurboVAED 的 53 个 Safetensors 文件。</p>




<a name="weights"></a>

<h4>1.2.2　权重布局与逐层明细</h4>



[在线查询完整权重](https://jiangmengyu18.github.io/InfraInsight/reports/MAGI-2.html#weights)


<p>可直接搜索 <code>block.layers.2.mlp.moe_mlp.W_gate_up</code>，或用 * 匹配所有层号。单张量大小按数据区计算，文件总大小含 Header。Linear 使用 [输出宽度,输入宽度]，逻辑 Shape 展开模态、头或专家轴。</p>




<a name="adapters"></a>

<h4>1.2.3　PreAdapter 与 PostAdapter</h4>



返回关联图　[图 03 PreAdapter / PostAdapter](#mg-transformer)



<div><table><thead><tr><th>图中算子</th><th>检查点权重名</th><th>逻辑 Shape</th><th>文件 Shape · 类型 · 大小</th><th>数量</th></tr></thead><tbody>
<tr><td><a href="#mg-transformer">PreAdapter</a></td><td><code>pre_adapter.video_embedder.weight</code></td><td>[24576,48]</td><td>[24576,48] · F32 · 4.5 MiB</td><td>1</td></tr>
<tr><td><a href="#mg-transformer">PreAdapter</a></td><td><code>pre_adapter.audio_embedder.weight</code></td><td>[24576,64]</td><td>[24576,64] · F32 · 6 MiB</td><td>1</td></tr>
<tr><td><a href="#mg-transformer">PreAdapter</a></td><td><code>pre_adapter.text_embedder.weight</code></td><td>[24576,5120]</td><td>[24576,5120] · F32 · 480 MiB</td><td>1</td></tr>
<tr><td><a href="#mg-transformer">PostAdapter</a></td><td><code>post_adapter.final_linear_video.weight</code></td><td>[48,24576]</td><td>[48,24576] · F32 · 4.5 MiB</td><td>1</td></tr>
<tr><td><a href="#mg-transformer">PostAdapter</a></td><td><code>post_adapter.final_linear_audio.weight</code></td><td>[64,24576]</td><td>[64,24576] · F32 · 6 MiB</td><td>1</td></tr>
</tbody></table></div>

<p>三个输入投影分别将 48、64、5120 维映射到 24576 维。PostAdapter 对视频和音频位置执行 RMSNorm 与各自的输出投影。文本行输出为零，视频行使用前 48 列。</p>




<a name="projection"></a>

<h4>1.2.4　Attention 与 mHC 投影</h4>



返回关联图　[图 05 Linear](#mg-mhc) · [图 06 GateLinear / QKVLinear](#mg-attn)



<div><table><thead><tr><th>图中算子</th><th>检查点权重名</th><th>逻辑 Shape</th><th>文件 Shape · 类型 · 大小</th><th>数量</th></tr></thead><tbody>
<tr><td><a href="#mg-attn">QKVLinear</a></td><td><code>block.layers.*.attention.linear_qkv.weight</code></td><td>[3,10240,6144]</td><td>[30720,6144] · BF16 · 360 MiB</td><td>4</td></tr>
<tr><td><a href="#mg-attn">QKVLinear</a></td><td><code>block.layers.*.attention.linear_qkv.weight</code></td><td>[10240,6144]</td><td>[10240,6144] · BF16 · 120 MiB</td><td>36</td></tr>
<tr><td><a href="#mg-attn">OutputLinear</a></td><td><code>block.layers.*.attention.linear_proj.weight</code></td><td>[3,6144,8192]</td><td>[18432,8192] · BF16 · 288 MiB</td><td>4</td></tr>
<tr><td><a href="#mg-attn">OutputLinear</a></td><td><code>block.layers.*.attention.linear_proj.weight</code></td><td>[6144,8192]</td><td>[6144,8192] · BF16 · 96 MiB</td><td>36</td></tr>
<tr><td><a href="#mg-attn">GateLinear</a></td><td><code>block.layers.*.attention.linear_g.weight</code></td><td>[3,64,6144]</td><td>[192,6144] · F32 · 4.5 MiB</td><td>4</td></tr>
<tr><td><a href="#mg-attn">GateLinear</a></td><td><code>block.layers.*.attention.linear_g.weight</code></td><td>[64,6144]</td><td>[64,6144] · F32 · 1.5 MiB</td><td>36</td></tr>
<tr><td><a href="#mg-mhc">Linear</a></td><td><code>block.layers.*.mhc_attn.proj.weight</code></td><td>[3,24,24576]</td><td>[72,24576] · F32 · 6.75 MiB</td><td>4</td></tr>
<tr><td><a href="#mg-mhc">Linear</a></td><td><code>block.layers.*.mhc_attn.proj.weight</code></td><td>[24,24576]</td><td>[24,24576] · F32 · 2.25 MiB</td><td>36</td></tr>
</tbody></table></div>

<p>在两端四层中，第一个轴按三个模态拼接，单个 token 只使用所属模态的矩阵。mhc_mlp 与 mhc_attn 的投影布局相同，各自持有权重。</p>




<a name="experts"></a>

<h4>1.2.5　MultiHeadMoE · 专家与分头投影</h4>



返回关联图　[图 07 SplitLinear / MergeLinear / SharedGateUp / ModalityGateUp / ModalityDown](#mg-moe) · [图 08 Einsum / GateUpLinear / DownLinear](#mg-router)



<div><table><thead><tr><th>图中算子</th><th>检查点权重名</th><th>逻辑 Shape</th><th>文件 Shape · 类型 · 大小</th><th>数量</th></tr></thead><tbody>
<tr><td><a href="#mg-moe">SplitLinear</a></td><td><code>block.layers.*.mlp.split_linear.weight</code></td><td>[8192,6144]</td><td>[8192,6144] · BF16 · 96 MiB</td><td>36</td></tr>
<tr><td><a href="#mg-router">Einsum</a></td><td><code>block.layers.*.mlp.moe_mlp.router.weight</code></td><td>[16,256,512]</td><td>[4096,512] · F32 · 8 MiB</td><td>36</td></tr>
<tr><td><a href="#mg-router">GateUpLinear</a></td><td><code>block.layers.*.mlp.moe_mlp.W_gate_up</code></td><td>[16,256,4096,512]</td><td>[4096,4096,512] · BF16 · 16,384 MiB</td><td>36</td></tr>
<tr><td><a href="#mg-router">DownLinear</a></td><td><code>block.layers.*.mlp.moe_mlp.W_down</code></td><td>[16,256,512,2048]</td><td>[4096,512,2048] · BF16 · 8,192 MiB</td><td>36</td></tr>
<tr><td><a href="#mg-moe">MergeLinear</a></td><td><code>block.layers.*.mlp.merge_linear.weight</code></td><td>[6144,8192]</td><td>[6144,8192] · BF16 · 96 MiB</td><td>36</td></tr>
<tr><td><a href="#mg-moe">SharedGateUp</a></td><td><code>block.layers.*.mlp.shared_gate_up_proj.weight</code></td><td>[4096,6144]</td><td>[4096,6144] · BF16 · 48 MiB</td><td>36</td></tr>
<tr><td><a href="#mg-moe">ModalityGateUp</a></td><td><code>block.layers.*.mlp.modality_gate_up_proj.weight</code></td><td>[3,4096,6144]</td><td>[12288,6144] · BF16 · 144 MiB</td><td>36</td></tr>
<tr><td><a href="#mg-moe">ModalityDown</a></td><td><code>block.layers.*.mlp.modality_down_proj.weight</code></td><td>[3,6144,2048]</td><td>[18432,2048] · BF16 · 72 MiB</td><td>36</td></tr>
</tbody></table></div>

<p>每层每个 Routed Expert 有 3 × 512 × 2048 个矩阵元素。4096 个专家合计 12,884,901,888 个元素，BF16 恰为 24 GiB。36 层合计 864 GiB。每个 token 在每层使用其中的 128 个专家，另走全局 1 个和匹配模态 1 个 Shared Expert。共享分支输入宽 6144，不能按 512 维小专家计数。</p>




<a name="lengths"></a>

<h3>1.3　Video Frame、Latent Frame 与音频长度</h3>



返回关联图　[图 01 AppendTail](#mg-series)


<p>令时长为 s 秒、帧率为 f。25 fps 时 δ = 1，12.5 fps 时 δ = 0。F = max(1, ceil((s × f − 1 − δ)/4) + 1)。解码得到 Fd = 1 + 4(F − 1) 个 Video Frame，最终 Fo = Fd + δ。音频长度 A = ceil(Fo × 44100 / (f × 1024))。</p>


<div><table>
<tr><th>请求时长 / fps</th><th>Latent Frame 数 F</th><th>解码 → 交付 Video Frame 数</th><th>540p / 720p 视频位置</th><th>音频位置 A</th><th>每声道采样点</th></tr>
<tr><td>2 s / 25</td><td>13</td><td>49 → 50</td><td>23,296 / 46,800</td><td>87</td><td>89,088</td></tr>
<tr><td>5 s / 25</td><td>32</td><td>125 → 126</td><td>57,344 / 115,200</td><td>218</td><td>223,232</td></tr>
<tr><td>10 s / 25</td><td>63</td><td>249 → 250</td><td>112,896 / 226,800</td><td>431</td><td>441,344</td></tr>
<tr><td>10 s / 12.5</td><td>32</td><td>125 → 125</td><td>57,344 / 115,200</td><td>431</td><td>441,344</td></tr>
<tr><td>30 s / 25</td><td>188</td><td>749 → 750</td><td>336,896 / 676,800</td><td>1292</td><td>1,323,008</td></tr>
</table></div>
<p>例如 5 秒、25 fps 请求覆盖到 126 个 Video Frame，交付时长 5.04 秒。10 秒、25 fps 请求的第 250 个 Video Frame 复制第 249 个。音频按完整 Hop 向上取整，下表保留解码器原始采样点数，封装时的裁剪另计。</p>


<p>源码定位　<a href="https://github.com/vllm-project/vllm-omni/blob/333718286ecb36263a1c7ffa0e6025b67a9cdf5c/vllm_omni/diffusion/models/magi2/configuration.py#L123-L143">长度计算</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/333718286ecb36263a1c7ffa0e6025b67a9cdf5c/vllm_omni/diffusion/models/magi2/pipeline.py#L1258-L1285">尾帧与音频输出</a></p>




<a name="pack"></a>

<h3>1.4　Magi2Sequence · 单路打包与 Shape 核算</h3>



返回关联图　[图 02 DataProxy / Unpack](#mg-overview) · [图 03 Permute](#mg-transformer) · [图 09 Concat](#mg-references)


<p>取 10 秒、720p、25 fps、16∶9，假设编码后 T = 128，无额外参考。h = H/16 = 45，w = W/16 = 80，V = Fhw。有效行数 S = V + A + T + R。以四路等长切分为例，L = 4 × ceil(S/4)，Padding 长度 P = L − S。</p>


<div><table>
<tr><th>张量</th><th>符号 shape</th><th>具体 shape</th><th>来源与作用</th></tr>
<tr><td>VideoInput</td><td>[48,F,h,w]</td><td>[48,63,45,80]</td><td>按 Latent Frame、高、宽展开为 226800 行</td></tr>
<tr><td>AudioState</td><td>[A,64]</td><td>[431,64]</td><td>当前音频样本</td></tr>
<tr><td>TextFeatures</td><td>[T,5120]</td><td>[128,5120]</td><td>提示区间，独立于 LatentRows</td></tr>
<tr><td>ReferenceRows</td><td>[R,64]</td><td>[0,64]</td><td>仅在提供参考时追加</td></tr>
<tr><td>LatentRows</td><td>[L,64]</td><td>[227360,64]</td><td>文本和 Padding 对应位置为零，视觉行仅使用前 48 列</td></tr>
<tr><td>TextRows</td><td>[T+P,5120]</td><td>[129,5120]</td><td>本例在末尾补一行</td></tr>
<tr><td>Coordinates</td><td>[L,10]</td><td>[227360,10]</td><td>四轴坐标及两组三维网格信息</td></tr>
<tr><td>TimeFeatures</td><td>[L,64]</td><td>[227360,64]</td><td>扩散时刻的正弦编码</td></tr>
<tr><td>LayerInput</td><td>[L,24576]</td><td>[227360,24576]</td><td>每个位置 4 × 6144 维</td></tr>
<tr><td>Velocity</td><td>[L,64]</td><td>[227360,64]</td><td>仅解包目标视频和音频区间</td></tr>
</table></div>
<p>逻辑序列依次为 VideoInput、AudioState、TextFeatures、RefAudio、RefImageRows、RefVideoRows、Padding。RefImage 和参考视频属于 Video 模态，RefAudio 属于 Audio 模态。分组投影暂时按模态重排，Attention 前恢复序列顺序。图中 L 为全局物理行数，S 为参与 Dense Attention 的有效行数。</p>


<p>源码定位　<a href="https://github.com/vllm-project/vllm-omni/blob/333718286ecb36263a1c7ffa0e6025b67a9cdf5c/vllm_omni/diffusion/models/magi2/data_proxy.py#L206-L302">构造与解包</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/333718286ecb36263a1c7ffa0e6025b67a9cdf5c/vllm_omni/diffusion/models/magi2/modeling.py#L1583-L1618">行切分与投影</a></p>




<a name="guidance"></a>

<h3>1.5　16 步采样 · 视频和音频的独立时间表</h3>



返回关联图　[图 02 Schedule](#mg-overview) · [图 03 Overwrite](#mg-transformer)




<a name="mg-overview"></a>

**图 02　Magi2Sampler · 单步预测与两条 Euler 更新**

图中展开一次迭代。第 1 步从独立噪声开始，后续步骤接收上次更新后的 Latent。首帧约束仅在提供 FirstRGB 时启用。

上层　[MAGI-2 · 三类输入与音视频输出 / Magi2Sampler](#mg-series)

下层与关联图　[Magi2Transformer · 展开 → Magi2Transformer · 输入投影与 40 层循环](#mg-transformer)

正文与表格　[HoldFirst → 3.2　I2V · 固定首个 Latent Frame](#first) · [DataProxy → 1.4　Magi2Sequence · 单路打包与 Shape 核算](#pack) · [Schedule → 1.5　16 步采样 · 视频和音频的独立时间表](#guidance) · [Unpack → 1.4　Magi2Sequence · 单路打包与 Shape 核算](#pack)

[![图 02　Magi2Sampler · 单步预测与两条 Euler 更新](../assets/graphs/mg-overview.svg)](../assets/graphs/mg-overview.svg)

<span>实线表示当前计算　<b>绿色虚线表示状态传递</b></span><br>图中展开一次迭代。第 1 步从独立噪声开始，后续步骤接收上次更新后的 Latent。首帧约束仅在提供 FirstRGB 时启用。

[Mermaid 源码](../assets/graphs/mg-overview.mmd)


<p>每步只调用一次联合 Transformer。设 uᵢ = 1 − i/16，tᵢ = αuᵢ / (1 + (α−1)uᵢ)。视频 α = 7，音频 α = 3。每条路径使用各自正的时间差 Δ = tᵢ − tᵢ₊₁，执行 xᵢ₊₁ = xᵢ − Δvᵢ。</p>


<div><table>
<tr><th>调度位置</th><th>视频 t</th><th>音频 t</th><th>行为</th></tr>
<tr><td>i = 0</td><td>1</td><td>1</td><td>初始化 VideoState 与 AudioState</td></tr>
<tr><td>i = 8</td><td>0.875</td><td>0.75</td><td>同一次前向使用两种时刻</td></tr>
<tr><td>i = 15</td><td>7/22</td><td>3/18</td><td>最后一次预测</td></tr>
<tr><td>i = 16</td><td>0</td><td>0</td><td>交付两路 Latent，不新增前向</td></tr>
</table></div>
<p>原始时间向量中，文本、参考条件和 I2V 的固定首帧均取 0。零时刻经过正弦编码后仍有非零分量，只有 Padding 对应的 TimeFeatures 被显式清零。每步覆盖 Embedded 的前 64 个通道，不增加序列位置。</p>


<p>源码定位　<a href="https://github.com/vllm-project/vllm-omni/blob/333718286ecb36263a1c7ffa0e6025b67a9cdf5c/vllm_omni/diffusion/models/magi2/sampler.py#L64-L145">双时间表与 Euler 更新</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/333718286ecb36263a1c7ffa0e6025b67a9cdf5c/vllm_omni/diffusion/models/magi2/data_proxy.py#L264-L300">时间编码</a></p>

<a name="modules"></a>

## 2. Transformer 与核心算子

<a name="layers"></a>

<h3>2.1　Magi2Transformer · 三模态投影与 40 层分工</h3>






<a name="mg-transformer"></a>

**图 03　Magi2Transformer · 输入投影与 40 层循环**

PreAdapter 为三种模态选择各自投影。TimeFeatures 覆盖最前面的 64 个通道。图示全局逻辑轴，实际分片见并行章节。

上层　[Magi2Sampler · 单步预测与两条 Euler 更新 / Magi2Transformer](#mg-overview)

下层与关联图　[TransformerLayer · 展开 → TransformerLayer · 双分支与四路残差](#mg-block)

正文与表格　[PreAdapter → 1.2.3　PreAdapter 与 PostAdapter](#adapters) · [PostAdapter → 1.2.3　PreAdapter 与 PostAdapter](#adapters) · [FourierRoPE → 2.3.1　FourierRoPE · 四轴位置与媒体时钟](#rope) · [Permute → 1.4　Magi2Sequence · 单路打包与 Shape 核算](#pack) · [Overwrite → 1.5　16 步采样 · 视频和音频的独立时间表](#guidance)

[![图 03　Magi2Transformer · 输入投影与 40 层循环](../assets/graphs/mg-transformer.svg)](../assets/graphs/mg-transformer.svg)

PreAdapter 为三种模态选择各自投影。TimeFeatures 覆盖最前面的 64 个通道。图示全局逻辑轴，实际分片见并行章节。

[Mermaid 源码](../assets/graphs/mg-transformer.mmd)


<div><table>
<tr><th>层号（从 0 开始）</th><th>Attention 与 mHC 投影</th><th>FFN</th></tr>
<tr><td>0–1、38–39</td><td>按模态选权重，恢复序列顺序后联合 Attention</td><td>三组独立 Dense MLP，6144 → 2×16384 → 6144</td></tr>
<tr><td>2–37</td><td>共用 QKV、输出投影和 mHC 投影</td><td>MultiHeadMoE，分支入口按模态归一化，另有模态专属的 Shared Expert</td></tr>
</table></div>
<p>16 步共执行 640 次 TransformerLayer，其中 576 次经过 MoELayer。此处按层调用计数，与多卡切分后的内核次数无关。</p>




<a name="mg-block"></a>

**图 04　TransformerLayer · 双分支与四路残差**

两个 MHCPre 使用不同权重。中间 36 层走 MoELayer，两端四层在同一位置调用 DenseMLP。

上层　[Magi2Transformer · 输入投影与 40 层循环 / TransformerLayer](#mg-transformer)

下层与关联图　[MHCPre · 展开 → MHCPre · 混合系数的三个去向](#mg-mhc) · [Attention · 展开 → Attention · GQA、Sink 与逐头门控](#mg-attn) · [MoELayer · 展开 → MoELayer · 路由、全局共享与模态分支](#mg-moe)

正文与表格　[MHCPost → 2.2　mHC · 四路残差混合](#mhc)

[![图 04　TransformerLayer · 双分支与四路残差](../assets/graphs/mg-block.svg)](../assets/graphs/mg-block.svg)

两个 MHCPre 使用不同权重。中间 36 层走 MoELayer，两端四层在同一位置调用 DenseMLP。

[Mermaid 源码](../assets/graphs/mg-block.mmd)


<p>源码定位　<a href="https://github.com/SandAI-org/MAGI-2/blob/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c/inference/model/magi2.py#L332-L358">层构造</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/333718286ecb36263a1c7ffa0e6025b67a9cdf5c/vllm_omni/diffusion/models/magi2/modeling.py#L1350-L1385">Omni 前向</a></p>




<a name="mhc"></a>

<h3>2.2　mHC · 四路残差混合</h3>



返回关联图　[图 04 MHCPost / MHCPost](#mg-block) · [图 05 Sinkhorn](#mg-mhc)




<a name="mg-mhc"></a>

**图 05　MHCPre · 混合系数的三个去向**

从四路残差得到一路 6144 维分支输入，另两组系数保留到 MHCPost。

上层　[TransformerLayer · 双分支与四路残差 / MHCPre](#mg-block)

正文与表格　[Linear → 1.2.4　Attention 与 mHC 投影](#projection) · [Sinkhorn → 2.2　mHC · 四路残差混合](#mhc)

[![图 05　MHCPre · 混合系数的三个去向](../assets/graphs/mg-mhc.svg)](../assets/graphs/mg-mhc.svg)

从四路残差得到一路 6144 维分支输入，另两组系数保留到 MHCPost。

[Mermaid 源码](../assets/graphs/mg-mhc.mmd)


<p>每行 4 × 6144 维的 Streams 展平并归一化。投影加偏置得到 24 个数，按 4、4、16 拆分。Pre 经 Sigmoid 后加权求和形成 BranchInput。Post 经 2 × Sigmoid 得到 Spread。Residual 重排为 4 × 4，先按行 Softmax，再做 20 轮列、行交替归一化，ε = 10⁻¹²。</p>


<p>MHCPost 的第 i 路输出等于 Σⱼ Mixᵢⱼ × Streamsⱼ + Spreadᵢ × BranchOut。Attention 和 FFN 各用一组独立系数，FFN 从 Attention 更新后的四路状态重新计算系数。</p>


<p>源码定位　<a href="https://github.com/SandAI-org/MAGI-2/blob/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c/inference/model/magi2.py#L299-L329">系数生成与回写</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/333718286ecb36263a1c7ffa0e6025b67a9cdf5c/vllm_omni/diffusion/models/magi2/modeling.py#L1242-L1335">Omni 实现</a></p>




<a name="visibility"></a>

<h3>2.3　Attention · 64 个 Query 头与 8 个 KV 头</h3>



返回关联图　[图 06 Subtract](#mg-attn)




<a name="mg-attn"></a>

**图 06　Attention · GQA、Sink 与逐头门控**

以未分片的 Dense 路径为例。RestoreQ、RestoreK、RestoreV 恢复序列顺序。Padding 不参与 Softmax。

上层　[TransformerLayer · 双分支与四路残差 / Attention](#mg-block)

正文与表格　[FlashAttention → 2.3.2　FA Mask · 三类任务与可选局部窗口](#mask) · [RoPE → 2.3.1　FourierRoPE · 四轴位置与媒体时钟](#rope) · [GateLinear → 1.2.4　Attention 与 mHC 投影](#projection) · [Subtract → 2.3　Attention · 64 个 Query 头与 8 个 KV 头](#visibility) · [QKVLinear → 1.2.4　Attention 与 mHC 投影](#projection)

[![图 06　Attention · GQA、Sink 与逐头门控](../assets/graphs/mg-attn.svg)](../assets/graphs/mg-attn.svg)

以未分片的 Dense 路径为例。RestoreQ、RestoreK、RestoreV 恢复序列顺序。Padding 不参与 Softmax。

[Mermaid 源码](../assets/graphs/mg-attn.mmd)


<p>每头 128 维。QKV 投影宽度为 8192 + 1024 + 1024 = 10240，每 8 个 Query 头共享一组 K/V。Q、K 分别执行 RMSNorm 和 RoPE，V 只恢复行顺序。标准路径对全部有效位置执行双向 Attention。</p>


<p>每个头有一个可学习的 Sink Logit，只参与 Softmax 分母。设 LSE 为正常 Key 的 LogSumExp，先将输出乘 Sigmoid(LSE − Sink)。回到模态顺序后，再乘由当前输入产生的 HeadGate。两次缩放来源不同，Sink 不占一个实际 Key 位置。</p>


<p>源码定位　<a href="https://github.com/SandAI-org/MAGI-2/blob/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c/inference/model/magi2.py#L122-L169">Sink 与门控公式</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/333718286ecb36263a1c7ffa0e6025b67a9cdf5c/vllm_omni/diffusion/models/magi2/modeling.py#L615-L793">Attention 投影</a></p>




<a name="rope"></a>

<h4>2.3.1　FourierRoPE · 四轴位置与媒体时钟</h4>



返回关联图　[图 03 FourierRoPE](#mg-transformer) · [图 06 RoPE](#mg-attn)


<p>Coordinates 由组序号、时间、高、宽及两组网格尺度组成。视频和音频采用同一个时间原点，每秒对应 5 个位置单位。文本沿组序号轴递增。附属于参考视频的音轨与该视频共用组号和起始时间，即使两者在序列里不相邻。</p>


<p>旋转宽度为 6144/64 = 96，每轴 12 个频带，正弦和余弦共 4 × 12 × 2 = 96 维。每头剩下 32 维不旋转。物理时间坐标与每步变化的扩散时间独立。</p>


<p>源码定位　<a href="https://github.com/vllm-project/vllm-omni/blob/333718286ecb36263a1c7ffa0e6025b67a9cdf5c/vllm_omni/diffusion/models/magi2/data_proxy.py#L123-L201">参考组与坐标</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/333718286ecb36263a1c7ffa0e6025b67a9cdf5c/vllm_omni/diffusion/models/magi2/modeling.py#L1400-L1426">频带映射</a></p>




<a name="mask"></a>

<h4>2.3.2　FA Mask · 三类任务与可选局部窗口</h4>



返回关联图　[图 06 FlashAttention](#mg-attn)




<a href="#mg-attn">↑ 返回架构图</a>

<details><summary>T2V</summary>
<p><b>RotatedQ</b> <code>[23511,64,128]</code>　<b>RotatedK / OrderedV</b> <code>[23511,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　VideoInput → AudioState → TextFeatures</p>


<p>13 × 1792 个 Video token、87 个 Audio token 和 128 个 Text token 共享一次双向 Attention。</p>


<a href="../assets/masks/mg-attn-mask-1.svg"><img src="../assets/masks/mg-attn-mask-1.svg" alt="Attention · 音视频联合序列 · T2V · 示例 35 × 35"></a>
</details>



<details><summary>I2V</summary>
<p><b>RotatedQ</b> <code>[23511,64,128]</code>　<b>RotatedK / OrderedV</b> <code>[23511,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　FirstLatent → VideoInput → AudioState → TextFeatures</p>


<p>FirstLatent 占用最前面的 1792 行，Timestep 固定为 0。其 Query 与 Key 均保留。</p>


<a href="../assets/masks/mg-attn-mask-2.svg"><img src="../assets/masks/mg-attn-mask-2.svg" alt="Attention · 音视频联合序列 · I2V · 示例 35 × 35"></a>
</details>



<details><summary>R2V · 图像</summary>
<p><b>RotatedQ</b> <code>[23511+Ri,64,128]</code>　<b>RotatedK / OrderedV</b> <code>[23511+Ri,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　VideoInput → AudioState → TextFeatures → RefImageRows</p>


<p>RefImage 追加在文本之后，Ri 是参考网格面积。目标视频的首帧仍由噪声初始化。</p>


<a href="../assets/masks/mg-attn-mask-3.svg"><img src="../assets/masks/mg-attn-mask-3.svg" alt="Attention · 音视频联合序列 · R2V · 图像 · 示例 38 × 38"></a>
</details>



<details><summary>R2V · 带音轨视频</summary>
<p><b>RotatedQ</b> <code>[23511+Ra+Rv,64,128]</code>　<b>RotatedK / OrderedV</b> <code>[23511+Ra+Rv,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　VideoInput → AudioState → TextFeatures → RefAudio → RefVideoRows</p>


<p>音轨先于视频网格进入序列，二者使用同一参考组的时间原点。</p>


<a href="../assets/masks/mg-attn-mask-4.svg"><img src="../assets/masks/mg-attn-mask-4.svg" alt="Attention · 音视频联合序列 · R2V · 带音轨视频 · 示例 46 × 46"></a>
</details>



<details><summary>R2V · 混合参考</summary>
<p><b>RotatedQ</b> <code>[23511+R,64,128]</code>　<b>RotatedK / OrderedV</b> <code>[23511+R,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　VideoInput → AudioState → TextFeatures → RefAudio → RefImageRows → RefVideoRows</p>


<p>R = Ra + Ri + Rv。参考条件保持在零时刻，仍与目标序列双向可见。</p>


<a href="../assets/masks/mg-attn-mask-5.svg"><img src="../assets/masks/mg-attn-mask-5.svg" alt="Attention · 音视频联合序列 · R2V · 混合参考 · 示例 49 × 49"></a>
</details>



<details><summary>T2V · 局部窗口</summary>
<p><b>FA 1　Video B1 Q</b> <code>[7168,64,128]</code>　<b>Visible K/V</b> <code>[14551,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　Video B1 → Video B2 → AudioState → TextFeatures</p>


<p><b>FA 2　Video B2 Q</b> <code>[7168,64,128]</code>　<b>Visible K/V</b> <code>[21719,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　Video B1 → Video B2 → Video B3 → AudioState → TextFeatures</p>


<p><b>FA 3　Video B3 Q</b> <code>[7168,64,128]</code>　<b>Visible K/V</b> <code>[16343,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　Video B2 → Video B3 → Video B4 → AudioState → TextFeatures</p>


<p><b>FA 4　Video B4 Q</b> <code>[1792,64,128]</code>　<b>Visible K/V</b> <code>[9175,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　Video B3 → Video B4 → AudioState → TextFeatures</p>


<p><b>FA 5　Audio + Text Q</b> <code>[215,64,128]</code>　<b>Visible K/V</b> <code>[23511,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　Video B1 → Video B2 → Video B3 → Video B4 → AudioState → TextFeatures</p>


<p>仅示例配置 magi2_sparse_window = 7168。四个视频块各自读取左右最多 7168 行及完整后缀。音频和文本一起读取全序列。</p>


<p>虚线划分独立 FA，各自执行 Softmax。灰格表示该调用未读取对应 Key。</p>


<a href="../assets/masks/mg-attn-mask-6.svg"><img src="../assets/masks/mg-attn-mask-6.svg" alt="Attention · 音视频联合序列 · T2V · 局部窗口 · 示例 35 × 35"></a>
</details>




<p>取 2 秒、540p、25 fps、T = 128。13 个 Latent Frame 各 1792 行，目标音频 87 行，基础序列共 23511 行。每个 Latent Frame 缩为 2 格，音频和文本分别缩为 4、5 格，参考素材按类型示意。纵轴 Query、横轴 Key，灰格不可见。图中不画 Padding。</p>


<p>默认 Dense 路径从第 1 步到第 16 步的可见范围相同。I2V 固定的是输入值和时间，首帧仍参与 Attention。最后一个面板单独展示可选的 magi2_sparse_window 路径，虚线划分独立调用，各块分别归一化。</p>


<p>源码定位　<a href="https://github.com/vllm-project/vllm-omni/blob/333718286ecb36263a1c7ffa0e6025b67a9cdf5c/vllm_omni/diffusion/models/magi2/sparse.py#L21-L55">局部窗口选键</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/333718286ecb36263a1c7ffa0e6025b67a9cdf5c/vllm_omni/diffusion/models/magi2/pipeline.py#L250-L265">窗口配置</a></p>




<a name="routing"></a>

<h3>2.4　MultiHeadMoE · 分头投影与三路相加</h3>



返回关联图　[图 08 TopK](#mg-router)




<a name="mg-moe"></a>

**图 07　MoELayer · 路由、全局共享与模态分支**

SplitLinear 将 6144 维映射到 8192 维，仅路由分支拆成 16 个头。每行在另两条分支使用完整的 6144 维输入。

上层　[TransformerLayer · 双分支与四路残差 / MoELayer](#mg-block)

下层与关联图　[MultiHeadMoE · 展开 → MultiHeadMoE · 每个 token 的 128 次分派](#mg-router)

正文与表格　[SplitLinear → 1.2.5　MultiHeadMoE · 专家与分头投影](#experts) · [MergeLinear → 1.2.5　MultiHeadMoE · 专家与分头投影](#experts) · [SharedGateUp → 1.2.5　MultiHeadMoE · 专家与分头投影](#experts) · [ModalityGateUp → 1.2.5　MultiHeadMoE · 专家与分头投影](#experts) · [ModalityDown → 1.2.5　MultiHeadMoE · 专家与分头投影](#experts)

[![图 07　MoELayer · 路由、全局共享与模态分支](../assets/graphs/mg-moe.svg)](../assets/graphs/mg-moe.svg)

SplitLinear 将 6144 维映射到 8192 维，仅路由分支拆成 16 个头。每行在另两条分支使用完整的 6144 维输入。

[Mermaid 源码](../assets/graphs/mg-moe.mmd)


<p>每行先经 RMSNorm。SplitLinear 将 6144 维扩到 8192，再拆成 16 × 512。每个 MoE Head 持有 256 个独立 Routed Experts，Top-K = 8。MergeLinear 将 8192 维结果还原到 6144，与全局和模态分支逐元素相加。</p>




<a name="mg-router"></a>

**图 08　MultiHeadMoE · 每个 token 的 128 次分派**

逻辑图将 EP 交换前后的全局行数记为 L。不同头内相同的专家编号对应不同权重。

上层　[MoELayer · 路由、全局共享与模态分支 / MultiHeadMoE](#mg-moe)

正文与表格　[Einsum → 1.2.5　MultiHeadMoE · 专家与分头投影](#experts) · [GateUpLinear → 1.2.5　MultiHeadMoE · 专家与分头投影](#experts) · [DownLinear → 1.2.5　MultiHeadMoE · 专家与分头投影](#experts) · [Dispatch → 4.2　NPU · Routed Experts 算子路径](#npu) · [Unpermute → 4.2　NPU · Routed Experts 算子路径](#npu) · [TopK → 2.4　MultiHeadMoE · 分头投影与三路相加](#routing)

[![图 08　MultiHeadMoE · 每个 token 的 128 次分派](../assets/graphs/mg-router.svg)](../assets/graphs/mg-router.svg)

逻辑图将 EP 交换前后的全局行数记为 L。不同头内相同的专家编号对应不同权重。

[Mermaid 源码](../assets/graphs/mg-router.mmd)


<p>对每个头，FP32 点积经 Sigmoid 得到原始 RouterScores。ExpertBias 只参与排序。用 Top-K 索引从原始得分中 Gather，做 L1 归一化后乘 5.16。因此每个头的 8 个入选权重之和约为 5.16。头 h 内的专家 e 对应全局编号 256h + e。</p>


<p>GateUpLinear 输出的前 2048 列为 Gate，后 2048 列为 Up。令 g = min(Gate,7)，u = clamp(Up,−7,7)，SwiGLU7 输出 g × Sigmoid(1.702g) × (u+1)。DownLinear 恢复 512 维，再按 RouteWeights 聚合。</p>


<p>源码定位　<a href="https://github.com/SandAI-org/MAGI-2/blob/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c/inference/model/magi2.py#L99-L107">SwiGLU7</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/333718286ecb36263a1c7ffa0e6025b67a9cdf5c/vllm_omni/diffusion/models/magi2/modeling.py#L983-L1027">Router</a> · <a href="https://github.com/SandAI-org/MAGI-2/blob/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c/inference/model/magi2.py#L268-L291">三路 FFN</a></p>

<a name="variants"></a>

## 3. 输入条件与媒体解码

<a name="conditioning"></a>

<h3>3.1　QwenTextEncoder · 文本与媒体占位</h3>



返回关联图　[图 01 QwenTextEncoder](#mg-series)


<p>三类任务均由 Qwen3.5-27B 编码提示词。按用户指定顺序组织参考组，图像和视频进入视觉分支，独立音频只在模板中占位。音频波形由 EAREncoder 单独处理。关闭 use_cache，取从 0 开始编号的第 61 层输出，按 prompt_start 截取 TextFeatures [T,5120]。</p>


<p>T2V 只需要 TextFeatures。采样器为整段视频和音频初始化噪声，ReferenceRows 长度为 0。</p>


<p>源码定位　<a href="https://github.com/vllm-project/vllm-omni/blob/333718286ecb36263a1c7ffa0e6025b67a9cdf5c/vllm_omni/diffusion/models/magi2/text_encoder.py">QwenTextEncoder</a></p>




<a name="first"></a>

<h3>3.2　I2V · 固定首个 Latent Frame</h3>



返回关联图　[图 01 WanEncoder](#mg-series) · [图 02 HoldFirst / HoldFirst](#mg-overview)


<p>仅提供一张图片且没有显式参考组、视频或音频时，默认将其作为 FirstRGB。也可以指定首图索引并同时使用参考组。WanEncoder 以确定性方式编码 FirstRGB，输出 FirstLatent [48,1,h,w]。</p>


<p>每一步都把 FirstLatent 放在目标视频的前 h × w 个位置，对应扩散时刻固定为 0。更新后再写回干净的 FirstLatent。其他位置可以读取这部分内容，视频长度 V 保持不变。</p>


<p>源码定位　<a href="https://github.com/vllm-project/vllm-omni/blob/333718286ecb36263a1c7ffa0e6025b67a9cdf5c/vllm_omni/diffusion/models/magi2/pipeline.py#L401-L418">首图选择</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/333718286ecb36263a1c7ffa0e6025b67a9cdf5c/vllm_omni/diffusion/models/magi2/sampler.py#L88-L117">首图约束</a></p>




<a name="reference"></a>

<h3>3.3　R2V · 参考组与模态顺序</h3>



返回关联图　[图 09 WanEncoder / WanEncoder / LoadMedia](#mg-references)




<a name="mg-references"></a>

**图 09　ReferenceEncoder · 按媒体类型整理条件**

输入 J 是媒体项数。三类输入均可缺省。参考视频的音轨在音频组内，位置编码保留父视频关系。

上层　[MAGI-2 · 三类输入与音视频输出 / ReferenceEncoder](#mg-series)

正文与表格　[EAREncoder → 3.4.1　EAR VAE · 双声道音频](#ear) · [WanEncoder → 3.3　R2V · 参考组与模态顺序](#reference) · [Concat → 1.4　Magi2Sequence · 单路打包与 Shape 核算](#pack) · [LoadMedia → 3.3　R2V · 参考组与模态顺序](#reference)

[![图 09　ReferenceEncoder · 按媒体类型整理条件](../assets/graphs/mg-references.svg)](../assets/graphs/mg-references.svg)

输入 J 是媒体项数。三类输入均可缺省。参考视频的音轨在音频组内，位置编码保留父视频关系。

[Mermaid 源码](../assets/graphs/mg-references.mmd)


<p>R2V 将参考素材编码为额外的 ReferenceRows，放在文本之后。参考组的顺序用于提示词和媒体关联，实际序列按照音频、图像、视频排列。音轨通过 audio_parents 关联所属视频。所有参考位置的扩散时刻为 0，解包时只取目标区间。</p>


<div><table>
<tr><th>来源</th><th>编码与对齐</th><th>符号 Shape</th><th>位置数</th></tr>
<tr><td>独立音频或视频音轨</td><td>EAREncoder，双声道 44.1 kHz</td><td>RefAudio [Ra,64]</td><td>Ra 为全部参考音频 Hop 数之和</td></tr>
<tr><td>图像</td><td>WanEncoder，48 维补零至 64</td><td>RefImageRows [Ri,64]</td><td>Ri = Σ hi × wi</td></tr>
<tr><td>视频</td><td>12.5 fps，末尾复制至 4n+1 个 Video Frame，再经 WanEncoder</td><td>RefVideoRows [Rv,64]</td><td>Rv = Σ fr × hr × wr，fr = n+1</td></tr>
</table></div>
<p>例如一张图的网格为 16 × 16，一段视频包含 9 个 Video Frame 且网格相同，另有 87 个音频位置。R = 87 + 256 + 3 × 256 = 1111。三类内容分别占 ReferenceRows 的 [0,87)、[87,343)、[343,1111)。</p>


<p>源码定位　<a href="https://github.com/vllm-project/vllm-omni/blob/333718286ecb36263a1c7ffa0e6025b67a9cdf5c/vllm_omni/diffusion/models/magi2/references.py#L176-L226">参考组</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/333718286ecb36263a1c7ffa0e6025b67a9cdf5c/vllm_omni/diffusion/models/magi2/references.py#L409-L454">媒体加载</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/333718286ecb36263a1c7ffa0e6025b67a9cdf5c/vllm_omni/diffusion/models/magi2/pipeline.py#L880-L906">确定性编码</a></p>




<a name="decoders"></a>

<h3>3.4　TurboVAED · 视频解码与尾部对齐</h3>



返回关联图　[图 01 TurboVAED](#mg-series)


<p>VideoLatent [48,F,h,w] 经非因果 TurboVAED 解码。配置中的通道宽度为 64、128、256、512，层数配置为 [2,2,2,3,3]。输出经 2 × 2 Unpatchify 还原像素，空间总倍率为 16。解码时的时间分块仅控制内存占用。</p>


<p>首个 Latent Frame 对应一个 Video Frame，后续每个对应四个。10 秒、25 fps 时，63 个 Latent Frame 解码出 249 个 Video Frame，再复制末尾一帧。12.5 fps 时，32 个 Latent Frame 直接输出 125 个 Video Frame。</p>




<a name="ear"></a>

<h4>3.4.1　EAR VAE · 双声道音频</h4>



返回关联图　[图 01 EARDecoder](#mg-series) · [图 09 EAREncoder](#mg-references)


<p>EAREncoder 将 RefPCM [2,Na] 编码为每个 Hop 64 维的均值向量，按通道计算 (z − mean) / std。EARDecoder 对生成的 AudioLatent [A,64] 反归一化，经两层 Transformer 和步幅为 [2,4,4,4,8] 的 OobleckDecoder 输出 StereoAudio [A × 1024,2]。10 秒示例中 A = 431，每声道返回 441344 个采样点。</p>


<p>源码定位　<a href="https://github.com/vllm-project/vllm-omni/blob/333718286ecb36263a1c7ffa0e6025b67a9cdf5c/vllm_omni/diffusion/models/magi2/ear_vae.py#L315-L375">EAR VAE</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/333718286ecb36263a1c7ffa0e6025b67a9cdf5c/vllm_omni/diffusion/models/magi2/pipeline.py">媒体解码</a></p>

<a name="partition"></a>

## 4. 并行与数据流

<a name="parallel"></a>

<h3>4.1　Ulysses 与专家分片</h3>




<p>以 TP = 1、Ulysses = 4 的 720p 示例说明分片。227359 个有效位置补齐到 227360。Attention 通过 AllToAll 将本地序列换成局部头，输出执行逆向交换。Padding 不参与有效位置的可见范围。</p>


<div><table>
<tr><th>张量</th><th>交换前每 Rank Shape</th><th>交换后每 Rank Shape</th></tr>
<tr><td>Query</td><td>[56840,64,128]</td><td>[227360,16,128]</td></tr>
<tr><td>Key、Value 各自</td><td>[56840,8,128]</td><td>[227360,2,128]</td></tr>
</table></div>
<p>MultiHeadMoE 优先使用传入的 ep_group，缺省复用 Ulysses 组。按 4 路分片时，Router 保留全部 16 个头，每个 Rank 只保存 4 个头的 1024 个 Routed Experts。每层 GateUp 和 Down 权重在 BF16 下合计 24 GiB，四分后每 Rank 为 6 GiB。36 层合计每 Rank 216 GiB，尚未计入共享分支、Attention 和运行时张量。该算例只说明张量布局。</p>


<p>源码定位　<a href="https://github.com/vllm-project/vllm-omni/blob/333718286ecb36263a1c7ffa0e6025b67a9cdf5c/vllm_omni/diffusion/models/magi2/attention_parallel.py#L74-L108">Attention 通信</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/333718286ecb36263a1c7ffa0e6025b67a9cdf5c/vllm_omni/diffusion/models/magi2/modeling.py#L849-L899">专家分片</a></p>




<a name="npu"></a>

<h3>4.2　NPU · Routed Experts 算子路径</h3>



返回关联图　[图 08 Dispatch / Unpermute](#mg-router)


<p>在 vLLM-Omni 的 NPU 实现中，局部专家编号为 256 × 本地头索引 + 头内专家编号。将本地头和位置展平，用每行的 8 个编号完成路由。下表按合并 GateUp 权重的路径展开。</p>


<div><table>
<tr><th>算子</th><th>输入与输出语义</th></tr>
<tr><td>npu_moe_init_routing_v2</td><td>按专家重排 512 维输入，返回行索引和各专家处理的行数</td></tr>
<tr><td>npu_grouped_matmul</td><td>每个专家独立执行 GateUpLinear，512 → 4096</td></tr>
<tr><td>npu_clipped_swiglu</td><td>非交错 Gate 与 Up，alpha = 1.702、limit = 7、bias = 1，4096 → 2048</td></tr>
<tr><td>npu_grouped_matmul</td><td>DownLinear，2048 → 512</td></tr>
<tr><td>npu_moe_token_unpermute</td><td>根据排序索引还原位置，按 RouteWeights 加权合并 8 路结果</td></tr>
</table></div>
<p>源码定位　<a href="https://github.com/vllm-project/vllm-omni/blob/333718286ecb36263a1c7ffa0e6025b67a9cdf5c/vllm_omni/diffusion/models/magi2/layers/npu/mh_moe.py#L114-L208">NPU 路由与专家计算</a></p>

<a name="refs"></a>

## 5. 参考资料与核对范围

<p>模型定义与默认规格见 <a href="https://github.com/SandAI-org/MAGI-2/blob/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c/configs/magi2.json">官方配置</a>、<a href="https://github.com/SandAI-org/MAGI-2/blob/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c/inference/model/magi2.py">官方 Transformer</a> 和 <a href="https://github.com/SandAI-org/MAGI-2/blob/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c/README.md">发布说明</a>。推理流程与设备适配分别依据 <a href="https://github.com/vllm-project/vllm-omni/blob/333718286ecb36263a1c7ffa0e6025b67a9cdf5c/vllm_omni/diffusion/models/magi2/pipeline.py">vLLM-Omni Pipeline</a> 和 <a href="https://github.com/vllm-project/vllm-omni/blob/333718286ecb36263a1c7ffa0e6025b67a9cdf5c/vllm_omni/diffusion/models/magi2/modeling.py">Modeling</a>。</p>


<p><a href="https://huggingface.co/sand-ai/MAGI-2/tree/b2622a9d6c127c66ca73d28a73fdd7050f9e171c">sand-ai/MAGI-2</a> · b2622a9d6c12</p>


<p><a href="https://huggingface.co/Qwen/Qwen3.5-27B/tree/81a287ca484a5e71148f5beb7f367bb5286d70f9">Qwen/Qwen3.5-27B</a> · 81a287ca484a</p>


<p><a href="https://huggingface.co/sand-ai/MAGI-2-TurboVAED/tree/e71461270f40d2d3f0105961213ba959e06d668b">sand-ai/MAGI-2-TurboVAED</a> · e71461270f40</p>


<p><a href="https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/921dbaf3f1674a56f47e83fb80a34bac8a8f203e">Wan-AI/Wan2.2-TI2V-5B</a> · 921dbaf3f167</p>


<p><a href="https://huggingface.co/earlab/EAR_VAE/tree/5950873f1bca6d105fb873af8b68f43b05380093">earlab/EAR_VAE</a> · 5950873f1bca</p>


<p>权重明细取自 Safetensors 文件头，Wan 和 EAR 仅核对发布文件大小。Shape、Mask 和分片示例由源码推演，未执行推理或性能测试。</p>
