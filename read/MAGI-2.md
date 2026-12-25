[← 全部报告](README.md)

# MAGI-2

MAGI-2 Preview 在同一条序列里联合预测视频与音频。4 路 mHC 保留残差状态，12 个 MoE Head 分别路由。一次请求生成 10 秒视频和双声道音频。

| 核心规格 | 配置 | 说明 |
| --- | --- | --- |
| [Preview 参数量](#weight-summary) | **113.93B** | 不含条件编码与解码 |
| [Backbone](#layers) | **40 Layers** | 4 Dense + 36 Multi-Head MoE |
| [每个 MoE Head](#routing) | **Top-K = 6** | 256 Routed Experts / Head |
| [每个 MoE 层的 Shared Experts](#experts) | **1 + 3** | 全局 1 个，每种模态 1 个 |

## 目录

- [0. 模型介绍与输入输出](#spec)
- [1. 整体架构与张量流](#path)
  - [1.1　Preview · 输入条件与两路解码](#architecture)
  - [1.2　模型参数与分模块权重分析](#core-weights)
    - [1.2.1　参数量与文件大小](#weight-summary)
    - [1.2.2　权重布局与逐层明细](#weights)
    - [1.2.3　PreAdapter 与 PostAdapter](#adapters)
    - [1.2.4　Attention 与 mHC 投影](#projection)
    - [1.2.5　MultiHeadMoE · 专家权重布局](#experts)
  - [1.3　双路 CFG · 序列打包与 Shape 核算](#pack)
  - [1.4　PreviewSampler · 每个 Timestep 的数据依赖](#guidance)
- [2. 关键模块](#modules)
  - [2.1　PreviewTransformer · 40 层的分工](#layers)
  - [2.2　mHC · 4 路残差与两次分支连接](#mhc)
  - [2.3　PackedAttention · 三模态可见范围](#visibility)
    - [2.3.1　FA Mask · PackedAttention · VarlenAttention](#mask)
  - [2.4　MultiHeadMoE · 每个 Token 的 72 次路由分配](#routing)
- [3. 条件路径与媒体还原](#variants)
  - [3.1　T2VA · 正负文本](#conditioning)
  - [3.2　I2VA · FigureToken 与图像位置](#reference)
  - [3.3　TurboVAE 与 Stable Audio](#decoders)
- [4. 推理优化与成本](#optimization)
  - [4.1　SP、EP 与分阶段驻留](#parallel)
  - [4.2　Ascend · Attention 与专家算子](#npu-ops)
  - [4.3　单分支单层 FLOP 与激活量](#cost)
- [5. 验证与性能边界](#performance)
  - [5.1　输入边界与证据范围](#checks)
- [6. 参考资料](#refs)

<a name="spec"></a>

## 0. 模型介绍与输入输出

<p>Omni 的 Magi2Pipeline 运行 Preview 阶段。先生成整段音视频 Latent，完成最后一次更新后解码。TurboVAE 内部分块执行，API 不逐 Chunk 交付预测。</p>


<div><table>
<tr><th>任务</th><th>输入</th><th>计算分支</th><th>输出</th></tr>
<tr><td>T2VA</td><td>非空 Prompt</td><td>正、负文本各一条 CFG 分支</td><td>VideoRGB 与 StereoAudio</td></tr>
<tr><td>I2VA</td><td>Prompt + 至多一张 Reference Image</td><td>另加 FigureToken 和图像位置</td><td>同一对输出，图像只作条件</td></tr>
<tr><td>原生分辨率</td><td>272p 或 540p</td><td>实际 W×H 为 448×256 或 896×512</td><td>output_width 与 output_height 只做末端缩放</td></tr>
</table></div>
<p>单请求只生成一份结果。VideoRGB [125,H,W,3] 为 uint8 RGB，12.5 fps。StereoAudio [441000,2] 为 44.1 kHz 双声道采样。num_frames=1 是框架默认占位值，仍输出 125 个 Video Frame。use_refiner=True 会被拒绝。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/pipeline_magi2.py#L1013-L1088">请求约束 · 1013-1088</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/pipeline_magi2.py#L1131-L1155">输出封装 · 1131-1155</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/pipeline_magi2.py#L82-L88">分辨率映射 · 82-88</a></div>

<a name="path"></a>

## 1. 整体架构与张量流

<a name="architecture"></a>

<h3>1.1　Preview · 输入条件与两路解码</h3>






<a name="mg-series"></a>

**图 01　MAGI-2 Preview · 音视频联合生成**

272p 示例 · 448×256，10 秒，125 个 Video Frame。音频和视频分别解码。

下层与关联图　[PreviewSampler · 展开 → PreviewSampler · 双路 CFG 与同步更新](#mg-overview)

正文与表格　[ReferenceEncoder → 3.2　I2VA · FigureToken 与图像位置](#reference) · [正文本 / Qwen35 → 3.1　T2VA · 正负文本](#conditioning) · [负文本 / Qwen35 → 3.1　T2VA · 正负文本](#conditioning) · [FigurePool → 3.2　I2VA · FigureToken 与图像位置](#reference) · [TurboVAE → 3.3　TurboVAE 与 Stable Audio](#decoders) · [AudioDecoder → 3.3　TurboVAE 与 Stable Audio](#decoders)

[![图 01　MAGI-2 Preview · 音视频联合生成](../assets/graphs/mg-series.svg)](../assets/graphs/mg-series.svg)

以 T2VA 为主路径。Reference Image 可选，I2VA 才产生 ImageCondition。两个 Scheduler 在同一轮更新视频与音频，完成全部 Timestep 后分别解码。

[Mermaid 源码](../assets/graphs/mg-series.mmd)




<a name="core-weights"></a>

<h3>1.2　模型参数与分模块权重分析</h3>






<a name="weight-summary"></a>

<h4>1.2.1　参数量与文件大小</h4>




<div><table>
<tr><th>模型 / 模块</th><th>参数量</th><th>原始文件（精度 / 分片数 / 张量数 / 权重大小）</th><th>量化文件（精度 / 分片数 / 张量数 / 权重大小）</th></tr>
<tr><td>Preview</td><td>113.93B</td><td>BF16 + F32 / 56 / 1371 / 212.44 GiB</td><td>—</td></tr>
<tr><td>Qwen3.5</td><td>27.78B</td><td>BF16 + F32 / 11 / 1199 / 51.75 GiB</td><td>—</td></tr>
<tr><td>Stable Audio</td><td>1.21B</td><td>F32 / 1 / 745 / 4.52 GiB</td><td>—</td></tr>
<tr><td>Refiner · 未调用</td><td>6.72B</td><td>BF16 + F32 / 3 / 281 / 12.56 GiB</td><td>—</td></tr>
</table></div>
<p>按文件内存储元素计，包含归一化、路由偏置等辅助张量。Preview 对应去噪网络。Qwen3.5 和 Stable Audio 按完整文件统计，运行只使用所需模块。Refiner 是独立检查点，查询中保留，未计入 Preview。另有 Wan2.2 图像编码权重 2.63 GiB 和 TurboVAE 权重 1.74 GiB，PTH、CKPT 未纳入 safetensors 查询。</p>




<a name="weights"></a>

<h4>1.2.2　权重布局与逐层明细</h4>



[在线查询完整权重](https://jiangmengyu18.github.io/InfraInsight/reports/MAGI-2.html#weights)


<p>按 safetensors 文件头统计。文件大小包括头部，单张量大小只计数据区。下表的 * 匹配层号，线性层按 [输出维,输入维] 标注，打包矩阵另列逻辑轴序。</p>




<a name="adapters"></a>

<h4>1.2.3　PreAdapter 与 PostAdapter</h4>



返回关联图　[图 03 PreAdapter / PostAdapter](#mg-transformer)



<div><table><thead><tr><th>图中算子</th><th>检查点权重名</th><th>逻辑 Shape</th><th>文件 Shape · 类型 · 大小</th><th>数量</th></tr></thead><tbody>
<tr><td><a href="#mg-transformer">PreAdapter</a></td><td><code>pre_adapter.video_embedder.weight</code></td><td>[12288,48]</td><td>[12288,48] · F32 · 2.25 MiB</td><td>1</td></tr>
<tr><td><a href="#mg-transformer">PreAdapter</a></td><td><code>pre_adapter.audio_embedder.weight</code></td><td>[12288,64]</td><td>[12288,64] · F32 · 3 MiB</td><td>1</td></tr>
<tr><td><a href="#mg-transformer">PreAdapter</a></td><td><code>pre_adapter.text_embedder.weight</code></td><td>[12288,5120]</td><td>[12288,5120] · F32 · 240 MiB</td><td>1</td></tr>
<tr><td><a href="#mg-transformer">PostAdapter</a></td><td><code>post_adapter.final_linear_video.weight</code></td><td>[48,12288]</td><td>[48,12288] · F32 · 2.25 MiB</td><td>1</td></tr>
<tr><td><a href="#mg-transformer">PostAdapter</a></td><td><code>post_adapter.final_linear_audio.weight</code></td><td>[64,12288]</td><td>[64,12288] · F32 · 3 MiB</td><td>1</td></tr>
</tbody></table></div>



<a name="projection"></a>

<h4>1.2.4　Attention 与 mHC 投影</h4>



返回关联图　[图 05 MatMul](#mg-mhc) · [图 06 QKVLinear / OutputLinear](#mg-attn)


<p>以下 QKV 和输出矩阵取中间 36 层。外侧 4 层按视频、音频、文本堆叠 3 组 QKV 权重，物理 Shape [27648,3072]，每种模态只用 [9216,3072]。mhc_phi_fused_attn 按右乘方向存储。</p>



<div><table><thead><tr><th>图中算子</th><th>检查点权重名</th><th>逻辑 Shape</th><th>文件 Shape · 类型 · 大小</th><th>数量</th></tr></thead><tbody>
<tr><td><a href="#mg-attn">QKVLinear</a></td><td><code>block.layers.*.attention.linear_qkv.weight</code></td><td>[9216,3072]</td><td>[9216,3072] · BF16 · 54 MiB</td><td>36</td></tr>
<tr><td><a href="#mg-attn">OutputLinear</a></td><td><code>block.layers.*.attention.linear_proj.weight</code></td><td>[3072,3072]</td><td>[3072,3072] · BF16 · 18 MiB</td><td>36</td></tr>
<tr><td><a href="#mg-attn">VarlenAttention</a></td><td><code>block.layers.*.attention.sinks</code></td><td>[1,24]</td><td>[1,24] · F32 · 96 B</td><td>40</td></tr>
<tr><td><a href="#mg-block">MHCPre</a></td><td><code>block.layers.*.mhc_phi_fused_attn</code></td><td>[12288,24]</td><td>[12288,24] · F32 · 1.125 MiB</td><td>40</td></tr>
</tbody></table></div>



<a name="experts"></a>

<h4>1.2.5　MultiHeadMoE · 专家权重布局</h4>



返回关联图　[图 07 SharedFC1 / ModalityFC1 / MergeLinear](#mg-moe) · [图 08 Einsum / GateLinear / UpLinear / DownLinear](#mg-router)


<p>每层 12 个路由头，每头独立持有 256 个 Routed Experts，Top-K = 6。头号和专家号合并为 3072。另有 1 个全局 Shared Expert 和 3 个模态专属 Shared Experts。每个 Token 只执行其中的全局分支与匹配模态的分支。</p>



<div><table><thead><tr><th>图中算子</th><th>检查点权重名</th><th>逻辑 Shape</th><th>文件 Shape · 类型 · 大小</th><th>数量</th></tr></thead><tbody>
<tr><td><a href="#mg-router">Einsum</a></td><td><code>block.layers.*.mlp.moe_mlp.gate</code></td><td>[12,256,256]</td><td>[3072,256] · F32 · 3 MiB</td><td>36</td></tr>
<tr><td><a href="#mg-router">GateLinear</a></td><td><code>block.layers.*.mlp.moe_mlp.W_gate</code></td><td>[12,256,1280,256]</td><td>[3072,256,1280] · BF16 · 1,920 MiB</td><td>36</td></tr>
<tr><td><a href="#mg-router">UpLinear</a></td><td><code>block.layers.*.mlp.moe_mlp.W_up</code></td><td>[12,256,1280,256]</td><td>[3072,256,1280] · BF16 · 1,920 MiB</td><td>36</td></tr>
<tr><td><a href="#mg-router">DownLinear</a></td><td><code>block.layers.*.mlp.moe_mlp.W_down</code></td><td>[12,256,256,1280]</td><td>[3072,1280,256] · BF16 · 1,920 MiB</td><td>36</td></tr>
<tr><td><a href="#mg-moe">SharedFC1</a></td><td><code>block.layers.*.mlp.shared_expert_fc1.weight</code></td><td>[2560,3072]</td><td>[2560,3072] · BF16 · 15 MiB</td><td>36</td></tr>
<tr><td><a href="#mg-moe">ModalityFC1</a></td><td><code>block.layers.*.mlp.modality_specific_shared_expert_fc1.weight</code></td><td>[3,2560,3072]</td><td>[7680,3072] · BF16 · 45 MiB</td><td>36</td></tr>
<tr><td><a href="#mg-moe">ModalityFC2</a></td><td><code>block.layers.*.mlp.modality_specific_shared_expert_fc2.weight</code></td><td>[3,3072,1280]</td><td>[9216,1280] · BF16 · 22.5 MiB</td><td>36</td></tr>
</tbody></table></div>

<p>三组专家投影权重的逻辑轴为 [头,专家,输出维,输入维]。W_gate 和 W_up 文件末两轴按输入、输出排列，W_down 也按输入、输出排列，映射方向为 1280→256。每组 BF16 专家矩阵占 1.875 GiB，每层三组合计 5.625 GiB。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/configuration_magi2.py#L19-L85">模型配置 · 19-85</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/modeling_magi2.py#L246-L342">共享与路由路径 · 246-342</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/layers/native/mh_moe.py#L252-L305">分头计算 · 252-305</a></div>


<a name="pack"></a>

<h3>1.3　双路 CFG · 序列打包与 Shape 核算</h3>



返回关联图　[图 02 PackCFG](#mg-overview) · [图 03 WriteTime](#mg-transformer)


<p>取单请求 272p，T=128、U=64 分别代表假设的正负文本有效长度。T2VA 的 R=0。I2VA 中 R=1+hr×wr，含 FigureToken。每条分支按视频、音频、文本、可选图像条件的顺序打包。</p>


<div>V = 32hw　·　S₊ = V + 250 + T + R　·　S₋ = V + 250 + U + R　·　S = S₊ + S₋</div>
<div><table>
<tr><th>张量</th><th>符号 shape</th><th>轴与计算</th><th>具体 shape</th></tr>
<tr><td>VideoNoise</td><td>[1,48,32,h,w]</td><td>h=H/16，w=W/16，Patch 为 1×1×1</td><td>[1,48,32,16,28]</td></tr>
<tr><td>AudioNoise</td><td>[1,250,64]</td><td>10 秒 × 25 个音频位置/秒</td><td>[1,250,64]</td></tr>
<tr><td>TextFeatures</td><td>[1,T,5120]</td><td>Qwen3.5 正文本输出</td><td>[1,128,5120]</td></tr>
<tr><td>NegativeFeatures</td><td>[1,U,5120]</td><td>负文本独立编码</td><td>[1,64,5120]</td></tr>
<tr><td>PackedTokens</td><td>[S,5120]</td><td>14336 个视频位置，两个分支分别 14714、14650 行</td><td>[29364,5120]</td></tr>
<tr><td>CuSeqLens</td><td>[Bcfg+1]</td><td>同卡打包为 [0,14714,29364]</td><td>[3]</td></tr>
<tr><td>TimeChannels</td><td>[S,64]</td><td>逐位置正弦编码</td><td>[29364,64]</td></tr>
<tr><td>LayerInput</td><td>[S,4×3072]</td><td>每个位置 4 路 Stream</td><td>[29364,12288]</td></tr>
<tr><td>PackedVelocity</td><td>[S,64]</td><td>视频取前 48 列，音频取 64 列，丢弃条件输出</td><td>[29364,64]</td></tr>
</table></div>
<p>PackCFG 先补齐文本以构造 batch，再按有效长度截断。不同模态沿通道补零至 5120。轴 S 是一次调用的物理行数，CFG 分卡时分别取 S₊、S₋。TimeChannels 使用 t/1000，文本和图像条件的时间输入为 0，写入 Embedded 的前 64 列，没有增加额外时间位置。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/sampler_magi2.py#L261-L333">CFG 输入 · 261-333</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/preview_data_proxy.py#L243-L296">有效长度 · 243-296</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/preview_data_proxy.py#L398-L416">时间通道 · 398-416</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/preview_data_proxy.py#L590-L681">打包与还原 · 590-681</a></div>


<a name="guidance"></a>

<h3>1.4　PreviewSampler · 每个 Timestep 的数据依赖</h3>



返回关联图　[图 02 VideoCFG / AudioCFG / VideoUniPC / AudioUniPC](#mg-overview)




<a name="mg-overview"></a>

**图 02　PreviewSampler · 双路 CFG 与同步更新**

默认 100 步，每步各有一条正文本分支和一条负文本分支。

上层　[MAGI-2 Preview · 音视频联合生成 / PreviewSampler](#mg-series)

下层与关联图　[PreviewTransformer · 展开 → PreviewTransformer · 从分发到输出投影](#mg-transformer)

正文与表格　[PackCFG → 1.3　双路 CFG · 序列打包与 Shape 核算](#pack) · [VideoCFG → 1.4　PreviewSampler · 每个 Timestep 的数据依赖](#guidance) · [AudioCFG → 1.4　PreviewSampler · 每个 Timestep 的数据依赖](#guidance) · [VideoUniPC → 1.4　PreviewSampler · 每个 Timestep 的数据依赖](#guidance) · [AudioUniPC → 1.4　PreviewSampler · 每个 Timestep 的数据依赖](#guidance)

[![图 02　PreviewSampler · 双路 CFG 与同步更新](../assets/graphs/mg-overview.svg)](../assets/graphs/mg-overview.svg)

黑色实线为常规路径　<span>绿色虚线表示状态传递</span><br>VideoState 和 AudioState 由本轮 Scheduler 写回，只有下一轮读取。两条 CFG 分支可沿序列打包或分配到不同 rank。图中 S 是本次调用包含的总行数。

[Mermaid 源码](../assets/graphs/mg-overview.mmd)


<p>默认 100 次更新，两个 FlowUniPCMultistepScheduler 使用相同的 shift=7，分别保存各自的历史。正负条件以相同的当前样本为输入。配置 CFG 并行时先分出两个预测，再合并结果。</p>


<div>VideoVelocity = V₋ + 5(V₊ − V₋)　·　AudioVelocity = A₋ + 7(A₊ − A₋)</div>
<p>VideoPair 和 AudioPair 的首轴均为正、负两路。各自更新后恢复 batch=1，最后一个 Timestep 的结果直接交给解码器。100 次更新对应 200 个单分支等效预测，合批执行时每轮只需一次 Transformer 调用。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/sampler_magi2.py#L104-L120">双 Scheduler · 104-120</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/sampler_magi2.py#L154-L232">更新循环 · 154-232</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/sampler_magi2.py#L533-L581">CFG 合并 · 533-581</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/pipeline_magi2.py#L946-L1010">初始化与解码 · 946-1010</a></div>

<a name="modules"></a>

## 2. 关键模块

<a name="layers"></a>

<h3>2.1　PreviewTransformer · 40 层的分工</h3>



返回关联图　[图 04 DenseMLP](#mg-block)




<a name="mg-transformer"></a>

**图 03　PreviewTransformer · 从分发到输出投影**

T2VA 示例 · 每次合批 29364 行，LayerInput 的最后一维为 4×3072。

上层　[PreviewSampler · 双路 CFG 与同步更新 / PreviewTransformer](#mg-overview)

下层与关联图　[LayerStack · 展开 → LayerStack · mHC 双分支与层号选择](#mg-block)

正文与表格　[PreAdapter → 1.2.3　PreAdapter 与 PostAdapter](#adapters) · [PostAdapter → 1.2.3　PreAdapter 与 PostAdapter](#adapters) · [Dispatch → 4.1　SP、EP 与分阶段驻留](#parallel) · [WriteTime → 1.3　双路 CFG · 序列打包与 Shape 核算](#pack)

[![图 03　PreviewTransformer · 从分发到输出投影](../assets/graphs/mg-transformer.svg)](../assets/graphs/mg-transformer.svg)

图中标注未分片的全局 Shape。SP 开启时行数在 Dispatch 后变为本卡份额，输出在 Undispatch 后恢复。图中 LayerStack 表示 40 层，每层复用相同的多流接口。

[Mermaid 源码](../assets/graphs/mg-transformer.mmd)


<div><table>
<tr><th>层号（从 0 开始）</th><th>Attention</th><th>FFN</th></tr>
<tr><td>0–1、38–39</td><td>模态独立投影，恢复样本顺序后联合计算</td><td>每种模态独立 DenseMLP，3072 → 2×8192 → 3072</td></tr>
<tr><td>2–37</td><td>共享 QKV 与输出投影</td><td>MultiHeadMoE，头宽 256，专家中间维 1280</td></tr>
</table></div>
<p>PreAdapter 按索引选择每种模态的有效输入列，投影至 12288。Permute 把同模态位置聚合，40 层后 InversePermute 还原顺序。PostAdapter 分别对视频和音频做 RMSNorm 与 Linear，文本不作为生成结果。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/modeling_magi2.py#L344-L454">Adapter 与层选择 · 344-454</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/modeling_magi2.py#L649-L666">层循环 · 649-666</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/modeling_magi2.py#L723-L759">Dispatch · 723-759</a></div>


<a name="mhc"></a>

<h3>2.2　mHC · 4 路残差与两次分支连接</h3>



返回关联图　[图 04 Attention / MHCConnect / FFN / MHCPre / FFN / MHCConnect](#mg-block)




<a name="mg-block"></a>

**图 04　LayerStack · mHC 双分支与层号选择**

Block 0–1、38–39 使用 DenseMLP，Block 2–37 使用 MultiHeadMoE。

上层　[PreviewTransformer · 从分发到输出投影 / LayerStack](#mg-transformer)

下层与关联图　[Attention / MHCPre · 展开 → MHCPre · Stream 系数与分支输入](#mg-mhc) · [PackedAttention · 展开 → PackedAttention · 可变长度、Sink 与逐头门控](#mg-attn) · [MultiHeadMoE · 展开 → MultiHeadMoE · 12 个路由头与两条共享路径](#mg-moe)

正文与表格　[Attention / MHCConnect → 2.2　mHC · 4 路残差与两次分支连接](#mhc) · [FFN / MHCPre → 2.2　mHC · 4 路残差与两次分支连接](#mhc) · [FFN / MHCConnect → 2.2　mHC · 4 路残差与两次分支连接](#mhc) · [DenseMLP → 2.1　PreviewTransformer · 40 层的分工](#layers)

[![图 04　LayerStack · mHC 双分支与层号选择](../assets/graphs/mg-block.svg)](../assets/graphs/mg-block.svg)

每层各有一次 Attention 和一次 FFN。中间 36 层执行 MultiHeadMoE，外侧 4 层改走 DenseMLP。两条 FFN 路径互斥。每个 mHC 分支都从自身输入计算混合系数。

[Mermaid 源码](../assets/graphs/mg-block.mmd)




<a name="mg-mhc"></a>

**图 05　MHCPre · Stream 系数与分支输入**

4 路输入合成 1 路分支输入，连接时仍保留 4 路状态。

上层　[LayerStack · mHC 双分支与层号选择 / Attention / MHCPre](#mg-block)

正文与表格　[MatMul → 1.2.4　Attention 与 mHC 投影](#projection)

[![图 05　MHCPre · Stream 系数与分支输入](../assets/graphs/mg-mhc.svg)](../assets/graphs/mg-mhc.svg)

这里展开 Attention 前的调用。FFN 前使用 MidStreams 和独立的投影参数，输出名称变为 FFNInput、FFNMix。图中的 AttentionMix 表示两组系数的逻辑总宽度。

[Mermaid 源码](../assets/graphs/mg-mhc.mmd)


<p>Reshape 将每行 12288 维拆成 4×3072。MHCPre 对残差做归一化，用独立投影生成 24 个系数输入，分成 Pre 4、Post 4、Residual 16。Pre 经 Sigmoid 后沿 Stream 轴加权求和，Attention 和 FFN 实际只处理 3072 维。图中 AttentionMix、FFNMix 是 Post 和 Residual 的合计宽度。</p>


<p>MHCConnect 对 4×4 残差混合矩阵执行 20 轮 Sinkhorn 归一化，再把分支输出按 Post 系数分发到 4 路。FFN 使用更新后的 MidStreams 重新计算系数。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/modeling_magi2.py#L499-L578">mHC 调用顺序 · 499-578</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/layers/native/mhc.py#L60-L163">系数与混合 · 60-163</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/modeling_magi2.py#L619-L635">Dense 与 MoE 选择 · 619-635</a></div>


<a name="visibility"></a>

<h3>2.3　PackedAttention · 三模态可见范围</h3>






<a name="mg-attn"></a>

**图 06　PackedAttention · 可变长度、Sink 与逐头门控**

24 个 Query Head 和 24 个 KV Head，每头 128 维。

上层　[LayerStack · mHC 双分支与层号选择 / PackedAttention](#mg-block)

正文与表格　[QKVLinear → 1.2.4　Attention 与 mHC 投影](#projection) · [Packed CFG / VarlenAttention → 2.3.1　FA Mask · PackedAttention · VarlenAttention](#mask) · [OutputLinear → 1.2.4　Attention 与 mHC 投影](#projection)

[![图 06　PackedAttention · 可变长度、Sink 与逐头门控](../assets/graphs/mg-attn.svg)](../assets/graphs/mg-attn.svg)

Q 和 K 分别归一化，恢复样本顺序后应用 RoPE。CuSeqLens 隔离各样本，SinkLogits 只参与 Softmax 分母。输出按模态重排后与逐头 Gate 相乘。

[Mermaid 源码](../assets/graphs/mg-attn.mmd)


<p>每头宽 128。PositionIDs 包含三维坐标、尺寸与参考尺度，9 列经 16 个频带生成 96 维 sin/cos 表。Q、K 按头做 RMSNorm，RoPE 只旋转前 96 维，剩余 32 维直通，V 保留投影值。</p>


<div>Contextᵢ = Σⱼ exp(qᵢkⱼ/√128) vⱼ ÷ (exp(sink) + Σⱼ exp(qᵢkⱼ/√128))</div>
<p>每头一个可学习的 SinkLogit，等价于额外的零值位置。它不保存历史 K/V。GateLinear 从归一化输入生成每头一个标量，Sigmoid 后按头缩放 Context，再投影回 3072。</p>




<a name="mask"></a>

<h4>2.3.1　FA Mask · PackedAttention · VarlenAttention</h4>



返回关联图　[图 06 Packed CFG / VarlenAttention](#mg-attn)




<a href="#mg-attn">↑ 返回架构图</a>

<details><summary>Packed CFG</summary>
<p><b>RotatedQ</b> <code>[29364,24,128]</code>　<b>RotatedK / OrderedV</b> <code>[29364,24,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　VideoLatent CFG+ → AudioLatent CFG+ → TextFeatures CFG+ → VideoLatent CFG− → AudioLatent CFG− → TextFeatures CFG−</p>


<p>CuSeqLens = [0,14714,29364]，示例边界为 [0,29,56]。两个样本各自归一化。SinkLogits 只参与分母。</p>


<a href="../assets/masks/mg-attn-mask-1.svg"><img src="../assets/masks/mg-attn-mask-1.svg" alt="PackedAttention · VarlenAttention · Packed CFG · 示例 56 × 56"></a>
</details>



<details><summary>CFG+ · 分卡</summary>
<p><b>RotatedQ</b> <code>[14714,24,128]</code>　<b>RotatedK / OrderedV</b> <code>[14714,24,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　VideoLatent CFG+ → AudioLatent CFG+ → TextFeatures CFG+</p>


<p>正分支按 Video、Audio、Text 排列，有效长度分别为 14336、250、128。</p>


<a href="../assets/masks/mg-attn-mask-2.svg"><img src="../assets/masks/mg-attn-mask-2.svg" alt="PackedAttention · VarlenAttention · CFG+ · 分卡 · 示例 29 × 29"></a>
</details>



<details><summary>CFG− · 分卡</summary>
<p><b>RotatedQ</b> <code>[14650,24,128]</code>　<b>RotatedK / OrderedV</b> <code>[14650,24,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　VideoLatent CFG− → AudioLatent CFG− → TextFeatures CFG−</p>


<p>负分支只保留 64 个有效文本位置，移除 Padding。</p>


<a href="../assets/masks/mg-attn-mask-3.svg"><img src="../assets/masks/mg-attn-mask-3.svg" alt="PackedAttention · VarlenAttention · CFG− · 分卡 · 示例 27 × 27"></a>
</details>



<details><summary>I2VA · CFG+</summary>
<p><b>RotatedQ</b> <code>[S₊,24,128]</code>　<b>RotatedK / OrderedV</b> <code>[S₊,24,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　VideoLatent CFG+ → AudioLatent CFG+ → TextFeatures CFG+ → FigureToken → Reference Image</p>


<p>在正分支文本末尾依次拼接 FigureToken 和 Reference Image 网格，S₊ = 14714 + R。首步至末步共用该规则。</p>


<a href="../assets/masks/mg-attn-mask-4.svg"><img src="../assets/masks/mg-attn-mask-4.svg" alt="PackedAttention · VarlenAttention · I2VA · CFG+ · 示例 35 × 35"></a>
</details>




<p>纵轴为 Query，横轴为 Key。蓝格可见，灰格不可见，数字为组内 Token 编号。每格代表一对示例 Token。Shape 按实际序列标注，图中序列按组压缩。长图可横向滚动，点击查看原图。</p>


<p>正、负分支按 Video、Audio、Text 顺序打包。每条分支的 14336 个视频位置缩为 20 格，深线区分 4 个示例 Latent Frame。250 个音频位置缩为 5 格，128、64 个文本位置分别缩为 4、2 格。切换 CFG 布局或输入条件查看差异。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/modeling_magi2.py#L140-L204">投影与门控 · 140-204</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/preview_data_proxy.py#L285-L309">模态顺序</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/layers/native/attention_ops.py#L62-L98">分段与 Sink · 62-98</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/attention.py#L77-L106">Ulysses · 77-106</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/common_layers.py#L270-L283">位置频带 · 270-283</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/layers/native/rope.py#L20-L39">部分旋转 · 20-39</a></div>


<a name="routing"></a>

<h3>2.4　MultiHeadMoE · 每个 Token 的 72 次路由分配</h3>



返回关联图　[图 08 TopK](#mg-router)




<a name="mg-moe"></a>

**图 07　MultiHeadMoE · 12 个路由头与两条共享路径**

每个路由头的输入为 256 维，两个共享分支的输入均为 3072 维。

上层　[LayerStack · mHC 双分支与层号选择 / MultiHeadMoE](#mg-block)

下层与关联图　[HeadRouter · 展开 → HeadRouter · 选择分数与实际混合系数](#mg-router)

正文与表格　[SharedFC1 → 1.2.5　MultiHeadMoE · 专家权重布局](#experts) · [ModalityFC1 → 1.2.5　MultiHeadMoE · 专家权重布局](#experts) · [MergeLinear → 1.2.5　MultiHeadMoE · 专家权重布局](#experts)

[![图 07　MultiHeadMoE · 12 个路由头与两条共享路径](../assets/graphs/mg-moe.svg)](../assets/graphs/mg-moe.svg)

每个 Token 的 12 个头各选 6 个专家。全局和模态专属 Shared Expert 直接读取完整的 3072 维特征，不参与 Top-K。

[Mermaid 源码](../assets/graphs/mg-moe.mmd)


<p>SplitLinear 把 3072 维投影拆为 12×256。各头独立 Top-K = 6，得到 12×6=72 个头内分配。路由分支合并后经过 MergeLinear，与两路 Shared Expert 输出相加。每层共 3072 个 Routed Experts。共享分支的输入宽 3072，不能将所有激活分支按相同参数量计算。</p>




<a name="mg-router"></a>

**图 08　HeadRouter · 选择分数与实际混合系数**

每头 256 个 Routed Experts，Top-K = 6。这里只展开路由分支。

上层　[MultiHeadMoE · 12 个路由头与两条共享路径 / HeadRouter](#mg-moe)

正文与表格　[Einsum → 1.2.5　MultiHeadMoE · 专家权重布局](#experts) · [TopK → 2.4　MultiHeadMoE · 每个 Token 的 72 次路由分配](#routing) · [GateLinear → 1.2.5　MultiHeadMoE · 专家权重布局](#experts) · [UpLinear → 1.2.5　MultiHeadMoE · 专家权重布局](#experts) · [DownLinear → 1.2.5　MultiHeadMoE · 专家权重布局](#experts)

[![图 08　HeadRouter · 选择分数与实际混合系数](../assets/graphs/mg-router.svg)](../assets/graphs/mg-router.svg)

m 表示某个专家收到的 Token 数，所有 m 的总和为 72S。Bias 只决定入选集合。加权求和恢复头内的原始 Token 顺序。

[Mermaid 源码](../assets/graphs/mg-router.mmd)


<p>Router 在 FP32 计算 Sigmoid 分数。默认用 expert_bias_ema 修正选择顺序。Gather 从未加偏置的分数取入选值，按头做 L1 归一化后乘 4.9。SwiGLU7 将 Gate 上限设为 7，Up 截至 [−7,7]，输出 g·sigmoid(1.702g)·(u+1)。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/layers/native/mh_moe.py#L23-L59">SwiGLU7 与选择 · 23-59</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/layers/native/mh_moe.py#L252-L305">头内路由与 EP · 252-305</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/modeling_magi2.py#L310-L342">合并 · 310-342</a></div>

<a name="variants"></a>

## 3. 条件路径与媒体还原

<a name="conditioning"></a>

<h3>3.1　T2VA · 正负文本</h3>



返回关联图　[图 01 正文本 / Qwen35 / 负文本 / Qwen35](#mg-series)


<p>Qwen3.5 对 Prompt 与 Negative Prompt 独立编码，默认最多 7000 个 Token，skip_layer=2 读取 hidden_states[-3]。图中 PromptIDs 与 NegativeIDs 是 Tokenizer 输出。正负文本只在采样前编码一次，进入各轮联合 Attention 后的隐状态仍随样本变化。</p>




<a name="reference"></a>

<h3>3.2　I2VA · FigureToken 与图像位置</h3>



返回关联图　[图 01 ReferenceEncoder / FigurePool](#mg-series)


<p>输入图像按长边匹配画布，保留实际编码网格 hr×wr。Wan2.2 使用确定性编码，ImageCondition [1,1,48,1,hr,wr] 的第二轴是图像数。FigurePool 从正文本中对 &lt;Figure 1&gt; 对应位置求均值。默认 use_ref_for_uncond=True，两条 CFG 分支都保留参考条件。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/conditioning.py#L217-L312">文本编码和标记池化 · 217-312</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/pipeline_magi2.py#L824-L887">图像入口 · 824-887</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/sampler_magi2.py#L381-L403">图像 CFG · 381-403</a></div>


<a name="decoders"></a>

<h3>3.3　TurboVAE 与 Stable Audio</h3>



返回关联图　[图 01 TurboVAE / AudioDecoder](#mg-series)


<p>125 个 Video Frame 是输出契约。代码按内部 25 Hz 时间网格取 250 个位置，再计算 floor((250−1)/8)+1=32 个 Latent Frame。没有先生成 250 张 RGB 再抽帧。TurboVAE 将 32 个 Latent Frame 解为 1+31×4=125 个 Video Frame，空间放大 16 倍，通道 48→3。</p>


<p>TurboVAE 配置的 decoder_causal=false，通道表为 [64,128,256,512]，Patch=2。分块时在时间轴处理补齐、重叠和裁剪。音频路径把 [1,250,64] 转置为 [1,64,250]，只运行 Stable Audio 解码端，Wav=250×2048=512000，按 441/512 重采样至 A=441000。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/turbo_vae.py#L488-L575">时间分块与拼接 · 488-575</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/audio_decoder.py#L115-L184">音频解码 · 115-184</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/pipeline_magi2.py#L889-L916">像素和采样率 · 889-916</a></div>

<a name="optimization"></a>

## 4. 推理优化与成本

<a name="parallel"></a>

<h3>4.1　SP、EP 与分阶段驻留</h3>



返回关联图　[图 03 Dispatch](#mg-transformer)


<p>Omni 的 NPU 配方使用 BF16、TP1、Ulysses SP4、Eager。以同卡打包的 29364 行为例，均分后每卡 7341 行。Q/K/V 从 [7341,24,128] 交换为 [29364,6,128]，Attention 后反向交换。实际切分按 split_sizes，SinkLogits 同步按头切分。</p>


<p>EP 另按 MoE Head 分发，每卡获取对应头的全序列，结果反向交换。不能仅由 SP4 推断 EP 组。辅助模型可分阶段移入设备。以四卡平均分摊 Preview 数据仅作理想下界，每卡约 53.11 GiB，未计复制权重和运行时张量。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/pipeline_magi2.py#L249-L369">并行约束 · 249-369</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/attention.py#L77-L106">序列与头交换 · 77-106</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/recipes/SandAI/MAGI-2-preview-NPU.md#L18-L27">NPU 配方 · 18-27</a></div>


<a name="npu-ops"></a>

<h3>4.2　Ascend · Attention 与专家算子</h3>




<p>NPU 的 VarlenAttention 将 SinkLogits 按头做 logsumexp，转换为 BF16 后传入 npu_fused_infer_attention_score_v2 的 learnable_sink。路由分支使用 npu_moe_init_routing_v2 分组，Gate、Up、Down 分别调用 npu_grouped_matmul，激活后由 npu_moe_token_unpermute 合并结果。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/layers/npu/attention_ops.py#L15-L69">融合 Attention · 15-69</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/layers/npu/mh_moe.py#L18-L97">专家分发与分组矩阵乘 · 18-97</a></div>


<a name="cost"></a>

<h3>4.3　单分支单层 FLOP 与激活量</h3>




<div><table>
<tr><th>计算项</th><th>公式，FMA=2</th><th>272p</th><th>540p</th></tr>
<tr><td>视频位置</td><td>32×h×w</td><td>14336</td><td>57344</td></tr>
<tr><td>正分支长度 L</td><td>V+250+128</td><td>14714</td><td>57722</td></tr>
<tr><td>QK 与 AV</td><td>4L²×3072</td><td>2.66 TFLOP</td><td>40.94 TFLOP</td></tr>
<tr><td>QKV 与输出投影</td><td>8L×3072²</td><td>1.11 TFLOP</td><td>4.36 TFLOP</td></tr>
<tr><td>路由三矩阵</td><td>6L×72×256×1280</td><td>2.08 TFLOP</td><td>8.17 TFLOP</td></tr>
<tr><td>单份 BF16 Streams</td><td>2L×12288 字节</td><td>344.86 MiB</td><td>1352.86 MiB</td></tr>
</table></div>
<p>上表只计一条正分支的一层，排除 Softmax、共享路径、mHC、通信和解码。双分支 Attention 长度平方项为 S₊²+S₋²。单个专家的三矩阵按每次从显存读取一份 BF16 权重估算，m 个输入对应的算术强度上界约为 m FLOP/B，实际还要搬运激活。</p>

<a name="performance"></a>

## 5. 验证与性能边界

<a name="checks"></a>

<h3>5.1　输入边界与证据范围</h3>




<p>源码推演。两个预设的空间网格分别为 16×28、32×56，视频位置数相差 4 倍，输出均为 10 秒。若传入第二张图或改为 5 秒，超出 Preview 输入契约。已核对 4 组权重文件头。本报告没有采集时延、峰值显存或输出质量数据。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/recipes/SandAI/MAGI-2-preview-NPU.md#L145-L166">上游验证范围 · 145-166</a></div>

<a name="refs"></a>

## 6. 参考资料

<p><a href="https://huggingface.co/sand-ai/MAGI-2-preview">官方模型与配置</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/recipes/SandAI/MAGI-2-preview-NPU.md">Omni 部署说明</a> · <a href="https://github.com/vllm-project/vllm-omni/tree/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/magi2/">Omni 模型源码 · 77b52a7fd8</a></p>
