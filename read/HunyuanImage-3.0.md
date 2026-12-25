[← 全部报告](README.md)

# HunyuanImage 3.0

HunyuanImage 3.0 采用统一的 MoE Backbone，AR 生成文本，DiT 生成图像。前缀匹配时，DiT 可复用 AR 的 KV Cache。Instruct-Distil 推荐使用 8 步去噪。

| 核心规格 | 配置 | 说明 |
| --- | --- | --- |
| [参数量](#weight-summary) | **83.04B** | Instruct-Distil 完整检查点 |
| [Backbone](#block) | **32 Layers** | Hidden Size 4096 |
| [MoE · 每层](#expert-routing) | **Top-K = 8** | 64 Routed Experts · 1 Shared Expert |
| [Attention](#core-attn) | **GQA** | 32 Q Heads / 8 KV Heads |

## 目录

- [0. 模型介绍与系列规格](#spec)
- [1. 整体架构与张量流](#path)
  - [1.1　模型整体架构](#architecture)
  - [1.2　模型参数与分模块权重分析](#core-weights)
    - [1.2.1　系列模型参数量与权重大小](#weight-summary)
    - [1.2.2　权重布局与逐层明细](#weights)
    - [1.2.3　版本差异与 AR、DiT 权重关系](#sharing)
    - [1.2.4　Embedding 与 LMHead](#core-text)
    - [1.2.5　HunYuanAttention · GQA 投影](#core-attn)
    - [1.2.6　SparseMoE · 路由、Routed Experts 与 Shared Expert](#core-moe)
    - [1.2.7　MXFP8 分组与 scale](#projection-weights)
    - [1.2.8　UNetDown、UNetUp 与时间条件](#core-image)
    - [1.2.9　ImageCondition · SigLIP2 投影](#vision-weights)
    - [1.2.10　VAE 编码与解码卷积权重](#core-vae)
    - [1.2.11　AutoencoderKLConv3D · 通道与压缩率](#vae-config)
  - [1.3　符号与数值对照 · 1024² 单图](#shape-example)
    - [1.3.1　实例规格与符号](#symbols)
    - [1.3.2　端到端张量布局](#tensor-layout)
    - [1.3.3　MoE 参数与逻辑容量](#expert-size)
  - [1.4　AR · 文本 Prefill 与逐 token 解码](#ar-stage)
    - [1.4.1　CausalLayer · Causal Attention 与专家路由](#ar-layer)
    - [1.4.2　FA Mask · AR · CausalAttention](#mask-ar)
  - [1.5　AR → DiT · 请求重建与 KV 交接](#stages)
    - [1.5.1　ar2diffusion · 交接字段与用途](#bridge-fields)
    - [1.5.2　ARCache → PrefixCache · 可复用区间与首步长度](#kv-handoff)
  - [1.6　DiT · 蒸馏版 8 步文生图](#distilled-sampling)
    - [1.6.1　首步、后续步与末步输出](#step-flow)
  - [1.7　Reference Image 条件与 VAE 解码](#hy-vision)
- [2. 关键模块](#modules)
  - [2.1　共享 Transformer 与稀疏专家](#block)
    - [2.1.1　图像 Attention · 4 个查询头共享一组 K/V](#image-gqa)
    - [2.1.2　专家路由 · 64 Routed Experts，Top-K = 8，1 Shared Expert](#expert-routing)
  - [2.2　FA Mask · AR 与 DiT 的可见范围](#mask)
    - [2.2.1　FA Mask · DiT · Attention](#mask-dit)
    - [2.2.2　二维位置编码与按头归一化](#image-position)
- [3. 版本差异与引导机制](#variants)
  - [3.1　标准 CFG 与蒸馏引导](#hy-guidance)
- [4. 推理优化](#optimization)
  - [4.1　蒸馏版计算量与算术强度](#cost)
  - [4.2　四卡并行和解码](#parallel)
    - [4.2.1　SP4 下的 VAE 峰值显存](#vae-peak)
  - [4.3　低精度、融合和 Paged KV Cache](#opts)
  - [4.4　Cache-DiT · 8 次更新与 6 次完整前向](#cache)
- [5. 性能数据 · Instruct-Distil](#performance)
  - [5.1　优化梯度 · 端到端节省 647.18 ms](#perf)
  - [5.2　五场景 Cache-DiT 对照](#cases)
    - [5.2.1　复核口径](#cache-method)
- [6. 参考资料](#refs)

<a name="spec"></a>

## 0. 模型介绍与系列规格

<p>混元图像 3.0 以统一的 Transformer 表达文本和连续图像。文本分支逐 token 预测，图像分支在 Latent 上预测更新方向。下表按任务选版本，后文用相同分辨率核算输入长度。</p>

<div><table>
<tr><th>版本</th><th>主要用途</th><th>输入 → 输出</th><th>证据</th></tr>
<tr><td>Base</td><td>基础文生图</td><td>文本提示 → RGB 图像</td><td>本地配置与 32 个权重分片</td></tr>
<tr><td>Instruct</td><td>指令推理、改写、编辑与多图融合</td><td>指令，可带 Reference Image → 生成或编辑图像</td><td>腾讯配置、权重索引与文件清单</td></tr>
<tr><td>Instruct-Distil</td><td>少步指令生成</td><td>指令、可选 Reference Image、引导与时间条件 → RGB 图像</td><td>本地原始和 MXFP8 权重，四卡文生图实测</td></tr></table></div>
<p>官方的 80B 总量与 13B 激活量是模型规模的近似口径。下文分别给出文件内的存储元素、单位置激活的专家矩阵与整套权重的磁盘字节数。</p>

<a name="path"></a>

## 1. 整体架构与张量流

<a name="architecture"></a>

<h3>1.1　模型整体架构</h3>






<a name="hy-series"></a>

**图 01　HunyuanImage 3.0 · 版本选择和最终解码**

可选 ARStage 生成文本和画幅线索。PreparePrefix 组织尚需查询的 PrefixStates 与逐层 PrefixCache。标准 CFG 和蒸馏单路预测二选一，末步后解码。

下层与关联图　[ARStage · 展开 → ARStage · Prefill 与逐 token Decode](#hy-ar) · [PreparePrefix · 展开 → PreparePrefix · 文本重建与逐层 KV 注入](#hy-bridge) · [DistilledForward · 展开 → DistilledForward · 单次蒸馏预测](#hy-overview)

正文与表格　[BaseForward → 3.1　标准 CFG 与蒸馏引导](#hy-guidance) · [StandardCFG → 3.1　标准 CFG 与蒸馏引导](#hy-guidance) · [EulerStep → 1.6.1　首步、后续步与末步输出](#step-flow) · [VAEDecoder → 1.7　Reference Image 条件与 VAE 解码](#hy-vision) · [Rescale → 1.7　Reference Image 条件与 VAE 解码](#hy-vision) · [Squeeze → 1.7　Reference Image 条件与 VAE 解码](#hy-vision) · [KVTransfer → 1.5.2　ARCache → PrefixCache · 可复用区间与首步长度](#kv-handoff)

[![图 01　HunyuanImage 3.0 · 版本选择和最终解码](../assets/graphs/hy-series.svg)](../assets/graphs/hy-series.svg)

示例 B = 1，目标为 1024²。PromptText 表示每个样本一条字符串。直接文生图跳过 ARStage，带 Reference Image 的请求另传 ReferenceRGB。PrefixStates 只含本轮需计算的 Pq 行，PrefixCache 表示每层已命中的 Pkv 行。P 包含模板和可选的参考条件。标准 CFG 以引导强度大于 1 为例，关闭时直接使用条件预测。

[Mermaid 源码](../assets/graphs/hy-series.mmd)

<p>以单图、patch = 1 和空间压缩 16 倍核算。每张图有 64 × 64 = 4096 个图像位置。以 P 表示各分支自己的前缀长度，B 表示请求批量。下表首步按 KV Cache 未命中计算，Shape 为单个逻辑分支，部署时可能合批或分卡。</p>

<div><table>
<tr><th>版本</th><th>首步输入</th><th>后续步输入</th><th>视觉输出</th></tr>
<tr><td>Base</td><td>[B,P+4097,4096]</td><td>[B,4097,4096]</td><td>选取 4096 个图像位置</td></tr>
<tr><td>Instruct</td><td>[B,P+4097,4096]</td><td>[B,4097,4096]</td><td>Reference Image 和生成的指令文本计入 P</td></tr>
<tr><td>Instruct-Distil</td><td>[B,P+4099,4096]</td><td>[B,4099,4096]</td><td>去掉 t、guidance 和 r 三行</td></tr>
<tr><td>UNetUp → VAEDecoder</td><td>[B,4096,4096]</td><td>预测 [B,32,64,64]</td><td>VAE 解码得 [B,3,1024,1024]</td></tr></table></div>


<a name="core-weights"></a>

<h3>1.2　模型参数与分模块权重分析</h3>






<a name="weight-summary"></a>

<h4>1.2.1　系列模型参数量与权重大小</h4>




<div><table>
<tr><th>模型 / 模块</th><th>参数量</th><th>原始文件（精度 / 分片数 / 张量数 / 权重大小）</th><th>量化文件（精度 / 分片数 / 张量数 / 权重大小）</th></tr>
<tr><td>Base</td><td>83.01B</td><td>BF16 + FP32 / 32 / 5161 / 156.97 GiB</td><td>—</td></tr>
<tr><td>Instruct</td><td>约 83.01B（配置推算）</td><td>未核验 / 32 / 5161 / 156.97 GiB</td><td>—</td></tr>
<tr><td>Instruct-Distil</td><td>83.04B</td><td>BF16 + FP32 / 32 / 5169 / 157.03 GiB</td><td>MXFP8 / 21 / 9425 / 82.63 GiB</td></tr>
</table></div>
<p>各版本按完整检查点统计，包含视觉编码器和 VAE。Instruct 的分片数、张量数和文件大小来自远端清单与索引，参数量按配置推算，未纳入逐张量查询。</p>




<a name="weights"></a>

<h4>1.2.2　权重布局与逐层明细</h4>



[在线查询完整权重](https://jiangmengyu18.github.io/InfraInsight/reports/HunyuanImage-3.0.html#weights)





<a name="sharing"></a>

<h4>1.2.3　版本差异与 AR、DiT 权重关系</h4>




<p>Base 和 Instruct-Distil 的原始检查点中，Backbone 同名矩阵规格一致，权重值各自独立。Instruct 的 Backbone 规格按配置推导。Instruct-Distil 另有<a href="#core-image">目标时间与引导强度投影</a>，含偏置共增加 35,667,968 个参数。</p>


<p>两阶段使用相同的 32 层 Backbone 规格。共享适配器可绑定 Embedding、Backbone 归一化、Attention、路由及专家矩阵，LMHead 和图像专用投影留在各自阶段。实际共享要求运行时完成绑定，分卡部署不能据此扣除一份显存。逐层 KV 属于请求状态，与共享参数分开管理。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/distributed/weight_sharing/adapters/hunyuan_image3.py#L1-L96">共享参数白名单</a></div>


<a name="core-text"></a>

<h4>1.2.4　Embedding 与 LMHead</h4>



返回关联图　[图 02 Embedding / LMHead](#hy-ar) · [图 04 Embedding](#hy-bridge)

<p>以下各表对照 Instruct-Distil 原始与 MXFP8 检查点。文件列依次为物理 Shape、类型和单张量大小，相同规格合并显示。星号匹配层号或专家号，数量按整个检查点统计。线性层按 [输出维,输入维] 排列。</p>



<div><table><thead><tr><th>图中算子</th><th>检查点权重名</th><th>逻辑 Shape</th><th>原始文件</th><th>量化文件</th><th>数量</th></tr></thead><tbody>
<tr><td><a href="#hy-ar">Embedding</a></td><td><code>model.wte.weight</code></td><td>[133120,4096]</td><td colspan="2">[133120,4096] · BF16 · 1,040 MiB</td><td>1</td></tr>
<tr><td><a href="#hy-ar">LMHead</a></td><td><code>lm_head.weight</code></td><td>[133120,4096]</td><td colspan="2">[133120,4096] · BF16 · 1,040 MiB</td><td>1</td></tr>
</tbody></table></div>




<a name="core-attn"></a>

<h4>1.2.5　HunYuanAttention · GQA 投影</h4>



返回关联图　[图 03 QKVLinear](#hy-ar-layer) · [图 07 QKVLinear](#hy-attn)


<p>QKVLinear 的 6144 行由 Q 的 4096 行、K 和 V 各 1024 行组成。下表为分卡前的全局权重。</p>


<div><table><thead><tr><th>图中算子</th><th>检查点权重名</th><th>逻辑 Shape</th><th>原始文件</th><th>量化文件</th><th>数量</th></tr></thead><tbody>
<tr><td><a href="#hy-attn">QKVLinear</a></td><td><code>model.layers.*.self_attn.qkv_proj.weight</code></td><td>[6144,4096]</td><td>[6144,4096] · BF16 · 48 MiB</td><td>[6144,4096] · F8_E4M3 · 24 MiB</td><td>32</td></tr>
<tr><td><a href="#hy-attn">RMSNorm</a></td><td><code>model.layers.*.self_attn.query_layernorm.weight</code></td><td>[128]</td><td colspan="2">[128] · BF16 · 256 B</td><td>32</td></tr>
<tr><td><a href="#hy-attn">RMSNorm</a></td><td><code>model.layers.*.self_attn.key_layernorm.weight</code></td><td>[128]</td><td colspan="2">[128] · BF16 · 256 B</td><td>32</td></tr>
<tr><td><a href="#hy-attn">OutputLinear</a></td><td><code>model.layers.*.self_attn.o_proj.weight</code></td><td>[4096,4096]</td><td>[4096,4096] · BF16 · 32 MiB</td><td>[4096,4096] · F8_E4M3 · 16 MiB</td><td>32</td></tr>
</tbody></table></div>




<a name="core-moe"></a>

<h4>1.2.6　SparseMoE · 路由、Routed Experts 与 Shared Expert</h4>



返回关联图　[图 08 GateUpLinear / SharedGateUpLinear](#hy-moe)


<p>每层有 64 个 Routed Experts，Top-K = 8。另有 1 个 Shared Expert 处理所有 Token，不计入 Top-K。GateUpLinear 合并门控和上投影，沿输出轴各占 3072 行。</p>


<div><table><thead><tr><th>图中算子</th><th>检查点权重名</th><th>逻辑 Shape</th><th>原始文件</th><th>量化文件</th><th>数量</th></tr></thead><tbody>
<tr><td><a href="#hy-moe">RouterLinear</a></td><td><code>model.layers.*.mlp.gate.wg.weight</code></td><td>[64,4096]</td><td>[64,4096] · BF16 · 512 KiB</td><td>[64,4096] · F8_E4M3 · 256 KiB</td><td>32</td></tr>
<tr><td><a href="#hy-moe">GateUpLinear</a></td><td><code>model.layers.*.mlp.experts.*.gate_and_up_proj.weight</code></td><td>[6144,4096]</td><td>[6144,4096] · BF16 · 48 MiB</td><td>[6144,4096] · F8_E4M3 · 24 MiB</td><td>2048</td></tr>
<tr><td><a href="#hy-moe">DownLinear</a></td><td><code>model.layers.*.mlp.experts.*.down_proj.weight</code></td><td>[4096,3072]</td><td>[4096,3072] · BF16 · 24 MiB</td><td>[4096,3072] · F8_E4M3 · 12 MiB</td><td>2048</td></tr>
<tr><td><a href="#hy-moe">SharedGateUpLinear</a></td><td><code>model.layers.*.mlp.shared_mlp.gate_and_up_proj.weight</code></td><td>[6144,4096]</td><td>[6144,4096] · BF16 · 48 MiB</td><td>[6144,4096] · F8_E4M3 · 24 MiB</td><td>32</td></tr>
<tr><td><a href="#hy-moe">SharedDownLinear</a></td><td><code>model.layers.*.mlp.shared_mlp.down_proj.weight</code></td><td>[4096,3072]</td><td>[4096,3072] · BF16 · 24 MiB</td><td>[4096,3072] · F8_E4M3 · 12 MiB</td><td>32</td></tr>
</tbody></table></div>




<a name="projection-weights"></a>

<h4>1.2.7　MXFP8 分组与 scale</h4>




<p>F8_E4M3 矩阵沿输入维每 32 个元素配一个 U8 scale。每个专家的 GateUpLinear 与 DownLinear 分别使用 [6144,128] 和 [4096,96] 的 scale，大小为 768 KiB 和 384 KiB。单个专家的矩阵从 72 MiB 降至 36 MiB，另计 1.125 MiB 的 scale。</p>




<a name="core-image"></a>

<h4>1.2.8　UNetDown、UNetUp 与时间条件</h4>




<p>各版本均用 timestep_emb 编码当前时间 t。蒸馏版另用 timestep_r_emb 编码目标时间 r、guidance_emb 编码引导强度 g。三组 MLP 的层宽一致。</p>


<div><table><thead><tr><th>图中算子</th><th>检查点权重名</th><th>逻辑 Shape</th><th>原始文件</th><th>量化文件</th><th>数量</th></tr></thead><tbody>
<tr><td><a href="#hy-overview">UNetDown</a></td><td><code>patch_embed.model.*.weight</code></td><td>[1024,32,3,3]</td><td colspan="2">[1024,32,3,3] · BF16 · 576 KiB</td><td>1</td></tr>
<tr><td><a href="#hy-overview">UNetUp</a></td><td><code>final_layer.model.*.*.weight</code></td><td>[32,1024,3,3]</td><td colspan="2">[32,1024,3,3] · BF16 · 576 KiB</td><td>1</td></tr>
<tr><td><a href="#hy-overview">TimestepEmbedder</a></td><td><code>timestep_emb.mlp.*.weight</code></td><td>[4096,256]</td><td colspan="2">[4096,256] · BF16 · 2 MiB</td><td>1</td></tr>
<tr><td><a href="#hy-overview">TimestepEmbedder</a></td><td><code>timestep_emb.mlp.*.weight</code></td><td>[4096,4096]</td><td colspan="2">[4096,4096] · BF16 · 32 MiB</td><td>1</td></tr>
<tr><td><a href="#hy-overview">TimestepEmbedder</a></td><td><code>timestep_r_emb.mlp.*.weight</code></td><td>[4096,256]</td><td colspan="2">[4096,256] · BF16 · 2 MiB</td><td>1</td></tr>
<tr><td><a href="#hy-overview">TimestepEmbedder</a></td><td><code>timestep_r_emb.mlp.*.weight</code></td><td>[4096,4096]</td><td colspan="2">[4096,4096] · BF16 · 32 MiB</td><td>1</td></tr>
<tr><td><a href="#hy-overview">GuidanceEmbedder</a></td><td><code>guidance_emb.mlp.*.weight</code></td><td>[4096,256]</td><td colspan="2">[4096,256] · BF16 · 2 MiB</td><td>1</td></tr>
<tr><td><a href="#hy-overview">GuidanceEmbedder</a></td><td><code>guidance_emb.mlp.*.weight</code></td><td>[4096,4096]</td><td colspan="2">[4096,4096] · BF16 · 32 MiB</td><td>1</td></tr>
</tbody></table></div>




<a name="vision-weights"></a>

<h4>1.2.9　ImageCondition · SigLIP2 投影</h4>




<p>Reference Image 语义分支使用 27 层 SigLIP2，隐藏宽度 1152，MLP 中间维 4304。</p>



<div><table><thead><tr><th>图中算子</th><th>检查点权重名</th><th>逻辑 Shape</th><th>原始文件</th><th>量化文件</th><th>数量</th></tr></thead><tbody>
<tr><td><a href="#hy-bridge">ImageCondition</a></td><td><code>vision_model.embeddings.patch_embedding.weight</code></td><td>[1152,768]</td><td colspan="2">[1152,768] · BF16 · 1.6875 MiB</td><td>1</td></tr>
<tr><td><a href="#hy-bridge">ImageCondition</a></td><td><code>vision_model.encoder.layers.*.self_attn.q_proj.weight</code></td><td>[1152,1152]</td><td colspan="2">[1152,1152] · BF16 · 2.53125 MiB</td><td>27</td></tr>
</tbody></table></div>



<a name="core-vae"></a>

<h4>1.2.10　VAE 编码与解码卷积权重</h4>





<div><table><thead><tr><th>图中算子</th><th>检查点权重名</th><th>逻辑 Shape</th><th>原始文件</th><th>量化文件</th><th>数量</th></tr></thead><tbody>
<tr><td><a href="#hy-bridge">ImageCondition</a></td><td><code>vae.encoder.conv_in.weight</code></td><td>[128,3,3,3,3]</td><td>[128,3,3,3,3] · F32 · 40.5 KiB</td><td>[128,3,3,3,3] · BF16 · 20.25 KiB</td><td>1</td></tr>
<tr><td><a href="#hy-bridge">ImageCondition</a></td><td><code>vae.encoder.conv_out.weight</code></td><td>[64,1024,3,3,3]</td><td>[64,1024,3,3,3] · F32 · 6.75 MiB</td><td>[64,1024,3,3,3] · BF16 · 3.375 MiB</td><td>1</td></tr>
<tr><td><a href="#hy-series">VAEDecoder</a></td><td><code>vae.decoder.conv_in.weight</code></td><td>[1024,32,3,3,3]</td><td>[1024,32,3,3,3] · F32 · 3.375 MiB</td><td>[1024,32,3,3,3] · BF16 · 1.6875 MiB</td><td>1</td></tr>
<tr><td><a href="#hy-series">VAEDecoder</a></td><td><code>vae.decoder.conv_out.weight</code></td><td>[3,128,3,3,3]</td><td>[3,128,3,3,3] · F32 · 40.5 KiB</td><td>[3,128,3,3,3] · BF16 · 20.25 KiB</td><td>1</td></tr>
</tbody></table></div>



<a name="vae-config"></a>

<h4>1.2.11　AutoencoderKLConv3D · 通道与压缩率</h4>





<div><table>
<tr><th>参数</th><th>编码端</th><th>解码端</th></tr>
<tr><td>空间及时间比例</td><td>空间 16 × 16、时间 4</td><td>单图时间维固定为 1</td></tr>
<tr><td>五级通道</td><td>128 → 256 → 512 → 1024 → 1024</td><td>1024 → 1024 → 512 → 256 → 128</td></tr>
<tr><td>各级残差块</td><td>每级 2 个，另有中间 2 个</td><td>每级 3 个，另有中间 2 个</td></tr>
<tr><td>Latent</td><td>64 个分布通道 → 32 个 Latent 通道</td><td>解码前除以 scaling_factor ≈ 0.56267918</td></tr>
</table></div>
<p>卷积核轴序为 [输出通道,输入通道,时间,高,宽]。原始检查点中 vae.* 数据区合计 5,042,699,788 字节。文件 dtype 与推理时自动混合精度分开统计。</p>





<a name="shape-example"></a>

<h3>1.3　符号与数值对照 · 1024² 单图</h3>



<p>取前缀 P = 128 做推演，非实测提示长度。TP4 与纯 SP4 是两种独立配置。以下以每个 K/V 张量分别计数。</p>

<div><table>
<tr><th>张量与阶段</th><th>符号 shape</th><th>代入和计算</th><th>具体 shape</th></tr>
<tr><td>PrefixIDs · 完整前缀</td><td>[B,P]</td><td>示例取 B = 1，P = 128，无 Reference Image</td><td>[1,128]</td></tr>
<tr><td>NoisyLatent · 初始噪声</td><td>[B,C,h,w]</td><td>C = 32，h = w = 1024 / 16</td><td>[1,32,64,64]</td></tr>
<tr><td>ImageTokens · 空间展平</td><td>[B,h×w,D]</td><td>N = 64 × 64 = 4096</td><td>[1,4096,4096]</td></tr>
<tr><td>LayerIn · Base / Instruct 首步</td><td>[B,P+1+N,D]</td><td>128 + 1 + 4096 = 4225，每个 CFG 分支独立计</td><td>[1,4225,4096]</td></tr>
<tr><td>LayerIn · 蒸馏首步</td><td>[B,P+3+N,D]</td><td>128 + 3 + 4096 = 4227</td><td>[1,4227,4096]</td></tr>
<tr><td>LayerIn · 蒸馏后续步</td><td>[B,S,D]</td><td>只更新 S = 3 + N = 4099 行</td><td>[1,4099,4096]</td></tr>
<tr><td>ImageQKV · 联合投影</td><td>[B,S,(Hq+2Hkv)d]</td><td>(32 + 2 × 8) × 128 = 6144</td><td>[1,4099,6144]</td></tr>
<tr><td>ImageQ · TP4 每卡</td><td>[B,S,Hq/4,d]</td><td>32 / 4 = 8 头</td><td>[1,4099,8,128]</td></tr>
<tr><td>VisibleKeys、VisibleValues · TP4 每卡含历史</td><td>各 [B,P+S,Hkv/4,d]</td><td>128 + 4099 = 4227，8 / 4 = 2 头</td><td>各 [1,4227,2,128]</td></tr>
<tr><td>LocalDynamic · SP4 单卡</td><td>[B,⌈S/4⌉,D]</td><td>补 1 行，4100 / 4 = 1025</td><td>[1,1025,4096]</td></tr>
<tr><td>RouterScores → SelectedScores · 路由</td><td>[BS,E] → [BS,k]</td><td>每个位置从 64 个专家里选 8 个</td><td>[4099,64] → [4099,8]</td></tr>
<tr><td>DistillPred · 输出头</td><td>[B,C,h,w]</td><td>选择 4096 行，再恢复空间布局</td><td>[1,32,64,64]</td></tr>
<tr><td>DecodedRGB → ImageRGB · 解码</td><td>[B,3,1,16h,16w]</td><td>去掉长度为 1 的时间轴</td><td>[1,3,1024,1024]</td></tr></table></div>


<a name="symbols"></a>

<h4>1.3.1　实例规格与符号</h4>



<div><table><tr><th>符号 / 组件</th><th>规格</th><th>核算依据</th></tr>
<tr><td>B · P · S</td><td>批量 1，前缀长 P，本次查询长 S</td><td>冷启动首步 P + 4099，前缀完全命中时 4099</td></tr>
<tr><td>D · L</td><td>4096 × 32 层</td><td>所有层均含 Routed Experts</td></tr>
<tr><td>Hq · Hkv · d</td><td>32 · 8 · 128</td><td>Hq × d = D，Hkv × d = 1024</td></tr>
<tr><td>E · k · I</td><td>64 · 8 · 3072</td><td>另有 1 个 Shared Expert，门控与上投影等宽</td></tr>
<tr><td>VAE · patch</td><td>32 通道，16 × 16，patch 1</td><td>潜空间面积为输出的 1/256</td></tr>
<tr><td>精度</td><td>BF16 对照，MXFP8 量化</td><td>权重格式、旋转运算和 KV 存储分别核算</td></tr></table></div>


<a name="tensor-layout"></a>

<h4>1.3.2　端到端张量布局</h4>



返回关联图　[图 05 UNetDown / UNetUp / Select](#hy-overview)


<p>线性层按 [输出维,输入维] 标注。P 是首步前缀长度，S 是本轮查询位置数，T 在视频卷积中表示时间轴。表中使用全局逻辑形状，SP4 的补齐和局部分片另列。</p>


<div><table>
<tr><th>模块 · 深度</th><th>输入 shape</th><th>输出 shape</th><th>关键变化</th></tr>
<tr><td>Embedding</td><td>QueryIDs [1,Pq]</td><td>PrefixStates [1,Pq,4096]</td><td>纯文生图取尚未写入 KV Cache 的前缀。冷启动时 Pq = P</td></tr>
<tr><td>UNetDown</td><td>NoisyLatent [1,32,64,64]</td><td>ImageTokens [1,4096,4096]</td><td>64 × 64 个空间位置，每个位置由 32 个潜通道映射为 4096 维</td></tr>
<tr><td>Concat</td><td>PrefixStates、ImageTokens，另加 TimeToken、GuidanceToken、NextTimeToken 各 [1,1,4096]</td><td>LayerIn [1,Pq+4099,4096]</td><td>完全命中时 Pq = 0</td></tr>
<tr><td>DecoderLayer ×32</td><td>LayerIn [1,S,4096]</td><td>LayerOut [1,S,4096]</td><td>每层两条残差，完整前向 32 层，Cache-DiT 复用步仅执行首层</td></tr>
<tr><td>HunYuanAttention · GQA</td><td>AttnIn [1,S,4096]</td><td>AttnOut [1,S,4096]</td><td>ImageQKV 宽 6144，ImageQ 有 32 头，ImageK 和 ImageV 各 8 头</td></tr>
<tr><td>SparseMoE</td><td>MoEIn [1,S,4096]</td><td>MoEOut [1,S,4096]</td><td>RouterScores [S,64] → SelectedScores [S,8]。每个专家处理 m 行，每行 4096 → 3072 → 4096</td></tr>
<tr><td>UNetUp</td><td>ImageStates [1,4096,4096]</td><td>DistillPred [1,32,64,64]</td><td>Select 仅取图像位置。UNetUp 恢复空间速度场并送入 EulerStep</td></tr>
<tr><td>VAEDecoder</td><td>VAELatent [1,32,1,64,64]</td><td>DecodedRGB [1,3,1,1024,1024]</td><td>时间轴长度为 1，空间各放大 16 倍</td></tr>
<tr><td>Squeeze</td><td>DecodedRGB [1,3,1,1024,1024]</td><td>ImageRGB [1,3,1024,1024]</td><td>Squeeze 移除时间轴。单张图片为 [3,1024,1024]</td></tr>
</table></div>


<a name="expert-size"></a>

<h4>1.3.3　MoE 参数与逻辑容量</h4>



返回关联图　[图 08 TopK](#hy-moe)


<div><table>
<tr><th>指标</th><th>单层</th><th>完整 Backbone</th></tr>
<tr><td>Routed Experts</td><td>64 Routed Experts，Top-K = 8，入选分数重新归一化</td><td>32 层共 2048 个 Routed Experts</td></tr>
<tr><td>共享分支</td><td>每层 1 个 Shared Expert，每个位置都运行</td><td>32 个 Shared Experts，首层即开始路由</td></tr>
<tr><td>门控与激活</td><td>SiLU 门控，隐藏 4096，中间 3072</td><td>每个专家三张逻辑矩阵，gate 与 up 合并存储</td></tr>
<tr><td>专家参数量</td><td>单个专家 37,748,736，常驻 65 份</td><td>仅专家矩阵 78.517B，单位置激活 10.872B</td></tr>
<tr><td>后续完整步</td><td>4099 × 8 = 32792 次路由分派</td><td>未计 SP 补齐与前缀，另有共享分支</td></tr>
</table></div>


<a name="ar-stage"></a>

<h3>1.4　AR · 文本 Prefill 与逐 token 解码</h3>




<p>以下追踪 Omni 的独立 ARStage。直接调用 DiT 时可以跳过这一阶段。示例展示文本请求，逻辑 Shape 保留 B 轴，实际引擎可以将多个请求的有效位置展平。</p>


<p>在 <a href="#mask-ar">AR Mask</a> 中切换 Text Prefill、Multimodal Prefill 和 Decode。</p>




<a name="hy-ar"></a>

**图 02　ARStage · Prefill 与逐 token Decode**

首次输入 Lp 个模板位置。随后每次只嵌入上轮采样的 NextTokenID，Causal Attention 读取此前各层 K/V。图示单样本常规采样路径。

上层　[HunyuanImage 3.0 · 版本选择和最终解码 / ARStage](#hy-series)

下层与关联图　[CausalLayer · 展开 → CausalLayer · 单层自回归计算](#hy-ar-layer)

正文与表格　[Embedding → 1.2.4　Embedding 与 LMHead](#core-text) · [LMHead → 1.2.4　Embedding 与 LMHead](#core-text) · [ARCache → 1.5.2　ARCache → PrefixCache · 可复用区间与首步长度](#kv-handoff)

[![图 02　ARStage · Prefill 与逐 token Decode](../assets/graphs/hy-ar.svg)](../assets/graphs/hy-ar.svg)

Lp 是模板后的输入长度，La 是本轮新增查询行数，Lg 是已采样 token 数，Pa 是实际进入 KV 的位置数。字符串 GeneratedText 的 [B] 表示 B 条文本。虚线回边仅在继续生成时执行。

[Mermaid 源码](../assets/graphs/hy-ar.mmd)



<div><table><tr><th>阶段</th><th>当前输入</th><th>每层 ARCache 与采样结果</th></tr>
<tr><td>Prefill</td><td>PromptIDs [B,Lp] → ARLayerIn [B,Lp,4096]</td><td>一次处理 Lp 行，因果掩码限制未来位置。Pa = Lp，选择最后一个有效位置预测首个 NextTokenID [B,1]</td></tr>
<tr><td>Decode</td><td>上次的 NextTokenID → ARLayerIn [B,1,4096]</td><td>La = 1，读取历史并追加当前 K/V。LMHead 对所选 SampleStates 输出 TokenLogits [B,1,133120]</td></tr>
<tr><td>停止</td><td>累计 GeneratedTokenIDs [B,Lg] 与 GeneratedText [B]</td><td>例如 Lp = 96、生成 8 个 token，普通逐 token 采样在第 8 个采样后立即停止时 Pa = 103。最后一个 token 尚未作为输入回送，不能直接假设 Pa = 104</td></tr>
</table></div>


<a name="ar-layer"></a>

<h4>1.4.1　CausalLayer · Causal Attention 与专家路由</h4>






<a name="hy-ar-layer"></a>

**图 03　CausalLayer · 单层自回归计算**

Prefill 与 Decode 共用此层。PastARCache 在冷启动时为空，Decode 时追加当前 token 的 K/V。图中按未分片的头数标注。

上层　[ARStage · Prefill 与逐 token Decode / CausalLayer](#hy-ar)

下层与关联图　[SparseMoE · 展开 → SparseMoE · Routed Experts 与共享分支](#hy-moe)

正文与表格　[QKVLinear → 1.2.5　HunYuanAttention · GQA 投影](#core-attn) · [CacheAppend → 1.5.2　ARCache → PrefixCache · 可复用区间与首步长度](#kv-handoff) · [AR / CausalAttention → 1.4.2　FA Mask · AR · CausalAttention](#mask-ar)

[![图 03　CausalLayer · 单层自回归计算](../assets/graphs/hy-ar-layer.svg)](../assets/graphs/hy-ar-layer.svg)

La 行查询访问包含本轮位置的 Pa 行 K/V。ARCache 是每层 K 和 V 的逻辑合写，实际由 Attention 后端维护。图中两条 Add 为逻辑残差，实际实现可与下一次归一化合并。

[Mermaid 源码](../assets/graphs/hy-ar-layer.mmd)



<p>全局投影宽度 6144 = 32 × 128 + 2 × 8 × 128。AR 的 Q/K 先旋转再按头归一化，V 保留内容。TP4 每卡有 8 个查询头、2 个 KV 头。单个 Decode 位置的 Q 为 [B,1,8,128]，每层本卡历史 K 和 V 各为 [B,Pa,2,128]。文本使用 Causal Attention，带图输入还要考虑条件图块的可见范围。</p>


<p>AR 与图像分支共用<a href="#hy-moe">SparseMoE 的逻辑计算图</a>，此时 S = La。AR 补丁将 RouterLinear 输入与门控权重转为 FP32，执行 Softmax、TopK 和归一化，再交给融合专家实现。线性层和专家可接收 quant_config，不能从 DiT 的 MXFP8 文件推断 AR 的实际运行精度。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/model_executor/models/hunyuan_image3/hunyuan_image3.py#L1480-L1512">AR 模型与 LMHead</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/model_executor/models/hunyuan_image3/_hunyuan_v1_vendored.py#L191-L216">Attention</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/model_executor/models/hunyuan_image3/_hunyuan_v1_vendored.py#L503-L525">层与残差</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/model_executor/models/hunyuan_image3/hunyuan_image3.py#L1320-L1354">路由精度</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/model_executor/models/hunyuan_image3/hunyuan_image3.py#L2042-L2080">采样入口</a></div>


<a name="mask-ar"></a>

<h4>1.4.2　FA Mask · AR · CausalAttention</h4>



返回关联图　[图 03 AR / CausalAttention](#hy-ar-layer)




<a href="#hy-ar-layer">↑ 返回架构图</a>

<details><summary>Text Prefill</summary>
<p><b>ARNormQ</b> <code>[B,La,32,128]</code>　<b>ARCache</b> <code>[B,La,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　Text</p>


<p>示例取 6 个文本位置。每行读到自身，当前 K/V 写入 ARCache。</p>


<a href="../assets/masks/hy-ar-layer-mask-ar-1.svg"><img src="../assets/masks/hy-ar-layer-mask-ar-1.svg" alt="AR · CausalAttention · Text Prefill · 示例 6 × 6"></a>
</details>



<details><summary>Multimodal Prefill</summary>
<p><b>ARNormQ</b> <code>[B,La,32,128]</code>　<b>ARCache</b> <code>[B,La,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　PrefixText → BOI → BaseSize → Ratio → TimeToken → VAE → joint_img_sep → ViT → EOI → SuffixText</p>


<p>启用 Prefix LM 时，VAE、joint_img_sep 和 ViT 形成连续双向区间。BOI、EOI 和图像头仍按因果顺序读取。</p>


<a href="../assets/masks/hy-ar-layer-mask-ar-2.svg"><img src="../assets/masks/hy-ar-layer-mask-ar-2.svg" alt="AR · CausalAttention · Multimodal Prefill · 示例 22 × 22"></a>
</details>



<details><summary>Decode</summary>
<p><b>ARNormQ</b> <code>[B,1,32,128]</code>　<b>ARCache</b> <code>[B,Pa,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　Text → QueryIDs</p>


<p>紧接 Text Prefill。Pa 包含 6 个历史位置和当前输入，只有最后一个位置发起 Query。</p>


<a href="../assets/masks/hy-ar-layer-mask-ar-3.svg"><img src="../assets/masks/hy-ar-layer-mask-ar-3.svg" alt="AR · CausalAttention · Decode · 示例 1 × 7"></a>
</details>




<p>纵轴为 Query，横轴为 Key。蓝格可见，灰格不可见，数字为组内 Token 编号。每格代表一对示例 Token。Shape 按实际序列标注，图中序列按组压缩。长图可横向滚动，点击查看原图。</p>




<a name="stages"></a>

<h3>1.5　AR → DiT · 请求重建与 KV 交接</h3>






<a name="hy-bridge"></a>

**图 04　PreparePrefix · 文本重建与逐层 KV 注入**

AR 文本和尺寸通过请求字段进入 BuildLayout。每层 ARCache 经独立通路注入，只有命中部分跳过查询。图中虚线表示可选输入或条件路径。

上层　[HunyuanImage 3.0 · 版本选择和最终解码 / PreparePrefix](#hy-series)

正文与表格　[Embedding → 1.2.4　Embedding 与 LMHead](#core-text) · [ImageCondition → 1.7　Reference Image 条件与 VAE 解码](#hy-vision) · [InjectARCache → 1.5.2　ARCache → PrefixCache · 可复用区间与首步长度](#kv-handoff) · [ReuseLength → 1.5.2　ARCache → PrefixCache · 可复用区间与首步长度](#kv-handoff) · [BuildLayout → 1.5.1　ar2diffusion · 交接字段与用途](#bridge-fields)

[![图 04　PreparePrefix · 文本重建与逐层 KV 注入](../assets/graphs/hy-bridge.svg)](../assets/graphs/hy-bridge.svg)

图示显式注入路径。BuildLayout 使用原始 PromptText、可选 CoTText 与目标尺寸重建布局。P 是图像生成段之前的完整前缀长度，Pq = P − Pkv。无可用 KV Cache 时 Pkv = 0。

[Mermaid 源码](../assets/graphs/hy-bridge.mmd)





<a name="bridge-fields"></a>

<h4>1.5.1　ar2diffusion · 交接字段与用途</h4>



返回关联图　[图 04 BuildLayout](#hy-bridge)


<div><table><tr><th>图中名称</th><th>代码字段</th><th>DiT 侧用途</th></tr>
<tr><td>GeneratedTokenIDs</td><td>cumulative_token_ids</td><td>ExtractRatio 反向查找画幅 token。ResolveSize 用有效索引查分辨率表，未命中时沿用请求尺寸</td></tr>
<tr><td>GeneratedText → CoTText</td><td>cumulative_text 或 text → extra.ar_generated_text</td><td>TruncateCoT 优先截到 &lt;/recaption&gt;，否则尝试 &lt;/think&gt;。保留结束标记，去掉其后的尺寸控制串。DiT 将文本规范化为 cot_text 后重新分词</td></tr>
<tr><td>PromptText 与 ReferenceRGB</td><td>prompt、system_prompt、multi_modal_data.image</td><td>保留原始指令和系统提示设置，按需传递原图。种子、采样步数、引导强度和负面提示词按请求转交</td></tr>
<tr><td>PrefixIDs → QueryIDs</td><td>input_ids、position_ids、attention_mask</td><td>BuildLayout 重建模板、图像占位和位置。按命中长度切掉已算查询，同步调整掩码查询轴、位置索引与时间标记偏移</td></tr>
<tr><td>PrefixStates</td><td>DiT 侧 Embedding 与可选 ImageCondition</td><td>从 QueryIDs [B,Pq] 构造 [B,Pq,4096]。常规文本路径不直接传递 ARLayerOut。可选的 ar_multimodal_output 是额外字段</td></tr>
</table></div>


<a name="kv-handoff"></a>

<h4>1.5.2　ARCache → PrefixCache · 可复用区间与首步长度</h4>



返回关联图　[图 01 KVTransfer](#hy-series) · [图 02 ARCache](#hy-ar) · [图 03 CacheAppend](#hy-ar-layer) · [图 04 InjectARCache / ReuseLength](#hy-bridge) · [图 07 Unbind](#hy-attn)


<p>ARCache 随 KV Cache 通路传输。在显式注入路径中，ReuseLength 读取重新分词后的 <code>think_recaption_end_pos</code>，按半开区间 [0,Pkv) 取每层 K/V。结束标记自身不在复用区间内。没有 AR KV 或缺少有效边界时，该路径返回 0。分页路径另读已计算的位置数，已有分页前缀时跳过重复注入。标准 CFG 负分支的共享范围较短时需补做 Prefill。</p>


<p>下表固定 B = 1、P = 128、1024² 蒸馏版，演示相同长度下的计算差异。Pkv = 96 是推演值。K 为逻辑键总行数，可见性另由 <a href="#mask">Mask</a> 决定。</p>


<div><table><tr><th>路径</th><th>Pkv / Pq</th><th>LayerIn [B,S,4096]</th><th>K = Pkv + S</th></tr>
<tr><td>直接文生图，冷启动</td><td>0 / 128</td><td>[1,4227,4096]</td><td>4227</td></tr>
<tr><td>有 AR 文本，无 KV 命中</td><td>0 / 128</td><td>[1,4227,4096]</td><td>4227</td></tr>
<tr><td>有 AR，首步命中 96 行</td><td>96 / 32</td><td>[1,4131,4096]</td><td>4227</td></tr>
<tr><td>后续步，完整前缀命中</td><td>128 / 0</td><td>[1,4099,4096]</td><td>4227</td></tr></table></div>
<p>图中的 KVTransfer 表示连接器交接逐层 K/V。每层 PrefixCache 的逻辑 Shape 为 [2,B,Pkv,8,128]，第一轴区分 PrefixKey 和 PrefixValue。显式注入后，ImageKVCacheManager 将已有的 K/V 与当前 K/V 沿位置轴拼接。示例 NPU 双阶段配置将 AR 与 DiT 分别放在两组四卡上，均为 TP4，DiT 的 SP = 1、EP 关闭。若 TP 度数变化，须按目标 KV 头布局核对分片。此处未验证异构 TP 传输，也未将单阶段 SP4 性能计作双阶段结果。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/model_executor/stage_input_processors/hunyuan_image3.py#L94-L223">请求转换</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/request_layout.py#L155-L192">文本接收</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/hunyuan_image3_transformer.py#L2957-L2970">复用边界</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/hunyuan_image3_transformer.py#L3077-L3164">切片与回退</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/pipeline_hunyuan_image3.py#L2010-L2047">逐层注入</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/hunyuan_image3_transformer.py#L985-L1011">拼接 K/V</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/deploy/hunyuan_image_3_moe.yaml#L31-L90">双阶段部署</a></div>


<a name="distilled-sampling"></a>

<h3>1.6　DiT · 蒸馏版 8 步文生图</h3>





<a name="hy-overview"></a>

**图 05　DistilledForward · 单次蒸馏预测**

首步按实际尚未写入 KV Cache 的前缀构造查询。后续步复用前缀 KV，重新计算图像和时间、引导条件。Cache-DiT 另行决定本步执行的层数。

上层　[HunyuanImage 3.0 · 版本选择和最终解码 / DistilledForward](#hy-series)

下层与关联图　[DecoderLayer · 展开 → DecoderLayer · 两处预归一化与残差](#hy-block) · [DecoderLayer · 并行布局 → 纯 SP4 · 首步保留前缀，动态段单独切分](#hy-sp) · [DecoderLayer · 跨步复用 → Cache-DiT · 完整步和复用步](#hy-cache)

正文与表格　[UNetDown → 1.3.2　端到端张量布局](#tensor-layout) · [UNetUp → 1.3.2　端到端张量布局](#tensor-layout) · [GuidanceEmbedder → 3.1　标准 CFG 与蒸馏引导](#hy-guidance) · [当前时间 / TimestepEmbedder → 3.1　标准 CFG 与蒸馏引导](#hy-guidance) · [目标时间 / TimestepEmbedder → 3.1　标准 CFG 与蒸馏引导](#hy-guidance) · [Select → 1.3.2　端到端张量布局](#tensor-layout)

[![图 05　DistilledForward · 单次蒸馏预测](../assets/graphs/hy-overview.svg)](../assets/graphs/hy-overview.svg)

<b>蓝色虚线表示尚未写入 KV Cache 的前缀。</b>N = 4096，D = 4096。冷启动首步 Pq = P，部分命中时 Pq = P − Pkv，完全命中后 Pq = 0。查询长度 S = Pq + 4099。t 为当前时间，r 为调度器给出的目标时间。

[Mermaid 源码](../assets/graphs/hy-overview.mmd)

<p>浅红色标识核心计算，蓝色标识关键投影或通信，灰色为输入输出。实线表示主数据流，虚线表示条件、KV Cache 或残差连接。</p>



<p>VAE 在高、宽方向各压缩 16 倍。检查点沿用 patch_size = 1，UNetDown 注入时间信息并展平空间网格。UNetUp 只接收图像位置的输出，调度器据此更新 Latent。循环结束后才执行 VAE 解码。</p>


<div>64 × 64 + t + guidance + r = 4099 个动态位置</div>
<p>这里 t 是当前 Timestep，guidance 是蒸馏引导条件，r 取下一调度时间，末步取 0。配置同时启用了 cfg_distilled 和 use_meanflow。引导强度 2.5 通过嵌入传入，CFG 批量倍率为 1。</p>


<div><table>
<tr><th scope="col">阶段</th><th scope="col">当前输入形状（B = 1）</th><th scope="col">Attention 可用信息</th></tr>
<tr><td>首步</td><td>[1, P + 4099, 4096]</td><td>P 为生成时间标记之前的前缀长度，按掩码处理文本与图像，保留前缀 K/V</td></tr>
<tr><td>后续步</td><td>[1, 4099, 4096]</td><td>复用前缀 K/V，重新计算当前步动态位置的 Q/K/V</td></tr>
<tr><td>UNetUp</td><td>[1, 4096, 4096]</td><td>剔除条件位置，恢复为 [1, 32, 64, 64]</td></tr>
</table></div>
<p>源码定位　<a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/request_layout.py#L207-L218">条件计数</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/request_layout.py#L283-L289">请求布局</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/pipeline_hunyuan_image3.py#L1877-L1899">输入拼接</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/pipeline_hunyuan_image3.py#L1123-L1131">输出选择</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/hunyuan_image3_transformer.py#L3533-L3664">图像投影</a></p>



<a name="step-flow"></a>

<h4>1.6.1　首步、后续步与末步输出</h4>



返回关联图　[图 01 EulerStep](#hy-series)


<div><table><tr><th>时机</th><th>蒸馏版查询与 KV Cache</th><th>本步结果</th></tr>
<tr><td>冷启动首步</td><td>完整前缀与 4099 行动态输入，保存逐层前缀 KV</td><td>得到速度预测，更新 Latent</td></tr>
<tr><td>后续步</td><td>前缀完全命中时 Pkv = P，仅查询 4099 行，Attention 仍读取前缀 K/V</td><td>使用新的 t、r 和当前 Latent 继续采样</td></tr>
<tr><td>末步</td><td>完成最后一次调度更新</td><td>图像请求将 Latent 逆缩放、升维、解码，返回 RGB。请求 Latent 时直接返回</td></tr></table></div>
<p>每层前缀的 PrefixKey 与 PrefixValue 各为 [B,P,8,128]，P 是 KV Cache 的前缀位置数。EulerStep 读取当前 Latent 和速度预测，两者均为 [1,32,64,64]，按相邻调度时刻的差更新同形状 Latent。前缀 KV 复用减少重复查询，<a href="#hy-cache">Cache-DiT</a> 在选定步骤复用 Backbone 残差。实测 8 步示例仍执行 8 次调度更新，其中 6 次运行完整 Backbone，另 2 次只运行首层。VAE 解码只在最后输出图像时执行。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/pipeline_hunyuan_image3.py#L1915-L1973">分页前缀切片</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/pipeline_hunyuan_image3.py#L2412-L2510">采样更新与最终解码</a></div>


<a name="hy-vision"></a>

<h3>1.7　Reference Image 条件与 VAE 解码</h3>



返回关联图　[图 01 VAEDecoder / Rescale / Squeeze](#hy-series) · [图 04 ImageCondition](#hy-bridge)

<p>ImageCondition 读取 ReferenceRGB [B,3,H,W] 与 TextPrefix [B,Pq,4096]，将视觉特征填回占位区，输出同形状的 PrefixStates。语义路径由 SigLIP2 编码，经 Linear、GELU 和 Linear 将 [B,Rv,1152] 投影为 [B,Rv,4096]。空间路径将 VAE Latent 经 UNetDown 转为 [B,hw,4096]，其中 h = H/16、w = W/16。Rv 是预处理后网格的视觉 token 数，hw 是空间路径的位置数。纯文生图不支付这两路编码开销。</p>


<div><table><tr><th>VAE 调用</th><th>输入与输出</th><th>执行条件</th></tr>
<tr><td>VAEEncode</td><td>Reference5D [B,3,1,H,W] → ReferenceLatent [B,32,1,H/16,W/16]</td><td>仅带 Reference Image 时构造空间条件。编码后采样，压掉时间维并投影到 Backbone</td></tr>
<tr><td>VAEDecoder</td><td>VAELatent [1,32,1,64,64] → DecodedRGB [1,3,1,1024,1024]</td><td>末步更新后按输出类型调用。分片解码时，各卡解码空间切片并汇聚拼接，最后压掉时间维</td></tr></table></div>
<p>末步的 FinalLatent [1,32,64,64] 经 Rescale 还原到 VAE 的数值尺度。Unsqueeze 插入长度为 1 的时间轴，形成 [批次,通道,时间,高,宽]。解码时每个空间轴放大 16 倍，Squeeze 仅移除时间轴，保留批次，得到 ImageRGB [1,3,1024,1024]。</p>


<p>编码器的通道序列为 128、256、512、1024、1024。中间层由残差块、Attention、残差块组成。最终卷积给出 64 通道分布参数，对应 32 通道均值和 32 通道对数方差。生成时解码器从去噪后的 Latent 开始，经过中间层、上采样和输出卷积。单图时间轴长度为 1。</p>

<a name="modules"></a>

## 2. 关键模块

<a name="block"></a>

<h3>2.1　共享 Transformer 与稀疏专家</h3>






<a name="hy-block"></a>

**图 06　DecoderLayer · 两处预归一化与残差**

32 层中的每层读取 LayerIn [B,S,4096]，依次用 Attention 和专家网络更新每个位置的表示。两次残差相加都保持形状，LayerOut 交给下一层或图像行选择器。

上层　[DistilledForward · 单次蒸馏预测 / DecoderLayer](#hy-overview) · [纯 SP4 · 首步保留前缀，动态段单独切分 / DecoderLayer](#hy-sp) · [Cache-DiT · 完整步和复用步 / 完整步首层 / DecoderLayer](#hy-cache) · [Cache-DiT · 完整步和复用步 / 复用步首层 / DecoderLayer](#hy-cache) · [Cache-DiT · 完整步和复用步 / 完整步后 31 层 / DecoderLayer](#hy-cache)

下层与关联图　[HunYuanAttention · 展开 → HunYuanAttention · 图像 GQA 与前缀 KV](#hy-attn) · [SparseMoE · 展开 → SparseMoE · Routed Experts 与共享分支](#hy-moe)

[![图 06　DecoderLayer · 两处预归一化与残差](../assets/graphs/hy-block.svg)](../assets/graphs/hy-block.svg)

B 为批量，S 为查询长度。所有 Backbone 残差边保持 [B,S,4096]，先归一化，再进入子层。

[Mermaid 源码](../assets/graphs/hy-block.mmd)


<div>AttnResidual = LayerIn + HunYuanAttention(RMSNorm(LayerIn))<br>LayerOut = AttnResidual + SparseMoE(RMSNorm(AttnResidual))</div>


<a name="image-gqa"></a>

<h4>2.1.1　图像 Attention · 4 个查询头共享一组 K/V</h4>






<a name="hy-attn"></a>

**图 07　HunYuanAttention · 图像 GQA 与前缀 KV**

第一处 RMSNorm 输出 AttnIn [B,S,4096]。每个查询聚合可见键对应的内容，32 个查询头的结果合并并投影成同形的 AttnOut，送回第一条残差路径。

上层　[DecoderLayer · 两处预归一化与残差 / HunYuanAttention](#hy-block)

正文与表格　[QKVLinear → 1.2.5　HunYuanAttention · GQA 投影](#core-attn) · [Mask → 2.2　FA Mask · AR 与 DiT 的可见范围](#mask) · [Unbind → 1.5.2　ARCache → PrefixCache · 可复用区间与首步长度](#kv-handoff) · [Q / RoPE2D → 2.2.2　二维位置编码与按头归一化](#image-position) · [K / RoPE2D → 2.2.2　二维位置编码与按头归一化](#image-position) · [DiT / Attention → 2.2.1　FA Mask · DiT · Attention](#mask-dit)

[![图 07　HunYuanAttention · 图像 GQA 与前缀 KV](../assets/graphs/hy-attn.svg)](../assets/graphs/hy-attn.svg)

按未分片逻辑形状标注。K 表示可见键的总行数，K/V 标注为各自的形状。K = Pkv + S，冷启动时 Pkv = 0。PrefixCache 按 K/V 拆为 PrefixKey 与 PrefixValue。掩码为逻辑广播形状。

[Mermaid 源码](../assets/graphs/hy-attn.mmd)


<p>QKVLinear 将 AttnIn 从 4096 维投影到 6144 维，得到 ImageQKV。拆分和重排后得到 ImageQ、ImageK、ImageV。Q 为 32 × 128，K 和 V 各为 8 × 128。图像分支先对 ImageQ 和 ImageK 应用 RoPE2D，再按每头 128 维进行 RMSNorm。ImageKVCacheManager 处理前缀与当步图像的 Attention，输出合并为 4096 维并经过输出投影。</p>




<a name="expert-routing"></a>

<h4>2.1.2　专家路由 · 64 Routed Experts，Top-K = 8，1 Shared Expert</h4>






<a name="hy-moe"></a>

**图 08　SparseMoE · Routed Experts 与共享分支**

第二处 RMSNorm 输出 MoEIn [B,S,4096]。每层从 64 个 Routed Experts 中选取 8 个（Top-K = 8），再合并 1 个 Shared Expert 的输出，得到同形状的 MoEOut。

上层　[DecoderLayer · 两处预归一化与残差 / SparseMoE](#hy-block) · [CausalLayer · 单层自回归计算 / SparseMoE](#hy-ar-layer)

正文与表格　[TopK → 1.3.3　MoE 参数与逻辑容量](#expert-size) · [GateUpLinear → 1.2.6　SparseMoE · 路由、Routed Experts 与 Shared Expert](#core-moe) · [SharedGateUpLinear → 1.2.6　SparseMoE · 路由、Routed Experts 与 Shared Expert](#core-moe)

[![图 08　SparseMoE · Routed Experts 与共享分支](../assets/graphs/hy-moe.svg)](../assets/graphs/hy-moe.svg)

路由将 B×S 行展平（图中记作 BS）。m 是单个专家收到的行数，所有 Routed Experts 的 m 合计为 8×B×S。Shared Expert 额外处理 B×S 行。

[Mermaid 源码](../assets/graphs/hy-moe.mmd)


<p>该检查点从第 1 层起就使用 MoE。路由器对每个位置选出 8 个专家并归一化入选权重。每个专家使用 3072 维门控中间层，将 SiLU 门控与上投影逐元素相乘，再投影回 4096 维。独立的共享 MLP 也处理每个位置，其结果与 Routed Experts 的加权输出相加。</p>


<div>仅计算 4096 个图像位置，每层有 32,768 次 Routed Experts 分配，另有 4096 次 Shared Expert 计算。路由负载取决于输入，各专家实际收到的位置数会变化。</div>
<p><a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/hunyuan_image3_transformer.py#L1639-L1779">MLP 与 MoE</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/hunyuan_image3_transformer.py#L1780-L1942">QKV 和图像 Attention</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/hunyuan_image3_transformer.py#L1943-L2060">DecoderLayer</a></p>




<a name="mask"></a>

<h3>2.2　FA Mask · AR 与 DiT 的可见范围</h3>



返回关联图　[图 07 Mask](#hy-attn)


<p>对照 <a href="#mask-ar">AR 的 CausalAttention</a>。以下沿用<a href="#stages">交接示例</a>，P = 128，前 96 个位置缩为 6 格，后 32 个缩为 2 格。切换阶段时保留全部 Key，仅移除命中的 Query。蓝格可见，灰格不可见。</p>




<a name="mask-dit"></a>

<h4>2.2.1　FA Mask · DiT · Attention</h4>



返回关联图　[图 07 DiT / Attention](#hy-attn)




<a href="#hy-attn">↑ 返回架构图</a>

<details><summary>首步 · 无缓存</summary>
<p><b>NormQ</b> <code>[B,4227,32,128]</code>　<b>VisibleKeys / VisibleValues</b> <code>[B,4227,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　Prefix 1–96 → Prefix 97–128 → TimeToken → GuidanceToken → NextTimeToken → ImageTokens</p>


<p>Pkv = 0，Pq = 128。已命中的位置只提供 PrefixKey 和 PrefixValue，三个特殊位置保持因果。4096 个 ImageTokens 缩为 16 格，区间内双向可见。</p>


<a href="../assets/masks/hy-attn-mask-dit-1.svg"><img src="../assets/masks/hy-attn-mask-dit-1.svg" alt="DiT · Attention · 首步 · 无缓存 · 示例 27 × 27"></a>
</details>



<details><summary>首步 · 部分命中</summary>
<p><b>NormQ</b> <code>[B,4131,32,128]</code>　<b>VisibleKeys / VisibleValues</b> <code>[B,4227,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　Prefix 1–96 → Prefix 97–128 → TimeToken → GuidanceToken → NextTimeToken → ImageTokens</p>


<p>Pkv = 96，Pq = 32。已命中的位置只提供 PrefixKey 和 PrefixValue，三个特殊位置保持因果。4096 个 ImageTokens 缩为 16 格，区间内双向可见。</p>


<a href="../assets/masks/hy-attn-mask-dit-2.svg"><img src="../assets/masks/hy-attn-mask-dit-2.svg" alt="DiT · Attention · 首步 · 部分命中 · 示例 21 × 27"></a>
</details>



<details><summary>后续步 · 完整命中</summary>
<p><b>NormQ</b> <code>[B,4099,32,128]</code>　<b>VisibleKeys / VisibleValues</b> <code>[B,4227,8,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　Prefix 1–96 → Prefix 97–128 → TimeToken → GuidanceToken → NextTimeToken → ImageTokens</p>


<p>Pkv = 128，Pq = 0。已命中的位置只提供 PrefixKey 和 PrefixValue，三个特殊位置保持因果。4096 个 ImageTokens 缩为 16 格，区间内双向可见。</p>


<a href="../assets/masks/hy-attn-mask-dit-3.svg"><img src="../assets/masks/hy-attn-mask-dit-3.svg" alt="DiT · Attention · 后续步 · 完整命中 · 示例 19 × 27"></a>
</details>




<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/model_executor/models/hunyuan_image3/hunyuan_image3.py#L1135-L1157">AR 图像区间</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/pipeline_hunyuan_image3.py#L1493-L1522">DiT Mask</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/pipeline_hunyuan_image3.py#L1572-L1581">首步裁剪</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/pipeline_hunyuan_image3.py#L1707-L1727">后续步选行</a></div>


<a name="image-position"></a>

<h4>2.2.2　二维位置编码与按头归一化</h4>



返回关联图　[图 07 Q / RoPE2D / K / RoPE2D](#hy-attn)

<p>图像分支用网格坐标查找 cos/sin 表。RoPE2D 分别旋转 Q [B,S,32,128] 和 K [B,S,8,128]，输出形状不变。32 与 8 是查询头数和键值头数，每头 128 维。核对版本的原生实现先转 FP32 旋转，再转 BF16 做按头归一化。V 保持内容向量。</p>

<a name="variants"></a>

## 3. 版本差异与引导机制

<a name="hy-guidance"></a>

<h3>3.1　标准 CFG 与蒸馏引导</h3>



返回关联图　[图 01 BaseForward / StandardCFG](#hy-series) · [图 05 GuidanceEmbedder / 当前时间 / TimestepEmbedder / 目标时间 / TimestepEmbedder](#hy-overview)

<p>蒸馏版的 t、r、g 分别是当前时间、目标时间和引导强度。每个标量从 [1] 嵌入为 [1,1,4096]，与 4096 个图像位置组成 4099 行动态输入。</p>

<p>标准 CFG 在预测端计算 u + g(c − u)。条件预测 c、无条件预测 u 和输出均为 [B,32,64,64]。蒸馏版将 g 与目标时间 r 嵌入动态输入，每步只计算一路预测。</p>

<p>在当前 Omni 请求布局中，Base 和 Instruct 的生成段只有一个时间标记。标准 CFG 在引导强度大于 1 时构造条件和无条件两路，分别预测后再组合。引导强度不超过 1 时只走单路。Instruct 的视觉与指令条件改变前缀，图像网格大小不随提示长度改变。</p>


<p>蒸馏版通过<a href="#core-image">条件投影</a>实现单路引导，官方推荐 8 步。8 步与后文 Cache-DiT 是两个独立选择。</p>

<a name="optimization"></a>

## 4. 推理优化

<a name="cost"></a>

<h3>4.1　蒸馏版计算量与算术强度</h3>




<p>以下取后续一次完整前向，S = 4099，乘加计 2 FLOP。Pkv = P，K = Pkv + S 是可供访问的键长度。矩阵乘估算不含归一化、非线性、通信、VAE 与对齐开销。</p>

<div><table><tr><th>每层模块</th><th>逻辑 FLOP</th><th>数值</th></tr>
<tr><td>QKV 和输出</td><td>2 S D (6144 + D)</td><td>343.85 GFLOP</td></tr>
<tr><td>QKᵀ 和 AV</td><td>4 S K D</td><td>P = 0 时 275.28 GFLOP</td></tr>
<tr><td>路由打分</td><td>2 S D E</td><td>2.15 GFLOP</td></tr>
<tr><td>8 路专家 + 共享</td><td>6 S D I (8 + 1)</td><td>2785.18 GFLOP</td></tr></table></div><p>仅专家矩阵每层常驻 65 × 3 × 4096 × 3072 个参数，每个位置激活其中 9 份。按 BF16 计算，K/V 每个前缀位置跨 32 层为 2 × 8 × 128 × 2 × 32 = 128 KiB。P = 512 时合计 64 MiB，未计分页余量与副本。</p>


<p>对 M×K 乘 K×N，假设每个 BF16 元素只读写一次，算术强度为 2MKN / [2(MK + KN + MN)] FLOP/B。路由不均会改变单专家的 M。该估算无法直接预测四卡墙钟时延。</p>




<a name="parallel"></a>

<h3>4.2　四卡并行和解码</h3>



返回关联图　[图 09 Pad](#hy-sp)


<div><table>
<tr><th scope="col">方式</th><th scope="col">Attention</th><th scope="col">MoE</th></tr>
<tr><td>TP4</td><td>每卡 8 个 Q 头和 2 个 KV 头，合并输出投影结果</td><td>专家内部矩阵按张量并行切分，EP 单独配置</td></tr>
<tr><td>纯 SP4</td><td>按序列切分动态位置，Ulysses 在序列与头分片间交换数据</td><td>TP = 1，EP 关闭，每卡保留完整专家权重，处理本地序列</td></tr>
<tr><td>SP4 + EP4</td><td>保留序列并行</td><td>分布放置 Routed Experts，按路由交换 token，合并结果</td></tr>
</table></div>


<a name="hy-sp"></a>

**图 09　纯 SP4 · 首步保留前缀，动态段单独切分**

从全局 LayerIn 分离前缀与动态段。DecoderLayer 两侧标注本卡 LayerIn 和 LayerOut，汇聚裁剪后的全局 LayerOut 返回 Select。

上层　[DistilledForward · 单次蒸馏预测 / DecoderLayer](#hy-overview)

下层与关联图　[DecoderLayer · 展开 → DecoderLayer · 两处预归一化与残差](#hy-block)

正文与表格　[Pad → 4.2　四卡并行和解码](#parallel)

[![图 09　纯 SP4 · 首步保留前缀，动态段单独切分](../assets/graphs/hy-sp.svg)](../assets/graphs/hy-sp.svg)

此图的 P 仅指本次参与计算的前缀行数，后续步 P = 0。图中分片后展示单卡范围，汇聚后恢复为全局范围。

[Mermaid 源码](../assets/graphs/hy-sp.mmd)


<p>该图以无外部 KV 注入的冷启动为例，首步 Pkv = 0，PrefixCache 为空。每个 rank 的首步查询长 P + 1025，后续为 1025。汇聚时仅拼接各卡动态段，保留一份前缀。四份查询长度直接相加会把首步前缀重复计算。</p>


<p>SP4 首步按生成时间标记分离前缀。动态段补齐至 4100 个位置，每卡 1025 个，汇聚后去掉 1 个填充位。位置索引和旋转编码同步分片。后续步没有新的文本输入。</p>




<a name="vae-peak"></a>

<h4>4.2.1　SP4 下的 VAE 峰值显存</h4>




<p>纯 SP4 复制专家权重，实测整图解码时显存不足。把最终 Latent 按空间切片分发给四卡解码，再汇聚拼接成图，纯 SP4 才完成本轮测试。若需要留出显存，TP4 加四卡切片只慢 22.33 ms，峰值保留显存低 63.28 GiB。</p>


<p><a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/hunyuan_image3_transformer.py#L2114-L2186">序列分片计划</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/hunyuan_image3_transformer.py#L2582-L2620">补齐与长度计算</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/pipeline_hunyuan_image3.py#L462-L482">投影与时间条件</a></p>




<a name="opts"></a>

<h3>4.3　低精度、融合和 Paged KV Cache</h3>




<div><table><tr><th>优化维度</th><th>实施位置</th><th>结论边界</th></tr>
<tr><td>低精量化</td><td>W8A8 MXFP8 离线权重</td><td>对照固定 TP4，见下节</td></tr>
<tr><td>融合算子</td><td>2D RoPE、三处 RMSNorm</td><td>保留原生实现作为回退</td></tr>
<tr><td>Attention 后端</td><td>图像区全连接，文本区因果</td><td>没有单独的稀疏 FA 加速结论</td></tr>
<tr><td>分页 KV</td><td>调度器按页管理 KV，每卡池 1 GiB</td><td>BF16 TP4，关闭跨请求前缀复用，DiT 1203.33 → 1177.18 ms</td></tr>
<tr><td>少步蒸馏</td><td>guidance 与 r 参与每一步</td><td>8 步权重，未做与非蒸馏版的同条件对照</td></tr>
<tr><td>Cache-DiT</td><td>仅在第 5、7 步复用剩余层</td><td>独立五场景对照，保留 8 次调度更新</td></tr></table></div>


<a name="cache"></a>

<h3>4.4　Cache-DiT · 8 次更新与 6 次完整前向</h3>






<a name="hy-cache"></a>

**图 10　Cache-DiT · 完整步和复用步**

前缀命中后，Cache-DiT 保存的残差 [1,4099,4096] 是完整步末层输出与首层输出之差。复用步将其加到当前首层输出上，近似当前末层表示，保留 3 个条件位置和 4096 个图像位置。

上层　[DistilledForward · 单次蒸馏预测 / DecoderLayer](#hy-overview)

下层与关联图　[完整步首层 / DecoderLayer · 展开 → DecoderLayer · 两处预归一化与残差](#hy-block) · [复用步首层 / DecoderLayer · 展开 → DecoderLayer · 两处预归一化与残差](#hy-block) · [完整步后 31 层 / DecoderLayer · 展开 → DecoderLayer · 两处预归一化与残差](#hy-block)

[![图 10　Cache-DiT · 完整步和复用步](../assets/graphs/hy-cache.svg)](../assets/graphs/hy-cache.svg)

以蒸馏版后续步为例，显示汇聚后的全局等价形状。残差在隐藏状态空间相加，输出头才恢复 32 通道。

[Mermaid 源码](../assets/graphs/hy-cache.mmd)


<p>前缀 KV Cache 复用文本条件。Cache-DiT 则跨去噪步复用 Backbone 残差。选择任一步，查看当步执行的层和残差来源。</p>


<p>第 1 至 8 步依次执行 32、32、32、32、1、32、1、32 层。第 5 步读第 4 步残差，第 7 步读第 6 步残差。</p>


<div>6 × 32 + 2 × 1 = 194 层次 / 请求　相对 256 层次减少 24.22%</div>
<p>使用静态 medium 掩码，Fn = 1，Bn = 0。复用步仍执行首层、输出头和调度器。层调用次数的降幅不能直接当作 E2E 收益，VAE 解码等阶段仍要执行。</p>

<a name="performance"></a>

## 5. 性能数据 · Instruct-Distil

<p>以下仅为 Ascend 950DT 四卡、1024 × 1024 文生图历史实测，不含 AR 改写或条件图编码。Base 和 Instruct 未做同条件测速。</p>



<a name="perf"></a>

<h3>5.1　优化梯度 · 端到端节省 647.18 ms</h3>




<p>单场景历史实测。各行继承上一行配置，时延取 P50，单位 ms。绿色条以首行 E2E 为满刻度。显存为四卡中最大的 PyTorch NPU 分配器保留峰值。</p>


<div><table>
<tr><th scope="col">新增变化</th><th scope="col">DiT</th><th scope="col">VAE</th><th scope="col">E2E</th><th scope="col">相邻降幅</th><th scope="col">显存 GiB</th></tr>
<tr><td>BF16 TP4 · 算子回退</td><td>1286.79</td><td>544.49</td><td><div>1875.98</div></td><td>基线</td><td>53.41</td></tr>
<tr><td>离线 W8A8 MXFP8</td><td>997.98</td><td>544.22</td><td><div>1587.00</div></td><td>15.40%</td><td>36.33</td></tr>
<tr><td>恢复 2D RoPE</td><td>956.32</td><td>544.22</td><td><div>1542.34</div></td><td>2.81%</td><td>36.33</td></tr>
<tr><td>恢复融合 RMSNorm</td><td>879.61</td><td>544.17</td><td><div>1466.13</div></td><td>4.94%</td><td>36.33</td></tr>
<tr><td>四卡 VAE 切片 + Mesh</td><td>872.48</td><td>335.42</td><td><div>1251.13</div></td><td>14.66%</td><td>25.83</td></tr>
<tr><td>切换纯 SP4</td><td>852.71</td><td>331.52</td><td><div>1228.80</div></td><td>1.78%</td><td>89.11</td></tr>
</table></div>
<p>基线使用算子回退版本。融合 RMSNorm 一项同时恢复 Q/K、层输入和 Attention 后三处实现。量化使用 msModelSlim 离线生成的 MXFP8 权重，参考 <a href="https://github.com/vllm-project/vllm-omni/pull/2979">Omni PR #2979</a>。</p>


<div>VAE 切片与 AllGather Mesh 同时启用。固定 HCCL_ALGO=allgather:mesh 后，单独启用切片使 E2E 从 1461.24 降至 1251.13 ms，降幅 14.38%。该通信配置用于避开测试环境中默认 AllGather 路径的超时。</div>


<a name="cases"></a>

<h3>5.2　五场景 Cache-DiT 对照</h3>




<p>两组均使用 MXFP8、纯 SP4、四卡 VAE 切片和 AllGather Mesh。箭头从关闭 Cache-DiT 指向开启 Cache-DiT，时延单位 ms。这里使用各场景关闭 Cache-DiT 时的基线，不与上表累计。</p>


<div><table>
<tr><th scope="col">场景</th><th scope="col">DiT P50</th><th scope="col">降幅</th><th scope="col">E2E P50</th><th scope="col">降幅</th><th scope="col">PSNR</th></tr>
<tr><td> 山谷风光 </td><td> 879.58 → 673.35 </td><td> 23.45% </td><td> 1267.09 → 1063.28 </td><td> 16.08% </td><td> 30.27 dB </td></tr>
<tr><td> 人物肖像 </td><td> 883.28 → 672.93 </td><td> 23.81% </td><td> 1273.01 → 1058.46 </td><td> 16.85% </td><td> 36.93 dB </td></tr>
<tr><td> 英文招牌 </td><td> 872.20 → 671.65 </td><td> 22.99% </td><td> 1254.37 → 1050.59 </td><td> 16.25% </td><td> 34.56 dB </td></tr>
<tr><td> 几何物体构图 </td><td> 875.62 → 674.08 </td><td> 23.02% </td><td> 1260.27 → 1061.85 </td><td> 15.74% </td><td> 42.72 dB </td></tr>
<tr><td> 中文水墨插画 </td><td> 882.48 → 672.81 </td><td> 23.76% </td><td> 1262.40 → 1071.91 </td><td> 15.09% </td><td> 38.28 dB </td></tr>
</table></div>
<p>人物肖像的端到端降幅最大。山谷风光的 PSNR 最低，适合优先复核细节。PSNR 比较每组首个正式请求与相同 seed 下关闭 Cache-DiT 所得图像的像素差异，无法单独判断语义或文字准确性。</p>




<a name="cache-method"></a>

<h4>5.2.1　复核口径</h4>




<p>两轮均为 1024 × 1024、8 步、batch 1、seed 42、guidance 2.5。每种配置每个提示词预热 2 次，计时 10 次。DiT 与 VAE 分段同步设备，取各段四卡最大耗时。E2E 从 generate 调用至返回图像，包含框架开销。多场景共 100 个正式请求，逐卡核对了各步执行层数。</p>


<p>配置来自 Instruct-Distil 检查点。核对 vLLM-Omni a72de0985 的 8 个模型源文件与运行容器文件摘要。性能数字来自既有四卡记录，本次未重跑推理。<a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/pipeline_hunyuan_image3.py#L2332-L2400">逐步执行入口</a> · <a href="#path">返回生成路径 ↑</a></p>

<a name="refs"></a>

## 6. 参考资料

<p><a href="https://huggingface.co/tencent/HunyuanImage-3.0">Base</a> · <a href="https://huggingface.co/tencent/HunyuanImage-3.0-Instruct">Instruct</a> · <a href="https://huggingface.co/tencent/HunyuanImage-3.0-Instruct/blob/2ec2c78bee7d4b94157341fba86c4c2c7b1858b2/config.json">固定版本配置</a> · <a href="https://huggingface.co/tencent/HunyuanImage-3.0-Instruct/blob/2ec2c78bee7d4b94157341fba86c4c2c7b1858b2/model.safetensors.index.json">权重索引</a></p>

<p><a href="https://huggingface.co/tencent/HunyuanImage-3.0-Instruct-Distil">蒸馏检查点</a> · <a href="https://github.com/Tencent-Hunyuan/HunyuanImage-3.0">模型实现</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/pipeline_hunyuan_image3.py#L1485-L1521">掩码构造</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/autoencoder.py#L145-L316">VAE</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/hunyuan_image3_transformer.py#L865-L891">旋转计算</a></p>
