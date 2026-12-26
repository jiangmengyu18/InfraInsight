[← 全部报告](README.md)

# MiniCPM-o 5.5

MiniCPM-o 5.5 以 35B-A3B MoE 处理交错的语音、画面和文本。每个 Unit 决定 Listen 或 Speak，Talker 与 Code2Wav 将可朗读内容逐段合成为 24 kHz 语音。

| 核心规格 | 配置 | 说明 |
| --- | --- | --- |
| [Thinker](#parameters) | **35B-A3B** | 总参数约 35B · 激活约 3B |
| [Hybrid Decoder](#layers) | **GDN + Full** | 逐层选择 Mixer |
| [Duplex Unit](#timeline) | **1 s · 16 kHz** | 单声道输入，可附画面 |
| [Streaming Speech](#wave) | **25 Hz → 24 kHz** | S3 Code → Waveform |

## 目录

- [0. 模型介绍与输入输出](#spec)
- [1. 整体架构与张量流](#path)
  - [1.1　Thinker-only 与 Speech-enabled](#architecture)
  - [1.2　模块参数与权重布局](#parameters)
  - [1.3　单个 Unit · 1 秒语音与 448 × 448 画面](#shapes)
- [2. 核心模块与推理机制](#modules)
  - [2.1　多模态输入与 Unit 追加](#slots)
    - [2.1.1　VisionEncoder · Patch 与网格合并](#vision)
    - [2.1.2　AudioEncoder · 流式音频编码](#audio)
    - [2.1.3　Audio Encoder · 当前块与历史 SDPA Mask](#audio-mask)
  - [2.2　Thinker · Qwen3.5 MoE 混合层](#layers)
  - [2.3　Linear Attention · Gated DeltaNet](#linear)
  - [2.4　Full Attention · Q/K 归一化与缓存](#full)
    - [2.4.1　Thinker · Full Attention 的 Prefill、Append 与 Decode](#mask)
  - [2.5　SparseMoE · 路由与专家合并](#routing)
  - [2.6　Canvas M-RoPE · 三轴坐标](#canvas)
  - [2.7　Listen 与 Speak · 决策入口](#decision)
  - [2.8　Function Calling · Spoken 与 Non-Spoken](#tools)
  - [2.9　Thinker → Talker · Spoken 对齐](#bridge)
  - [2.10　Talker · 单码本自回归生成](#talker)
    - [2.10.1　Talker · 条件与 Code 的因果 Mask](#talk-mask)
  - [2.11　Code2Wav · 因果声码器与分块输出](#wave)
- [3. 全双工会话推演](#variants)
  - [3.1　Unit 索引 · 连续聆听、发声与打断](#timeline)
    - [3.1.1　打断与回合边界](#interrupt)
  - [3.2　状态的读取、更新与释放](#cache)
- [4. 并行策略与数据流](#partition)
  - [4.1　双 H100 配置 · Stage 放置与交接](#parallel)
- [5. 参考资料](#refs)

<a name="spec"></a>

## 0. 模型介绍与输入输出

<p>同一会话持续接收音视频。模型可以先听，也可以在产生回答时继续接收下一组输入。启用工具后，模型通过不同的 Slot 分别生成朗读内容和工具事件。</p>


<div><table>
<tr><th>循环</th><th>输入</th><th>计算与输出</th><th>复用范围</th></tr>
<tr><td>输入 Unit</td><td>1 秒单声道 PCM16 [16000]，可附一张 RGB 图像 [H,W,3]</td><td>视觉、音频和控制标记组成一次追加的 Embeddings [S,D]</td><td>同一会话可连续追加多个 Unit</td></tr>
<tr><td>Thinker</td><td>新增位置 [S,D] 及历史状态</td><td>Prefill 之后按 token 决策与生成。Speak 可跨 Unit 延续同一轮回答</td><td>Full Attention KV、线性层的递归状态、Canvas 偏移</td></tr>
<tr><td>Talker</td><td>选中的文本 ID [N] 和对应语义向量 [N,D]</td><td>自回归生成一维 S3 Code 序列 [C]</td><td>一轮语音可消费多个 Unit</td></tr>
<tr><td>Code2Wav</td><td>新增 S3 Code、上次未消费的 Code</td><td>输出一维 24 kHz 波形 [L]，本次可为空</td><td>按请求保存 Flow、HiFT 和待处理 Code，最终提交后释放</td></tr>
</table></div>
<p>D 为 Thinker 隐藏宽度。S 含控制标记。N 为送入语音条件的 token 数，C 和 L 随生成进度变化。输入、生成与合成的时间轴没有一一对应关系。Thinker-only 在 Stage 0 交付文本，语音配置沿用同一 Stage 0，启用后两级。<a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/vllm_omni/model_executor/models/minicpmo_5_5/pipeline.py#L17-L64">Pipeline</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/recipes/OpenBMB/MiniCPM-o-5_5-H100.md#L8-L20">输入契约</a></p>


<p>本文以两个未合并 PR 的固定提交为依据，分析实时 Duplex 路径。35B-A3B 为官方标称规模。检查点配置与权重清单尚未核验，层数、专家数、Top-K 和文件大小保留为待核验项。算例使用源码公式及文中注明的假设输入。</p>

<a name="path"></a>

## 1. 整体架构与张量流

<a name="architecture"></a>

<h3>1.1　Thinker-only 与 Speech-enabled</h3>






<a name="cp-series"></a>

**图 01　MiniCPM-o 5.5 · 输入、生成与语音交付**

从 DuplexThinker 开始，沿两条输出分支查看哪些内容交给用户、哪些内容进入语音合成。

下层与关联图　[DuplexThinker · 展开 → DuplexThinker · Unit 追加与自回归输出](#cp-overview) · [Talker · 展开 → Talker · Spoken 条件与 Codec Decode](#cp-talker) · [Code2Wav · 展开 → Code2Wav · S3 Code 到 24 kHz 波形](#cp-wave)

正文与表格　[SpeechBridge → 2.9　Thinker → Talker · Spoken 对齐](#bridge) · [SlotParser → 2.8　Function Calling · Spoken 与 Non-Spoken](#tools)

[![图 01　MiniCPM-o 5.5 · 输入、生成与语音交付](../assets/graphs/cp-series.svg)](../assets/graphs/cp-series.svg)

Thinker-only 交付文本和会话事件。语音配置从同一份输出中筛选 Spoken 内容，按 Unit 传入 Talker。

[Mermaid 源码](../assets/graphs/cp-series.mmd)


<p>Frame、PCM 和 PromptIDs 是输入边界。UnitIDs 保留本次协议 token，UnitStates 表示按 token 对齐后的语义行。SlotParser 产生文本或工具事件，SpeechBridge 只取可朗读片段。语音交接以 Unit 为边界，Code2Wav 另按缓存中的 Code 数决定本次是否产生波形。</p>


<p>配置入口　<a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/vllm_omni/deploy/minicpmo_5_5.yaml">Thinker-only</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/vllm_omni/deploy/minicpmo_5_5_audio.yaml">Speech-enabled</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/vllm_omni/model_executor/models/minicpmo_5_5/pipeline.py#L17-L64">Stage 注册与继承</a></p>




<a name="parameters"></a>

<h3>1.2　模块参数与权重布局</h3>



返回关联图　[图 02 LMHead](#cp-overview) · [图 04 RMSNorm](#cp-stack) · [图 08 QKVProjection](#cp-attn) · [图 09 RoutedExperts](#cp-moe)


<p>下表列出未分片的逻辑矩阵，Linear 按 [输出宽度,输入宽度] 表示。模块名来自推理代码，磁盘键名、存储类型、分片和字节数需用实际文件确认。</p>


<div><table>
<tr><th>模块</th><th>逻辑权重 Shape</th><th>参数量或配置来源</th></tr>
<tr><td><a href="#layers">DecoderStack</a></td><td>Ld 层，每行 D 维</td><td>num_hidden_layers、hidden_size、layer_types</td></tr>
<tr><td><a href="#linear">GatedDeltaNet</a> · in_proj_qkvz</td><td>[2K+2Vg,D]</td><td>K = HkL × dk，Vg = Hv × dv</td></tr>
<tr><td>GatedDeltaNet · in_proj_ba</td><td>[2Hv,D]</td><td>每个 Value Head 两个控制量</td></tr>
<tr><td><a href="#full">Full Attention</a> · QKVProjection</td><td>[2dQ+2dK,D] 或 [dQ+2dK,D]</td><td>有门控时额外输出 dQ，dQ = Hq × d，dK = Hk × d</td></tr>
<tr><td><a href="#routing">MoE</a> · GateLinear</td><td>[E,D]</td><td>E × D，E = num_experts，Km = num_experts_per_tok</td></tr>
<tr><td>RoutedExperts · 每层逻辑堆叠</td><td>Gate 与 Up 各 [E,I,D]，Down [E,D,I]</td><td>3EID 个矩阵元素，I = moe_intermediate_size</td></tr>
<tr><td>SharedExpert · 可选</td><td>Gate 与 Up 各 [Is,D]，Down [D,Is]，额外门控 [1,D]</td><td>Is = shared_expert_intermediate_size，启用时 3IsD + D</td></tr>
<tr><td><a href="#bridge">Talker</a> · projector_semantic</td><td>[Dt,D]、[Dt,Dt]</td><td>两个 Linear 均有 Bias，Dt 为 Talker 宽度</td></tr>
<tr><td>Talker · emb_code 与 head_code</td><td>各 [Va,Dt]</td><td>Va = num_audio_tokens，当前连续语音实现要求 num_vq = 1</td></tr>
</table></div>
<p>Thinker 将 llm. 映射到 language_model.、vpm.vit_merger. 映射到 vit_merger.、resampler. 映射到 merger.，跳过 tts.。语音模型另行加载。<a href="https://github.com/vllm-project/vllm/blob/7ca7f413e93cf609e3149b2842974e38574b8099/vllm/model_executor/models/minicpmo5_5.py#L106-L171">权重映射</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/vllm_omni/model_executor/models/minicpmo_4_5/minicpmo_4_5_omni_tts.py#L1488-L1521">Talker 配置</a></p>




<a name="shapes"></a>

<h3>1.3　单个 Unit · 1 秒语音与 448 × 448 画面</h3>




<p>以单会话、无额外上下文裁剪为例。仅为演示长度计算，令 Mel 有效长度 M = 100、池化步长 p = 2、可朗读行数 N = 4。P 表示本次文本与协议位置数，不含单独列出的图像起止标记。</p>


<div><table>
<tr><th>张量</th><th>符号 shape</th><th>具体 shape</th><th>含义</th></tr>
<tr><td>PCM</td><td>[采样率 × 秒数]</td><td>[16000]</td><td>输入单声道 PCM16</td></tr>
<tr><td>VisionRows</td><td>[R,D]</td><td>[64,D]</td><td>32 × 32 个 Patch 合并为 8 × 8</td></tr>
<tr><td>AudioRows</td><td>[floor(ceil(M/2)/p),D]</td><td>[25,D]</td><td>先投影，再沿时间轴池化</td></tr>
<tr><td>UnitInput</td><td>[P+R+2+A,D]</td><td>[P+91,D]</td><td>64 个图像位置、2 个图像边界及 25 行音频</td></tr>
<tr><td>Positions</td><td>[3,S]</td><td>[3,P+91]</td><td>与 UnitInput 逐行对应</td></tr>
<tr><td>SpokenStates</td><td>[N,D]</td><td>[4,D]</td><td>仅取朗读内容对应的语义行</td></tr>
<tr><td>Condition</td><td>[N+1,Dt]</td><td>[5,Dt]</td><td>本轮尚未关闭，追加 AudioBOS</td></tr>
</table></div>
<p>去掉视频及其 Slot 后，纯音频示例为 [P′+25,D]。P′ 按实际模板重新计数。后续 Unit 只追加新位置，已处理的历史通过各层状态读取。</p>

<a name="modules"></a>

## 2. 核心模块与推理机制

<a name="slots"></a>

<h3>2.1　多模态输入与 Unit 追加</h3>



返回关联图　[图 02 SlotPack](#cp-overview)




<a name="cp-overview"></a>

**图 02　DuplexThinker · Unit 追加与自回归输出**

先看音视频如何进入同一序列，再沿 DecoderStack 查看逐层计算。

上层　[MiniCPM-o 5.5 · 输入、生成与语音交付 / DuplexThinker](#cp-series)

下层与关联图　[DecoderStack · 展开 → DecoderStack · 多层调用与输出选择](#cp-stack) · [AudioEncoder · 展开 → AudioEncoder · 流式 Mel 与历史 K/V](#cp-audio)

正文与表格　[VisionEncoder → 2.1.1　VisionEncoder · Patch 与网格合并](#vision) · [SlotPack → 2.1　多模态输入与 Unit 追加](#slots) · [Canvas → 2.6　Canvas M-RoPE · 三轴坐标](#canvas) · [UnitSampler → 2.7　Listen 与 Speak · 决策入口](#decision) · [LMHead → 1.2　模块参数与权重布局](#parameters)

[![图 02　DuplexThinker · Unit 追加与自回归输出](../assets/graphs/cp-overview.svg)](../assets/graphs/cp-overview.svg)

图中为带视频的 Unit。纯音频路径跳过 Frame。UnitStates 表示桥接使用的已对齐语义行。每个 Decode token 重新进入同一组层。

[Mermaid 源码](../assets/graphs/cp-overview.mmd)


<p>启用 Slot 协议时，Unit 标记之后依次放入可选的 Video Slot、Audio Slot 和待注入事件，末尾开启 AI Spoken Slot。普通输入文本可先于 Unit。图中的 PromptIDs 代表为本次追加准备的文本和标记，系统提示不会随每个 Unit 全量重发。<a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/vllm_omni/model_executor/models/minicpmo_5_5/duplex/stage0.py#L102-L166">Slot 插入顺序</a></p>




<a name="vision"></a>

<h4>2.1.1　VisionEncoder · Patch 与网格合并</h4>



返回关联图　[图 02 VisionEncoder](#cp-overview)


<p>实时帧按宽高比调整到约 448² 像素，边长对齐 56。Duplex 复用 MiniCPM-V 4.7 的视觉路径，Patch 边长 14，两次 2×2 合并。每个网格位置最终占一个 Thinker token。下面的数字只计图像本体和 image_start、image_end，外层 video slot 标记另计。</p>


<div><table>
<tr><th>输入宽×高</th><th>实际宽×高</th><th>Patch 网格 H×W</th><th>合并网格</th><th>图像向量</th><th>含图像边界</th></tr>
<tr><td>448×448</td><td>448×448</td><td>32×32</td><td>8×8</td><td>[64,D]</td><td>66</td></tr>
<tr><td>1280×720</td><td>616×336</td><td>24×44</td><td>6×11</td><td>[66,D]</td><td>68</td></tr>
</table></div>
<p><a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/vllm_omni/model_executor/models/minicpmo_5_5/duplex/plugin.py#L34-L46">实时网格</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/vllm_omni/model_executor/models/minicpmo_5_5/duplex/vision.py#L12-L27">图像打包</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/vllm_omni/model_executor/models/minicpmo_5_5/duplex/canvas.py#L33-L69">Canvas</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/tests/model_executor/models/minicpmo_5_5/test_duplex.py#L35-L36">网格测试</a></p>




<a name="audio"></a>

<h4>2.1.2　AudioEncoder · 流式音频编码</h4>



返回关联图　[图 03 MelProcessor / AvgPool1d](#cp-audio)




<a name="cp-audio"></a>

**图 03　AudioEncoder · 流式 Mel 与历史 K/V**

点击 MiniCPMWhisperEncoder，比较首次输入、历史命中和缓存重置时的可见范围。

上层　[DuplexThinker · Unit 追加与自回归输出 / AudioEncoder](#cp-overview)

正文与表格　[MiniCPMWhisperEncoder → 2.1.3　Audio Encoder · 当前块与历史 SDPA Mask](#audio-mask) · [MelProcessor → 2.1.2　AudioEncoder · 流式音频编码](#audio) · [AvgPool1d → 2.1.2　AudioEncoder · 流式音频编码](#audio)

[![图 03　AudioEncoder · 流式 Mel 与历史 K/V](../assets/graphs/cp-audio.svg)](../assets/graphs/cp-audio.svg)

<span>实线表示当前计算　<b>绿色虚线表示状态传递</b></span><br>AudioPast 表示单层历史 K 或 V。音频编码和 Thinker 使用不同的缓存。图示单请求流式路径。

[Mermaid 源码](../assets/graphs/cp-audio.mmd)


<p>Mel [1,F,M] 经 MiniCPMWhisperEncoder 得到 [1,Qa,Da]。不计额外上下文裁剪时，Qa = ceil(M/2)。MultiModalProjector 先映射到 [1,Qa,D]，再转置、AvgPool1d 和转置，得到 [1,floor(Qa/p),D]，p 取 audio_pool_step。F 为 Mel 通道数，Da 为音频隐藏宽度。首包与后续包的额外上下文可能改变有效长度。</p>


<p>每层缓存用 Pa 表示历史长度，Ha 为音频头数，da 为每头宽度。单请求流式路径在 Pa + Qa 达到位置表上限时先清空音频历史，Thinker 的会话历史独立维护。<a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/vllm_omni/model_executor/models/minicpmo_5_5/thinker.py#L31-L57">音频模块绑定</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/vllm_omni/model_executor/models/minicpmo_4_5/minicpmo_4_5_omni_llm.py#L3947-L4045">流式实现</a></p>




<a name="audio-mask"></a>

<h4>2.1.3　Audio Encoder · 当前块与历史 SDPA Mask</h4>



返回关联图　[图 03 MiniCPMWhisperEncoder](#cp-audio)




<a href="#cp-audio">↑ 返回架构图</a>

<details><summary>First Unit</summary>
<p><b>AudioQ</b> <code>[1,Ha,Qa,da]</code>　<b>AudioK / AudioV</b> <code>[1,Ha,Qa,da]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　Mel U1</p>


<p>单请求路径，音频历史为空。每个当前 Query 都能读取整个当前块。</p>


<a href="../assets/masks/cp-audio-audio-mask-1.svg"><img src="../assets/masks/cp-audio-audio-mask-1.svg" alt="Audio Encoder · SDPA · First Unit · 示例 8 × 8"></a>
</details>



<details><summary>Next Unit</summary>
<p><b>AudioQ</b> <code>[1,Ha,Qa,da]</code>　<b>AudioK / AudioV</b> <code>[1,Ha,Pa+Qa,da]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　Mel U1 → Mel U2</p>


<p>沿用上一块的 K/V。这里用等长示例表示两组卷积后的位置。</p>


<a href="../assets/masks/cp-audio-audio-mask-2.svg"><img src="../assets/masks/cp-audio-audio-mask-2.svg" alt="Audio Encoder · SDPA · Next Unit · 示例 8 × 16"></a>
</details>



<details><summary>Cache Reset</summary>
<p><b>AudioQ</b> <code>[1,Ha,Qa,da]</code>　<b>AudioK / AudioV</b> <code>[1,Ha,Qa,da]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　Mel U2</p>


<p>达到音频位置表上限后清空旧 K/V，本次仅保留当前块。</p>


<a href="../assets/masks/cp-audio-audio-mask-3.svg"><img src="../assets/masks/cp-audio-audio-mask-3.svg" alt="Audio Encoder · SDPA · Cache Reset · 示例 8 × 8"></a>
</details>




<p>单请求流式路径传入全零加性 Mask [1,1,Qa,Pa+Qa]，当前块内部双向可见。以下各图纵轴为 Query，横轴为 Key，颜色区分 Key 组，灰格表示不可见。格子展示压缩后的相对位置。</p>




<a name="layers"></a>

<h3>2.2　Thinker · Qwen3.5 MoE 混合层</h3>



返回关联图　[图 06 Select](#cp-mixer)




<a name="cp-stack"></a>

**图 04　DecoderStack · 多层调用与输出选择**

沿 DecoderLayer 查看层内计算，再对照最后一行与整段语义行的不同用途。

上层　[DuplexThinker · Unit 追加与自回归输出 / DecoderStack](#cp-overview)

下层与关联图　[DecoderLayer · 展开 → DecoderLayer · 混合层与两次残差](#cp-block)

正文与表格　[AlignRows → 2.9　Thinker → Talker · Spoken 对齐](#bridge) · [RMSNorm → 1.2　模块参数与权重布局](#parameters)

[![图 04　DecoderStack · 多层调用与输出选择](../assets/graphs/cp-stack.svg)](../assets/graphs/cp-stack.svg)

DecoderLayer 按 layer_types 重复 Ld 次。图中 S 表示本次调用的行数，Prefill 传入多行，逐 token Decode 通常只传入一行。选择与对齐在会话输出阶段完成。

[Mermaid 源码](../assets/graphs/cp-stack.mmd)




<a name="cp-block"></a>

**图 05　DecoderLayer · 混合层与两次残差**

点击 LayerMixer 查看两类层，点击 SparseMoE 查看相同的专家计算路径。

上层　[DecoderStack · 多层调用与输出选择 / DecoderLayer](#cp-stack)

下层与关联图　[LayerMixer · 展开 → LayerMixer · 按层配置二选一](#cp-mixer) · [SparseMoE · 展开 → SparseMoE · 路由分派与共享分支](#cp-moe)

[![图 05　DecoderLayer · 混合层与两次残差](../assets/graphs/cp-block.svg)](../assets/graphs/cp-block.svg)

每层固定选择一种 Mixer。Positions 只供 Full Attention 的 RoPE 使用。两类层都执行 SparseMoE。

[Mermaid 源码](../assets/graphs/cp-block.mmd)




<a name="cp-mixer"></a>

**图 06　LayerMixer · 按层配置二选一**

选择一类 Mixer，比较它读取的历史状态和输入坐标。

上层　[DecoderLayer · 混合层与两次残差 / LayerMixer](#cp-block)

下层与关联图　[GatedDeltaNet · 展开 → GatedDeltaNet · 卷积与递归状态](#cp-gdn) · [FullAttention · 展开 → Full Attention · Q/K 归一化、旋转与因果读取](#cp-attn)

正文与表格　[Select → 2.2　Thinker · Qwen3.5 MoE 混合层](#layers)

[![图 06　LayerMixer · 按层配置二选一](../assets/graphs/cp-mixer.svg)](../assets/graphs/cp-mixer.svg)

两条路径属于不同层。图中的 Select 表示配置选择，不对两路输出求和，也不按 token 路由。

[Mermaid 源码](../assets/graphs/cp-mixer.mmd)


<p>每层执行一次 Mixer 和一次 SparseMoE，分别将结果加回残差。线性层与 Full Attention 层的排列取自检查点，图中仅展开一次通用 DecoderLayer。图示将跨调用的输出对齐归入 AlignRows，UnitStates 汇总一整个 Unit 的交接结果，不代表单次 Prefill 就产生所有输出。</p>


<p><a href="https://github.com/vllm-project/vllm/blob/7ca7f413e93cf609e3149b2842974e38574b8099/vllm/model_executor/models/minicpmo5_5.py#L106-L171">Thinker 权重映射</a> · <a href="https://github.com/vllm-project/vllm/blob/7ca7f413e93cf609e3149b2842974e38574b8099/vllm/model_executor/models/qwen3_5.py#L138-L177">层类型</a> · <a href="https://github.com/vllm-project/vllm/blob/7ca7f413e93cf609e3149b2842974e38574b8099/vllm/model_executor/models/qwen3_next.py#L155-L280">MoE</a></p>




<a name="linear"></a>

<h3>2.3　Linear Attention · Gated DeltaNet</h3>



返回关联图　[图 07 GatedDeltaRule / CausalConv1d / GateParameters](#cp-gdn)




<a name="cp-gdn"></a>

**图 07　GatedDeltaNet · 卷积与递归状态**

从 ConvPast 与 DeltaPast 两个入口追踪历史如何影响当前输出。

上层　[LayerMixer · 按层配置二选一 / GatedDeltaNet](#cp-mixer)

正文与表格　[GatedDeltaRule → 2.3　Linear Attention · Gated DeltaNet](#linear) · [CausalConv1d → 2.3　Linear Attention · Gated DeltaNet](#linear) · [GateParameters → 2.3　Linear Attention · Gated DeltaNet](#linear)

[![图 07　GatedDeltaNet · 卷积与递归状态](../assets/graphs/cp-gdn.svg)](../assets/graphs/cp-gdn.svg)

<span>实线表示当前计算　<b>绿色虚线表示状态传递</b></span><br>绿色路径分别传入卷积历史与每头递归矩阵。当前调用更新这两组状态。K 和 Vg 表示线性层各自的全局通道宽度。

[Mermaid 源码](../assets/graphs/cp-gdn.mmd)


<p>InProjQKVZ 生成 Q、K、V 和门控 Z。Q、K、V 经过按通道的因果卷积，卷积核宽 k，历史保留 k−1 个位置。InProjBA 产生每个 Value Head 的更新与衰减参数。GatedDeltaRule 根据旧矩阵对当前 Key 的预测与当前 Value 的差，修正矩阵，再用 Query 读出结果。RMSNormGated 引入 Z，OutProj 恢复 D 维。</p>


<p>每个会话、每层的逻辑矩阵为 [Hv,dk,dv]，后端可转置或分片存储。Prefill 可以按块扫描，Decode 递推更新同一状态。该路径不需要显式构造序列长度平方的 FA Mask。<a href="https://github.com/vllm-project/vllm/blob/7ca7f413e93cf609e3149b2842974e38574b8099/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L970-L1085">投影与状态参数</a> · <a href="https://github.com/vllm-project/vllm/blob/7ca7f413e93cf609e3149b2842974e38574b8099/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L1684-L1780">执行路径</a></p>




<a name="full"></a>

<h3>2.4　Full Attention · Q/K 归一化与缓存</h3>






<a name="cp-attn"></a>

**图 08　Full Attention · Q/K 归一化、旋转与因果读取**

点击 Attention，切换首次 Prefill、下一 Unit 追加和单 token Decode。

上层　[LayerMixer · 按层配置二选一 / FullAttention](#cp-mixer)

正文与表格　[Attention → 2.4.1　Thinker · Full Attention 的 Prefill、Append 与 Decode](#mask) · [RoPE → 2.6　Canvas M-RoPE · 三轴坐标](#canvas) · [KVCache → 3.2　状态的读取、更新与释放](#cache) · [QKVProjection → 1.2　模块参数与权重布局](#parameters)

[![图 08　Full Attention · Q/K 归一化、旋转与因果读取](../assets/graphs/cp-attn.svg)](../assets/graphs/cp-attn.svg)

<span>实线表示当前计算　<b>绿色虚线表示状态传递</b></span><br>图示启用输出门控的逻辑路径。关闭门控时 QKVProjection 不产生 Gate，Attention 输出直接进入 OProj。PastKey 和 PastValue 按层独立保存。

[Mermaid 源码](../assets/graphs/cp-attn.mmd)


<p>Hq 和 Hk 分别表示 Query、KV 头数，d 为每头宽度。Q、K 先按头归一化，再按 Positions 旋转。V 保留内容。T 个历史位置与 S 个当前位置组成可读的 K/V 序列，各 Query 只读自己及之前的位置。启用 attn_output_gate 时按头拆出 Gate，在输出投影前执行 Sigmoid 和逐元素乘法。<a href="https://github.com/vllm-project/vllm/blob/7ca7f413e93cf609e3149b2842974e38574b8099/vllm/model_executor/models/qwen3_next.py#L455-L506">Q/K、旋转与输出门控</a></p>




<a name="mask"></a>

<h4>2.4.1　Thinker · Full Attention 的 Prefill、Append 与 Decode</h4>



返回关联图　[图 08 Attention](#cp-attn)




<a href="#cp-attn">↑ 返回架构图</a>

<details><summary>First Prefill</summary>
<p><b>RotQ</b> <code>[S1,Hq,d]</code>　<b>VisibleKey / VisibleValue</b> <code>[S1,Hk,d]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　Prompt → Unit U1 → Video U1 → Audio U1 → SpokenStart U1</p>


<p>仅展示一次冷启动追加。Prompt 后按 Unit、Video、Audio、SpokenStart 排列。各模态边界并入对应组。</p>


<a href="../assets/masks/cp-attn-mask-1.svg"><img src="../assets/masks/cp-attn-mask-1.svg" alt="Thinker · Full Attention · First Prefill · 示例 24 × 24"></a>
</details>



<details><summary>Append U2</summary>
<p><b>RotQ</b> <code>[S2,Hq,d]</code>　<b>VisibleKey / VisibleValue</b> <code>[T+S2,Hk,d]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　Prompt → Unit U1 → Video U1 → Audio U1 → SpokenStart U1 → Reply U1 → Unit U2 → Video U2 → Audio U2 → SpokenStart U2</p>


<p>U1 及已写入的回答构成历史 T。U2 的图像位置即使共享时间坐标，仍遵循因果顺序。</p>


<a href="../assets/masks/cp-attn-mask-2.svg"><img src="../assets/masks/cp-attn-mask-2.svg" alt="Thinker · Full Attention · Append U2 · 示例 19 × 46"></a>
</details>



<details><summary>Decode U2</summary>
<p><b>RotQ</b> <code>[1,Hq,d]</code>　<b>VisibleKey / VisibleValue</b> <code>[T+S2+1,Hk,d]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　Prompt → Unit U1 → Video U1 → Audio U1 → SpokenStart U1 → Reply U1 → Unit U2 → Video U2 → Audio U2 → SpokenStart U2 → Decode</p>


<p>本次只查询一个位置。Key 包括已写入的历史、U2 输入和本次 Decode 位置。</p>


<a href="../assets/masks/cp-attn-mask-3.svg"><img src="../assets/masks/cp-attn-mask-3.svg" alt="Thinker · Full Attention · Decode U2 · 示例 1 × 47"></a>
</details>




<p>按标准因果路径推演。U1、U2 表示两次输入。图中分别将示例的 64 个视觉位置与 25 个音频位置缩为 12 格和 5 格，协议边界并入相邻组。S1、S2 表示实际追加长度，T 含 U1 及写入缓存的回复。此处描述逻辑可见性，不指定底层内核。</p>




<a name="routing"></a>

<h3>2.5　SparseMoE · 路由与专家合并</h3>



返回关联图　[图 09 TopKRouter / SharedExpert](#cp-moe)




<a name="cp-moe"></a>

**图 09　SparseMoE · 路由分派与共享分支**

从 RouterLogits 追踪 TopKRouter 的两项输出，再看专家结果如何与共享分支相加。

上层　[DecoderLayer · 混合层与两次残差 / SparseMoE](#cp-block)

正文与表格　[TopKRouter → 2.5　SparseMoE · 路由与专家合并](#routing) · [RoutedExperts → 1.2　模块参数与权重布局](#parameters) · [SharedExpert → 2.5　SparseMoE · 路由与专家合并](#routing)

[![图 09　SparseMoE · 路由分派与共享分支](../assets/graphs/cp-moe.svg)](../assets/graphs/cp-moe.svg)

图示逻辑计算与可选 Shared Expert。TopK 输出中的专家编号用于分派，权重用于归并。实际实现可融合多个算子。

[Mermaid 源码](../assets/graphs/cp-moe.mmd)


<p>每个 token 经 GateLinear 产生 E 个分数，TopKRouter 选取 Km 项。逻辑分派数是 S × Km，同一 token 的专家输出按权重求和。norm_topk_prob 控制入选权重的归一化。若 Is 大于 0，另有 1 个 Shared Expert 对全部位置计算，使用独立门控。专家分片方式不能从 TP2 单独确定。<a href="https://github.com/vllm-project/vllm/blob/7ca7f413e93cf609e3149b2842974e38574b8099/vllm/model_executor/models/qwen3_next.py#L155-L280">门控与 FusedMoE 参数</a></p>




<a name="canvas"></a>

<h3>2.6　Canvas M-RoPE · 三轴坐标</h3>



返回关联图　[图 02 Canvas](#cp-overview) · [图 08 RoPE](#cp-attn)


<p>Canvas 为追加的 S 个位置生成 [3,S] 坐标。设图像起点为 b，网格位置 (i,j) 取 (b,b+i,b+j)。下一普通位置从 b+max(Hg,Wg)+1 起算。8×8 示例占 66 个物理位置，坐标只前进 9。后续 Decode 通过 delta 修正坐标，物理缓存仍按 token 追加。坐标相同不意味着互相可见。</p>


<p>1280 × 720 的例子中，图像本体为 6 × 11，连边界占 68 个位置，下一普通位置从 b + 12 起算。若此次图像之前 delta 为零，图像之后为 −56。<a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/vllm_omni/model_executor/models/minicpmo_5_5/duplex/canvas.py#L33-L69">坐标构造与切片</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/vllm_omni/model_executor/models/minicpmo_5_5/thinker.py#L146-L180">增量追加</a></p>




<a name="decision"></a>

<h3>2.7　Listen 与 Speak · 决策入口</h3>



返回关联图　[图 02 UnitSampler](#cp-overview)


<p>默认工具采样路径取 Listen 和 Speak 两项 Logits，在这两项上做 Softmax。当 P(Speak) 严格大于 0.3 时选择 Speak，相等时选择 Listen。阈值及 binary_sample 模式可配置。未启用工具的普通批次可走复用的 4.5 采样逻辑。<a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/vllm_omni/model_executor/models/minicpmo_5_5/thinker.py#L182-L209">采样分支</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/vllm_omni/model_executor/models/minicpmo_5_5/duplex/config.py#L11-L29">默认参数</a></p>




<a name="tools"></a>

<h3>2.8　Function Calling · Spoken 与 Non-Spoken</h3>



返回关联图　[图 01 SlotParser](#cp-series)


<div><table>
<tr><th>动作</th><th>Spoken Slot</th><th>Non-Spoken Slot</th></tr>
<tr><td>Listen</td><td>结束朗读槽</td><td>可生成工具相关内容，默认预算 45</td></tr>
<tr><td>Speak</td><td>生成可朗读内容，默认 max_new_speak_tokens_per_chunk 为 20</td><td>可继续生成工具内容，默认预算 25</td></tr>
</table></div>
<p>两槽按顺序生成，预算包含协议处理约束。Non-Spoken 内容不会被直接读出。将文本交给 Talker 前，桥接函数定位本 Unit 的 Spoken 边界，避免重复提交上一轮文本。<a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/vllm_omni/model_executor/models/minicpmo_5_5/duplex/stage0.py#L112-L135">Slot 顺序</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/vllm_omni/model_executor/models/minicpmo_5_5/duplex/sampling.py#L94-L105">采样</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/vllm_omni/model_executor/models/minicpmo_5_5/duplex/tool_sampling.py#L32-L54">工具控制</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/vllm_omni/model_executor/stage_input_processors/minicpmo_5_5.py#L10-L26">过滤</a></p>


<p>Listen 可以关闭 Spoken 后继续产生 Non-Spoken 内容。Speak 达到当前预算时先结束当前 Chunk，是否结束整轮另由 turn_eos 表示。表内预算是采样控制参数，包含协议边界处理，不能直接换算为朗读字数。</p>




<a name="bridge"></a>

<h3>2.9　Thinker → Talker · Spoken 对齐</h3>



返回关联图　[图 01 SpeechBridge](#cp-series) · [图 04 AlignRows](#cp-stack) · [图 10 Concat / Normalize](#cp-talker)


<p>SpeechBridge 在本次 Unit 内定位 Spoken 结束标记，截取要交接的 SpokenIDs [N] 和对应的 SpokenStates [N,D]。对历史回复重复出现的控制标记，搜索从当前片段边界开始。<a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/vllm_omni/model_executor/stage_input_processors/minicpmo_4_5_omni.py#L1230-L1350">行对齐与边界搜索</a></p>


<p>同一位置的文本 Embedding 与语义投影相加，后者在 normalize_projected_hidden 开启时执行 L2 归一化。普通 Unit 追加 AudioBOS，关闭文本时在 AudioBOS 前插入 TextEOS。仅冲刷已有语音时可以只提供 AudioBOS。<a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/vllm_omni/model_executor/stage_input_processors/minicpmo_4_5_omni.py#L1555-L1575">条件长度</a></p>




<a name="talker"></a>

<h3>2.10　Talker · 单码本自回归生成</h3>



返回关联图　[图 10 Sample](#cp-talker)




<a name="cp-talker"></a>

**图 10　Talker · Spoken 条件与 Codec Decode**

从 SpokenIDs 和 SpokenStates 两路输入开始，点击 LlamaModel 查看语音序列的因果边界。

上层　[MiniCPM-o 5.5 · 输入、生成与语音交付 / Talker](#cp-series)

正文与表格　[LlamaModel → 2.10.1　Talker · 条件与 Code 的因果 Mask](#talk-mask) · [Concat → 2.9　Thinker → Talker · Spoken 对齐](#bridge) · [Normalize → 2.9　Thinker → Talker · Spoken 对齐](#bridge) · [Sample → 2.10　Talker · 单码本自回归生成](#talker)

[![图 10　Talker · Spoken 条件与 Codec Decode](../assets/graphs/cp-talker.svg)](../assets/graphs/cp-talker.svg)

<span>实线表示当前计算　<b>绿色虚线表示状态传递</b></span><br>图示文本尚未关闭、N 大于零的流式条件。Talker 循环读取自身生成的 Code，直至当前 Unit 交付或本轮结束。

[Mermaid 源码](../assets/graphs/cp-talker.mmd)


<p>LlamaModel 将当前条件写入自己的上下文，随后每次读取新 Code 的 Embedding 并预测下一项。图中的 PreviousCodes 表示已确认的 Code 历史，正常 Decode 不会逐次重算全部历史。开启 sliding_recompute 时，窗口重建按上一组条件、已确认的 Code Embedding、当前条件的顺序拼接，不能越过回合边界。<a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/vllm_omni/model_executor/models/minicpmo_4_5/minicpmo_4_5_omni_tts.py#L1592-L1733">重建条件</a></p>




<a name="talk-mask"></a>

<h4>2.10.1　Talker · 条件与 Code 的因果 Mask</h4>



返回关联图　[图 10 LlamaModel](#cp-talker)




<a href="#cp-talker">↑ 返回架构图</a>

<details><summary>Condition Prefill</summary>
<p><b>TalkerQ</b> <code>[5,Htq,dt]</code>　<b>TalkerK / TalkerV</b> <code>[5,Htk,dt]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　SpeechRows → AudioBOS</p>


<p>本轮初始条件示例。4 行文本与语义向量相加，再追加 AudioBOS。</p>


<a href="../assets/masks/cp-talker-talk-mask-1.svg"><img src="../assets/masks/cp-talker-talk-mask-1.svg" alt="Talker · Llama · Condition Prefill · 示例 5 × 5"></a>
</details>



<details><summary>Code Decode</summary>
<p><b>TalkerQ</b> <code>[1,Htq,dt]</code>　<b>TalkerK / TalkerV</b> <code>[12,Htk,dt]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　SpeechRows → AudioBOS → Codes → NextCode</p>


<p>6 个 Code 已进入历史，当前输入第 7 个 Code，用最后一行预测下一项。</p>


<a href="../assets/masks/cp-talker-talk-mask-2.svg"><img src="../assets/masks/cp-talker-talk-mask-2.svg" alt="Talker · Llama · Code Decode · 示例 1 × 12"></a>
</details>



<details><summary>Close Text</summary>
<p><b>TalkerQ</b> <code>[5,Htq,dt]</code>　<b>TalkerK / TalkerV</b> <code>[16,Htk,dt]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　SpeechRows → AudioBOS → Codes → NewSpeech → TextEOS → NewBOS</p>


<p>独立例子。沿用 5 行初始条件与 6 个已写入 Code，本次追加 3 行文本、TextEOS 和 AudioBOS。假定未发生窗口重建。</p>


<a href="../assets/masks/cp-talker-talk-mask-3.svg"><img src="../assets/masks/cp-talker-talk-mask-3.svg" alt="Talker · Llama · Close Text · 示例 5 × 16"></a>
</details>




<p>Htq、Htk 和 dt 为 Talker 的 Query 头数、KV 头数与头宽。这里采用单轮连续上下文示例。点击不同阶段比较条件行、已确认 Code 和关闭文本时的边界标记。</p>




<a name="wave"></a>

<h3>2.11　Code2Wav · 因果声码器与分块输出</h3>



返回关联图　[图 11 Window / Flow / CausalHiFT / PadLeft](#cp-wave)




<a name="cp-wave"></a>

**图 11　Code2Wav · S3 Code 到 24 kHz 波形**

沿 Pending 查看新 Code 到达后何时能输出波形。

上层　[MiniCPM-o 5.5 · 输入、生成与语音交付 / Code2Wav](#cp-series)

正文与表格　[Window → 2.11　Code2Wav · 因果声码器与分块输出](#wave) · [Flow → 2.11　Code2Wav · 因果声码器与分块输出](#wave) · [CausalHiFT → 2.11　Code2Wav · 因果声码器与分块输出](#wave) · [PadLeft → 2.11　Code2Wav · 因果声码器与分块输出](#wave)

[![图 11　Code2Wav · S3 Code 到 24 kHz 波形](../assets/graphs/cp-wave.svg)](../assets/graphs/cp-wave.svg)

<span>实线表示当前计算　<b>绿色虚线表示状态传递</b></span><br>绿色路径表示同一请求未消费的 Code 和声码器历史。Flow 与 HiFT 各有独立状态，图中缓存用逻辑条目数表示。

[Mermaid 源码](../assets/graphs/cp-wave.mmd)


<p>Code2Wav 使用 Token2wav 的 10 步配置和因果 HiFT。每秒 25 个 S3 Code 对应 24,000 个采样点，平均每个 Code 960 个采样点。首次非末包阈值为 10 个待处理 Code，默认含 3 个静音前缀。后续按 25 + lookahead 个 Code 处理，保留 lookahead。非末包若有波形且不足一秒则左补零。末包排空剩余 Code。</p>


<p>Cp 为待处理 Code 数，Cw 为本次窗口大小，Fm 和 Tm 为中间 Mel 通道及长度。Nf、Nh 标识 Flow、HiFT 的缓存条目数量，内部张量布局由外部 Token2wav 实现决定。首次默认插入 3 个静音 Code，若已有 6 个新 Code 则共 9 个，非末包继续等待。再补 1 个后达到 10 个，触发一次解码尝试。一次尝试不保证立即产生有效语音。</p>


<p><a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/vllm_omni/model_executor/models/minicpmo_4_5/minicpmo_4_5_omni_tts.py#L1488-L1590">Talker 初始化与条件</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/vllm_omni/model_executor/models/minicpmo_5_5/code2wav.py#L35-L165">流式声码器</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/vllm_omni/deploy/minicpmo_5_5_audio.yaml">部署配置</a></p>

<a name="variants"></a>

## 3. 全双工会话推演

<a name="timeline"></a>

<h3>3.1　Unit 索引 · 连续聆听、发声与打断</h3>




<p>假设同一会话持续提供音频和画面，U3 开始回答，U5 收到显式打断事件。下表表示一条可能的执行序列。Listen、Speak 由采样决定，用户讲话与收到打断事件是两个不同条件。</p>


<div><table>
<tr><th>Unit</th><th>Thinker 输入与动作</th><th>Talker</th><th>Code2Wav</th><th>跨 Unit 状态</th></tr>
<tr><td>U1</td><td>首次追加，Listen</td><td>无朗读片段</td><td>无新 Code</td><td>建立音频历史、Canvas 与语言层状态</td></tr>
<tr><td>U2</td><td>追加新画面和音频，Listen</td><td>无朗读片段</td><td>保持空闲</td><td>复用 U1，继续写入新位置</td></tr>
<tr><td>U3</td><td>Speak，产生第一组 SpokenIDs</td><td>用 Condition 启动本轮生成</td><td>缓存新 Code，检查首次提交阈值</td><td>建立本轮 Talker 上下文和声码器状态</td></tr>
<tr><td>U4</td><td>继续接收输入，Speak</td><td>追加下一组条件或按配置重建窗口</td><td>读取 Pending 和两组声码器缓存</td><td>同轮确认的 Code 与后续输入并存</td></tr>
<tr><td>U5</td><td>显式打断，封闭上一 Unit，重新进入决策</td><td>终止旧回复的延续，下一轮单独建立条件</td><td>旧轮输出按请求与代次隔离</td><td>会话继续，不能把旧轮当作新轮前缀</td></tr>
</table></div>


<a name="interrupt"></a>

<h4>3.1.1　打断与回合边界</h4>




<p>常规追加路径中，已有音频 Unit 且收到 interruption 时，Stage 0 在旧 Unit 内补齐必要的 turn_eos，使用 Listen 替代尚未提交的语音终止标记，然后写入 unit_end。若回合已关闭则跳过重复的 turn_eos。若调度器显式下发 tail_rollback，则先按保留和撤回的 Unit 数重建尾部，必要时重新关闭最后保留的 Unit。客户端是否清空已收到的播放缓冲不由这段模型代码决定。<a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/vllm_omni/model_executor/models/minicpmo_4_5/duplex/stage0.py#L1029-L1046">收尾逻辑</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/vllm_omni/model_executor/models/minicpmo_4_5/duplex/stage0.py#L1226-L1396">尾部回滚</a></p>




<a name="cache"></a>

<h3>3.2　状态的读取、更新与释放</h3>



返回关联图　[图 08 KVCache](#cp-attn)


<div><table>
<tr><th>状态</th><th>读取方</th><th>更新与边界</th></tr>
<tr><td>AudioPast</td><td>流式 Whisper Encoder</td><td>追加卷积后的位置，达到位置上限时重置</td></tr>
<tr><td>Canvas.delta</td><td>下一次追加及 Decode</td><td>以物理位置加偏移生成三轴坐标</td></tr>
<tr><td>PastKey / PastValue</td><td>Thinker Full Attention</td><td>每层读取可见的会话历史，追加新 K/V</td></tr>
<tr><td>ConvPast / DeltaPast</td><td>GatedDeltaNet</td><td>更新卷积尾部和每头递归矩阵</td></tr>
<tr><td>Talker 条件与 Code</td><td>语音轮内的 LlamaModel</td><td>条件序号连续，重建时不能跨轮读取</td></tr>
<tr><td>Pending / FlowCache / HiFTCache</td><td>Code2Wav</td><td>同一请求保留，末包处理后移除本轮状态</td></tr>
</table></div>
<p><a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/vllm_omni/model_executor/models/minicpmo_5_5/code2wav.py#L149-L165">声码器请求状态</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/vllm_omni/model_executor/models/minicpmo_5_5/duplex/data_plane.py#L18-L74">工具事件与会话清理</a></p>

<a name="partition"></a>

## 4. 并行策略与数据流

<a name="parallel"></a>

<h3>4.1　双 H100 配置 · Stage 放置与交接</h3>




<div><table>
<tr><th>Stage</th><th>部署位置</th><th>配置上限</th><th>交接内容</th></tr>
<tr><td>0 · Thinker</td><td>GPU 0、1，TP2</td><td>max_model_len = 98304</td><td>文本、事件及 Spoken 对齐所需的语义行</td></tr>
<tr><td>1 · Talker</td><td>GPU 0</td><td>max_model_len = 4096</td><td>按 Unit 向共享内存连接器提交 S3 Code</td></tr>
<tr><td>2 · Code2Wav</td><td>GPU 1</td><td>max_model_len = 65536</td><td>交付 24 kHz 单声道波形</td></tr>
</table></div>
<p>以上是 Speech-enabled 示例。Thinker-only 只部署 Stage 0。TP2 下的列并行投影和行并行归并发生在 Thinker 内部。Stage 1 到 Stage 2 通过 SharedMemoryConnector 传递 Code，两个阶段分别维护自己的历史。配置上限是调度参数，不能据此推算权重大小或音频时长。该配方没有验证 NPU 路径。</p>

<a name="refs"></a>

## 5. 参考资料

<p>本文对应 <a href="https://github.com/vllm-project/vllm/pull/76852">vLLM #76852</a> 的 7ca7f413 和 <a href="https://github.com/vllm-project/vllm-omni/pull/12930">vLLM-Omni #12930</a> 的 9cafe9de。<a href="https://github.com/OpenBMB/MiniCPM-o/blob/main/README_zh.md">OpenBMB 官方说明</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/vllm_omni/deploy/minicpmo_5_5_audio.yaml">语音部署配置</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/9cafe9de8d42e2063d542103e3043deace4d03a0/vllm_omni/model_executor/models/minicpmo_5_5/code2wav.py#L36-L147">Token2wav 调用边界</a></p>


<p>源码基线固定为 7ca7f413 与 9cafe9de。尚未读取模型检查点，权重表仅列出运行时逻辑矩阵。外部声码器内部各层及具体权重文件待进一步核验。</p>
