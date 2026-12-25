[← 全部报告](README.md)

# LingBot-World v2

LingBot-World v2 根据首张图像、文本与相机轨迹生成可交互视频。每个 AR Block 生成 3 个 Latent Frame，执行 4 次 DMD 更新，默认另做一次 t=0 前向，把干净结果写入 KV Cache。

| 核心规格 | 配置 | 说明 |
| --- | --- | --- |
| [Transformer 参数量](#weight-summary) | **18.54B** | 含 Camera 分支 |
| [Dense Backbone](#layer-weights) | **40 Layers** | 40 Heads × 128 |
| [每个 AR Block](#dmd) | **4 + 1** | DMD Probe + Clean KV |
| [KV Window](#history) | **18 Latent Frame** | 9 Sink + 9 Recent |

## 目录

- [0. 模型介绍与输入输出](#spec)
- [1. 整体架构与张量流](#path)
  - [1.1　Stepwise · 从相机控制到视频交付](#architecture)
  - [1.2　模型参数与分模块权重分析](#core-weights)
    - [1.2.1　参数量与文件大小](#weight-summary)
    - [1.2.2　权重布局与逐层明细](#weights)
    - [1.2.3　Patch 与 Head 权重](#projection)
    - [1.2.4　Dense Backbone · 每层投影与相机参数](#layer-weights)
    - [1.2.5　Wan VAE · 时空卷积](#vae-weights)
  - [1.3　480×832 · 单个 Chunk 的 Shape 核算](#shape-example)
  - [1.4　CameraEncoder · 输入控制与 384 通道的来源](#trajectory)
  - [1.5　ARBlock · Timestep 与 KV 写回](#dmd)
- [2. 关键模块](#modules)
  - [2.1　ImageConditioning · 图像与全零输入](#condition)
  - [2.2　WorldTransformer · 条件分离与 Timestep](#time)
  - [2.3　LingBotAttentionBlock · 层内计算顺序](#residual)
  - [2.4　CameraModulation · 每层与每步的计算边界](#camera-mod)
  - [2.5　SelfAttention · 全头归一化与 RoPE](#position)
    - [2.5.1　FA Mask · SelfAttention · Attention](#mask)
  - [2.6　CrossAttention · 文本路径](#text)
    - [2.6.1　FA Mask · CrossAttention · Attention](#mask-cross)
- [3. 时间轴与状态管理](#variants)
  - [3.1　Chunk 索引 · 81 个 Video Frame 的源码推演](#history)
  - [3.2　WanDecoder · 连续解码与独立解码](#decoder)
- [4. 推理优化与成本](#optimization)
  - [4.1　NPU · Ulysses SP4 与宽度切分](#parallel)
  - [4.2　窗口上限、显存与 FLOP](#cost)
- [5. 验证与性能边界](#performance)
  - [5.1　短请求与首次窗口淘汰](#checks)
- [6. 参考资料](#refs)

<a name="spec"></a>

## 0. 模型介绍与输入输出

<p>分析 robbyant/lingbot-world-v2-14b-causal-fast-diffusers。Omni 的 LingBotWorldCausalDMDPipeline 将一次生成划分为连续的 AR Block。下文用 Chunk 指一个 AR Block。Camera 可在 Chunk 边界更新，当前 Chunk 内保持不变。</p>


<div><table>
<tr><th>入口</th><th>输入与调度</th><th>交付</th></tr>
<tr><td>Stepwise</td><td>FirstRGB、Prompt、轨迹或交互控制，同一请求跨 Chunk 推进</td><td>逐次返回 VideoRGB [f,H,W,3]，uint8 RGB，附带 chunk_index</td></tr>
<tr><td>Offline</td><td>给定完整轨迹，按序生成 CleanLatent</td><td>沿时间轴拼接再解码，默认 np 为 [1,F,H,W,3]，外层可封装 MP4</td></tr>
<tr><td>Latent 输出</td><td>指定 output_type=latent</td><td>跳过 WanDecoder，Stepwise 返回 [1,16,3,h,w]，Offline 为 [1,16,3N,h,w]</td></tr>
</table></div>
<p>有限请求的 Video Frame 数 F=9+12k，k≥0，N=k+1。H、W 需满足 VAE 和 Patch 对齐，面积不超过 480×832。下文使用 H=480、W=832、F=81、N=7，不假设固定播放帧率。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L1143-L1217">分辨率与长度约束 · 1143-1217</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L587-L605">离线输出 · 587-605</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L2390-L2468">逐 Chunk 返回 · 2390-2468</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/recipes/Robbyant/LingBot-World-2.0.md#L26-L60">轨迹与输入边界 · 26-60</a></div>

<a name="path"></a>

## 1. 整体架构与张量流

<a name="architecture"></a>

<h3>1.1　Stepwise · 从相机控制到视频交付</h3>






<a name="lb-series"></a>

**图 01　LingBot-World v2 · Stepwise 控制与逐 Chunk 交付**

480×832 示例 · First Chunk 交付 9 个 Video Frame，Subsequent Chunk 每次交付 12 个。

下层与关联图　[ARBlock · 展开 → ARBlock · 四次 Probe 与一次 Clean KV 提交](#lb-overview) · [CameraEncoder · 展开 → CameraEncoder · 从相机轨迹到像素射线](#lb-camera)

正文与表格　[ImageConditioning → 2.1　ImageConditioning · 图像与全零输入](#condition) · [UMT5 → 2.6　CrossAttention · 文本路径](#text) · [HistoryStore → 3.1　Chunk 索引 · 81 个 Video Frame 的源码推演](#history) · [WanDecoder → 3.2　WanDecoder · 连续解码与独立解码](#decoder) · [RGBPack → 3.2　WanDecoder · 连续解码与独立解码](#decoder)

[![图 01　LingBot-World v2 · Stepwise 控制与逐 Chunk 交付](../assets/graphs/lb-series.svg)](../assets/graphs/lb-series.svg)

黑色实线为常规路径　<span>蓝色虚线为 First Chunk</span>　<span>橙色虚线为 Subsequent Chunk</span>　<span>绿色虚线表示状态传递</span><br>按 Stepwise 稳态路径展示，First Chunk 初始化会话，随后每个 Chunk 读取当前控制。ZeroRGB 表示条件编码器进入稳定状态前追加的零画面。HistoryKV 由上一次提交产生，FeatureState 由上一轮 VAE 解码保留。两者生命周期均止于会话结束。

[Mermaid 源码](../assets/graphs/lb-series.mmd)




<a name="core-weights"></a>

<h3>1.2　模型参数与分模块权重分析</h3>






<a name="weight-summary"></a>

<h4>1.2.1　参数量与文件大小</h4>




<div><table>
<tr><th>模型 / 模块</th><th>参数量</th><th>原始文件（精度 / 分片数 / 张量数 / 权重大小）</th><th>量化文件（精度 / 分片数 / 张量数 / 权重大小）</th></tr>
<tr><td>Transformer</td><td>18.54B</td><td>F32 / 8 / 1421 / 69.08 GiB</td><td>—</td></tr>
<tr><td>Text Encoder</td><td>5.68B</td><td>BF16 / 3 / 242 / 10.58 GiB</td><td>—</td></tr>
<tr><td>Wan VAE</td><td>0.13B</td><td>F32 / 1 / 194 / 0.47 GiB</td><td>—</td></tr>
</table></div>
<p>14B 是模型标识中的规模名。Transformer 的 1421 个 FP32 张量共 18,544,332,864 个元素。逐层 cam_*、入口 patch_embedding_wancamctrl 和 c2ws_* 合计 4,255,431,680 个，扣除这些项后约 14.29B。这里按键名拆分，不能由模型名直接估算显存。</p>




<a name="weights"></a>

<h4>1.2.2　权重布局与逐层明细</h4>



[在线查询完整权重](https://jiangmengyu18.github.io/InfraInsight/reports/LingBot-World-v2.html#weights)


<p>按 safetensors 文件头统计。文件大小包括头部，单张量大小只计数据区。下表的 * 匹配层号，线性层按 [输出维,输入维] 标注，打包矩阵另列逻辑轴序。</p>




<a name="projection"></a>

<h4>1.2.3　Patch 与 Head 权重</h4>



返回关联图　[图 04 Conv3d / CameraLinear / Head](#lb-transformer)



<div><table><thead><tr><th>图中算子</th><th>检查点权重名</th><th>逻辑 Shape</th><th>文件 Shape · 类型 · 大小</th><th>数量</th></tr></thead><tbody>
<tr><td><a href="#lb-transformer">Conv3d</a></td><td><code>patch_embedding.weight</code></td><td>[5120,36,1,2,2]</td><td>[5120,36,1,2,2] · F32 · 2.8125 MiB</td><td>1</td></tr>
<tr><td><a href="#lb-transformer">CameraLinear</a></td><td><code>patch_embedding_wancamctrl.weight</code></td><td>[5120,1536]</td><td>[5120,1536] · F32 · 30 MiB</td><td>1</td></tr>
<tr><td><a href="#lb-transformer">TimeProjection</a></td><td><code>time_projection.*.weight</code></td><td>[30720,5120]</td><td>[30720,5120] · F32 · 600 MiB</td><td>1</td></tr>
<tr><td><a href="#lb-transformer">Head</a></td><td><code>head.head.weight</code></td><td>[64,5120]</td><td>[64,5120] · F32 · 1.25 MiB</td><td>1</td></tr>
</tbody></table></div>



<a name="layer-weights"></a>

<h4>1.2.4　Dense Backbone · 每层投影与相机参数</h4>



返回关联图　[图 05 上投影 / Linear](#lb-block) · [图 06 第一层 / InjectorLinear / ScaleLinear / ShiftLinear](#lb-mod) · [图 07 QKVLinear](#lb-attn) · [图 08 QueryLinear](#lb-cross)


<p>40 层均使用 Dense FFN。Self-Attention 的 Q、K、V 在文件中各为 [5120,5120]，运行时 QKVLinear 可合并投影。Cross-Attention 使用独立的文本 K、V。下表按单个矩阵统计。</p>



<div><table><thead><tr><th>图中算子</th><th>检查点权重名</th><th>逻辑 Shape</th><th>文件 Shape · 类型 · 大小</th><th>数量</th></tr></thead><tbody>
<tr><td><a href="#lb-attn">QKVLinear</a></td><td><code>blocks.*.self_attn.q.weight</code></td><td>[5120,5120]</td><td>[5120,5120] · F32 · 100 MiB</td><td>40</td></tr>
<tr><td><a href="#lb-attn">OutputLinear</a></td><td><code>blocks.*.self_attn.o.weight</code></td><td>[5120,5120]</td><td>[5120,5120] · F32 · 100 MiB</td><td>40</td></tr>
<tr><td><a href="#lb-cross">QueryLinear</a></td><td><code>blocks.*.cross_attn.q.weight</code></td><td>[5120,5120]</td><td>[5120,5120] · F32 · 100 MiB</td><td>40</td></tr>
<tr><td><a href="#lb-cross">KeyLinear</a></td><td><code>blocks.*.cross_attn.k.weight</code></td><td>[5120,5120]</td><td>[5120,5120] · F32 · 100 MiB</td><td>40</td></tr>
<tr><td><a href="#lb-cross">ValueLinear</a></td><td><code>blocks.*.cross_attn.v.weight</code></td><td>[5120,5120]</td><td>[5120,5120] · F32 · 100 MiB</td><td>40</td></tr>
<tr><td><a href="#lb-block">Linear</a></td><td><code>blocks.*.ffn.*.weight</code></td><td>[13824,5120]</td><td>[13824,5120] · F32 · 270 MiB</td><td>40</td></tr>
<tr><td><a href="#lb-block">Linear</a></td><td><code>blocks.*.ffn.*.weight</code></td><td>[5120,13824]</td><td>[5120,13824] · F32 · 270 MiB</td><td>40</td></tr>
<tr><td><a href="#lb-mod">InjectorLinear</a></td><td><code>blocks.*.cam_injector_layer1.weight</code></td><td>[5120,5120]</td><td>[5120,5120] · F32 · 100 MiB</td><td>40</td></tr>
<tr><td><a href="#lb-mod">InjectorLinear</a></td><td><code>blocks.*.cam_injector_layer2.weight</code></td><td>[5120,5120]</td><td>[5120,5120] · F32 · 100 MiB</td><td>40</td></tr>
<tr><td><a href="#lb-mod">ScaleLinear</a></td><td><code>blocks.*.cam_scale_layer.weight</code></td><td>[5120,5120]</td><td>[5120,5120] · F32 · 100 MiB</td><td>40</td></tr>
<tr><td><a href="#lb-mod">ShiftLinear</a></td><td><code>blocks.*.cam_shift_layer.weight</code></td><td>[5120,5120]</td><td>[5120,5120] · F32 · 100 MiB</td><td>40</td></tr>
</tbody></table></div>



<a name="vae-weights"></a>

<h4>1.2.5　Wan VAE · 时空卷积</h4>





<div><table><thead><tr><th>图中算子</th><th>检查点权重名</th><th>逻辑 Shape</th><th>文件 Shape · 类型 · 大小</th><th>数量</th></tr></thead><tbody>
<tr><td><a href="#lb-series">ImageConditioning</a></td><td><code>encoder.conv_in.weight</code></td><td>[96,3,3,3,3]</td><td>[96,3,3,3,3] · F32 · 30.375 KiB</td><td>1</td></tr>
<tr><td><a href="#lb-series">ImageConditioning</a></td><td><code>encoder.conv_out.weight</code></td><td>[32,384,3,3,3]</td><td>[32,384,3,3,3] · F32 · 1.265625 MiB</td><td>1</td></tr>
<tr><td><a href="#lb-series">WanDecoder</a></td><td><code>decoder.conv_in.weight</code></td><td>[384,16,3,3,3]</td><td>[384,16,3,3,3] · F32 · 648 KiB</td><td>1</td></tr>
<tr><td><a href="#lb-series">WanDecoder</a></td><td><code>decoder.conv_out.weight</code></td><td>[3,96,3,3,3]</td><td>[3,96,3,3,3] · F32 · 30.375 KiB</td><td>1</td></tr>
</tbody></table></div>

<p>基础通道 96，通道倍率 [1,2,4,4]，每级配置 2 个残差块，时间下采样 [否,是,是]。编码器末端输出 32 个分布通道，取确定性模式得到 16 通道。卷积核末三轴为时间、高、宽。</p>




<a name="shape-example"></a>

<h3>1.3　480×832 · 单个 Chunk 的 Shape 核算</h3>




<div>h = H/8 = 60　·　w = W/8 = 104　·　M = hw/4 = 1560　·　S = 3M = 4680</div>
<div><table>
<tr><th>张量</th><th>符号 shape</th><th>计算与语义</th><th>具体 shape</th></tr>
<tr><td>FirstRGB</td><td>[1,3,1,H,W]</td><td>一次请求的初始画面</td><td>[1,3,1,480,832]</td></tr>
<tr><td>ImageCondition</td><td>[1,20,3,h,w]</td><td>4 通道 Mask + 16 通道图像条件</td><td>[1,20,3,60,104]</td></tr>
<tr><td>Noise</td><td>[1,16,3,h,w]</td><td>当前 Chunk 的初始噪声</td><td>[1,16,3,60,104]</td></tr>
<tr><td>CameraGrid</td><td>[1,6×8²,3,h,w]</td><td>像素射线按 8×8 折叠</td><td>[1,384,3,60,104]</td></tr>
<tr><td>ModelInput</td><td>[1,16+20,3,h,w]</td><td>沿通道拼接 CurrentSample 与 ImageCondition</td><td>[1,36,3,60,104]</td></tr>
<tr><td>BlockInput</td><td>[1,S,5120]</td><td>Conv3d Patch [1,2,2] 后展平</td><td>[1,4680,5120]</td></tr>
<tr><td>CameraPatches</td><td>[1,S,384×4]</td><td>相同网格，独立投影</td><td>[1,4680,1536]</td></tr>
<tr><td>PatchFlow</td><td>[1,S,16×4]</td><td>每位置预测四个网格点</td><td>[1,4680,64]</td></tr>
<tr><td>CleanLatent</td><td>[1,16,3,h,w]</td><td>第四次 FlowInversion 输出</td><td>[1,16,3,60,104]</td></tr>
<tr><td>VideoRGB</td><td>[f,H,W,3]</td><td>连续解码 First Chunk 为 9，Subsequent Chunk 为 12</td><td>[9,480,832,3] 或 [12,480,832,3]</td></tr>
</table></div>
<p>M 为单个 Latent Frame 的 Token 数。P 为候选历史位置数，K 为窗口裁剪后含当前 Chunk 的可见位置数。图中 HistoryKV 以 [K/V,层,位置,头,头维] 逻辑汇总，物理实现按层或 Page 持有。</p>




<a name="trajectory"></a>

<h3>1.4　CameraEncoder · 输入控制与 384 通道的来源</h3>



返回关联图　[图 02 PixelRays / PixelUnshuffle](#lb-camera)




<a name="lb-camera"></a>

**图 02　CameraEncoder · 从相机轨迹到像素射线**

每个像素 6 个分量，经 8×8 折叠后每个空间位置 384 维。

上层　[LingBot-World v2 · Stepwise 控制与逐 Chunk 交付 / CameraEncoder](#lb-series)

正文与表格　[PixelRays → 1.4　CameraEncoder · 输入控制与 384 通道的来源](#trajectory) · [PixelUnshuffle → 1.4　CameraEncoder · 输入控制与 384 通道的来源](#trajectory)

[![图 02　CameraEncoder · 从相机轨迹到像素射线](../assets/graphs/lb-camera.svg)](../assets/graphs/lb-camera.svg)

图中以对齐至 3 个 Latent Frame 的轨迹为输入。跨 Chunk 时额外的参考姿态用于计算相对变换，构造特征后去掉该位置。

[Mermaid 源码](../assets/graphs/lb-camera.mmd)


<p>Offline 的 poses.npy 为 [F,4,4]，intrinsics.npy 为 [F,4]。按请求截取轨迹并对齐到 3N 个 Latent Frame。实时控制也可直接提供对齐后的位姿。动作路径把前后移动、横向移动与视角变化积分为绝对姿态，跨 Chunk 延续上次位姿，再生成当前所需的轨迹。相机以首个坐标系为基准，再计算相邻姿态增量，依控制方式归一化平移。</p>


<p>虽然函数名为 build_plucker_embedding，文件中实际按 Origin、Direction 的顺序拼接。Origin 取相对位姿平移，Direction 由像素中心、内参和旋转矩阵得到并单位化。六通道中没有计算 Origin × Direction。PixelUnshuffle 将每个 8×8 邻域移入通道轴。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/camera.py#L398-L493">相对位姿与通道顺序 · 398-493</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/actions.py#L126-L191">控制量到位姿 · 126-191</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L578-L584">相机折叠 · 578-584</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L1463-L1540">轨迹对齐与锚点删除 · 1463-1540</a></div>


<a name="dmd"></a>

<h3>1.5　ARBlock · Timestep 与 KV 写回</h3>



返回关联图　[图 03 FlowInversion / ReNoise / SelectTimestep](#lb-overview)




<a name="lb-overview"></a>

**图 03　ARBlock · 四次 Probe 与一次 Clean KV 提交**

一个 Chunk 共用相同图像条件、文本和相机控制。图中回边区分重新加噪与最终写回。

上层　[LingBot-World v2 · Stepwise 控制与逐 Chunk 交付 / ARBlock](#lb-series)

下层与关联图　[WorldTransformer · 展开 → WorldTransformer · 四路输入与预测头](#lb-transformer)

正文与表格　[FlowInversion → 1.5　ARBlock · Timestep 与 KV 写回](#dmd) · [ReNoise → 1.5　ARBlock · Timestep 与 KV 写回](#dmd) · [SelectTimestep → 1.5　ARBlock · Timestep 与 KV 写回](#dmd)

[![图 03　ARBlock · 四次 Probe 与一次 Clean KV 提交](../assets/graphs/lb-overview.svg)](../assets/graphs/lb-overview.svg)

黑色实线为常规路径　<span>绿色虚线表示状态传递</span><br>默认路径。NextSample 只在前 3 次更新后反馈。第四次直接输出 CleanLatent，t=0 调用仅用于提交 CommittedKV。四次 Probe 与提交均调用同一个 WorldTransformer。

[Mermaid 源码](../assets/graphs/lb-overview.mmd)


<p>Schedule 的每行包含整数 Timestep、用于反演的 sigma 和用于加噪的 noise_sigma。默认 flow_shift=5，在 1000 点调度网格中取索引 0、250、500、750。索引与实际 Timestep 不同。整数化后可能重号，反演取最近的首个位置，加噪走 Scheduler 的索引选择。</p>


<div>Estimate = CurrentSample − σᵢ × Flow　·　NextSample = (1 − σ′ᵢ₊₁) × Estimate + σ′ᵢ₊₁ × FreshNoise</div>
<div><table>
<tr><th>调用</th><th>Transformer 输入</th><th>结果与副作用</th></tr>
<tr><td>Probe 1–3</td><td>当前样本与固定条件</td><td>计算 Estimate，在下一噪声水平重新加噪，保留已提交历史</td></tr>
<tr><td>Probe 4</td><td>最后一个带噪样本</td><td>直接交付 CleanLatent，无下一次加噪</td></tr>
<tr><td>默认 Commit</td><td>CleanLatent 与相同条件，t=0</td><td>重新执行 40 层，写回当前 Chunk 的 K/V，丢弃 Flow</td></tr>
<tr><td>可选 Reuse</td><td>第四次 Probe 的带噪输入</td><td>第四次已写回 K/V，Commit 只完成页面提交，可能改变后续画面</td></tr>
</table></div>
<p>First Chunk 和 Subsequent Chunk 默认都执行 Commit。有限请求预先生成整段 FP32 初始噪声，按时间取片，FreshNoise 使用同一 Generator。Stepwise 在 post_decode 中先提交再执行解码。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L213-L238">调度网格 · 213-238</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/dmd_block.py#L147-L227">预测与反演 · 147-227</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/dmd_block.py#L229-L312">提交与快照 · 229-312</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L2325-L2440">Stepwise 回调 · 2325-2440</a></div>

<a name="modules"></a>

## 2. 关键模块

<a name="condition"></a>

<h3>2.1　ImageConditioning · 图像与全零输入</h3>



返回关联图　[图 01 ImageConditioning](#lb-series)


<p>Offline 构造 [1,3,F,H,W]，首个 Video Frame 写入 FirstRGB，后续位置补零。Wan VAE 编码结果按通道做 (z−mean)/std。只有首个 Latent Frame 的 4 个 Mask 通道为 1，其余为 0。Stepwise 保存编码器的因果状态，ZeroRGB [1,3,4,H,W] 每次提供 4 个全零 Video Frame。First Chunk 先编码 FirstRGB，再处理 2 组 ZeroRGB。Subsequent Chunk 处理 3 组 ZeroRGB。在历史特征稳定前，不能把相同的零输入当成相同条件。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L1287-L1372">条件与稳定状态 · 1287-1372</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L1373-L1462">增量编码 · 1373-1462</a></div>


<a name="time"></a>

<h3>2.2　WorldTransformer · 条件分离与 Timestep</h3>



返回关联图　[图 04 TimeEmbedding](#lb-transformer) · [图 05 Modulation](#lb-block)




<a name="lb-transformer"></a>

**图 04　WorldTransformer · 四路输入与预测头**

每个 Chunk 的 3 个 Latent Frame 对应 4680 个位置。

上层　[ARBlock · 四次 Probe 与一次 Clean KV 提交 / WorldTransformer](#lb-overview)

下层与关联图　[LingBotAttentionBlock · 展开 → LingBotAttentionBlock · Camera 注入位置与三次残差](#lb-block)

正文与表格　[Conv3d → 1.2.3　Patch 与 Head 权重](#projection) · [CameraLinear → 1.2.3　Patch 与 Head 权重](#projection) · [Head → 1.2.3　Patch 与 Head 权重](#projection) · [TimeEmbedding → 2.2　WorldTransformer · 条件分离与 Timestep](#time) · [TextEmbedding → 2.6　CrossAttention · 文本路径](#text)

[![图 04　WorldTransformer · 四路输入与预测头](../assets/graphs/lb-transformer.svg)](../assets/graphs/lb-transformer.svg)

模型状态、Camera、Timestep 与文本分别投影。每层只读取本层的 HistoryKV。Head 把每个 Token 还原为 1 × 2 × 2 个位置的 16 通道预测。

[Mermaid 源码](../assets/graphs/lb-transformer.mmd)


<p>每个样本的 Timestep 广播到 3 个 Latent Frame，256 维正弦编码经 Linear、SiLU、Linear 得到 TimeFeatures [1,3,5120]。TimeProjection 经 SiLU 与 Linear 得到 30720 维，拆成 Self-Attention、FFN 各自的 Shift、Scale、Gate。Head 另读 TimeFeatures 调制最终预测。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/transformer.py#L1196-L1254">模块构造 · 1196-1254</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/transformer.py#L1501-L1556">时间投影与 Unpatchify · 1501-1556</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/transformer.py#L1587-L1668">视频与 Camera 投影 · 1587-1668</a></div>


<a name="residual"></a>

<h3>2.3　LingBotAttentionBlock · 层内计算顺序</h3>






<a name="lb-block"></a>

**图 05　LingBotAttentionBlock · Camera 注入位置与三次残差**

CameraStates 是 CrossAttention 的残差输入，CameraTokens 不增加视频序列长度。

上层　[WorldTransformer · 四路输入与预测头 / LingBotAttentionBlock](#lb-transformer)

下层与关联图　[SelfAttention · 展开 → SelfAttention · 当前 Query 与可见历史](#lb-attn) · [CameraModulation · 展开 → CameraModulation · 每层独立的 Scale 与 Shift](#lb-mod) · [CrossAttention · 展开 → CrossAttention · 文本 K/V 复用](#lb-cross)

正文与表格　[Modulation → 2.2　WorldTransformer · 条件分离与 Timestep](#time) · [上投影 / Linear → 1.2.4　Dense Backbone · 每层投影与相机参数](#layer-weights)

[![图 05　LingBotAttentionBlock · Camera 注入位置与三次残差](../assets/graphs/lb-block.svg)](../assets/graphs/lb-block.svg)

每层 Self-Attention 残差之后做 Camera 仿射，再执行 Cross-Attention 和 Dense FFN。TimeMod 的六组参数只调制 Self-Attention 和 FFN。

[Mermaid 源码](../assets/graphs/lb-block.mmd)


<p>BlockInput 经 LayerNorm、仿射调制和 Self-Attention，乘 Gate 后与原输入相加。Camera 调制只作用于这一残差结果。随后 Cross-Attention 读取文本，再经 Dense FFN 的 5120 → 13824 → 5120 投影，激活为 GELU 的 tanh 近似。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/transformer.py#L742-L819">层定义 · 742-819</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/transformer.py#L867-L930">三次残差 · 867-930</a></div>


<a name="camera-mod"></a>

<h3>2.4　CameraModulation · 每层与每步的计算边界</h3>






<a name="lb-mod"></a>

**图 06　CameraModulation · 每层独立的 Scale 与 Shift**

每层三处线性变换路径分别产生中间特征、Scale 和 Shift。

上层　[LingBotAttentionBlock · Camera 注入位置与三次残差 / CameraModulation](#lb-block)

正文与表格　[第一层 / InjectorLinear → 1.2.4　Dense Backbone · 每层投影与相机参数](#layer-weights) · [ScaleLinear → 1.2.4　Dense Backbone · 每层投影与相机参数](#layer-weights) · [ShiftLinear → 1.2.4　Dense Backbone · 每层投影与相机参数](#layer-weights)

[![图 06　CameraModulation · 每层独立的 Scale 与 Shift](../assets/graphs/lb-mod.svg)](../assets/graphs/lb-mod.svg)

CameraTokens 在同一个 AR Block 内保持固定。CameraParams 表示一对独立张量的逻辑布局，实际以二元组传递。

[Mermaid 源码](../assets/graphs/lb-mod.mmd)


<div>CameraStates = (1 + CameraScale) ⊙ SelfResidual + CameraShift</div>
<p>入口的相机投影与残差 MLP 在层循环外运行。每层另有独立的 InjectorLinear、ScaleLinear 和 ShiftLinear。固定相机的同一 Chunk 内可用 CameraModulationCache 复用每层的调制值。下一个 Chunk 重新准备，与视频 KV Cache 分开。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/transformer.py#L819-L827">Camera 调制 · 819-827</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/transformer.py#L1638-L1658">入口复用 · 1638-1658</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/transformer.py#L1740-L1789">逐层调用 · 1740-1789</a></div>


<a name="position"></a>

<h3>2.5　SelfAttention · 全头归一化与 RoPE</h3>



返回关联图　[图 07 RoPE](#lb-attn)




<a name="lb-attn"></a>

**图 07　SelfAttention · 当前 Query 与可见历史**

查询长度固定为 4680，窗口填满时 K=28080。

上层　[LingBotAttentionBlock · Camera 注入位置与三次残差 / SelfAttention](#lb-block)

正文与表格　[WindowKV → 3.1　Chunk 索引 · 81 个 Video Frame 的源码推演](#history) · [QKVLinear → 1.2.4　Dense Backbone · 每层投影与相机参数](#layer-weights) · [SelfAttention / Attention → 2.5.1　FA Mask · SelfAttention · Attention](#mask) · [RoPE → 2.5　SelfAttention · 全头归一化与 RoPE](#position)

[![图 07　SelfAttention · 当前 Query 与可见历史](../assets/graphs/lb-attn.svg)](../assets/graphs/lb-attn.svg)

单样本、单层全局视图。K 为包括当前 Chunk 的可见位置数。当前 K/V 在每个 Probe 都可见，只有提交前向将 LayerKV 持久化。

[Mermaid 源码](../assets/graphs/lb-attn.mmd)


<p>标准投影先在 5120 维上归一化 Q、K，再按 40 头、每头 128 维切分。RoPE 使用时间、高、宽坐标。时间坐标按 start_frame 取绝对位置，窗口淘汰不重置时间。一个 Chunk 内的 4680 个 Query 同时可见当前 Chunk，无逐 Token 三角遮罩。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/transformer.py#L487-L524">标准 QKV · 487-524</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/transformer.py#L525-L623">可见 K/V · 525-623</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/transformer.py#L1381-L1449">位置表 · 1381-1449</a></div>


<a name="mask"></a>

<h4>2.5.1　FA Mask · SelfAttention · Attention</h4>



返回关联图　[图 07 SelfAttention / Attention](#lb-attn)




<a href="#lb-attn">↑ 返回架构图</a>

<details><summary>First Chunk · C1 · DMD Probe 1–4</summary>
<p><b>RotatedQ</b> <code>[1,4680,40,128]</code>　<b>VisibleKV</b> <code>[1,4680,40,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　Chunk 1</p>


<p>没有历史，当前 3 个 Latent Frame 双向可见。四次预测共用同一历史，不提交。</p>


<a href="../assets/masks/lb-attn-mask-1.svg"><img src="../assets/masks/lb-attn-mask-1.svg" alt="SelfAttention · Attention · First Chunk · C1 · DMD Probe 1–4 · 示例 6 × 6"></a>
</details>



<details><summary>First Chunk · C1 · Clean KV</summary>
<p><b>RotatedQ</b> <code>[1,4680,40,128]</code>　<b>VisibleKV</b> <code>[1,4680,40,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　Chunk 1</p>


<p>没有历史，当前 3 个 Latent Frame 双向可见。t = 0 重新计算并提交本 Chunk 的 K/V。</p>


<a href="../assets/masks/lb-attn-mask-2.svg"><img src="../assets/masks/lb-attn-mask-2.svg" alt="SelfAttention · Attention · First Chunk · C1 · Clean KV · 示例 6 × 6"></a>
</details>



<details><summary>Subsequent Chunk · C2 · DMD Probe 1–4</summary>
<p><b>RotatedQ</b> <code>[1,4680,40,128]</code>　<b>VisibleKV</b> <code>[1,9360,40,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　Chunk 1 → Chunk 2</p>


<p>读取 C1 的 CommittedKV，当前 Chunk 内完整可见。四次预测共用同一历史，不提交。</p>


<a href="../assets/masks/lb-attn-mask-3.svg"><img src="../assets/masks/lb-attn-mask-3.svg" alt="SelfAttention · Attention · Subsequent Chunk · C2 · DMD Probe 1–4 · 示例 6 × 12"></a>
</details>



<details><summary>Subsequent Chunk · C2 · Clean KV</summary>
<p><b>RotatedQ</b> <code>[1,4680,40,128]</code>　<b>VisibleKV</b> <code>[1,9360,40,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　Chunk 1 → Chunk 2</p>


<p>读取 C1 的 CommittedKV，当前 Chunk 内完整可见。t = 0 重新计算并提交本 Chunk 的 K/V。</p>


<a href="../assets/masks/lb-attn-mask-4.svg"><img src="../assets/masks/lb-attn-mask-4.svg" alt="SelfAttention · Attention · Subsequent Chunk · C2 · Clean KV · 示例 6 × 12"></a>
</details>



<details><summary>满窗口 · C6 · DMD Probe 1–4</summary>
<p><b>RotatedQ</b> <code>[1,4680,40,128]</code>　<b>VisibleKV</b> <code>[1,28080,40,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　Chunk 1 → Chunk 2 → Chunk 3 → Chunk 4 → Chunk 5 → Chunk 6</p>


<p>18 个 Latent Frame 填满窗口，C1–C3 为 Sink。四次预测共用同一历史，不提交。</p>


<a href="../assets/masks/lb-attn-mask-5.svg"><img src="../assets/masks/lb-attn-mask-5.svg" alt="SelfAttention · Attention · 满窗口 · C6 · DMD Probe 1–4 · 示例 6 × 36"></a>
</details>



<details><summary>满窗口 · C6 · Clean KV</summary>
<p><b>RotatedQ</b> <code>[1,4680,40,128]</code>　<b>VisibleKV</b> <code>[1,28080,40,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　Chunk 1 → Chunk 2 → Chunk 3 → Chunk 4 → Chunk 5 → Chunk 6</p>


<p>18 个 Latent Frame 填满窗口，C1–C3 为 Sink。t = 0 重新计算并提交本 Chunk 的 K/V。</p>


<a href="../assets/masks/lb-attn-mask-6.svg"><img src="../assets/masks/lb-attn-mask-6.svg" alt="SelfAttention · Attention · 满窗口 · C6 · Clean KV · 示例 6 × 36"></a>
</details>



<details><summary>首次淘汰 · C7 · DMD Probe 1–4</summary>
<p><b>RotatedQ</b> <code>[1,4680,40,128]</code>　<b>VisibleKV</b> <code>[1,28080,40,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　Chunk 1 → Chunk 2 → Chunk 3 → Chunk 5 → Chunk 6 → Chunk 7</p>


<p>保留 C1–C3，移除 C4，再拼接 C5、C6 和当前 C7。四次预测共用同一历史，不提交。</p>


<a href="../assets/masks/lb-attn-mask-7.svg"><img src="../assets/masks/lb-attn-mask-7.svg" alt="SelfAttention · Attention · 首次淘汰 · C7 · DMD Probe 1–4 · 示例 6 × 36"></a>
</details>



<details><summary>首次淘汰 · C7 · Clean KV</summary>
<p><b>RotatedQ</b> <code>[1,4680,40,128]</code>　<b>VisibleKV</b> <code>[1,28080,40,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　Chunk 1 → Chunk 2 → Chunk 3 → Chunk 5 → Chunk 6 → Chunk 7</p>


<p>保留 C1–C3，移除 C4，再拼接 C5、C6 和当前 C7。t = 0 重新计算并提交本 Chunk 的 K/V。</p>


<a href="../assets/masks/lb-attn-mask-8.svg"><img src="../assets/masks/lb-attn-mask-8.svg" alt="SelfAttention · Attention · 首次淘汰 · C7 · Clean KV · 示例 6 × 36"></a>
</details>




<p>纵轴为 Query，横轴为 Key。蓝格可见，灰格不可见，数字为组内 Token 编号。每格代表一对示例 Token。Shape 按实际序列标注，图中序列按组压缩。长图可横向滚动，点击查看原图。</p>


<p>每个 Chunk 占 6 格，深线分隔 3 个 Latent Frame。每个 Latent Frame 的 1560 个位置缩为 2 格。淘汰的历史不再占列。对照<a href="#history">Chunk 索引</a>和<a href="#parallel">SP 分片</a>。</p>





<a name="text"></a>

<h3>2.6　CrossAttention · 文本路径</h3>



返回关联图　[图 01 UMT5](#lb-series) · [图 04 TextEmbedding](#lb-transformer) · [图 08 KeyLinear / ValueLinear](#lb-cross)




<a name="lb-cross"></a>

**图 08　CrossAttention · 文本 K/V 复用**

图中展示冷路径，文本长度 T 与视频长度 S 独立。

上层　[LingBotAttentionBlock · Camera 注入位置与三次残差 / CrossAttention](#lb-block)

正文与表格　[KeyLinear → 2.6　CrossAttention · 文本路径](#text) · [ValueLinear → 2.6　CrossAttention · 文本路径](#text) · [QueryLinear → 1.2.4　Dense Backbone · 每层投影与相机参数](#layer-weights) · [CrossAttention / Attention → 2.6.1　FA Mask · CrossAttention · Attention](#mask-cross)

[![图 08　CrossAttention · 文本 K/V 复用](../assets/graphs/lb-cross.svg)](../assets/graphs/lb-cross.svg)

CrossInput 只产生 Query。文本投影在冷路径生成，命中时可复用本层的 TextK 和 TextV。此处不加入视频历史。

[Mermaid 源码](../assets/graphs/lb-cross.mmd)


<p>UMT5 编码器有 24 层，PromptIDs 的长度为 T，默认上限 512。掩码清零无效位置。TextFeatures [1,T,4096] 经两层 Linear 和 GELU 转为 TextTokens [1,T,5120]。各层 TextK、TextV 逻辑 Shape 均为 [1,T,40,128]。Self-Attention 的 18 个 Latent Frame 窗口不占用文本位置。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L1671-L1723">Prompt 编码 · 1671-1723</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L1558-L1620">逐层文本投影 · 1558-1620</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/transformer.py#L709-L741">文本 K/V 命中 · 709-741</a></div>


<a name="mask-cross"></a>

<h4>2.6.1　FA Mask · CrossAttention · Attention</h4>



返回关联图　[图 08 CrossAttention / Attention](#lb-cross)




<a href="#lb-cross">↑ 返回架构图</a>

<details><summary>First Chunk · 投影</summary>
<p><b>QueryHeads</b> <code>[1,4680,40,128]</code>　<b>TextK / TextV</b> <code>[1,T,40,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　TextTokens</p>


<p>当前视频 Query 只读 T 个文本位置。冷路径计算并保存每层的 TextK、TextV。</p>


<a href="../assets/masks/lb-cross-mask-cross-1.svg"><img src="../assets/masks/lb-cross-mask-cross-1.svg" alt="CrossAttention · Attention · First Chunk · 投影 · 示例 6 × 4"></a>
</details>



<details><summary>Subsequent Chunk · 复用</summary>
<p><b>QueryHeads</b> <code>[1,4680,40,128]</code>　<b>TextK / TextV</b> <code>[1,T,40,128]</code>（K、V 各自）</p>


<p><b>Key 顺序</b>　TextTokens</p>


<p>以 C7 为例。文本缓存命中后仍执行 Attention，视频历史淘汰不影响文本序列。</p>


<a href="../assets/masks/lb-cross-mask-cross-2.svg"><img src="../assets/masks/lb-cross-mask-cross-2.svg" alt="CrossAttention · Attention · Subsequent Chunk · 复用 · 示例 6 × 4"></a>
</details>

<a name="variants"></a>

## 3. 时间轴与状态管理

<a name="history"></a>

<h3>3.1　Chunk 索引 · 81 个 Video Frame 的源码推演</h3>



返回关联图　[图 01 HistoryStore](#lb-series) · [图 07 WindowKV](#lb-attn)


<p>按默认连续窗口计算。最多容纳 18 个 Latent Frame，其中开头 9 个为 Sink，另 9 个为 Recent，包含当前 3 个。以下编号从 1 开始。第 7 个 Chunk 首次触发淘汰，保留 C1–C3、C5–C7。每次 Probe 读取同一已提交历史，不把同一 Chunk 连续追加四次。</p>


<div><table>
<tr><th>Chunk</th><th>输入历史</th><th>淘汰</th><th>可见与提交后的 Chunk</th><th>K（Token）</th><th>输出 Video Frame 编号</th></tr>
<tr><td>C1</td><td>—</td><td>—</td><td>C1</td><td>4680</td><td>1–9</td></tr>
<tr><td>C2</td><td>C1</td><td>—</td><td>C1, C2</td><td>9360</td><td>10–21</td></tr>
<tr><td>C3</td><td>C1–C2</td><td>—</td><td>C1, C2, C3</td><td>14040</td><td>22–33</td></tr>
<tr><td>C4</td><td>C1–C3</td><td>—</td><td>C1, C2, C3, C4</td><td>18720</td><td>34–45</td></tr>
<tr><td>C5</td><td>C1–C4</td><td>—</td><td>C1, C2, C3, C4, C5</td><td>23400</td><td>46–57</td></tr>
<tr><td>C6</td><td>C1–C5</td><td>—</td><td>C1, C2, C3, C4, C5, C6</td><td>28080</td><td>58–69</td></tr>
<tr><td>C7</td><td>C1–C6</td><td>C4</td><td>C1, C2, C3, C5, C6, C7</td><td>28080</td><td>70–81</td></tr>
</table></div>
<p>该表对应连续时间窗口，不含额外的检索策略。Offline 的连续存储实现通过 _update_cache 截取窗口，Stepwise 由分页管理器维护逻辑位置。First Chunk 快照若已启用且内容、模型版本和布局都匹配，可以恢复已提交历史，省下 First Chunk 的提交前向，仍要生成当前 CleanLatent。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/transformer.py#L325-L404">窗口截取与写回 · 325-404</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L877-L956">分页规格 · 877-956</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/dmd_block.py#L254-L312">首块快照 · 254-312</a></div>


<a name="decoder"></a>

<h3>3.2　WanDecoder · 连续解码与独立解码</h3>



返回关联图　[图 01 WanDecoder / RGBPack](#lb-series)


<div><table>
<tr><th>方式</th><th>First Chunk</th><th>Subsequent Chunk</th><th>7 个 Chunk</th></tr>
<tr><td>连续解码</td><td>3 个 Latent Frame → 1+2×4=9 个 Video Frame</td><td>复用 FeatureState，3×4=12 个 Video Frame</td><td>9+6×12=81</td></tr>
<tr><td>独立解码</td><td>重置时间状态，输出 9 个 Video Frame</td><td>每次重新起算，仍为 9 个 Video Frame</td><td>7×9=63，不适用连续交付公式</td></tr>
<tr><td>Offline 整段</td><td>拼接 21 个 Latent Frame 后统一解码</td><td>不逐 Chunk 返回像素</td><td>1+20×4=81</td></tr>
</table></div>
<p>解码前按 VAELatent=CleanLatent×std+mean 还原数值。FeatureState 表示不同卷积层的状态集合，图中 [B,C,Fc,hc,wc] 仅示意其中一层，未假定各层大小相同。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L1812-L1856">离线拼接 · 1812-1856</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L1984-L2050">像素输出 · 1984-2050</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L2442-L2453">连续与独立计数 · 2442-2453</a></div>

<a name="optimization"></a>

## 4. 推理优化与成本

<a name="parallel"></a>

<h3>4.1　NPU · Ulysses SP4 与宽度切分</h3>




<p>上游 a2_sp4 使用 4 卡 BF16、TP1、Ulysses SP4、Eager，Text Encoder 按模块卸载。每卡 1170 个位置和 40 个头，经 AllToAll 变为完整 4680 个位置与 10 个头，计算后做逆交换。WanDecoder 按宽度切分。a2_sp8 是独立配置，按 8 卡均分则为 585 个位置和 5 个本地 Attention 头。</p>


<p>lingbot_reuse_last_step_kv 是实例构造参数，默认关闭。开启后每个 Chunk 从 5 次降为 4 次 Transformer 前向。减少 20% 的调用不等于 E2E 时延减少 20%。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/deploy/lingbot_world_v2_stepwise.yaml#L160-L193">Ascend 部署 · 160-193</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/recipes/Robbyant/LingBot-World-2.0.md#L124-L151">A2 与写回选项 · 124-151</a></div>


<a name="cost"></a>

<h3>4.2　窗口上限、显存与 FLOP</h3>




<div><table>
<tr><th>项目</th><th>推导口径</th><th>数值</th></tr>
<tr><td>Self-Attention K/V</td><td>2×40 层×28080×5120×2 B</td><td>21.42 GiB，全局 BF16</td></tr>
<tr><td>SP4 理想均分</td><td>全局容量 ÷ 4</td><td>5.36 GiB/卡</td></tr>
<tr><td>单层 QK 与 AV</td><td>4×4680×28080×5120</td><td>2.69 TFLOP，窗口满</td></tr>
<tr><td>单层 Cross-Attention 核心</td><td>4×4680×512×5120</td><td>0.049 TFLOP</td></tr>
<tr><td>单层 Dense FFN</td><td>4×4680×5120×13824</td><td>1.325 TFLOP</td></tr>
</table></div>
<p>FMA=2。容量未计文本、Page 补齐、Camera 调制、临时激活和 Feature Cache。核心 FLOP 不含投影、Softmax 与通信。满窗口下，单层读取 BF16 K/V 一次的理想 Attention 算术强度上界为 S=4680 FLOP/B，重复读取会降低该值。</p>

<a name="performance"></a>

## 5. 验证与性能边界

<a name="checks"></a>

<h3>5.1　短请求与首次窗口淘汰</h3>




<p>源码推演。9 个 Video Frame 对应 1 个 Chunk，默认 5 次前向。21 个对应 2 个 Chunk、10 次前向。81 个对应 7 个 Chunk、35 次前向，共 1400 次层调用。默认配置下 31 个 Video Frame 不满足整块约束，不能套用其他视频模型的末尾补齐规则。</p>


<p>已核对官方文件头及 Transformer、Text Encoder 索引。<a href="https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast-diffusers/blob/59cccf49f2d2dd27418ae7a04b82b10868d455c2/transformer/config.json">Transformer 配置</a>与<a href="https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast-diffusers/blob/59cccf49f2d2dd27418ae7a04b82b10868d455c2/vae/config.json">VAE 配置</a>分别给出窗口和编解码参数。上游提供 A2 部署配方，本次未运行 NPU 推理，未采集首包、稳态间隔、峰值显存或画质结果。</p>

<a name="refs"></a>

## 6. 参考资料

<p><a href="https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast-diffusers/tree/59cccf49f2d2dd27418ae7a04b82b10868d455c2">官方模型与配置</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/77b52a7fd8d969b993b88699fa9f6f922972c2db/recipes/Robbyant/LingBot-World-2.0.md">Omni 部署说明</a> · <a href="https://github.com/vllm-project/vllm-omni/tree/77b52a7fd8d969b993b88699fa9f6f922972c2db/vllm_omni/diffusion/models/lingbot_world/">Omni 模型源码 · 77b52a7fd8</a></p>
