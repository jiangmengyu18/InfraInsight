[← 全部报告](README.md)

# Vidu S3 Avatar Pro

从一张肖像到 25 帧视频，追踪三路注意力、29 层主干、KV 写入和四卡并行。对照首窗、后续窗口与历史上限。

## 目录

- [0. 模型介绍与系列规格](#spec)
- [0.3　权重大小、物理形状与 VAE 参数](#weights)
- [1. 主干先完成两个窗口，精修再逐窗解码](#path)
- [2. 文本、音频与视频编码](#condition)
- [3. 三步去噪为何会执行五次主干](#steps)
- [4. 主干容器与视频残差块](#block)
- [5. 同一个 Block 里，各路 Query 看到的内容不同](#attention)
- [6. 位置编码与历史重用](#positions)
- [7. TP4 切分专家内部宽度，四卡共同计算同一批路由](#moe)
- [8. 精修复用前一窗的末帧，输出只保留新增部分](#refine)
- [9. 计算量、显存与推理优化](#cost)
- [10. 实测覆盖了哪些部分](#evidence)
- [11. 实现索引与复核入口](#refs)

<a name="spec"></a>

## 0. 模型介绍与系列规格

<p>Vidu S3 通过多窗口扩散生成视频。Avatar 让肖像跟随语音，Editing 使用源视频和参考条件。任务决定输入与采样步数，Mini 和 Pro 决定主干结构。下文只把 Avatar Pro 的 25 帧离线请求标为实测。</p>

<div><table><tr><th>任务 / 版本</th><th>主干和量化</th><th>每个主体窗口</th><th>输入</th></tr>
<tr><td>Avatar Mini</td><td>Dense INT8</td><td>3 步</td><td>肖像、音频、文本</td></tr>
<tr><td>Avatar Pro</td><td>MoE W4A8</td><td>3 步</td><td>同上，本次 TP4</td></tr>
<tr><td>Editing Mini</td><td>Dense INT8</td><td>2 步</td><td>源视频、编辑指令、参考条件</td></tr>
<tr><td>Editing Pro</td><td>MoE W4A8</td><td>2 步</td><td>编辑分支有独立的源视频与参考位置编码</td></tr></table></div><div><table><tr><th>符号 / 组件</th><th>逻辑规格</th><th>本次请求</th></tr>
<tr><td>N · F</td><td>窗口数 · 输出帧数</td><td>N = 2，F = 1 + 12 N = 25</td></tr>
<tr><td>D · H · d</td><td>宽度 · 头数 · 头维</td><td>4096 = 32 × 128</td></tr>
<tr><td>T · A</td><td>有效文本行 · 音频位置</td><td>T 由掩码决定，A = 8 + 25 N = 58</td></tr>
<tr><td>视频网格</td><td>低分辨率 → 高分辨率</td><td>384² → 768²，latent 24² → 48²</td></tr>
<tr><td>主干 · 精修</td><td>29 层 · 24 层</td><td>232 + 48 次层调用，两个阶段参数不同</td></tr></table></div>
<h3>0.1　端到端形状核算 · 两个窗口</h3>


<p>视频轴序为 [B,C,F,H,W]。线性层按 [输出维,输入维] 写逻辑权重。T 代表本次实际保留的文本长度。以下为 384 预设、方图、两窗的逻辑形状，另标出发生分片的位置。</p>


<div><table>
<tr><th>模块 · 层数</th><th>输入 shape</th><th>输出 shape</th><th>核算</th></tr>
<tr><td>Wan2.2 编码</td><td>[1,3,1,384,384] 和 [1,3,1,768,768]</td><td>[1,48,1,24,24] 和 [1,48,1,48,48]</td><td>同一肖像分别作为主干与精修的锚点</td></tr>
<tr><td>T5Gemma · 42 层编码器</td><td>[1,L] token IDs 与 mask</td><td>[T,3584] → [T,4096]</td><td>16 Q 头，8 KV 头，头维 256，FFN 14336</td></tr>
<tr><td>DAC 与 Wav2Vec2 · 后者 12 层</td><td>主体 [1,2,48000]，另加起始静音</td><td>[1,64,58] + [1,768,58] → [1,832,58]</td><td>DAC 48 kHz，语义支路重采样至 16 kHz</td></tr>
<tr><td>主干视频投影</td><td>[1,48,3,24,24]</td><td>[1728,4096]，每卡 [432,4096]</td><td>每窗 3 × 24² 个视频位置</td></tr>
<tr><td>主干 · 29 层</td><td>视频 1728 行，音频 25 行，文本 T 行</td><td>视频速度 [1,48,3,24,24]</td><td>首窗写出 4 帧含肖像，后窗写出 3 帧</td></tr>
<tr><td>精修 · 24 层</td><td>补前缀后 [1,48,4,24,24]</td><td>高分辨率 [1,48,4,48,48]</td><td>每窗处理 9216 个视频位置，后窗裁掉重用的首帧</td></tr>
<tr><td>LightVAE</td><td>[1,48,4,48,48] 和 [1,48,3,48,48]</td><td>[1,3,13,768,768] 和 [1,3,12,768,768]</td><td>首帧单独解码，余下每个 latent 对应 4 帧</td></tr>
<tr><td>合成输出</td><td>25 帧 RGB 与配音</td><td>视频逻辑形状 [1,3,25,768,768]</td><td>H.264，24 fps，AAC</td></tr>
</table></div>
<h3>0.2　层数与专家规格</h3>


<div><table>
<tr><th>主干</th><th>层数与 FFN</th><th>宽度与头</th><th>四卡分布</th></tr>
<tr><td>Avatar / Editing Mini</td><td>24 层 Dense，门控中间宽度 10880</td><td>4096，32 × 128</td><td>INT8，支持单卡或 CP4</td></tr>
<tr><td>Avatar / Editing Pro</td><td>第 0 层 Dense 24576，第 1–28 层视频 MoE</td><td>4096，32 × 128</td><td>W4A8，TP4 每卡 8 个头</td></tr>
<tr><td>Pro 路由</td><td>每层 256 个，激活 8 个，无独立共享专家</td><td>投影 4096 → 4096 → 256</td><td>每卡计算部分打分，归并后选择专家</td></tr>
<tr><td>Pro 专家</td><td>两次线性，GELU，逻辑中间宽度 1920</td><td>TP4 原始 480，量化对齐 512</td><td>每卡持有所有专家的一部分</td></tr>
<tr><td>精修器</td><td>24 层 Dense，GatedMLP 中间 10880</td><td>4096，32 × 128</td><td>INT8，实测 CP4</td></tr>
</table></div>

<a name="weights"></a>

## 0.3　权重大小、物理形状与 VAE 参数

<p>文件来自同一权重目录，按模块分别统计。主干行不包括精修器和条件编码器。原始和量化主干是替代配置，不能相加估算运行显存。</p>


<div><table>
<tr><th>模块与检查点</th><th>分片数</th><th>张量数</th><th>文件大小（GiB）</th><th>文件字节数</th></tr>
<tr><td>Avatar Pro · BF16</td><td>56</td><td>823</td><td>247.374</td><td>265,616,101,496</td></tr>
<tr><td>Avatar Pro · W4A8</td><td>12</td><td>1858</td><td>82.803</td><td>88,908,769,576</td></tr>
<tr><td>Avatar 精修 · INT8</td><td>3</td><td>662</td><td>15.597</td><td>16,747,318,760</td></tr>
<tr><td>LightVAE</td><td>1</td><td>220</td><td>0.261</td><td>279,772,064</td></tr>
<tr><td>T5Gemma 完整文件</td><td>9</td><td>1180</td><td>37.874</td><td>40,666,951,336</td></tr>
<tr><td>Wav2Vec2</td><td>1</td><td>212</td><td>0.352</td><td>377,607,901</td></tr>
<tr><td>DAC</td><td>1</td><td>240</td><td>0.486</td><td>522,284,624</td></tr>
<tr><td>Avatar Mini · INT8</td><td>4</td><td>852</td><td>24.494</td><td>26,299,784,112</td></tr>
<tr><td>Editing Pro · W4A8</td><td>12</td><td>1246</td><td>76.101</td><td>81,712,507,912</td></tr>
<tr><td>Editing Mini · INT8</td><td>3</td><td>537</td><td>16.780</td><td>18,017,229,088</td></tr>
<tr><td>Editing 精修 · INT8</td><td>2</td><td>371</td><td>7.889</td><td>8,471,107,200</td></tr>
</table></div>
<p>另有 Wan2.2 教师文件 2,818,839,170 字节，包含原解码器。实际选取教师编码端和 LightVAE 学生解码端。T5Gemma 文件同时含文本解码端，语音 DAC 文件也含解码参数。以上为磁盘体积，不代表常驻参数量。</p>


<h3>主干投影、专家和精修权重</h3>


<div><table>
<tr><th>张量</th><th>逻辑 shape</th><th>文件物理 shape</th><th>单个张量大小</th></tr>
<tr><td>视频 / 音频 / 文本入口</td><td>[4096,48] / [4096,832] / [4096,3584]</td><td>BF16，同逻辑形状</td><td>0.375 / 6.5 / 28 MiB</td></tr>
<tr><td>主干视频 QKV</td><td>[12288,4096]</td><td>BF16 [4,3072,4096] → U8 [4,3072,2048]</td><td>96 → 24 MiB</td></tr>
<tr><td>主干视频输出</td><td>[4096,4096]</td><td>U8 [4096,2048]</td><td>8 MiB</td></tr>
<tr><td>第 0 层 FC1</td><td>[24576,4096]</td><td>U8 [4,6144,2048]</td><td>48 MiB</td></tr>
<tr><td>路由投影与打分</td><td>[4096,4096] 和 [256,4096]</td><td>BF16 [4,1024,4096] 和 [4,256,1024]</td><td>32 和 2 MiB</td></tr>
<tr><td>专家 FC1 · 全部专家</td><td>[256,1920,4096]</td><td>BF16 [4,256,4096,480] → U8 [4,256,512,2048]</td><td>3840 → 1024 MiB</td></tr>
<tr><td>专家 FC2 · 全部专家</td><td>[256,4096,1920]</td><td>BF16 [4,256,480,4096] → U8 [4,256,4096,256]</td><td>3840 → 1024 MiB</td></tr>
<tr><td>精修视频 QKV</td><td>[12288,4096]</td><td>I8 [12288,4096]</td><td>48 MiB</td></tr>
<tr><td>精修门控 FC1 / FC2</td><td>[21760,4096] / [4096,10880]</td><td>I8，同逻辑形状</td><td>85 / 42.5 MiB</td></tr>
<tr><td>视频输出头</td><td>[48,4096]</td><td>BF16 [48,4096]</td><td>0.375 MiB</td></tr>
</table></div>
<p>权重头中的首维 4 表示已切片的布局。原始专家矩阵与量化矩阵的末两轴次序不同。按每层每组矩阵计算，BF16 为 4 × 256 × 4096 × 480 × 2 字节，W4A8 为 4 × 256 × 512 × 2048 字节。另有 group_scale、channel_scale 和 inv_smooth。FC1 的 U8 group_scale 为 [4,256,512,256]，占 128 MiB。</p>


<h3>视频 VAE · 通道、卷积与压缩率</h3>


<div><table>
<tr><th>参数</th><th>Wan2.2 编码端</th><th>LightVAE 解码端</th></tr>
<tr><td>基础通道与倍数</td><td>160 × [1,2,4,4]</td><td>64 × [1,2,4,4]，逆序恢复</td></tr>
<tr><td>结构</td><td>配置 num_res_blocks = 2，patch = 2</td><td>保留因果特征缓存，逐窗解码</td></tr>
<tr><td>时间与空间</td><td>时间压缩 4，空间各 16，时间下采样 [否,是,是]</td><td>首窗 1 + 3 × 4，后续 3 × 4</td></tr>
<tr><td>入口卷积</td><td>F32 [160,12,3,3,3]</td><td>F32 [256,48,3,3,3]</td></tr>
<tr><td>出口卷积</td><td>F32 [96,640,3,3,3]</td><td>F32 [12,64,3,3,3]</td></tr>
<tr><td>物理通道含义</td><td>RGB 经 2 × 2 空间重排得到 12 通道，96 = 2 × 48</td><td>48 通道 latent，末端 12 通道还原 RGB</td></tr>
</table></div>
<p>教师编码器的 encoder.* 项合计 149,627,776 个元素。卷积形状通过只读加载教师文件的 meta 张量与学生文件头核对。下方查询覆盖 safetensors，不包含教师 PTH 文件。</p>

<a name="path"></a>

## 1. 主干先完成两个窗口，精修再逐窗解码

**图 01　Avatar Pro · 输入、离线暂存与输出**

[![图 01　Avatar Pro · 输入、离线暂存与输出](../assets/graphs/vi-overview.svg)](../assets/graphs/vi-overview.svg)

[Mermaid 源码](../assets/graphs/vi-overview.mmd)


<p>范围限定在 <b>Avatar Pro · W4A8 · 离线 Omni.generate</b>。未开启 step execution，未传额外参考图。主干按时间生成低分辨率 latent 并暂存到 CPU，随后进入精修与视频解码。这里的执行顺序只对应这条离线路径。</p>



<h3>三个输入分别送到哪里</h3>


<div><table><tr><th>输入</th><th>本例形状与投影</th><th>下游</th></tr><tr><td>肖像</td><td>低分辨率 [1,48,1,24,24]，高分辨率 [1,48,1,48,48]</td><td>低分辨率送主干 prefill，高分辨率锚定首窗精修</td></tr><tr><td>语音</td><td>DAC [1,64,58]，Wav2Vec2 [1,768,58]</td><td>主干按通道拼接 832 → 4096，精修仅接收 DAC</td></tr><tr><td>提示词</td><td>去掉 mask 后 [T,3584] → [T,4096]</td><td>按层缓存文本 K/V。4096 是配置容量，T 取实际有效长度</td></tr></table></div>
<p>视频 latent 轴序为 B、C、F、H、W。输入及输出形状来自运行日志，投影与调用次数由固定版本源码推导。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L773-L874">pipeline_vidu_s3.py · 773–874</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L875-L967">pipeline_vidu_s3.py · 875–967</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L619-L667">moe_backbone.py · 619–667</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/conditioning.py#L364-L396">conditioning.py · 364–396</a></div>

<a name="condition"></a>

## 2. 文本、音频与视频编码

**图 02　双路音频的拼接和分流**

[![图 02　双路音频的拼接和分流](../assets/graphs/vi-condition.svg)](../assets/graphs/vi-condition.svg)

[Mermaid 源码](../assets/graphs/vi-condition.mmd)

<h3>T5Gemma 与文本投影</h3>

<p>使用 T5Gemma-9B 的编码器，按有效掩码裁剪到 T 行，再将 3584 维投影至 4096 维。提示词不变时，后续前向可以直接读取每层文本 K/V。文本生成解码器不参与此路径。</p>


<h3>DAC 与 Wav2Vec2</h3>

<p>DAC 对头部和主体分别编码，主体分段带 5 个 token 的重叠上下文。Wav2Vec2 处理拼接后的波形并转置。两路时间长度必须相同，然后按通道合并。首段条件 8 行，此后每窗用 25 行。精修端复用的尾部 2 行来自前一窗的 DAC。</p>


<h3>Wan2.2 与 LightVAE</h3>

<p>编码器使用 Wan2.2 权重。解码器使用裁剪后的 LightVAE，基础通道 64。两者装入同一视频编解码对象。逐窗解码保留因果卷积状态。窗间重编码末帧时，保存并恢复解码特征缓存，避免下一窗重新起算。</p>

<a name="steps"></a>

## 3. 三步去噪为何会执行五次主干

**图 03　固定区、滚动区与写回时机**

[![图 03　固定区、滚动区与写回时机](../assets/graphs/vi-history.svg)](../assets/graphs/vi-history.svg)

[Mermaid 源码](../assets/graphs/vi-history.mmd)


<p>首窗先把干净的肖像写入缓存。三个 Euler 步完成后，模型再用干净的首段视频前向一次，将其写入固定保留区。后续窗口直接在最后一次去噪时提交 KV。</p>


<p>第 1、2、8 窗的视频 K/V 长度分别为 2337 + T、4090 + T、12855 + T。第 8 窗是推演。首窗另有预填充和干净写回。</p>


<p>每窗步长由 <code>1 → 0.953125 → 0.75 → 0</code> 给出。每步执行 <code>x ← x + (t′ − t) v</code>。最后的 0 是积分终点。固定区包含肖像 1 帧和第一窗 3 帧，其余 15 个 latent 帧按整窗滚动。历史达到 19 帧后，新窗口在写回时淘汰最早的非固定窗口。</p>


<div>N = (F − 1) / 12　 ·　主干前向 = 3N + 2　 ·　25 帧 = 8 次 × 29 层 = 232 次层调用 / rank</div>
<p>单一提示词、默认缓存策略下，37 帧会得到 5 + 3 + 3 = 11 次前向。缓存按层保存未旋转的视频和音频 K，以及对应 V，读取历史时重新施加位置编码。离线列表缓存与可选的分页历史有独立的写入分支。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L957-L1009">pipeline_vidu_s3.py · 957–1009</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L249-L328">moe_backbone.py · 249–328</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L397-L411">moe_backbone.py · 397–411</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L519-L529">moe_backbone.py · 519–529</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/kv_history.py#L10-L28">kv_history.py · 10–28</a></div>

<a name="block"></a>

## 4. 主干容器与视频残差块

**图 04　视频流主干 · 首层与后续层择一路执行**

[![图 04　视频流主干 · 首层与后续层择一路执行](../assets/graphs/vi-block.svg)](../assets/graphs/vi-block.svg)

[Mermaid 源码](../assets/graphs/vi-block.mmd)

<p>图中两条 FFN 边按层号互斥。每个视频块先执行调制、归一化与注意力，再完成第一条残差。第二次调制后的输入进入对应 FFN。音频、文本有独立更新路径，文本缓存命中时不必重复投影。每个窗口的三次速度预测共享同一主干权重。</p>

<a name="attention"></a>

## 5. 同一个 Block 里，各路 Query 看到的内容不同

**图 05　三路 Query 的可见域 · 按来源绘制**

[![图 05　三路 Query 的可见域 · 按来源绘制](../assets/graphs/vi-attn.svg)](../assets/graphs/vi-attn.svg)

[Mermaid 源码](../assets/graphs/vi-attn.mmd)


<p>在本例，首帧肖像已经进入视频历史。只有显式传入额外参考图时才会走可选参考分支。下表按代码拼接顺序列出每路 K/V，横向读取。</p>


<div><table><tr><th>Query</th><th>历史视频</th><th>历史音频</th><th>可选参考</th><th>当前视频</th><th>当前音频</th><th>文本</th></tr><tr><td>视频 Q</td><td>✓</td><td>✓</td><td>按需</td><td>✓</td><td>✓</td><td>✓</td></tr><tr><td>音频 Q</td><td>—</td><td>✓</td><td>—</td><td>—</td><td>✓</td><td>✓</td></tr><tr><td>文本 Q</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>自身</td></tr></table></div>
<p>视频和音频各自调用一次 attention。文本 K/V 命中后跳过文本更新，最后一层也省去文本输出投影。冷启动 prefill 时，视频可见自身、8 个音频 token 和文本。用一次共享注意力概括三条流会漏掉这些差异。</p>


<h3>一次视频前向的形状</h3>



<p>视频 Q/K 按头归一化后做三轴 RoPE，再加身份向量。128 维按时间、高度、宽度分为 32、48、48。音频走独立的时间旋转。文本通过掩码裁剪，不能把文本容量直接加到序列长度上。</p>


<details><summary>展开核算满窗口的 K/V 长度</summary><p>历史上限 19 帧只约束写回后的视频历史。以 60 × 34 网格和 T = 512 为例，查询包含 3 × 2040 行，历史加当前共 22 × 2040 行。音频历史为 8 + 6 × 25，当前另有 25。最终视频 K/V 长度为 44,880 + 183 + 512 = <b>45,575</b>。只计算 19 × 2040 + 183 + 512 会漏掉当前 6,120 行。这是大画布推演，未在本次短视频中跑满。</p>

</details>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L433-L482">moe_backbone.py · 433–482</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L958-L1051">moe_backbone.py · 958–1051</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/kernels/rope.py#L321-L355">kernels/rope.py · 321–355</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/utils.py#L188-L206">utils.py · 188–206</a></div>

<a name="positions"></a>

## 6. 位置编码与历史重用

**图 06　视频三轴、音频时间和编辑分支**

[![图 06　视频三轴、音频时间和编辑分支](../assets/graphs/vi-rope.svg)](../assets/graphs/vi-rope.svg)

[Mermaid 源码](../assets/graphs/vi-rope.mmd)

<p>时间占每头的 1/4，高宽各占 3/8。视频 3D RoPE 在同一时间平面内保留空间差异。音频只有时间坐标。历史缓存存储旋转前的 K，便于滚动后按新位置重算。Editing 的参考与源片段还要区分 segment，本次 Avatar 没有该额外输入。</p>

<a name="moe"></a>

## 7. TP4 切分专家内部宽度，四卡共同计算同一批路由

**图 07　路由、专家计算和按序列回收**

[![图 07　路由、专家计算和按序列回收](../assets/graphs/vi-moe.svg)](../assets/graphs/vi-moe.svg)

[Mermaid 源码](../assets/graphs/vi-moe.mmd)


<p>视频每层先经过调制与注意力残差，再进入调制后的 FFN 和第二次残差。Block 0 的视频 FFN 是宽度 24,576 的 Dense，Block 1–28 走 256 选 8。音频 FFN 和保留的文本 FFN 使用宽度 16,320 的普通 MLP。</p>



<p>路由先对合并后的 256 路 logits 做 sigmoid。专家偏置只用于 Top-K 选取，计算混合权重时取原始分数，并对选中的 8 项重新归一化。一次 1,728 行的视频调用产生 13,824 条专家分派，实际各专家负载取决于输入。</p>


<div><table><tr><th>位置</th><th>TP4 计算</th><th>容易误读之处</th></tr><tr><td>注意力</td><td>32 头 ÷ 4 = 每卡 8 头，头维 128</td><td>视频输出通过 heads_to_sequence 交换后投影</td></tr><tr><td>专家 FFN</td><td>逻辑宽度 1920，按 4 × 128 对齐为 2048，每卡 512</td><td>256 个专家各自切片，不等同于每卡独占 64 个专家</td></tr><tr><td>集合通信</td><td>注意力、条件流、Router 和专家输出分别通信</td><td>每层固定两次通信不足以描述这条路径</td></tr></table></div>
<p>按一次乘加计 2 FLOPs，首个完整视频窗的 28 个 MoE 层在一次前向中，仅专家两次线性投影的逻辑计算量为 4 × 1728 × 8 × 4096 × 1920 × 28 ≈ 12.18 TFLOP。未计补齐、注意力、条件流、路由和通信。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L734-L795">moe_backbone.py · 734–795</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L835-L868">moe_backbone.py · 835–868</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L1160-L1206">moe_backbone.py · 1160–1206</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L1236-L1277">moe_backbone.py · 1236–1277</a></div>

<a name="refine"></a>

## 8. 精修复用前一窗的末帧，输出只保留新增部分

**图 08　单步速度修正与跨窗锚点**

[![图 08　单步速度修正与跨窗锚点](../assets/graphs/vi-refine.svg)](../assets/graphs/vi-refine.svg)

[Mermaid 源码](../assets/graphs/vi-refine.mmd)


<p>主干使用 TP 组，精修器单独传入 world 作为 CP 组。每卡处理一部分序列。精修器为 24 层 Dense INT8，隐藏维 4096，32 头，FFN 宽度 10880。学习式上采样将空间放大两倍，在新帧混入一半噪声，然后以 t = 0.5 做一次速度修正。</p>


<div><table><tr><th>窗口</th><th>精修输入与前缀</th><th>输出 latent</th><th>实际解码</th></tr><tr><td>首窗</td><td>肖像 + 3 帧，首位用高分辨率肖像覆盖，25 个 DAC token</td><td>[1,48,4,48,48]</td><td>13 帧</td></tr><tr><td>第 2 窗</td><td>上一窗末帧 + 3 帧，复用 2 个 DAC token 再接 25 个</td><td>[1,48,3,48,48]</td><td>12 帧</td></tr></table></div>


**图 09　精修注意力 · 视频和音频联合归一化范围**

[![图 09　精修注意力 · 视频和音频联合归一化范围](../assets/graphs/vi-joint.svg)](../assets/graphs/vi-joint.svg)

[Mermaid 源码](../assets/graphs/vi-joint.mmd)


<p>精修块将两路 Q、K、V 分别沿 token 轴拼接，只调用一次联合注意力，再按视频与音频长度拆回。视频换回序列分片，音频汇聚各卡头。Q/K 归一化与旋转的中间计算保留 FP32，随后转回输入精度。</p>


<p>非末窗会把最后一张解码图重新编码，作为下一窗的高分辨率参考。精修器同时保留低分辨率末帧。两条跨窗连接承担不同作用，不能把它们合成同一个 KV 缓存。</p>


<div>源码依据　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L516-L563">pipeline_vidu_s3.py · 516–563</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L1010-L1033">pipeline_vidu_s3.py · 1010–1033</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/dense_refiner.py#L187-L239">dense_refiner.py · 187–239</a>　<a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/dense_refiner.py#L282-L305">dense_refiner.py · 282–305</a></div>

<a name="cost"></a>

## 9. 计算量、显存与推理优化

<div><table><tr><th>位置</th><th>一次主体前向的逻辑工作量</th><th>不包含</th></tr>
<tr><td>视频 QKV 与输出</td><td>8 × 1728 × 4096² × 29 ≈ 6.73 TFLOP</td><td>音频、文本和额外 prefill</td></tr>
<tr><td>视频注意力</td><td>4 × 1728 × (2337 + T) × 4096 × 29，首窗</td><td>Softmax、转置与缓存读写</td></tr>
<tr><td>首层 Dense</td><td>两次线性按 4 × 1728 × 4096 × 24576 计</td><td>激活、偏置</td></tr>
<tr><td>路由专家</td><td>28 层合计约 12.18 TFLOP</td><td>实际补齐、分发与同步</td></tr>
<tr><td>视频 KV</td><td>每卡每个历史位置 2 × 8 × 128 × 2 B，假设 BF16</td><td>音频与文本、分页和临时张量</td></tr></table></div><p>以 19 帧满历史、24 × 24 网格计算，每卡 29 层视频 K/V 约 1239.75 MiB。对单专家的 M × K 与 K × N 投影，理想字节数为输入、权重和输出元素数分别乘以各自字节宽度之和。算术强度取 2MKN 除以该字节数。W4 打包、缩放元数据和路由不均都会影响实际带宽。</p>

<div><table><tr><th>方向</th><th>固定版本中的实现</th><th>证据边界</th></tr>
<tr><td>量化</td><td>主干 W4A8，K 轴按 128 对齐，低高半字节存储，精修 Dense INT8</td><td>不外推所有算子均为低精度</td></tr>
<tr><td>多卡</td><td>主干 TP4，精修 CP4</td><td>分组和时延需分开核算</td></tr>
<tr><td>显存</td><td>主干输出暂存到 CPU，历史按整窗淘汰</td><td>峰值不能由 KV 容量直接推出</td></tr>
<tr><td>注意力</td><td>按流组装可见 K/V，代码有 SDPA 路径</td><td>没有内核 trace，未断言特定 FA 后端或块稀疏收益</td></tr>
<tr><td>少步与融合</td><td>主干 3 步，精修 1 步，旋转和归一化存在融合路径</td><td>调用数不能直接换算成实测加速比</td></tr></table></div>

<a name="evidence"></a>

## 10. 实测覆盖了哪些部分

<p>Ascend 950DT × 4，vLLM-Omni 0.35.0 开发版，固定到 <a href="https://github.com/vllm-project/vllm-omni/tree/e4e622cce2afa3e0821f7b794f62ee14575198f1">e4e622cce</a>。主干、精修和 KV 源文件的哈希与上游一致。部署包含额外的阶段检查和 CPU 音频卷积调整，源码链接对应未修改的上游行号。</p>


<div><table><tr><th>证据</th><th>核验结果</th></tr><tr><td>模型与输入</td><td>GensPI/Vidu-S3 · avatar-pro · 384 预设 · seed 42 · 单请求</td></tr><tr><td>日志观察</td><td>两窗的主干、精修和解码张量均为有限值，主干时间维为 4 和 3</td></tr><tr><td>文件检查</td><td>25 帧 H.264，768 × 768，24 FPS，AAC 48 kHz。逐帧亮度方差非零</td></tr><tr><td>边界</td><td>单次冷请求，未据此推断稳态速度、口型精度或实时能力</td></tr></table></div>
<h3>两个影响复现的运行条件</h3>


<p>首次四卡通信停在 ReduceScatter 建链。本次成功运行采用 <code>HCCL_ALGO="allgather:mesh;reducescatter:mesh;allreduce:mesh"</code>。另一次试验的 DAC 特征存在非有限值。在本机 ARM CPU 音频编码卷积作用域关闭 MKLDNN 后，同一输入的 DAC 特征恢复正常。该处理限定在本次环境。</p>


<p>Editing、Mini 和实时服务未做本轮性能测试。参考 <a href="https://github.com/shengshu-ai/Vidu-S3">模型项目</a> · <a href="https://huggingface.co/GensPI/Vidu-S3">权重说明</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/recipes/GensPI/Vidu-S3-Ascend.md">Ascend 配方</a></p>

<a name="refs"></a>

## 11. 实现索引与复核入口

<p><a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py#L5">四个变体</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/conditioning.py#L364">条件编码</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/layers.py#L297">W4 打包</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/moe_backbone.py#L1160">主干结构</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/dense_refiner.py#L216">单步更新</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/e4e622cce2afa3e0821f7b794f62ee14575198f1/vllm_omni/diffusion/models/vidu_s3/vae.py#L179">因果编解码</a></p>
