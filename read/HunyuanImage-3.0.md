[← 全部报告](README.md)

# HunyuanImage 3.0

从 Base 到 Instruct 和 Instruct-Distil，比较同一套 32 层 MoE 主干如何处理文本、参考图与不同的引导条件。

## 目录

- [0. 模型介绍与系列规格](#spec)
- [1. 整体架构与张量流](#path)
- [2. 关键模块](#modules)
- [3. 版本差异与权重布局](#variants)
- [4. 推理优化](#optimization)
- [5. 性能数据 · Instruct-Distil](#performance)
- [6. 参考资料](#refs)

<a name="spec"></a>

## 0. 模型介绍与系列规格

<p>混元图像 3.0 以统一的 Transformer 表达文本和连续图像。文本分支逐 token 预测，图像分支在 latent 上预测更新方向。下表按任务选版本，后文用相同分辨率核算输入长度。</p>

<div><table>
<tr><th>版本</th><th>主要用途</th><th>输入 → 输出</th><th>证据</th></tr>
<tr><td>Base</td><td>基础文生图</td><td>文本提示 → RGB 图像</td><td>本地配置与 32 个权重分片</td></tr>
<tr><td>Instruct</td><td>指令推理、改写、编辑与多图融合</td><td>指令，可带参考图 → 生成或编辑图像</td><td>腾讯配置、权重索引与文件清单</td></tr>
<tr><td>Instruct-Distil</td><td>少步指令生成</td><td>指令、可选参考图、引导与时间条件 → RGB 图像</td><td>本地原始和 MXFP8 权重，四卡文生图实测</td></tr></table></div>
<p>官方的 80B 总量与 13B 激活量是模型规模的近似口径。下文分别给出文件内的存储元素、单位置激活的专家矩阵与整套权重的磁盘字节数。</p>

<a name="path"></a>

## 1. 整体架构与张量流

<a name="hy-series"></a>

**图 01　三种版本的图像生成路径 · 1024 × 1024**

沿版本分支选择执行路径。两处 DecoderLayer 共享单层结构，CFG、条件数量和调度策略因版本而异。

下层与关联图　[Instruct-Distil / DecoderLayer · 展开 → DecoderLayer · 单层](#hy-block) · [Base / Instruct / DecoderLayer · 展开 → DecoderLayer · 单层](#hy-block) · [Insert · 蒸馏流程 → Instruct-Distil · Pipeline](#hy-overview) · [Prompt · 可选前置 → AR → DiT](#hy-bridge) · [Concat · 可选条件 → ImageCondition](#hy-vision) · [CFG · 引导 → CFG · 两种路径](#hy-guidance) · [Guidance · 引导 → CFG · 两种路径](#hy-guidance) · [VAEDecoder · 解码 → VAEEncoder / VAEDecoder](#hy-vae)

[![图 01　三种版本的图像生成路径 · 1024 × 1024](../assets/graphs/hy-series.svg)](../assets/graphs/hy-series.svg)

B 为每个逻辑分支的批量，L 是文本 token 数，P 含模板与可选条件，R 是参考图产生的条件行数。S 是本次查询长度，D = 4096。示例目标图为 1024²。

[Mermaid 源码](../assets/graphs/hy-series.mmd)

<p>统一用单图、patch = 1 和空间压缩 16 倍核算。每张图有 64 × 64 = 4096 个图像位置。以 P 表示各分支自己的前缀长度，B 表示请求批量。表中 shape 为单个逻辑分支，部署时可能合批或分卡。</p>

<div><table>
<tr><th>版本</th><th>首步输入</th><th>后续步输入</th><th>视觉输出</th></tr>
<tr><td>Base</td><td>[B,P+4097,4096]</td><td>[B,4097,4096]</td><td>选取 4096 个图像位置</td></tr>
<tr><td>Instruct</td><td>[B,P+4097,4096]</td><td>[B,4097,4096]</td><td>参考图和生成的指令文本计入 P</td></tr>
<tr><td>Instruct-Distil</td><td>[B,P+4099,4096]</td><td>[B,4099,4096]</td><td>去掉 t、guidance 和 r 三行</td></tr>
<tr><td>共同输出头</td><td>[B,4096,4096]</td><td>预测 [B,32,64,64]</td><td>VAE 解码得 [B,3,1024,1024]</td></tr></table></div>
<h3>符号与数值对照 · 1024² 单图</h3>

<p>取前缀 P = 128 做推演，非实测提示长度。TP4 与纯 SP4 是两种独立配置。以下以每个 K/V 张量分别计数。</p>

<div><table>
<tr><th>张量与阶段</th><th>符号 shape</th><th>代入和计算</th><th>具体 shape</th></tr>
<tr><td>input_ids · 已套模板</td><td>[B,P]</td><td>示例取 B = 1，P = 128，无参考图</td><td>[1,128]</td></tr>
<tr><td>z_t · 初始噪声</td><td>[B,C,h,w]</td><td>C = 32，h = w = 1024 / 16</td><td>[1,32,64,64]</td></tr>
<tr><td>x_img · 空间展平</td><td>[B,h×w,D]</td><td>N = 64 × 64 = 4096</td><td>[1,4096,4096]</td></tr>
<tr><td>x · Base / Instruct 首步</td><td>[B,P+1+N,D]</td><td>128 + 1 + 4096 = 4225，每个 CFG 分支独立计</td><td>[1,4225,4096]</td></tr>
<tr><td>x · 蒸馏首步</td><td>[B,P+3+N,D]</td><td>128 + 3 + 4096 = 4227</td><td>[1,4227,4096]</td></tr>
<tr><td>x · 蒸馏后续步</td><td>[B,S,D]</td><td>只更新 S = 3 + N = 4099 行</td><td>[1,4099,4096]</td></tr>
<tr><td>qkv · 联合投影</td><td>[B,S,(Hq+2Hkv)d]</td><td>(32 + 2 × 8) × 128 = 6144</td><td>[1,4099,6144]</td></tr>
<tr><td>q · TP4 每卡</td><td>[B,S,Hq/4,d]</td><td>32 / 4 = 8 头</td><td>[1,4099,8,128]</td></tr>
<tr><td>k、v · TP4 每卡含历史</td><td>各 [B,P+S,Hkv/4,d]</td><td>128 + 4099 = 4227，8 / 4 = 2 头</td><td>各 [1,4227,2,128]</td></tr>
<tr><td>x_local · SP4 单卡</td><td>[B,⌈S/4⌉,D]</td><td>补 1 行，4100 / 4 = 1025</td><td>[1,1025,4096]</td></tr>
<tr><td>scores · 路由</td><td>[BS,E] → [BS,k]</td><td>每个位置从 64 个专家里选 8 个</td><td>[4099,64] → [4099,8]</td></tr>
<tr><td>prediction · 输出头</td><td>[B,C,h,w]</td><td>选择 4096 行，再恢复空间布局</td><td>[1,32,64,64]</td></tr>
<tr><td>image · 解码</td><td>[B,3,1,16h,16w]</td><td>去掉长度为 1 的时间轴</td><td>[1,3,1024,1024]</td></tr></table></div>
<h3>1.1　蒸馏版实例 · 8 步文生图</h3>



<a name="hy-overview"></a>

**图 02　统一主干与生成回路**

对应 Instruct-Distil 分支。沿单次去噪迭代查看条件拼接、32 层主干和输出头，最后一次迭代后才运行 VAE。

上层　[HunyuanImage 3.0 / Insert](#hy-series)

下层与关联图　[DecoderLayer · 展开 → DecoderLayer · 单层](#hy-block) · [GuidanceEmbedder · 引导 → CFG · 两种路径](#hy-guidance) · [Prompt · 可选前置 → AR → DiT](#hy-bridge) · [VAEDecoder · 解码 → VAEEncoder / VAEDecoder](#hy-vae) · [DecoderLayer · 并行 → SP4 · 序列切分](#hy-sp) · [DecoderLayer · 可选缓存 → Cache-DiT · 跨步复用](#hy-cache)

[![图 02　统一主干与生成回路](../assets/graphs/hy-overview.svg)](../assets/graphs/hy-overview.svg)

L 为输入文本长度，La 为本轮 AR 查询行数，P 为生成段之前的前缀长。S 首步为 P + 4099，后续为 4099。图中 VAE 内部保留单帧时间轴。

[Mermaid 源码](../assets/graphs/hy-overview.mmd)

<p>浅红色标识核心计算，蓝色标识关键投影或通信，灰色为输入输出。实线表示主数据流，虚线表示条件、缓存或残差连接。</p>



<p>VAE 在高、宽方向各压缩 16 倍。检查点沿用 patch_size = 1，UNetDown 注入时间信息并展平空间网格。UNetUp 只接收图像位置的输出，调度器据此更新 latent。循环结束后才执行 VAE 解码。</p>


<div>64 × 64 + t + guidance + r = 4099 个动态位置</div>
<p>这里 t 是当前时间步，guidance 是蒸馏引导条件，r 取下一调度时间，末步取 0。配置同时启用了 cfg_distilled 和 use_meanflow。引导强度 2.5 通过嵌入传入，CFG 批量倍率为 1。</p>


<div><table>
<tr><th scope="col">阶段</th><th scope="col">当前输入形状（B = 1）</th><th scope="col">注意力可用信息</th></tr>
<tr><td>首步</td><td>[1, P + 4099, 4096]</td><td>P 为生成时间标记之前的前缀长度，按掩码处理文本与图像，保留前缀 K/V</td></tr>
<tr><td>后续步</td><td>[1, 4099, 4096]</td><td>复用前缀 K/V，重新计算当前步动态位置的 Q/K/V</td></tr>
<tr><td>图像输出头</td><td>[1, 4096, 4096]</td><td>剔除条件位置，恢复为 [1, 32, 64, 64]</td></tr>
</table></div>
<p>源码定位　<a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/request_layout.py#L207-L218">条件计数</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/request_layout.py#L283-L289">请求布局</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/pipeline_hunyuan_image3.py#L1877-L1899">输入拼接</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/pipeline_hunyuan_image3.py#L1123-L1131">输出选择</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/hunyuan_image3_transformer.py#L3533-L3664">图像投影</a></p>

<h3>1.2　实例规格与符号</h3>

<div><table><tr><th>符号 / 组件</th><th>规格</th><th>核算依据</th></tr>
<tr><td>B · P · S</td><td>批量 1，前缀长 P，本次查询长 S</td><td>首步 P + 4099，后续 4099</td></tr>
<tr><td>D · L</td><td>4096 × 32 层</td><td>所有层均含路由专家</td></tr>
<tr><td>Hq · Hkv · d</td><td>32 · 8 · 128</td><td>Hq × d = D，Hkv × d = 1024</td></tr>
<tr><td>E · k · I</td><td>64 · 8 · 3072</td><td>额外共享专家 1 个，门控与上投影等宽</td></tr>
<tr><td>VAE · patch</td><td>32 通道，16 × 16，patch 1</td><td>潜空间面积为输出的 1/256</td></tr>
<tr><td>精度</td><td>BF16 对照，MXFP8 量化</td><td>权重格式、旋转运算和 KV 存储分别核算</td></tr></table></div>
<h3>端到端张量布局</h3>


<p>线性层按 [输出维,输入维] 标注。P 是首步前缀长度，S 是本轮查询位置数，T 在视频卷积中表示时间轴。表中使用全局逻辑形状，SP4 的补齐和局部分片另列。</p>


<div><table>
<tr><th>模块 · 深度</th><th>输入 shape</th><th>输出 shape</th><th>关键变化</th></tr>
<tr><td>词嵌入</td><td>[1,P]</td><td>[1,P,4096]</td><td>词表 133120，直接文生图不走逐 token 文本解码</td></tr>
<tr><td>UNetDown</td><td>[1,32,64,64]</td><td>[1,4096,4096]</td><td>32 → 1024 → 4096，patch = 1</td></tr>
<tr><td>条件拼接</td><td>t、guidance、r 各 [1,1,4096]</td><td>首步 [1,P+4099,4096]，之后 [1,4099,4096]</td><td>三行条件与图像共同进入主干</td></tr>
<tr><td>DecoderLayer × 32</td><td>[1,S,4096]</td><td>[1,S,4096]</td><td>每层两条残差，完整前向 32 层，复用步仅首层</td></tr>
<tr><td>GQA</td><td>[1,S,6144]</td><td>Q [1,S,32,128]，K/V 各 [1,S,8,128]</td><td>输出合为 [1,S,4096]</td></tr>
<tr><td>MoE</td><td>路由 [S,64]，选择 [S,8]</td><td>每专家门控 [m,6144] → [m,3072] → [m,4096]</td><td>m 是分派到该专家的行数</td></tr>
<tr><td>UNetUp</td><td>选出 [1,4096,4096]</td><td>[1,32,64,64]</td><td>还原空间网格，预测送调度器</td></tr>
<tr><td>3D VAE 解码</td><td>[1,32,1,64,64]</td><td>[1,3,1,1024,1024]</td><td>进入前插入 T = 1，解码后去掉时间轴</td></tr>
<tr><td>输出</td><td>[1,3,1024,1024]</td><td>单图 [3,1024,1024]</td><td>后处理为 1024 × 1024 RGB</td></tr>
</table></div>
<h3>MoE 参数与逻辑容量</h3>


<div><table>
<tr><th>指标</th><th>单层</th><th>完整主干</th></tr>
<tr><td>路由专家</td><td>64 个中选择 8 个，入选分数重新归一化</td><td>32 层共 2048 个路由专家</td></tr>
<tr><td>共享分支</td><td>独立共享专家 1 个，每个位置都运行</td><td>32 个共享专家，首层即开始路由</td></tr>
<tr><td>门控与激活</td><td>SiLU 门控，隐藏 4096，中间 3072</td><td>每个专家三张逻辑矩阵，gate 与 up 合并存储</td></tr>
<tr><td>专家参数量</td><td>单个专家 37,748,736，常驻 65 份</td><td>仅专家矩阵 78.517B，单位置激活 10.872B</td></tr>
<tr><td>后续完整步</td><td>4099 × 8 = 32792 次路由分派</td><td>未计 SP 补齐与前缀，另有共享分支</td></tr>
</table></div>

<a name="modules"></a>

## 2. 关键模块

<h3>2.1　共享 Transformer 与稀疏专家</h3>




<a name="hy-block"></a>

**图 03　DecoderLayer · 两处预归一化与残差**

展开 32 层主干中的一层。HunYuanAttention 与 SparseMoE 分别位于第一、第二条残差路径。

上层　[HunyuanImage 3.0 / Instruct-Distil / DecoderLayer](#hy-series) · [HunyuanImage 3.0 / Base / Instruct / DecoderLayer](#hy-series) · [Instruct-Distil · Pipeline / DecoderLayer](#hy-overview) · [AR → DiT / DecoderLayer](#hy-bridge) · [CFG · 两种路径 / DistilledForward](#hy-guidance) · [SP4 · 序列切分 / DecoderLayer](#hy-sp) · [Cache-DiT · 跨步复用 / 完整步首层 / DecoderLayer](#hy-cache) · [Cache-DiT · 跨步复用 / 复用步首层 / DecoderLayer](#hy-cache) · [Cache-DiT · 跨步复用 / 完整步后 31 层 / DecoderLayer](#hy-cache)

下层与关联图　[HunYuanAttention · 展开 → HunYuanAttention](#hy-attn) · [SparseMoE · 展开 → SparseMoE](#hy-moe)

[![图 03　DecoderLayer · 两处预归一化与残差](../assets/graphs/hy-block.svg)](../assets/graphs/hy-block.svg)

B 为批量，S 为查询长度。所有主干残差边保持 [B,S,4096]，先归一化，再进入子层。

[Mermaid 源码](../assets/graphs/hy-block.mmd)


<div>u = x + Attention(RMSNorm(x))<br>y = u + MoE(RMSNorm(u))</div>
<h4>图像注意力 · 4 个查询头共享一组 K/V</h4>


<a name="hy-attn"></a>

**图 04　HunYuanAttention · 图像 GQA 与前缀 KV**

输入来自第一处 RMSNorm。图像分支先旋转 Q/K 再归一化，输出投影后回到 DecoderLayer 的第一次 Add。

上层　[DecoderLayer · 单层 / HunYuanAttention](#hy-block)

[![图 04　HunYuanAttention · 图像 GQA 与前缀 KV](../assets/graphs/hy-attn.svg)](../assets/graphs/hy-attn.svg)

按未分片逻辑形状标注。K 表示可见键的总行数，K/V 标注为各自的形状。前缀缓存命中时 K = P + S，首步从零预填充时 K = S。掩码为逻辑广播形状。

[Mermaid 源码](../assets/graphs/hy-attn.mmd)


<p>将宽度 4096 的输入一次投影为 6144 维，再拆成 Q、K、V。Q 为 32 × 128，K 和 V 各为 8 × 128。图像分支先对 Q/K 应用二维 RoPE，再按每头 128 维进行 RMSNorm。ImageKVCacheManager 处理前缀与当步图像的注意力，输出合并为 4096 维并经过输出投影。</p>


<h4>专家路由 · 64 选 8，另有 1 个共享专家</h4>


<a name="hy-moe"></a>

**图 05　SparseMoE · 路由专家与共享分支**

输入来自第二处 RMSNorm。共享分支与路由专家并行计算，合并结果返回 DecoderLayer 的第二次 Add。

上层　[DecoderLayer · 单层 / SparseMoE](#hy-block)

[![图 05　SparseMoE · 路由专家与共享分支](../assets/graphs/hy-moe.svg)](../assets/graphs/hy-moe.svg)

路由将 B×S 行展平（图中记作 BS）。m 是单个专家收到的行数，所有路由专家的 m 合计为 8×B×S。共享专家额外处理 B×S 行。

[Mermaid 源码](../assets/graphs/hy-moe.mmd)


<p>该检查点从第 1 层起就使用 MoE。路由器对每个位置选出 8 个专家并归一化入选权重。每个专家使用 3072 维门控中间层，将 SiLU 门控与上投影逐元素相乘，再投影回 4096 维。独立的共享 MLP 也处理每个位置，其结果与路由专家的加权输出相加。</p>


<div>仅计算 4096 个图像位置，每层有 32,768 次路由专家分配，另有 4096 次共享专家计算。路由负载取决于输入，各专家实际收到的位置数会变化。</div>
<p><a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/hunyuan_image3_transformer.py#L1639-L1779">MLP 与 MoE</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/hunyuan_image3_transformer.py#L1780-L1942">QKV 和图像注意力</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/hunyuan_image3_transformer.py#L1943-L2060">DecoderLayer</a></p>


<h3>2.2　因果掩码与图像双向区间</h3>


<p>从下三角因果矩阵出发，逐个将 image_slice 对应的对角方块置为可见，并记录 full_attn_spans。示意取三个前缀位置和一个三行图像区间。行是 Query，列是 Key，蓝色为因果区，绿色为完整图像区。实际边界由 tokenizer 返回，不能直接把所有特殊标记都算进图像区。</p>




<pre>🟦 ⬜ ⬜ ⬜ ⬜ ⬜
🟦 🟦 ⬜ ⬜ ⬜ ⬜
🟦 🟦 🟦 ⬜ ⬜ ⬜
🟦 🟦 🟦 🟩 🟩 🟩
🟦 🟦 🟦 🟩 🟩 🟩
🟦 🟦 🟦 🟩 🟩 🟩</pre>


<p>生成分支将 Q、K 拆为多头，使用图像二维位置对应的 cos/sin 表。核对版本的原生实现先转 FP32 旋转，再转 BF16 做按头归一化。V 保持内容向量。逻辑上的可见区域不代表物理内核一定跳过所有被掩码的位置。</p>


<h3>2.3　AR 过渡、视觉条件与 VAE</h3>




<a name="hy-bridge"></a>

**图 06　AR 过渡与直接文生图入口**

展开可选的提示词生成与布局重建。直接文生图绕过 AR 解码，已有前缀 KV 仅在对齐时注入。

上层　[HunyuanImage 3.0 / Prompt](#hy-series) · [Instruct-Distil · Pipeline / Prompt](#hy-overview)

下层与关联图　[ImageCondition · 展开 → ImageCondition](#hy-vision) · [DecoderLayer · 展开 → DecoderLayer · 单层](#hy-block)

[![图 06　AR 过渡与直接文生图入口](../assets/graphs/hy-bridge.svg)](../assets/graphs/hy-bridge.svg)

L 是输入长度，Lp 为模板长度，La 是当前 AR 查询长度，Lc 是生成文本长度。N 取 4097 或 4099，P 为重建的前缀长度。Pkv 为可复用的对齐前缀，首维 2 表示每层 K 与 V。

[Mermaid 源码](../assets/graphs/hy-bridge.mmd)

<p>可选 AR 阶段先预填充，再逐 token 生成文本。切换阶段时重建模板、分辨率对应的图像占位和位置索引。可通过 cot_text 传入生成文本。只有前缀对齐且启用 KV 注入，才可复用已有键值。直接文生图的首步自行建立前缀。</p>



<a name="hy-vision"></a>

**图 07　参考图双路条件 · 可选分支**

带参考图的 Instruct 系列在组装前缀时分别写入视觉语义和空间位置。直接文生图不经过此分支。

上层　[HunyuanImage 3.0 / Concat](#hy-series) · [AR → DiT / ImageCondition](#hy-bridge)

下层与关联图　[VAEEncoder · 编码 → VAEEncoder / VAEDecoder](#hy-vae)

[![图 07　参考图双路条件 · 可选分支](../assets/graphs/hy-vision.svg)](../assets/graphs/hy-vision.svg)

H、W 为参考图尺寸，h、w 为 VAE 网格，Rv 为语义投影后的行数。P 已包含语义与空间占位。

[Mermaid 源码](../assets/graphs/hy-vision.mmd)

<p>参考图的语义路径由 SigLIP2 编码并经投影对齐到主干宽度。另一条路径将 VAE latent 转成空间 token。两路根据各自的 mask 放回指定位置，语义 token 数由预处理后的网格决定。纯文生图不支付这两路编码开销。</p>



<a name="hy-vae"></a>

**图 08　AutoencoderKLConv3D · 编码与并行解码**

编码端服务于可选的参考图条件，解码端处理最后一次 Euler 更新后的 latent。两条路径在不同阶段调用。

上层　[HunyuanImage 3.0 / VAEDecoder](#hy-series) · [Instruct-Distil · Pipeline / VAEDecoder](#hy-overview) · [ImageCondition / VAEEncoder](#hy-vision)

[![图 08　AutoencoderKLConv3D · 编码与并行解码](../assets/graphs/hy-vae.svg)](../assets/graphs/hy-vae.svg)

3D 卷积的时间维 T = 1。编码末端将 1024 通道重排为 64 组，每组 16 通道取均值后与卷积输出相加。解码入口沿通道重复 32 次形成残差。h、w 表示单片网格，Nt 表示汇聚的切片总数，图示各片等形时的逻辑布局。

[Mermaid 源码](../assets/graphs/hy-vae.mmd)

<p>编码器的通道序列为 128、256、512、1024、1024。中间层由残差块、注意力、残差块组成。最终卷积给出 64 通道分布参数，对应 32 通道均值和 32 通道对数方差。生成时解码器从去噪后的 latent 开始，经过中间层、上采样和输出卷积。单图时间轴长度为 1。</p>

<a name="variants"></a>

## 3. 版本差异与权重布局

<a name="hy-guidance"></a>

**图 09　标准 CFG 与嵌入式引导 · 以 guidance 大于 1 为例**

标准 CFG 在模型预测之后组合两路输出。蒸馏版将引导强度与目标时间嵌入主干输入，单分支预测。

上层　[HunyuanImage 3.0 / CFG](#hy-series) · [HunyuanImage 3.0 / Guidance](#hy-series) · [Instruct-Distil · Pipeline / GuidanceEmbedder](#hy-overview)

下层与关联图　[DistilledForward · 主干 → DecoderLayer · 单层](#hy-block)

[![图 09　标准 CFG 与嵌入式引导 · 以 guidance 大于 1 为例](../assets/graphs/hy-guidance.svg)](../assets/graphs/hy-guidance.svg)

Pp 与 Pu 分别为条件和无条件前缀长度。标准 CFG 计算 u + g(c − u)，蒸馏版嵌入 g 和目标时间 r。每个样本的引导和时间参数均为标量。

[Mermaid 源码](../assets/graphs/hy-guidance.mmd)

<p>在当前 Omni 请求布局中，Base 和 Instruct 的生成段只有一个时间标记。标准 CFG 在引导强度大于 1 时构造条件和无条件两路，分别预测后再组合。引导强度不超过 1 时只走单路。Instruct 的视觉与指令条件改变前缀，图像网格大小不随提示长度改变。</p>


<p>Instruct-Distil 增加 guidance_emb 和 timestep_r_emb。两组双层 MLP 各有 [4096,256]、[4096,4096] 权重及对应偏置，合计新增 35,667,968 个元素。蒸馏版以单路运行，官方推荐 8 步。8 步与后文 Cache-DiT 是两个独立选择。</p>

<div><table>
<tr><th>检查点</th><th>分片 / 张量</th><th>文件总字节</th><th>权重核对方式</th></tr>
<tr><td>Base</td><td>32 / 5161</td><td>168,540,402,060</td><td>本地 safetensors 文件头</td></tr>
<tr><td>Instruct</td><td>32 / 5161</td><td>168,540,402,060</td><td>固定版本远端文件清单与索引</td></tr>
<tr><td>Instruct-Distil</td><td>32 / 5169</td><td>168,611,738,812</td><td>本地 safetensors 文件头</td></tr>
<tr><td>Instruct-Distil MXFP8</td><td>21 / 9425</td><td>88,718,895,230</td><td>含量化 scale 的本地文件头</td></tr></table></div>
<p>Base 和 Instruct 的文件大小相同，无法据此判断权重数值相同。两者均为 32 层、32 个 Q 头与 8 个 KV 头。Instruct 按配置推导 QKV [6144,4096]、每个专家 gate_and_up [6144,4096] 和 down [4096,3072]。其索引中存在对应键，未逐张量读取远端数据头，因此查询器只列实际扫描的检查点。</p>

<h3>3.1　权重查询与蒸馏版逐层明细</h3>


<p>对照原始权重与实际生成的 MXFP8 权重。总大小包含全部分片的头部、视觉编码、VAE 和其他模块，覆盖的范围大于纯 DiT。原始文件含 83,044,867,427 个存储元素。量化后的 scale 有单独的存储开销。</p>


<div><table>
<tr><th>模块与检查点</th><th>分片数</th><th>张量数</th><th>文件大小（GiB）</th><th>文件字节数</th></tr>
<tr><td>Instruct-Distil · 原始</td><td>32</td><td>5169</td><td>157.032</td><td>168,611,738,812</td></tr>
<tr><td>Instruct-Distil · MXFP8</td><td>21</td><td>9425</td><td>82.626</td><td>88,718,895,230</td></tr>
</table></div>
<h4>投影、MoE 和量化 scale</h4>
<div><table>
<tr><th>张量</th><th>权重 shape</th><th>原始 → MXFP8 文件中的单张量大小</th><th>重复次数</th></tr>
<tr><td>词嵌入和 lm_head</td><td>各 [133120,4096]</td><td>各 1040 MiB → 1040 MiB，均为 BF16</td><td>各 1</td></tr>
<tr><td>QKV 投影</td><td>[6144,4096]</td><td>48 → 24 MiB</td><td>32</td></tr>
<tr><td>输出投影</td><td>[4096,4096]</td><td>32 → 16 MiB</td><td>32</td></tr>
<tr><td>Q / K RMSNorm</td><td>各 [128]</td><td>原始 BF16 各 256 B</td><td>各 32</td></tr>
<tr><td>路由 gate.wg</td><td>[64,4096]</td><td>512 → 256 KiB</td><td>32</td></tr>
<tr><td>专家 gate_and_up</td><td>[6144,4096]</td><td>48 → 24 MiB</td><td>2048 路由 + 32 共享</td></tr>
<tr><td>专家 down</td><td>[4096,3072]</td><td>24 → 12 MiB</td><td>2048 路由 + 32 共享</td></tr>
<tr><td>MXFP8 scale</td><td>gate_and_up [6144,128]，down [4096,96]</td><td>U8 各 768 KiB 和 384 KiB</td><td>每组专家各 1</td></tr>
<tr><td>图像入口与出口卷积</td><td>[1024,32,3,3] 和 [32,1024,3,3]</td><td>原始 BF16 各 0.5625 MiB</td><td>各 1</td></tr>
<tr><td>SigLIP2 · 27 层</td><td>patch 投影 [1152,768]，Q [1152,1152]</td><td>视觉宽度 1152，MLP 4304</td><td>仅条件图像分支</td></tr>
</table></div>
<p>量化矩阵数据区为 F8_E4M3，沿输入维每 32 个元素对应一个 U8 scale。以单个专家为例，原始矩阵共 72 MiB，量化数据 36 MiB，另有 1.125 MiB 的 scale。原始 VAE 卷积以 F32 保存，量化目录的对应卷积以 BF16 保存。</p>


<h4>AutoencoderKLConv3D · 配置与卷积</h4>
<div><table>
<tr><th>参数</th><th>编码端</th><th>解码端</th></tr>
<tr><td>空间及时间比例</td><td>空间 16 × 16、时间 4</td><td>单图时间维固定为 1</td></tr>
<tr><td>五级通道</td><td>128 → 256 → 512 → 1024 → 1024</td><td>1024 → 1024 → 512 → 256 → 128</td></tr>
<tr><td>各级残差块</td><td>每级 2 个，另有中间 2 个</td><td>每级 3 个，另有中间 2 个</td></tr>
<tr><td>入口 Conv3d</td><td>[128,3,3,3,3]</td><td>[1024,32,3,3,3]</td></tr>
<tr><td>出口 Conv3d</td><td>[64,1024,3,3,3]</td><td>[3,128,3,3,3]</td></tr>
<tr><td>latent</td><td>64 个分布通道 → 32 个 latent 通道</td><td>解码前除以 scaling_factor ≈ 0.56267918</td></tr>
</table></div>
<p>卷积核轴序为 [输出通道,输入通道,时间,高,宽]。原始检查点中 vae.* 数据区合计 5,042,699,788 字节。文件 dtype 与推理时自动混合精度分开统计。</p>

<a name="optimization"></a>

## 4. 推理优化

<h3>4.1　蒸馏版计算量与算术强度</h3>


<p>以下取后续一次完整前向，S = 4099，乘加计 2 FLOP。K = P + S 是可供访问的键长度。矩阵乘估算不含归一化、非线性、通信、VAE 与对齐开销。</p>

<div><table><tr><th>每层模块</th><th>逻辑 FLOP</th><th>数值</th></tr>
<tr><td>QKV 和输出</td><td>2 S D (6144 + D)</td><td>343.85 GFLOP</td></tr>
<tr><td>QKᵀ 和 AV</td><td>4 S K D</td><td>P = 0 时 275.28 GFLOP</td></tr>
<tr><td>路由打分</td><td>2 S D E</td><td>2.15 GFLOP</td></tr>
<tr><td>8 路专家 + 共享</td><td>6 S D I (8 + 1)</td><td>2785.18 GFLOP</td></tr></table></div><p>仅专家矩阵每层常驻 65 × 3 × 4096 × 3072 个参数，每个位置激活其中 9 份。按 BF16 计算，K/V 每个前缀位置跨 32 层为 2 × 8 × 128 × 2 × 32 = 128 KiB。P = 512 时合计 64 MiB，未计分页余量与副本。</p>


<p>对 M×K 乘 K×N，假设每个 BF16 元素只读写一次，算术强度为 2MKN / [2(MK + KN + MN)] FLOP/B。路由不均会改变单专家的 M。该估算无法直接预测四卡墙钟时延。</p>


<h3>4.2　四卡并行和解码</h3>


<div><table>
<tr><th scope="col">方式</th><th scope="col">Attention</th><th scope="col">MoE</th></tr>
<tr><td>TP4</td><td>每卡 8 个 Q 头和 2 个 KV 头，合并输出投影结果</td><td>专家内部矩阵按张量并行切分，EP 单独配置</td></tr>
<tr><td>纯 SP4</td><td>按序列切分动态位置，Ulysses 在序列与头分片间交换数据</td><td>TP = 1，EP 关闭，每卡保留完整专家权重，处理本地序列</td></tr>
<tr><td>SP4 + EP4</td><td>保留序列并行</td><td>分布放置路由专家，按路由交换 token，合并结果</td></tr>
</table></div>


<a name="hy-sp"></a>

**图 10　纯 SP4 · 首步保留前缀，动态段单独切分**

这是 DecoderLayer 堆叠前后的并行布局。前缀保留在每个 rank，动态序列切分后进入主干，最后汇聚并裁剪。

上层　[Instruct-Distil · Pipeline / DecoderLayer](#hy-overview)

下层与关联图　[DecoderLayer · 展开 → DecoderLayer · 单层](#hy-block)

[![图 10　纯 SP4 · 首步保留前缀，动态段单独切分](../assets/graphs/hy-sp.svg)](../assets/graphs/hy-sp.svg)

此图的 P 仅指本次参与计算的前缀行数，后续步 P = 0。图中分片后展示单卡范围，汇聚后恢复为全局范围。

[Mermaid 源码](../assets/graphs/hy-sp.mmd)


<p>以没有外部 KV 注入的请求为例。每个 rank 的首步查询长 P + 1025，后续为 1025。汇聚时仅拼接各卡动态段，保留一份前缀。四份查询长度直接相加会把首步前缀重复计算。</p>


<p>SP4 首步按生成时间标记分离前缀。动态段补齐至 4100 个位置，每卡 1025 个，汇聚后去掉 1 个填充位。位置索引和旋转编码同步分片。后续步没有新的文本输入。</p>


<h4>SP4 下的 VAE 峰值显存</h4>
<p>纯 SP4 复制专家权重，实测整图解码时显存不足。把最终 latent 按空间切片分发给四卡解码，再汇聚拼接成图，纯 SP4 才完成本轮测试。若需要留出显存，TP4 加四卡切片只慢 22.33 ms，峰值保留显存低 63.28 GiB。</p>


<p><a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/hunyuan_image3_transformer.py#L2114-L2186">序列分片计划</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/hunyuan_image3_transformer.py#L2582-L2620">补齐与长度计算</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/pipeline_hunyuan_image3.py#L462-L482">投影与时间条件</a></p>


<h3>4.3　低精度、融合和分页缓存</h3>


<div><table><tr><th>优化维度</th><th>实施位置</th><th>结论边界</th></tr>
<tr><td>低精量化</td><td>W8A8 MXFP8 离线权重</td><td>对照固定 TP4，见下节</td></tr>
<tr><td>融合算子</td><td>2D RoPE、三处 RMSNorm</td><td>保留原生实现作为回退</td></tr>
<tr><td>注意力后端</td><td>图像区全连接，文本区因果</td><td>没有单独的稀疏 FA 加速结论</td></tr>
<tr><td>分页 KV</td><td>调度器按页管理 KV，每卡池 1 GiB</td><td>BF16 TP4，关闭跨请求前缀复用，DiT 1203.33 → 1177.18 ms</td></tr>
<tr><td>少步蒸馏</td><td>guidance 与 r 参与每一步</td><td>8 步权重，未做与非蒸馏版的同条件对照</td></tr>
<tr><td>跨步缓存</td><td>仅在第 5、7 步复用剩余层</td><td>独立五场景对照，保留 8 次调度更新</td></tr></table></div>
<h3>4.4　Cache-DiT · 8 次更新与 6 次完整前向</h3>




<a name="hy-cache"></a>

**图 11　跨步残差 · 完整步和复用步**

在去噪循环中复用主干残差。完整步计算 32 层，复用步只运行首层，两者都保留输出头和调度更新。

上层　[Instruct-Distil · Pipeline / DecoderLayer](#hy-overview)

下层与关联图　[完整步首层 / DecoderLayer · 展开 → DecoderLayer · 单层](#hy-block) · [复用步首层 / DecoderLayer · 展开 → DecoderLayer · 单层](#hy-block) · [完整步后 31 层 / DecoderLayer · 展开 → DecoderLayer · 单层](#hy-block)

[![图 11　跨步残差 · 完整步和复用步](../assets/graphs/hy-cache.svg)](../assets/graphs/hy-cache.svg)

以蒸馏版后续步为例，显示汇聚后的全局等价形状。残差在隐藏状态空间相加，输出头才恢复 32 通道。

[Mermaid 源码](../assets/graphs/hy-cache.mmd)


<p>前缀 KV 缓存复用文本条件。Cache-DiT 则跨去噪步复用主干残差。选择任一步，查看当步执行的层和残差来源。</p>


<p>第 1 至 8 步依次执行 32、32、32、32、1、32、1、32 层。第 5 步读第 4 步残差，第 7 步读第 6 步残差。</p>


<div>6 × 32 + 2 × 1 = 194 层次 / 请求　相对 256 层次减少 24.22%</div>
<p>使用静态 medium 掩码，Fn = 1，Bn = 0。复用步仍执行首层、输出头和调度器。层调用次数的降幅不能直接当作 E2E 收益，VAE 解码等阶段仍要执行。</p>

<a name="performance"></a>

## 5. 性能数据 · Instruct-Distil

<p>以下仅为 Ascend 950DT 四卡、1024 × 1024 文生图历史实测，不含 AR 改写或条件图编码。Base 和 Instruct 未做同条件测速。</p>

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
<p>基线使用算子回退版本。融合 RMSNorm 一项同时恢复 Q/K、层输入和注意力后三处实现。量化使用 msModelSlim 离线生成的 MXFP8 权重，参考 <a href="https://github.com/vllm-project/vllm-omni/pull/2979">Omni PR #2979</a>。</p>


<div>VAE 切片与 AllGather Mesh 同时启用。固定 HCCL_ALGO=allgather:mesh 后，单独启用切片使 E2E 从 1461.24 降至 1251.13 ms，降幅 14.38%。该通信配置用于避开测试环境中默认 AllGather 路径的超时。</div>
<h3>5.2　五场景缓存对照</h3>


<p>两组均使用 MXFP8、纯 SP4、四卡 VAE 切片和 AllGather Mesh。箭头从关闭缓存指向开启 Cache-DiT，时延单位 ms。这里使用各场景自己的无缓存基线，不与上表累计。</p>


<div><table>
<tr><th scope="col">场景</th><th scope="col">DiT P50</th><th scope="col">降幅</th><th scope="col">E2E P50</th><th scope="col">降幅</th><th scope="col">PSNR</th></tr>
<tr><td> 山谷风光 </td><td> 879.58 → 673.35 </td><td> 23.45% </td><td> 1267.09 → 1063.28 </td><td> 16.08% </td><td> 30.27 dB </td></tr>
<tr><td> 人物肖像 </td><td> 883.28 → 672.93 </td><td> 23.81% </td><td> 1273.01 → 1058.46 </td><td> 16.85% </td><td> 36.93 dB </td></tr>
<tr><td> 英文招牌 </td><td> 872.20 → 671.65 </td><td> 22.99% </td><td> 1254.37 → 1050.59 </td><td> 16.25% </td><td> 34.56 dB </td></tr>
<tr><td> 几何物体构图 </td><td> 875.62 → 674.08 </td><td> 23.02% </td><td> 1260.27 → 1061.85 </td><td> 15.74% </td><td> 42.72 dB </td></tr>
<tr><td> 中文水墨插画 </td><td> 882.48 → 672.81 </td><td> 23.76% </td><td> 1262.40 → 1071.91 </td><td> 15.09% </td><td> 38.28 dB </td></tr>
</table></div>
<p>人物肖像的端到端降幅最大。山谷风光的 PSNR 最低，适合优先复核细节。PSNR 比较每组首个正式请求与同 seed 无缓存图的像素差异，无法单独判断语义或文字准确性。</p>


<h4>复核口径</h4>
<p>两轮均为 1024 × 1024、8 步、batch 1、seed 42、guidance 2.5。每种配置每个提示词预热 2 次，计时 10 次。DiT 与 VAE 分段同步设备，取各段四卡最大耗时。E2E 从 generate 调用至返回图像，包含框架开销。多场景共 100 个正式请求，逐卡核对了各步执行层数。</p>


<p>配置来自 Instruct-Distil 检查点。核对 vLLM-Omni a72de0985 的 8 个模型源文件与运行容器文件摘要。性能数字来自既有四卡记录，本次未重跑推理。<a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/pipeline_hunyuan_image3.py#L2332-L2400">逐步执行入口</a> · <a href="#path">返回生成路径 ↑</a></p>

<a name="refs"></a>

## 6. 参考资料

<p><a href="https://huggingface.co/tencent/HunyuanImage-3.0">Base</a> · <a href="https://huggingface.co/tencent/HunyuanImage-3.0-Instruct">Instruct</a> · <a href="https://huggingface.co/tencent/HunyuanImage-3.0-Instruct/blob/2ec2c78bee7d4b94157341fba86c4c2c7b1858b2/config.json">固定版本配置</a> · <a href="https://huggingface.co/tencent/HunyuanImage-3.0-Instruct/blob/2ec2c78bee7d4b94157341fba86c4c2c7b1858b2/model.safetensors.index.json">权重索引</a></p>

<p><a href="https://huggingface.co/tencent/HunyuanImage-3.0-Instruct-Distil">蒸馏检查点</a> · <a href="https://github.com/Tencent-Hunyuan/HunyuanImage-3.0">模型实现</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/pipeline_hunyuan_image3.py#L1485-L1521">掩码构造</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/autoencoder.py#L145-L316">VAE</a> · <a href="https://github.com/vllm-project/vllm-omni/blob/a72de0985bdc15c2b4fd9690fc895f0bb46ce2c7/vllm_omni/diffusion/models/hunyuan_image3/hunyuan_image3_transformer.py#L865-L891">旋转计算</a></p>
