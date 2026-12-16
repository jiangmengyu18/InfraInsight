const diagramIndex = {
  "vi-series": {
    "title": "Vidu S3 · 任务入口与主干选择",
    "note": "Avatar Pro 展示双 Chunk 生成，Editing Pro 展示单个编辑 Chunk。Mini 栏只标出替换专家层的稠密 FFN 所在位置。",
    "links": [
      {
        "id": "A",
        "op": "AvatarPro",
        "to": "vi-overview",
        "kind": "展开",
        "box": [
          83.21071,
          45.48736,
          4.1547,
          14.80144
        ]
      },
      {
        "id": "E",
        "op": "EditingPro",
        "to": "vi-editing",
        "kind": "展开",
        "box": [
          48.73484,
          45.48736,
          4.22289,
          14.80144
        ]
      },
      {
        "id": "M",
        "op": "DenseFFN",
        "to": "vi-mini",
        "kind": "展开",
        "box": [
          13.28482,
          45.48736,
          4.34196,
          14.80144
        ]
      }
    ]
  },
  "vi-overview": {
    "title": "Avatar Pro · 两个 Chunk 的离线调用顺序",
    "note": "先预填充一次肖像，再生成两个主体 Chunk。主干输出暂存到 CPU，随后按 Chunk 精修和解码。",
    "links": [
      {
        "id": "V",
        "op": "WanEncoder",
        "to": "vi-encoder",
        "kind": "展开",
        "box": [
          0.65348,
          9.8919,
          11.56417,
          3.03569
        ]
      },
      {
        "id": "C",
        "op": "Conditioning",
        "to": "vi-condition",
        "kind": "展开",
        "box": [
          66.77654,
          9.8919,
          11.19531,
          3.03569
        ]
      },
      {
        "id": "P",
        "op": "PortraitPrefill",
        "to": "vi-prefill",
        "kind": "展开",
        "box": [
          46.91464,
          19.19147,
          11.40144,
          3.03569
        ]
      },
      {
        "id": "D",
        "op": "DecodeChunk",
        "to": "vi-decode",
        "kind": "展开",
        "box": [
          46.89358,
          36.48749,
          12.2853,
          3.03569
        ]
      },
      {
        "id": "M",
        "op": "Refiner",
        "to": "vi-refine",
        "kind": "展开",
        "box": [
          68.57744,
          69.7764,
          8.18892,
          3.03569
        ]
      },
      {
        "id": "L",
        "op": "LightVAE",
        "to": "vi-codec",
        "kind": "展开",
        "box": [
          68.02191,
          79.07597,
          9.29997,
          3.03569
        ]
      }
    ]
  },
  "vi-prefill": {
    "title": "PortraitPrefill · 肖像前向与每层缓存写入",
    "note": "PortraitPrefill 读取 PortraitLatent、PrefillAudioFeatures 和 TextFeatures。在 t = 0 提交 VideoHistory、AudioHistory 和 CaptionCache，保留肖像作为首帧。",
    "links": []
  },
  "vi-decode": {
    "title": "DecodeChunk · 单次速度预测与 Euler 更新",
    "note": "每个主体 Chunk 复用同一份 ChunkAudioFeatures，执行三次速度预测。中间结果作为下一步 NoisyLatent，第三次更新得到 BodyLatent。首个 Chunk 还在 t = 0 写回干净历史。",
    "links": [
      {
        "id": "B",
        "op": "MoEBlock.avatar",
        "to": "vi-block",
        "kind": "展开",
        "box": [
          30.0998,
          43.72253,
          16.53962,
          3.91745
        ]
      },
      {
        "id": "VH",
        "op": "VideoHistory",
        "to": "vi-history",
        "kind": "缓存来源",
        "box": [
          36.26062,
          33.4034,
          11.57581,
          3.91745
        ]
      }
    ]
  },
  "vi-condition": {
    "title": "Conditioning · 音频切片与有效文本",
    "note": "Waveform 编码后分三路。PrefillAudioFeatures 送入 PortraitPrefill，ChunkAudioFeatures 送入 DecodeChunk，RefinerDAC 仅送入 Refiner。",
    "links": []
  },
  "vi-encoder": {
    "title": "WanEncoder · 肖像编码",
    "note": "肖像 RGB 转为首帧 latent，送入 PortraitPrefill 并保留到第一次主体拼接。",
    "links": []
  },
  "vi-codec": {
    "title": "LightVAE · Avatar 视频解码",
    "note": "在精修器交付高分辨率 latent 后解码。卷积状态跨 Chunk 传递。",
    "links": []
  },
  "vi-block": {
    "title": "MoEBlock.avatar · 主体 Chunk 的单层残差",
    "note": "29 层沿用相同接口。每层接收 VideoTokens 与 AudioTokens，将 VideoStates 与 AudioStates 交给下一层。末层仅 VideoStates 送到 FinalLayer。",
    "links": [
      {
        "id": "A",
        "op": "MoEAttention.avatar",
        "to": "vi-attn",
        "kind": "展开",
        "box": [
          47.73915,
          23.64563,
          13.66476,
          2.61313
        ]
      },
      {
        "id": "MO",
        "op": "MoE",
        "to": "vi-moe",
        "kind": "展开",
        "box": [
          78.40671,
          67.87763,
          5.73197,
          2.61313
        ]
      }
    ]
  },
  "vi-attn": {
    "title": "MoEAttention.avatar · 视频与音频 Query",
    "note": "VideoAttnIn 和 AudioAttnIn 已分别调制。先计算视频 Query，再计算音频 Query。VideoAttnOut 和 AudioAttnOut 返回各自的残差支路。",
    "links": [
      {
        "id": "QR",
        "op": "apply_rotary",
        "to": "vi-rope",
        "kind": "展开",
        "scope": "VideoQ",
        "ports": [
          "VideoQ",
          "RotVideoQ"
        ],
        "box": [
          24.34793,
          51.6705,
          5.38385,
          2.77289
        ]
      },
      {
        "id": "KR",
        "op": "apply_rotary",
        "to": "vi-rope",
        "kind": "展开",
        "scope": "VideoK",
        "ports": [
          "VideoK",
          "RotVideoK"
        ],
        "box": [
          12.28445,
          37.06209,
          5.38385,
          2.77289
        ]
      },
      {
        "id": "AQ",
        "op": "apply_rotary",
        "to": "vi-rope",
        "kind": "展开",
        "scope": "AudioQ",
        "ports": [
          "AudioQ",
          "RotAudioQ"
        ],
        "box": [
          93.88355,
          60.16502,
          5.38385,
          2.77289
        ]
      },
      {
        "id": "ARO",
        "op": "apply_rotary",
        "to": "vi-rope",
        "kind": "展开",
        "scope": "AudioK",
        "ports": [
          "AudioK",
          "RotAudioK"
        ],
        "box": [
          76.76616,
          44.36629,
          5.38385,
          2.77289
        ]
      }
    ]
  },
  "vi-rope": {
    "title": "apply_rotary · 视频三轴与音频时间轴",
    "note": "各箭头分别代表一次调用。VideoQ 与 VideoK 独立执行同一流程，AudioQ 与 AudioK 同理。视频身份向量在调用方相加。",
    "links": []
  },
  "vi-moe": {
    "title": "MoE · 路由与专家",
    "note": "仅在 MoEBlock.avatar 第 1–28 层的第二条残差路径执行。每卡输入和输出均为 [432,4096]，第 0 层绕过该分支。",
    "links": []
  },
  "vi-refine": {
    "title": "Refiner · 单步速度修正与跨 Chunk 锚点",
    "note": "精修器接收 LowLatent、AnchorLatent 和 RefinerDAC。RefinerDAC 投影成 RefAudioTokens，视频分支输出 RefinedLatent 后交给 LightVAE。",
    "links": [
      {
        "id": "D",
        "op": "RefinerBlock",
        "to": "vi-refblock",
        "kind": "展开",
        "box": [
          47.53081,
          56.22876,
          17.65241,
          1.69913
        ]
      }
    ]
  },
  "vi-refblock": {
    "title": "RefinerBlock · 单层",
    "note": "单层接收 RefVideoTokens 和 RefAudioTokens。RefVideoStates 与 RefAudioStates 传给下一层，末层仅 RefVideoStates 进入输出头。",
    "links": [
      {
        "id": "A",
        "op": "RefinerAttention",
        "to": "vi-joint",
        "kind": "展开",
        "box": [
          12.46103,
          23.97806,
          22.12028,
          2.67729
        ]
      }
    ]
  },
  "vi-joint": {
    "title": "RefinerAttention",
    "note": "位于 RefinerBlock 第一次调制与残差相加之间。这里拼接视频和音频 Q/K/V，与主干的分流注意力区别开来。",
    "links": []
  },
  "vi-mini": {
    "title": "DenseBlock · 视频 FFN",
    "note": "Mini 主干共 24 层。只展开每层视频注意力残差之后的稠密 FFN，两个任务均无专家路由。",
    "links": []
  },
  "vi-editing": {
    "title": "Editing Pro · 两步预测与源 KV 复用",
    "note": "首次构造文本和参考图静态条件。每个 Chunk 第一次预测建立工作区，第二次仅覆盖目标 K/V。该路径不使用 Avatar 音频。",
    "links": [
      {
        "id": "RC",
        "op": "prefill_editing",
        "to": "vi-static",
        "kind": "展开",
        "box": [
          9.52518,
          12.76514,
          12.11483,
          3.91745
        ]
      }
    ]
  },
  "vi-static": {
    "title": "prefill_editing · 静态条件预计算",
    "note": "forward_step 在 static_conditions 为空时逐层执行 MoEBlock.prefill_editing。静态条件只含参考图和文本，不写入源帧。",
    "links": []
  },
  "vi-history": {
    "title": "VideoHistory · 固定前缀和滑动历史",
    "note": "对应 DecodeChunk 读取的历史视频 KV。前缀包含肖像和首个干净主体，滚动区仅在提交后更新。",
    "links": []
  },
  "hy-series": {
    "title": "HunyuanImage 3.0 · 版本选择和最终解码",
    "note": "Base 与 Instruct 可使用标准 CFG，Instruct-Distil 走单路预测。每轮只选择一条路径，最后一次更新后才进入 VAE。",
    "links": [
      {
        "id": "A",
        "op": "PreparePrefix",
        "to": "hy-bridge",
        "kind": "展开",
        "box": [
          77.94578,
          11.08351,
          13.99312,
          3.91745
        ]
      },
      {
        "id": "D",
        "op": "DistilledForward",
        "to": "hy-overview",
        "kind": "展开",
        "box": [
          31.39871,
          21.40264,
          15.51581,
          3.91745
        ]
      },
      {
        "id": "G",
        "op": "StandardCFG",
        "to": "hy-guidance",
        "kind": "展开",
        "box": [
          59.18057,
          31.72177,
          13.98344,
          3.91745
        ]
      },
      {
        "id": "V",
        "op": "VAEDecoder",
        "to": "hy-vae",
        "kind": "展开",
        "box": [
          32.43854,
          72.99828,
          13.43617,
          3.91745
        ]
      }
    ]
  },
  "hy-overview": {
    "title": "DistilledForward · 单次蒸馏预测",
    "note": "从前缀与当前 latent 开始，把引导强度和下一时间步嵌入序列。预测值返回上层 EulerStep。",
    "links": [
      {
        "id": "D",
        "op": "DecoderLayer",
        "to": "hy-block",
        "kind": "展开",
        "box": [
          36.55771,
          52.32362,
          17.1742,
          4.93619
        ]
      },
      {
        "id": "D",
        "op": "DecoderLayer",
        "to": "hy-sp",
        "kind": "并行布局",
        "box": [
          36.55771,
          52.32362,
          17.1742,
          4.93619
        ]
      },
      {
        "id": "D",
        "op": "DecoderLayer",
        "to": "hy-cache",
        "kind": "跨步复用",
        "box": [
          36.55771,
          52.32362,
          17.1742,
          4.93619
        ]
      }
    ]
  },
  "hy-block": {
    "title": "DecoderLayer · 单层",
    "note": "展开 32 层主干中的一层。HunYuanAttention 与 SparseMoE 分别位于第一、第二条残差路径。",
    "links": [
      {
        "id": "A",
        "op": "HunYuanAttention",
        "to": "hy-attn",
        "kind": "展开",
        "box": [
          2.43352,
          27.55228,
          53.8701,
          5.04305
        ]
      },
      {
        "id": "F",
        "op": "SparseMoE",
        "to": "hy-moe",
        "kind": "展开",
        "box": [
          12.42425,
          67.40467,
          40.12928,
          5.04305
        ]
      }
    ]
  },
  "hy-attn": {
    "title": "HunYuanAttention",
    "note": "输入来自第一处 RMSNorm。图像分支先旋转 Q/K 再归一化，输出投影后回到 DecoderLayer 的第一次 Add。",
    "links": []
  },
  "hy-moe": {
    "title": "SparseMoE",
    "note": "输入来自第二处 RMSNorm。共享分支与路由专家并行计算，合并结果返回 DecoderLayer 的第二次 Add。",
    "links": []
  },
  "hy-sp": {
    "title": "SP4 · 序列切分",
    "note": "从全局 LayerIn 分离前缀与动态段。DecoderLayer 两侧标注本卡 LayerIn 和 LayerOut，汇聚裁剪后的全局 LayerOut 返回 Select。",
    "links": [
      {
        "id": "L",
        "op": "DecoderLayer",
        "to": "hy-block",
        "kind": "展开",
        "box": [
          25.80618,
          48.98666,
          48.67466,
          3.55101
        ]
      }
    ]
  },
  "hy-cache": {
    "title": "Cache-DiT · 跨步复用",
    "note": "以没有新增前缀的后续步为例。完整步首层的 LayerOut 成为后 31 层的 LayerIn。复用步将首层输出与已缓存残差相加得到最终 LayerOut。",
    "links": [
      {
        "id": "A",
        "op": "DecoderLayer",
        "to": "hy-block",
        "kind": "展开",
        "scope": "完整步首层",
        "box": [
          18.33858,
          19.06519,
          15.05533,
          5.04305
        ]
      },
      {
        "id": "D",
        "op": "DecoderLayer",
        "to": "hy-block",
        "kind": "展开",
        "scope": "复用步首层",
        "box": [
          80.73574,
          61.74662,
          15.05533,
          5.04305
        ]
      },
      {
        "id": "B",
        "op": "DecoderLayer",
        "to": "hy-block",
        "kind": "展开",
        "scope": "完整步后 31 层",
        "box": [
          25.83708,
          48.46248,
          18.17616,
          5.04305
        ]
      }
    ]
  },
  "hy-bridge": {
    "title": "PreparePrefix · 模板、可选 AR 与前缀重建",
    "note": "直接文生图从模板进入 BuildLayout。需要改写时先生成文本，重建布局后仅保留对齐的前缀缓存。",
    "links": [
      {
        "id": "M",
        "op": "ImageCondition",
        "to": "hy-vision",
        "kind": "展开",
        "box": [
          55.20041,
          86.40222,
          25.86579,
          3.55101
        ]
      }
    ]
  },
  "hy-vision": {
    "title": "ImageCondition · 双路参考图条件",
    "note": "带参考图时将语义和空间特征写入前缀占位。输出保持前缀长度。",
    "links": [
      {
        "id": "E",
        "op": "VAEEncode",
        "to": "hy-encoder",
        "kind": "展开",
        "box": [
          6.98045,
          39.97111,
          24.76571,
          4.93619
        ]
      }
    ]
  },
  "hy-encoder": {
    "title": "VAEEncode · 参考图编码与采样",
    "note": "在参考图空间分支中生成 latent，返回后移除时间维并通过 UNetDown。",
    "links": []
  },
  "hy-vae": {
    "title": "VAEDecoder · 分片解码与拼接",
    "note": "最终 latent 完成缩放和升维后进入解码器，拼接输出返回上层移除时间维。",
    "links": []
  },
  "hy-guidance": {
    "title": "StandardCFG · 双路预测合并",
    "note": "仅展开标准 CFG 的输出组合。Instruct-Distil 的引导在 DistilledForward 内完成。",
    "links": []
  }
};
