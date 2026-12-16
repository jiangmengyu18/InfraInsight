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
          81.84376,
          45.48736,
          4.57662,
          14.80144
        ]
      },
      {
        "id": "E",
        "op": "EditingPro",
        "to": "vi-editing",
        "kind": "展开",
        "box": [
          47.7564,
          45.48736,
          4.65173,
          14.80144
        ]
      },
      {
        "id": "M",
        "op": "DenseFFN",
        "to": "vi-mini",
        "kind": "展开",
        "box": [
          14.16683,
          45.48736,
          4.78288,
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
          1.0389,
          9.31727,
          13.86802,
          3.29317
        ]
      },
      {
        "id": "C",
        "op": "Conditioning",
        "to": "vi-condition",
        "kind": "展开",
        "box": [
          66.38261,
          9.31727,
          13.42568,
          3.29317
        ]
      },
      {
        "id": "P",
        "op": "PortraitPrefill",
        "to": "vi-prefill",
        "kind": "展开",
        "box": [
          47.03541,
          17.99197,
          13.67287,
          3.29317
        ]
      },
      {
        "id": "D",
        "op": "DecodeChunk",
        "to": "vi-decode",
        "kind": "展开",
        "box": [
          47.68745,
          35.34137,
          14.73281,
          3.29317
        ]
      },
      {
        "id": "M",
        "op": "Refiner",
        "to": "vi-refine",
        "kind": "展开",
        "box": [
          70.36371,
          70.04016,
          9.82035,
          3.29317
        ]
      },
      {
        "id": "L",
        "op": "LightVAE",
        "to": "vi-codec",
        "kind": "展开",
        "box": [
          69.69751,
          78.71486,
          11.15273,
          3.29317
        ]
      }
    ]
  },
  "vi-prefill": {
    "title": "PortraitPrefill · 肖像前向与每层缓存写入",
    "note": "仅 Avatar 首次 infer 读取 cond_video_latent。在 t = 0 执行一次 forward_with_context，commit=True，直接保留肖像作为首帧。",
    "links": []
  },
  "vi-decode": {
    "title": "DecodeChunk · 单次速度预测与 Euler 更新",
    "note": "每个主体 Chunk 执行三次速度预测。前两次的 z_next 回到下一步输入，第三次交付主体 latent。首个 Chunk 还在 t = 0 单独写回干净历史。",
    "links": [
      {
        "id": "B",
        "op": "MoEBlock.avatar",
        "to": "vi-block",
        "kind": "展开",
        "box": [
          27.11034,
          42.75996,
          20.12949,
          3.98445
        ]
      },
      {
        "id": "VH",
        "op": "VideoHistory",
        "to": "vi-history",
        "kind": "缓存来源",
        "box": [
          33.70044,
          32.26433,
          14.08829,
          3.98445
        ]
      }
    ]
  },
  "vi-condition": {
    "title": "Conditioning · 音频切片与有效文本",
    "note": "音频分为肖像、主体和精修三条路径。文本完成掩码筛选后进入主干的 c_embed。",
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
    "note": "对应 Pro 主干的 29 层。视频与音频共用一次 MoEAttention.avatar 调用，各自更新两次残差。",
    "links": [
      {
        "id": "A",
        "op": "MoEAttention.avatar",
        "to": "vi-attn",
        "kind": "展开",
        "box": [
          49.33476,
          23.64563,
          16.05508,
          2.61313
        ]
      },
      {
        "id": "MO",
        "op": "MoE",
        "to": "vi-moe",
        "kind": "展开",
        "box": [
          77.70289,
          67.87763,
          6.73464,
          2.61313
        ]
      }
    ]
  },
  "vi-attn": {
    "title": "MoEAttention.avatar · 视频与音频 Query",
    "note": "同一层先调用 attend(q, …)，再调用 attend(aq, …)。视频和音频各用一套投影，当前音频 KV 供两路读取。",
    "links": [
      {
        "id": "QR",
        "op": "apply_rotary",
        "to": "vi-rope",
        "kind": "展开",
        "scope": "视频Q",
        "box": [
          0.54249,
          52.29295,
          6.98191,
          2.8063
        ]
      },
      {
        "id": "KR",
        "op": "apply_rotary",
        "to": "vi-rope",
        "kind": "展开",
        "scope": "视频K",
        "box": [
          11.3867,
          37.50856,
          6.98191,
          2.8063
        ]
      },
      {
        "id": "AQ",
        "op": "apply_rotary",
        "to": "vi-rope",
        "kind": "展开",
        "scope": "音频Q",
        "box": [
          71.63414,
          59.68515,
          6.98191,
          2.8063
        ]
      },
      {
        "id": "ARO",
        "op": "apply_rotary",
        "to": "vi-rope",
        "kind": "展开",
        "scope": "音频K",
        "box": [
          56.20922,
          44.90075,
          6.98191,
          2.8063
        ]
      }
    ]
  },
  "vi-rope": {
    "title": "apply_rotary · 视频三轴与音频时间轴",
    "note": "展开当前 Chunk 的 Q 或 K。归一化和旋转保持原形状，视频身份向量由调用方在返回后相加。",
    "links": []
  },
  "vi-moe": {
    "title": "MoE · 路由与专家",
    "note": "仅在 MoEBlock.avatar 第 1–28 层的第二条残差路径执行。每卡输入和输出均为 [432,4096]，第 0 层绕过该分支。",
    "links": []
  },
  "vi-refine": {
    "title": "Refiner · 单步速度修正与跨 Chunk 锚点",
    "note": "接收低分辨率 latent 和 DAC 特征。前缀拼接、升采样与单步修正均在此处展示，结果返回调用方解码。",
    "links": [
      {
        "id": "D",
        "op": "RefinerBlock",
        "to": "vi-refblock",
        "kind": "展开",
        "box": [
          44.33022,
          56.08602,
          19.11067,
          1.76344
        ]
      }
    ]
  },
  "vi-refblock": {
    "title": "RefinerBlock · 单层",
    "note": "展开 Avatar 精修器 24 层中的一层。联合注意力后，视频和音频分别更新各自的残差与 FFN。",
    "links": [
      {
        "id": "A",
        "op": "RefinerAttention",
        "to": "vi-joint",
        "kind": "展开",
        "box": [
          11.87233,
          22.72416,
          23.63467,
          2.8063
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
          8.83009,
          11.27308,
          13.44572,
          3.98445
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
          22.26403,
          11.27308,
          18.36895,
          3.98445
        ]
      },
      {
        "id": "D",
        "op": "DistilledForward",
        "to": "hy-overview",
        "kind": "展开",
        "box": [
          52.92033,
          21.76871,
          20.36781,
          3.98445
        ]
      },
      {
        "id": "G",
        "op": "StandardCFG",
        "to": "hy-guidance",
        "kind": "展开",
        "box": [
          17.54742,
          32.26433,
          18.35625,
          3.98445
        ]
      },
      {
        "id": "V",
        "op": "VAEDecoder",
        "to": "hy-vae",
        "kind": "展开",
        "box": [
          54.28532,
          74.24684,
          17.63783,
          3.98445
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
          32.99424,
          52.32362,
          18.13885,
          4.93619
        ]
      },
      {
        "id": "D",
        "op": "DecoderLayer",
        "to": "hy-sp",
        "kind": "并行布局",
        "box": [
          32.99424,
          52.32362,
          18.13885,
          4.93619
        ]
      },
      {
        "id": "D",
        "op": "DecoderLayer",
        "to": "hy-cache",
        "kind": "跨步复用",
        "box": [
          32.99424,
          52.32362,
          18.13885,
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
          2.75814,
          27.55228,
          61.05612,
          5.04305
        ]
      },
      {
        "id": "F",
        "op": "SparseMoE",
        "to": "hy-moe",
        "kind": "展开",
        "box": [
          10.56254,
          67.40467,
          45.48234,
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
    "note": "从动态序列切分到隐藏状态汇聚和裁剪。结果交还上层 Select。前缀保留在每个 rank。",
    "links": [
      {
        "id": "L",
        "op": "DecoderLayer",
        "to": "hy-block",
        "kind": "展开",
        "box": [
          25.14409,
          42.75996,
          61.26059,
          3.98445
        ]
      }
    ]
  },
  "hy-cache": {
    "title": "Cache-DiT · 跨步复用",
    "note": "在去噪循环中复用主干残差。完整步计算 32 层，复用步只运行首层，两者都保留输出头和调度更新。",
    "links": [
      {
        "id": "A",
        "op": "DecoderLayer",
        "to": "hy-block",
        "kind": "展开",
        "scope": "完整步首层",
        "box": [
          16.5652,
          21.98582,
          16.53575,
          5.8156
        ]
      },
      {
        "id": "D",
        "op": "DecoderLayer",
        "to": "hy-block",
        "kind": "展开",
        "scope": "复用步首层",
        "box": [
          79.58448,
          55.88652,
          16.53575,
          5.8156
        ]
      },
      {
        "id": "B",
        "op": "DecoderLayer",
        "to": "hy-block",
        "kind": "展开",
        "scope": "完整步后 31 层",
        "box": [
          24.90149,
          40.56738,
          19.96345,
          5.8156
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
          60.70416,
          86.19173,
          29.73567,
          3.60598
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
          3.24712,
          40.83641,
          30.50354,
          5.04305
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
