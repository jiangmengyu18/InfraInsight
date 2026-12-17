const diagramIndex = {
  "vi-series": {
    "title": "Vidu S3 · 任务入口与主干选择",
    "note": "Avatar 用肖像与语音驱动生成，Editing 用源视频、参考图和静态编辑指令。选择任务进入离线流程，Mini 栏单独展开稠密 FFN。",
    "links": [
      {
        "id": "A",
        "op": "AvatarPro",
        "to": "vi-overview",
        "kind": "展开",
        "box": [
          82.88806,
          45.48736,
          4.23455,
          14.80144
        ]
      },
      {
        "id": "E",
        "op": "EditingPro",
        "to": "vi-editing",
        "kind": "展开",
        "box": [
          49.55445,
          45.48736,
          4.30405,
          14.80144
        ]
      },
      {
        "id": "M",
        "op": "DenseFFN",
        "to": "vi-mini",
        "kind": "展开",
        "box": [
          13.54012,
          45.48736,
          4.4254,
          14.80144
        ]
      }
    ]
  },
  "vi-overview": {
    "title": "Avatar Pro · 1 秒音频，1 次肖像预填充与 2 个主体 Chunk",
    "note": "同一张肖像分别编码为低分辨率首帧和高分辨率锚帧。主干先生成两段，全部暂存 CPU 后，逐段调用 RefineWindow。",
    "links": [
      {
        "id": "V",
        "op": "WanEncoder",
        "to": "vi-encoder",
        "kind": "展开",
        "scope": "低分辨率肖像",
        "ports": [
          "LowRGB",
          "PortraitLatent"
        ],
        "box": [
          81.45145,
          19.07179,
          7.38482,
          2.97317
        ]
      },
      {
        "id": "HV",
        "op": "WanEncoder",
        "to": "vi-encoder",
        "kind": "展开",
        "scope": "高分辨率肖像",
        "ports": [
          "HighRGB",
          "AnchorLatent"
        ],
        "box": [
          5.00648,
          19.07179,
          7.38482,
          2.97317
        ]
      },
      {
        "id": "C",
        "op": "Conditioning",
        "to": "vi-condition",
        "kind": "展开",
        "box": [
          38.71498,
          19.07179,
          7.14927,
          2.97317
        ]
      },
      {
        "id": "E",
        "op": "TextEncoder",
        "to": "vi-text",
        "kind": "展开",
        "box": [
          56.82207,
          19.07179,
          7.1782,
          2.97317
        ]
      },
      {
        "id": "P",
        "op": "PortraitPrefill",
        "to": "vi-prefill",
        "kind": "展开",
        "box": [
          56.92936,
          31.51559,
          7.2809,
          2.97317
        ]
      },
      {
        "id": "D",
        "op": "DecodeChunk",
        "to": "vi-decode",
        "kind": "展开",
        "box": [
          48.30127,
          40.62364,
          7.84533,
          2.97317
        ]
      },
      {
        "id": "M",
        "op": "RefineWindow",
        "to": "vi-finish",
        "kind": "展开",
        "box": [
          11.91246,
          77.83901,
          7.90809,
          2.97317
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
          42.29987,
          16.53962,
          3.78998
        ]
      },
      {
        "id": "VH",
        "op": "VideoHistory",
        "to": "vi-history",
        "kind": "缓存来源",
        "box": [
          36.26062,
          32.31651,
          11.57581,
          3.78998
        ]
      }
    ]
  },
  "vi-condition": {
    "title": "Conditioning · Avatar 音频切片",
    "note": "PrefillAudioFeatures 供肖像预填充，ChunkAudioFeatures 供主体去噪。RefinerDAC 只包含本段 DAC。",
    "links": []
  },
  "vi-encoder": {
    "title": "WanEncoder · 肖像、源视频、参考图与末帧",
    "note": "每次调用只选择一对输入输出。单帧走图像编码，源视频走因果视频编码。五个调用位置复用同一编码器。",
    "links": []
  },
  "vi-codec": {
    "title": "LightVAE · 逐段视频解码",
    "note": "两种任务均在精修后调用解码器。卷积缓存跨段传递，解码帧数由任务和段序号决定。",
    "links": [],
    "context": {
      "vi-overview": "Avatar · 首段以高分辨率肖像为锚，后续使用上段末帧。每段新增 3 帧 latent，启用 DAC。",
      "vi-editing": "Editing · 首段无锚帧，后续使用上段末帧。每段新增 1 帧 latent，跳过全部音频节点。"
    }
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
    "title": "Refiner · 单步精修与前缀处理",
    "note": "两种任务共享计算结构，各自加载独立权重。只有 Avatar 拼接 DAC 尾部。Editing 首段没有前缀，后续段复用上一段末帧。",
    "links": [
      {
        "id": "D",
        "op": "RefinerBlock",
        "to": "vi-refblock",
        "kind": "展开",
        "box": [
          44.92813,
          57.26981,
          15.02905,
          1.68683
        ]
      }
    ],
    "context": {
      "vi-overview": "Avatar · 首段以高分辨率肖像为锚，后续使用上段末帧。每段新增 3 帧 latent，启用 DAC。",
      "vi-editing": "Editing · 首段无锚帧，后续使用上段末帧。每段新增 1 帧 latent，跳过全部音频节点。"
    }
  },
  "vi-refblock": {
    "title": "RefinerBlock · 共享视频分支与可选音频分支",
    "note": "两种任务都执行视频残差和 FFN。只有 Avatar 计算 RefAudioTokens 支路，Editing 跳过音频计算。",
    "links": [
      {
        "id": "A",
        "op": "RefinerAttention",
        "to": "vi-joint",
        "kind": "展开",
        "box": [
          17.38673,
          23.0942,
          20.7069,
          2.70842
        ]
      }
    ],
    "context": {
      "vi-overview": "Avatar · 首段以高分辨率肖像为锚，后续使用上段末帧。每段新增 3 帧 latent，启用 DAC。",
      "vi-editing": "Editing · 首段无锚帧，后续使用上段末帧。每段新增 1 帧 latent，跳过全部音频节点。"
    }
  },
  "vi-joint": {
    "title": "RefinerAttention · 视频自注意力与音视频联合注意力",
    "note": "Avatar 在序列维合并音视频。Editing 跳过音频投影、拼接和拆分，只对视频进行注意力计算。",
    "links": [],
    "context": {
      "vi-overview": "Avatar · 首段以高分辨率肖像为锚，后续使用上段末帧。每段新增 3 帧 latent，启用 DAC。",
      "vi-editing": "Editing · 首段无锚帧，后续使用上段末帧。每段新增 1 帧 latent，跳过全部音频节点。"
    }
  },
  "vi-mini": {
    "title": "DenseBlock · 视频 FFN",
    "note": "Mini 主干共 24 层。只展开每层视频注意力残差之后的稠密 FFN，两个任务均无专家路由。",
    "links": []
  },
  "vi-editing": {
    "title": "Editing Pro · 源视频驱动的离线流程",
    "note": "每个源 latent 帧驱动一个 Chunk。只在首次前向构造参考与文本 KV。全部主干输出暂存 CPU 后进入公共精修与解码循环。",
    "links": [
      {
        "id": "V",
        "op": "WanEncoder",
        "to": "vi-encoder",
        "kind": "展开",
        "scope": "源视频",
        "ports": [
          "PaddedRGB",
          "SourceLatent"
        ],
        "box": [
          6.92145,
          26.99721,
          17.59713,
          2.72498
        ]
      },
      {
        "id": "RV",
        "op": "WanEncoder",
        "to": "vi-encoder",
        "kind": "展开",
        "scope": "参考图",
        "ports": [
          "RefRGB",
          "ReferenceLatent"
        ],
        "box": [
          30.33881,
          26.99721,
          17.59713,
          2.72498
        ]
      },
      {
        "id": "E",
        "op": "TextEncoder",
        "to": "vi-text",
        "kind": "展开",
        "box": [
          53.863,
          26.99721,
          17.10479,
          2.72498
        ]
      },
      {
        "id": "RC",
        "op": "prefill_editing",
        "to": "vi-static",
        "kind": "展开",
        "box": [
          40.76444,
          38.40223,
          17.69813,
          2.72498
        ]
      },
      {
        "id": "A",
        "op": "EditChunk",
        "to": "vi-editstep",
        "kind": "展开",
        "box": [
          44.24386,
          46.74997,
          15.26652,
          2.72498
        ]
      },
      {
        "id": "M",
        "op": "RefineWindow",
        "to": "vi-finish",
        "kind": "展开",
        "box": [
          42.45511,
          72.51097,
          18.84401,
          2.72498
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
  },
  "vi-editstep": {
    "title": "EditChunk · 两次前向与目标 KV 写回",
    "note": "第一步计算源帧与目标，第二步只重新计算目标并覆盖工作区中的目标 KV。仅第二步提交目标历史。",
    "links": []
  },
  "vi-finish": {
    "title": "RefineWindow · 两种任务共用的逐段精修与锚帧更新",
    "note": "每个 Chunk 精修一次，立刻解码。非末段选取最后一帧并重新编码，交给下一段。Editing 首段跳过两个锚帧入口，全程跳过音频。",
    "links": [
      {
        "id": "M",
        "op": "Refiner",
        "to": "vi-refine",
        "kind": "展开",
        "box": [
          61.56898,
          26.56202,
          10.58471,
          6.30963
        ]
      },
      {
        "id": "L",
        "op": "LightVAE",
        "to": "vi-codec",
        "kind": "展开",
        "box": [
          50.77125,
          45.89104,
          12.0208,
          6.30963
        ]
      },
      {
        "id": "V",
        "op": "WanEncoder",
        "to": "vi-encoder",
        "kind": "展开",
        "scope": "非末段末帧",
        "ports": [
          "LastRGB",
          "AnchorLatent"
        ],
        "box": [
          9.93306,
          88.91967,
          14.94744,
          6.30963
        ]
      }
    ],
    "context": {
      "vi-overview": "Avatar · 首段以高分辨率肖像为锚，后续使用上段末帧。每段新增 3 帧 latent，启用 DAC。",
      "vi-editing": "Editing · 首段无锚帧，后续使用上段末帧。每段新增 1 帧 latent，跳过全部音频节点。"
    }
  },
  "vi-text": {
    "title": "TextEncoder · 两种任务共用的文本编码",
    "note": "Avatar 的文本特征送入 PortraitPrefill，Editing 的单条静态指令送入 prefill_editing。",
    "links": []
  }
};
