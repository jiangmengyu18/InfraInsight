const diagramIndex = {
  "vi-series": {
    "title": "Vidu S3 · 任务入口与主干选择",
    "note": "流式推理按 Chunk 返回 RGB 帧。Avatar 的首 Chunk 保留肖像，Editing 的首 Chunk 生成第一帧。后续 Chunk 复用各自的历史状态。",
    "links": [
      {
        "id": "A",
        "op": "AvatarPro",
        "to": "vi-overview",
        "kind": "展开",
        "box": [
          81.33247,
          45.48736,
          4.024,
          14.80144
        ]
      },
      {
        "id": "E",
        "op": "EditingPro",
        "to": "vi-editing",
        "kind": "展开",
        "box": [
          47.0905,
          45.48736,
          4.09004,
          14.80144
        ]
      },
      {
        "id": "M",
        "op": "DenseFFN",
        "to": "vi-mini",
        "kind": "展开",
        "box": [
          12.86688,
          45.48736,
          4.20536,
          14.80144
        ]
      }
    ]
  },
  "vi-overview": {
    "title": "Avatar Pro · 首 Chunk 与后续 Chunk 的流式推理",
    "note": "首 Chunk 使用双尺度肖像，后续 Chunk 复用文本 KV，以上一 Chunk 的末帧编码为精修锚点。每个 Chunk 从已编码的音频中取 25 个位置。",
    "links": [
      {
        "id": "P",
        "op": "PortraitPrefill",
        "to": "vi-prefill",
        "kind": "展开",
        "box": [
          50.75573,
          29.74519,
          6.12332,
          2.66511
        ]
      },
      {
        "id": "D",
        "op": "DecodeChunk",
        "to": "vi-decode",
        "kind": "展开",
        "box": [
          49.22542,
          39.40458,
          6.59801,
          2.66511
        ]
      },
      {
        "id": "CL",
        "op": "CleanForward",
        "to": "vi-clean",
        "kind": "展开",
        "box": [
          55.90636,
          56.08425,
          6.51849,
          2.66511
        ]
      },
      {
        "id": "M",
        "op": "RefineWindow",
        "to": "vi-finish",
        "kind": "展开",
        "box": [
          25.08551,
          67.23869,
          6.65079,
          2.66511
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
    "note": "每个 Chunk 固定使用当前音频特征，依次在 t = 1、0.953125、0.75 预测速度。首 Chunk 另在 t = 0 重算固定前缀，后续 Chunk 在第三次预测时直接提交。",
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
  "vi-block": {
    "title": "MoEBlock.avatar · Chunk 的单层残差",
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
    "note": "两种任务共享计算结构，各自加载独立权重。只有 Avatar 拼接 DAC 尾部。Editing 首 Chunk 没有前缀，后续 Chunk 复用上一 Chunk 末帧。",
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
      "vi-overview": "Avatar · 首 Chunk 以高分辨率肖像为锚，后续 Chunk 使用上一 Chunk 末帧。每个 Chunk 新增 3 帧 latent，启用 DAC。",
      "vi-editing": "Editing · 首 Chunk 无锚帧，后续 Chunk 使用上一 Chunk 末帧。每个 Chunk 新增 1 帧 latent，跳过全部音频节点。"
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
      "vi-overview": "Avatar · 首 Chunk 以高分辨率肖像为锚，后续 Chunk 使用上一 Chunk 末帧。每个 Chunk 新增 3 帧 latent，启用 DAC。",
      "vi-editing": "Editing · 首 Chunk 无锚帧，后续 Chunk 使用上一 Chunk 末帧。每个 Chunk 新增 1 帧 latent，跳过全部音频节点。"
    }
  },
  "vi-joint": {
    "title": "RefinerAttention · 视频自注意力与音视频联合注意力",
    "note": "Avatar 在序列维合并音视频。Editing 跳过音频投影、拼接和拆分，只对视频进行注意力计算。",
    "links": [],
    "context": {
      "vi-overview": "Avatar · 首 Chunk 以高分辨率肖像为锚，后续 Chunk 使用上一 Chunk 末帧。每个 Chunk 新增 3 帧 latent，启用 DAC。",
      "vi-editing": "Editing · 首 Chunk 无锚帧，后续 Chunk 使用上一 Chunk 末帧。每个 Chunk 新增 1 帧 latent，跳过全部音频节点。"
    }
  },
  "vi-mini": {
    "title": "DenseBlock · 视频 FFN",
    "note": "Mini 主干共 24 层。只展开每层视频注意力残差之后的稠密 FFN，两个任务均无专家路由。",
    "links": []
  },
  "vi-editing": {
    "title": "Editing Pro · 首 Chunk 与后续 Chunk 的流式推理",
    "note": "首 Chunk 预计算参考图和文本 KV。每个 Chunk 选择对应源帧，执行两步预测和一次精修，解码后仅返回有效帧。",
    "links": [
      {
        "id": "RC",
        "op": "prefill_editing",
        "to": "vi-static",
        "kind": "展开",
        "box": [
          40.76444,
          38.85676,
          17.69813,
          2.75723
        ]
      },
      {
        "id": "A",
        "op": "EditChunk",
        "to": "vi-editstep",
        "kind": "展开",
        "box": [
          44.24386,
          47.30329,
          15.26652,
          2.75723
        ]
      },
      {
        "id": "M",
        "op": "RefineWindow",
        "to": "vi-finish",
        "kind": "展开",
        "box": [
          42.45511,
          66.10625,
          18.84401,
          2.75723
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
    "title": "VideoHistory · 后续 Chunk 的音视频 KV 淘汰",
    "note": "首 Chunk 写入固定前缀。后续 Chunk 的第三次预测在 t = 0.75 提交当前音视频 KV，超过上限后同步淘汰最早的非固定 Chunk。",
    "links": []
  },
  "hy-series": {
    "title": "HunyuanImage 3.0 · 版本选择和最终解码",
    "note": "每步选择一种预测路径。标准 CFG 合并条件与无条件预测，蒸馏版执行单路预测。调度器更新 latent，只有末步完成后才解码图像。",
    "links": [
      {
        "id": "A",
        "op": "PreparePrefix",
        "to": "hy-bridge",
        "kind": "展开",
        "box": [
          74.07532,
          12.20797,
          12.36727,
          3.60091
        ]
      },
      {
        "id": "D",
        "op": "DistilledForward",
        "to": "hy-overview",
        "kind": "展开",
        "box": [
          74.80184,
          21.69331,
          13.71304,
          3.60091
        ]
      }
    ]
  },
  "hy-overview": {
    "title": "DistilledForward · 单次蒸馏预测",
    "note": "首步按实际未缓存的前缀构造查询。后续步复用前缀 KV，重新计算图像和时间、引导条件。Cache-DiT 另行决定本步执行的层数。",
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
    "links": []
  },
  "vi-editstep": {
    "title": "EditChunk · 两次前向与目标 KV 写回",
    "note": "第一步计算源帧与目标，第二步只重新计算目标并覆盖工作区中的目标 KV。仅第二步提交目标历史。",
    "links": []
  },
  "vi-finish": {
    "title": "RefineWindow · 两种任务共用的逐 Chunk 精修与锚帧更新",
    "note": "每个 Chunk 精修一次，立刻解码。非末 Chunk 选取最后一帧并重新编码，交给下一 Chunk。Editing 首 Chunk 跳过两个锚帧入口，全程跳过音频。",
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
      }
    ],
    "context": {
      "vi-overview": "Avatar · 首 Chunk 以高分辨率肖像为锚，后续 Chunk 使用上一 Chunk 末帧。每个 Chunk 新增 3 帧 latent，启用 DAC。",
      "vi-editing": "Editing · 首 Chunk 无锚帧，后续 Chunk 使用上一 Chunk 末帧。每个 Chunk 新增 1 帧 latent，跳过全部音频节点。"
    }
  },
  "vi-clean": {
    "title": "CleanForward · 首 Chunk 在 t = 0 重算并提交 KV",
    "note": "第三次 Euler 更新得到 BodyLatent 后，以相同音频和条件再运行一次 29 层主干。只提交各层 KV，速度输出丢弃，BodyLatent 原样进入精修路径。",
    "links": []
  }
};
