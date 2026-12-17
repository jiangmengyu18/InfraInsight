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
    "note": "首 Chunk 执行肖像预填充、三步去噪与 CleanForward。后续 Chunk 仅执行三步去噪。每个 Chunk 完成精修和解码后立即返回当前帧。",
    "links": [
      {
        "id": "P",
        "op": "PortraitPrefill",
        "to": "vi-prefill",
        "kind": "展开",
        "box": [
          56.99429,
          29.5767,
          7.3461,
          2.79025
        ]
      },
      {
        "id": "D",
        "op": "DecodeChunk",
        "to": "vi-decode",
        "kind": "展开",
        "box": [
          47.46925,
          38.12441,
          7.91559,
          2.79025
        ]
      },
      {
        "id": "CL",
        "op": "CleanForward",
        "to": "vi-clean",
        "kind": "展开",
        "box": [
          42.70925,
          46.67211,
          7.82019,
          2.79025
        ]
      },
      {
        "id": "M",
        "op": "RefineWindow",
        "to": "vi-finish",
        "kind": "展开",
        "box": [
          11.57425,
          65.70029,
          7.97891,
          2.79025
        ]
      },
      {
        "id": "V",
        "op": "WanEncoder",
        "to": "video-codecs",
        "kind": "说明",
        "scope": "低分辨率",
        "box": [
          81.06649,
          17.89846,
          7.45095,
          2.79025
        ]
      },
      {
        "id": "HV",
        "op": "WanEncoder",
        "to": "video-codecs",
        "kind": "说明",
        "scope": "高分辨率",
        "box": [
          5.05132,
          17.89846,
          7.45095,
          2.79025
        ]
      },
      {
        "id": "C",
        "op": "Conditioning",
        "to": "audio-encoding",
        "kind": "说明",
        "box": [
          38.24201,
          17.89846,
          7.21329,
          2.79025
        ]
      },
      {
        "id": "E",
        "op": "TextEncoder",
        "to": "text-projection",
        "kind": "说明",
        "box": [
          56.08507,
          17.89846,
          7.24249,
          2.79025
        ]
      },
      {
        "id": "W",
        "op": "pending_window",
        "to": "schedule",
        "kind": "说明",
        "box": [
          81.4236,
          54.02205,
          8.82347,
          2.79025
        ]
      },
      {
        "id": "B",
        "op": "RGB24",
        "to": "frame-output",
        "kind": "说明",
        "box": [
          12.91715,
          87.75011,
          5.29309,
          2.79025
        ]
      }
    ]
  },
  "vi-prefill": {
    "title": "PortraitPrefill · 肖像前向与每层缓存写入",
    "note": "t = 0 时，肖像的 576 个空间位置、起始 8 个音频位置和 T 个文本位置分别建立每层缓存。TP4 的 KV 轴序为 [2,位置数,8,128]，第一轴区分 K 和 V，末两轴是每卡头数与头维。肖像本身保留为首帧。",
    "links": [
      {
        "id": "E",
        "op": "patch_embed",
        "to": "backbone-weights",
        "kind": "说明",
        "box": [
          5.73398,
          56.88253,
          23.24894,
          6.67101
        ]
      },
      {
        "id": "U",
        "op": "a_embed",
        "to": "audio-encoding",
        "kind": "说明",
        "box": [
          42.86805,
          56.88253,
          18.40207,
          6.67101
        ]
      },
      {
        "id": "L",
        "op": "c_embed",
        "to": "text-projection",
        "kind": "说明",
        "box": [
          75.01127,
          56.88253,
          18.25808,
          6.67101
        ]
      }
    ]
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
      },
      {
        "id": "X",
        "op": "patch_embed",
        "to": "backbone-weights",
        "kind": "说明",
        "box": [
          2.89315,
          32.31651,
          11.95902,
          3.78998
        ]
      },
      {
        "id": "AE",
        "op": "a_embed",
        "to": "audio-encoding",
        "kind": "说明",
        "box": [
          20.60143,
          32.31651,
          9.46584,
          3.78998
        ]
      },
      {
        "id": "O",
        "op": "FinalLayer",
        "to": "tensor-layout",
        "kind": "说明",
        "box": [
          33.28406,
          52.28323,
          10.1711,
          3.78998
        ]
      }
    ]
  },
  "vi-block": {
    "title": "MoEBlock.avatar · Chunk 的单层残差",
    "note": "29 层逐层更新视频和音频表示。TP4 每卡的 VideoTokens → VideoStates 保持 [432,4096]，AudioTokens → AudioStates 保持 [Na,4096]。行数对应本卡位置数，末层仅视频表示送入 FinalLayer。",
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
      },
      {
        "id": "D",
        "op": "DenseMLP",
        "to": "layer-spec",
        "kind": "说明",
        "box": [
          66.44936,
          67.87763,
          8.99572,
          2.61313
        ]
      }
    ]
  },
  "vi-attn": {
    "title": "MoEAttention.avatar · 视频与音频 Query",
    "note": "调制后的视频 [432,4096] 和音频 [Na,4096] 分别生成 Query。可见的 K/V 数量决定上下文长度，返回的 VideoAttnOut 和 AudioAttnOut 仍与各自输入同形，供残差相加。",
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
      },
      {
        "id": "QKV",
        "op": "x_qkv",
        "to": "backbone-weights",
        "kind": "说明",
        "box": [
          16.48546,
          15.14947,
          3.60621,
          2.77289
        ]
      },
      {
        "id": "AL",
        "op": "a_qkv",
        "to": "projections",
        "kind": "说明",
        "box": [
          78.30763,
          22.45367,
          3.60222,
          2.77289
        ]
      }
    ]
  },
  "vi-rope": {
    "title": "apply_rotary · 视频三轴与音频时间轴",
    "note": "每卡旋转视频 Q/K [1728,8,128] 和音频 Q/K [25,8,128]。首轴是位置，旋转后位置数、头数和头维保持不变。视频身份向量在调用方相加。",
    "links": []
  },
  "vi-moe": {
    "title": "MoE · 路由与专家",
    "note": "仅在 MoEBlock.avatar 第 1–28 层的第二条残差路径执行。每卡输入和输出均为 [432,4096]，第 0 层绕过该分支。",
    "links": [
      {
        "id": "K",
        "op": "TopK",
        "to": "layer-spec",
        "kind": "说明",
        "box": [
          62.11184,
          48.31674,
          8.72905,
          1.94405
        ]
      },
      {
        "id": "E",
        "op": "GroupedLinear",
        "to": "backbone-weights",
        "kind": "说明",
        "box": [
          3.72368,
          59.64912,
          15.81197,
          1.94405
        ]
      }
    ]
  },
  "vi-refine": {
    "title": "Refiner · 单步精修与前缀处理",
    "note": "两种任务共享计算结构，各自加载独立权重。只有 Avatar 拼接 DAC 尾部。Editing 首 Chunk 没有前缀，后续 Chunk 复用上一 Chunk 末帧。",
    "context": {
      "vi-overview": "Avatar · 首 Chunk 以高分辨率肖像为锚，后续 Chunk 使用上一 Chunk 末帧。每个 Chunk 新增 3 帧 latent，启用 DAC。",
      "vi-editing": "Editing · 首 Chunk 无锚帧，后续 Chunk 使用上一 Chunk 末帧。每个 Chunk 新增 1 帧 latent，跳过全部音频节点。"
    },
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
      },
      {
        "id": "DA",
        "op": "a_embed",
        "to": "audio-encoding",
        "kind": "说明",
        "box": [
          54.60898,
          52.10236,
          10.12755,
          1.68683
        ]
      }
    ]
  },
  "vi-refblock": {
    "title": "RefinerBlock · 共享视频分支与可选音频分支",
    "note": "每层将视频 [1,Sl,4096] 和可选的音频 [1,Ad,4096] 更新为同形状的残差状态。Sl 是本卡视频位置数，Ad 是音频上下文长度。Editing 只更新视频。",
    "context": {
      "vi-overview": "Avatar · 首 Chunk 以高分辨率肖像为锚，后续 Chunk 使用上一 Chunk 末帧。每个 Chunk 新增 3 帧 latent，启用 DAC。",
      "vi-editing": "Editing · 首 Chunk 无锚帧，后续 Chunk 使用上一 Chunk 末帧。每个 Chunk 新增 1 帧 latent，跳过全部音频节点。"
    },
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
      },
      {
        "id": "ML",
        "op": "GatedMLP",
        "to": "layer-spec",
        "kind": "说明",
        "scope": "视频",
        "box": [
          21.85163,
          67.06302,
          15.87168,
          2.70842
        ]
      },
      {
        "id": "AML",
        "op": "GatedMLP",
        "to": "layer-spec",
        "kind": "说明",
        "scope": "音频",
        "box": [
          66.75252,
          67.06302,
          15.87168,
          2.70842
        ]
      }
    ]
  },
  "vi-joint": {
    "title": "RefinerAttention · 视频自注意力与音视频联合注意力",
    "note": "Avatar 将 Sv 个视频位置与 Ad 个音频位置拼接做联合注意力，再按原顺序拆分，恢复本卡视频 [1,Sl,4096] 和音频 [1,Ad,4096]。Editing 只处理视频位置。",
    "context": {
      "vi-overview": "Avatar · 首 Chunk 以高分辨率肖像为锚，后续 Chunk 使用上一 Chunk 末帧。每个 Chunk 新增 3 帧 latent，启用 DAC。",
      "vi-editing": "Editing · 首 Chunk 无锚帧，后续 Chunk 使用上一 Chunk 末帧。每个 Chunk 新增 1 帧 latent，跳过全部音频节点。"
    },
    "links": []
  },
  "vi-mini": {
    "title": "DenseBlock · 视频 FFN",
    "note": "Mini 的 24 层均使用稠密 FFN。MiniFFNIn 与 MiniFFNOut 同为 [N,4096]，这里 N 指本次送入 FFN 的视频位置数。门控变换后与输入残差相加。",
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
      },
      {
        "id": "V",
        "op": "WanEncoder",
        "to": "video-codecs",
        "kind": "说明",
        "scope": "源视频",
        "box": [
          6.92145,
          27.31674,
          17.59713,
          2.75723
        ]
      },
      {
        "id": "RV",
        "op": "WanEncoder",
        "to": "video-codecs",
        "kind": "说明",
        "scope": "参考图",
        "box": [
          30.33881,
          27.31674,
          17.59713,
          2.75723
        ]
      },
      {
        "id": "E",
        "op": "TextEncoder",
        "to": "text-projection",
        "kind": "说明",
        "box": [
          53.863,
          27.31674,
          17.10479,
          2.75723
        ]
      },
      {
        "id": "W",
        "op": "pending_window",
        "to": "schedule",
        "kind": "说明",
        "box": [
          41.4578,
          54.56624,
          20.83863,
          2.75723
        ]
      },
      {
        "id": "B",
        "op": "RGB24",
        "to": "frame-output",
        "kind": "说明",
        "box": [
          45.62669,
          87.89509,
          12.50085,
          2.75723
        ]
      },
      {
        "id": "PAD",
        "op": "RepeatLastFrame",
        "to": "video-codecs",
        "kind": "说明",
        "box": [
          4.77145,
          18.87021,
          21.89712,
          2.75723
        ]
      }
    ]
  },
  "vi-static": {
    "title": "prefill_editing · 静态条件预计算",
    "note": "参考图网格展平为 R 行，每个位置 48 维。参考图和文本分别投影后，每层产生 EditRefKV [2,R,8,128] 与 EditTextKV [2,T,8,128]。两组静态条件均不含源帧。",
    "links": [
      {
        "id": "C",
        "op": "c_embed",
        "to": "text-projection",
        "kind": "说明",
        "box": [
          57.26403,
          47.69048,
          31.15413,
          8.09317
        ]
      },
      {
        "id": "PE",
        "op": "patch_embed",
        "to": "backbone-weights",
        "kind": "说明",
        "box": [
          8.29594,
          47.69048,
          39.67013,
          8.09317
        ]
      }
    ]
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
      },
      {
        "id": "B",
        "op": "BaseForward",
        "to": "hy-guidance",
        "kind": "说明",
        "box": [
          39.5558,
          21.69331,
          12.06653,
          3.60091
        ]
      },
      {
        "id": "G",
        "op": "StandardCFG",
        "to": "hy-guidance",
        "kind": "说明",
        "box": [
          29.69844,
          31.17864,
          12.35872,
          3.60091
        ]
      },
      {
        "id": "E",
        "op": "EulerStep",
        "to": "step-flow",
        "kind": "说明",
        "box": [
          32.26823,
          40.66397,
          9.97055,
          3.60091
        ]
      },
      {
        "id": "V",
        "op": "VAEDecoder",
        "to": "hy-vision",
        "kind": "说明",
        "box": [
          31.31599,
          73.16002,
          11.87503,
          3.60091
        ]
      },
      {
        "id": "K",
        "op": "Rescale",
        "to": "hy-vision",
        "kind": "说明",
        "box": [
          32.79305,
          54.18936,
          8.92092,
          3.60091
        ]
      },
      {
        "id": "SQ",
        "op": "Squeeze",
        "to": "hy-vision",
        "kind": "说明",
        "box": [
          32.56733,
          84.19111,
          9.37236,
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
      },
      {
        "id": "U",
        "op": "UNetDown",
        "to": "tensor-layout",
        "kind": "说明",
        "box": [
          21.00123,
          18.66121,
          11.95805,
          4.93619
        ]
      },
      {
        "id": "O",
        "op": "UNetUp",
        "to": "tensor-layout",
        "kind": "说明",
        "box": [
          40.14051,
          78.32892,
          10.0086,
          4.93619
        ]
      },
      {
        "id": "GE",
        "op": "GuidanceEmbedder",
        "to": "hy-guidance",
        "kind": "说明",
        "box": [
          57.33034,
          18.66121,
          18.20328,
          4.93619
        ]
      },
      {
        "id": "TE",
        "op": "TimestepEmbedder",
        "to": "hy-guidance",
        "kind": "说明",
        "scope": "当前时间",
        "box": [
          36.19992,
          18.66121,
          17.88979,
          4.93619
        ]
      },
      {
        "id": "RE",
        "op": "TimestepEmbedder",
        "to": "hy-guidance",
        "kind": "说明",
        "scope": "目标时间",
        "box": [
          78.77426,
          18.66121,
          17.88979,
          4.93619
        ]
      },
      {
        "id": "SEL",
        "op": "Select",
        "to": "tensor-layout",
        "kind": "说明",
        "box": [
          40.71164,
          65.32627,
          8.86633,
          4.93619
        ]
      }
    ]
  },
  "hy-block": {
    "title": "DecoderLayer · 单层",
    "note": "32 层中的每层读取 LayerIn [B,S,4096]，依次用注意力和专家网络更新每个位置的表示。两次残差相加都保持形状，LayerOut 交给下一层或图像行选择器。",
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
    "note": "第一处 RMSNorm 输出 AttnIn [B,S,4096]。每个查询聚合可见键对应的内容，32 个查询头的结果合并并投影成同形的 AttnOut，送回第一条残差路径。",
    "links": [
      {
        "id": "L",
        "op": "QKVLinear",
        "to": "projection-weights",
        "kind": "说明",
        "box": [
          21.78203,
          10.20229,
          14.90041,
          3.60598
        ]
      },
      {
        "id": "M",
        "op": "Mask",
        "to": "mask",
        "kind": "说明",
        "box": [
          87.46974,
          57.69569,
          10.23899,
          3.60598
        ]
      },
      {
        "id": "PK",
        "op": "PrefixKey",
        "to": "step-flow",
        "kind": "说明",
        "box": [
          42.52045,
          48.19701,
          13.78893,
          3.60598
        ]
      },
      {
        "id": "PV",
        "op": "PrefixValue",
        "to": "step-flow",
        "kind": "说明",
        "box": [
          77.73284,
          48.19701,
          15.11133,
          3.60598
        ]
      },
      {
        "id": "Q",
        "op": "RoPE2D",
        "to": "image-position",
        "kind": "说明",
        "scope": "Q",
        "box": [
          3.81314,
          48.19701,
          12.94156,
          3.60598
        ]
      },
      {
        "id": "K",
        "op": "RoPE2D",
        "to": "image-position",
        "kind": "说明",
        "scope": "K",
        "box": [
          22.76145,
          38.69833,
          12.94156,
          3.60598
        ]
      }
    ]
  },
  "hy-moe": {
    "title": "SparseMoE",
    "note": "第二处 RMSNorm 输出 MoEIn [B,S,4096]。每个位置的共享专家输出与 8 个路由专家的加权结果相加，再还原批次与序列轴得到 MoEOut [B,S,4096]。",
    "links": [
      {
        "id": "K",
        "op": "TopK",
        "to": "expert-size",
        "kind": "说明",
        "box": [
          42.25878,
          28.04334,
          13.80099,
          2.61313
        ]
      },
      {
        "id": "E",
        "op": "GateUpLinear",
        "to": "projection-weights",
        "kind": "说明",
        "box": [
          47.44138,
          41.81007,
          23.85327,
          2.61313
        ]
      },
      {
        "id": "SG",
        "op": "SharedGateUpLinear",
        "to": "projection-weights",
        "kind": "说明",
        "box": [
          4.99849,
          48.69344,
          32.15246,
          2.61313
        ]
      }
    ]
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
      },
      {
        "id": "P",
        "op": "Pad",
        "to": "parallel",
        "kind": "说明",
        "box": [
          14.53128,
          20.925,
          20.6842,
          3.55101
        ]
      }
    ]
  },
  "hy-cache": {
    "title": "Cache-DiT · 跨步复用",
    "note": "前缀命中后，缓存残差 [1,4099,4096] 是完整步末层输出与首层输出之差。复用步将其加到当前首层输出上，近似当前末层表示，保留 3 个条件位置和 4096 个图像位置。",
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
        "id": "A",
        "op": "Embedding",
        "to": "projection-weights",
        "kind": "说明",
        "scope": "自回归",
        "box": [
          15.88698,
          19.40066,
          20.83948,
          3.55101
        ]
      },
      {
        "id": "E",
        "op": "Embedding",
        "to": "projection-weights",
        "kind": "说明",
        "scope": "前缀",
        "box": [
          26.56157,
          77.04833,
          20.83948,
          3.55101
        ]
      },
      {
        "id": "O",
        "op": "LMHead",
        "to": "projection-weights",
        "kind": "说明",
        "box": [
          4.95061,
          39.63277,
          17.53403,
          3.55101
        ]
      },
      {
        "id": "M",
        "op": "ImageCondition",
        "to": "hy-vision",
        "kind": "说明",
        "box": [
          55.20041,
          86.40222,
          25.86579,
          3.55101
        ]
      }
    ]
  },
  "vi-editstep": {
    "title": "EditChunk · 两次前向与目标 KV 写回",
    "note": "第一步联合处理源帧与目标噪声。第二步保留源帧 KV，仅更新目标。LowLatent [1,48,1,h,w] 是送往精修的单帧目标，NextEditHistory 是下一次预测使用的历史。",
    "links": []
  },
  "vi-finish": {
    "title": "RefineWindow · 两种任务共用的逐 Chunk 精修与锚帧更新",
    "note": "每个 Chunk 精修一次，立刻解码。非末 Chunk 选取最后一帧并重新编码，交给下一 Chunk。Editing 首 Chunk 跳过两个锚帧入口，全程跳过音频。",
    "context": {
      "vi-overview": "Avatar · 首 Chunk 以高分辨率肖像为锚，后续 Chunk 使用上一 Chunk 末帧。每个 Chunk 新增 3 帧 latent，启用 DAC。",
      "vi-editing": "Editing · 首 Chunk 无锚帧，后续 Chunk 使用上一 Chunk 末帧。每个 Chunk 新增 1 帧 latent，跳过全部音频节点。"
    },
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
        "to": "video-codecs",
        "kind": "说明",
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
        "to": "video-codecs",
        "kind": "说明",
        "box": [
          9.93306,
          88.91967,
          14.94744,
          6.30963
        ]
      },
      {
        "id": "A",
        "op": "RefinerDAC",
        "to": "audio-encoding",
        "kind": "说明",
        "box": [
          81.50522,
          7.23299,
          14.12752,
          6.30963
        ]
      }
    ]
  },
  "vi-clean": {
    "title": "CleanForward · 首 Chunk 在 t = 0 重算并提交 KV",
    "note": "第三次 Euler 更新得到 BodyLatent 后，以相同音频和条件再运行一次 29 层主干。只提交各层 KV，速度输出丢弃，BodyLatent 原样进入精修路径。",
    "links": [
      {
        "id": "A",
        "op": "ChunkAudioFeatures",
        "to": "audio-encoding",
        "kind": "说明",
        "box": [
          76.83487,
          8.67479,
          10.91388,
          7.56737
        ]
      }
    ]
  }
};
