const diagramIndex = {
  "vi-series": {
    "title": "Vidu S3 · 任务入口与 Backbone 选择",
    "note": "流式推理按 Chunk 返回 RGB Video Frame。Avatar 的 First Chunk 保留肖像，Editing 的 First Chunk 生成首个 Video Frame。Subsequent Chunk 复用各自的历史状态。",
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
    "title": "Avatar Pro · First Chunk 与 Subsequent Chunk 的流式推理",
    "note": "First Chunk 执行 PortraitPrefill、三步去噪与 CleanForward。Subsequent Chunk 仅执行三步去噪。每个 Chunk 完成 Refiner 前向和解码后立即返回本次生成的 Video Frame。",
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
          4.9954,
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
          81.36768,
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
    "title": "PortraitPrefill · 肖像前向与每层 KV Cache 写入",
    "note": "t = 0 时，肖像的 576 个空间位置、起始 8 个音频位置和 T 个文本位置分别建立每层 KV Cache。TP4 的 KV 轴序为 [2,位置数,8,128]，第一轴区分 K 和 V，末两轴是每卡头数与头维。肖像本身保留为首个 Video Frame。",
    "links": [
      {
        "id": "E",
        "op": "patch_embed",
        "to": "core-pro",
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
    "note": "每个 Chunk 固定使用当前音频特征，依次在 t = 1、0.953125、0.75 预测速度。First Chunk 另在 t = 0 重算固定前缀，Subsequent Chunk 在第三次预测时直接提交。",
    "links": [
      {
        "id": "B",
        "op": "MoEBlock.avatar",
        "to": "vi-block",
        "kind": "展开",
        "box": [
          30.9277,
          42.29987,
          16.34373,
          3.78998
        ]
      },
      {
        "id": "VH",
        "op": "VideoHistory",
        "to": "vi-history",
        "kind": "KV Cache 来源",
        "box": [
          37.01555,
          32.31651,
          11.4387,
          3.78998
        ]
      },
      {
        "id": "X",
        "op": "patch_embed",
        "to": "core-pro",
        "kind": "说明",
        "box": [
          2.85888,
          32.31651,
          11.81738,
          3.78998
        ]
      },
      {
        "id": "AE",
        "op": "a_embed",
        "to": "audio-encoding",
        "kind": "说明",
        "box": [
          21.54183,
          32.31651,
          9.35373,
          3.78998
        ]
      },
      {
        "id": "O",
        "op": "FinalLayer",
        "to": "tensor-layout",
        "kind": "说明",
        "box": [
          34.07425,
          52.28323,
          10.05063,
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
          49.80215,
          23.64563,
          13.12535,
          2.61313
        ]
      },
      {
        "id": "MO",
        "op": "MoE",
        "to": "vi-moe",
        "kind": "展开",
        "box": [
          76.85272,
          67.87763,
          5.5057,
          2.61313
        ]
      },
      {
        "id": "D",
        "op": "DenseMLP",
        "to": "core-pro",
        "kind": "说明",
        "box": [
          63.49861,
          67.87763,
          8.64061,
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
          23.68928,
          51.55915,
          5.13503,
          2.58806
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
          12.18332,
          35.70256,
          5.13503,
          2.58806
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
          94.16623,
          59.48744,
          5.13503,
          2.58806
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
          77.83993,
          43.63086,
          5.13503,
          2.58806
        ]
      },
      {
        "id": "QKV",
        "op": "x_qkv",
        "to": "attention-weights",
        "kind": "说明",
        "box": [
          16.52799,
          15.2506,
          3.43955,
          2.58806
        ]
      },
      {
        "id": "AL",
        "op": "a_qkv",
        "to": "attention-weights",
        "kind": "说明",
        "box": [
          79.31016,
          22.06792,
          3.43574,
          2.58806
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
    "title": "MoE · 路由、专家计算与 ReduceScatter",
    "note": "仅在 MoEBlock.avatar 第 1–28 层的第二条残差路径执行。每卡输入和输出均为 [432,4096]，第 0 层绕过该分支。",
    "links": [
      {
        "id": "K",
        "op": "TopK",
        "to": "layer-spec",
        "kind": "说明",
        "box": [
          64.40251,
          47.95079,
          7.21875,
          1.89657
        ]
      },
      {
        "id": "E",
        "op": "GroupedLinear",
        "to": "backbone-weights",
        "kind": "说明",
        "scope": "FC1",
        "box": [
          4.25651,
          59.00639,
          13.07619,
          1.89657
        ]
      },
      {
        "id": "O",
        "op": "GroupedLinear",
        "to": "backbone-weights",
        "kind": "说明",
        "scope": "FC2",
        "box": [
          4.25651,
          70.06199,
          13.07619,
          1.89657
        ]
      },
      {
        "id": "R",
        "op": "Linear",
        "to": "backbone-weights",
        "kind": "说明",
        "scope": "路由投影",
        "box": [
          64.09324,
          12.16579,
          7.8373,
          1.89657
        ]
      },
      {
        "id": "L",
        "op": "Linear",
        "to": "backbone-weights",
        "kind": "说明",
        "scope": "专家打分",
        "box": [
          64.09324,
          27.96744,
          7.8373,
          1.89657
        ]
      }
    ]
  },
  "vi-refine": {
    "title": "Refiner · 单步更新与前缀处理",
    "note": "只有 Avatar 拼接 DAC 尾部。Editing First Chunk 没有前缀，Subsequent Chunk 复用上一 Chunk 最后一个 Video Frame 重编码得到的 AnchorLatent。",
    "context": {
      "vi-overview": "Avatar · First Chunk 以高分辨率肖像为锚，Subsequent Chunk 使用上一 Chunk 最后一个 Video Frame 重编码得到的 AnchorLatent。每个 Chunk 新增 3 个 Latent Frame，启用 DAC。",
      "vi-editing": "Editing · First Chunk 无 AnchorLatent，Subsequent Chunk 使用上一 Chunk 最后一个 Video Frame 重编码得到的 AnchorLatent。每个 Chunk 新增 1 个 Latent Frame，跳过全部音频节点。"
    },
    "links": [
      {
        "id": "D",
        "op": "RefinerBlock",
        "to": "vi-refblock",
        "kind": "展开",
        "box": [
          45.03821,
          57.4696,
          14.354,
          1.65096
        ]
      },
      {
        "id": "DA",
        "op": "a_embed",
        "to": "audio-encoding",
        "kind": "说明",
        "box": [
          55.65727,
          52.41202,
          9.67266,
          1.65096
        ]
      },
      {
        "id": "PE",
        "op": "patch_embed",
        "to": "core-other",
        "kind": "说明",
        "box": [
          31.31093,
          52.41202,
          12.22031,
          1.65096
        ]
      }
    ]
  },
  "vi-refblock": {
    "title": "RefinerBlock · 共享视频分支与可选音频分支",
    "note": "每层将视频 [1,Sl,4096] 和可选的音频 [1,Ad,4096] 更新为同形状的残差状态。Sl 是本卡视频位置数，Ad 是音频上下文长度。Editing 只更新视频。",
    "context": {
      "vi-overview": "Avatar · First Chunk 以高分辨率肖像为锚，Subsequent Chunk 使用上一 Chunk 最后一个 Video Frame 重编码得到的 AnchorLatent。每个 Chunk 新增 3 个 Latent Frame，启用 DAC。",
      "vi-editing": "Editing · First Chunk 无 AnchorLatent，Subsequent Chunk 使用上一 Chunk 最后一个 Video Frame 重编码得到的 AnchorLatent。每个 Chunk 新增 1 个 Latent Frame，跳过全部音频节点。"
    },
    "links": [
      {
        "id": "A",
        "op": "RefinerAttention",
        "to": "vi-joint",
        "kind": "展开",
        "box": [
          16.00724,
          21.35614,
          19.064,
          2.50458
        ]
      },
      {
        "id": "ML",
        "op": "GatedMLP",
        "to": "layer-spec",
        "kind": "说明",
        "scope": "视频",
        "box": [
          17.82716,
          66.31643,
          14.61241,
          2.50458
        ]
      },
      {
        "id": "AML",
        "op": "GatedMLP",
        "to": "layer-spec",
        "kind": "说明",
        "scope": "音频",
        "box": [
          65.53974,
          66.31643,
          14.61241,
          2.50458
        ]
      }
    ]
  },
  "vi-joint": {
    "title": "RefinerAttention · 视频 Self-Attention 与音视频 Joint Attention",
    "note": "Avatar 将 Sv 个视频位置与 Ad 个音频位置拼接做 Joint Attention，再按原顺序拆分，恢复本卡视频 [1,Sl,4096] 和音频 [1,Ad,4096]。Editing 只处理视频位置。",
    "context": {
      "vi-overview": "Avatar · First Chunk 以高分辨率肖像为锚，Subsequent Chunk 使用上一 Chunk 最后一个 Video Frame 重编码得到的 AnchorLatent。每个 Chunk 新增 3 个 Latent Frame，启用 DAC。",
      "vi-editing": "Editing · First Chunk 无 AnchorLatent，Subsequent Chunk 使用上一 Chunk 最后一个 Video Frame 重编码得到的 AnchorLatent。每个 Chunk 新增 1 个 Latent Frame，跳过全部音频节点。"
    },
    "links": []
  },
  "vi-mini": {
    "title": "DenseFFN · Mini 视频分支的 SwiGLU",
    "note": "Mini 的 24 层均使用稠密 FFN。MiniFFNIn 与 MiniFFNOut 同为 [N,4096]，这里 N 指本次送入 FFN 的视频位置数。门控变换后与输入残差相加。",
    "links": []
  },
  "vi-editing": {
    "title": "Editing Pro · First Chunk 与 Subsequent Chunk 的流式推理",
    "note": "First Chunk 预计算 Reference Image 和文本 KV。每个 Chunk 选择对应源 Latent Frame，执行两步预测并调用一次 Refiner，解码后仅返回有效 Video Frame。",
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
        "scope": "Source Video",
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
        "scope": "Reference Image",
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
    "note": "Reference Image 网格展平为 R 行，每个位置 48 维。Reference Image 和文本分别投影后，每层产生 EditRefKV [2,R,8,128] 与 EditTextKV [2,T,8,128]。两组静态条件均不含源 Latent Frame。",
    "links": [
      {
        "id": "C",
        "op": "c_embed",
        "to": "text-projection",
        "kind": "说明",
        "box": [
          63.04613,
          47.69048,
          29.21132,
          8.09317
        ]
      },
      {
        "id": "PE",
        "op": "patch_embed",
        "to": "core-pro",
        "kind": "说明",
        "box": [
          9.33913,
          47.69048,
          37.19626,
          8.09317
        ]
      }
    ]
  },
  "vi-history": {
    "title": "VideoHistory · Subsequent Chunk 的音视频 KV 淘汰",
    "note": "First Chunk 写入固定前缀。Subsequent Chunk 的第三次预测在 t = 0.75 提交当前音视频 KV，超过上限后同步淘汰最早的非固定 Chunk。",
    "links": []
  },
  "hy-series": {
    "title": "HunyuanImage 3.0 · 版本选择和最终解码",
    "note": "可选 ARStage 生成文本和画幅线索。PreparePrefix 组织尚需查询的 PrefixStates 与逐层 PrefixCache。标准 CFG 和蒸馏单路预测二选一，末步后解码。",
    "links": [
      {
        "id": "AR",
        "op": "ARStage",
        "to": "hy-ar",
        "kind": "展开",
        "box": [
          35.52027,
          7.53239,
          8.60554,
          2.05885
        ]
      },
      {
        "id": "A",
        "op": "PreparePrefix",
        "to": "hy-bridge",
        "kind": "展开",
        "box": [
          13.56789,
          21.79371,
          11.16723,
          2.05885
        ]
      },
      {
        "id": "D",
        "op": "DistilledForward",
        "to": "hy-overview",
        "kind": "展开",
        "box": [
          43.46251,
          39.83127,
          12.38242,
          2.05885
        ]
      },
      {
        "id": "B",
        "op": "BaseForward",
        "to": "hy-guidance",
        "kind": "说明",
        "box": [
          26.17775,
          39.83127,
          10.89567,
          2.05885
        ]
      },
      {
        "id": "G",
        "op": "StandardCFG",
        "to": "hy-guidance",
        "kind": "说明",
        "box": [
          26.04583,
          46.96194,
          11.15951,
          2.05885
        ]
      },
      {
        "id": "E",
        "op": "EulerStep",
        "to": "step-flow",
        "kind": "说明",
        "box": [
          53.1785,
          54.0926,
          9.00307,
          2.05885
        ]
      },
      {
        "id": "V",
        "op": "VAEDecoder",
        "to": "hy-vision",
        "kind": "说明",
        "box": [
          52.31866,
          80.38566,
          10.72275,
          2.05885
        ]
      },
      {
        "id": "K",
        "op": "Rescale",
        "to": "hy-vision",
        "kind": "说明",
        "box": [
          53.65239,
          66.12433,
          8.05529,
          2.05885
        ]
      },
      {
        "id": "SQ",
        "op": "Squeeze",
        "to": "hy-vision",
        "kind": "说明",
        "box": [
          53.44857,
          88.40012,
          8.46292,
          2.05885
        ]
      },
      {
        "id": "TX",
        "op": "KVTransfer",
        "to": "kv-handoff",
        "kind": "说明",
        "box": [
          55.98888,
          14.66305,
          9.81122,
          2.05885
        ]
      }
    ]
  },
  "hy-overview": {
    "title": "DistilledForward · 单次蒸馏预测",
    "note": "首步按实际尚未写入 KV Cache 的前缀构造查询。后续步复用前缀 KV，重新计算图像和时间、引导条件。Cache-DiT 另行决定本步执行的层数。",
    "links": [
      {
        "id": "D",
        "op": "DecoderLayer",
        "to": "hy-block",
        "kind": "展开",
        "box": [
          59.72237,
          53.3129,
          14.53487,
          4.83377
        ]
      },
      {
        "id": "D",
        "op": "DecoderLayer",
        "to": "hy-sp",
        "kind": "并行布局",
        "box": [
          59.72237,
          53.3129,
          14.53487,
          4.83377
        ]
      },
      {
        "id": "D",
        "op": "DecoderLayer",
        "to": "hy-cache",
        "kind": "跨步复用",
        "box": [
          59.72237,
          53.3129,
          14.53487,
          4.83377
        ]
      },
      {
        "id": "U",
        "op": "UNetDown",
        "to": "tensor-layout",
        "kind": "说明",
        "box": [
          19.85027,
          18.27399,
          10.12034,
          4.83377
        ]
      },
      {
        "id": "O",
        "op": "UNetUp",
        "to": "tensor-layout",
        "kind": "说明",
        "box": [
          62.75456,
          78.77859,
          8.47048,
          4.83377
        ]
      },
      {
        "id": "GE",
        "op": "GuidanceEmbedder",
        "to": "hy-guidance",
        "kind": "说明",
        "box": [
          50.59632,
          18.27399,
          15.4058,
          4.83377
        ]
      },
      {
        "id": "TE",
        "op": "TimestepEmbedder",
        "to": "hy-guidance",
        "kind": "说明",
        "scope": "当前时间",
        "box": [
          32.71322,
          18.27399,
          15.14049,
          4.83377
        ]
      },
      {
        "id": "RE",
        "op": "TimestepEmbedder",
        "to": "hy-guidance",
        "kind": "说明",
        "scope": "目标时间",
        "box": [
          68.74474,
          18.27399,
          15.14049,
          4.83377
        ]
      },
      {
        "id": "SEL",
        "op": "Select",
        "to": "tensor-layout",
        "kind": "说明",
        "box": [
          63.23792,
          66.04575,
          7.50376,
          4.83377
        ]
      }
    ]
  },
  "hy-block": {
    "title": "DecoderLayer · 两处预归一化与残差",
    "note": "32 层中的每层读取 LayerIn [B,S,4096]，依次用 Attention 和专家网络更新每个位置的表示。两次残差相加都保持形状，LayerOut 交给下一层或图像行选择器。",
    "links": [
      {
        "id": "A",
        "op": "HunYuanAttention",
        "to": "hy-attn",
        "kind": "展开",
        "box": [
          15.75317,
          29.08741,
          37.99467,
          4.93619
        ]
      },
      {
        "id": "F",
        "op": "SparseMoE",
        "to": "hy-moe",
        "kind": "展开",
        "box": [
          17.33293,
          68.09535,
          28.30325,
          4.93619
        ]
      }
    ]
  },
  "hy-attn": {
    "title": "HunYuanAttention · 图像 GQA 与前缀 KV",
    "note": "第一处 RMSNorm 输出 AttnIn [B,S,4096]。每个查询聚合可见键对应的内容，32 个查询头的结果合并并投影成同形的 AttnOut，送回第一条残差路径。",
    "links": [
      {
        "id": "L",
        "op": "QKVLinear",
        "to": "core-attn",
        "kind": "说明",
        "box": [
          21.59751,
          10.04677,
          12.90656,
          3.55101
        ]
      },
      {
        "id": "M",
        "op": "Mask",
        "to": "mask",
        "kind": "说明",
        "box": [
          89.14643,
          58.34055,
          8.86889,
          3.55101
        ]
      },
      {
        "id": "PK",
        "op": "Unbind",
        "to": "kv-handoff",
        "kind": "说明",
        "box": [
          51.42645,
          48.98666,
          10.04611,
          3.55101
        ]
      },
      {
        "id": "Q",
        "op": "RoPE2D",
        "to": "image-position",
        "kind": "说明",
        "scope": "Q",
        "box": [
          4.02655,
          48.98666,
          11.20983,
          3.55101
        ]
      },
      {
        "id": "K",
        "op": "RoPE2D",
        "to": "image-position",
        "kind": "说明",
        "scope": "K",
        "box": [
          22.44588,
          38.10844,
          11.20983,
          3.55101
        ]
      }
    ]
  },
  "hy-moe": {
    "title": "SparseMoE · Routed Experts 与共享分支",
    "note": "第二处 RMSNorm 输出 MoEIn [B,S,4096]。每层从 64 个 Routed Experts 中选取 8 个（Top-K = 8），再合并 1 个 Shared Expert 的输出，得到同形状的 MoEOut。",
    "context": {
      "hy-ar-layer": "AR 路径取 S = La。普通 Decode 时每个样本只路由 1 行。",
      "hy-block": "DiT 路径取 S = Pq + 动态位置数。"
    },
    "links": [
      {
        "id": "K",
        "op": "TopK",
        "to": "expert-size",
        "kind": "说明",
        "box": [
          46.28745,
          27.73226,
          11.59509,
          2.58414
        ]
      },
      {
        "id": "E",
        "op": "GateUpLinear",
        "to": "core-moe",
        "kind": "说明",
        "box": [
          52.80084,
          41.34628,
          20.04065,
          2.58414
        ]
      },
      {
        "id": "SG",
        "op": "SharedGateUpLinear",
        "to": "core-moe",
        "kind": "说明",
        "box": [
          9.15771,
          48.15328,
          27.01333,
          2.58414
        ]
      }
    ]
  },
  "hy-sp": {
    "title": "纯 SP4 · 首步保留前缀，动态段单独切分",
    "note": "从全局 LayerIn 分离前缀与动态段。DecoderLayer 两侧标注本卡 LayerIn 和 LayerOut，汇聚裁剪后的全局 LayerOut 返回 Select。",
    "links": [
      {
        "id": "L",
        "op": "DecoderLayer",
        "to": "hy-block",
        "kind": "展开",
        "box": [
          35.96857,
          49.07158,
          43.01681,
          3.25345
        ]
      },
      {
        "id": "P",
        "op": "Pad",
        "to": "parallel",
        "kind": "说明",
        "box": [
          8.26895,
          19.17156,
          18.27991,
          3.25345
        ]
      }
    ]
  },
  "hy-cache": {
    "title": "Cache-DiT · 完整步和复用步",
    "note": "前缀命中后，Cache-DiT 保存的残差 [1,4099,4096] 是完整步末层输出与首层输出之差。复用步将其加到当前首层输出上，近似当前末层表示，保留 3 个条件位置和 4096 个图像位置。",
    "links": [
      {
        "id": "A",
        "op": "DecoderLayer",
        "to": "hy-block",
        "kind": "展开",
        "scope": "完整步首层",
        "box": [
          22.53855,
          19.93532,
          14.36012,
          4.7355
        ]
      },
      {
        "id": "D",
        "op": "DecoderLayer",
        "to": "hy-block",
        "kind": "展开",
        "scope": "复用步首层",
        "box": [
          80.96235,
          62.04666,
          14.36012,
          4.7355
        ]
      },
      {
        "id": "B",
        "op": "DecoderLayer",
        "to": "hy-block",
        "kind": "展开",
        "scope": "完整步后 31 层",
        "box": [
          12.40961,
          49.57265,
          17.33683,
          4.7355
        ]
      }
    ]
  },
  "hy-bridge": {
    "title": "PreparePrefix · 文本重建与逐层 KV 注入",
    "note": "AR 文本和尺寸通过请求字段进入 BuildLayout。每层 ARCache 经独立通路注入，只有命中部分跳过查询。图中虚线表示可选输入或条件路径。",
    "links": [
      {
        "id": "E",
        "op": "Embedding",
        "to": "core-text",
        "kind": "说明",
        "box": [
          48.10978,
          73.51589,
          14.77906,
          4.09754
        ]
      },
      {
        "id": "M",
        "op": "ImageCondition",
        "to": "hy-vision",
        "kind": "说明",
        "box": [
          69.04723,
          84.30942,
          18.34364,
          4.09754
        ]
      },
      {
        "id": "INJ",
        "op": "InjectARCache",
        "to": "kv-handoff",
        "kind": "说明",
        "box": [
          12.98022,
          60.96342,
          17.73076,
          4.09754
        ]
      },
      {
        "id": "LEN",
        "op": "ReuseLength",
        "to": "kv-handoff",
        "kind": "说明",
        "box": [
          23.70259,
          50.1699,
          16.41014,
          4.09754
        ]
      },
      {
        "id": "R",
        "op": "BuildLayout",
        "to": "bridge-fields",
        "kind": "说明",
        "box": [
          33.20792,
          39.37638,
          15.13695,
          4.09754
        ]
      }
    ]
  },
  "vi-editstep": {
    "title": "EditChunk · 两次前向与目标 KV 写回",
    "note": "第一步联合处理源 Latent Frame 与目标噪声。第二步保留源 Latent Frame KV，仅更新目标。LowLatent [1,48,1,h,w] 是送往 Refiner 的1 个目标 Latent Frame，NextEditHistory 是下一次预测使用的历史。",
    "links": [
      {
        "id": "A",
        "op": "FirstForward",
        "to": "edit-forward",
        "kind": "说明",
        "box": [
          27.93817,
          14.96002,
          11.45494,
          5.28759
        ]
      },
      {
        "id": "B",
        "op": "SecondForward",
        "to": "edit-chunks",
        "kind": "说明",
        "box": [
          35.52839,
          45.08641,
          13.37935,
          5.28759
        ]
      }
    ]
  },
  "vi-finish": {
    "title": "RefineWindow · 逐 Chunk 调用 Refiner 与更新 AnchorLatent",
    "note": "每个 Chunk 调用一次 Refiner，立刻解码。Non-final Chunk 选取最后一个 Video Frame 并重新编码，交给下一 Chunk。Editing First Chunk 跳过 AnchorLatent 和 PreviousLR，全程跳过音频。",
    "context": {
      "vi-overview": "Avatar · First Chunk 以高分辨率肖像为锚，Subsequent Chunk 使用上一 Chunk 最后一个 Video Frame 重编码得到的 AnchorLatent。每个 Chunk 新增 3 个 Latent Frame，启用 DAC。",
      "vi-editing": "Editing · First Chunk 无 AnchorLatent，Subsequent Chunk 使用上一 Chunk 最后一个 Video Frame 重编码得到的 AnchorLatent。每个 Chunk 新增 1 个 Latent Frame，跳过全部音频节点。"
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
    "title": "CleanForward · First Chunk 在 t = 0 重算并提交 KV",
    "note": "第三次 Euler 更新得到 BodyLatent 后，以相同音频和条件再运行一次 29 层 Backbone。只提交各层 KV，速度输出丢弃，BodyLatent 原样进入 Refiner 路径。",
    "links": [
      {
        "id": "A",
        "op": "ChunkAudioFeatures",
        "to": "audio-encoding",
        "kind": "说明",
        "box": [
          56.06098,
          8.91508,
          9.23994,
          6.19523
        ]
      }
    ]
  },
  "hy-ar": {
    "title": "ARStage · Prefill 与逐 token Decode",
    "note": "首次输入 Lp 个模板位置。随后每次只嵌入上轮采样的 NextTokenID，Causal Attention 读取此前各层 K/V。图示单样本常规采样路径。",
    "links": [
      {
        "id": "F",
        "op": "CausalLayer",
        "kind": "展开",
        "to": "hy-ar-layer",
        "box": [
          24.58087,
          28.75455,
          34.25315,
          3.55101
        ]
      },
      {
        "id": "A",
        "op": "Embedding",
        "to": "core-text",
        "kind": "说明",
        "box": [
          39.97411,
          19.40066,
          26.07584,
          3.55101
        ]
      },
      {
        "id": "O",
        "op": "LMHead",
        "to": "core-text",
        "kind": "说明",
        "box": [
          10.14902,
          58.34055,
          21.93982,
          3.55101
        ]
      },
      {
        "id": "K",
        "op": "ARCache",
        "to": "kv-handoff",
        "kind": "说明",
        "box": [
          50.41676,
          38.10844,
          23.75841,
          3.55101
        ]
      }
    ]
  },
  "hy-ar-layer": {
    "title": "CausalLayer · 单层自回归计算",
    "note": "Prefill 与 Decode 共用此层。PastARCache 在冷启动时为空，Decode 时追加当前 token 的 K/V。图中按未分片的头数标注。",
    "links": [
      {
        "id": "F",
        "op": "SparseMoE",
        "kind": "展开",
        "to": "hy-moe",
        "box": [
          33.13153,
          84.52284,
          15.50704,
          2.39458
        ]
      },
      {
        "id": "Q",
        "op": "QKVLinear",
        "to": "core-attn",
        "kind": "说明",
        "box": [
          29.78901,
          13.08258,
          14.92114,
          2.39458
        ]
      },
      {
        "id": "C",
        "op": "CacheAppend",
        "to": "kv-handoff",
        "kind": "说明",
        "box": [
          49.32571,
          45.64887,
          17.57513,
          2.39458
        ]
      }
    ]
  }
};
