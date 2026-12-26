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
      },
      {
        "id": "VA",
        "op": "attend",
        "to": "mask",
        "kind": "说明",
        "scope": "VideoQuery",
        "box": [
          38.08313,
          66.30476,
          3.46912,
          2.58806
        ]
      },
      {
        "id": "AA",
        "op": "attend",
        "to": "mask",
        "kind": "说明",
        "scope": "RotAudioQ",
        "box": [
          81.8484,
          66.30476,
          3.46912,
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
    "links": [
      {
        "id": "F",
        "op": "Attention",
        "to": "mask-refiner",
        "kind": "说明",
        "scope": "Refiner",
        "box": [
          43.43559,
          57.23003,
          13.39355,
          2.23385
        ]
      }
    ]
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
      },
      {
        "id": "B",
        "op": "MoEBlock.prefill_editing",
        "to": "mask-edit",
        "kind": "说明",
        "scope": "Reference",
        "box": [
          20.68651,
          69.00908,
          64.21603,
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
      },
      {
        "id": "A",
        "op": "Attention",
        "to": "mask-dit",
        "kind": "说明",
        "scope": "DiT",
        "box": [
          51.17266,
          67.69444,
          11.41398,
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
        "to": "mask-target-pro",
        "kind": "说明",
        "scope": "Target",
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
        "to": "mask-target-pro",
        "kind": "说明",
        "scope": "Target",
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
      },
      {
        "id": "A",
        "op": "CausalAttention",
        "to": "mask-ar",
        "kind": "说明",
        "scope": "AR",
        "box": [
          14.44268,
          51.95655,
          18.93243,
          2.39458
        ]
      }
    ]
  },
  "mg-series": {
    "title": "MAGI-2 Preview · 音视频联合生成",
    "note": "272p 示例 · 448×256，10 秒，125 个 Video Frame。音频和视频分别解码。",
    "links": [
      {
        "id": "Sampler",
        "op": "PreviewSampler",
        "to": "mg-overview",
        "kind": "展开",
        "box": [
          40.98,
          48.45606,
          14.77903,
          5.4104
        ]
      },
      {
        "id": "R",
        "op": "ReferenceEncoder",
        "to": "reference",
        "kind": "说明",
        "box": [
          82.99013,
          31.88176,
          16.29399,
          5.4104
        ]
      },
      {
        "id": "Qwen35",
        "op": "Qwen35",
        "to": "conditioning",
        "kind": "说明",
        "scope": "正文本",
        "box": [
          11.8781,
          15.30747,
          9.63713,
          5.4104
        ]
      },
      {
        "id": "QN",
        "op": "Qwen35",
        "to": "conditioning",
        "kind": "说明",
        "scope": "负文本",
        "box": [
          35.45744,
          31.88176,
          9.63713,
          5.4104
        ]
      },
      {
        "id": "Pool",
        "op": "FigurePool",
        "to": "reference",
        "kind": "说明",
        "box": [
          19.02958,
          31.88176,
          11.2192,
          5.4104
        ]
      },
      {
        "id": "TurboVAE",
        "op": "TurboVAE",
        "to": "decoders",
        "kind": "说明",
        "box": [
          34.49443,
          62.70784,
          10.77038,
          5.4104
        ]
      },
      {
        "id": "AudioDecoder",
        "op": "AudioDecoder",
        "to": "decoders",
        "kind": "说明",
        "box": [
          50.10015,
          62.70784,
          13.51855,
          5.4104
        ]
      }
    ]
  },
  "mg-overview": {
    "title": "PreviewSampler · 双路 CFG 与同步更新",
    "note": "默认 100 步，每步各有一条正文本分支和一条负文本分支。",
    "links": [
      {
        "id": "D",
        "op": "PreviewTransformer",
        "to": "mg-transformer",
        "kind": "展开",
        "box": [
          64.15427,
          40.37884,
          11.06223,
          4.7355
        ]
      },
      {
        "id": "P",
        "op": "PackCFG",
        "to": "pack",
        "kind": "说明",
        "box": [
          72.06124,
          27.90483,
          6.757,
          4.7355
        ]
      },
      {
        "id": "VC",
        "op": "VideoCFG",
        "to": "guidance",
        "kind": "说明",
        "box": [
          78.29449,
          67.35967,
          7.1061,
          4.7355
        ]
      },
      {
        "id": "AC",
        "op": "AudioCFG",
        "to": "guidance",
        "kind": "说明",
        "box": [
          51.26413,
          67.35967,
          7.12319,
          4.7355
        ]
      },
      {
        "id": "VS",
        "op": "VideoUniPC",
        "to": "guidance",
        "kind": "说明",
        "box": [
          13.91528,
          79.83368,
          7.84928,
          4.7355
        ]
      },
      {
        "id": "AS",
        "op": "AudioUniPC",
        "to": "guidance",
        "kind": "说明",
        "box": [
          50.89276,
          79.83368,
          7.86592,
          4.7355
        ]
      }
    ]
  },
  "mg-transformer": {
    "title": "PreviewTransformer · 从分发到输出投影",
    "note": "T2VA 示例 · 每次合批 29364 行，LayerInput 的最后一维为 4×3072。",
    "links": [
      {
        "id": "L",
        "op": "LayerStack",
        "to": "mg-block",
        "kind": "展开",
        "box": [
          52.50123,
          53.25559,
          23.41583,
          3.98445
        ]
      },
      {
        "id": "P",
        "op": "PreAdapter",
        "to": "adapters",
        "kind": "说明",
        "box": [
          16.5426,
          21.76871,
          18.99974,
          3.98445
        ]
      },
      {
        "id": "A",
        "op": "PostAdapter",
        "to": "adapters",
        "kind": "说明",
        "box": [
          54.18762,
          74.24684,
          20.04306,
          3.98445
        ]
      },
      {
        "id": "Dispatch",
        "op": "Dispatch",
        "to": "parallel",
        "kind": "说明",
        "box": [
          6.31893,
          11.27308,
          16.17669,
          3.98445
        ]
      },
      {
        "id": "W",
        "op": "WriteTime",
        "to": "pack",
        "kind": "说明",
        "box": [
          30.21519,
          32.26433,
          17.75256,
          3.98445
        ]
      }
    ]
  },
  "mg-block": {
    "title": "LayerStack · mHC 双分支与层号选择",
    "note": "Block 0–1、38–39 使用 DenseMLP，Block 2–37 使用 MultiHeadMoE。",
    "links": [
      {
        "id": "AP",
        "op": "MHCPre",
        "to": "mg-mhc",
        "kind": "展开",
        "scope": "Attention",
        "box": [
          14.69922,
          21.40264,
          14.39605,
          3.91745
        ]
      },
      {
        "id": "AT",
        "op": "PackedAttention",
        "to": "mg-attn",
        "kind": "展开",
        "box": [
          44.80266,
          31.72177,
          21.65573,
          3.91745
        ]
      },
      {
        "id": "MO",
        "op": "MultiHeadMoE",
        "to": "mg-moe",
        "kind": "展开",
        "box": [
          11.07528,
          64.36079,
          20.16042,
          3.91745
        ]
      },
      {
        "id": "AR",
        "op": "MHCConnect",
        "to": "mhc",
        "kind": "说明",
        "scope": "Attention",
        "box": [
          38.13801,
          42.0409,
          19.01968,
          3.91745
        ]
      },
      {
        "id": "MP",
        "op": "MHCPre",
        "to": "mhc",
        "kind": "说明",
        "scope": "FFN",
        "box": [
          36.51578,
          52.36002,
          14.39605,
          3.91745
        ]
      },
      {
        "id": "MR",
        "op": "MHCConnect",
        "to": "mhc",
        "kind": "说明",
        "scope": "FFN",
        "box": [
          43.2349,
          74.67992,
          19.01968,
          3.91745
        ]
      },
      {
        "id": "DE",
        "op": "DenseMLP",
        "to": "layers",
        "kind": "说明",
        "box": [
          36.85518,
          64.36079,
          16.76901,
          3.91745
        ]
      }
    ]
  },
  "mg-attn": {
    "title": "PackedAttention · 可变长度、Sink 与逐头门控",
    "note": "24 个 Query Head 和 24 个 KV Head，每头 128 维。",
    "links": [
      {
        "id": "QKV",
        "op": "QKVLinear",
        "to": "projection",
        "kind": "说明",
        "box": [
          23.50414,
          16.5558,
          10.70754,
          3.0303
        ]
      },
      {
        "id": "FA",
        "op": "VarlenAttention",
        "to": "mask",
        "kind": "说明",
        "scope": "Packed CFG",
        "box": [
          58.17679,
          56.46711,
          13.27042,
          3.0303
        ]
      },
      {
        "id": "O",
        "op": "OutputLinear",
        "to": "projection",
        "kind": "说明",
        "box": [
          76.97018,
          88.39616,
          11.90891,
          3.0303
        ]
      }
    ]
  },
  "mg-moe": {
    "title": "MultiHeadMoE · 12 个路由头与两条共享路径",
    "note": "每个路由头的输入为 256 维，两个共享分支的输入均为 3072 维。",
    "links": [
      {
        "id": "MH",
        "op": "HeadRouter",
        "to": "mg-router",
        "kind": "展开",
        "box": [
          72.54057,
          47.77416,
          23.16347,
          4.45168
        ]
      },
      {
        "id": "A",
        "op": "SharedFC1",
        "to": "experts",
        "kind": "说明",
        "box": [
          5.19378,
          24.32139,
          22.2851,
          4.45168
        ]
      },
      {
        "id": "D",
        "op": "ModalityFC1",
        "to": "experts",
        "kind": "说明",
        "box": [
          38.32506,
          24.32139,
          23.65563,
          4.45168
        ]
      },
      {
        "id": "MergeLinear",
        "op": "MergeLinear",
        "to": "experts",
        "kind": "说明",
        "box": [
          72.23548,
          71.22693,
          23.77364,
          4.45168
        ]
      }
    ]
  },
  "mg-router": {
    "title": "HeadRouter · 选择分数与实际混合系数",
    "note": "每头 256 个 Routed Experts，Top-K = 6。这里只展开路由分支。",
    "links": [
      {
        "id": "Router",
        "op": "Einsum",
        "to": "experts",
        "kind": "说明",
        "box": [
          37.70001,
          9.31727,
          16.03698,
          3.29317
        ]
      },
      {
        "id": "TopK",
        "op": "TopK",
        "to": "routing",
        "kind": "说明",
        "box": [
          38.93116,
          35.34137,
          13.5747,
          3.29317
        ]
      },
      {
        "id": "GL",
        "op": "GateLinear",
        "to": "experts",
        "kind": "说明",
        "box": [
          6.23667,
          52.69076,
          20.22608,
          3.29317
        ]
      },
      {
        "id": "UL",
        "op": "UpLinear",
        "to": "experts",
        "kind": "说明",
        "box": [
          36.09434,
          52.69076,
          17.97393,
          3.29317
        ]
      },
      {
        "id": "DL",
        "op": "DownLinear",
        "to": "experts",
        "kind": "说明",
        "box": [
          8.58709,
          70.04016,
          21.21,
          3.29317
        ]
      }
    ]
  },
  "lb-series": {
    "title": "LingBot-World v2 · Stepwise 控制与逐 Chunk 交付",
    "note": "480×832 示例 · First Chunk 交付 9 个 Video Frame，Subsequent Chunk 每次交付 12 个。",
    "links": [
      {
        "id": "Runner",
        "op": "ARBlock",
        "to": "lb-overview",
        "kind": "展开",
        "box": [
          47.77793,
          31.88176,
          9.59733,
          5.4104
        ]
      },
      {
        "id": "Camera",
        "op": "CameraEncoder",
        "to": "lb-camera",
        "kind": "展开",
        "box": [
          70.61477,
          15.30747,
          14.23608,
          5.4104
        ]
      },
      {
        "id": "Cond",
        "op": "ImageConditioning",
        "to": "condition",
        "kind": "说明",
        "box": [
          30.65938,
          15.30747,
          15.64541,
          5.4104
        ]
      },
      {
        "id": "UMT5",
        "op": "UMT5",
        "to": "text",
        "kind": "说明",
        "box": [
          4.48185,
          15.30747,
          7.8998,
          5.4104
        ]
      },
      {
        "id": "Store",
        "op": "HistoryStore",
        "to": "history",
        "kind": "说明",
        "box": [
          46.58878,
          48.45606,
          11.73254,
          5.4104
        ]
      },
      {
        "id": "VAE",
        "op": "WanDecoder",
        "to": "decoder",
        "kind": "说明",
        "box": [
          71.44165,
          62.70784,
          12.27796,
          5.4104
        ]
      },
      {
        "id": "Pack",
        "op": "RGBPack",
        "to": "decoder",
        "kind": "说明",
        "box": [
          86.37937,
          79.28213,
          10.27742,
          5.4104
        ]
      }
    ]
  },
  "lb-camera": {
    "title": "CameraEncoder · 从相机轨迹到像素射线",
    "note": "每个像素 6 个分量，经 8×8 折叠后每个空间位置 384 维。",
    "links": [
      {
        "id": "Rays",
        "op": "PixelRays",
        "to": "trajectory",
        "kind": "说明",
        "box": [
          28.39985,
          27.55228,
          38.92838,
          5.04305
        ]
      },
      {
        "id": "PixelUnshuffle",
        "op": "PixelUnshuffle",
        "to": "trajectory",
        "kind": "说明",
        "box": [
          23.34427,
          67.40467,
          49.03955,
          5.04305
        ]
      }
    ]
  },
  "lb-overview": {
    "title": "ARBlock · 四次 Probe 与一次 Clean KV 提交",
    "note": "一个 Chunk 共用相同图像条件、文本和相机控制。图中回边区分重新加噪与最终写回。",
    "links": [
      {
        "id": "D",
        "op": "WorldTransformer",
        "to": "lb-transformer",
        "kind": "展开",
        "box": [
          30.07325,
          53.80117,
          9.41377,
          6.30963
        ]
      },
      {
        "id": "X",
        "op": "FlowInversion",
        "to": "dmd",
        "kind": "说明",
        "box": [
          60.05472,
          73.13019,
          7.77727,
          6.30963
        ]
      },
      {
        "id": "Ren",
        "op": "ReNoise",
        "to": "dmd",
        "kind": "说明",
        "box": [
          60.54392,
          92.45922,
          5.79891,
          6.30963
        ]
      },
      {
        "id": "Time",
        "op": "SelectTimestep",
        "to": "dmd",
        "kind": "说明",
        "box": [
          90.6448,
          37.18067,
          8.35836,
          6.30963
        ]
      }
    ]
  },
  "lb-transformer": {
    "title": "WorldTransformer · 四路输入与预测头",
    "note": "每个 Chunk 的 3 个 Latent Frame 对应 4680 个位置。",
    "links": [
      {
        "id": "B",
        "op": "LingBotAttentionBlock",
        "to": "lb-block",
        "kind": "展开",
        "box": [
          29.58983,
          66.67804,
          18.22192,
          3.4977
        ]
      },
      {
        "id": "Patch",
        "op": "Conv3d",
        "to": "projection",
        "kind": "说明",
        "box": [
          3.53013,
          46.7497,
          7.96418,
          3.4977
        ]
      },
      {
        "id": "CP",
        "op": "CameraLinear",
        "to": "projection",
        "kind": "说明",
        "box": [
          20.10118,
          19.10937,
          11.57446,
          3.4977
        ]
      },
      {
        "id": "Head",
        "op": "Head",
        "to": "projection",
        "kind": "说明",
        "box": [
          80.96605,
          75.89149,
          6.66072,
          3.4977
        ]
      },
      {
        "id": "TT",
        "op": "TimeEmbedding",
        "to": "time",
        "kind": "说明",
        "box": [
          54.51541,
          46.7497,
          12.65073,
          3.4977
        ]
      },
      {
        "id": "TE",
        "op": "TextEmbedding",
        "to": "text",
        "kind": "说明",
        "box": [
          39.38883,
          57.4646,
          12.21745,
          3.4977
        ]
      }
    ]
  },
  "lb-block": {
    "title": "LingBotAttentionBlock · Camera 注入位置与三次残差",
    "note": "CameraStates 是 CrossAttention 的残差输入，CameraTokens 不增加视频序列长度。",
    "links": [
      {
        "id": "SA",
        "op": "SelfAttention",
        "to": "lb-attn",
        "kind": "展开",
        "box": [
          14.99212,
          17.37674,
          10.12523,
          2.14592
        ]
      },
      {
        "id": "Cam",
        "op": "CameraModulation",
        "to": "lb-mod",
        "kind": "展开",
        "box": [
          39.10448,
          28.68209,
          13.36735,
          2.14592
        ]
      },
      {
        "id": "CA",
        "op": "CrossAttention",
        "to": "lb-cross",
        "kind": "展开",
        "box": [
          46.72091,
          46.56129,
          11.16168,
          2.14592
        ]
      },
      {
        "id": "Mod",
        "op": "Modulation",
        "to": "time",
        "kind": "说明",
        "box": [
          41.90744,
          6.07139,
          9.21698,
          2.14592
        ]
      },
      {
        "id": "F1",
        "op": "Linear",
        "to": "layer-weights",
        "kind": "说明",
        "scope": "上投影",
        "box": [
          27.59594,
          69.17199,
          6.79365,
          2.14592
        ]
      }
    ]
  },
  "lb-mod": {
    "title": "CameraModulation · 每层独立的 Scale 与 Shift",
    "note": "每层三处线性变换路径分别产生中间特征、Scale 和 Shift。",
    "links": [
      {
        "id": "C1",
        "op": "InjectorLinear",
        "to": "layer-weights",
        "kind": "说明",
        "scope": "第一层",
        "box": [
          11.54312,
          13.67602,
          37.0027,
          4.83377
        ]
      },
      {
        "id": "SL",
        "op": "ScaleLinear",
        "to": "layer-weights",
        "kind": "说明",
        "box": [
          8.84221,
          66.68239,
          33.84023,
          4.83377
        ]
      },
      {
        "id": "SH",
        "op": "ShiftLinear",
        "to": "layer-weights",
        "kind": "说明",
        "box": [
          60.36786,
          66.68239,
          31.80537,
          4.83377
        ]
      }
    ]
  },
  "lb-attn": {
    "title": "SelfAttention · 当前 Query 与可见历史",
    "note": "查询长度固定为 4680，窗口填满时 K=28080。",
    "links": [
      {
        "id": "W",
        "op": "WindowKV",
        "to": "history",
        "kind": "说明",
        "box": [
          53.94228,
          56.81621,
          15.99261,
          3.55101
        ]
      },
      {
        "id": "QKV",
        "op": "QKVLinear",
        "to": "layer-weights",
        "kind": "说明",
        "box": [
          29.66184,
          10.04677,
          15.78855,
          3.55101
        ]
      },
      {
        "id": "FA",
        "op": "Attention",
        "to": "mask",
        "kind": "说明",
        "scope": "SelfAttention",
        "box": [
          17.69119,
          67.69444,
          13.96269,
          3.55101
        ]
      },
      {
        "id": "QR",
        "op": "RoPE",
        "to": "position",
        "kind": "说明",
        "box": [
          7.39287,
          56.81621,
          11.20979,
          3.55101
        ]
      }
    ]
  },
  "lb-cross": {
    "title": "CrossAttention · 文本 K/V 复用",
    "note": "图中展示冷路径，文本长度 T 与视频长度 S 独立。",
    "links": [
      {
        "id": "K",
        "op": "KeyLinear",
        "to": "text",
        "kind": "说明",
        "box": [
          41.77073,
          14.26814,
          22.18012,
          5.04305
        ]
      },
      {
        "id": "V",
        "op": "ValueLinear",
        "to": "text",
        "kind": "说明",
        "box": [
          71.60523,
          27.55228,
          24.5988,
          5.04305
        ]
      },
      {
        "id": "Q",
        "op": "QueryLinear",
        "to": "layer-weights",
        "kind": "说明",
        "box": [
          6.64025,
          14.26814,
          25.11986,
          5.04305
        ]
      },
      {
        "id": "FA",
        "op": "Attention",
        "to": "mask-cross",
        "kind": "说明",
        "scope": "CrossAttention",
        "box": [
          42.54801,
          54.12054,
          20.62556,
          5.04305
        ]
      }
    ]
  },
  "mg-mhc": {
    "title": "MHCPre · Stream 系数与分支输入",
    "note": "4 路输入合成 1 路分支输入，连接时仍保留 4 路状态。",
    "links": [
      {
        "id": "Phi",
        "op": "MatMul",
        "to": "projection",
        "kind": "说明",
        "box": [
          23.41994,
          32.26433,
          23.96511,
          3.98445
        ]
      }
    ]
  },
  "cp-series": {
    "title": "MiniCPM-o 5.5 · 输入、生成与语音交付",
    "note": "从 DuplexThinker 开始，沿两条输出分支查看哪些内容交给用户、哪些内容进入语音合成。",
    "links": [
      {
        "id": "T",
        "op": "DuplexThinker",
        "to": "cp-overview",
        "kind": "展开",
        "box": [
          32.21062,
          19.43049,
          34.2703,
          6.86767
        ]
      },
      {
        "id": "L",
        "op": "Talker",
        "to": "cp-talker",
        "kind": "展开",
        "box": [
          53.33551,
          55.61139,
          20.61967,
          6.86767
        ]
      },
      {
        "id": "W",
        "op": "Code2Wav",
        "to": "cp-wave",
        "kind": "展开",
        "box": [
          49.24966,
          73.70184,
          28.79135,
          6.86767
        ]
      },
      {
        "id": "F",
        "op": "SpeechBridge",
        "to": "bridge",
        "kind": "说明",
        "box": [
          46.87258,
          37.52094,
          33.54553,
          6.86767
        ]
      },
      {
        "id": "E",
        "op": "SlotParser",
        "to": "tools",
        "kind": "说明",
        "box": [
          1.80574,
          37.52094,
          27.84616,
          6.86767
        ]
      }
    ]
  },
  "cp-overview": {
    "title": "DuplexThinker · Unit 追加与自回归输出",
    "note": "先看音视频如何进入同一序列，再沿 DecoderStack 查看逐层计算。",
    "links": [
      {
        "id": "B",
        "op": "DecoderStack",
        "to": "cp-stack",
        "kind": "展开",
        "box": [
          37.78722,
          54.12054,
          28.9832,
          5.04305
        ]
      },
      {
        "id": "A",
        "op": "AudioEncoder",
        "to": "cp-audio",
        "kind": "展开",
        "box": [
          37.71982,
          14.26814,
          29.11801,
          5.04305
        ]
      },
      {
        "id": "V",
        "op": "VisionEncoder",
        "to": "vision",
        "kind": "说明",
        "box": [
          1.55102,
          14.26814,
          29.57695,
          5.04305
        ]
      },
      {
        "id": "J",
        "op": "SlotPack",
        "to": "slots",
        "kind": "说明",
        "box": [
          41.40804,
          27.55228,
          21.74157,
          5.04305
        ]
      },
      {
        "id": "C",
        "op": "Canvas",
        "to": "canvas",
        "kind": "说明",
        "box": [
          55.39298,
          40.83641,
          19.824,
          5.04305
        ]
      },
      {
        "id": "M",
        "op": "UnitSampler",
        "to": "decision",
        "kind": "说明",
        "box": [
          53.4898,
          80.68881,
          26.50369,
          5.04305
        ]
      },
      {
        "id": "H",
        "op": "LMHead",
        "to": "parameters",
        "kind": "说明",
        "box": [
          56.2162,
          67.40467,
          21.05088,
          5.04305
        ]
      }
    ]
  },
  "cp-audio": {
    "title": "AudioEncoder · 流式 Mel 与历史 K/V",
    "note": "点击 MiniCPMWhisperEncoder，比较首次输入、历史命中和缓存重置时的可见范围。",
    "links": [
      {
        "id": "W",
        "op": "MiniCPMWhisperEncoder",
        "to": "audio-mask",
        "kind": "说明",
        "box": [
          14.46602,
          27.55228,
          67.66694,
          5.04305
        ]
      },
      {
        "id": "F",
        "op": "MelProcessor",
        "to": "audio",
        "kind": "说明",
        "box": [
          2.33499,
          14.26814,
          42.75274,
          5.04305
        ]
      },
      {
        "id": "Y",
        "op": "AvgPool1d",
        "to": "audio",
        "kind": "说明",
        "box": [
          29.88177,
          67.40467,
          36.83544,
          5.04305
        ]
      }
    ]
  },
  "cp-stack": {
    "title": "DecoderStack · 多层调用与输出选择",
    "note": "沿 DecoderLayer 查看层内计算，再对照最后一行与整段语义行的不同用途。",
    "links": [
      {
        "id": "B",
        "op": "DecoderLayer",
        "to": "cp-block",
        "kind": "展开",
        "box": [
          25.86283,
          23.72188,
          49.28883,
          8.38446
        ]
      },
      {
        "id": "R",
        "op": "AlignRows",
        "to": "bridge",
        "kind": "说明",
        "box": [
          56.18885,
          67.89366,
          41.16782,
          8.38446
        ]
      },
      {
        "id": "N",
        "op": "RMSNorm",
        "to": "parameters",
        "kind": "说明",
        "box": [
          30.24084,
          45.80777,
          40.5328,
          8.38446
        ]
      }
    ]
  },
  "cp-block": {
    "title": "DecoderLayer · 混合层与两次残差",
    "note": "点击 LayerMixer 查看两类层，点击 SparseMoE 查看相同的专家计算路径。",
    "links": [
      {
        "id": "M",
        "op": "LayerMixer",
        "to": "cp-mixer",
        "kind": "展开",
        "box": [
          19.59808,
          27.55228,
          30.79631,
          5.04305
        ]
      },
      {
        "id": "E",
        "op": "SparseMoE",
        "to": "cp-moe",
        "kind": "展开",
        "box": [
          20.17508,
          67.40467,
          31.7884,
          5.04305
        ]
      }
    ]
  },
  "cp-mixer": {
    "title": "LayerMixer · 按层配置二选一",
    "note": "选择一类 Mixer，比较它读取的历史状态和输入坐标。",
    "links": [
      {
        "id": "G",
        "op": "GatedDeltaNet",
        "to": "cp-gdn",
        "kind": "展开",
        "box": [
          1.90919,
          30.44619,
          36.84517,
          10.76115
        ]
      },
      {
        "id": "F",
        "op": "FullAttention",
        "to": "cp-attn",
        "kind": "展开",
        "box": [
          54.09922,
          30.44619,
          32.70424,
          10.76115
        ]
      },
      {
        "id": "S",
        "op": "Select",
        "to": "layers",
        "kind": "说明",
        "box": [
          37.90697,
          58.79265,
          22.19995,
          10.76115
        ]
      }
    ]
  },
  "cp-gdn": {
    "title": "GatedDeltaNet · 卷积与递归状态",
    "note": "从 ConvPast 与 DeltaPast 两个入口追踪历史如何影响当前输出。",
    "links": [
      {
        "id": "R",
        "op": "GatedDeltaRule",
        "to": "linear",
        "kind": "说明",
        "box": [
          40.39925,
          54.12054,
          20.89933,
          5.04305
        ]
      },
      {
        "id": "C",
        "op": "CausalConv1d",
        "to": "linear",
        "kind": "说明",
        "box": [
          7.33453,
          40.83641,
          19.75198,
          5.04305
        ]
      },
      {
        "id": "F",
        "op": "GateParameters",
        "to": "linear",
        "kind": "说明",
        "box": [
          40.45672,
          40.83641,
          21.34395,
          5.04305
        ]
      }
    ]
  },
  "cp-attn": {
    "title": "Full Attention · Q/K 归一化、旋转与因果读取",
    "note": "点击 Attention，切换首次 Prefill、下一 Unit 追加和单 token Decode。",
    "links": [
      {
        "id": "A",
        "op": "Attention",
        "to": "mask",
        "kind": "说明",
        "box": [
          34.26046,
          63.75121,
          11.73904,
          3.98445
        ]
      },
      {
        "id": "R",
        "op": "RoPE",
        "to": "canvas",
        "kind": "说明",
        "box": [
          19.10893,
          42.75996,
          9.42457,
          3.98445
        ]
      },
      {
        "id": "W",
        "op": "KVCache",
        "to": "cache",
        "kind": "说明",
        "box": [
          51.6656,
          53.25559,
          12.09851,
          3.98445
        ]
      },
      {
        "id": "P",
        "op": "QKVProjection",
        "to": "parameters",
        "kind": "说明",
        "box": [
          29.86618,
          11.27308,
          16.00363,
          3.98445
        ]
      }
    ]
  },
  "cp-moe": {
    "title": "SparseMoE · 路由分派与共享分支",
    "note": "从 RouterLogits 追踪 TopKRouter 的两项输出，再看专家结果如何与共享分支相加。",
    "links": [
      {
        "id": "T",
        "op": "TopKRouter",
        "to": "routing",
        "kind": "说明",
        "box": [
          1.89783,
          27.55228,
          20.11103,
          5.04305
        ]
      },
      {
        "id": "F",
        "op": "RoutedExperts",
        "to": "parameters",
        "kind": "说明",
        "box": [
          10.64368,
          54.12054,
          23.23416,
          5.04305
        ]
      },
      {
        "id": "H",
        "op": "SharedExpert",
        "to": "routing",
        "kind": "说明",
        "box": [
          53.87856,
          27.55228,
          22.10856,
          5.04305
        ]
      }
    ]
  },
  "cp-talker": {
    "title": "Talker · Spoken 条件与 Codec Decode",
    "note": "从 SpokenIDs 和 SpokenStates 两路输入开始，点击 LlamaModel 查看语音序列的因果边界。",
    "links": [
      {
        "id": "L",
        "op": "LlamaModel",
        "to": "talk-mask",
        "kind": "说明",
        "box": [
          44.56912,
          67.19437,
          22.98644,
          3.60598
        ]
      },
      {
        "id": "C",
        "op": "Concat",
        "to": "bridge",
        "kind": "说明",
        "box": [
          32.80318,
          57.69569,
          16.87976,
          3.60598
        ]
      },
      {
        "id": "Z",
        "op": "Normalize",
        "to": "bridge",
        "kind": "说明",
        "box": [
          4.15417,
          38.69833,
          20.4287,
          3.60598
        ]
      },
      {
        "id": "S",
        "op": "Sample",
        "to": "talker",
        "kind": "说明",
        "box": [
          47.35872,
          86.19173,
          17.40725,
          3.60598
        ]
      }
    ]
  },
  "cp-wave": {
    "title": "Code2Wav · S3 Code 到 24 kHz 波形",
    "note": "沿 Pending 查看新 Code 到达后何时能输出波形。",
    "links": [
      {
        "id": "W",
        "op": "Window",
        "to": "wave",
        "kind": "说明",
        "box": [
          16.16028,
          31.77305,
          24.83025,
          5.8156
        ]
      },
      {
        "id": "F",
        "op": "Flow",
        "to": "wave",
        "kind": "说明",
        "box": [
          36.63206,
          47.0922,
          19.19771,
          5.8156
        ]
      },
      {
        "id": "H",
        "op": "CausalHiFT",
        "to": "wave",
        "kind": "说明",
        "box": [
          49.1621,
          62.41135,
          30.97899,
          5.8156
        ]
      },
      {
        "id": "P",
        "op": "PadLeft",
        "to": "wave",
        "kind": "说明",
        "box": [
          52.54472,
          77.7305,
          24.21374,
          5.8156
        ]
      }
    ]
  }
};
