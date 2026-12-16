const diagramIndex = {
  "vi-series": {
    "title": "Vidu S3",
    "note": "先选任务分支。Avatar 和 Editing 的同名主干使用不同条件，点击带标记的节点查看对应路径。",
    "links": [
      {
        "id": "Q",
        "op": "ProBlock",
        "to": "vi-block",
        "kind": "展开",
        "scope": "Avatar",
        "box": [
          75.88132,
          32.8016,
          8.87614,
          2.04387
        ]
      },
      {
        "id": "EU",
        "op": "EulerStep",
        "to": "vi-overview",
        "kind": "流程",
        "scope": "Avatar",
        "box": [
          68.21168,
          52.69192,
          7.31042,
          2.04387
        ]
      },
      {
        "id": "M",
        "op": "DenseBlock",
        "to": "vi-mini",
        "kind": "子层",
        "scope": "Avatar",
        "box": [
          58.63615,
          32.8016,
          10.19434,
          2.04387
        ]
      },
      {
        "id": "B",
        "op": "DenseBlock",
        "to": "vi-mini",
        "kind": "子层",
        "scope": "Editing",
        "box": [
          10.61967,
          42.74676,
          10.19434,
          2.04387
        ]
      },
      {
        "id": "F",
        "op": "ProBlock",
        "to": "vi-editing",
        "kind": "编辑路径",
        "scope": "Editing",
        "box": [
          27.41104,
          42.74676,
          8.87614,
          2.04387
        ]
      },
      {
        "id": "PREF",
        "op": "Prefill",
        "to": "vi-editing",
        "kind": "条件",
        "scope": "Editing",
        "box": [
          11.50916,
          36.11665,
          5.43589,
          2.04387
        ]
      },
      {
        "id": "R",
        "op": "Refiner",
        "to": "vi-refine",
        "kind": "展开",
        "box": [
          78.14692,
          72.58225,
          6.19149,
          2.04387
        ]
      },
      {
        "id": "A",
        "op": "Audio",
        "to": "vi-condition",
        "kind": "来源",
        "box": [
          72.1161,
          19.54138,
          5.55989,
          2.04387
        ]
      },
      {
        "id": "P",
        "op": "Prefill",
        "to": "vi-history",
        "kind": "缓存",
        "scope": "Avatar",
        "box": [
          59.82818,
          26.17149,
          5.43589,
          2.04387
        ]
      },
      {
        "id": "V",
        "op": "WanEncoder",
        "to": "vi-codec",
        "kind": "编码",
        "scope": "Avatar",
        "box": [
          50.52683,
          19.54138,
          8.74345,
          2.04387
        ]
      },
      {
        "id": "E",
        "op": "WanEncoder",
        "to": "vi-codec",
        "kind": "编码",
        "scope": "Editing",
        "box": [
          2.16162,
          9.59621,
          8.74345,
          2.04387
        ]
      },
      {
        "id": "L",
        "op": "LightVAE",
        "to": "vi-codec",
        "kind": "解码",
        "scope": "Avatar",
        "box": [
          77.7269,
          79.21236,
          7.03153,
          2.04387
        ]
      },
      {
        "id": "O3",
        "op": "LightVAE",
        "to": "vi-codec",
        "kind": "解码",
        "scope": "Editing",
        "box": [
          28.00344,
          89.15753,
          7.03153,
          2.04387
        ]
      },
      {
        "id": "D",
        "op": "DAC",
        "to": "vi-condition",
        "kind": "来源",
        "box": [
          91.76076,
          65.95214,
          5.07835,
          2.04387
        ]
      },
      {
        "id": "U",
        "op": "LatentUpscaler",
        "to": "vi-refine",
        "kind": "上采样",
        "box": [
          71.68378,
          65.95214,
          9.65249,
          2.04387
        ]
      }
    ]
  },
  "vi-overview": {
    "title": "Avatar Pro · Pipeline",
    "note": "Avatar 分支的完整离线路径。主干处理低分辨率 latent，输出暂存至 CPU，再按 Chunk 调用精修器和解码器。",
    "links": [
      {
        "id": "B",
        "op": "ProBlock",
        "to": "vi-block",
        "kind": "展开",
        "box": [
          12.42718,
          30.9233,
          11.8385,
          2.00293
        ]
      },
      {
        "id": "E",
        "op": "T5GemmaEncoder",
        "to": "vi-condition",
        "kind": "条件",
        "box": [
          81.97389,
          7.57206,
          15.14307,
          2.00293
        ]
      },
      {
        "id": "A",
        "op": "Audio",
        "to": "vi-condition",
        "kind": "来源",
        "box": [
          61.02355,
          7.57206,
          7.41548,
          2.00293
        ]
      },
      {
        "id": "P",
        "op": "Prefill",
        "to": "vi-history",
        "kind": "缓存",
        "box": [
          74.21814,
          24.52369,
          7.25009,
          2.00293
        ]
      },
      {
        "id": "M",
        "op": "Refiner",
        "to": "vi-refine",
        "kind": "展开",
        "box": [
          47.61964,
          80.65462,
          8.25787,
          2.00293
        ]
      },
      {
        "id": "V",
        "op": "WanEncoder",
        "to": "vi-codec",
        "kind": "编码",
        "box": [
          71.24677,
          19.24768,
          11.66153,
          2.00293
        ]
      },
      {
        "id": "L",
        "op": "LightVAE",
        "to": "vi-codec",
        "kind": "解码",
        "box": [
          47.05944,
          85.93063,
          9.37826,
          2.00293
        ]
      },
      {
        "id": "K",
        "op": "DAC",
        "to": "vi-condition",
        "kind": "来源",
        "box": [
          59.57237,
          75.3786,
          6.77323,
          2.00293
        ]
      },
      {
        "id": "U",
        "op": "LatentUpscaler",
        "to": "vi-refine",
        "kind": "上采样",
        "box": [
          31.94018,
          75.3786,
          12.87396,
          2.00293
        ]
      }
    ]
  },
  "vi-condition": {
    "title": "条件编码",
    "note": "在主干 Prefill 前构造文本和音频条件。文本进入每层的条件 KV，音频按 Chunk 切片，DAC 另供精修器读取。",
    "links": []
  },
  "vi-codec": {
    "title": "WanEncoder / LightVAE",
    "note": "左侧以 Avatar 单帧肖像为例，编码结果进入 Prefill。右侧以精修后的 48×48 latent 为例，解码时跨 Chunk 保留卷积状态。Editing 的帧数与空间尺寸见任务分支。",
    "links": []
  },
  "vi-block": {
    "title": "ProBlock · 单层",
    "note": "展开 Avatar Pro 的 29 层视频主干。每层先执行 VideoAttention，第 0 层接 Dense FFN，第 1–28 层接 MoE。",
    "links": [
      {
        "id": "A",
        "op": "VideoAttention",
        "to": "vi-attn",
        "kind": "展开",
        "box": [
          14.73361,
          20.78431,
          36.22548,
          2.29692
        ]
      },
      {
        "id": "MO",
        "op": "MoE",
        "to": "vi-moe",
        "kind": "展开",
        "box": [
          49.34495,
          71.76471,
          19.2456,
          2.29692
        ]
      }
    ]
  },
  "vi-attn": {
    "title": "VideoAttention",
    "note": "从 ProBlock 第一次调制后的输入开始。TP4 每卡持有 432 行，AllGather 后投影 Q/K/V，输出投影后返回同一层的残差分支。",
    "links": [
      {
        "id": "QR",
        "op": "RoPE3D",
        "to": "vi-rope",
        "kind": "展开",
        "scope": "Q",
        "box": [
          41.60872,
          42.74676,
          4.97776,
          2.04387
        ]
      },
      {
        "id": "KR",
        "op": "RoPE3D",
        "to": "vi-rope",
        "kind": "展开",
        "scope": "K",
        "box": [
          73.24227,
          42.74676,
          4.97776,
          2.04387
        ]
      },
      {
        "id": "AQ",
        "op": "AudioQuery",
        "to": "vi-rope",
        "kind": "位置编码",
        "box": [
          17.86615,
          36.11665,
          6.07228,
          2.04387
        ]
      },
      {
        "id": "VH",
        "op": "VideoHistory",
        "to": "vi-history",
        "kind": "来源",
        "box": [
          50.55013,
          56.00698,
          6.33965,
          2.04387
        ]
      },
      {
        "id": "TK",
        "op": "TextKV",
        "to": "vi-condition",
        "kind": "条件",
        "box": [
          80.14224,
          56.00698,
          4.51568,
          2.04387
        ]
      }
    ]
  },
  "vi-rope": {
    "title": "位置编码",
    "note": "展开注意力中 Q/K 的旋转与位置注入。视频、音频、编辑参考图使用不同坐标，V 不做旋转。",
    "links": []
  },
  "vi-moe": {
    "title": "MoE · 路由与专家",
    "note": "仅在 ProBlock 第 1–28 层的第二条残差路径执行。每卡输入和输出均为 [432,4096]，第 0 层绕过该分支。",
    "links": []
  },
  "vi-refine": {
    "title": "Avatar Refiner",
    "note": "主干交付低分辨率 latent 后进入精修。图从上采样前的前缀拼接开始，末端将保留的新帧交给 LightVAE。",
    "links": [
      {
        "id": "D",
        "op": "RefinerBlock",
        "to": "vi-refblock",
        "kind": "展开",
        "box": [
          43.29082,
          54.37281,
          19.46748,
          2.04898
        ]
      },
      {
        "id": "DAC",
        "op": "DAC",
        "to": "vi-condition",
        "kind": "来源",
        "box": [
          63.17781,
          48.97551,
          9.39455,
          2.04898
        ]
      },
      {
        "id": "V",
        "op": "LightVAE",
        "to": "vi-codec",
        "kind": "解码",
        "box": [
          60.71024,
          92.15392,
          13.00777,
          2.04898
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
    "note": "Mini 主干 24 层共用这一结构。图从注意力残差输出开始，只展开 FFN 子层，两个任务均无专家路由。",
    "links": []
  },
  "vi-editing": {
    "title": "Editing · 源帧与目标帧",
    "note": "Editing 分支以源帧为条件。第一步建立源 KV，第二步复用，图中省略了公共投影以突出依赖关系。",
    "links": [
      {
        "id": "SE",
        "op": "SegmentRoPE",
        "to": "vi-rope",
        "kind": "位置编码",
        "box": [
          76.82678,
          48.35267,
          10.00234,
          1.90255
        ]
      },
      {
        "id": "V",
        "op": "LightVAE",
        "to": "vi-codec",
        "kind": "解码",
        "box": [
          13.35298,
          91.64733,
          7.38682,
          1.90255
        ]
      }
    ]
  },
  "vi-history": {
    "title": "Avatar · KV 生命周期",
    "note": "跟踪 Prefill 与各 Chunk 的 KV 写入、保留和淘汰。VideoAttention 在拼接历史与当前 K/V 时读取这一状态。",
    "links": []
  },
  "hy-series": {
    "title": "HunyuanImage 3.0",
    "note": "沿版本分支选择执行路径。两处 DecoderLayer 共享单层结构，CFG、条件数量和调度策略因版本而异。",
    "links": [
      {
        "id": "D",
        "op": "DecoderLayer",
        "to": "hy-block",
        "kind": "展开",
        "scope": "Instruct-Distil",
        "box": [
          15.79391,
          47.24138,
          18.16993,
          3.53448
        ]
      },
      {
        "id": "M",
        "op": "DecoderLayer",
        "to": "hy-block",
        "kind": "展开",
        "scope": "Base / Instruct",
        "box": [
          67.21432,
          37.93103,
          18.16993,
          3.53448
        ]
      },
      {
        "id": "J",
        "op": "Insert",
        "to": "hy-overview",
        "kind": "蒸馏流程",
        "box": [
          20.4132,
          37.93103,
          8.93134,
          3.53448
        ]
      },
      {
        "id": "I",
        "op": "Prompt",
        "to": "hy-bridge",
        "kind": "可选前置",
        "box": [
          53.98196,
          4.05172,
          10.09651,
          3.53448
        ]
      },
      {
        "id": "C",
        "op": "Concat",
        "to": "hy-vision",
        "kind": "可选条件",
        "box": [
          70.28676,
          24.65517,
          10.00827,
          3.53448
        ]
      },
      {
        "id": "G",
        "op": "CFG",
        "to": "hy-guidance",
        "kind": "引导",
        "box": [
          72.17592,
          65.86207,
          8.24674,
          3.53448
        ]
      },
      {
        "id": "A",
        "op": "Guidance",
        "to": "hy-guidance",
        "kind": "引导",
        "box": [
          3.52937,
          24.65517,
          11.7572,
          3.53448
        ]
      },
      {
        "id": "V",
        "op": "VAEDecoder",
        "to": "hy-vae",
        "kind": "解码",
        "box": [
          42.97692,
          86.46552,
          14.21594,
          3.53448
        ]
      }
    ]
  },
  "hy-overview": {
    "title": "Instruct-Distil · Pipeline",
    "note": "对应 Instruct-Distil 分支。沿单次去噪迭代查看条件拼接、32 层主干和输出头，最后一次迭代后才运行 VAE。",
    "links": [
      {
        "id": "D",
        "op": "DecoderLayer",
        "to": "hy-block",
        "kind": "展开",
        "box": [
          37.52408,
          30.67909,
          16.91259,
          2.89425
        ]
      },
      {
        "id": "GE",
        "op": "GuidanceEmbedder",
        "to": "hy-guidance",
        "kind": "引导",
        "box": [
          57.9803,
          10.94169,
          17.926,
          2.89425
        ]
      },
      {
        "id": "P",
        "op": "Prompt",
        "to": "hy-bridge",
        "kind": "可选前置",
        "box": [
          4.64246,
          3.3178,
          9.39784,
          2.89425
        ]
      },
      {
        "id": "V",
        "op": "VAEDecoder",
        "to": "hy-vae",
        "kind": "解码",
        "box": [
          26.20924,
          79.66963,
          13.23221,
          2.89425
        ]
      },
      {
        "id": "D",
        "op": "DecoderLayer",
        "to": "hy-sp",
        "kind": "并行",
        "box": [
          37.52408,
          30.67909,
          16.91259,
          2.89425
        ]
      },
      {
        "id": "D",
        "op": "DecoderLayer",
        "to": "hy-cache",
        "kind": "可选缓存",
        "box": [
          37.52408,
          30.67909,
          16.91259,
          2.89425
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
  "hy-bridge": {
    "title": "AR → DiT",
    "note": "展开可选的提示词生成与布局重建。直接文生图绕过 AR 解码，已有前缀 KV 仅在对齐时注入。",
    "links": [
      {
        "id": "I",
        "op": "ImageCondition",
        "to": "hy-vision",
        "kind": "展开",
        "box": [
          33.64471,
          70.04016,
          21.49428,
          3.29317
        ]
      },
      {
        "id": "D",
        "op": "DecoderLayer",
        "to": "hy-block",
        "kind": "展开",
        "box": [
          55.13323,
          87.38956,
          24.18028,
          3.29317
        ]
      }
    ]
  },
  "hy-vision": {
    "title": "ImageCondition",
    "note": "带参考图的 Instruct 系列在组装前缀时分别写入视觉语义和空间位置。直接文生图不经过此分支。",
    "links": [
      {
        "id": "E",
        "op": "VAEEncoder",
        "to": "hy-vae",
        "kind": "编码",
        "box": [
          4.62147,
          27.55228,
          30.04792,
          5.04305
        ]
      }
    ]
  },
  "hy-vae": {
    "title": "VAEEncoder / VAEDecoder",
    "note": "编码端服务于可选的参考图条件，解码端处理最后一次 Euler 更新后的 latent。两条路径在不同阶段调用。",
    "links": []
  },
  "hy-guidance": {
    "title": "CFG · 两种路径",
    "note": "标准 CFG 在模型预测之后组合两路输出。蒸馏版将引导强度与目标时间嵌入主干输入，单分支预测。",
    "links": [
      {
        "id": "D",
        "op": "DistilledForward",
        "to": "hy-block",
        "kind": "主干",
        "box": [
          64.14225,
          35.17835,
          10.34507,
          5.04305
        ]
      }
    ]
  },
  "hy-sp": {
    "title": "SP4 · 序列切分",
    "note": "这是 DecoderLayer 堆叠前后的并行布局。前缀保留在每个 rank，动态序列切分后进入主干，最后汇聚并裁剪。",
    "links": [
      {
        "id": "L",
        "op": "DecoderLayer",
        "to": "hy-block",
        "kind": "展开",
        "box": [
          25.14409,
          38.69833,
          61.26059,
          3.60598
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
          51.75133,
          16.82953,
          20.28202,
          4.45168
        ]
      },
      {
        "id": "D",
        "op": "DecoderLayer",
        "to": "hy-block",
        "kind": "展开",
        "scope": "复用步首层",
        "box": [
          4.75874,
          42.77959,
          20.28202,
          4.45168
        ]
      },
      {
        "id": "B",
        "op": "DecoderLayer",
        "to": "hy-block",
        "kind": "展开",
        "scope": "完整步后 31 层",
        "box": [
          61.97626,
          31.0532,
          24.48628,
          4.45168
        ]
      }
    ]
  }
};
