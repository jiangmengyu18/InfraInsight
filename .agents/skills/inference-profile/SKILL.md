---
name: inference-profile
description: 读取推理日志、算子统计和分布式 trace，结合 MindIE Agent 分析 NPU 模型分阶段时延、通信、量化及优化收益。适合实测和消融，单纯源码架构阅读用 model-architecture。
---

## 运行方式

检查 MindIE Agent MCP 与 CLI。按 [接入说明](../../../docs/mindie.md) 选择能力。都缺失且需要新采集时，询问是否安装官方 MindIE Agent 并运行 doctor。拒绝安装或离线时，只处理已有数据，注明没有执行的新实验。有 CLI 没有 MCP 时通过 CLI 的 schema 发现命令。有 MCP 时用 remote_read 核对日志、remote_exec_command 执行已获授权的采集、remote_write_stdin 跟踪已提交任务。

## 分析与复核

- 确认硬件、实际加载代码、任务、权重、分辨率、步数、并行组、输入及输出。锁定输入、随机种子和测量边界。对冷启动、稳态和 profiler 窗口分表。多卡并行不能把所有 rank 的时间直接相加作为用户时延。
- 新采集优先使用 MindIE Agent 的 profiler、exp、lease 能力。查询 schema 后确定参数和资源，限定采样次数，保留基线。未授权不干预其他任务。将模块范围、chunk、step、rank 与 trace 对齐，单次耗时不计算分位数。
- 对含 Rank、Chunk、Step、OP Type、Count、Total Time(us) 的汇总 CSV 运行 `python scripts/summarize.py 文件.csv`。一次只读一张表。重叠内核累计时间只解释算子工作量。另用有同步边界的墙钟计算请求时延。按单一变量做对照，收益为 (基线−实验)/基线，保留回退项和失败样本。
- 比较算子调用次数和源码循环，识别重算、融合或跳过的层。检查所有阶段的非有限值、帧数、黑帧、音频有效性和输出一致性。失败样本不进入加速结论。
- 按 [性能报告规范](references/metrics.md) 交付证据表、瓶颈图、通信分析、优化优先级和验证限制。联用 $model-architecture 时仅合并条件一致的数据。脱敏摘要并入对应报告，原始 trace 和身份信息留在仓库外。
