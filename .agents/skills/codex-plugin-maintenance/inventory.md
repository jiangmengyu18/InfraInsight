# 插件清单与恢复指南

InfraInsight 通过 infra.json 统一管理插件维护、服务器管理、模型结构分析、模型建模和 AI 前沿追踪。性能实测归入建模，性能优化仅占位。

从主仓库根目录运行 python -B tools/infra.py install，核对计划后加 --apply。单独迁移本目录只能恢复插件管理。

## 昇腾开发

- MindIE-Agent，已配置。来源 https://gitcode.com/Ascend/MindIE-Agent 。先核对当前发行说明及安装器来源。在空的临时目录从仓库 releases/latest/download/ 获取对应平台安装器。Windows 使用 `./install.ps1 --host codex --dry-run --json`，Unix 使用 `sh install.sh --host codex --dry-run --json`。其他宿主按发行说明替换 codex。检查预演只影响目标客户端，再去掉 --dry-run 执行。保留本地隐私设置。重载后检查 CLI、MCP 工具枚举、知识库查询和三个技能 mindie-agent、mindie-optimize、mindie-workflows。mindie_agent 和 mindie-agent 可能指向相同服务，按启动目标去重。远端连接需要目标机独立授权，未配置时仅验证本地。
- CANNBot 全量安装及恢复见 [场景与双芯片配置](references/cannbot.md)。pypto-framework-debug 用于框架自身开发和回归测试故障，业务算子问题按实际错误选择 pypto-general-debug 或精度相关技能。Triton 任务输入与原地写回校验分别由 triton-task-extractor、triton-op-verifier 提供。

## Codex 配置中明确启用的插件

逐项在目标端官方市场或宿主管理器中查找同名条目，优先使用目标版本提供的等价内置能力。通过实际工具或技能发现验证，不能仅凭缓存目录判定可用。若宿主独占，列出缺失功能。

| 来源 | 标识 | 验证方式 |
| --- | --- | --- |
| openai-bundled | browser、computer-use、unified-computer-use | 核对浏览器与桌面工具可用，按宿主要求授权，避免重复驱动 |
| openai-bundled | codex-app-tools、plan、visualize | 核对任务调度、计划和可视化入口 |
| openai-primary-runtime | documents、pdf、spreadsheets、presentations、template-creator | 核对各技能及依赖，使用临时样例检查读写或模板生成 |

MCP node_repl 由客户端配置，使用本机运行时执行简单计算验证。不要移植 WindowsApps 版本路径。系统技能 imagegen、openai-docs、skill-creator、skill-installer 由宿主提供，按实际可见性核对。本技能随目录复制。

## 宿主提供或缓存的候选项

音效、配乐、环境声及语音生成由 audiogen 的 generate-audio 提供，按目标宿主和账号实际可用性核实。

openai-curated-remote 中的 pages、sites、plugin-management、video-tool、work-pets、visualize 在来源会话有技能入口。按目标账号和市场可用性恢复相应能力，visualize 与内置同名项按能力去重。openai-templates 已由 Codex CLI 确认启用。系统目录中的 create-statusline、match-settings-to-the-task、review-agent 仅确认文件存在。遇到不可用的应用连接列出所需登录，不代替用户授权。

## 可移植协同规则

- 昇腾远端操作优先使用已连接的 MindIE-Agent。算子 API 或报错先按版本查知识库，已验证的 CANNBot 相关技能按需补充，冲突时优先目标环境实测和匹配版本的官方资料。
- 性能调优按需加载 mindie-optimize，多阶段采集、校准和恢复用 mindie-workflows。单纯版本查询不发起实验，普通办公任务不加载昇腾工具。
- 处理文档按文件类型选技能，已有专用连接器时优先使用，缺少能力再考虑浏览器或桌面工具。失败时先核对是否已生效，避免重复写入。
- 恢复后按组件报告已验证、待重启、待登录、来源未核实或宿主不支持，另列调度与规则验证结果。
