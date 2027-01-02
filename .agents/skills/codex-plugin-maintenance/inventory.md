# 插件清单与恢复指南

整仓安装的功能、用例与默认调度统一维护在根目录 infra.json，首页自动汇总。性能实测归入建模，性能优化仅占位。

从主仓库根目录运行 python -B tools/infra.py install，核对计划后加 --apply。单独迁移本目录只能恢复插件管理。

## 昇腾开发

- MindIE-Agent，已配置。来源 https://gitcode.com/Ascend/MindIE-Agent 。先核对当前发行说明及安装器来源。在空的临时目录从仓库 releases/latest/download/ 获取对应平台安装器。Windows 使用 `./install.ps1 --host codex --dry-run --json`，Unix 使用 `sh install.sh --host codex --dry-run --json`。其他宿主按发行说明替换 codex。检查预演只影响目标客户端，再去掉 --dry-run 执行。保留本地隐私设置。重载后检查 CLI、MCP 工具枚举、知识库查询和三个技能 mindie-agent、mindie-optimize、mindie-workflows。mindie_agent 和 mindie-agent 可能指向相同服务，按启动目标去重。远端连接需要目标机独立授权，未配置时仅验证本地。
- CANNBot 全量安装及恢复见 [场景与双芯片配置](references/cannbot.md)。pypto-framework-debug 用于框架自身开发和回归测试故障，业务算子问题按实际错误选择 pypto-general-debug 或精度相关技能。Triton 任务输入与原地写回校验分别由 triton-task-extractor、triton-op-verifier 提供。

CANNBot DSL 通算融合的跨 Rank 等待、重叠与关键路径分析使用 cannbot-dsl-mc2-perf-analysis。纯计算、独立通信和分离调用不触发。完整调优的环境检查见[算子调优与离线诊断](references/cannbot.md#算子调优与离线诊断)。

直调算子按目标芯片选择配置。仅对 Ascend 950 的 RegBase 向量实现检查 ascendc-regbase-best-practice 的 VF 段编排证据，不套用到 910 或非 RegBase 路线。相关脚本变化时，在 ops-direct-invoke 插件根目录用 python -B -m unittest discover -s tests/design_checks -p test.py 复核设计输入，DSL 性能用例的离线检查将目录换成 tests/dsl_performance。离线结果不代表设备可用。

注册算子开发入口 ops-registry-invoke 包含 Host 与 ACLNN 接口契约、交付包模板残留两类静态检查。在该技能目录按变更执行 python -B -m unittest discover -s tests -p "test_check_host_api_contracts.py" 或将文件名换为 test_check_package_hygiene.py，无需连接设备。

融合算子 IR 规则与独立校验由 ops-design-fusion-paradigms 提供，按上游约定由工作流或用户明确选用。需要 ops-fusion-design 的步骤按[融合算子校验](references/cannbot.md#融合算子校验)另行核实。

## Codex 配置中明确启用的插件

逐项在目标端官方市场或宿主管理器中查找同名条目，优先使用目标版本提供的等价内置能力。通过实际工具或技能发现验证，不能仅凭缓存目录判定可用。若宿主独占，列出缺失功能。

| 来源 | 标识 | 验证方式 |
| --- | --- | --- |
| openai-bundled | browser、computer-use、unified-computer-use | 分别核对桌面和浏览器连接。只读检查可用入口，未发现浏览器时标为本次未连接，不据此重装或回退 |
| openai-bundled | codex-app-tools、plan、visualize | 核对任务调度、计划和可视化入口 |
| openai-primary-runtime | documents、pdf、spreadsheets、presentations、template-creator | 核对各技能及依赖，使用临时样例检查读写或模板生成 |

MCP node_repl 由客户端配置，使用本机运行时执行简单计算验证。不要移植 WindowsApps 版本路径。系统技能 imagegen、openai-docs、skill-creator、skill-installer 由宿主提供，按实际可见性核对。本技能随目录复制。

## 客户端管理的远程精选插件

openai-curated-remote 的插件由 Codex 客户端维护版本。已知项见 manifest.json 中的 host 条目，包含声音、页面、站点、视频理解、宠物、插件管理、交互图形和默认模板。迁移时按目标客户端实际提供的入口识别，保留禁用项。visualize 与内置同名项按来源区分，调用时只选一个入口。

每日按[插件巡检范围](references/management.md#插件巡检范围)检查可用性和实际调用异常，不查询远程精选市场或比较版本。

## 系统技能

create-statusline、match-settings-to-the-task、review-agent 仅确认文件存在。遇到不可用的应用连接列出所需登录，不代替用户授权。

## 可移植协同规则

- 昇腾远端操作优先使用已连接的 MindIE-Agent。算子 API 或报错先按版本查知识库，已验证的 CANNBot 相关技能按需补充，冲突时优先目标环境实测和匹配版本的官方资料。
- 性能调优按需加载 mindie-optimize，多阶段采集、校准和恢复用 mindie-workflows。单纯版本查询不发起实验，普通办公任务不加载昇腾工具。
- 处理文档按文件类型选技能，已有专用连接器时优先使用，缺少能力再考虑浏览器或桌面工具。失败时先核对是否已生效，避免重复写入。
- 恢复后按组件报告已验证、待重启、待登录、来源未核实或宿主不支持，另列调度与规则验证结果。
