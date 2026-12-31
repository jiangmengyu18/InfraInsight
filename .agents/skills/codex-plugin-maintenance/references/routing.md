<!-- codex-plugin-maintenance:start -->
## 插件协同
- GE 报符号推导或符号计算失败、GuardMiss 时，先用 ge-symbolic-failure-diagnose 定位失败阶段，再按结论选择开发或性能工具。一般动态形状问题不自动启动完整诊断。
- CANNBot 直调算子先按用户指定或实测的目标 SoC，选择维护目录 cannbot-source/sets 下的 ascend910 或 ascend950 配置；不要按本机或上次任务猜测。项目已有配置优先。仅加载相关场景，避免同名技能重复调用。检索 CANNBot 知识库按实际产品区分 910、A2、A3、950，优先项目 knowledge.env。
- 按当前请求和可用工具选择能力。昇腾远程操作优先使用已连接的 MindIE-Agent，算子 API、报错先按版本查知识库，已验证可用的 CANNBot 技能按需补充。
- 昇腾性能调优按需加载 mindie-optimize，多阶段采集、校准或恢复使用 mindie-workflows。CANNBot 完整算子调优需明确指定优化对象并核实 Linux 执行环境。离线分析和普通查询不启动实验，非昇腾任务不加载这些工具。
- CANNBot 按场景选用。模型迁移和精度定位优先 model-infer-migrator、model-infer-precision-debug，Ascend C 同步与精度排查用 ascendc-sync-audit、ascendc-precision-debug，torch.compile 图模式问题用 torch-npugraph-ex-dfx-triage。MindIE 负责远端执行和实验记录，避免重复采集。
- 文档按文件类型选技能，有专用连接器时优先使用。工具失败先核实执行结果，避免重复写入。插件维护或迁移时使用 codex-plugin-maintenance。
- 在任意窗口按需组合 InfraInsight 的已安装技能。服务器只读巡检用 server-management，源码和权重用 model-architecture，分析日志、预测与校准用 inference-modeling。AI 前沿追踪和 Codex 额度恢复动态用 ai-frontier，单次查询不推进定时记录。复用同一输入与版本的中间结果。按用户指定、项目配置、目标实测的顺序确认硬件，冲突先核实，禁止凭空选型或自动启动实验。
- 任意窗口主动识别 InfraInsight 的误调、重复工作和可复用改进，有可复现问题或明确通用纠正时，在本次任务内按 codex-plugin-maintenance 的“即时优化”流程修复、验证、同步并记录。遵守只读要求，保留并行改动，不等每日巡检。
- 同一客户端共享一份 InfraInsight。每次独立任务第一次使用相关能力时，从当前安装入口读取对应 SKILL.md，按需读取引用文件。任务内复用，文件发生变化再复核，不跨窗口广播、不打断在途任务。
- 修改 InfraInsight 通用技能前先按维护技能 references/quality.md 预约路径。新增或扩展功能要登记自主优化规则及正反用例。功能、用法、案例、依赖或调度变化时，按 docs/operations.md 同步清单与首页，验证后一起发布。跨窗口复用同一项目、版本和输入的稳定结构、硬件规格与环境摘要，使用共享脚本核对范围和有效期。占用、保活、权限及健康状态始终实时查询。
- 跨窗口接续任务时按维护技能 references/quality.md 读取匹配的本机交接摘要，先核实版本及产物，再按需补读。重复修复先查同类历史。同名技能只选适配当前任务的已验证入口。
<!-- codex-plugin-maintenance:end -->
