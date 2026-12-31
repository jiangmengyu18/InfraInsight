# CANNBot 全量恢复与维护

用户选择官方和社区全部场景、完整技能库、Ascend910 及 Ascend950 两个系列。保留两个独立配置，运行时确认目标设备，不能把一套设为另一套的回退。完整目录见 manifest.json 的 cannbot.selected。社区插件可能只有其他客户端的工作流，报告兼容性差异。

## 来源与部署

- 在目标端 CODEX_HOME 下的 maintenance-state/cannbot-source 中管理源码。按 manifest.json 中的可信来源把 cannbot 和 cannbot-skills 分别克隆到 app 和 skills。核对来源、提交、许可证及安装脚本。安装前备份目标配置、个人市场和相关目录。Windows 仅在 Git 进程中开启 core.longpaths，优先短路径。需要 Git、Bash、Node 22.20+ 和 Python 3.11+。这些目录有被引用的链接，不能当成普通缓存清除。
- 用 node app/script/bin/cannbot.js install ID --tool codex --source app --target 目标目录 --dry-run --json 核对后去掉预演参数。该安装器还会注册用户个人市场。来源仓的 model-infer-optimize、ops-perf-optimize、torch-compile 共用 preview；其他原生插件分别用 sets/ID。支持外部技能仓时添加 --skills 指向 skills，独立插件不传。collaborative-agent-kernel-evolution 对应 cake，指定 --plugin-dir 指向其实际插件目录。可共享已验证的知识库、算子参考仓及开发包，避免重复下载。不要把隔离工作区的 Hooks 和智能体指令强行复制到用户项目。
- ops-direct-invoke 用两次独立安装，目标为 sets/ascend910、sets/ascend950。分别设置进程变量 CANNBOT_DIRECT_INVOKE_CONFIG 指向 JSON 文件，内容为 `{"platform":"ascend","chip":"ascend910","repo":"common","language":"unspecified","preferences":{"interaction":"confirm"}}`，第二次只替换 chip。核实各自 .cannbot/ops-direct-invoke.json 的 chip、asset_root 与依赖。项目中使用已有工作流或选择匹配配置初始化，保持项目代码独立。
- tilelang-op-orchestrator 和 model-recommend-infer-optimize 可用各自 init.sh project codex 目标目录。pypto-pro-op-orchestrator 转到 pypto-op-orchestrator 的 pro 模式。Tensor 模式依赖 OpenCode 或 DSH。ops-registry-invoke 按上游的 SKILL.md 入口加载。triton-auto-evolve 的 triton-agent-loop 仅提供技能资源，完整循环需 Claude Code。autoresearch 的 workspace 仅支持 Claude 或 OpenCode，保留源码，切勿以注册成功计。其他宿主按其支持的安装器恢复，禁止伪造 Codex 注册。
- 统一知识库根为 preview/.cannbot/dependencies/model-infer-optimize/cannbot-knowledge，按官方知识库说明构建及验证索引。Windows 构建时使用扩展长度根目录。验证和查询时 SQLite URI 不接受该前缀，改用用户目录 .cannbot/kb 实体短目录，分别将 knowledge、governance、artifacts、.agents 联接到已构建知识库同名目录。按目标端项目配置 .cannbot/knowledge.env 的 CANNBOT_KNOWLEDGE_ROOT，保留已有设置，不指定全局芯片。已构建索引时，Windows 若用户技能的准备脚本因缺少 fcntl 失败，直接用短目录下的 .agents/skills/knowledge-query/scripts/knowledge_query.py search，--knowledge-root 指向该短目录，--platform 取目标实测或项目确认的平台。检查返回结果的 count 和 hits，不能只看退出码。缺索引仍须在兼容环境按官方流程准备。终端工具缺少 OpModel、CANN 或 NPU 时分别记录，不自动启动设备任务。
- 运行 scripts/cannbot.py 预检。确认仓库后加 --apply，将完整技能库、注册算子、直调、推荐、TileLang 与知识查询技能按名称去重并链接至 Codex 用户技能目录。保护同名用户技能。额外依赖按场景核实。用官方 doctor --tool codex --scope user --strict 与 scripts/verify.py 检查注册、技能说明或智能体，以及两套配置。汇报本地可见性和实际运行验证的区别。

## 共享索引复核

Windows 安装器遇到目录联接可能保留 knowledgeIndex=pending。先核对依赖联接与共享知识仓、索引的实际归属。按上文短目录调用查询脚本，用已确认的平台分别执行 search --query DataCopy --domain ops --technology ascendc --type apis --platform 平台标识 --status stable --match literal -k 2 --json。在实际工作目录去掉显式根再测一次，核对项目 knowledge.env 是否生效。算子查询需显式区分平台，--all-platforms 仅适用于 runtime。必须分别报告安装器登记状态和真实检索结果，禁止手改登记或为修复单个场景删除共享索引。

## 融合算子校验

技能库中的 ops-design-fusion-paradigms 与应用仓的 ops-fusion-design 分开核实。保留上游的显式调用限制，普通算子任务不自动加载。运行独立自测前确认解释器可导入 NumPy。依赖主插件的用例，先按技能说明核实同次安装的资源目录。分开检出时仅在当前进程指定已验证的 FUSION_PLUGIN_ROOT。缺少插件时列明跳过的集成用例，不能据独立自测推断整条工作流可用。

Windows 上测试夹具如因缺少符号链接权限失败，可在隔离副本用同目标的目录联接复测目录越界检查，保留原断言，复测后还原夹具并注明适配。不要修改安装源或提升系统权限。

## 算子调优与离线诊断

- 只分析一次 DSL 融合调用的通信等待或计算重叠时，先核实跨 Rank 依赖，复用已有源码与证据。可在 cannbot-dsl-mc2-perf-analysis 目录用已安装的 pytest 执行离线 tests。独立 MatMul、单独 AllToAll 或两次独立调用不走这条路径。
- 用户明确要求优化具体算子时才进入 ops-perf-optimize-workflow。执行前在目标环境核实 Python 可导入 fcntl、可读 /proc/sys/kernel/random/boot_id，并核对 CANN 和设备条件。Windows 原生环境可以检查描述、路由和离线分析。文件锁适配无法验证 Linux 路径边界或设备身份，不写入安装目录，不据此放行实验。缺少兼容环境时隔离执行步骤，分别报告测试范围。
- 调优场景源码变更但版本号未变时，在隔离目录用同一安装参数生成前后两份结果。仅归一化安装根路径后核对预览目录的托管说明块、智能体配置、快速指南、技能目标与来源提交。实装内容匹配旧版才备份并同步对应变化，保留其他场景、自定义内容及索引登记。若有冲突则跳过冲突项并报告。不要手改发行缓存。

## 日常更新

若原生场景新增与本机独立入口同名的技能，核对启用状态、实际目标和入口文件，确认完全相同后只把本任务创建的重复联接移入备份。ops-perf-optimize 已直接提供 tool-npu-objdump。Windows 下 RegBase 模板摘要要求原始 LF，私有技能仓在 .git/info/attributes 指定 ops/ascendc-performance-best-practices/references/reduce/templates/dav310/*.template text eol=lf，验证目录测试后保留，不改全局 Git 设置。rca-tools 属于 OpenCode 项目，Codex 只跟踪源码。

升级前用 git diff --name-status 检查改名或删除。旧 npu-objdump-toolkit 已更名为 tool-npu-objdump。检查 scripts/cannbot.py 的 stale 列表，先核对新入口和指向，再仅将本任务管理的旧联接移到私有备份，保留目标内容和用户自建文件。完成后复验。

每轮先比较两仓 git ls-remote HEAD 与本地提交。内容变化时检查来源、变更、权限和依赖，备份并在独立目录预演，通过后仅对无本地修改的可信原分支快进升级，重装受影响场景，核对技能链接、注册、两套芯片配置、知识检索和冲突。失败恢复本轮修改。检测上游补齐的兼容性，按目标宿主启用新增支持，保留明确禁用项。同步版本及清单，未经核实不要更改兼容性结论。
