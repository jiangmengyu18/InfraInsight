# 操作指南

## 一键安装

把[首页的一句指令](../README.md#一键安装)发给 Codex，即可由 Agent 完成安装。只想从终端安装本地技能，可直接使用下面的命令。

### 终端安装

准备 Git 和 Python 3.11+。Windows 需要 PowerShell 和目录联接权限，Linux 和 macOS 需要符号链接支持。首次安装在打算长期保留仓库的位置执行对应系统的命令。

<!-- install:start -->

**Windows PowerShell**

```powershell
git clone https://github.com/jiangmengyu18/InfraInsight.git; if ($LASTEXITCODE -eq 0) { python -B ./InfraInsight/tools/infra.py setup }
```

**Linux / macOS**

```bash
git clone https://github.com/jiangmengyu18/InfraInsight.git && python3 -B ./InfraInsight/tools/infra.py setup
```

<!-- install:end -->

**已有仓库**　进入原仓库根目录，运行 `python -B tools/infra.py setup`，Linux 和 macOS 用 `python3`。只安装部分技能时为每项追加 `--skill 技能名`，例如 `--skill model-architecture`。部分安装会保留已有全局规则。

**安装后**　保留仓库，重新加载技能。可在新窗口输入「列出已安装的本仓库技能，只检查本地入口，不连接服务器」。终端仅完成本地安装。外部插件的安装与实际调用、登录及调度由目标客户端中的 Agent 按授权处理。

[常见问题](#安装排障) · [更新与卸载](#安装与迁移) · [调度设置](#独立巡检)

### 终端选项

| 在仓库根目录执行 | 作用 |
|---|---|
| `python -B tools/infra.py setup` | 一键安装本地技能，合并规则并报告插件配置线索 |
| `python -B tools/infra.py setup --skill inference-modeling` | 只安装模型建模，保留现有全局规则 |
| `python -B tools/infra.py install` | 只预览技能目录链接。追加 `--apply` 只建链接 |
| `python -B tools/infra.py verify` | 离线验证，使用临时目录与测试样例 |
| `python -B tools/infra.py schedules` | 查看默认调度模板，交给客户端按授权恢复 |

### 依赖与硬件

<!-- dependencies:start -->

- [MindIE-Agent](https://gitcode.com/Ascend/MindIE-Agent)　在已授权的昇腾环境执行远程任务、记录实验
- [CANNBot](https://gitcode.com/cann/cannbot)　开发、排查和优化昇腾算子，保留 Ascend910 和 Ascend950 两套配置
- [msModeling](https://gitcode.com/Ascend/msmodeling)　首次调用 TensorCast 时按需获取，后续使用前同步源码

<!-- dependencies:end -->

安装和插件巡检都不下载 msModeling，已有日志可以直接分析。需要 TensorCast 时由建模技能调用[按需同步脚本](../tools/msmodeling.py)，再按版本准备依赖。设备巡检和保活目前适配昇腾。A2、A3、A5 分别核实，其他设备使用已验证的通用能力。

### Agent 执行顺序

用户说“帮我安装”并给出本仓库地址时，按[仓库安装入口](../AGENTS.md)执行以下步骤。默认覆盖全部已实现技能。用户明确指定范围时只处理所选项。

1. **确认安装位置。** 识别宿主、系统、架构和 `CODEX_HOME`（默认 `~/.codex`）。先从现有技能链接和用户指定目录找共享仓库，核对 origin、分支及未提交修改。可信、干净且能快进时才更新。没有仓库时从用户给出的 GitHub 地址克隆到长期保留的位置。同名目录来源不明时停止覆盖。其他宿主按[兼容性说明](../.agents/skills/codex-plugin-maintenance/references/compatibility.md)处理。
2. **安装技能。** 在仓库根目录运行 `python -B tools/infra.py setup`。只选部分功能时为每项追加 `--skill 技能名`。预检冲突后按选中范围运行离线验证，通过后链接到目标客户端。全量安装会预检、备份并合并全局协同规则的托管区段，保留其他内容。命令可重复执行，原有独立安装先对比。仓库里的开发计划无需安装。
3. **补齐插件。** 读取[维护清单](../.agents/skills/codex-plugin-maintenance/inventory.md)和[恢复流程](../.agents/skills/codex-plugin-maintenance/SKILL.md#恢复)。整仓安装默认检查并补齐适用的 MindIE-Agent 和 CANNBot，不批量启用无关市场插件。先验证已有入口，跳过已禁用项。对缺失的 MindIE-Agent 核实官方安装器来源、独立校验值和预演结果后安装，检查 CLI、MCP 注册和实际工具发现。对 CANNBot 按[全量流程](../.agents/skills/codex-plugin-maintenance/references/cannbot.md)恢复场景与双芯片配置，运行 doctor 及技能验证。保留项目选型。登录、授权、平台支持或校验条件不足时列出缺口并继续其他项目。
4. **接入客户端。** 按[独立巡检](#独立巡检)查重并恢复目标端已授权的任务，保留原时间与接收窗口。没有调度权限时提供模板。新设备不继承旧设备授权，服务器首次保活需手动启动。安装不连接业务服务器，不启动实验。
5. **交付结果。** 列出各项的安装或复用结果、启用状态、实际验证范围、未通过原因与下一步。链接成功仅代表文件就位。重载技能后核对实际发现的入口。用“列出本地技能，不连接服务器”验收，不用设备压测验收。

## 安装排障

- **找不到 Git 或 Python**　运行 `git --version` 与 `python --version` 核实。Windows 若只有 Python 启动器，可将命令中的 `python` 换为 `py -3.12` 等已安装的合适版本。
- **目标目录已存在**　确认来源后进入原仓库运行 `setup`。遇到同名独立技能或规则标记冲突，先备份比对，保留已有文件，解决冲突再重试。
- **缺少 PyYAML**　服务器测试依赖 PyYAML。安装器优先复用当前解释器，缺失时仅在 `CODEX_HOME/maintenance-state/infra-verify` 内建立独立验证环境。若缺少 venv、pip 或可用软件源，先准备含 PyYAML 的 Python 环境再重试。手动验证可直接使用安装输出中的解释器路径。
- **显示已链接但找不到技能**　确认客户端的 `CODEX_HOME`、目录权限及仓库位置，重新加载技能。插件仍需检查启用状态和真实工具发现，不能只看缓存。

## 安装与迁移

**更新。** 先核对来源、分支和工作区，迁移端仅在干净且可快进时运行 `git pull --ff-only`，再执行 `python -B tools/infra.py setup` 复核新增项。在有本地修改的仓库先保留改动。

**卸载。** 核实 `CODEX_HOME/skills` 下对应链接的真实目标。仅解除指向本仓库的技能链接，保留仓库、独立安装和用户数据。完整卸载时只移除本套件的托管规则段和对应调度，其他插件与配置保持原样。

在线迁移从可信仓库克隆。离线迁移用 `git archive -o ../skills.zip HEAD` 导出已审核的提交，解压到新目录再安装。压缩包不含 Git 历史，不能直接推送。重新加载技能，在管理窗口要求按清单恢复已授权的插件与本地调度。按下节逐项查重并注册已授权功能，核实时间、时区和接收窗口。无调度能力时手动调用。上游凭据、服务器登记、运行日志、真实模型配置和实验数据不得入库。

## 按需协同

功能清单及顺序见 [infra.json](../infra.json)。请求可组合多项能力，无需绑定会话。只按当前任务读取相关 Skill。先区分目标硬件与运行环境，按用户指定、项目配置、目标实测核对。存在冲突先澄清。A2、A3、A5 分别确认 SoC、工具版本和指令能力，禁止跨机型猜测。非昇腾设备只使用已验证的通用接口。

复用同一版本、输入、精度、并行配置与设备的结构分析和测量证据，实时占用重新查询。msModeling 在实际使用时检查来源并仅快进当前分支，保留本地修改和实验提交号。无法同步时注明使用的缓存版本。结构报告只含架构和数据流，实测分析见 [建模指南](../.agents/skills/inference-modeling/references/profile.md)。性能优化仅占位。

## 独立巡检

运行 `python -B tools/infra.py schedules` 查看默认时间、步骤和任务模板。安装 Skill 本身不写入调度。使用宿主本地调度，同一功能的多个时刻优先放进一条任务。按功能查重，调整时原位更新，保留其他任务。迁移旧综合任务时先核实已覆盖范围，再拆为独立任务，避免保留两份服务器巡检。

[默认时间与汇报内容](../README.md#每日巡检)由清单生成。只有插件管理采集窗口反馈。远程精选插件由 Codex 客户端更新，每日只核对可用性和实际调用异常。其他插件按[插件巡检范围](../.agents/skills/codex-plugin-maintenance/references/management.md#插件巡检范围)更新。服务器任务按当前权限检查，跨日复核前一天的暂停，有效预留不变。前沿追踪需要联网检索，核实账号额度还需要宿主用量工具。

时间、周期、启停和接收窗口分别在目标客户端配置。可集中或分散，窗口不绑定功能。目标时区不同时换算并核实下次执行时间。前沿追踪改时间时把当日全部北京时间用 --times 传给脚本。模板不含个人路径和会话 ID，按当地实际入口、权限和目标窗口填写，注册后核对启用状态、时间及目标。设备离线、宿主限流或任务排队可能延迟执行。

各任务独立汇报，无变化或部分失败也说明。相同时刻互不等待，宿主串行时按实际触发执行，失败不影响其他任务。仅复用已验证的稳定摘要，实时查询权限、额度和占用。单项巡检不触发其他任务，不自动启动实验、重建网页或发布业务数据。通用改进在主端验证、审查后同步。模型结构分析、建模按需执行，性能优化仍为占位。

## 开发、发布与回滚

### 新功能验收

新增独立技能、给已有技能增加能力以及每次功能扩展都要覆盖自主优化。按新增需求、实际表现和上轮反馈提出改进，主动复现、修复并验证。个人偏好留在本地，架构或权限扩展只提出建议。日常处理见[自主优化流程](../.agents/skills/codex-plugin-maintenance/references/management.md#自主优化)。

1. 在 infra.json 对应技能的 features 中注册简短、全仓唯一的英文标识，只使用小写字母、数字和下划线，以字母开头。实现新能力增加一项，修正已有行为则沿用原标识并更新用例。
2. 在对应 SKILL.md 的“自主优化”表加入同名行，明确反馈来源、观测指标、复核时机、改进条件和回退条件。沿用现有表头。指标必须能在目标场景中核实。新增插件适配也要覆盖触发、冲突和回退。
3. 在 [离线测试](../tools/feature_checks.py) 的 Cases 类添加 test_标识_success 与 test_标识_failure，覆盖真实预期和失败边界，使用临时目录和模拟数据。不得使用空断言、跳过用例、真实凭据或在线实验。检查新旧功能是否正确组合、已禁用项是否受保护。
4. 运行 python -B tools/infra.py check-docs 检查登记，功能变化先按下节重新生成文档。运行 python -B tools/infra.py verify --skill 技能名 验证受影响项，公共变更全量验证。测试失败时优化并重测。检查可发现清单、技能说明与用例不一致，评审仍须对照实际需求查漏并确认测试覆盖了新行为。

### 同步首页

1. 增删技能或改变用法时，同步维护 [infra.json](../infra.json) 中的名称、真实问法和交付结果。检查相应技能入口、调度、上游用途与验证样例。项目名称、账号和分支也由清单管理。
2. 案例按 reports 目录自动收录。使用 HTML 标题和简介，可选用 reading-guide 和 reading-anchor 元数据指定导读和结构总图入口。首页不放 Mask 配图，报告内保留交互。修改首页文案请编辑 [模板](../tools/README.template.md)，封面布局见 [SVG 模板](../tools/cover.template.svg)。不直接编辑生成物。
3. 运行 `python -B tools/infra.py docs`，核对首页、封面和本指南的终端命令及依赖差异。首页安装区只展示一句发给 Codex 的安装指令和高级指南入口。`python -B tools/infra.py check-docs` 只读检查目录、字段、链接、锚点和生成物。校验无法判断文案是否准确，审核时按示例走一遍。将源文件和生成物在同一提交发布。GitHub 检查失败时更正来源后重新生成。

### 重要更新

- 新能力、新图解、影响实际用法的修复或提效通过验证后，在[项目更新](../CHANGELOG.md#重要更新)的三列表格中记录北京时间日期、功能和一句使用变化。日期写作 YYYY-MM-DD，同一天同一功能合并，最新日期在前。同日条目按表中顺序展示。
- 即时优化随功能一起更新，插件管理每日巡检复核新增变更和遗漏。只收录有依据的改进。普通版本检查、小幅文案调整、未验证结论和私人信息不进入首页。详细历史保留在对应变更记录中。
- 先预约根目录 CHANGELOG.md 和 README.md。运行 python -B tools/infra.py docs 后，首页只展示近半年内最新的八条。起始日期为当天往前推六个月，包含起始日，遇到月末无对应日期时取当月最后一天。只因条目到期时，仅更新 README.md。归档包可按生成时的日期离线验证。

### 验证与发布

- 安装或全量验收运行 `python -B tools/infra.py verify`。结构报告变化运行 `python -B tools/build.py` 和 `python -B tools/reader.py`，核对锚点、图表和阅读版再发布。安装流程变更时，使用已安装 PyYAML 的解释器运行 `python -B tools/test_setup.py`，只在临时目录测试。
- 主端在本地仓库配置 `git config --local maintenance.role primary`。在插件维护 Skill 目录运行 `python -B scripts/sync.py publish`，仅自动提交已跟踪的通用能力和相关文档。新增文件、报告和部署流程单独审查。迁移端在使用前运行 `python -B scripts/sync.py pull`，只允许干净工作区快进，更新后重新加载技能。
- 记录已验证提交。异常时保留本地改动，可用 `git worktree add --detach ../infra-stable <已验证提交>` 在独立目录复测，再切换链接。已发布问题通过审查后的反向提交修复，禁止强推。插件回滚按 [故障说明](../.agents/skills/codex-plugin-maintenance/references/troubleshooting.md) 核实版本和槽位。
