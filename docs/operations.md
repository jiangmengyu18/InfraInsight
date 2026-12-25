# InfraInsight 操作指南

## 安装与迁移

使用 Git 与 Python 3.11 以上版本。完整离线测试需要 PyYAML，可在当前 Python 环境运行 `python -m pip install PyYAML`。Windows 需 PowerShell 和目录联接权限，其他平台需支持符号链接。安装前在仓库根目录运行 `python -B tools/infra.py install`。核对来源和目标后加 `--apply`。链接写入 CODEX_HOME 的 skills 目录，默认使用用户目录下的 .codex。重复安装复用同一目标。遇到独立安装时先备份并对比，不会自动覆盖。卸载时核实链接目标，仅解除对应目录链接，保留仓库和本机数据。

在线迁移从可信仓库克隆。离线迁移用 `git archive -o ../InfraInsight.zip HEAD` 导出已审核的提交，解压到新目录再安装。压缩包不含 Git 历史，不能直接推送。重新加载技能，在管理窗口要求按清单恢复已授权的插件与本地调度。仅注册一项综合任务，核实时间、时区和接收窗口。无调度能力时手动调用。上游凭据、服务器登记、运行日志、真实模型配置和实验数据不得入库。

## 按需协同

功能清单及顺序见 [infra.json](../infra.json)。请求可组合多项能力，无需绑定会话。只按当前任务读取相关 Skill。先区分目标硬件与运行环境，按用户指定、项目配置、目标实测核对。存在冲突先澄清。A2、A3、A5 分别确认 SoC、工具版本和指令能力，禁止跨机型猜测。非昇腾设备只使用已验证的通用接口。

复用同一版本、输入、精度、并行配置与设备的结构分析和测量证据，实时占用重新查询。msModeling 在实际使用时检查来源并仅快进当前分支，保留本地修改和实验提交号。无法同步时注明使用的缓存版本。结构报告只含架构和数据流，实测分析见 [建模指南](../.agents/skills/inference-modeling/references/profile.md)。性能优化仅占位。

## 统一巡检

1. 从 [维护 Skill](../.agents/skills/codex-plugin-maintenance/SKILL.md) 执行一次增量采集。仅分析新增反馈和待复核问题。
2. 检查外部插件并按可信渠道自动升级。主仓库是工作区，外部代码仓不列入每日版本检查。
3. 根据证据优化四项能力及公共规则。只测试受影响范围。无相关变化时不重建网页、不启动实验、不执行全量测试。出现回归先恢复稳定版本。
4. 使用生效后的工具检查插件，再按 [服务器步骤](../.agents/skills/server-management/daily-prompt.txt) 检查服务器、容器和保活。新增或身份变化的主机只读。首次保活必须用户手动发起。暂停、停用、有效预留和业务占用优先。禁止为测试启动服务。紧急故障及时报告。
5. 主端审查差异与隐私后发布，手动优化同样执行。结束计时并在同一窗口汇报插件、服务器、保活、效率、同步、异常和建议。单项失败保留现场，继续独立检查。

## 开发、发布与回滚

- 安装或全量验收运行 `python -B tools/infra.py verify`。修改清单后运行 `python -B tools/infra.py docs` 更新首页功能表。结构报告变化运行 `python -B tools/build.py` 和 `python -B tools/reader.py`，核对锚点、图表和阅读版再发布。
- 主端在本地仓库配置 `git config --local maintenance.role primary`。在插件维护 Skill 目录运行 `python -B scripts/sync.py publish`，仅自动提交已跟踪的通用能力和相关文档。新增文件、报告和部署流程单独审查。迁移端在使用前运行 `python -B scripts/sync.py pull`，只允许干净工作区快进，更新后重新加载技能。
- 记录已验证提交。异常时保留本地改动，可用 `git worktree add --detach ../infra-stable <已验证提交>` 在独立目录复测，再切换链接。已发布问题通过审查后的反向提交修复，禁止强推。插件回滚按 [故障说明](../.agents/skills/codex-plugin-maintenance/references/troubleshooting.md) 核实版本和槽位。
