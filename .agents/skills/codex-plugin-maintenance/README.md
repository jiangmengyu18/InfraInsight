# 插件维护

安装与迁移优先按 InfraInsight 根目录 README.md 执行。单独解压本 Skill 只提供插件维护。凭据、调度、服务器登记留在目标端。

## 依赖与边界

- 维护脚本使用 Python 3.11+ 标准库。Git 同步需要 Git、GitHub 仓库访问权与本机凭据管理器或 SSH。ZIP 可以离线分发，在线升级需要可信源可达。
- 完整功能依赖 Codex 的技能加载、插件市场、MCP、会话访问和本地调度能力。按需安装 Codex CLI。MindIE-Agent 需要可信安装器及独立校验值、MCP 注册和目标端授权。参见 [兼容性](references/compatibility.md)。
- CANNBot 需要 Git、Bash、Node.js 22.20+ 和 Python。按资源使用 Git LFS，知识库按需安装 PyYAML。Windows 需要 PowerShell 和目录联接权限。依赖 fcntl、pread 的场景需兼容的 Linux 环境。设备验证另需匹配的昇腾硬件、驱动、CANN 和任务所需的 torch_npu 等框架。
- 调度时区、时间、输出目录、会话和服务器配置只在目标端设置。私有状态位于 CODEX_HOME 下的 maintenance-state。凭据用本机安全存储。禁传用户项目、原始日志、全局指令全文和第三方安装缓存。

## 同步

统一仓库写入前先按 [协作流程](references/quality.md) 预约明确路径。独立安装与主仓库的发布范围不同。

在技能根目录运行。只信任已核对的 origin 和有写权限的维护者。默认客户端运行 `python -B scripts/sync.py pull`，只允许干净工作区快进。新版本生效前检查变更并重读技能。ZIP 无 Git 历史，需另行克隆才能同步。

仅指定的主客户端执行一次 `git config --local maintenance.role primary`，设置本仓库提交身份，建议用 GitHub noreply 邮箱。每次通用优化完成后运行 `python -B scripts/sync.py publish`。发布前审查差异及隐私，新增文件需先审查并加入 scripts/package.py 的 FILES。脚本校验迁移包、运行测试并在有变更时提交，推送后比较远端提交。失败时保留现场，核查 git status、分支和远端差异，恢复连接后重试。禁止强推。其他客户端的通用改进转交主端合并。

按 [调度模板](references/management.md) 注册每日维护，主端验证后发布，其他客户端在使用前快进。手动优化同样执行。没有后台监听，直接在客户端外编辑的文件在下一次维护时检查。
