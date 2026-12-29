---
name: codex-plugin-maintenance
description: 管理 Codex 插件、MCP 和技能，执行增量巡检、升级与回滚、全局协同和技能触发描述优化、便携打包及跨客户端恢复。适用于插件管理、迁移或任意窗口发现自管 Skill 问题时的即时优化，日常业务调用插件时无需加载。
---

# 插件维护

每日 MindIE 检查通过 scripts/update.py --apply 自动执行多渠道回退。日报分别列出本机版本、正式发行核验结果和可用的源码旁证。release 为 unconfirmed 时禁止据源码相同认定最新。若仅有 HTML 或空列表，如实报告，避免猜测认证故障。见 [更新异常处理](references/troubleshooting.md)。

CANNBot 已选择全部官方和社区场景以及完整技能库，含 Ascend910 和 Ascend950。恢复、检查和升级按 [CANNBot 指南](references/cannbot.md) 处理，避免重复安装和切换用户设备默认值。

始终保持独立 Skill。允许优化本技能内部的规则、描述、清单、测试和脚本。禁止自行扩展为 Plugin、MCP、Hooks、驻留服务或其他架构。需要扩展时仅在日报建议，得到用户明确同意后另行处理。此限制不妨碍维护已授权的插件和既有调度。每次恢复或巡检先读 [管理约定与调度模板](references/management.md)，无需源会话。

先读 [清单](inventory.md) 和 manifest.json。仅分析或查询时保持只读。tools/infra.py 从 InfraInsight 仓库根目录运行，其他脚本以技能目录为工作目录，使用 Python 3.11+ 标准库和 -B。脚本不负责授予权限。日常任务已授权升级、维护规则及本技能；迁移按目标端请求执行。首次部署须确认维护范围，源端授权不继承。

## 即时优化

明确的通用纠正或可复现问题在当轮修复。先读 [并发、接续、验证与发布](references/quality.md)，预约目标文件，最小修改，验证后仅同步自己的改动，记录修复供巡检复核。只读要求优先。机器和项目偏好保留本地，冲突时保留现场。

## 通用性与 GitHub 同步

所有自管技能使用相对路径、宿主设置、项目配置和实测信息，禁止绑定个人环境。上游保持原样，通用内容才进入主仓库。按 [部署与同步](README.md) 区分主端与迁移端。主端每日验证后仅发布本窗口预约的通用改动。外部源码仅在使用时同步。复用稳定结果按 [共享规则](references/quality.md)，实时状态重新探测。

## 每日执行

1. 用 `python -B scripts/efficiency.py start 当前管理会话ID` 统一执行增量采集和计时，不要再单跑 delta.py。按 references/management.md 复核能力索引和恢复标志，分页阅读本轮新增需求短摘，包含管理窗口的人工请求，跳过自动轮次和归档，子智能体只统计异常。仅对值得复核的条目按编号读取上下文。依据管理约定优化本技能与其他窗口的效率，复核上轮改动，保留质量检查。
2. `python -B scripts/core.py` 对照新增插件、MCP、系统和用户技能，区分目标配置、缓存、实际加载。核实 CANNBot 来源及独立入口。先备份待改文件至技能外私有目录。运行 `python -B scripts/update.py --apply`。按清单补查宿主管理、市场、独立插件和新发现项的官方渠道。检测到更新自动沿原可信渠道升级，不切换分支或覆盖用户修改。跳过占用中的破坏性操作。单项失败继续，未核实不能报最新。
3. 检查全局规则和技能描述，按下节维护。每轮复盘本技能的漏检、误报、冲突和回滚，依据真实问题最小修改。更新版本及 CHANGELOG.md，禁止扩大授权、修改调度或关闭日报。校验整个目录，失败恢复本轮改动。下次检查效果。
4. 执行 `python -B scripts/verify.py` 及清单的真实功能测试。失败按 [故障处理](references/troubleshooting.md) 回滚或隔离。通过后加 --record 记录版本，保留每项验证层级。同步修改 manifest.json 和 inventory.md，明确停用项，暂不可用不删除。新插件增加可信适配和测试前按清单人工编排。按 references/management.md 的“巡检后更新共享技能”处理本轮新增问题，核对本机共享入口。
5. 本仓库按变更验证，运行 python -B tools/infra.py verify --skill 受影响技能名，公共逻辑变更时全量验证。无相关变化跳过测试和重打包。以下仅针对独立插件维护包变化，运行 `python -B tests/smoke_tests.py` 及可用的 skill-creator/scripts/quick_validate.py，再运行 `python -B scripts/package.py 输出目录`。本机目录由调度给出，目标机默认使用用户指定的私有输出目录。仅打包白名单，变更时替换 latest 并保留三个历史包。不要打包私有配置、备份、令牌、路径、服务器和会话。
6. 采集开始后，即使部分失败也运行 `python -B scripts/efficiency.py finish`。按管理约定在当前窗口中文汇报，包含效率优化和能力扩展建议。无更新或部分失败也汇报。

## 维护自动协同

delta.py 仅比较本地技能头部与调用策略摘要。优先查看变化项、插件升级涉及项及本轮新增反馈指向的技能。没有新证据时只核对全局托管区段与规则是否一致，跳过旧窗口和未变化的描述。

对照 [通用规则](references/routing.md)、实际加载的全局和项目指令、各 SKILL.md 的 name/description、agents/openai.yaml 隐式调用策略。检查遗漏、冲突、过宽和重复触发。保留显式调用限制和用户指令。上游技能优先用全局规则补充，不改发行缓存。对用户自建且由本管理任务维护的技能，按可复现证据直接优化描述，明确任务、触发边界和反例，保留其他元数据，更新可移植清单及必要的描述差异。在 InfraInsight 中按 infra.json 管理已实现技能，先读仓库 docs/operations.md。优化验证后检查插件。服务器管理和前沿追踪分别调度，不在此重复执行。不要因一次失败泛化。
跨插件优先级与回退写入 routing.md，审查差异后用 `python -B scripts/rules.py --apply` 同步托管区段，保留其他内容。检查手动改动冲突。用正例“跨客户端恢复插件”和反例“分析昇腾推理瓶颈”复核本技能；后者应由昇腾工具处理。复核新会话实际加载，不能凭写入成功断言所有旧窗口生效。

## 恢复

收到“按清单恢复本客户端”后，按 [兼容性](references/compatibility.md) 识别宿主并预演。Codex 下执行 `python -B scripts/bootstrap.py`，核对计划后添加 --apply。MindIE 缺失时按清单取得并核实安装器，传 --installer 和 --sha256。手动编排脚本未覆盖的宿主管理项、缺失的 MCP 注册和登录。保留目标端禁用项与其他配置。复验后按功能查重。独立包只恢复插件管理。完整仓库按 docs/operations.md 和 tools/infra.py schedules 分别恢复已授权调度，使用目标端时区、路径和窗口。无调度能力时说明缺口。首次设增量基线，报告每项可用性。
