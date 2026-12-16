# MindIE Agent 接入

两个 Skill 共用此说明。只依赖公开工具接口，不需要把 MindIE Agent 放入本仓库。复制单个 Skill 到其他位置时，保留本说明的链接或使用 [在线说明](https://github.com/jiangmengyu18/InfraInsight/blob/main/docs/mindie.md)。

1. 检查当前工具清单中的 MindIE Agent MCP 工具。命令行用 `Get-Command mindie,mindie-agent -ErrorAction SilentlyContinue` 或 `command -v mindie || command -v mindie-agent`。只缺一种接口时先用另一种。
2. 两者均缺失时，告知需要哪些能力并询问是否安装。用户同意后，依据 [Ascend/MindIE-Agent](https://gitcode.com/Ascend/MindIE-Agent) 当前安装说明，先预检，选择当前客户端，保留本地隐私档位，安装后执行 `mindie doctor --json`。安装、远程绑定和发布是独立操作。若当前会话尚未加载 MCP，先用 CLI 或本地文件。
3. 查询昇腾约束时先用 `kb_query(query=模型和算子, navigation_only=true)`，仅对相关版本用 `kb_explain(refs=[已返回的版本引用])`。记录证据范围。检索结果若属于其他模型，不据此补齐架构。
4. 确定用户的 target 后用 remote_ls / remote_grep / remote_read 查找入口、实际配置和日志。用 remote_exec_command 核对 git rev-parse HEAD、哈希、实际导入位置及补丁。不要执行陌生模型仓库中的代码来做静态分析。远程写入结果不明时先查任务状态。
5. 有新测试授权时运行 `mindie profiler --schema --json`，同样查询 host、lease、exp、check 等子命令。依据本机 schema 和已安装的 mindie-optimize / mindie-workflows 指引选择流程。先确认设备空闲和租约，采集后验证输出并释放自己的资源。没有相应能力时标注原因，不虚构调用结果。
6. 只上传用户授权的报告。移除 IP、用户名、本地绝对路径、凭据、输入媒体及原始 trace，保留可公开的固定提交、模型配置和必要汇总。
