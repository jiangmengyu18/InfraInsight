# 宿主适配

Windows 使用 python 或 py -3.12、PowerShell 和官方 ps1。Linux/macOS 使用 python3 及上游支持的 sh 安装器。先核实目标架构及发行版支持。脚本通过 CODEX_HOME 或用户目录下 .codex 发现配置。使用目标客户端自带的 codex CLI，检查其 plugin add 和市场支持。其他宿主不要运行 Codex 写入脚本，按相应官方插件、规则、MCP 与调度接口逐项映射。Python 脚本不携带二进制依赖。
版本锁记录来源环境最后通过指定检查的版本，恢复时优先兼容版本并报告差异，不强制降级。缺少受信安装器、账户、网络、市场、调度、SSH 或宿主能力时，记录缺口并继续。
