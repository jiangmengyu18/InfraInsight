# 昇腾保活适配

仅用于明确授权的 Linux 昇腾主机。先运行上级 verify.py 隔离测试。只读探测使用 probe.py。登记文件 hosts.json 和部署配置均保留本地，禁止迁移身份或授权。

在独立私有目录复制 config.example.yaml 为 config.yaml、examples 为 models。按实际设备填写卡组、身份摘要、容器、模型目录、服务配置和工作负载。示例路径无效。核对 settings.py 预检、设备所有权和空闲窗口。确认后方可为单台主机设置 enabled 和 start_confirmed。服务模板约定 /opt/npu-keepalive，部署前核对主机与容器路径、脚本摘要和依赖。control.py 管理暂停和预约。不得为测试启动服务或打断业务。切换平台需另行适配设备探针、负载和服务。

## 暂停与恢复

保活服务由监控进程和压测进程组成。自动按完整空闲窗口启动压测。暂停保留监控；停用整个服务后不自动启动。暂停和恢复均保留有效预留。监控每 15 秒刷新暂停或预留状态。正常压测期间在后台核对卡上进程，两次采样确认同一外部进程则通过当前会话管道停止自身压测，绝不操作外部 PID。复用逐卡 60 秒滚动限速；请求耗时、成功增量与显存不足时的模型选择按机器验证，禁止猜测硬件映射。

仅当每日判定为 monitor-only-after-preflight 且通过上级 SKILL.md 的所有条件时，在服务目录用 /usr/bin/python3 control.py check-pause --revision 原探针的pause_revision 再验。检查失败、暂停版本缺失或变化均不得启动。检查通过立即执行 systemctl start npu-keepalive.service 一次，复核同一暂停版本、监控 PID 和新鲜 paused 状态，确保没有压测。明确恢复时才调用 resume。首次启动、停用后重启及旧程序升级均须先核实机器、控制文件、服务归属和版本。升级保留本机配置、控制文件、预约与业务，先备份，隔离验证后只替换已核验文件。
