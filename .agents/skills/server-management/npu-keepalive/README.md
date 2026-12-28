# 昇腾保活适配

仅用于明确授权的 Linux 昇腾主机。先运行上级 verify.py 隔离测试。只读探测使用 probe.py。登记文件 hosts.json 和部署配置均保留本地，禁止迁移身份或授权。

在独立私有目录复制 config.example.yaml 为 config.yaml、examples 为 models。按实际设备填写卡组、身份摘要、容器、模型目录、服务配置和工作负载。示例路径无效。核对 settings.py 预检、设备所有权和空闲窗口。确认后方可为单台主机设置 enabled 和 start_confirmed。服务模板约定 /opt/npu-keepalive，部署前核对主机与容器路径、脚本摘要和依赖。control.py 管理暂停和预约。不得为测试启动服务或打断业务。切换平台需另行适配设备探针、负载和服务。

## 保活控制

自动、暂停、停用三种保活策略见上级 SKILL.md。按目标机独立配置，保留控制文件、预约、模型和本机授权。默认参数来自 config.example.yaml；重启延时、日志速率和自启目标来自 npu-keepalive.service，零点由客户端计划控制。升级前备份并核实归属，部署匹配的脚本及单元后执行 systemctl daemon-reload，不为测试启动服务。

- 首次启动或停用后重新启动必须由用户指定主机。确认身份、脚本、单元、配置和设备，设置双方授权和启用字段、monitor.auto_recovery，运行 settings.py preflight。确认无冲突，使用 control.py resume 清理旧暂停但保留有效预留，执行 systemctl enable --now npu-keepalive.service。复查自启、PID 和运行状态。
- 暂停和恢复分别用 control.py pause、resume。暂停记录 Linux boot_id，同次开机重启监控不会解暂停。开机标识变化时只解除本机上次开机的暂停；旧版无标识记录等待零点核对。腾卡只用 drain，预留用 reserve。
- 停用保活执行 systemctl disable --now npu-keepalive.service，关闭本地和远端 enabled，核实监控停止、工作进程退出和资源释放。不动其他业务。

## 每日判定

修改前核对本地和远端授权、主机和服务身份、实际 ExecStart、单元路径和脚本摘要。仅以下判定可以修改，操作前重新探测确认无并发变化。各步骤最多执行一次，复查不通过则告警。

1. enable-after-preflight 经 settings.py preflight 通过后执行 systemctl enable npu-keepalive.service，只恢复自启配置，不启动。
2. reset-daily-pause 仅零点巡检可用，在服务目录执行 python3 control.py daily --revision <本次探针的pause_revision>。锁内按北京时间复核日期及修订号，保留当日新暂停和有效预留。复查后才判断是否补启。
3. start-after-preflight 或 monitor-only-after-preflight 仅在停机、无重复进程、无冲突和有效预留、settings.py preflight 通过后执行 systemctl start npu-keepalive.service。后者必须确认暂停记录及修订号未变且持久有效，不能执行 resume。复核 PID、控制记录、新鲜阶段及卡况。
4. 其余判定不自动修改。检查监控重复、压测残留、心跳和请求进展、日志异常、开机自启偏差。异常才按单元和本次启动读取有限日志，不扫全量历史。监控的利用率采样和健康检查继续运行，压测期间不扫描其他业务以触发退出。

压测优先复用已验证容器、匹配版本的编译缓存和现有权重。只从已有实测中选择满足卡数、显存、启动时间和利用率要求的负载，缺少证据保留当前方案，不自动跑模型实验。

## 可选的只读模型挂载恢复

优先使用容器创建时声明的只读卷。已有容器不能中断时，可在明确授权的 Linux 主机上安装配套服务。它持久保存的是恢复规则，容器重启后在进入空闲等待、临近调度或失败重试时复核。已在压测、暂停或预留时不挂载。不会启动已停止的容器，不修改 Docker 重启策略，不替换其他人的挂载。

- 仅支持经验证的 Linux arm64 或 x86_64 环境，需要 inotify、open_tree、mount_setattr、move_mount 和宿主机挂载权限。默认不启用。先核实机器与服务归属，确认主机模型路径与容器内同一绝对路径的对应关系。使用可信只读来源，无链接跳转的空挂载点，不覆盖已有文件。
- 在受保护的服务目录单独登记 model-binding.json，属主 root、权限 0600。machine 为已授权机器摘要，profile 为模型配置名，container、id、image 分别为已核实的容器名、完整 ID 和镜像 ID。model 为配置中的模型路径，source 为宿主机解析后的真实目录，manifest 为清单文件名，sha256 为其已验证摘要。仅本机保存，不复制其他主机或自动接受身份变化。
- 用 python3 settings.py check-binding 只读核验。用 python3 settings.py guard-unit 输出配套 systemd 单元，检查本机安装路径与依赖，保存为 npu-keepalive-model.service。验证后 daemon-reload，在主服务运行时 enable --now 配套单元。它随主服务启停，不增加定时巡检。回退时只停用配套单元，恢复已备份代码，保留正在使用的挂载。
- 按运行记录的变更事件触发。只将原模型以 ro,nosuid,nodev,noexec 挂入已登记容器。监控连续失败达到三次时在该单元 journal 写入错误，成功请求后解除。通过 systemctl is-active、guard.json 和 daily.py 核对。不自动向外部发送消息。备用模型必须单独核实权重、环境、并行卡数和既有验证记录，才可加入 fallback_models。
