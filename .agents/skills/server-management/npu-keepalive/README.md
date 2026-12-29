# 昇腾保活适配

仅用于明确授权的 Linux 昇腾主机。先运行上级 verify.py 隔离测试。只读探测使用 probe.py。登记文件 hosts.json 和部署配置均保留本地，禁止迁移身份或授权。

在独立私有目录复制 config.example.yaml 为 config.yaml、examples 为 models。按实际设备填写卡组、身份摘要、容器、模型目录、服务配置和工作负载。示例路径无效。核对 settings.py 预检、设备所有权和空闲窗口。确认后方可为单台主机设置 enabled 和 start_confirmed。服务模板约定 /opt/npu-keepalive，部署前核对主机与容器路径、脚本摘要和依赖。control.py 管理暂停和预约。不得为测试启动服务或打断业务。切换平台需另行适配设备探针、负载和服务。

## 多人管理

每台主机一份 config.yaml、control.json 和 runtime.json。由已有服务器管理员按明确授权在远端 config.yaml 的 keepalive 下维护 admin_uids 数字列表。仅填写已核实的 Linux 登录 UID，保留仍需管理的原账号。删除单个 UID 即撤权，空列表拒绝所有控制，缺省字段沿用单人登记流程。不要将名单写入模板或同步至 GitHub。

- 适用于已有系统管理权限的独立账号。在受信任的主机上使用各自的登录会话，按已有系统权限运行探针与控制器。身份来自内核 /proc/self/loginuid，未设置时不可共管。不要授权任意 Python 或开放服务目录写权限。共用 root 只能识别为同一账号。名单约束本工具，不能限制有权直接修改系统的管理员。
- 首次发现仅提示，复探核验机器摘要、首次启动记录、程序及单元版本、无额外覆盖配置后才可共管。每日各自汇报。机器停用后所有客户端禁止自动补启。个人目录、容器偏好及巡检记录各自保留。
- 所有写命令使用 python3 control.py 动作 --revision 本次revision --snapshot 本次snapshot。由同一次 probe.py 输出取值，drain 加 --task 本次runtime.task，reserve 加 --minutes 时长或 --until 带偏移时间。控制器在 control.lock 排他锁内复核名单、配置、版本和任务，冲突退出后重新探测并核对意图。重复请求不缩短预留。control.py status 仅在服务器查看，control.audit 保存近 32 次控制变更的操作、时间、登录 UID 及修订号，重启自动解除无人工 UID。
- 名单、停用、重新启用与升级仍由系统管理员显式执行。修改配置或替换文件前用同一 control.lock 的 flock 排他锁，锁内复核原摘要和版本，已完成则跳过。原子替换并保留控制记录。停用先在锁内关闭服务器 enabled，再停单元。释放锁后才调用控制器，不持锁等待监控退出。不得用旧客户端配置覆盖服务端。

## 保活控制

自动、暂停、停用三种保活策略见上级 SKILL.md。按目标机独立配置，保留控制文件、预约、模型和本机授权。默认参数来自 config.example.yaml；重启延时、日志速率和自启目标来自 npu-keepalive.service，零点由客户端计划控制。升级前备份并核实归属，部署匹配的脚本及单元后执行 systemctl daemon-reload，不为测试启动服务。

- 首次启动或停用后重新启动必须由用户指定主机。确认身份、脚本、单元、配置和设备，设置双方授权和启用字段、monitor.auto_recovery，运行 settings.py preflight。确认无冲突，使用 control.py resume 清理旧暂停但保留有效预留，执行 systemctl enable --now npu-keepalive.service。复查自启、PID 和运行状态。
- 暂停和恢复分别用 control.py pause、resume。暂停记录 Linux boot_id，同次开机重启监控不会解暂停。开机标识变化时只解除本机上次开机的暂停；旧版无标识记录等待零点核对。腾卡只用 drain，预留用 reserve。
- 停用保活先关闭远端 enabled，再执行 systemctl disable --now npu-keepalive.service，关闭本地 enabled，核实监控停止、工作进程退出和资源释放。不动其他业务。

## 每日判定

修改前核对登记或共同管理权限及远端授权、主机和服务身份、实际 ExecStart、单元路径和脚本摘要。仅以下判定可以修改，操作前重新探测确认无并发变化。各步骤最多执行一次，复查不通过则告警。

1. enable-after-preflight 执行上述带版本参数的 control.py enable，锁内预检，只恢复自启配置，不启动。
2. reset-daily-pause 仅零点巡检可用，在服务目录执行 带上述两个版本参数的 python3 control.py daily。锁内按北京时间复核日期及修订号，保留当日新暂停和有效预留。复查后才判断是否补启。
3. start-after-preflight 或 monitor-only-after-preflight 仅在停机、无重复进程、无冲突且无有效预留时执行带版本参数的 control.py start，锁内再次预检。后者必须确认暂停记录及修订号未变且持久有效，不能执行 resume。复核 PID、控制记录、新鲜阶段及卡况。
4. 其余判定不自动修改。检查监控重复、压测残留、心跳和请求进展、日志异常、开机自启偏差。异常才按单元和本次启动读取有限日志，不扫全量历史。监控的利用率采样和健康检查继续运行，压测期间不扫描其他业务以触发退出。

压测优先复用已验证容器、匹配版本的编译缓存和现有权重。只从已有实测中选择满足卡数、显存、启动时间和利用率要求的负载，缺少证据保留当前方案，不自动跑模型实验。

## 可选的只读模型挂载恢复

优先使用容器创建时声明的只读卷。已有容器不能中断时，可在明确授权的 Linux 主机上安装配套服务。它持久保存的是恢复规则，容器重启后在进入空闲等待、临近调度或失败重试时复核。已在压测、暂停或预留时不挂载。不会启动已停止的容器，不修改 Docker 重启策略，不替换其他人的挂载。

- 仅支持经验证的 Linux arm64 或 x86_64 环境，需要 inotify、open_tree、mount_setattr、move_mount 和宿主机挂载权限。默认不启用。先核实机器与服务归属，确认主机模型路径与容器内同一绝对路径的对应关系。使用可信只读来源，无链接跳转的空挂载点，不覆盖已有文件。
- 在受保护的服务目录单独登记 model-binding.json，属主 root、权限 0600。machine 为已授权机器摘要，profile 为模型配置名，container、id、image 分别为已核实的容器名、完整 ID 和镜像 ID。model 为配置中的模型路径，source 为宿主机解析后的真实目录，manifest 为清单文件名，sha256 为其已验证摘要。仅本机保存，不复制其他主机或自动接受身份变化。
- 用 python3 settings.py check-binding 只读核验。用 python3 settings.py guard-unit 输出配套 systemd 单元，检查本机安装路径与依赖，保存为 npu-keepalive-model.service。验证后 daemon-reload，在主服务运行时 enable --now 配套单元。它随主服务启停，不增加定时巡检。回退时只停用配套单元，恢复已备份代码，保留正在使用的挂载。
- 按运行记录的变更事件触发。只将原模型以 ro,nosuid,nodev,noexec 挂入已登记容器。监控连续失败达到三次时在该单元 journal 写入错误，成功请求后解除。通过 systemctl is-active、guard.json 和 daily.py 核对。不自动向外部发送消息。备用模型必须单独核实权重、环境、并行卡数和既有验证记录，才可加入 fallback_models。
