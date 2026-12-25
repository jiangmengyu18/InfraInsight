# 昇腾保活适配

仅用于明确授权的 Linux 昇腾主机。先运行上级 verify.py 隔离测试。只读探测使用 probe.py。登记文件 hosts.json 和部署配置均保留本地，禁止迁移身份或授权。

在独立私有目录复制 config.example.yaml 为 config.yaml、examples 为 models。按实际设备填写卡组、身份摘要、容器、模型目录、服务配置和工作负载。示例路径无效。核对 settings.py 预检、设备所有权和空闲窗口。确认后方可为单台主机设置 enabled 和 start_confirmed。服务模板约定 /opt/npu-keepalive，部署前核对主机与容器路径、脚本摘要和依赖。control.py 管理暂停和预约。不得为测试启动服务或打断业务。切换平台需另行适配设备探针、负载和服务。
