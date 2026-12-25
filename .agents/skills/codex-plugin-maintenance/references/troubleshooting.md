# 恢复及复核

MindIE 首选原生强制刷新。检查失败或只返回缓存时，scripts/mindie_channels.py 并发查询 GitCode 官方发行接口、页面、标签和默认分支。首次使用在本地 maintenance-state/mindie-upstream 建立只读用途的浅克隆，后续读取 FETCH_HEAD 的 pyproject.toml，不运行源码。仅从稳定版本号构造同仓发行通道地址，校验通过后用同一地址原生升级。无可核验发行包时保留现状。独立预演命令为 python -B scripts/update.py，附加 --apply 才会执行更新。

MindIE 切换后 CLI 实测失败会尝试回滚。后续 MCP 验证失败时，核实本轮 last-switch.json 及当前、前一槽位，执行 python -B scripts/rollback.py --apply 后复测。无旧槽位、已被其他任务切换或正在占用时不要强退。沙箱拒绝写入不等于插件损坏。
宿主管理项按原市场恢复可用旧版。若无降级接口，不手改缓存或伪造版本。对照 CODEX_HOME/maintenance-state/backups 中私有备份仅还原自己改动的配置，保留并发修改。技能回退先核对历史压缩包的摘要与内容，在临时目录验证再还原。未解决项标明影响。
增量游标保存在 maintenance-state/offsets.json，丢失时重新设基线。日志截断、读失败、不可见窗口及未归类工具均应注明覆盖范围。
