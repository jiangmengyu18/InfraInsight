"""Offline tests only. Requires Python 3.11+ and PyYAML."""
import hashlib
import daily
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import yaml

root = Path(__file__).resolve().parent
kit = root/"npu-keepalive"
sys.path.insert(0, str(kit))
import settings
import probe

if not __debug__:
    raise RuntimeError("Run without -O")
for path in root.rglob("*.py"):
    compile(path.read_bytes(), str(path), "exec")
for name in ("SKILL.md","daily-prompt.txt","agents/openai.yaml","npu-keepalive/README.md"):
    assert (root/name).stat().st_size
def fake(*args):
    if args[0]=="date":
        return "local test time"
    if args[-1]=="-l":
        return "Total Count : 2\nNPU ID : 2\nNPU ID : 7"
    if args[-1]=="usages":
        return "Aicore Usage Rate(%) : 30"
    return ""

with patch.object(probe,"run",side_effect=fake), patch.object(sys,"argv",["probe.py"]):
    result=probe.main()
    assert result["aicore"]=={"2":30,"7":30}
    assert result["keepalive"]=="unconfirmed or different host"
    print("Unconfirmed host: read-only queries OK")
with patch.object(probe,"run",side_effect=["new-owned\nother-owned",
        '/new-owned sha256:abc running [{"Source":"/private"}]\n/other-owned sha256:def running [{"Source":"/shared"}]']):
    discovered={}
    probe.personal(discovered,{"owner_tag":"owned","owner_mounts":["/private"]})
    assert discovered["personal"]==[["new-owned","abc","running"]]
with patch.object(probe,"run",return_value="line\n"*100) as journal:
    assert not probe.monitor_log_busy(123)
    assert "_PID=123" in journal.call_args.args
    journal.return_value+="line\n"
    assert probe.monitor_log_busy(123)
key="test-id"
entry={"keepalive":dict(start_confirmed=True,enabled=True,machine_sha256=key,unit="npu-keepalive.service",monitor="/opt/npu-keepalive/monitor.py")}
report=dict(machine_sha256=key,config_identity_matches=True,keepalive=entry["keepalive"],auto_recovery=True,monitor_count=0,worker_count=0,
            hashes=daily.hashes(),monitor="/opt/npu-keepalive/monitor.py")
base="FragmentPath=/etc/systemd/system/npu-keepalive.service\nUnitFileState=enabled\n"
report["service"]=base+"ActiveState=inactive\nMainPID=0"
def decide(e,r):
    return daily.decision(e,r,daily.hashes())
unverified = report
base += "DropInPaths=\n"
report = dict(report,can_control=True,revision="initial",snapshot="verified",
              service=report["service"]+"\nDropInPaths=",
              unit_sha256=hashlib.sha256((kit/"npu-keepalive.service").read_bytes()).hexdigest())
assert decide({},unverified)=="query-only"
assert decide(entry,unverified)=="query-only"
assert decide({},report)=="start-after-preflight"
assert daily.compact("test",{},report)["access"]=="共同管理"
assert decide({"keepalive":{"machine_sha256":"other"}},report)=="query-only"
viewer=daily.compact("test",{},dict(report,can_control=False,paused=True))
assert viewer["access"]=="仅查询" and viewer["keepalive"]["policy"]=="暂停"
assert viewer["status"]=="query-only"
for diff in (dict(can_control=False),dict(can_control=None),dict(snapshot=""),
             dict(keepalive=dict(report["keepalive"],start_confirmed=False)),
             dict(keepalive=dict(report["keepalive"],enabled=False))):
    assert decide(entry,dict(report,**diff))=="query-only"
assert decide(entry,dict(report,unit_sha256="bad"))=="check-unit"
assert decide(entry,dict(report,service=report["service"]+"override"))=="check-unit"
assert decide(entry,dict(report,config_identity_matches=False))=="check-configuration"
with patch.object(Path,"exists",return_value=True):
    for denied in (kit,kit/"control.lock",kit/"control.json",None):
        with patch.object(probe.os,"access",side_effect=lambda path,mode: path!=denied):
            assert probe.can_control(kit) is (denied is None)
assert decide(entry,dict(report,machine_sha256="other"))=="query-only"
assert decide(entry,report)=="start-after-preflight"
active=dict(report,monitor_count=1,service=base+"ActiveState=active\nSubState=running\nMainPID=123",runtime={"model":"test"})
unverified_active=dict(active,snapshot=None)
for e,r,management,service in [
    ({},unverified,"未启用","未启动"),({},unverified_active,"未启用","运行中"),
    (entry,dict(active,machine_sha256="other"),"身份变化，仅查询","运行中"),
    (entry,dict(active,paused=True),"已暂停","运行中"),
    (entry,{},"身份未知，仅查询","未知"),
    (entry,report,"已启用","未启动"),(entry,active,"已启用","运行中")]:
    out=daily.compact("host",e,r)
    assert daily.keepalive_status(e,r)==(management,service)
    assert out["keepalive"]["monitor"]==service
    if management!="已启用" and not r.get("paused"):
        assert out["status"].startswith("query-only") and "model" not in out
def summary(r, e=entry):
    return daily.compact("host",e,r)["keepalive"]
assert summary(unverified_active,{})["note"] == "未接管"
assert summary(unverified,{})["policy"] == "停用"
assert summary(report,{})["policy"] == "自动"
assert "未接管" in summary(dict(active,machine_sha256="other"))["note"]
assert "policy" not in summary(dict(active,machine_sha256="other"))
assert summary(dict(report,device={"device_ids":[0]},devices={"0":{"processes":0}}))["stress"]=="无占卡"
paused=dict(report,paused=True,pause_revision="a"*32)
assert decide(entry,paused)=="monitor-only-after-preflight"
assert decide(entry,dict(paused,reserve_remaining=1))=="reserved"
assert decide(entry,dict(paused,hashes={}))=="check-version"
assert decide({},dict(paused,can_control=False))=="query-only"
assert decide({},dict(paused,pause_due=True))=="reset-daily-pause"
off=dict(paused,keepalive=dict(report["keepalive"],enabled=False))
assert summary(off)["policy"]=="停用" and decide(entry,off)=="query-only"
assert decide(entry,dict(active,paused=True,runtime_age=1,runtime={"phase":"running"}))=="check-pause"
assert summary(report)["stress"] == "未发现压测进程"
assert summary(dict(report,process_scan_incomplete=True))["stress"] == "未知"
assert decide(entry,dict(report,process_scan_incomplete=True))=="check-process"
assert "warning" in summary(dict(off,worker_count=1))
assert summary(dict(off,device={"device_ids":[0]},devices={"0":{"processes":1}}))["stress"]=="未发现压测进程"
assert summary(unverified,{"keepalive":dict(entry["keepalive"],enabled=False)})["policy"] == "停用"
for phase, label in [("idle","等待空闲"),("busy","等待空闲（占用中）"),("reserved","已预留"),("running","压测中")]:
    sample=dict(active,runtime_age=1,runtime={"phase":phase})
    assert summary(sample)==dict(after_reboot="自启，保持自动",policy="自动",monitor="运行中",stress=label)
retry=dict(active,runtime_age=1,runtime={"phase":"idle","failures":3})
assert decide(entry,retry)=="check-retry"
assert "model_warning" in daily.compact("host",entry,retry)
assert "model_warning" in daily.compact("host",entry,dict(active,guard_active=False))
assert "model_warning" not in daily.compact("host",{},dict(unverified_active,guard_active=False))
assert summary(retry)["failures"]==3 and summary(retry)["stress"]=="失败后等待重试"
assert decide(entry,dict(retry,runtime_age=150))=="check-progress"
assert "failures" not in summary(dict(retry,runtime_age=150))
assert decide({},dict(retry,can_control=False))=="query-only"
assert summary(dict(sample,runtime_age=30))["stress"]=="未知"
assert summary(dict(sample,paused=True))["warning"]
assert decide(entry,dict(sample,paused=True))=="check-pause"
assert "phase" not in daily.compact("host",entry,dict(sample,runtime_age=31))
assert decide(entry,dict(sample,paused=True,runtime={"phase":"paused"}))=="query-only"
assert summary(dict(sample,paused=True,runtime={"phase":"paused"}))==dict(after_reboot="自启，切换为自动",policy="暂停",monitor="运行中",stress="已暂停")
assert decide(entry,dict(report,auto_recovery=False))=="query-only"
assert decide(entry,dict(report,hashes={}))=="check-version"
assert decide(entry,active)=="check-progress"
assert decide(entry,dict(active,runtime={"phase":"idle"},runtime_age=10))=="running"
assert decide(entry,dict(active,runtime={"phase":"running"},runtime_age=30))=="check-progress"
assert decide(entry,dict(report,monitor_count=1))=="check-process"
assert decide(entry,dict(report,worker_count=1))=="check-worker"
assert decide(entry,dict(active,monitor_count=2))=="check-process"
assert decide(entry,dict(paused,pause_due=True,reserve_remaining=400))=="reset-daily-pause"
assert decide(entry,dict(paused,pause_due=False))=="monitor-only-after-preflight"
assert decide(entry,dict(off,pause_due=True))=="query-only"
assert decide(entry,dict(sample,last_ok_age=301,runtime={"phase":"running","metrics":{"completed":2}}))=="check-progress"
assert decide(entry,dict(sample,last_ok_age=2,runtime={"phase":"running","metrics":{"completed":2}}))=="running"
no_boot=dict(report,service=report["service"].replace("enabled","disabled"))
assert decide(entry,no_boot)=="enable-after-preflight"
assert summary(no_boot)["after_reboot"]=="待核实"
assert summary(dict(off,service=no_boot["service"]))["after_reboot"]=="不自启，保持停用"
assert "autostart" not in summary(report)
assert decide({},dict(no_boot,can_control=False))=="query-only"
assert decide({"keepalive":dict(entry["keepalive"],paused=True)},report)=="start-after-preflight"
stale={"keepalive":dict(entry["keepalive"],enabled=False)}
assert decide(stale,unverified)=="query-only"
assert decide(stale,off)=="query-only"
assert decide(stale,report)=="start-after-preflight"  # another client re-enabled the service
print("First use, declined, paused, active, enabled+inactive, and identity checks OK")
for cmd in [["test_policy.py"],["test_limits.py"],["test_lifecycle.py"],["test_controls.py"],["test_watch.py"],["test_coordinator.py"],["worker.py","cases","prompts"]]:
    run=subprocess.run([sys.executable,"-B",*cmd],cwd=kit,capture_output=True,text=True)
    if run.returncode:
        raise RuntimeError(run.stdout+run.stderr)
    print("Passed",cmd[0])
for name in ("monitor.py","worker.py","coordinator.py","settings.py","control.py","util.py"):
    print(name,hashlib.sha256((kit/name).read_bytes()).hexdigest())
assert decide(entry,dict(report,paused=True))=="query-only"
assert decide(entry,dict(report,reserve_remaining=1))=="reserved"
sample=dict(name="Ascend950DT",health="OK",processes=0,util=0,hbm_free_mb=60000)
data={"a":dict(report,devices={i:dict(sample,owned=True,processes=1) for i in range(4)},runtime_age=3),
      "b":dict(devices={i:sample for i in range(4)}),
      "c":dict(devices={i:dict(sample,processes=1) for i in range(4)})}
assert [x["host"] for x in daily.rank(data,4)]==["b","a"]
assert not daily.rank(data,4,70000)
assert not daily.rank(data,4,soc="Ascend910")
assert daily.rank(data,4,soc="ascend950dt")[0]["host"]=="b"
assert not daily.rank({"b":dict(data["b"],reserve_remaining=10)},4)
assert not daily.rank({"a":dict(data["a"],paused=True)},4)
assert not daily.rank({"a":dict(data["a"],can_control=False)},4)
assert not daily.rank({"a":dict(data["a"],snapshot=None)},4)
import tempfile
with tempfile.TemporaryDirectory() as tmp:
    f=Path(tmp)/"history.jsonl"
    daily.record(f,"a",entry,report)
    daily.record(f,"a",entry,report)
    assert len(f.read_text(encoding="utf8").splitlines())==1
    old=json.loads(f.read_text(encoding="utf8"))
    assert old["keepalive"].pop("policy")=="自动"
    old["keepalive"].pop("after_reboot")
    old["keepalive"].update(status="启动",autostart="开")
    f.write_text(json.dumps(old),encoding="utf8")
    assert "keepalive" not in daily.record(f,"a",entry,report)
    assert "keepalive" in daily.record(f,"a",entry,off)
    old=json.loads(f.read_text(encoding="utf8").splitlines()[-1])
    old["keepalive"]["policy"]="停止"
    f.write_text(json.dumps(old),encoding="utf8")
    assert "keepalive" not in daily.record(f,"a",entry,off)
    assert "access" in daily.record(f,"a",entry,dict(off,can_control=False))
print("Recommendation / controls / history OK")
