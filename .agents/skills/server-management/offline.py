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
key="test-id"
entry={"keepalive":dict(start_confirmed=True,enabled=True,machine_sha256=key,unit="npu-keepalive.service",monitor="/opt/npu-keepalive/monitor.py")}
report=dict(machine_sha256=key,config_identity_matches=True,keepalive=entry["keepalive"],auto_recovery=True,
            hashes=daily.hashes(),monitor="/opt/npu-keepalive/monitor.py")
base="FragmentPath=/etc/systemd/system/npu-keepalive.service\nUnitFileState=disabled\n"
report["service"]=base+"ActiveState=inactive\nMainPID=0"
def decide(e,r):
    return daily.decision(e,r,daily.hashes())
assert decide({},report)=="query-only"
assert decide(entry,dict(report,machine_sha256="other"))=="query-only"
assert decide(entry,report)=="start-after-preflight"
active=dict(report,service=base+"ActiveState=active\nSubState=running\nMainPID=123",runtime={"model":"test"})
for e,r,management,service in [
    ({},report,"未启用","未启动"),({},active,"未启用","运行中"),
    (entry,dict(active,machine_sha256="other"),"身份变化，仅查询","运行中"),
    (entry,dict(active,paused=True),"已暂停","运行中"),
    (entry,{},"身份未知，仅查询","未知"),
    (entry,report,"已启用","未启动"),(entry,active,"已启用","运行中")]:
    out=daily.compact("host",e,r)
    assert daily.keepalive_status(e,r)==(management,service)
    assert out["keepalive"]["monitor"]==service
    if management!="已启用":
        assert out["status"].startswith("query-only") and "model" not in out
def summary(r, e=entry):
    return daily.compact("host",e,r)["keepalive"]
assert summary(active,{})["note"] == "未接管"
assert summary(report)["stress"] == "未知"
assert summary(report,{"keepalive":dict(entry["keepalive"],enabled=False)})["policy"] == "停用"
for phase, label in [("idle","等待空闲"),("busy","业务避让"),("reserved","已预留"),("running","压测中")]:
    sample=dict(active,runtime_age=1,runtime={"phase":phase})
    assert summary(sample)==dict(policy="自动",monitor="运行中",stress=label)
assert summary(dict(sample,runtime_age=30))["stress"]=="未知"
assert summary(dict(sample,paused=True))["warning"]
assert summary(dict(sample,paused=True,runtime={"phase":"paused"}))==dict(policy="暂停",monitor="运行中",stress="已暂停")
assert decide(entry,dict(report,auto_recovery=False))=="query-only"
assert decide(entry,dict(report,hashes={}))=="check-version"
assert decide(entry,dict(report,service=base+"ActiveState=active\nSubState=running\nMainPID=123"))=="running"
for changes in (dict(enabled=False),dict(paused=True)):
    assert decide({"keepalive":dict(entry["keepalive"],**changes)},report)=="query-only"
print("First use, declined, paused, active, disabled+inactive, and identity checks OK")
for cmd in [["test_policy.py"],["test_limits.py"],["test_lifecycle.py"],["test_controls.py"],["test_watch.py"],["test_coordinator.py"],["worker.py","cases","prompts"]]:
    run=subprocess.run([sys.executable,"-B",*cmd],cwd=kit,capture_output=True,text=True)
    if run.returncode:
        raise RuntimeError(run.stdout+run.stderr)
    print("Passed",cmd[0])
for name in ("monitor.py","worker.py","coordinator.py","settings.py","control.py","util.py"):
    print(name,hashlib.sha256((kit/name).read_bytes()).hexdigest())
assert decide(entry,dict(report,paused=True))=="query-only"
assert decide(entry,dict(report,reserve_remaining=1))=="reserved"
sample=dict(health="OK",processes=0,util=0,hbm_free_mb=60000)
data={"a":dict(devices={i:dict(sample,owned=True,processes=1) for i in range(4)},runtime_age=3),
      "b":dict(devices={i:sample for i in range(4)}),
      "c":dict(devices={i:dict(sample,processes=1) for i in range(4)})}
assert [x["host"] for x in daily.rank(data,4)]==["b","a"]
assert not daily.rank(data,4,70000)
import tempfile
with tempfile.TemporaryDirectory() as tmp:
    f=Path(tmp)/"history.jsonl"
    daily.record(f,"a",entry,report)
    daily.record(f,"a",entry,report)
    assert len(f.read_text(encoding="utf8").splitlines())==1
print("Recommendation / controls / history OK")
