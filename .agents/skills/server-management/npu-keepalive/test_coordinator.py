from pathlib import Path
from tempfile import TemporaryDirectory
import os, monitor as w
import yaml, settings
from pathlib import Path
root = Path(__file__).resolve().parent
cfg = yaml.safe_load((root / "config.yaml").read_text())
w.configure(cfg, yaml.safe_load((root / "models" / (cfg["keepalive"]["model"]+".yaml")).read_text()))
src=Path(__file__).with_name("coordinator.py").read_text().split("import sys as _sys\ntry:\n    _request =")[0]
assert "_request = json.loads(_sys.argv" not in src
ns={"__name__":"isolated_coord"}
exec(compile(src,"coordinator.py","exec"),ns)
with TemporaryDirectory() as tmp:
    db=ns["NpuCoordinator"](Path(tmp).resolve())
    assert db.db_path.parent==Path(tmp).resolve()
    t="npu-keepalive-test"
    free=dict(status="ok",devices=list(range(8)),busy={})
    ports=dict(status="ok",ports=[])
    db.submit(dict(task_id=t,agent_id="npu-keepalive-monitor",devices=list(w.CARDS),preemptible=True,service_port=w.PORT,service_ports=[w.PORT],estimated_duration_seconds=3600))
    a=db.acquire(t,free,listening=ports)
    assert a["granted_now"],a["status"]
    fence=a["task"]["fence_token"]
    db.preflight(t,fence,free)
    db.activate(t,fence,pid=os.getpid())
    w.epoch=db.snapshot(None)["coordination_epoch"]
    def coord(action,**kw):
        assert kw["task_id"]==t
        if action=="status":
            return db.snapshot(None,task_id=t)
        assert action=="release"
        return db.release(t,kw["fence_token"],free,completion_confirmed=kw["completion_confirmed"],listening=ports)
    w.coord=coord
    w.probe=lambda i:(0,())
    ports["ports"]=[w.PORT]
    w.pending.finish(t,fence)
    assert db.snapshot(None)["tasks"][0]["state"]=="orphaned_busy"
    w.pending.due=1
    assert not w.pending.poll()
    ports["ports"]=[]
    w.pending.due=1
    assert w.pending.poll()
    assert db.snapshot(None)["tasks"][0]["state"]=="released"
    print("isolated coordinator: active -> orphaned_busy -> held while port busy -> released")
