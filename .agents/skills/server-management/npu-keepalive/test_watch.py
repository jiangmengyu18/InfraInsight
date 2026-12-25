import monitor as w, os
from unittest.mock import Mock
import yaml, settings
from pathlib import Path
root = Path(__file__).resolve().parent
cfg = yaml.safe_load((root / "config.yaml").read_text())
w.configure(cfg, yaml.safe_load((root / "models" / (cfg["keepalive"]["model"]+".yaml")).read_text()))
w.epoch="test"
row=dict(task_id="own",fence_token=1,agent_id="npu-keepalive-monitor",state="orphaned_busy",granted_devices=list(w.CARDS),granted_service_port=w.PORT,pid=os.getpid())
snap=dict(tasks=[row],coordination_epoch=w.epoch)
for case in ("busy","changed","released","ok","timeout","epoch","port"):
    r=w.PendingRelease()
    status=dict(snap,tasks=[dict(row)])
    if case=="changed": status["tasks"][0]["fence_token"]=2
    if case=="epoch": status["coordination_epoch"]="other"
    if case=="port": status["tasks"][0]["granted_service_port"]=999
    if case=="released": status["tasks"][0]["state"]="released"
    w.coord=Mock(side_effect=[TimeoutError() if case=="timeout" else {"status":"orphaned_busy"},status,{"status":"released"}])
    w.probe=lambda i:(0,(123,) if case=="busy" else ())
    r.finish("own",1)
    assert not r.poll() and w.coord.call_count==1
    r.due=1
    assert r.poll()==(case in ("ok","timeout","released"))
    assert w.coord.call_count==(3 if case in ("ok","timeout") else 2)
    print(case,"passed")

from unittest.mock import patch
with patch.object(w,"publish"), patch.object(w.control,"state",return_value="auto"), patch.object(w.sp,"Popen") as run:
    job=run.return_value
    job.stdout=[]
    job.poll.return_value=0
    def fake(action,**kw):
        if action=="submit-acquire-preflight":
            assert kw["devices"]==list(w.CARDS)
            return {"task":{"state":"starting","fence_token":7}}
        if action=="activate": return {}
        assert action=="release" and kw["fence_token"]==7
        job.wait.assert_called_once()
        return {"status":"released"}
    w.coord=fake
    w.session()
    assert "ASCEND_RT_VISIBLE_DEVICES="+",".join(map(str,w.CARDS)) in run.call_args.args[0]
    assert w.pending.task is None
    print("session lifecycle passed")
