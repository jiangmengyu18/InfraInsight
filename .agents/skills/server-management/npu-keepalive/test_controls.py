import io
import json
from pathlib import Path
from unittest.mock import patch, MagicMock
import tempfile
import time
import yaml
import control as c
import monitor as m
import settings

cfg=yaml.safe_load((m.ROOT/"config.yaml").read_text())
model=yaml.safe_load((m.ROOT/"models/glmimage2.yaml").read_text())
m.configure(cfg,model)
with tempfile.TemporaryDirectory() as folder,patch.object(c,"ROOT",Path(folder)):
    c.write("runtime.json",dict(phase="running",ts=time.time(),task="one"))
    c.change("drain")
    assert c.interrupted("one") and not c.interrupted("two")
    now=time.time()
    c.change("reserve",now+60)
    assert c.state(now)=="reserved" and c.state(now+61)=="auto"
    c.change("pause")
    assert c.state(now+100000)=="paused"
    try:
        c.change("reserve",now+60)
    except ValueError:
        pass
    else:
        raise AssertionError("pause overridden")
    c.change("resume")
    assert c.state(now)=="reserved" and c.state(now+61)=="auto"
    c.write("control.json",{})
    pause=c.change("pause")
    assert c.paused_revision(pause,pause["revision"])
    assert not c.paused_revision(pause,"old")
    assert not c.paused_revision(dict(pause,until=now+60),pause["revision"])
    c.change("resume")
    assert c.state()=="auto"
    with patch.object(m,"batch",return_value=([],((10,11,12),))), patch.object(
            m,"worker_tree",side_effect=[True,False,None]):
        assert m.competing_load(tuple(m.CARDS),"worker")=={11}
    # Exercise the real watch loop while the persisted pause outlives a report.
    import sys, types
    from contextlib import ExitStack
    clock = [0]
    updates = []
    c.change("pause")
    fake_lock = types.SimpleNamespace(LOCK_EX=1,LOCK_NB=2,flock=lambda *args:None)
    stop = types.SimpleNamespace(is_set=lambda: clock[0]>=50,
                                 wait=lambda delay: clock.__setitem__(0,clock[0]+delay))
    with ExitStack() as stack:
        stack.enter_context(patch.dict(sys.modules,fcntl=fake_lock))
        stack.enter_context(patch.object(m,"ROOT",Path(folder)))
        stack.enter_context(patch.object(m,"stop",stop))
        stack.enter_context(patch.object(m.time,"monotonic",side_effect=lambda:clock[0]))
        stack.enter_context(patch.object(m,"coord",return_value={"coordination_epoch":"test"}))
        stack.enter_context(patch.object(m,"publish",side_effect=lambda phase,**kw:updates.append((phase,clock[0]))))
        job=stack.enter_context(patch.object(m,"session"))
        m.watch()
        job.assert_not_called()
        assert updates==[("paused",i) for i in (0,15,30,45)],updates
    c.change("resume")
    event={}
    m.receive(io.BytesIO(b'KEEPALIVE {"completed":10,"last_ok":20}\n'),event)
    assert event["completed"]==10
    assert m.fault(event,0,30) is None and m.fault(event,0,330)
    assert m.fault({},0,1000) and m.retry_wait(0)==600
    assert [m.retry_wait(i) for i in range(1,6)]==[60,120,240,480,600]
    def fake(action,**kw):
        if action=="submit-acquire-preflight":
            return {"task":{"state":"starting","fence_token":7}}
        if action=="release":
            assert kw["fence_token"]==7
            return {"status":"released"}
        assert action=="activate"
    for code,kind in ((137,"exit"),(-9,"exit"),(143,"exit"),(0,"exit"),(75,"fault")):
        with patch.object(m.sp,"Popen") as run, patch.object(m,"coord",side_effect=fake):
            job=run.return_value
            job.stdout=[]
            job.poll.return_value=code
            job.wait.return_value=code
            assert m.session()==kind and not m.pending.task
    with patch.object(m.sp,"Popen") as run,patch.object(m,"coord",side_effect=fake),patch.object(c,"interrupted",return_value=True):
        job=run.return_value
        job.stdout=[]
        job.poll.return_value=None
        job.wait.return_value=0
        assert m.session()=="drain" and not m.pending.task
        job.stdin.close.assert_called_once()
    cfg["keepalive"]["fallback_models"]=["hyimage3"]
    with patch.object(settings,"identity",return_value=cfg["keepalive"]["machine_sha256"]),patch.object(settings,"preflight",side_effect=[ValueError(),None]):
        assert m.choose(cfg,0)[0]["keepalive"]["model"]=="hyimage3"
    cfg["keepalive"]["fallback_models"]=[]
    with patch.object(m,"capture",return_value="\n".join(f"| {i} | Ascend950DT | OK | 123 |\n| | | NA | 0 0 / 0 |\n| No running processes found in NPU {i} |" for i in m.CARDS)):
        assert m.batch()==([0]*len(m.CARDS),tuple(() for _ in m.CARDS))
    for n in (1,2,4,8):
        d=settings.devices(list(range(2*n)))
        cfg["device"]=d
        (Path(folder)/"models").mkdir(exist_ok=True)
        p=dict(model,variants={n:{"parallel_size":n,"config":f"/path/cp{n}.yaml"}})
        (Path(folder)/"models/glmimage2.yaml").write_text(yaml.safe_dump(p))
        assert settings.validate(cfg,cfg["keepalive"]["machine_sha256"],d,Path(folder))["parallel_size"]==n
print("drain / kill / pause / reservation / health / backoff / fallback / variants passed")
