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
with tempfile.TemporaryDirectory() as folder,patch.object(c,"ROOT",Path(folder)),patch.object(c,"boot_id",return_value="boot1"):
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
    rev=pause["revision"]
    assert not c.expire_pause("boot")
    assert not c.expire_pause("daily",rev,now=pause["updated"])
    try:
        c.expire_pause("daily","old",now=now+86400)
    except ValueError:
        pass
    else:
        raise AssertionError("stale revision")
    assert c.expire_pause("daily",rev,now=pause["updated"]+86400)
    assert c.state()=="auto" and not c.expire_pause("daily",rev)
    c.change("reserve",now+60)
    c.change("pause")
    with patch.object(c,"boot_id",return_value="boot2"):
        assert c.expire_pause("boot") and c.state(now)=="reserved"
    c.write("control.json",{})
    # UTC 16:00 is Beijing midnight. A newer pause must survive a delayed check.
    midnight=20000*86400-8*3600
    for stamp,expected in [(midnight-1,True),(midnight,False),(midnight+1,False)]:
        c.write("control.json",dict(paused=True,revision="test",paused_at=stamp,until=midnight+500))
        assert c.expire_pause("daily","test",now=midnight+30) is expected
        assert c.read("control.json")["until"]==midnight+500
    c.write("control.json",{})
    # Two sessions observe the same version. UID is used only for auditing.
    (c.ROOT/"config.yaml").write_text(yaml.safe_dump(cfg))
    def rejected(*args):
        try:
            c.apply(*args)
        except (PermissionError,ValueError):
            return
        raise AssertionError("stale or unauthorized control accepted")
    with patch.object(c,"login_uid",return_value=101) as actor, patch.object(c,"snapshot",return_value="ok"), \
         patch.object(settings,"identity",return_value=cfg["keepalive"]["machine_sha256"]):
        assert c.apply("pause","initial","ok")
        rev = c.read("control.json")["revision"]
        actor.return_value=102
        rejected("resume","initial","ok")
        rejected("resume",rev,"old")
        assert not c.apply("pause",rev,"ok")
        with patch.object(c.os,"access",return_value=False), patch.object(c,"recover") as recover:
            rejected("resume",rev,"ok")
            rejected("start",rev,"ok")
            recover.assert_not_called()
            assert c.read("control.json")["revision"]==rev
        assert c.apply("resume",rev,"ok")
        ctl=c.read("control.json")
        assert [item["uid"] for item in ctl["audit"]]==[101,102]
        assert not c.apply("resume",ctl["revision"],"ok")
        rejected("drain",ctl["revision"],"ok",None,"old")
        c.write("runtime.json",dict(phase="running",ts=time.time(),task="new"))
        assert c.apply("drain",ctl["revision"],"ok",None,"new")
        rev=c.read("control.json")["revision"]
        with patch.object(c.subprocess,"check_output",return_value="FragmentPath="+str(c.UNIT_PATH)+"\nDropInPaths=\nUnitFileState=enabled\nActiveState=inactive\nMainPID=0"), \
             patch.object(settings,"load",return_value=(cfg,{})),patch.object(settings,"preflight"), \
             patch.object(c.subprocess,"run") as start:
            start.side_effect=c.subprocess.CalledProcessError(1,"systemctl")
            try:
                c.apply("start",rev,"ok")
            except c.subprocess.CalledProcessError:
                assert c.read("control.json")["revision"]==rev
            else:
                raise AssertionError("systemd denial ignored")
            start.reset_mock(side_effect=True)
            assert c.apply("start",rev,"ok")
            rejected("start",rev,"ok")
            start.assert_called_once_with(["systemctl","--no-ask-password","start",c.UNIT],check=True,timeout=60)
        actor.return_value=None
        assert c.apply("pause",c.read("control.json")["revision"],"ok")
        old = c.read("control.json")
        assert old["audit"][-1]["uid"] is None
        c.write("control.json",dict(old,paused_at=1))
        assert c.apply("pause",old["revision"],"ok")
        assert not c.expire_pause("daily",c.read("control.json")["revision"])
    c.write("control.json",{})
    import ast, inspect
    calls={n.func.id for n in ast.walk(ast.parse(inspect.getsource(m.session)))
           if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)}
    assert not calls.intersection({"batch","observation","observe_idle","probe","competing_load"})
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
