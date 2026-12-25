"""Exercise the real monitor state machine without hardware, waits or external processes."""
from contextlib import ExitStack
from pathlib import Path
import sys, tempfile, types
from unittest.mock import patch
import monitor as m
import settings,yaml
from verify_window import check

class Clock:
    def __init__(self):
        self.t=0
    def is_set(self):
        return self.t>2600
    def wait(self,delay):
        self.t+=delay

root=Path(__file__).resolve().parent
cfg=yaml.safe_load((root/"config.yaml").read_text())
model=yaml.safe_load((root/"models/glmimage2.yaml").read_text())
m.configure(cfg,model)
clock=Clock()
starts=[]
def start():
    starts.append(clock.t)
    if len(starts)==1:
        return "exit"
    if len(starts)==2:
        return "drain"
    clock.t=2700
    return "exit"
def observe():
    busy=640<=clock.t<830
    return not busy, ((77,),) if busy else ((),)
with tempfile.TemporaryDirectory() as d,ExitStack() as stack:
    import shutil
    shutil.copytree(root/"models",Path(d)/"models")
    fake=types.SimpleNamespace(LOCK_EX=1,LOCK_NB=2,flock=lambda *args:None)
    stack.enter_context(patch.dict(sys.modules,fcntl=fake))
    for obj,name,kw in [
        (m,"ROOT",dict(new=Path(d))),(m,"stop",dict(new=clock)),
        (m.time,"monotonic",dict(side_effect=lambda:clock.t)),
        (m,"coord",dict(return_value={"coordination_epoch":"test"})),
        (m,"snapshot_key",dict(return_value=(1,))),
        (m.control,"ROOT",dict(new=Path(d))),
        (m,"choose",dict(return_value=(cfg,model))),
        (settings,"load",dict(return_value=(cfg,model))),
        (settings,"identity",dict(return_value=cfg["keepalive"]["machine_sha256"])),
        (settings,"discover",dict(return_value=cfg["device"])),
        (m,"observe_idle",dict(side_effect=observe)),(m,"observation",dict(side_effect=observe)),
        (m,"session",dict(side_effect=start))]:
        stack.enter_context(patch.object(obj,name,**kw))
    m.watch()
    assert len(starts)==3 and starts[0]==600 and starts[1]>=1430 and starts[2]-starts[1]==600,starts
print("idle, exit, business occupancy, released, drain and readmission",starts)
for value in (60,70):
    assert check([f"{i} {value}" for _ in range(62) for i in [4,5]], [4,5],70,60,3)==(value<70)
