from pathlib import Path
import copy
import yaml
from unittest.mock import patch
import settings as s
import monitor as w

root = Path(__file__).resolve().parent
cfg = yaml.safe_load((root/"config.yaml").read_text())
fp = cfg["keepalive"]["machine_sha256"]
inv = s.devices(list(range(8)))
for size in [4, 8, 16, 32]:
    assert s.devices(list(reversed(range(size))))["device_ids"] == list(range(size//2, size))
assert s.devices([7, 3, 9, 0, 5])["device_ids"] == [7, 9]
for ids in ([], [1], [1,1], [-1,2]):
    try:
        s.devices(ids)
    except ValueError:
        continue
    raise AssertionError("bad inventory")
for field,value,expected in (("start_confirmed",False,"pending"),("enabled",False,"inspect"),("machine_sha256","different","pending")):
    c = copy.deepcopy(cfg)
    c["keepalive"][field]=value
    assert s.mode(c,fp)==expected
    try:
        s.validate(c,fp,inv,root)
    except PermissionError:
        continue
    raise AssertionError("unauthorized")
assert s.mode({},fp)=="pending"
for name in ("glmimage2","hyimage3"):
    c=copy.deepcopy(cfg)
    c["keepalive"]["model"]=name
    model=s.validate(c,fp,inv,root)
    assert model["parallel_size"]==4
    w.configure(c, model)
    assert w.CARDS==(4,5,6,7)
    assert bool(model["options"].get("system_prompt")) == (name=="hyimage3")
for size in (4,16,32):
    c=copy.deepcopy(cfg)
    detected=s.devices(list(range(size)))
    for machine in (False,True):
        if machine:
            c["device"]=detected
        try:
            s.validate(c,fp,detected,root)
        except ValueError:
            continue
        raise AssertionError("drift or unsupported parallelism")
with patch.object(w,"capture",return_value="Process id: 100") as q:
    with patch.object(w,"coord",return_value={"tasks":[]}):
        assert not w.observation()[0] and q.call_count==4
with patch.object(w,"probe",return_value=(0,())):
    with patch.object(w,"coord",return_value={"tasks":[{"state":"active","granted_devices":[4]}]}):
        assert not w.observation()[0]
    with patch.object(w,"coord",return_value={"tasks":[]}):
        assert w.observation()[0]
window=w.ZeroWindow()
for now in range(0,601,10):
    elapsed=window.elapsed(True,(),now)
assert elapsed==600
assert window.elapsed(False,(1,),610)==0
assert window.elapsed(True,(),620)==0
print("policy, ownership, model profiles, occupancy, idle timer passed")

idle=dict(phase="idle",elapsed=30,threshold=600,failures=0)
assert s.guard_event(idle)==s.guard_event(dict(idle,elapsed=50))
assert s.guard_event(idle)!=s.guard_event(dict(idle,elapsed=560))
assert s.guard_event(idle)!=s.guard_event(dict(idle,failures=3))
assert s.guard_event(dict(phase="running",metrics={"completed":1}))==("running",True)
with patch.object(s,"guard_source",return_value={"id":"test","model":"/test","manifest":"index"}), patch.object(s,"inspect_target",return_value=(1,False)), patch.object(s,"attach_model") as attach:
    try:
        s.ensure_model(root)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("missing mount")
    attach.assert_not_called()
print("binding event filter and read-only validation OK")
