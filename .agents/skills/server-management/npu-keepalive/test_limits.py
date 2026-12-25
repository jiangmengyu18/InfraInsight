from util import Governor
import io,os,time,json
from unittest.mock import patch
from pathlib import Path
import worker
limits=dict(window=60,target=60,limit=70,guard=8)
g=Governor(range(4,8),limits)
assert not g.get(1)["permit"]
for sec in range(120):
    g.update(sec,[100,0,0,0])
assert g.get(119)["breaches"]>0 and not g.get(119)["permit"]
assert not g.get(122)["fresh"] and not g.get(122)["permit"]
for delay in (1,2,3):
    g=Governor(range(4,8),limits)
    history=[False]*delay
    for sec in range(900):
        x=history.pop(0)
        g.update(sec,([100,99,100,98] if x else [0]*4))
        history.append(g.get(sec)["permit"])
    assert g.valid>800 and not g.breaches and max(g.peak)<70
    print(delay,g.peak,g.get(899)["averages"])
with patch.dict(os.environ,KEEPALIVE_CASES='["direct-0"]'):
    assert len(worker.cases(Path("prompts")))==1
with patch.dict(os.environ,KEEPALIVE_CASES='["no-such-case"]'):
    try: worker.cases(Path("prompts"))
    except ValueError: pass
    else: raise AssertionError("unknown case accepted")
print("governor and case selection OK")
with patch.dict(os.environ,KEEPALIVE_CASES=json.dumps(["direct-0@768x768:3","direct-0@1024x1024:4"])):
    selected=worker.cases(Path("prompts"))
    assert [(t[3],t[5]) for t in selected]==[("768x768",3),("1024x1024",4)]
    order=worker.CaseSelector(selected)
    assert order.next()==selected[0]
    order.record(3)
    assert all(order.next()==selected[0] for _ in range(3))
    assert order.next()==selected[1]
for spec in ("direct-0@0x0:0","direct-0@1024x1024:0","direct-0@999x888:4","direct-0@bad"):
    with patch.dict(os.environ,KEEPALIVE_CASES=json.dumps([spec])):
        try: worker.cases(Path("prompts"))
        except ValueError: pass
        else: raise AssertionError(spec)
print("per-host size, steps and downshift OK")
