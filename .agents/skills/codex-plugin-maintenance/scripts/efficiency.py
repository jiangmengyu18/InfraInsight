"""Local incremental counters only. Never persist prompts or tool arguments."""
import json
import sys
import time
from collections import Counter
from core import STATE, HOME, save
from delta import collect, descriptions


def start(exclude, home=HOME, state=STATE):
    if not exclude.strip():
        raise ValueError("management session id required")
    path=state/"running.json"
    if path.exists():
        return {"unfinished":json.loads(path.read_text("utf8"))}
    started=time.time()
    metrics=Counter()
    events=collect(home,state,exclude,metrics)
    record={"started":started,"events":events,"metrics":dict(metrics)}
    save(path,record)
    return {**record,"skill_metadata":descriptions(home,state)}


def finish(state=STATE):
    pending=state/"running.json"
    history=state/"trends.json"
    rows=json.loads(history.read_text("utf8")) if history.exists() else []
    row=json.loads(pending.read_text("utf8"))
    rows=[r for r in rows if r["started"]!=row["started"]]
    row["seconds"]=round(max(0,time.time()-row["started"]),2)
    m=row["metrics"]
    if m.get("comparable_calls"):
        row["repeat_pct"]=round(100*m.get("repeated",0)/m["comparable_calls"],2)
    prior=[r for r in rows[-7:] if "repeat_pct" in r]
    result={"current":row,"previous":rows[-1] if rows else None}
    if prior and "repeat_pct" in row:
        base=100*sum(r["metrics"].get("repeated",0) for r in prior)/sum(
            r["metrics"]["comparable_calls"] for r in prior)
        result["repeat_change_pp"]=round(row["repeat_pct"]-base,2)
    save(history,rows[-29:]+[row])
    pending.unlink()
    return result


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="start":
        result=start(sys.argv[2])
    elif sys.argv[1:]==["finish"]:
        result=finish()
    else:
        raise SystemExit("start SESSION_ID | finish")
    print(json.dumps(result,ensure_ascii=False))
