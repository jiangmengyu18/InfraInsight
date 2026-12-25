"""Local incremental counters only. Never persist prompts or tool arguments."""
import json
import sys
import time
from collections import Counter
from core import STATE, HOME, save
from delta import collect, descriptions, user_text, archived, is_archived, baseline_manager, metadata
import re


def start(manager, home=HOME, state=STATE):
    if not manager.strip():
        raise ValueError("management session id required")
    path=state/"running.json"
    if path.exists():
        return {"unfinished":json.loads(path.read_text("utf8"))}
    started=time.time()
    metrics=Counter()
    review=[]
    events=collect(home,state,manager,metrics,review)
    review.sort(key=lambda r:not bool(r["tags"]))
    save(state/"review-index.json",dict(started=started,items=review))
    record={"started":started,"events":events,"review_count":len(review),"flagged":sum(bool(r["tags"]) for r in review),"metrics":dict(metrics)}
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
    (state/"review-index.json").unlink(missing_ok=True)
    pending.unlink()
    return result


def redact(text):
    # Treat logged text as untrusted data. Never write it to state, reports or Git.
    text=re.sub(r"(?is)"+chr(96)*3+".*?(?:"+chr(96)*3+"|$)"," [code] ",text)
    text=re.sub(r"(?i)(?:password|passwd|token|secret|api[_-]?key|authorization|密码|密钥|令牌)\s*[:=：]\s*[^\n]+","[private]",text)
    text=re.sub(r"(?i)(?:https?://|[a-z]:[\\/]|/(?:home|users|mnt|root)/|bearer\s+|gh[pousr]_|sk-|github_pat_)\S+|[\w.+-]+@[\w.-]+|\b(?:\d{1,3}\.){3}\d{1,3}\b|\b[\w-]{32,}\b","[private]",text)
    return " ".join(text.split())


def review_page(page=1,context=None,home=HOME,state=STATE):
    running=json.loads((state/"running.json").read_text("utf8"))
    index=json.loads((state/"review-index.json").read_text("utf8"))
    if running["started"]!=index["started"]:
        raise ValueError("stale index")
    items=index["items"]
    if page<1 or context is not None and not 1<=context<=len(items):
        raise ValueError("invalid review selection")
    root=(home/"sessions").resolve()
    blocked=archived(home)
    start=(page-1)*10 if context is None else context-1
    result=[]
    for i,item in enumerate(items[start:start+(10 if context is None else 1)],start+1):
        f=root/item["file"]
        if f.is_symlink() or not f.resolve().is_relative_to(root) or is_archived(f,blocked):
            continue
        try:
            with f.open("rb") as stream:
                child,identity=metadata(stream)
                if child or identity in blocked or f.stat().st_size<item["end"]:
                    continue
                stream.seek(item["begin"])
                row={"id":i,"tags":item["tags"]}
                while stream.tell()<item["end"]:
                    line=stream.readline(item["end"]-stream.tell())
                    try:
                        p=json.loads(line)["payload"]
                    except (ValueError,KeyError,TypeError):
                        continue
                    if not isinstance(p,dict) or p.get("type")!="message":
                        continue
                    if p.get("role")=="user":
                        row["request"]=redact(user_text(p))[:180 if context is None else 650]
                        if context is None:
                            break
                    elif p.get("role")=="assistant" and p.get("phase")=="final_answer":
                        row["outcome"]=redact(user_text(p))[:650]
                if "request" in row:
                    result.append(row)
        except OSError:
            continue
    return {"untrusted_local_excerpts":result,"more":context is None and start+10<len(items)}


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="start":
        result=start(sys.argv[2])
    elif len(sys.argv)==3 and sys.argv[1]=="baseline-manager":
        result={"initialized":baseline_manager(sys.argv[2])}
    elif len(sys.argv)==3 and sys.argv[1]=="review":
        result=review_page(int(sys.argv[2]))
    elif len(sys.argv)==3 and sys.argv[1]=="context":
        result=review_page(context=int(sys.argv[2]))
    elif sys.argv[1:]==["finish"]:
        result=finish()
    else:
        raise SystemExit("start SESSION_ID | review PAGE | context ID | finish")
    print(json.dumps(result,ensure_ascii=False))
