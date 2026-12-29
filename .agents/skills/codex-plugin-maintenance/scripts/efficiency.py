"""Local incremental counters only. Never persist prompts or tool arguments."""
import json
import sys
import time
from collections import Counter
from core import STATE, HOME, save
from delta import collect, descriptions, user_text, archived, is_archived, baseline_manager, metadata, request_key
import re, os, subprocess
from core import ROOT
import improvement


def source_key(thread,home=HOME):
    """Find only the current manual request. Never advance maintenance cursors."""
    if not re.fullmatch(r"[\w-]+",thread):
        raise ValueError("missing thread identity")
    sessions=home/"sessions"
    files=sorted(sessions.rglob("*"+thread+"*.jsonl"),key=lambda f:f.stat().st_mtime_ns,reverse=True)
    for f in files:
        if f.is_symlink() or not f.resolve().is_relative_to(sessions.resolve()):
            continue
        with f.open("rb") as stream:
            child,identity=metadata(stream)
            if child or identity!=thread:
                continue
            stream.seek(max(0,f.stat().st_size-4*1024*1024))
            if stream.tell():
                stream.readline()
            key=None
            manual=False
            while True:
                begin=stream.tell()
                line=stream.readline()
                if not line:
                    break
                try:
                    a=json.loads(line)
                except ValueError:
                    continue
                p=a.get("payload") or {}
                if p.get("type")=="task_started":
                    trigger=(p.get("turn_attribution") or {}).get("turn_trigger","")
                    manual=trigger in ("composer","remote_ios","edit_user_message")
                    key=None
                elif p.get("type") in ("task_complete","turn_aborted"):
                    key=None
                    manual=False
                elif manual and a.get("type")=="response_item" and p.get("role")=="user" and p.get("type")=="message" and user_text(p):
                    key=request_key(f.relative_to(sessions).as_posix(),begin)
            return key
    return None


def issue_key(issue):
    if not re.fullmatch(r"[a-z][a-z0-9.-]{2,63}",issue):
        raise ValueError("use a short generic issue name")
    from quality import digest
    return digest(issue)


def recurrence(issue,state=STATE):
    key=issue_key(issue)
    commits=set()
    for f in (state/"fixes").glob("*/*.json"):
        try:
            r=json.loads(f.read_text("utf8"))
            if r.get("issue")==key and 0<=time.time()-r["time"]<=30*86400:
                commits.add(r["commit"])
        except (ValueError,OSError,TypeError,KeyError,AttributeError):
            continue
    return {"fixes":len(commits),"review_before_change":len(commits)>=2}


def record_fix(key,commit,state=STATE,root=ROOT,issue=None):
    """One receipt per fix, separate files allow concurrent windows."""
    if not re.fullmatch("[0-9a-f]{64}",key) or not re.fullmatch("[0-9a-f]{7,40}",commit):
        raise ValueError("require request key and commit")
    def git(*args):
        return subprocess.check_output(["git",*args],cwd=root,text=True,timeout=15).strip()
    sha=git("rev-parse","--verify",commit+"^{commit}")
    git("merge-base","--is-ancestor",sha,"HEAD")
    paths=git("diff-tree","--root","--no-commit-id","--name-only","-r",sha).splitlines()
    if not any(path.startswith(".agents/skills/") or path in {
            "infra.json","tools/feature_checks.py","tools/infra.py","tools/homepage.py",
            "tools/test_homepage.py","tools/setup_suite.py","tools/test_setup.py","tools/msmodeling.py"}
            for path in paths):
        raise ValueError("no managed skill change")
    receipt=state/"fixes"/key/(sha+".json")
    if not receipt.exists():
        save(receipt,{"commit":sha,"time":time.time(),"issue":issue_key(issue) if issue else None})
    return sha


def attach_fixes(row,item,state):
    path=state/"fixes"/request_key(item["file"],item["begin"])
    commits=[p.stem for p in sorted(path.glob("*.json")) if re.fullmatch("[a-f0-9]{40}",p.stem)]
    if commits:
        row["verified_commits"]=commits


def restore_checkpoint(state):
    path=state/"scan-pending.json"
    if not path.exists():
        return False
    batch=json.loads(path.read_text("utf8"))
    save(state/"review-index.json",batch["index"])
    save(state/"running.json",batch["record"])
    save(state/"offsets.json",batch["offsets"])
    path.unlink()
    return True


def start(manager, home=HOME, state=STATE):
    if not manager.strip():
        raise ValueError("management session id required")
    path=state/"running.json"
    recovered=restore_checkpoint(state)
    if path.exists():
        previous=json.loads(path.read_text("utf8"))
        if recovered or "optimization" not in previous:
            return {"recovered":True,**prepare(previous,home,state)}
        return {"unfinished":previous}
    started=time.time()
    metrics=Counter()
    review=[]
    def checkpoint(offsets,events):
        review.sort(key=lambda r:not bool(r["tags"]))
        record={"started":started,"events":events,"review_count":len(review),
                "flagged":sum(bool(r["tags"]) for r in review),"metrics":dict(metrics)}
        save(state/"scan-pending.json",dict(record=record,offsets=offsets,
                                             index=dict(started=started,items=review)))
    collect(home,state,manager,metrics,review,checkpoint)
    restore_checkpoint(state)
    record=json.loads(path.read_text("utf8"))
    return prepare(record,home,state)


def prepare(record,home,state):
    index=json.loads((state/"review-index.json").read_text("utf8"))
    if index["started"]!=record["started"]:
        raise ValueError("stale review index")
    tags=Counter(tag for item in index["items"] for tag in item["tags"])
    changed=descriptions(home,state)
    try:
        record["optimization"]=improvement.discover(record,tags,changed,state)
    except (KeyError,ValueError,TypeError,OSError) as exc:
        record["optimization_error"]=type(exc).__name__
        record["optimization"]={}
    save(state/"running.json",record)
    result={**record,"skill_metadata":changed}
    catalog=state/"capabilities.json"
    if catalog.exists():
        data=json.loads(catalog.read_text("utf8"))
        result["capabilities"]={"entries":data["entries"],"names":len(data["by_name"]),
                                "same_name":len(data["same_name"]),"alias_groups":data["alias_groups"],
                                "same_description":len(data["same_description"])}
    return result


def improve(refresh=False,home=HOME,state=STATE):
    if not (state/"running.json").is_file():
        raise ValueError("no active plugin inspection")
    return improvement.refresh(state,descriptions(home,state) if refresh else None)


def decide(keys,status,commit=None,issue=None,state=STATE,root=ROOT):
    record=improvement.read(state/"running.json",{})
    selected=keys.split(",")
    queue=record.get("optimization",{})
    if any(k not in queue for k in selected):
        raise ValueError("unknown review item")
    if status in ("fixed","reverted"):
        if not commit or not issue:
            raise ValueError("require verified commit and generic issue")
        from quality import digest
        key=digest(["daily",record["started"],issue_key(issue)])
        if any(queue[k]["status"] not in ("open","observe",status) or
               not queue[k].get("commit",commit).startswith(commit) for k in selected):
            raise ValueError("review item already closed")
        commit=record_fix(key,commit,state,root,issue)
    elif commit or issue:
        raise ValueError("unexpected commit or issue")
    return improvement.decide(state,selected,status,commit)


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
    result={"current":row,"previous":rows[-1] if rows else None,
            "optimization":improvement.summary(row)}
    if prior and "repeat_pct" in row:
        base=100*sum(r["metrics"].get("repeated",0) for r in prior)/sum(
            r["metrics"]["comparable_calls"] for r in prior)
        result["repeat_change_pp"]=round(row["repeat_pct"]-base,2)
    from quality import daily
    try:
        result["quality"]=daily(rows[-29:]+[row],state)
    except (ValueError,TypeError,KeyError,OSError) as exc:
        result["quality_error"]=type(exc).__name__
    save(history,rows[-29:]+[row])
    (state/"review-index.json").unlink(missing_ok=True)
    for receipt in (state/"fixes").glob("*/*.json"):
        if receipt.is_symlink() or not receipt.resolve().is_relative_to(state.resolve()):
            continue
        if receipt.stat().st_mtime<time.time()-30*86400:
            receipt.unlink(missing_ok=True)
            try:
                receipt.parent.rmdir()
            except OSError:
                pass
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
                attach_fixes(row,item,state)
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
    if sys.argv[1:]==["source"]:
        result={"key":source_key(os.environ.get("CODEX_THREAD_ID",""))}
    elif len(sys.argv)==3 and sys.argv[1]=="check-issue":
        result=recurrence(sys.argv[2])
    elif len(sys.argv) in (4,5) and sys.argv[1]=="record-fix":
        result={"commit":record_fix(sys.argv[2],sys.argv[3],issue=sys.argv[4] if len(sys.argv)==5 else None)}
    elif len(sys.argv)==3 and sys.argv[1]=="start":
        result=start(sys.argv[2])
    elif len(sys.argv)==3 and sys.argv[1]=="baseline-manager":
        result={"initialized":baseline_manager(sys.argv[2])}
    elif len(sys.argv)==3 and sys.argv[1]=="review":
        result=review_page(int(sys.argv[2]))
    elif len(sys.argv)==3 and sys.argv[1]=="context":
        result=review_page(context=int(sys.argv[2]))
    elif sys.argv[1:] in (["improve"],["improve","--refresh"]):
        result=improve("--refresh" in sys.argv)
    elif len(sys.argv)==3 and sys.argv[1]=="flag":
        result=improvement.flag(STATE,sys.argv[2])
    elif len(sys.argv) in (4,6) and sys.argv[1]=="decide":
        result=decide(*sys.argv[2:])
    elif sys.argv[1:]==["finish"]:
        result=finish()
    else:
        raise SystemExit("source | check-issue ISSUE | record-fix KEY SHA [ISSUE] | start SESSION_ID | review PAGE | context ID | improve [--refresh] | flag CATEGORY | decide IDS STATUS [COMMIT ISSUE] | finish")
    print(json.dumps(result,ensure_ascii=False))
