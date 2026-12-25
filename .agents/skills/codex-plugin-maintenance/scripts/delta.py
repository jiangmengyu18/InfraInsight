"""Only aggregate new tool events, never export conversation text."""
from core import HOME, STATE, save
import hashlib
from collections import Counter
import json, re, sys

def category(name, payload):
    """Label explicit tool references only. Never persist wrapper code."""
    labels=("mindie","cannbot","browser","computer_use","node_repl","codex_app",
            "image_gen","web","exec_command","write_stdin","apply_patch")
    if name in {"exec","functions.exec","functions__exec","functions.exec_js"}:
        code=payload.get("input") or payload.get("arguments")
        if not isinstance(code,str):
            return "wrapper"
        tools=re.findall(r"\btools\.([a-zA-Z_0-9]+)\s*\(",code[:32768])
        tags={next((k for k in labels if k in t.lower()),"other") for t in tools}
        if len(tags)>1:
            return "mixed_wrapper"
        return "wrapper_"+tags.pop() if tags else "wrapper"
    key=str(payload.get("namespace","")).lower()+"."+name
    return next((k for k in labels if k in key),"other")

def collect(home=HOME, state=STATE, exclude="", metrics=None):
    path=state/"offsets.json"
    old=json.loads(path.read_text("utf8")) if path.exists() else None
    current=dict(old or {})
    counts=Counter()
    for f in (home/"sessions").rglob("*.jsonl"):
        if exclude and exclude in f.name:
            continue
        try:
            key=f.name
            size=f.stat().st_size
            pos=current.get(key,0)
            if old is None or size<pos:
                current[key]=size
                counts["baseline" if old is None else "truncated"]+=1
                continue
            if pos==size:
                continue
            with f.open("rb") as stream:
                seen=set()
                failed=set()
                calls={}
                last_usage=None
                stream.seek(pos)
                while stream.tell()<size:
                    line=stream.readline(size-stream.tell())
                    if not line.endswith(b"\n"):
                        break
                    current[key]=stream.tell()
                    try:
                        a=json.loads(line)
                        if metrics is not None and a.get("type")=="event_msg":
                            e=a.get("payload",{})
                            if e.get("type")=="token_count":
                                info=e.get("info") or {}
                                total=(info.get("total_token_usage") or {}).get("total_tokens")
                                if isinstance(total,int) and last_usage is not None and total>last_usage:
                                    metrics["observed_token_delta"]+=total-last_usage
                                    metrics["token_intervals"]+=1
                                last_usage=total if isinstance(total,int) else None
                        if a.get("type")!="response_item":
                            continue
                        p=a["payload"]
                        kind=p.get("type","")
                        if kind in ("function_call","custom_tool_call","mcp_tool_call"):
                            name=str(p.get("name","")).lower()
                            tag=category(name,p)
                            counts["calls."+tag]+=1
                            if metrics is not None:
                                metrics["calls"]+=1
                                args=p.get("arguments",p.get("input"))
                                if name and args is not None:
                                    sig=hashlib.sha256(json.dumps([name,args],sort_keys=True).encode()).digest()
                                    metrics["comparable_calls"]+=1
                                    if sig in seen:
                                        metrics["repeat."+tag]+=1
                                        metrics["repeated"]+=1
                                        if sig in failed:
                                            metrics["possible_retries"]+=1
                                    seen.add(sig)
                                    failed.discard(sig)
                                    if p.get("call_id"):
                                        calls[p["call_id"]]=sig
                        elif kind.endswith("_call_output"):
                            counts["outputs"]+=1
                            if re.search(r'"isError"\s*:\s*true|Process exited with code [1-9]|^Error:',str(p.get("output",""))[:1500]):
                                counts["possible_errors"]+=1
                                if metrics is not None and p.get("call_id") in calls:
                                    failed.add(calls[p["call_id"]])
                        elif kind=="message" and p.get("role")=="user":
                            seen.clear()
                            failed.clear()
                            calls.clear()
                            counts["user_events"]+=1
                            content=str(p.get("content",""))[:2000]
                            for tag in ("漏调","重复调用","调用失败","没有调用","忘记使用"):
                                if tag in content:
                                    counts["possible_feedback."+tag]+=1
                    except (ValueError,AttributeError,KeyError,TypeError):
                        counts["malformed"]+=1
        except OSError:
            counts["unreadable"]+=1
    if old!=current:
        save(path,current)
    return dict(counts)

def descriptions(home=HOME,state=STATE):
    path=state/"descriptions.json"
    old=json.loads(path.read_text("utf8")) if path.exists() else {}
    now={}
    for base in (home/"skills",home/"plugins/cache"):
        for p in base.rglob("SKILL.md"):
            try:
                header=p.read_text("utf-8-sig").split("---",2)[1]
                policy=p.parent/"agents/openai.yaml"
                source=header.encode()+(policy.read_bytes() if policy.exists() else b"")
                now[p.relative_to(home).as_posix()]=hashlib.sha256(source).hexdigest()
            except (OSError,IndexError,UnicodeError):
                now[p.relative_to(home).as_posix()]="unreadable"
    if now!=old:
        save(path,now)
    return {"baseline":len(now)} if not old else sorted(k for k in old.keys()|now.keys() if now.get(k)!=old.get(k))

if __name__=="__main__":
    print(json.dumps(dict(events=collect(exclude=sys.argv[1] if len(sys.argv)>1 else ""),skill_metadata=descriptions()),ensure_ascii=False))
