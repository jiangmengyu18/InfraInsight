"""Only aggregate new tool events, never export conversation text."""
from core import HOME, STATE, save
import hashlib, sqlite3
from pathlib import Path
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

def archived(home):
    # The client also moves archived logs outside sessions/. Never change its database.
    for db in sorted(home.glob("state_*.sqlite"),key=lambda p:p.stat().st_mtime,reverse=True):
        try:
            conn=sqlite3.connect(db.resolve().as_uri()+"?mode=ro",uri=True,timeout=1)
            try:
                return {row[0] for row in conn.execute("select id from threads where archived=1")}
            finally:
                conn.close()
        except sqlite3.Error:
            continue
    return set()


def user_text(p):
    parts=p.get("content") or []
    if isinstance(parts,str):
        parts=[{"text":parts}]
    return "\n".join(s for part in parts if isinstance(part,dict)
        and (s:=str(part.get("text","")).strip())
        and not s.startswith(("# AGENTS.md instructions","<environment_context>","<permissions instructions>","<app-context>","<heartbeat>","<automation_id>")))


def error(p):
    return bool(re.search(r'"isError"\s*:\s*true|(?:Process exited with code |exit_code["\s:]+)-?[1-9]|^Error:',str(p.get("output",""))[:1500]))


def signals(text):
    rules={"correction":r"不对|有误|纠正|应该是|不是这个|说错|搞错|不需要|改成|不要再|不符合|wrong|incorrect",
           "confusion":r"为什么|怎么会|不明白|不理解|没懂|疑问|困惑|why\b",
           "failure":r"漏调|调用失败|没有调用|忘记使用|报错|超时|没生效|失败|无法|异常|error|failed",
           "efficiency":(
               r"重复|冗余|太慢|提效|耗时|浪费|反复"
               r"|(?:节省|消耗|花费|省|费|cost of|save)\s*tokens?(?![a-z_])"
               r"|(?<![a-z_])tokens?\s*(?:开销|消耗|成本|预算|用量|太多|usage|cost|budget)"
               r"|(?:减少|降低)\s*tokens?\s*(?:[?？。！!,，]|$)")}
    return [key for key,pattern in rules.items() if re.search(pattern,text,re.I)]


def metadata(stream):
    stream.seek(0)
    try:
        a=json.loads(stream.readline())
        p=a["payload"] if a.get("type")=="session_meta" else {}
        src=p.get("source")
        child=(isinstance(src,dict) and "subagent" in src or src=="subagent" or p.get("thread_source")=="subagent")
        return child,p.get("id") or p.get("session_id")
    except (ValueError,AttributeError,KeyError):
        return False,None


def is_archived(f,ids):
    return f.stem in ids or any(i in ids for i in re.findall(r"[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}",f.stem,re.I))


def baseline_manager(manager,home=HOME,state=STATE):
    path=state/"offsets.json"
    if not path.exists():
        return 0
    offsets=json.loads(path.read_text("utf8"))
    n=0
    for f in (home/"sessions").rglob("*.jsonl"):
        if not manager or f.name in offsets or f.is_symlink() or not f.resolve().is_relative_to((home/"sessions").resolve()):
            continue
        with f.open("rb") as stream:
            child,identity=metadata(stream)
        if not child and (identity==manager or (not identity and manager in f.stem)):
            offsets[f.name]=f.stat().st_size
            offsets.setdefault("_automated",{})[f.name]=True
            n+=1
    if n:
        offsets["_manager"]=manager
        save(path,offsets)
    return n


def request_key(file,begin):
    return hashlib.sha256(f"{file}:{begin}".encode()).hexdigest()


def collect(home=HOME,state=STATE,manager="",metrics=None,review=None,checkpoint=None):
    path=state/"offsets.json"
    counts=Counter()
    try:
        old=json.loads(path.read_text("utf8")) if path.exists() else None
        if path.exists() and (not isinstance(old,dict) or not isinstance(old.get("_automated",{}),dict)
                or any(type(v)!=int or v<0 for k,v in old.items() if k.endswith(".jsonl"))):
            raise ValueError("invalid offsets")
    except ValueError:
        import time
        path.rename(state/f"offsets.invalid-{time.time_ns()}.json")
        old=None
        counts["cursor_rebuilt"]=1
    current=dict(old or {})
    modes=dict(current.get("_automated",{}))
    blocked=archived(home)
    for f in sorted((home/"sessions").rglob("*.jsonl")):
        if f.is_symlink() or is_archived(f,blocked) or not f.resolve().is_relative_to((home/"sessions").resolve()):
            continue
        try:
            key=f.name
            size=f.stat().st_size
            pos=current.get(key,0)
            if pos==size and key in current:
                continue
            with f.open("rb") as first:
                child,identity=metadata(first)
            if identity in blocked:
                continue
            management=bool(manager and not child and (identity==manager or (not identity and manager in f.stem)))
            if old is None or size<pos or (management and key not in current and (old or {}).get("_manager")!=manager):
                current[key]=size
                modes[key]=management
                counts["truncated" if size<pos else "baseline"]+=1
                continue
            if pos==size:
                continue
            with f.open("rb") as stream:
                auto=modes.get(key,False)
                seen=set()
                failed=set()
                calls={}
                last_usage=None
                stream.seek(pos)
                turn=None
                while stream.tell()<size:
                    begin=stream.tell()
                    line=stream.readline(size-begin)
                    if not line.endswith(b"\n"):
                        break
                    current[key]=stream.tell()
                    try:
                        a=json.loads(line)
                        p=a.get("payload") or {}
                        kind=p.get("type")
                        if a.get("type")=="event_msg" and kind=="task_started":
                            trigger=str((p.get("turn_attribution") or {}).get("turn_trigger","")).lower()
                            auto=trigger.startswith(("automation","heartbeat")) or (auto and trigger in ("app_update_resume","resume_interrupted_task"))
                            modes[key]=auto
                            turn=None
                            last_usage=None
                            seen.clear()
                            calls.clear()
                            failed.clear()
                        if auto:
                            continue
                        if child:
                            if ((kind or "").endswith("_call_output") and error(p)) or kind in ("error","turn_aborted"):
                                counts["child_anomalies"]+=1
                            continue
                        if review is not None and a.get("type")=="response_item":
                            if kind=="message" and p.get("role")=="user" and user_text(p):
                                turn=dict(file=f.relative_to(home/"sessions").as_posix(),begin=begin,
                                          end=stream.tell(),tags=signals(user_text(p)))
                                review.append(turn)
                            if turn:
                                turn["end"]=stream.tell()
                                if (kind or "").endswith("_call_output") and error(p) and "tool_error" not in turn["tags"]:
                                    turn["tags"].append("tool_error")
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
                                    metrics["sample."+tag]+=1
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
                            if error(p):
                                counts["possible_errors"]+=1
                                if metrics is not None and p.get("call_id") in calls:
                                    failed.add(calls[p["call_id"]])
                        elif kind=="message" and p.get("role")=="user":
                            if not user_text(p):
                                continue
                            seen.clear()
                            failed.clear()
                            calls.clear()
                            counts["user_events"]+=1
                            content=user_text(p)
                            for tag in ("漏调","重复调用","调用失败","没有调用","忘记使用"):
                                if tag in content:
                                    counts["possible_feedback."+tag]+=1
                    except (ValueError,AttributeError,KeyError,TypeError):
                        counts["malformed"]+=1
        except OSError:
            counts["unreadable"]+=1
    if manager:
        current["_manager"]=manager
    if modes:
        current["_automated"]=modes
    if checkpoint is not None:
        checkpoint(current,dict(counts))
    elif old!=current:
        save(path,current)
    return dict(counts)


def capabilities(index,home=HOME):
    names={}
    descriptions={}
    for rel,entry in index.items():
        names.setdefault(entry["name"],[]).append(rel)
        if entry["description"]:
            descriptions.setdefault(entry["description"],set()).add(entry["name"])
    # Preserve each discovery path. Only compare directories for colliding names.
    same_name={}
    alias_groups=0
    for name,paths in names.items():
        if len(paths)<2:
            continue
        groups={}
        for rel in sorted(paths):
            try:
                # A file link alone can have a distinct agents/openai.yaml next to it.
                target=(home/rel).parent.resolve(strict=True)
            except (OSError,RuntimeError):
                target=rel
            groups.setdefault(target,[]).append(rel)
        alias_groups+=sum(len(group)>1 for group in groups.values())
        if len(groups)>1:
            same_name[name]=[group[0] for group in groups.values()]
    return {"entries":len(index),"by_name":names,
            "same_name":same_name,"alias_groups":alias_groups,
            "same_description":[sorted(v) for v in descriptions.values() if len(v)>1]}


def descriptions(home=HOME,state=STATE):
    path=state/"descriptions.json"
    old=json.loads(path.read_text("utf8")) if path.exists() else {}
    now={}
    index={}
    for base in (home/"skills",home/"plugins/cache"):
        for p in base.rglob("SKILL.md"):
            try:
                with p.open(encoding="utf-8-sig") as stream:
                    header=stream.read(16384).split("---",2)[1]
                name=re.search(r"(?m)^name:\s*['\"]?([A-Za-z0-9_.-]+)",header)
                desc=re.search(r"(?ms)^description:[ \t]*(.*?)(?=^\S|\Z)",header)
                if name:
                    norm=" ".join(desc[1].casefold().split()) if desc else ""
                    index[p.relative_to(home).as_posix()]={"name":name[1],
                        "description":hashlib.sha256(norm.encode()).hexdigest() if norm else ""}
                policy=p.parent/"agents/openai.yaml"
                source=header.encode()+(policy.read_bytes() if policy.exists() else b"")
                now[p.relative_to(home).as_posix()]=hashlib.sha256(source).hexdigest()
            except (OSError,IndexError,UnicodeError):
                now[p.relative_to(home).as_posix()]="unreadable"
    catalog=state/"capabilities.json"
    expected=capabilities(index,home)
    try:
        previous=json.loads(catalog.read_text("utf8"))
    except (OSError,ValueError):
        previous=None
    if previous!=expected:
        save(catalog,expected)
    if now!=old:
        save(path,now)
    return {"baseline":len(now)} if not old else sorted(k for k in old.keys()|now.keys() if now.get(k)!=old.get(k))

if __name__=="__main__" and sys.argv[1:]==["capabilities"]:
    descriptions()
    catalog=json.loads((STATE/"capabilities.json").read_text("utf8"))
    catalog.pop("by_name",None)
    print(json.dumps(catalog,ensure_ascii=False))
elif __name__=="__main__":
    print(json.dumps(dict(events=collect(manager=sys.argv[1] if len(sys.argv)>1 else ""),skill_metadata=descriptions()),ensure_ascii=False))
