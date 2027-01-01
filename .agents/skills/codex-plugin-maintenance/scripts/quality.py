"""Local-only result sharing, size checks and comparable trend summaries."""
import hashlib, json, re, sys, time
from pathlib import Path
from core import ROOT, STATE, save

KINDS={"symbols":7*86400,"structure":7*86400,"hardware":86400,"environment":3600}
FIELDS={"symbols":{"revision","tool"},"structure":{"model","revision","input","precision","parallelism","tool"},
        "hardware":{"host","device","driver","topology","tool"},
        "environment":{"host","image","runtime","tool"}}
DATA={"symbols":{"symbols"},"structure":{"parameters","layers","shapes","weights","operators","kv_heads","heads","flops"},
      "hardware":{"device_count","memory_bytes","bandwidth","compute","model","topology"},
      "environment":{"versions","capabilities","available_tools"}}


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()


def cache_key(kind,scope):
    if kind not in KINDS or not isinstance(scope,dict) or not (FIELDS[kind]|{"project"})<=scope.keys():
        raise ValueError("missing scope or unsupported data kind")
    if any(not isinstance(v,str) or v.strip().lower() in ("","unknown","latest","none","?") for v in scope.values()):
        raise ValueError("use exact version, input and environment identifiers")
    return digest([1,kind,scope])


def valid_symbols(data):
    return (isinstance(data,dict) and isinstance(data.get("symbols"),list)
            and all(isinstance(row,list) and len(row)==3 and isinstance(row[0],str)
                    and row[0].isidentifier() and type(row[1])==type(row[2])==int
                    and 0<row[1]<=row[2] for row in data["symbols"]))


def share(kind,scope,data=None,state=STATE,now=None):
    """Scope is hashed. Only non-sensitive, stable summaries may be supplied."""
    key=cache_key(kind,scope)
    now=time.time() if now is None else now
    folder=state/"shared"/kind
    path=folder/(key+".json")
    if data is not None:
        if kind=="symbols" and not valid_symbols(data):
            raise ValueError("invalid symbol rows")
        if not isinstance(data,dict) or not data or not data.keys()<=DATA[kind]:
            raise ValueError("unexpected fields")
        encoded=json.dumps(data,allow_nan=False,ensure_ascii=False)
        if len(encoded.encode())>131072 or re.search(
                r'(?i)(password|api.key|secret|access.token|bearer |private.key|https?://|[a-z]:\\\\|/(?:users|home|mnt)/|\b(?:\d{1,3}\.){3}\d{1,3}\b)',encoded):
            raise ValueError("unsafe or oversized data")
        save(path,dict(created=now,value=data,check=digest([key,now,data])))
        return {"stored":True,"ttl_seconds":KINDS[kind]}
    try:
        obj=json.loads(path.read_text("utf8"))
        age=now-obj["created"]
        if kind=="symbols" and not valid_symbols(obj["value"]):
            return {"hit":False}
        if 0<=age<KINDS[kind] and obj["check"]==digest([key,obj["created"],obj["value"]]):
            return {"hit":True,"age_seconds":int(age),"value":obj["value"]}
    except (OSError,ValueError,KeyError,TypeError):
        pass
    return {"hit":False}


def log_index(stats,state=STATE):
    import uuid
    save(state/"index-usage"/(uuid.uuid4().hex+".json"),
         {k:stats[k] for k in ("files","eligible","hits","parsed","errors","cache_errors","elapsed_ms")})


def index_summary(state,now):
    totals={}
    for f in (state/"index-usage").glob("*.json"):
        try:
            if f.is_symlink() or not f.resolve().is_relative_to(state.resolve()):
                continue
            if now-f.stat().st_mtime>7*86400:
                f.unlink()
                continue
            data=json.loads(f.read_text("utf8"))
            for k in ("files","eligible","hits","parsed","errors","cache_errors","elapsed_ms"):
                totals[k]=totals.get(k,0)+data[k]
        except (OSError,ValueError,KeyError,TypeError):
            continue
    if totals.get("eligible"):
        totals["hit_pct"]=round(100*totals["hits"]/totals["eligible"],1)
    return totals


def prune(state,now):
    folders={state/"shared"/kind:ttl for kind,ttl in KINDS.items()}
    folders[state/"handoffs"]=7*86400
    for directory,ttl in folders.items():
        for f in directory.glob("*.json"):
            try:
                if (re.fullmatch("[a-f0-9]{64}",f.stem) and not f.is_symlink()
                        and f.resolve().is_relative_to(state.resolve()) and now-f.stat().st_mtime>ttl):
                    f.unlink(missing_ok=True)
            except OSError:
                continue


def audit(skills,previous):
    sizes={}
    seen={}
    duplicates=[]
    growth={}
    for name,path in sorted(skills.items()):
        text=path.read_text("utf8")
        size=len(text.encode())
        sizes[name]=size
        before=previous.get(name)
        if before and size>before:
            growth[name]={"bytes":size-before,"pct":round(100*(size-before)/before,1)}
        for i,line in enumerate(text.splitlines(),1):
            rule=re.sub(r"^[-*0-9. ]+","",line).strip()
            if len(rule)<42 or rule.startswith(("#","|","http","发现可复现问题或明确的通用纠正")):
                continue
            key=digest("".join(rule.split()))
            if key in seen:
                duplicates.append([seen[key],f"{name}:{i}"])
            else:
                seen[key]=f"{name}:{i}"
    return {"bytes":sizes,"growth":growth,"duplicate_lines":duplicates[:12]}


def skill_sizes(state=STATE,record=False):
    index=state/"skill-sizes.json"
    previous=json.loads(index.read_text("utf8")) if index.exists() else {}
    skills={ROOT.name:ROOT/"SKILL.md"}
    if len(ROOT.parents)>2 and (ROOT.parents[2]/"infra.json").is_file():
        names=json.loads((ROOT.parents[2]/"infra.json").read_text("utf8"))["skills"]
        skills={name:ROOT.parent/name/"SKILL.md" for name in names}
    report=audit(skills,previous)
    if record and previous!=report["bytes"]:
        save(index,report["bytes"])
    return report


def compare(rows):
    """Only compare like tool categories; small samples remain inconclusive."""
    def summary(batch,tag):
        batch=[r for r in batch if "sample."+tag in r["metrics"]]
        n=sum(r["metrics"].get("sample."+tag,0) for r in batch)
        repeats=sum(r["metrics"].get("repeat."+tag,0) for r in batch)
        return n,repeats
    if not rows:
        return {}
    result={}
    for key in rows[-1]["metrics"]:
        if not key.startswith("sample."):
            continue
        tag=key[7:]
        n,r=summary(rows[-1:],tag)
        old,rep=summary(rows[-8:-1],tag)
        if min(n,old)>=10:
            result[tag]={"before_calls":old,"calls":n,"repeat_delta_pp":round(100*(r/n-rep/old),2)}
    return result


def effects(rows,changes):
    """Compare complete sampling periods before and after a fix, excluding straddling periods."""
    out={}
    for sha,when in changes.items():
        before=[r for i,r in enumerate(rows) if i and r["started"]<when][-7:]
        after=[r for i,r in enumerate(rows) if i and rows[i-1]["started"]>=when][:7]
        def stats(batch):
            calls=sum(r["metrics"].get("comparable_calls",0) for r in batch)
            repeats=sum(r["metrics"].get("repeated",0) for r in batch)
            n=sum(r["events"].get("user_events",0) for r in batch)
            tokens=[r["metrics"]["observed_token_delta"] for r in batch
                    if r["metrics"].get("token_intervals") and "observed_token_delta" in r["metrics"]]
            elapsed=[r["seconds"] for r in batch if "seconds" in r]
            complete_tokens = bool(n and len(tokens)==len(batch))
            # Keep the elapsed window intact, but require samples in distinct rounds.
            sampled=sum(1 for r in batch if r["events"].get("user_events",0)>0
                        and r["metrics"].get("comparable_calls",0)>0)
            return {"rounds":len(batch),"sampled_rounds":sampled,"calls":calls,"requests":n,
                    "calls_per_request":round(calls/n,2) if n else None,
                    "tokens_per_request":round(sum(tokens)/n,2) if complete_tokens else None,
                    "seconds_per_round":round(sum(elapsed)/len(batch),2) if batch and len(elapsed)==len(batch) else None,
                    "observed_tokens":sum(tokens) if tokens else None,
                    "token_rounds":len(tokens),
                    "maintenance_seconds":round(sum(elapsed),2) if elapsed else None,
                    "repeat_pct":round(100*repeats/calls,2) if calls>=10 else None,
                    "possible_errors":sum(r["events"].get("possible_errors",0) for r in batch)}
        left,right=stats(before),stats(after)
        insufficient = any(x["repeat_pct"] is None or x["sampled_rounds"]<2 or x["requests"]<5
                           for x in (left,right))
        fields=("calls_per_request","tokens_per_request","seconds_per_round","repeat_pct")
        delta={} if insufficient else {key:round(right[key]-left[key],2) for key in fields
                                        if left[key] is not None and right[key] is not None}
        out[sha[:10]]={"before":left,"after":right,"insufficient":insufficient,
                       "delta":delta,"review":[key for key,value in delta.items() if value>0]}
    return out


def handoff(project,task,revision,note=None,state=STATE,now=None):
    """Link a small private project summary, never copy its contents to shared state."""
    root=Path(project).resolve(strict=True)
    if not root.is_dir() or not task.strip() or revision.strip().lower() in ("","latest","unknown"):
        raise ValueError("require project, task and exact revision")
    key=digest([str(root),task,revision])
    path=state/"handoffs"/(key+".json")
    now=time.time() if now is None else now
    try:
        old=json.loads(path.read_text("utf8")) if note is None else None
        rel=Path(old["note"] if old is not None else note)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError("relative private note required")
        src=(root/rel).resolve(strict=True)
        if not src.is_relative_to(root) or src.suffix!=".json" or src.stat().st_size>16384:
            raise ValueError("invalid handoff file")
        raw=src.read_bytes()
        signature=hashlib.sha256(raw).hexdigest()
        if note is None and (old["sha"]!=signature or not 0<=now-old["time"]<7*86400):
            return {"hit":False,"reason":"expired or changed"}
        doc=json.loads(raw.decode("utf-8-sig"))
        if (not isinstance(doc,dict) or set(doc)!={"verified","open","artifacts","revision","task"}
                or doc["revision"]!=revision or doc["task"]!=task):
            raise ValueError("task or revision mismatch")
        for field in ("verified","open","artifacts"):
            if not isinstance(doc[field],list) or len(doc[field])>10 or not all(
                    isinstance(s,str) and len(s)<=240 for s in doc[field]):
                raise ValueError("bounded lists of short strings required")
        artifacts={}
        for name in doc["artifacts"]:
            target=(root/name).resolve(strict=True)
            if Path(name).is_absolute() or not target.is_relative_to(root) or not target.is_file():
                raise ValueError("invalid artifact")
            stat=target.stat()
            artifacts[name]=[stat.st_size,stat.st_mtime_ns]
        if note is None:
            if old["artifacts"]!=digest(artifacts):
                return {"hit":False,"reason":"artifact changed"}
            return {"hit":True,"untrusted_local_summary":doc}
        save(path,dict(note=rel.as_posix(),time=now,sha=signature,artifacts=digest(artifacts)))
        return {"stored":True}
    except (OSError,KeyError,TypeError,ValueError):
        if note is not None:
            raise
        return {"hit":False,"reason":"missing or invalid"}


def recent_fixes(state,now):
    changes={}
    for f in (state/"fixes").glob("*/*.json"):
        try:
            obj=json.loads(f.read_text("utf8"))
            if 0<=now-obj["time"]<30*86400 and re.fullmatch("[0-9a-f]{40}",obj["commit"]):
                changes[obj["commit"]]=obj["time"]
        except (OSError,ValueError,KeyError,TypeError):
            continue
    return dict(sorted(changes.items(),key=lambda kv:kv[1])[-5:])


def daily(rows,state=STATE):
    now=time.time()
    prune(state,now)
    latest=recent_fixes(state,now)
    return {"index_7d":index_summary(state,now),"skills":skill_sizes(state,True),"comparable_tools":compare(rows),"fix_windows":effects(rows,latest)}


if __name__=="__main__":
    args=sys.argv[1:]
    if (len(args)==5 and args[0]=="handoff") or (len(args)==4 and args[0]=="resume"):
        result=handoff(*args[1:])
    elif args==["audit"]:
        result=skill_sizes()
    elif args==["baseline"]:
        result=skill_sizes(record=True)
    elif len(args)==3 and args[0] in ("put","get"):
        obj=json.loads(Path(args[2]).read_text("utf-8-sig"))
        result=share(args[1],obj["scope"],obj["data"] if args[0]=="put" else None)
    else:
        raise SystemExit("handoff PROJECT TASK REV NOTE | resume PROJECT TASK REV | audit | baseline | put/get structure|hardware|environment local.json")
    print(json.dumps(result,ensure_ascii=False))
