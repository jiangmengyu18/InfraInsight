"""Local-only result sharing, size checks and comparable trend summaries."""
import hashlib, json, re, sys, time
from pathlib import Path
from core import ROOT, STATE, save

KINDS={"structure":7*86400,"hardware":86400,"environment":3600}
FIELDS={"structure":{"model","revision","input","precision","parallelism","tool"},
        "hardware":{"host","device","driver","topology","tool"},
        "environment":{"host","image","runtime","tool"}}
DATA={"structure":{"parameters","layers","shapes","weights","operators","kv_heads","heads","flops"},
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


def share(kind,scope,data=None,state=STATE,now=None):
    """Scope is hashed. Only non-sensitive, stable summaries may be supplied."""
    key=cache_key(kind,scope)
    now=time.time() if now is None else now
    folder=state/"shared"/kind
    path=folder/(key+".json")
    if data is not None:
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
        if 0<=age<KINDS[kind] and obj["check"]==digest([key,obj["created"],obj["value"]]):
            return {"hit":True,"age_seconds":int(age),"value":obj["value"]}
    except (OSError,ValueError,KeyError,TypeError):
        pass
    return {"hit":False}


def prune(state,now):
    for kind,ttl in KINDS.items():
        for f in (state/"shared"/kind).glob("*.json"):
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
            return {"rounds":len(batch),"calls":calls,"requests":n,
                    "observed_tokens":sum(tokens) if tokens else None,
                    "token_rounds":len(tokens),
                    "maintenance_seconds":round(sum(elapsed),2) if elapsed else None,
                    "repeat_pct":round(100*repeats/calls,2) if calls>=10 else None,
                    "possible_errors":sum(r["events"].get("possible_errors",0) for r in batch)}
        left,right=stats(before),stats(after)
        out[sha[:10]]={"before":left,"after":right,
                       "insufficient":left["repeat_pct"] is None or right["repeat_pct"] is None}
    return out


def daily(rows,state=STATE):
    now=time.time()
    prune(state,now)
    changes={}
    for f in (state/"fixes").glob("*/*.json"):
        try:
            obj=json.loads(f.read_text("utf8"))
            if 0<=now-obj["time"]<30*86400 and re.fullmatch("[0-9a-f]{40}",obj["commit"]):
                changes[obj["commit"]]=obj["time"]
        except (OSError,ValueError,KeyError,TypeError):
            continue
    latest=dict(sorted(changes.items(),key=lambda kv:kv[1])[-5:])
    return {"skills":skill_sizes(state,True),"comparable_tools":compare(rows),"fix_windows":effects(rows,latest)}


if __name__=="__main__":
    args=sys.argv[1:]
    if args==["audit"]:
        result=skill_sizes()
    elif args==["baseline"]:
        result=skill_sizes(record=True)
    elif len(args)==3 and args[0] in ("put","get"):
        obj=json.loads(Path(args[2]).read_text("utf-8-sig"))
        result=share(args[1],obj["scope"],obj["data"] if args[0]=="put" else None)
    else:
        raise SystemExit("audit | baseline | put/get structure|hardware|environment local.json")
    print(json.dumps(result,ensure_ascii=False))
