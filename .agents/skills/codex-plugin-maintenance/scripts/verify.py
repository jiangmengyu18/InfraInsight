from core import *
import sys

def catalog(key,c):
    name,market=key.split("@")
    item=c.get("marketplaces",{}).get(market,{})
    if item.get("source_type")!="local" or market not in ("openai-bundled","openai-primary-runtime"):
        return None
    root=Path(item["source"].removeprefix("\\\\?\\") if os.name=="nt" else item["source"])
    if not root.is_absolute() or not root.resolve().is_relative_to(HOME if market=="openai-bundled" else Path.home()/".cache/codex-runtimes"):
        return None
    p=root/"plugins"/name/".codex-plugin/plugin.json"
    if p.exists():
        obj=json.loads(p.read_text("utf-8-sig"))
        if obj.get("name")==name and re.fullmatch(r"\d+(\.\d+)+",obj.get("version","")):
            return obj["version"]

def verify(record=False):
    c=config()
    info=scan()
    verified={}
    gaps=[]
    for key,row in info["plugins"].items():
        if row["policy"]=="cannbot":
            name=key.split("@")[0]
            try:
                v,=row["cache"]
                base=HOME/"plugins/cache/personal"/name/v
                meta=json.loads((base/".codex-plugin/plugin.json").read_text("utf-8-sig"))
                root=STATE/"cannbot-source"
                base_dir=root/"sets"/name
                if name in ("ops-perf-optimize","model-infer-optimize","torch-compile"):
                    base_dir=root/"preview"
                src=base_dir/".codex/cannbot-plugin.json"
                reg=json.loads(src.read_text("utf-8-sig"))
                entry=next(x for x in reg["plugins"] if x["plugin"]==name)
                files=[base/"skills"/Path(k.replace(chr(92),"/")).name/"SKILL.md" for k in entry["skills"]]
                if not row["enabled"] or meta["repository"] not in ("https://gitcode.com/cann/cannbot","https://gitcode.com/cann/cannbot-skills"):
                    raise ValueError("registration")
                if not files and not (entry["agents"] and all((base_dir/Path(a.replace(chr(92),"/"))).is_file() for a in entry["agents"])):
                    raise ValueError("missing agents")
                for f in files:
                    header=f.read_text("utf-8-sig").split("---",2)[1]
                    if not re.search(r"(?m)^description:",header) or not re.search(r"(?m)^name:",header):
                        raise ValueError("skill header")
                verified[key]={"version":v,"test":"config+registry+headers" if files else "config+registry+agents","skills":len(files)}
            except (OSError,KeyError,ValueError,IndexError,StopIteration,TypeError):
                gaps.append(key)
            continue
        if row["policy"]!="enabled":
            continue
        v=catalog(key,c)
        if row["enabled"] and v and v in row["cache"]:
            verified[key]={"version":v,"test":"config+catalog+cache"}
        else:
            gaps.append(key)
    for k,b in info["mcp"].items():
        if not b:
            gaps.append(k)
    for k in M["mindie"]["skills"]:
        if k not in info["local_skills"]:
            gaps.append(k)
    try:
        verified["mindie-agent"]={"version":smoke(),"test":"cli+active-slot"}
    except Exception as e:
        gaps.append("mindie-agent:"+type(e).__name__)
    lock=ROOT/"versions.lock.json"
    last=json.loads(lock.read_text("utf8"))["verified"]
    changes={k:[last.get(k,{}).get("version"),v["version"]] for k,v in verified.items() if v!=last.get(k)}
    if record and changes:
        save(lock,dict(schema=1,verified={**last,**verified}))
    return dict(changes=changes,verified=verified,gaps=gaps)

if __name__=="__main__":
    r=verify("--record" in sys.argv)
    print(json.dumps(r))
    sys.exit(bool(r["gaps"]))
