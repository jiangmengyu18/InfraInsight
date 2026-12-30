"""Local maintenance primitives. Python 3.11+, standard library only."""
import json, os, re, shutil, subprocess, tempfile, tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(os.getenv("CODEX_HOME") or Path.home()/".codex").expanduser().resolve()
STATE = HOME/"maintenance-state"
M = json.loads((ROOT/"manifest.json").read_text("utf8"))

def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    os.replace(f.name, path)

def save(path, obj):
    write(path, (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True)+"\n").encode())

def run(*args, timeout=60):
    exe = shutil.which(args[0])
    if not exe or Path(exe).resolve().parent == Path.cwd().resolve():
        raise RuntimeError("missing or untrusted executable: "+args[0])
    p = subprocess.run([exe,*args[1:]], capture_output=True, timeout=timeout,
                       stdin=subprocess.DEVNULL, cwd=Path.home())
    if p.returncode:
        raise RuntimeError(f"{args[0]} exited {p.returncode}")
    return p.stdout.decode("utf-8-sig").strip()

def config():
    p=HOME/"config.toml"
    return tomllib.loads(p.read_text("utf-8-sig")) if p.exists() else {}

def cache(key):
    name, market=key.split("@")
    result=[]
    for p in (HOME/"plugins/cache"/market/name).glob("*/.codex-plugin/plugin.json"):
        try:
            data=json.loads(p.read_text("utf-8-sig"))
            version=p.parents[1].name
            if data.get("name")==name and data.get("version")==version:
                result.append(version)
        except (ValueError,OSError):
            continue
    return sorted(result)

def client_managed(key):
    market=key.rpartition("@")[2]
    return M["plugins"].get(key)=="host" or market in M["management"]["clientManagedMarketplaces"]

def scan():
    c=config()
    configured=c.get("plugins",{})
    found={}
    for key in sorted(M["plugins"].keys() | configured.keys()):
        enabled=configured.get(key,{}).get("enabled")
        if client_managed(key):
            # Availability comes from live tool discovery and actual use, not a cache version.
            found[key]=dict(policy="host",enabled=enabled,check="availability-only")
        elif key in M["plugins"]:
            found[key]=dict(policy=M["plugins"][key],enabled=enabled,cache=cache(key))
    return dict(plugins=found,mcp={k:c.get("mcp_servers",{}).get(k,{}).get("enabled",True)
        if k in c.get("mcp_servers",{}) else None for k in M["mcp"]},
        extra_plugins=sorted(configured.keys()-found.keys()),
        extra_mcp=sorted(set(c.get("mcp_servers",{}))-M["mcp"].keys()),
        local_skills=sorted(p.parent.name for p in (HOME/"skills").glob("*/SKILL.md")),
        system_skills={k:(HOME/"skills/.system"/k/"SKILL.md").is_file() for k in M["systemSkills"]},
        cannbot_candidates=sorted({p.parent.name for base in [HOME/"skills",Path.home()/".agents/skills"]
             for p in base.glob("*/SKILL.md") if re.search("cannbot|ascendc",p.parent.name,re.I)}))

def mindie():
    return "mindie-agent" if shutil.which("mindie-agent") else "mindie"

def native(action,channel=None):
    options=["--channel-url",channel] if channel else []
    if action=="check":
        options.append("--force")
    return json.loads(run(mindie(),"update",action,*options,"--json",timeout=900 if action=="apply" else 90))

def status():
    s=native("status")
    if not s.get("active_slot_id") or not s.get("active_disk_version"):
        raise ValueError("no active slot")
    return s

def smoke():
    s=status()
    v=s["active_disk_version"]
    if v!=s.get("loaded_version") or v not in run(mindie(),"--version").split():
        raise RuntimeError("runtime version mismatch")
    run(mindie(),"update","--help")
    return v

if __name__=="__main__":
    print(json.dumps(scan(),ensure_ascii=False,indent=2))
