from verify import *
from rules import sync
from rollback import rollback
from mindie_channels import fallback
import argparse, time, hashlib

def backup():
    d=STATE/"backups"/str(time.time_ns())
    for f in [HOME/"config.toml",HOME/"mcp.json"]:
        if f.is_file():
            write(d/f.name,f.read_bytes())

def restore_mindie(installer,digest,apply):
    if not installer or not digest:
        return "need verified installer and SHA256"
    p=Path(installer).resolve()
    if hashlib.sha256(p.read_bytes()).hexdigest()!=digest.lower():
        raise ValueError("installer hash mismatch")
    cmd=["powershell.exe","-NoProfile","-File"] if os.name=="nt" else ["sh"]
    args=[*cmd,str(p),"--host","codex","--json"]
    run(*args,"--dry-run",timeout=180)
    if not apply:
        return "dry run complete"
    backup()
    run(*args,timeout=1200)
    return smoke()

def upgrade_mindie(apply):
    before=status()
    old=smoke()
    channel=None
    try:
        check=native("check")
    except (RuntimeError,ValueError,OSError,subprocess.TimeoutExpired):
        check={}
    if (not check or check.get("ok") is False or check.get("error") or check.get("from_cache")
            or check.get("status")=="check_failed" or type(check.get("update_available")) is not bool):
        report,channel=fallback(old,native)
        if not channel or not apply:
            return report
    elif not check["update_available"]:
        return "current"
    if not apply:
        return "update available"
    backup()
    try:
        if channel:
            native("apply",channel)
        else:
            native("apply")
    finally:
        new=status()
        if before["active_slot_id"]!=new["active_slot_id"]:
            save(STATE/"last-switch.json",dict(before={k:before[k] for k in ("active_slot_id","active_disk_version")},after=new["active_slot_id"]))
            try:
                smoke()
                if channel and new["active_disk_version"]!=report["candidate"].lstrip("v"):
                    raise RuntimeError("version mismatch")
            except Exception:
                rollback(before,new["active_slot_id"])
                raise RuntimeError("verification failed; rolled back")
    if before["active_slot_id"]==new["active_slot_id"]:
        return "unchanged; verify"
    return [old,new["active_disk_version"],"check MCP after reload"]

def plugin(key,mode,apply):
    if client_managed(key):
        return "client managed"
    if not re.fullmatch(r"[a-z0-9-]+@openai-(bundled|primary-runtime)",key):
        return "review source"
    c=config()
    flag=c.get("plugins",{}).get(key,{}).get("enabled")
    if flag is False or (mode=="update" and flag is not True):
        return "skipped"
    version=catalog(key,c)
    if not version:
        return "requires host marketplace"
    seen=cache(key)
    if flag and version in seen:
        return "catalog matches cache"
    if seen and (not all(re.fullmatch(r"\d+(\.\d+)+",v) for v in seen) or
            max(tuple(map(int,v.split("."))) for v in seen)>tuple(map(int,version.split(".")))):
        return "review newer cache"
    if not apply:
        return "planned "+version
    backup()
    run("codex","plugin","add",key,timeout=180)
    if version not in cache(key) or not config()["plugins"][key].get("enabled"):
        raise RuntimeError("inspect host installation")
    return "installed "+version+"; reload and verify"

def main(mode):
    p=argparse.ArgumentParser()
    p.add_argument("--apply",action="store_true")
    p.add_argument("--installer")
    p.add_argument("--sha256")
    args=p.parse_args()
    info=scan()
    def report(key,fn):
        try:
            print(key,fn())
        except Exception as e:
            print(key,"unconfirmed",type(e).__name__,str(e)[:100] if isinstance(e,RuntimeError) else "")
    for key,row in info["plugins"].items():
        if row["policy"]=="enabled":
            report(key,lambda:plugin(key,mode,args.apply))
    if info["mcp"].get("mindie_agent") is False:
        print("mindie-agent disabled")
    elif shutil.which(mindie()):
        if mode=="update":
            report("mindie-agent",lambda:upgrade_mindie(args.apply))
        else:
            report("mindie-agent",smoke)
    elif mode=="restore" and not info["mcp"].get("mindie_agent"):
        report("mindie-agent",lambda:restore_mindie(args.installer,args.sha256,args.apply))
    else:
        print("mindie-agent inspect registration")
    if mode=="restore":
        report("routing",lambda:sync(apply=args.apply))
    if mode=="update":
        print("Client-managed plugins: check live availability and actual failures only. Skip remote catalog queries.")
    print("CANNBot, host capabilities and scheduling: follow inventory.md")

if __name__=="__main__":
    main("restore")
