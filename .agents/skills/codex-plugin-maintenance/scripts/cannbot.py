"""Inventory the official source checkout, then link nonduplicate Codex skills."""
from core import M,HOME,STATE,Path,json,re,os,subprocess,save
import sys

SOURCE=STATE/"cannbot-source"
KB=SOURCE/"preview/.cannbot/dependencies/model-infer-optimize/cannbot-knowledge"

def name_of(p):
    text=p.read_text("utf-8-sig")
    name=re.search(r"(?m)^name:\s*['\"]?([a-zA-Z0-9_.-]+)",text)
    if not name or not re.search(r"(?m)^description:",text):
        return None
    return name[1]

def link(folder,source):
    if os.name=="nt":
        subprocess.run(["powershell.exe","-NoProfile","-NonInteractive","-Command",
            "$ErrorActionPreference='Stop'; New-Item -ItemType Junction -Path $env:CB_DEST -Target $env:CB_SRC | Out-Null"],
            check=True,env={**os.environ,"CB_DEST":str(folder),"CB_SRC":str(source)})
    else:
        folder.symlink_to(source,target_is_directory=True)

def stale_links(folder,source):
    """Report broken links owned by CANNBot. Never remove a user entry."""
    broken=[]
    for p in folder.iterdir():
        try:
            if p.exists() or not os.path.lexists(p):
                continue
            if p.resolve(strict=False).is_relative_to(source.resolve()):
                broken.append(p.name)
        except (OSError,RuntimeError):
            continue
    return sorted(broken)

def inventory(apply=False):
    folders=[SOURCE/"skills",*(SOURCE/"sets"/chip/".agents/skills" for chip in M["cannbot"]["profiles"]),SOURCE/"sets/tilelang-op-orchestrator/.agents/skills",
        SOURCE/"sets/model-recommend-infer-optimize/.agents/skills",
        SOURCE/"app/plugins-official/ops-registry-invoke/skills",
        SOURCE/"app/plugins-community/triton-auto-evolve/skills",KB/".agents/skills"]
    native={name_of(f) for f in (HOME/"plugins/cache/personal").glob("*/*/skills/*/SKILL.md")}
    result={"missing":[],"invalid":[],"conflicts":[],"linked":[],"native":[],"pending":[]}
    names=set()
    for base in folders:
        if not base.is_dir():
            result["missing"].append(base.name)
            continue
        files=base.rglob("SKILL.md") if base==folders[0] else base.glob("*/SKILL.md")
        for f in sorted(files):
            name=name_of(f)
            if not name or name in (".",".."):
                result["invalid"].append(f.parent.name)
                continue
            if name in names:
                continue
            names.add(name)
            if name in native:
                result["native"].append(name)
                continue
            folder=HOME/"skills"/name
            if not f.resolve().is_relative_to(SOURCE.resolve()):
                raise ValueError(name)
            if not os.path.lexists(folder) and apply:
                link(folder,f.parent.resolve())
            if not folder.exists():
                result["pending"].append(name)
            elif folder.resolve()!=f.parent.resolve():
                result["conflicts"].append(name)
            else:
                result["linked"].append(name)
    result["stale"]=stale_links(HOME/"skills",SOURCE)
    if apply and not result["stale"]:
        save(STATE/"cannbot-links.json",result)
    return result

def profiles(root=SOURCE):
    result={}
    for chip in M["cannbot"]["profiles"]:
        target=root/"sets"/chip
        try:
            cfg=json.loads((target/".cannbot/ops-direct-invoke.json").read_text("utf-8-sig"))
            asset=Path(cfg["asset_root"]).resolve()
            result[chip]=(cfg["chip"]==chip and cfg["platform"]=="ascend" and
                asset.is_relative_to(target.resolve()) and asset.is_dir() and
                (target/".agents/skills/ops-direct-invoke/SKILL.md").is_file())
        except (OSError,ValueError,TypeError,KeyError):
            result[chip]=False
    return result

if __name__=="__main__":
    data=inventory(sys.argv[1:]==["--apply"])
    print({k:len(v) for k,v in data.items()})
    for k in ("missing","invalid","conflicts","pending","stale"):
        if data[k]: print(k,data[k][:12])
    chips=profiles()
    print(chips)
    sys.exit(int(not all(chips.values()) or any(data[k] for k in ("missing","invalid","conflicts","pending","stale"))))
