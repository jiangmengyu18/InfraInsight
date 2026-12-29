"""Portable install and functional checks for InfraInsight."""
from pathlib import Path
import argparse, json, os, subprocess, sys, tempfile, csv, io

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/".agents/skills"
MANIFEST=json.loads((ROOT/"infra.json").read_text("utf8"))
SKILLS=MANIFEST["skills"]
ADMIN=BASE/"codex-plugin-maintenance"

def check(ok,msg):
    if not ok:
        raise RuntimeError(msg)

def install(names,home,apply):
    planned=[]
    for name in names:
        src=BASE/name
        dest=home/"skills"/name
        check((src/"SKILL.md").is_file(),name)
        if os.path.lexists(dest):
            check(dest.resolve()==src.resolve(),f"Existing independent installation: {name}")
            print("linked",name)
        else:
            planned.append((src,dest))
    for src,dest in planned:
        print("link" if apply else "plan",src.name)
        if not apply:
            continue
        dest.parent.mkdir(parents=True,exist_ok=True)
        if os.name=="nt":
            subprocess.run(["powershell.exe","-NoProfile","-NonInteractive","-Command",
                "$ErrorActionPreference='Stop'; New-Item -ItemType Junction -Path $env:DEST_SKILL -Target $env:SRC_SKILL | Out-Null"],
                check=True,env={**os.environ,"DEST_SKILL":str(dest),"SRC_SKILL":str(src)})
        else:
            dest.symlink_to(src,target_is_directory=True)
        check(dest.resolve()==src.resolve(),dest.name)

def readme(write=False):
    p=ROOT/"README.md"
    start,end="<!-- skills:start -->","<!-- skills:end -->"
    raw=p.read_text("utf8")
    left,tail=raw.split(start)
    _,right=tail.split(end)
    rows=["| 功能 | 使用示例 |","|---|---|"]
    for name,item in SKILLS.items():
        path=BASE/name/"SKILL.md"
        check("name: "+name+"\n" in path.read_text("utf8"),name)
        rows.append(f"| [{item['title']}]({path.relative_to(ROOT).as_posix()}) | {item['example']} |")
    rows.append("| [模型性能优化](roadmap/model-optimization/README.md) | 规划中，仅占位。 |")
    result=left+start+"\n"+"\n".join(rows)+"\n"+end+right
    if write and result!=raw:
        p.write_text(result,encoding="utf8",newline="\n")
    check(write or result==raw,"Run tools/infra.py docs")

def run(script,*args):
    return subprocess.check_output([sys.executable,"-B",str(script),*map(str,args)],
        cwd=ROOT,encoding="utf8",env={**os.environ,"PYTHONUTF8":"1"},timeout=180)

def schedules():
    from datetime import time
    tasks=MANIFEST["schedules"]
    check(MANIFEST["scheduleTimezone"]=="Asia/Shanghai","schedule timezone")
    check(set(tasks)=={"codex-plugin-maintenance","server-management","ai-frontier"},"scheduled skills")
    for name,task in tasks.items():
        times=task["times"]
        check(times and times==sorted(set(times)) and
              all(time.fromisoformat(t).isoformat(timespec="minutes")==t for t in times),name)
        check(name in SKILLS and "$"+name in task["prompt"] and task["steps"][-1]=="report",name)
    check(tasks["codex-plugin-maintenance"]["steps"]==
          ["incremental-review","plugin-updates","improve","validate-changes","plugin-health","publish","report"],"plugin order")
    check(tasks["server-management"]["steps"]==["server-health","keepalive","report"],"server order")
    check(tasks["ai-frontier"]["steps"]==["quota","incremental-search","deduplicate","report"],"frontier order")
    return {"timezone":MANIFEST["scheduleTimezone"],"tasks":tasks}


def verify(selected=None):
    selected=set(selected or SKILLS)
    check(__debug__,"Do not disable assertions")
    readme()
    schedules()
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        if "codex-plugin-maintenance" in selected:
            install(SKILLS,d,True)
            install(SKILLS,d,False)
            try:
                install(["server-management"],d/"isolated",False)
                other=d/"isolated/skills/server-management"
                other.mkdir(parents=True)
                install(["server-management"],d/"isolated",True)
            except RuntimeError as exc:
                check("independent installation" in str(exc),"collision")
            else:
                raise RuntimeError("existing installation overwritten")
            run(ADMIN/"tests/smoke_tests.py")
            print("PASS management and installation")
        if "ai-frontier" in selected:
            print(run(BASE/"ai-frontier/scripts/test_track.py").strip())
        if "server-management" in selected:
            run(BASE/"server-management/verify.py")
            print("PASS isolated server tests")
        if "model-architecture" in selected:
            arch=BASE/"model-architecture/scripts"
            (d/"toy.py").write_text("class Toy:\n    def forward(self,x): return x\n")
            symbols=[json.loads(s)["symbol"] for s in run(arch/"source_map.py",d/"toy.py").splitlines()]
            check(symbols==["Toy","forward"],"source map")
            header=json.dumps({"proj":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}}).encode()
            (d/"toy.safetensors").write_bytes(len(header).to_bytes(8,"little")+header+bytes(24))
            check(json.loads(run(arch/"weights.py",d))["elements"]==6,"weight count")
            print("PASS source map and weights")
        if "inference-modeling" in selected:
            stats=d/"stats.csv"
            stats.write_text("Rank,Chunk,Step,OP Type,Count,Total Time(us)\n0,1,2,FA,2,3000\n0,1,2,FA,1,500\n1,1,2,FA,1,400\n")
            rows=list(csv.DictReader(io.StringIO(run(BASE/"inference-modeling/scripts/summarize.py",stats))))
            check(len(rows)==2 and rows[0]["Calls"]=="3" and rows[0]["KernelSum_ms"]=="3.5","rank aggregation")
            print("PASS profile aggregation")
            m=BASE/"inference-modeling/scripts/check.py"
            comparison=json.loads(run(m,"compare",2.8,rows[0]["KernelSum_ms"]))
            check(abs(comparison["attainment_pct"]-80)<1e-8,"comparison")
            fit=json.loads(run(m,"fit",100000,3,300000,5))
            check(fit==dict(alpha_us=2,bandwidth_GB_s=100),"communication fit")
            print("PASS modeling and profile reconciliation")
            for params in [["compare", "0","1"],["fit","3","2","1","1"]]:
                bad=subprocess.run([sys.executable,"-B",m,*params],capture_output=True)
                check(bad.returncode==2,"bad modeling inputs accepted")
            stats.write_text("Rank,Chunk,Step,OP Type,Count,Total Time(us)\n0,0,0,FA,1,nan\n")
            bad=subprocess.run([sys.executable,"-B",BASE/"inference-modeling/scripts/summarize.py",stats],capture_output=True)
            check(bad.returncode!=0,"invalid trace accepted")
            print("PASS invalid inputs and installation collision")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["install","docs","verify","schedules"])
    parser.add_argument("--skill",action="append",choices=SKILLS)
    parser.add_argument("--apply",action="store_true")
    args=parser.parse_args()
    if args.action=="install":
        home=Path(os.environ.get("CODEX_HOME") or Path.home()/".codex").expanduser()
        install(dict.fromkeys(args.skill or SKILLS),home,args.apply)
    elif args.action=="schedules":
        print(json.dumps(schedules(),ensure_ascii=False,indent=2))
    elif args.action=="docs":
        readme(True)
    else:
        verify(args.skill)
