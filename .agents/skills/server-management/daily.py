"""Decide whether an already registered service may be started during daily checks."""
import json
import sys
from pathlib import Path


def decision(entry, report, expected_hashes):
    k = entry.get("keepalive", {})
    if not report.get("machine_sha256"):
        return "query-only: identity unknown"
    if k.get("machine_sha256") != report["machine_sha256"] or k.get("start_confirmed") is not True:
        return "query-only"
    if k.get("enabled") is not True or k.get("paused") is True or report.get("paused") is True:
        return "query-only"
    if report.get("inspection_error") or not report.get("config_identity_matches"):
        return "check-configuration"
    live = report.get("keepalive")
    if not isinstance(live,dict) or live.get("start_confirmed") is not True or live.get("enabled") is not True:
        return "query-only"
    if report.get("hashes") != expected_hashes or not expected_hashes:
        return "check-version"
    state = dict(line.split("=",1) for line in (report.get("service") or "").splitlines() if "=" in line)
    if (k.get("unit") != "npu-keepalive.service" or state.get("FragmentPath") != "/etc/systemd/system/npu-keepalive.service"
            or state.get("UnitFileState") != "disabled"):
        return "check-unit"
    if report.get("reserve_remaining",0)>0:
        return "reserved"
    if state.get("ActiveState") == "active":
        if report.get("monitor") != k.get("monitor") or state.get("SubState") != "running":
            return "check-process"
        runtime=report.get("runtime",{})
        if report.get("runtime_age",0)>100 or runtime.get("phase") in ("error","draining","releasing"):
            return "check-progress"
        if runtime.get("missing"):
            return "check-cards"
        governor=runtime.get("governor",{})
        if governor.get("breaches") or (governor and not governor.get("fresh")):
            return "check-limit"
        return "running"
    if report.get("auto_recovery") is not True:
        return "query-only"
    if state.get("ActiveState") in ("inactive","failed") and state.get("MainPID") == "0":
        return "start-after-preflight"
    return "recheck"


def hashes():
    import hashlib
    kit=Path(__file__).resolve().parent/"npu-keepalive"
    return {name:hashlib.sha256((kit/name).read_bytes()).hexdigest()
            for name in ("monitor.py","worker.py","coordinator.py","settings.py","control.py","util.py")}


def rank(reports, cards, hbm=0, model=None, container=None):
    """Rank candidate groups. Reported free memory is never extrapolated."""
    if cards<1 or hbm<0:
        raise ValueError("invalid request")
    options=[]
    for host,report in reports.items():
        live=report.get("keepalive",{})
        if (model or container) and not isinstance(live,dict):
            continue
        if model and live.get("model")!=model or container and live.get("container")!=container:
            continue
        free,held=[],[]
        for i,d in sorted(report.get("devices",{}).items(),key=lambda x:int(x[0])):
            if d.get("health")!="OK" or d.get("hbm_free_mb",-1)<hbm:
                continue
            if d.get("processes")==0 and d.get("util")==0:
                free.append(int(i))
            elif d.get("owned") and report.get("runtime_age",999)<25:
                held.append(int(i))
        for cost,ids in enumerate((free,held)):
            if len(ids)>=cards:
                contiguous=next((ids[i:i+cards] for i in range(len(ids)-cards+1)
                                  if ids[i+cards-1]-ids[i]==cards-1),None)
                options.append((cost,not bool(contiguous),host,contiguous or ids[:cards]))
    return [dict(host=h,devices=ids,action="drain-required" if cost else "verify-free")
            for cost,_,h,ids in sorted(options)]


def keepalive_status(entry, report):
    k = entry.get("keepalive", {})
    identity = report.get("machine_sha256")
    state = dict(line.split("=", 1) for line in (report.get("service") or "").splitlines() if "=" in line)
    active = state.get("ActiveState")
    service = {"inactive": "未启动", "failed": "失败", "activating": "启动中",
               "deactivating": "停止中", "reloading": "重载中"}.get(active, "未知")
    if active == "active" and state.get("SubState") == "running":
        service = "运行中"
    if not identity:
        return "身份未知，仅查询", service
    if k.get("machine_sha256") not in (None, "", identity):
        return "身份变化，仅查询", service
    if k.get("machine_sha256") != identity or k.get("start_confirmed") is not True or k.get("enabled") is not True:
        return "未启用", service
    if k.get("paused") or report.get("paused"):
        return "已暂停", service
    live = report.get("keepalive")
    if not report.get("config_identity_matches") or not isinstance(live, dict):
        return "已授权，配置待核实", service
    if live.get("enabled") is not True or live.get("start_confirmed") is not True:
        return "远端未启用", service
    return "已启用", service


def service_summary(entry, report, management, service):
    k = entry.get("keepalive", {})
    policy = {"已启用": "自动", "已暂停": "暂停", "远端未启用": "停用"}.get(management)
    if management == "未启用" and k.get("start_confirmed") is True and k.get("machine_sha256") == report.get("machine_sha256"):
        policy = "停用"
    summary = {"monitor": service, "stress": "未知"}
    if not policy:
        summary["note"] = "未接管" if management == "未启用" else management
        return summary
    summary["policy"] = policy
    if service != "运行中":
        return summary
    if not k.get("monitor") or report.get("monitor") != k["monitor"]:
        summary["monitor"] = "待核实"
        return summary
    age = report.get("runtime_age")
    if not isinstance(age, (float, int)) or not 0 <= age < 25:
        return summary
    phase = report.get("runtime", {}).get("phase")
    summary["stress"] = {
        "idle": "等待空闲", "busy": "业务避让", "reserved": "已预留",
        "paused": "已暂停", "loading": "加载中", "running": "压测中",
        "draining": "退出中", "releasing": "释放中", "error": "异常"
    }.get(phase, "未知")
    if policy != "自动" and phase in ("running", "loading"):
        summary["warning"] = "压测仍在运行，请核实"
    return summary


def compact(host,entry,report):
    verdict=decision(entry,report,hashes())
    management,service=keepalive_status(entry,report)
    rt=report.get("runtime",{}) if management=="已启用" else {}
    meter=rt.get("governor",{})
    out=dict(host=host,time=report.get("time"),workdir=report.get("workdir"),
             containers=report.get("personal"),status=verdict,
             keepalive=service_summary(entry,report,management,service),
             phase=rt.get("phase"),model=rt.get("model"),cards=rt.get("cards"),
             cases=rt.get("case_set"),completed=rt.get("metrics",{}).get("completed"),
             requests_failed=rt.get("metrics",{}).get("errors"),
             util60=meter.get("averages") if meter.get("complete") else None,
             breaches=meter.get("breaches"),cost_s=report.get("elapsed_s"))
    if verdict=="check-unit":
        out["unit_warning"]="review unit registration and startup policy"
    return {k:v for k,v in out.items() if v is not None}


def record(path,host,entry,report,action=None):
    import os,tempfile
    item=compact(host,entry,report)
    if action:
        item["action"]=action
    item.update(driver=report.get("driver"),rss_kib=report.get("rss_kib"))
    rows=path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    current=json.dumps(item,ensure_ascii=False,sort_keys=True)
    if rows and rows[-1]==current:
        return []
    previous=next((json.loads(x) for x in reversed(rows) if json.loads(x).get("host")==host),{})
    changes=[k for k in ("status","keepalive","phase","model","cards","cases","containers","driver","workdir") if previous.get(k)!=item.get(k)]
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=path.parent,delete=False) as f:
        f.write("\n".join(rows[-499:]+[current])+"\n")
    os.replace(f.name,path)
    return changes


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("host",nargs="?")
    parser.add_argument("--cards",type=int)
    parser.add_argument("--hbm-mb",type=int,default=0)
    parser.add_argument("--model")
    parser.add_argument("--container")
    parser.add_argument("--history",type=Path)
    parser.add_argument("--action")
    parser.add_argument("--compact",action="store_true")
    args=parser.parse_args()
    import os
    registry=Path(os.getenv("CODEX_HOME") or Path.home()/".codex")/"maintenance-state/servers/hosts.json"
    hosts=json.loads(registry.read_text(encoding="utf-8")) if registry.exists() else {}
    data=json.load(sys.stdin)
    if args.cards is not None:
        print(json.dumps(rank(data,args.cards,args.hbm_mb,args.model,args.container)))
    else:
        if not args.host:
            parser.error("Missing host")
        entry=hosts.get(args.host,{})
        out=compact(args.host,entry,data)
        if args.history:
            out["changes"]=record(args.history,args.host,entry,data,args.action)
        print(json.dumps(out,ensure_ascii=False) if args.compact else out["status"])
