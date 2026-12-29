"""Decide whether an already registered service may be started during daily checks."""
import json
import sys
from pathlib import Path


def effective_entry(entry, report, expected_hashes):
    """A verified delegation applies only to this probe, never to hosts.json."""
    import hashlib
    fp = report.get("machine_sha256")
    k = entry.get("keepalive",{})
    live = report.get("keepalive")
    unit = Path(__file__).resolve().parent/"npu-keepalive"/"npu-keepalive.service"
    state = dict(line.split("=",1) for line in (report.get("service") or "").splitlines() if "=" in line)
    if (report.get("shared_admin") is None or not fp or k.get("machine_sha256") not in (None,"",fp)
            or report.get("inspection_error") or report.get("config_identity_matches") is not True
            or not isinstance(live,dict) or live.get("start_confirmed") is not True
            or not expected_hashes or report.get("hashes") != expected_hashes
            or not report.get("snapshot") or not report.get("revision")
            or report.get("unit_sha256") != hashlib.sha256(unit.read_bytes()).hexdigest()
            or state.get("DropInPaths") != "" or state.get("FragmentPath") != "/etc/systemd/system/npu-keepalive.service"):
        return entry
    return dict(entry,keepalive=dict(k,machine_sha256=fp,start_confirmed=True,enabled=True,
                unit="npu-keepalive.service",monitor="/opt/npu-keepalive/monitor.py"))


def decision(entry, report, expected_hashes):
    if report.get("shared_admin") is not None:
        verified = effective_entry(entry, report, expected_hashes)
        if report["shared_admin"] is not True or verified is entry:
            return "query-only"
        entry = verified
    k = entry.get("keepalive", {})
    if not report.get("machine_sha256"):
        return "query-only: identity unknown"
    if k.get("machine_sha256") != report["machine_sha256"] or k.get("start_confirmed") is not True:
        return "query-only"
    paused = report.get("paused") is True
    if k.get("enabled") is not True:
        return "query-only"
    if report.get("inspection_error") or not report.get("config_identity_matches"):
        return "check-configuration"
    live = report.get("keepalive")
    if not isinstance(live,dict) or live.get("start_confirmed") is not True or live.get("enabled") is not True:
        return "query-only"
    if report.get("hashes") != expected_hashes or not expected_hashes:
        return "check-version"
    state = dict(line.split("=",1) for line in (report.get("service") or "").splitlines() if "=" in line)
    if state.get("DropInPaths"):
        return "check-unit"
    if (k.get("unit") != "npu-keepalive.service" or state.get("FragmentPath") != "/etc/systemd/system/npu-keepalive.service"
            or state.get("UnitFileState") not in ("enabled","disabled")):
        return "check-unit"
    active = state.get("ActiveState") == "active"
    if report.get("monitor_count") != int(active) or report.get("process_scan_incomplete"):
        return "check-process"
    if active and (not k.get("monitor") or report.get("monitor") != k["monitor"]
                   or state.get("SubState") != "running"):
        return "check-process"
    phase = report.get("runtime",{}).get("phase")
    if report.get("worker_count") not in (0,1) or (report.get("worker_count") and
            (not active or phase not in ("running","loading","draining"))):
        return "check-worker"
    if state.get("ActiveState") not in ("active","inactive","failed"):
        return "recheck"
    if state["UnitFileState"] == "disabled":
        return "enable-after-preflight"
    if paused and report.get("pause_due") is True and report.get("pause_revision"):
        return "reset-daily-pause"
    if report.get("reserve_remaining",0)>0:
        return "reserved"
    if paused:
        if active:
            if phase == "paused" and 0 <= report.get("runtime_age",999)<25:
                return "query-only"
            return "check-pause"
        if (report.get("auto_recovery") is True and state.get("ActiveState") in ("inactive","failed")
                and state.get("MainPID") == "0" and report.get("pause_revision")):
            return "monitor-only-after-preflight"
        return "query-only"
    if active:
        runtime=report.get("runtime",{})
        if runtime.get("phase") in ("error","draining","releasing"):
            return "check-progress"
        if not runtime.get("phase") or not 0 <= report.get("runtime_age",999) < (
                max(100,report.get("busy_interval",30)+15) if phase=="busy" else 100 if phase=="idle" else 25):
            return "check-progress"
        if phase=="idle" and runtime.get("failures",0)>0:
            return "check-retry"
        if phase=="running" and (report.get("last_ok_age",float("inf")) > report.get("stall_timeout",300)
                or not runtime.get("metrics",{}).get("completed")):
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


def rank(reports, cards, hbm=0, model=None, container=None, soc=None):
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
        if report.get("reserve_remaining",0)>0 or report.get("runtime",{}).get("phase")=="reserved":
            continue
        free,held=[],[]
        for i,d in sorted(report.get("devices",{}).items(),key=lambda x:int(x[0])):
            if soc and d.get("name","").casefold()!=soc.casefold():
                continue
            if d.get("health")!="OK" or d.get("hbm_free_mb",-1)<hbm:
                continue
            if d.get("processes")==0 and d.get("util")==0:
                free.append(int(i))
            elif (report.get("shared_admin") is not False and d.get("owned") and 0 <= report.get("runtime_age",999)<25
                  and not report.get("paused") and report.get("config_identity_matches")
                  and isinstance(live,dict) and live.get("enabled") is True and live.get("start_confirmed") is True):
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
    live = report.get("keepalive")
    if not report.get("config_identity_matches") or not isinstance(live, dict):
        return "已授权，配置待核实", service
    if live.get("enabled") is not True or live.get("start_confirmed") is not True:
        return "远端未启用", service
    if report.get("paused"):
        return "已暂停", service
    return "已启用", service


def service_summary(entry, report, management, service):
    k = entry.get("keepalive", {})
    policy = {"已启用": "自动", "已暂停": "暂停", "远端未启用": "停用"}.get(management)
    if management == "未启用" and k.get("start_confirmed") is True and k.get("machine_sha256") == report.get("machine_sha256"):
        policy = "停用"
    summary = {"monitor": service, "stress": "未知"}
    if management == "未启用" and not policy:
        if service == "运行中":
            summary["note"] = "未接管"
        else:
            summary["policy"] = "停用"
            if service != "未启动":
                summary["note"] = "未接管"
        return summary
    if not policy:
        summary["note"] = management + ("，未接管" if service=="运行中" else "")
        return summary
    summary["policy"] = policy
    if service != "运行中":
        if report.get("worker_count",0)>0:
            summary["warning"]="发现疑似残留压测进程，核实归属"
            return summary
        if service=="未启动" and report.get("worker_count")==0 and not report.get("process_scan_incomplete"):
            summary["stress"]="未发现压测进程"
        devices = report.get("devices", {})
        ids = report.get("device", {}).get("device_ids", [])
        if service == "未启动" and ids and all(
                devices.get(str(i),devices.get(i,{})).get("processes")==0 for i in ids):
            summary["stress"] = "无占卡"
        return summary
    if policy == "停用":
        summary["warning"] = "监控仍在运行，请核实归属"
    if not k.get("monitor") or report.get("monitor") != k["monitor"]:
        summary["monitor"] = "待核实"
        return summary
    age = report.get("runtime_age")
    phase = report.get("runtime", {}).get("phase")
    if not isinstance(age, (float, int)) or not 0 <= age < (100 if phase in ("idle","busy") else 25):
        return summary
    summary["stress"] = {
        "idle": "等待空闲", "busy": "等待空闲（占用中）", "reserved": "已预留",
        "paused": "已暂停", "loading": "加载中", "running": "压测中",
        "draining": "退出中", "releasing": "释放中", "error": "异常"
    }.get(phase, "未知")
    runtime = report.get("runtime", {})
    if policy=="自动" and phase=="idle" and runtime.get("failures",0)>0:
        summary["stress"]="失败后等待重试"
        summary["failures"]=runtime["failures"]
        summary["warning"]="核查预检和最近的压测结果"
    if policy != "自动" and phase in ("running", "loading"):
        summary["warning"] = "压测仍在运行，请核实"
    if policy=="暂停" and phase not in ("paused","draining","releasing","loading","running"):
        summary["warning"]="暂停状态不一致，请核实"
    return summary


def reboot_behavior(policy,enabled):
    return {("自动","开"):"自启，保持自动",("暂停","开"):"自启，切换为自动",
            ("停用","关"):"不自启，保持停用"}.get((policy,enabled),"待核实")


def compact(host,entry,report):
    expected = hashes()
    verdict=decision(entry,report,expected)
    verified = effective_entry(entry,report,expected)
    shared = verified is not entry and report.get("shared_admin") is True
    entry = verified
    management,service=keepalive_status(entry,report)
    rt=report.get("runtime",{}) if management=="已启用" else {}
    if (service!="运行中" or report.get("monitor")!=entry.get("keepalive",{}).get("monitor")
            or not 0 <= report.get("runtime_age",999)<25):
        rt={}
    meter=rt.get("governor",{})
    out=dict(host=host,time=report.get("time"),workdir=report.get("workdir"),
             containers=report.get("personal"),container_warning=report.get("personal_status"),status=verdict,
             keepalive=service_summary(entry,report,management,service),
             phase=rt.get("phase"),model=rt.get("model"),cards=rt.get("cards"),
             cases=rt.get("case_set"),completed=rt.get("metrics",{}).get("completed"),
             requests_failed=rt.get("metrics",{}).get("errors"),
             util60=meter.get("averages") if meter.get("complete") else None,
             breaches=meter.get("breaches"),cost_s=report.get("elapsed_s"))
    unit = dict(line.split("=",1) for line in (report.get("service") or "").splitlines() if "=" in line)
    policy=out["keepalive"].get("policy")
    if policy:
        enabled={"enabled":"开","disabled":"关"}.get(unit.get("UnitFileState"))
        out["keepalive"]["after_reboot"]=reboot_behavior(policy,enabled)
        if out["keepalive"]["after_reboot"]=="待核实":
            out["unit_warning"]="开机自启与保活策略不一致或未知"
    if policy=="自动":
        guard=report.get("guard",{})
        if report.get("guard_active") is False:
            out["model_warning"]="挂载恢复服务未运行"
        elif guard.get("alert") or report.get("runtime",{}).get("failures",0)>=3:
            out["model_warning"]="连续失败至少 3 次，请检查预检、模型挂载和请求进展"
        elif guard.get("state") not in (None,"ready","running"):
            out["model_warning"]="模型挂载检查失败"
    if report.get("log_warning"):
        out["log_warning"]=report["log_warning"]
    if (out["keepalive"].get("policy")=="停用" and entry.get("keepalive",{}).get("start_confirmed")
            and "UnitFileState=enabled" in (report.get("service") or "").splitlines()):
        out["unit_warning"]="停用状态下仍有开机自启，核实归属"
    if verdict in ("check-unit","enable-after-preflight"):
        out["unit_warning"]="review unit registration and startup configuration"
    if report.get("shared_admin") is not None:
        out["access"] = "共同管理" if shared else "仅查询"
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
    prior=previous.get("keepalive")
    if isinstance(prior,dict):
        if "status" in prior:
            prior.setdefault("policy",prior.pop("status"))
        if "policy" in prior:
            label=prior["policy"]
            prior["policy"]={"启动":"自动","停止":"停用"}.get(label,label)
        if "autostart" in prior:
            enabled=prior.pop("autostart")
            if prior.get("policy"):
                prior["after_reboot"]=reboot_behavior(prior["policy"],enabled)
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
    parser.add_argument("--soc",help="Exact device name reported by the target")
    parser.add_argument("--history",type=Path)
    parser.add_argument("--action")
    parser.add_argument("--compact",action="store_true")
    args=parser.parse_args()
    import os
    registry=Path(os.getenv("CODEX_HOME") or Path.home()/".codex")/"maintenance-state/servers/hosts.json"
    hosts=json.loads(registry.read_text(encoding="utf-8")) if registry.exists() else {}
    data=json.load(sys.stdin)
    if args.cards is not None:
        print(json.dumps(rank(data,args.cards,args.hbm_mb,args.model,args.container,args.soc)))
    else:
        if not args.host:
            parser.error("Missing host")
        entry=hosts.get(args.host,{})
        out=compact(args.host,entry,data)
        if args.history:
            out["changes"]=record(args.history,args.host,entry,data,args.action)
        print(json.dumps(out,ensure_ascii=False) if args.compact else out["status"])
