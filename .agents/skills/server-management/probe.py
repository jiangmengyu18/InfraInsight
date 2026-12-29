"""Send this read-only probe over stdin. Optional argument: expected machine hash."""
import hashlib
import time
import os
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import re


def run(*argv):
    return subprocess.check_output(argv, text=True, stderr=subprocess.DEVNULL, timeout=12).strip()


def monitor_log_busy(pid):
    # npu-smi children share the unit and can emit a burst of driver logs at startup.
    recent=run("journalctl","_PID="+str(pid),"-b","--since=-10min",
               "--no-pager","-q","-o","cat","-n","101")
    return len(recent.splitlines())>100


def summary(raw):
    devices={}
    pids={}
    current=None
    for line in raw.splitlines():
        c=[x.strip() for x in line.split("|")[1:-1]]
        if len(c)==4 and c[0].isdigit() and "Ascend" in c[1]:
            current=int(c[0])
            devices[current]=dict(name=c[1],health=c[2])
        elif len(c)==4 and current is not None and not c[0]:
            numbers=re.findall(r"\d+",c[3])
            if len(numbers)>=5 and "NPU Util(%)" in raw:
                devices[current].update(util=int(numbers[0]),hbm_free_mb=int(numbers[-1])-int(numbers[-2]))
            current=None
        elif len(c)==5 and c[0].isdigit() and c[1].isdigit():
            pids.setdefault(int(c[0]),[]).append(int(c[1]))
        elif empty:=re.search(r"No running processes found in NPU (\d+)",line):
            pids.setdefault(int(empty[1]),[])
    for i,d in devices.items():
        d["processes"]=len(pids[i]) if i in pids else None
    return devices,pids


def owned(pid,worker,container_id):
    try:
        for _ in range(12):
            if pid<=1:
                return False
            proc=Path("/proc")/str(pid)
            argv=(proc/"cmdline").read_bytes().split(b"\0")
            if worker.encode() in argv and b"worker" in argv:
                return bool(container_id and container_id.encode() in (proc/"cgroup").read_bytes())
            pid=int((proc/"stat").read_text().rsplit(")",1)[1].split()[1])
    except (OSError,ValueError,IndexError):
        pass
    return False


def personal(result,spec):
    directory=spec.get("workdir","")
    if directory:
        result["workdir"]=directory if Path(directory).is_dir() else None
    names=list(spec.get("personal_containers",[]))
    tag=spec.get("owner_tag")
    if tag and spec.get("owner_mounts") and re.fullmatch(r"[A-Za-z0-9_.-]+",tag):
        try:
            candidates=run("docker","ps","-a","--filter","name="+re.escape(tag),"--format","{{.Names}}")
            names.extend(n for n in candidates.splitlines() if tag in n and n not in names)
        except (OSError,subprocess.SubprocessError):
            result["personal_status"]="discovery incomplete"
    if not names:
        return
    result["personal"]=[]
    for n in names:
        if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]*",n):
            raise ValueError("Invalid container name")
    try:
        fmt="{{.Name}} {{.Image}} {{.State.Status}} {{json .Mounts}}"
        for line in run("docker","inspect","--format",fmt,*names).splitlines():
            name,image,status,mounts=line.split(" ",3)
            name=name.lstrip("/")
            if (name in names and tag and tag in name
                    and any(m.get("Source") in spec.get("owner_mounts",[]) for m in json.loads(mounts))):
                result["personal"].append([name,image.removeprefix("sha256:")[:12],status])
    except (OSError,subprocess.SubprocessError):
        result["personal_status"]="reconcile names and mounts"


def shared_access(k):
    if "admin_uids" not in k:
        return None
    try:
        uid = int(Path("/proc/self/loginuid").read_text())
    except (OSError,ValueError):
        return False
    admins = k["admin_uids"]
    return (isinstance(admins,list) and uid in admins and
            all(type(i) is int and 0 <= i < 4294967295 for i in admins))


def main():
    begin=time.monotonic()
    result = {}
    pids={}
    spec=json.loads(sys.argv[2]) if len(sys.argv)>2 else {}
    probes = {
        "time": ("date", "-Is"),
        "inventory": ("npu-smi", "info", "-l"),
        "service": ("systemctl", "show", "npu-keepalive.service", "-p",
                    "MainPID,ActiveState,SubState,NRestarts,FragmentPath,UnitFileState,DropInPaths"),
    }
    for name, command in probes.items():
        try:
            result[name] = run(*command)
        except (OSError, subprocess.SubprocessError):
            result[name] = None
    try:
        raw = run("npu-smi", "info")
        result["devices"],pids=summary(raw)
        result["occupied"] = sorted(set(int(i) for i in re.findall(
            r"(?m)^\|\s*(\d+)\s*\|\s*\d+\s*\|", raw)))
    except (OSError, subprocess.SubprocessError):
        result["health"] = None
    ids = re.findall(r"(?m)^\s*NPU ID\s*:\s*(\d+)\s*$", result["inventory"] or "")
    def sample_card(i):
        try:
            sample = run("npu-smi", "info", "-i", i, "-t", "usages")
            value, = re.findall(r"Aicore Usage Rate\(%\)\s*:\s*(\d+)", sample)
            return int(value)
        except (ValueError, OSError, subprocess.SubprocessError):
            return None
    with ThreadPoolExecutor(max_workers=4) as pool:
        result["aicore"] = dict(zip(ids, pool.map(sample_card, ids)))
    try:
        fp = hashlib.sha256(Path("/etc/machine-id").read_bytes()).hexdigest()
    except OSError:
        fp = None
    result["machine_sha256"] = fp
    try:
        result["driver"]=Path("/usr/local/Ascend/driver/version.info").read_text().splitlines()[0]
    except (OSError,IndexError):
        pass
    if not fp or sys.argv[1:2] != [fp]:
        result["keepalive"] = "unconfirmed or different host"
        if fp and not sys.argv[1:2]:
            try:
                import yaml
                k = yaml.safe_load(Path("/opt/npu-keepalive/config.yaml").read_bytes())["keepalive"]
                if (k.get("machine_sha256")==fp and k.get("start_confirmed") is True
                        and shared_access(k) is True):
                    result["shared_candidate"]=True
            except Exception:
                pass
        return result
    personal(result,spec)
    root = Path("/opt/npu-keepalive")
    try:
        import yaml
        raw_config = (root/"config.yaml").read_bytes()
        cfg = yaml.safe_load(raw_config)
        result["shared_admin"] = shared_access(cfg["keepalive"])
        k = cfg["keepalive"]
        if not re.fullmatch("[a-z0-9_-]+", k["model"]):
            raise ValueError("invalid model")
        profile = yaml.safe_load((root/"models"/(k["model"]+".yaml")).read_text())
        result["keepalive"] = {key: k.get(key) for key in
                               ("enabled", "start_confirmed", "model", "worker", "container", "coordinator")}
        result["model_path"] = profile["model"]
        result["config_identity_matches"] = k.get("machine_sha256") == fp
        result["device"] = cfg["device"]
        result["auto_recovery"] = cfg["monitor"].get("auto_recovery", True)
        result["hashes"] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                            (root/"monitor.py",root/"worker.py",root/"settings.py",root/"coordinator.py",root/"control.py",root/"util.py")}
        pid = int(dict(l.split("=",1) for l in result["service"].splitlines())["MainPID"])
        ctl=json.loads((root/"control.json").read_text()) if (root/"control.json").exists() else {}
        unit = Path("/etc/systemd/system/npu-keepalive.service").read_bytes()
        result["unit_sha256"]=hashlib.sha256(unit).hexdigest()
        result["snapshot"]=hashlib.sha256(raw_config + unit +
            json.dumps(result["hashes"],sort_keys=True).encode()).hexdigest()
        result["revision"]=ctl.get("revision","initial")
        result["paused"]=bool(ctl.get("paused"))
        if result["paused"] and re.fullmatch("[a-f0-9]{32}",str(ctl.get("revision",""))):
            result["pause_revision"]=ctl["revision"]
            stamp=ctl.get("paused_at",ctl.get("updated"))
            if isinstance(stamp,(int,float)) and stamp>0:
                result["pause_due"]=(stamp+28800)//86400 < (time.time()+28800)//86400
        result["reserve_remaining"]=max(0,ctl.get("until",0)-time.time())
        if (root/"model-binding.json").is_file():
            try:
                result["guard_active"]=run("systemctl","is-active","npu-keepalive-model.service")=="active"
                if (root/"guard.json").is_file():
                    result["guard"]=json.loads((root/"guard.json").read_text())
            except (OSError,subprocess.SubprocessError,ValueError):
                result["guard_active"]=False
        result["case_set"]=k.get("case_set")
        result["cases"]=k.get("case_tags")
        result["limits"]=cfg["monitor"].get("utilization")
        if pid and (root/"runtime.json").is_file():
            runtime=json.loads((root/"runtime.json").read_text())
            if runtime.get("monitor")==pid:
                result["runtime"]=runtime
                result["runtime_age"]=round(time.time()-runtime["ts"],1)
                if runtime["phase"] in ("running","loading") and result["runtime_age"]<25:
                    try:
                        cid=run("docker","inspect","--format","{{.Id}}",k["container"])
                        for i in runtime["cards"]:
                            if pids.get(i) and all(owned(j,k["worker"],cid) for j in pids[i]):
                                result["devices"][i]["owned"]=True
                    except (OSError,subprocess.SubprocessError):
                        pass
        if pid:
            proc = Path("/proc")/str(pid)
            result["monitor"] = next(x for x in (proc/"cmdline").read_text().split("\0") if x.endswith(".py"))
            result["rss_kib"] = int(re.search(r"VmRSS:\s*(\d+)", (proc/"status").read_text()).group(1))
        if pid and result["config_identity_matches"] and k.get("enabled") is True:
            try:
                if monitor_log_busy(pid):
                    result["log_warning"]="frequent monitor logging"
            except (OSError,subprocess.SubprocessError):
                result["log_warning"]="journal unavailable"
        result["monitor_count"]=0
        result["worker_count"]=0
        for proc in Path("/proc").glob("[0-9]*"):
            try:
                if not (proc/"comm").read_bytes().startswith(b"python"):
                    continue
                argv=(proc/"cmdline").read_bytes().split(b"\0")
            except PermissionError:
                result["process_scan_incomplete"]=True
                continue
            except OSError:
                continue
            if os.fsencode(root/"monitor.py") in argv and b"watch" in argv:
                result["monitor_count"]+=1
            if os.fsencode(k["worker"]) in argv and b"worker" in argv:
                result["worker_count"]+=1
        metrics=result.get("runtime",{}).get("metrics",{})
        if metrics.get("last_ok"):
            result["last_ok_age"]=round(time.time()-metrics["last_ok"],1)
        result["stall_timeout"]=cfg["monitor"].get("stall_timeout",300)
        result["busy_interval"]=cfg["monitor"].get("busy_interval",30)
    except Exception as exc:
        result["inspection_error"] = type(exc).__name__
    result["elapsed_s"]=round(time.monotonic()-begin,2)
    return result


if __name__ == "__main__":
    print(json.dumps(main(),ensure_ascii=False))
