"""Discovery, configuration and explicitly pinned model recovery for npu-keepalive."""
from pathlib import Path
import argparse
import json
import hashlib
import re
import subprocess
import yaml


def identity():
    return hashlib.sha256(Path("/etc/machine-id").read_bytes()).hexdigest()


def devices(ids):
    if len(ids) < 2 or any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("unknown, single or duplicate device")
    ids = sorted(ids)
    n = len(ids) // 2
    return dict(policy="second_half", auto_detect=True, total_count=len(ids),
                inventory=ids, device_ids=ids[-n:], device_count=n)


def discover():
    data = subprocess.check_output(["npu-smi", "info", "-l"], text=True, timeout=10)
    ids = list(map(int, re.findall(r"(?m)^\s*NPU ID\s*:\s*(\d+)\s*$", data)))
    count, = re.findall(r"(?m)^\s*Total Count\s*:\s*(\d+)\s*$", data)
    if len(ids) != int(count):
        raise ValueError("Incomplete NPU inventory")
    return devices(ids)


def mode(cfg, fingerprint):
    k = cfg.get("keepalive", {})
    if not fingerprint or k.get("machine_sha256") != fingerprint or k.get("start_confirmed") is not True:
        return "pending"
    return "enabled" if k.get("enabled") is True else "inspect"


def validate(cfg, fp, detected, directory):
    if mode(cfg, fp) != "enabled":
        raise PermissionError("Keepalive not confirmed on this machine")
    if cfg["device"] != detected or detected != devices(detected["inventory"]):
        raise ValueError("Inventory drift: verify hardware before generating a new configuration")
    k, m = cfg["keepalive"], cfg["monitor"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", k["container"]):
        raise ValueError("invalid container")
    if not re.fullmatch(r"[a-z0-9_-]+", k["model"]):
        raise ValueError("invalid profile")
    p = yaml.safe_load((directory / "models" / (k["model"] + ".yaml")).read_text())
    size = detected["device_count"]
    if p.get("variants"):
        variant = p["variants"].get(size)
        if not variant:
            raise ValueError("No validated profile variant for this card group")
        p.update(variant)
    if p["parallel_size"] != size:
        raise ValueError("No verified model profile for the detected half; do not widen the card group")
    for path in (k["coordinator"], k["worker"], k["prompts"], p["model"], p["config"], p["source"]):
        if not path.startswith("/") or ".." in path.split("/"):
            raise ValueError("absolute Linux paths required")
    if not (5 <= m["interval"] <= 60 and m["idle_threshold"] >= 3*m["interval"]
            and 1 <= k["clients"] <= 32 and 1 <= k["port"] <= 65535):
        raise ValueError("invalid monitor or server limits")
    for key, default, lower in (("busy_interval", 30, 5), ("log_interval",300,30),("startup_timeout",900,60),
                                ("stall_timeout",300,30), ("fault_retry",60,10)):
        if type(m.get(key,default)) is not int or not lower <= m.get(key,default) <= 86400:
            raise ValueError(key)
    tags=k["case_tags"]
    if not isinstance(tags,list) or not tags or any(not isinstance(tag,str) or not tag for tag in tags):
        raise ValueError("explicit case tags required")
    u=m["utilization"]
    if not (u["window"]==60 and 1<u["target"]<=u["limit"]-u["guard"] and 5<=u["guard"] and u["limit"]<=100):
        raise ValueError("invalid target, safety margin or limit")
    if not isinstance(p["options"].get("serve_args",[]),list):
        raise ValueError("serve_args must be a list")
    return p


def load(path):
    cfg = yaml.safe_load(path.read_text())
    fp = identity()
    if mode(cfg, fp) != "enabled":
        raise PermissionError("Keepalive is not confirmed")
    return cfg, validate(cfg, fp, discover(), path.parent)


def preflight(cfg, model):
    k = cfg["keepalive"]
    if not Path(k["coordinator"]).is_file():
        raise ValueError("Coordinator missing")
    paths = [k["worker"], k["prompts"]+"/parity_cases.txt", k["prompts"]+"/edit_cases.jsonl",
             model["model"]+"/"+model.get("manifest","config.json"), model["config"], model["source"],
             "/usr/local/Ascend/ascend-toolkit/set_env.sh"]
    code = """import os,sys,hashlib,shutil,json
missing=[p for p in sys.argv[1:] if not os.access(p,os.R_OK)]
if missing or not shutil.which('vllm'):
    raise SystemExit('missing required path or vllm: '+repr(missing))
print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())"""
    digest = subprocess.check_output(["docker","exec",k["container"],"python3","-c",code,*paths],
                                     text=True,timeout=20).strip()
    if digest != hashlib.sha256(Path(__file__).with_name("worker.py").read_bytes()).hexdigest():
        raise ValueError("Worker version mismatch")
    args=["docker","exec","-e","KEEPALIVE_CASES="+json.dumps(k["case_tags"]),k["container"],
          "python3",k["worker"],"cases",k["prompts"]]
    subprocess.check_output(args,timeout=20)


def candidates(cfg, directory):
    import copy
    k = cfg["keepalive"]
    for name in dict.fromkeys([k["model"], *k.get("fallback_models", [])]):
        alt = copy.deepcopy(cfg)
        alt["keepalive"]["model"] = name
        p = validate(alt, identity(), cfg["device"], directory)
        if p.get("container"):
            alt["keepalive"]["container"] = p["container"]
            validate(alt, identity(), cfg["device"], directory)
        yield alt,p


GUARD_UNIT = "[Unit]\nDescription=Keepalive model mount and failure notifications\nAfter=npu-keepalive.service\nRequisite=npu-keepalive.service\nPartOf=npu-keepalive.service\nConditionPathExists=/opt/npu-keepalive/model-binding.json\n\n[Service]\nType=simple\nWorkingDirectory=/opt/npu-keepalive\nExecStart=/usr/bin/python3 -B -u /opt/npu-keepalive/settings.py guard\nRestart=on-failure\nRestartSec=30\nUMask=0077\nNoNewPrivileges=yes\nSyslogIdentifier=npu-keepalive-model\n\n[Install]\nWantedBy=npu-keepalive.service\n"


def guard_event(rt):
    """Check at state changes and once just before admission, not on every tick."""
    phase = rt.get("phase")
    failures = rt.get("failures", 0)
    if phase == "idle":
        left = rt["threshold"] - rt["elapsed"]
        return (phase, failures, left <= 45)
    if phase == "running":
        return (phase, bool(rt.get("metrics", {}).get("completed")))
    return (phase,)


def guard_source(directory):
    """Local, operator-approved binding. No identity or path defaults."""
    def trusted(path):
        stat = path.lstat()
        if path.is_symlink() or stat.st_uid != 0 or stat.st_mode & 0o022:
            raise PermissionError("unsafe registration")
    trusted(directory)
    pin = directory / "model-binding.json"
    trusted(pin)
    binding = json.loads(pin.read_text())
    cfg = yaml.safe_load((directory / "config.yaml").read_text())
    k = cfg["keepalive"]
    fp = identity()
    if (mode(cfg,fp) != "enabled" or binding["machine"] != fp or
            binding["profile"] != k["model"] or binding["container"] != k["container"] or
            not re.fullmatch("[a-z0-9_-]+",k["model"]) or
            not re.fullmatch("[0-9a-f]{64}",binding["id"])):
        raise PermissionError("registration mismatch")
    profile = yaml.safe_load((directory/"models"/(k["model"]+".yaml")).read_text())
    source = Path(binding["source"])
    leaf = profile.get("manifest","config.json")
    if (not source.is_absolute() or len(source.parts)<3 or source.resolve(strict=True)!=source
            or profile["model"]!=binding["model"] or Path(profile["model"]).resolve(strict=True)!=source
            or leaf!=binding["manifest"] or Path(leaf).name != leaf or not source.is_dir()):
        raise ValueError("profile changed")
    for path in (source,*source.parents,source/leaf):
        trusted(path)
    if hashlib.sha256((source/leaf).read_bytes()).hexdigest()!=binding["sha256"]:
        raise ValueError("manifest changed")
    return binding


def inspect_target(binding):
    import os
    data=json.loads(subprocess.check_output(["docker","inspect","--type=container",binding["id"]],
                                           timeout=10))[0]
    pid=data["State"]["Pid"]
    if (data["Id"]!=binding["id"] or data["Name"]!="/"+binding["container"]
            or data["Image"]!=binding["image"] or not data["State"]["Running"] or pid<=1):
        raise ValueError("container changed or stopped")
    proc=Path("/proc")/str(pid)
    if (proc/"ns/mnt").samefile("/proc/self/ns/mnt"):
        raise PermissionError("shared host namespace")
    target=proc/"root"/binding["source"].lstrip("/")
    source=Path(binding["source"])
    if target.samefile(source):
        flags=os.statvfs(target).f_flag
        if not flags & os.ST_RDONLY:
            raise PermissionError("model mount writable")
        return pid,True
    if target.is_symlink() or not target.is_dir() or any(target.iterdir()):
        raise ValueError("occupied model destination")
    return pid,False


def attach_model(binding,pid):
    """One-shot child only. Attach an already read-only tree to a pinned empty directory."""
    import ctypes as ct, os, platform
    if platform.machine() not in ("aarch64","x86_64"):
        raise RuntimeError("unsupported Linux ABI")
    lib=ct.CDLL(None,use_errno=True)
    def checked(rc):
        if rc<0:
            raise OSError(ct.get_errno(),"model mount")
        return rc
    source=Path(binding["source"])
    proc=Path("/proc")/str(pid)
    ns=os.open(proc/"ns/mnt",os.O_RDONLY)
    root=os.open(proc/"root",os.O_DIRECTORY)
    if inspect_target(binding)!=(pid,False):
        raise RuntimeError("container changed")
    # Linux open_tree(CLONE), mount_setattr(AT_EMPTY_PATH), move_mount.
    tree=checked(lib.syscall(428,-100,os.fsencode(source),1|os.O_CLOEXEC))
    attrs=(ct.c_uint64*4)(15,0,0,0)  # ro,nosuid,nodev,noexec
    checked(lib.syscall(442,tree,b"",0x1000,ct.byref(attrs),ct.sizeof(attrs)))
    checked(lib.setns(ns,0))
    os.fchdir(root)
    os.chroot(".")
    os.chdir("/")
    if source.resolve(strict=True)!=source or any(source.iterdir()):
        raise ValueError("destination changed")
    target=os.open(source,os.O_PATH|os.O_NOFOLLOW|os.O_DIRECTORY)
    checked(lib.syscall(429,tree,b"",target,b"",0x44))


def ensure_model(directory,repair=False):
    import os
    binding=guard_source(directory)
    pid,ready=inspect_target(binding)
    if not ready and repair:
        import control
        if control.state()!="auto" or guard_source(directory)!=binding:
            raise RuntimeError("authorization changed")
        child=os.fork()
        if child==0:
            try:
                attach_model(binding,pid)
            except BaseException:
                os._exit(1)
            os._exit(0)
        if os.waitpid(child,0)[1]!=0 or inspect_target(binding)!=(pid,True):
            raise RuntimeError("read-only mount failed")
        ready=True
    if not ready:
        raise FileNotFoundError("model mount absent")
    subprocess.run(["docker","exec",binding["id"],"test","-r",
                    binding["model"]+"/"+binding["manifest"]],check=True,timeout=10)


def watch_binding(directory):
    import ctypes as ct, os, struct, time
    import control
    lib=ct.CDLL(None,use_errno=True)
    fd=lib.inotify_init1(os.O_CLOEXEC)
    if fd<0 or lib.inotify_add_watch(fd,os.fsencode(directory),0x80)<0:
        raise OSError("inotify unavailable")
    last=None
    alerted=bool(control.read("guard.json").get("alert"))
    while True:
        rt=control.read("runtime.json")
        event=guard_event(rt)
        if event!=last and 0<=time.time()-rt.get("ts",0)<100:
            last=event
            phase=event[0]
            failures=rt.get("failures",0)
            if phase=="running" and event[1]:
                alerted=False
                control.write("guard.json",dict(state="running",time=time.time()))
            elif phase=="idle":
                try:
                    ensure_model(directory,repair=(control.state()=="auto"))
                    state="ready"
                except Exception as exc:
                    state=type(exc).__name__
                    print("<4>Model readiness failed: "+state,flush=True)
                if failures>=3 and not alerted:
                    print("<3>Keepalive failed at least three times; check preflight and model binding",flush=True)
                    alerted=True
                control.write("guard.json",dict(state=state,time=time.time(),failures=failures,alert=alerted))
        while True:
            buf=os.read(fd,65536)
            pos=0
            names=set()
            while pos<len(buf):
                _,mask,_,size=struct.unpack_from("iIII",buf,pos)
                pos+=16
                names.add(buf[pos:pos+size].rstrip(b"\0"))
                pos+=size
                if mask & 0x4000:
                    last=None
                    break
            if last is None or b"runtime.json" in names:
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["discover", "check", "generate","preflight","guard","check-binding","guard-unit"])
    parser.add_argument("file", type=Path, nargs="?", default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command=="guard-unit":
        print(GUARD_UNIT,end="")
    elif args.command=="guard":
        watch_binding(Path(__file__).resolve().parent)
    elif args.command=="check-binding":
        ensure_model(Path(__file__).resolve().parent)
        print("Read-only model binding OK")
    elif args.command in ("check","preflight"):
        config, profile = load(args.file)
        if args.command=="preflight":
            preflight(config,profile)
        print("OK", config["device"], config["keepalive"]["model"])
    elif args.command == "discover":
        print(yaml.safe_dump(discover()))
    else:
        cfg = yaml.safe_load(args.file.read_text())
        if not args.output:
            parser.error("Requires new --output path")
        fp = identity()
        cfg["device"] = discover()
        if mode(cfg, fp) == "pending":
            cfg["keepalive"]["machine_sha256"] = fp
            cfg["keepalive"].update(enabled=False, start_confirmed=False, container="", model="", case_tags=[], case_set="", fallback_models=[])
        if mode(cfg, fp) == "enabled":
            validate(cfg, fp, cfg["device"], args.file.parent)
        with args.output.open("x") as out:
            yaml.safe_dump(cfg, out, sort_keys=False)
