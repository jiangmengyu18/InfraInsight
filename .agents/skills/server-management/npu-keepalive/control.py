"""Persistent, atomic keepalive controls. Never send signals to arbitrary PIDs."""
import argparse
import hashlib
import subprocess
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parent


def read(name):
    try:
        data = json.loads((ROOT/name).read_text())
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict):
        raise ValueError("invalid control data")
    return data


def write(name, data):
    with tempfile.NamedTemporaryFile("w", dir=ROOT, delete=False) as f:
        json.dump(data, f)
        f.flush()
    os.replace(f.name, ROOT/name)


def state(now=None, ctl=None):
    if ctl is None:
        ctl = read("control.json")
    if ctl.get("paused"):
        return "paused"
    if ctl.get("until", 0) > (time.time() if now is None else now):
        return "reserved"
    return "auto"


def interrupted(task):
    ctl = read("control.json")
    return state(ctl=ctl) != "auto" or ctl.get("drain") == task


def boot_id():
    return uuid.UUID(Path("/proc/sys/kernel/random/boot_id").read_text().strip()).hex


def expire_pause(reason, revision=None, now=None):
    """Caller holds control.lock. Never expire a reservation or a newer pause."""
    ctl = read("control.json")
    if ctl.get("paused") is not True:
        return False
    if reason == "boot":
        if not ctl.get("pause_boot") or ctl["pause_boot"] == boot_id():
            return False
    elif reason == "daily":
        if not revision or ctl.get("revision") != revision:
            raise ValueError("Pause changed; probe again")
        stamp = ctl.get("paused_at",ctl.get("updated"))
        zone = timezone(timedelta(hours=8))
        midnight = datetime.fromtimestamp(time.time() if now is None else now,zone).replace(
            hour=0,minute=0,second=0,microsecond=0).timestamp()
        if not isinstance(stamp,(int,float)) or not 0 < stamp < midnight:
            return False
    else:
        raise ValueError("unknown reset event")
    change("resume", event=reason)
    return True


def reconcile_boot():
    import fcntl
    with (ROOT/"control.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return expire_pause("boot")


def change(command, until=None, *, event=None, expected_task=None):
    old = read("control.json")
    now = time.time()
    ctl = dict(old, revision=uuid.uuid4().hex, updated=now)
    if command == "pause":
        ctl.update(paused=True,pause_boot=boot_id(),paused_at=now)
    elif command == "resume":
        ctl.update(paused=False, drain=None)
        ctl.pop("pause_boot",None)
        ctl.pop("paused_at",None)
    elif command == "reserve":
        if old.get("paused") or until is None or not now < until < float("inf"):
            raise ValueError("reservation must end in future and cannot override pause")
        ctl.update(until=max(old.get("until",0),until))
    elif command == "drain":
        live = read("runtime.json")
        if live.get("phase") not in ("loading","running") or not live.get("task") or now-live["ts"] > 90:
            raise ValueError("No fresh owned session")
        if expected_task is not None and live["task"] != expected_task:
            raise ValueError("Session changed; probe again")
        ctl.update(drain=live["task"])
    elif command != "record":
        raise ValueError("unknown command")
    record = dict(action=event or command, at=now, uid=None if event=="boot" else login_uid(),
                  revision=ctl["revision"])
    ctl["audit"] = old.get("audit", [])[-31:] + [record]
    write("control.json", ctl)
    return ctl


UNIT = "npu-keepalive.service"
UNIT_PATH = Path("/etc/systemd/system") / UNIT


def login_uid():
    try:
        uid = int(Path("/proc/self/loginuid").read_text())
        return uid if 0 <= uid < 4294967295 else None
    except (OSError, ValueError):
        return None


def snapshot(raw):
    names = ("monitor.py","worker.py","coordinator.py","settings.py","control.py","util.py")
    hashes = {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names}
    return hashlib.sha256(raw + UNIT_PATH.read_bytes() + json.dumps(hashes,sort_keys=True).encode()).hexdigest()


def recover(command, cfg, ctl):
    import settings
    def inspect():
        info = subprocess.check_output(["systemctl","show",UNIT,"-p",
            "ActiveState,MainPID,UnitFileState,FragmentPath,DropInPaths"],text=True,timeout=10)
        info = dict(line.split("=",1) for line in info.splitlines())
        if info["FragmentPath"] != str(UNIT_PATH) or info["DropInPaths"]:
            raise ValueError("Unexpected service unit")
        if command == "enable":
            return info["UnitFileState"] == "disabled"
        return (info["ActiveState"] in ("inactive","failed") and info["MainPID"] == "0"
                and info["UnitFileState"] == "enabled" and ctl.get("until",0) <= time.time()
                and cfg["monitor"].get("auto_recovery",True) is True
                and (not ctl.get("paused") or ctl.get("pause_boot")==boot_id()))
    if not inspect():
        return False
    settings.preflight(*settings.load(ROOT/"config.yaml"))
    if not inspect():
        return False
    subprocess.run(["systemctl","--no-ask-password",command,UNIT],check=True,timeout=60)
    change("record",event=command)
    return True


def apply(command, revision, expected, end=None, task=None):
    """Run under control.lock. A stale client must inspect again before deciding."""
    import settings
    import yaml
    raw = (ROOT/"config.yaml").read_bytes()
    cfg = yaml.safe_load(raw)
    if settings.mode(cfg, settings.identity()) != "enabled":
        raise PermissionError("Keepalive not enabled on this host")
    # The caller already opened control.lock for writing. Check atomic replace
    # permissions before any systemd request. The OS enforces the actual writes.
    if not os.access(ROOT, os.W_OK | os.X_OK) or (
            (ROOT/"control.json").exists() and not os.access(ROOT/"control.json",os.W_OK)):
        raise PermissionError("Not authorized here")
    ctl = read("control.json")
    if not revision or revision != ctl.get("revision","initial") or expected != snapshot(raw):
        raise ValueError("Service changed; probe again")
    if command == "daily":
        return expire_pause("daily",revision)
    if command in ("start","enable"):
        return recover(command,cfg,ctl)
    if command == "drain" and (not task or read("runtime.json").get("task") != task):
        raise ValueError("Session changed; probe again")
    same_day = (ctl.get("paused_at",0)+28800)//86400 == (time.time()+28800)//86400
    if ((command=="pause" and ctl.get("paused") and same_day) or
            (command=="resume" and not ctl.get("paused")) or
            (command=="reserve" and end is not None and end <= ctl.get("until",0)) or
            (command=="drain" and ctl.get("drain")==task)):
        return False
    change(command,end,expected_task=task)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command",choices=("status","pause","resume","drain","reserve","daily","start","enable"))
    parser.add_argument("--revision")
    parser.add_argument("--snapshot")
    parser.add_argument("--task")
    when = parser.add_mutually_exclusive_group()
    when.add_argument("--minutes",type=int)
    when.add_argument("--until",help="ISO time with UTC offset")
    a = parser.parse_args()
    if a.command != "status":
        import fcntl
        end = None
        if a.until:
            dt = datetime.fromisoformat(a.until)
            if dt.tzinfo is None:
                parser.error("Timezone required")
            end = dt.timestamp()
        elif a.minutes:
            end = time.time()+60*a.minutes
        with (ROOT/"control.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            changed = apply(a.command,a.revision,a.snapshot,end,a.task)
            print(json.dumps(dict(changed=changed,mode=state())))
    else:
        ctl = read("control.json")
        print(json.dumps(dict(mode=state(ctl=ctl),revision=ctl.get("revision","initial"),
                              snapshot=snapshot((ROOT/"config.yaml").read_bytes()),
                              control=ctl,runtime=read("runtime.json"))))
