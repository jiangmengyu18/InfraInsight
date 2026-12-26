"""Persistent, atomic keepalive controls. Never send signals to arbitrary PIDs."""
import argparse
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
    change("resume")
    return True


def reconcile_boot():
    import fcntl
    with (ROOT/"control.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return expire_pause("boot")


def change(command, until=None):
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
        ctl.update(drain=live["task"])
    else:
        raise ValueError("unknown command")
    write("control.json", ctl)
    return ctl


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command",choices=("status","pause","resume","drain","reserve","daily"))
    parser.add_argument("--revision")
    when = parser.add_mutually_exclusive_group()
    when.add_argument("--minutes",type=int)
    when.add_argument("--until",help="ISO time with UTC offset")
    a = parser.parse_args()
    if a.command != "status":
        import fcntl
        import settings
        import yaml
        cfg = yaml.safe_load((ROOT/"config.yaml").read_text())
        if settings.mode(cfg, settings.identity()) != "enabled":
            raise SystemExit("Not enabled here")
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
            if a.command == "daily":
                print(json.dumps({"reset":expire_pause("daily",a.revision),"mode":state()}))
                raise SystemExit(0)
            change(a.command, end)
    print(json.dumps(dict(mode=state(), control=read("control.json"), runtime=read("runtime.json"))))
