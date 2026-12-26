"""Persistent, atomic keepalive controls. Never send signals to arbitrary PIDs."""
import argparse
from datetime import datetime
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
    return state() != "auto" or read("control.json").get("drain") == task


def paused_revision(ctl, revision):
    return bool(revision and ctl.get("revision") == revision and ctl.get("paused") is True
                and ctl.get("until",0) <= time.time())


def change(command, until=None):
    old = read("control.json")
    now = time.time()
    ctl = dict(old, revision=uuid.uuid4().hex, updated=now)
    if command == "pause":
        ctl.update(paused=True)
    elif command == "resume":
        ctl.update(paused=False, drain=None)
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
    parser.add_argument("command",choices=("status","pause","resume","drain","reserve","check-pause"))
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
            if a.command == "check-pause":
                if not paused_revision(read("control.json"),a.revision):
                    raise SystemExit("Pause changed or reservation active")
                print("OK")
                raise SystemExit(0)
            change(a.command, end)
    print(json.dumps(dict(mode=state(), control=read("control.json"), runtime=read("runtime.json"))))
