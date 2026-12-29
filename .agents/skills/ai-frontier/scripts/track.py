"""Local cursors for independent source groups. No credentials or article bodies."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
from urllib.parse import urlsplit

BJ = timezone(timedelta(hours=8))
SOURCES = ("openai", "models", "papers", "kernels", "systems")
DAY = 86400


def stamp(ts):
    return datetime.fromtimestamp(ts, BJ).isoformat(timespec="seconds")


def slot_at(now, times):
    if not times or any(not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", t) for t in times):
        raise ValueError("Expected HH:MM in Beijing time")
    current = stamp(now)[:16]
    due = [t for t in times if t <= current[-5:]]
    return current[:11] + max(due) if due else None


def usage(windows, previous, now):
    out = {}
    for minutes, used, reset in windows:
        if minutes <= 0 or not 0 <= used <= 100 or reset < 0:
            raise ValueError("Invalid usage window")
        key = str(minutes)
        last = previous.get(key, {})
        row = {"remaining_pct": 100-used, "next_reset": stamp(reset) if reset > now else None}
        if "remaining_pct" in last:
            row["delta_pct_points"] = row["remaining_pct"] - last["remaining_pct"]
            if last["remaining_pct"] == 0 and used < 100:
                row["available_again"] = True
            if last.get("next_reset") and last["next_reset"] <= stamp(now) and row["next_reset"]:
                row["reset_time_advanced"] = True
        out[key] = row
    return out


def feedback(db, changes):
    db.execute("BEGIN IMMEDIATE")
    return update_watch(db, changes)


def update_watch(db, changes):
    db.execute("CREATE TABLE IF NOT EXISTS watch(kind TEXT, label TEXT, PRIMARY KEY(kind,label))")
    for op, labels in changes.items():
        kind = op.removeprefix("remove_")
        if kind not in ("focus", "source", "miss") or not isinstance(labels, list):
            raise ValueError("Expected focus, source or miss labels")
        for label in labels:
            if not isinstance(label, str) or not re.fullmatch(r"[\w][\w .+/-]{0,63}", label):
                raise ValueError("Expected a short public label")
            if op == kind:
                db.execute("INSERT OR IGNORE INTO watch VALUES(?,?)", (kind,label))
            else:
                db.execute("DELETE FROM watch WHERE kind=? AND label=?", (kind,label))
    return {kind:[r[0] for r in db.execute("SELECT label FROM watch WHERE kind=? ORDER BY rowid",(kind,))]
            for kind in ("focus","source","miss")}


def begin(db, now, times, windows, preview=False):
    slot = slot_at(now, times)
    watch = feedback(db, {})
    db.execute("CREATE TABLE IF NOT EXISTS runs(slot TEXT PRIMARY KEY, started INTEGER, done INTEGER, quota TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS cursors(source TEXT PRIMARY KEY, through INTEGER)")
    db.execute("CREATE TABLE IF NOT EXISTS news(id TEXT PRIMARY KEY, slot TEXT, title TEXT, url TEXT)")
    last = db.execute("SELECT quota FROM runs WHERE done=1 AND quota!='{}' AND slot<? ORDER BY slot DESC LIMIT 1",
                      (slot or stamp(now),)).fetchone()
    limits = usage(windows, json.loads(last[0]) if last else {}, now)
    if not preview:
        if not slot:
            return {"skip": "before first scheduled time"}
        row = db.execute("SELECT started,done FROM runs WHERE slot=?", (slot,)).fetchone()
        if row and (row[1] or now-row[0] < 1800):
            return {"skip": "already reported" if row[1] else "in progress"}
        db.execute("INSERT OR REPLACE INTO runs VALUES(?,?,0,?)", (slot,now,json.dumps(limits)))
    cursors = dict(db.execute("SELECT * FROM cursors"))
    feeds = {"feed:"+label for label in watch["source"]}
    if not preview:
        # Keep the first lower bound even across several failed runs.
        for source in set(SOURCES) | feeds:
            db.execute("INSERT OR IGNORE INTO cursors VALUES(?,?)",(source,now-DAY+3600))
        for old in set(cursors) - feeds:
            if old.startswith("feed:"):
                db.execute("DELETE FROM cursors WHERE source=?", (old,))
    recent = db.execute("SELECT id,title FROM news ORDER BY rowid DESC LIMIT 20").fetchall()
    return dict(slot=slot, started=now, through=stamp(now), last_slot=bool(slot and slot[-5:]==max(times)),
                quota_by_minutes=limits, recent=recent, watch=watch,
                source_since={s:stamp(cursors.get("feed:"+s,now-DAY+3600)-3600) for s in watch["source"]},
                backfill_since=stamp(now-7*DAY) if slot and slot[-5:]==max(times) else None,
                since={s:stamp(cursors[s]-3600 if s in cursors else now-DAY) for s in SOURCES})


def finish(db, payload):
    db.execute("BEGIN IMMEDIATE")
    slot, started = payload["slot"], payload["started"]
    lease = db.execute("SELECT started,done FROM runs WHERE slot=?", (slot,)).fetchone()
    if lease != (started,0) or db.execute("SELECT 1 FROM runs WHERE slot>?", (slot,)).fetchone():
        raise ValueError("Stale or completed run")
    ok = set(payload["ok"])
    if not ok.issubset(SOURCES):
        raise ValueError("Unknown source group")
    watch = update_watch(db, payload.get("feedback", {}))
    checked = payload.get("checked_sources", [])
    if not isinstance(checked, list) or any(s not in watch["source"] for s in checked):
        raise ValueError("Expected checked source labels from watch")
    retry_sources = sorted(set(watch["source"])-set(checked))
    new = []
    for item in payload["items"]:
        key, title, url = (item[k].strip() for k in ("id","title","url"))
        parsed = urlsplit(url)
        if (not re.fullmatch(r"[a-z0-9][a-z0-9._:/-]{1,119}",key)
                or not 0 < len(title) <= 160 or len(url)>600 or parsed.scheme!="https"
                or not parsed.hostname or parsed.username is not None or parsed.password is not None):
            raise ValueError("Expected stable event id, short public title and public HTTPS link")
        if db.execute("INSERT OR IGNORE INTO news VALUES(?,?,?,?)",(key,slot,title,url)).rowcount:
            new.append(key)
    for source in ok | {"feed:"+s for s in checked}:
        db.execute("INSERT OR REPLACE INTO cursors VALUES(?,?)",(source,started))
    db.execute("UPDATE runs SET done=1 WHERE slot=?", (slot,))
    today = db.execute("SELECT id,title,url FROM news WHERE slot LIKE ? ORDER BY rowid", (slot[:10]+"%",)).fetchall()
    db.execute("DELETE FROM runs WHERE started<?",(started-30*DAY,))
    db.execute("DELETE FROM news WHERE slot<?",(stamp(started-90*DAY)[:10],))
    db.execute("CREATE TABLE IF NOT EXISTS stats(started INTEGER PRIMARY KEY, fresh INTEGER, duplicates INTEGER, failed TEXT)")
    retry = sorted(set(SOURCES)-ok)
    db.execute("INSERT INTO stats VALUES(?,?,?,?)",
               (started,len(new),len(payload["items"])-len(new),json.dumps(retry)))
    db.execute("DELETE FROM stats WHERE started<=?", (started-7*DAY,))
    rows = db.execute("SELECT fresh,duplicates,failed FROM stats").fetchall()
    review = dict(runs=len(rows), fresh=sum(r[0] for r in rows), duplicates=sum(r[1] for r in rows),
                  failures={s:sum(s in json.loads(r[2]) for r in rows) for s in SOURCES},
                  pending=watch["miss"])
    return dict(new=new, retry=retry, retry_sources=retry_sources, today=today, review_7d=review)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["begin","finish","preview","feedback"])
    parser.add_argument("--times",nargs="+",default=["08:00","13:00","17:00"])
    parser.add_argument("--window",action="append",nargs=3,type=int,default=[],
                        metavar=("MINUTES","USED_PERCENT","RESET_UNIX_OR_0"))
    args = parser.parse_args()
    home = Path(os.getenv("CODEX_HOME") or Path.home()/".codex")
    path = home.expanduser().resolve()/"maintenance-state"/"ai-frontier"/"history.sqlite"
    preview = args.action=="preview"
    if not preview:
        path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    with sqlite3.connect(":memory:" if preview else path,timeout=10) as db:
        if preview and path.exists():
            with sqlite3.connect(path.as_uri()+"?mode=ro",uri=True) as original:
                original.backup(db)
        if args.action=="feedback":
            result = feedback(db,json.load(sys.stdin.buffer))
        elif args.action=="finish":
            result = finish(db,json.load(sys.stdin.buffer))
        else:
            result = begin(db,int(datetime.now(BJ).timestamp()),args.times,args.window,preview)
    print(json.dumps(result,ensure_ascii=False))


if __name__=="__main__":
    main()
