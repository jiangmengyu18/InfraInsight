"""Read-only independent NPU Util sample verification. Does not start or stop workloads."""
import argparse
from collections import deque
import json
from pathlib import Path
import re
import signal
import subprocess
import time
import settings

def check(stream, cards, limit, target, count):
    values={}
    rows=deque(maxlen=60)
    means=[]
    previous=None
    for line in stream:
        match=re.fullmatch(r"\s*(\d+)\s+(\d+)\s*",line)
        if not match:
            continue
        card,value=map(int,match.groups())
        if card not in cards:
            continue
        if card in values or value>100:
            raise ValueError("unreliable device sample")
        values[card]=value
        if len(values)!=len(cards):
            continue
        now=time.monotonic()
        if previous is not None and now-previous>2.5:
            raise RuntimeError("sampling gap")
        previous=now
        rows.append(tuple(values[i] for i in cards))
        values.clear()
        if len(rows)==60:
            means.append([sum(x)/60 for x in zip(*rows)])
        if len(means)>=count:
            peaks=[max(x) for x in zip(*means)]
            print(json.dumps(dict(cards=cards,windows=len(means),target=target,limit=limit,
                                  last=[round(v,2) for v in means[-1]],
                                  peak=[round(v,2) for v in peaks],
                                  mean=[round(sum(x)/len(x),2) for x in zip(*means)],
                                  breaches=sum(max(x)>=limit for x in means))))
            return max(peaks)<limit
    raise RuntimeError("not enough samples")

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--windows",type=int,default=61)
    a=ap.parse_args()
    if not 1<=a.windows<=3600:
        ap.error("1..3600 windows")
    cfg,_=settings.load(Path(__file__).with_name("config.yaml"))
    u=cfg["monitor"]["utilization"]
    def timeout(*args):
        raise TimeoutError("sampling deadline")
    signal.signal(signal.SIGALRM,timeout)
    signal.alarm(a.windows+100)
    p=subprocess.Popen(["stdbuf","-oL","npu-smi","info","watch","-s","n","-d","1"],stdout=subprocess.PIPE,text=True)
    try:
        ok=check(p.stdout,cfg["device"]["device_ids"],u["limit"],u["target"],a.windows)
    finally:
        signal.alarm(0)
        p.terminate()
        try:
            p.wait(4)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    raise SystemExit(0 if ok else 1)
