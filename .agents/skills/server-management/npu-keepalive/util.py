"""Per-physical-card rolling NPU Util governor; no AI Core substitution."""
from collections import deque
import re
import subprocess as sp
import threading
import time


class Governor:
    def __init__(self,cards,limits):
        self.cards = tuple(cards)
        self.target = limits["target"]
        self.limit = limits["limit"]
        self.seconds = limits["window"]
        self.guard = limits["guard"]
        self.samples = deque()
        self.lock = threading.Lock()
        self.latest = None
        self.open = False
        self.valid = 0
        self.breaches = 0
        self.peak = [0.0]*len(cards)
        self.process = None

    def update(self, now, row):
        if len(row)!=len(self.cards) or any(v<0 or v>100 for v in row):
            raise ValueError("invalid NPU utilization")
        with self.lock:
            if self.samples and now-self.samples[-1][0]>2.8:
                self.samples.clear()
                self.open = False
            self.samples.append((now,tuple(row)))
            boundary=now-self.seconds
            while len(self.samples)>1 and self.samples[1][0]<=boundary:
                self.samples.popleft()
            # Each reading represents the interval ending at its timestamp.
            total=[0.0]*len(row)
            prev=max(boundary,self.samples[0][0]-1)
            duration=now-prev
            for t,values in self.samples:
                dt=max(0,t-prev)
                for i,v in enumerate(values):
                    total[i]+=v*dt
                prev=max(prev,t)
            means=[v/duration for v in total]
            full=duration>=self.seconds-0.001 and len(self.samples)>=self.seconds*0.85
            highest=max(means)
            if full:
                self.valid+=1
                self.peak=[max(a,b) for a,b in zip(self.peak,means)]
                self.breaches+=int(highest>=self.limit)
            # Small hysteresis and headroom for an already dispatched request.
            recent=list(self.samples)[-10:]
            short=max(sum(v)/len(v) for v in zip(*(x[1] for x in recent)))
            if highest >= min(self.target+1,self.limit-self.guard) or (len(recent)==10 and short>=self.target+6):
                self.open=False
            elif highest <= self.target-1 and short<=self.target:
                self.open=True
            self.latest=dict(ts=now,util=list(row),averages=[round(v,2) for v in means],
                             complete=full,seconds=round(duration,1),samples=len(self.samples),
                             windows=self.valid,breaches=self.breaches,
                             maximum=[round(v,2) for v in self.peak])

    def get(self,now):
        with self.lock:
            data=dict(self.latest or {})
            fresh=bool(data) and 0 <= now-data["ts"] <= 2.8
            data["fresh"]=fresh
            data["permit"]=bool(fresh and self.open)
            return data

    def stream(self):
        values={}
        for line in self.process.stdout:
            match=re.fullmatch(r"\s*(\d+)\s+(\d+)\s*",line)
            if not match:
                continue
            card,value=map(int,match.groups())
            if card not in self.cards:
                continue
            if card in values:
                values.clear()
            values[card]=value
            if len(values)==len(self.cards):
                self.update(time.monotonic(),[values[i] for i in self.cards])
                values.clear()

    def start(self):
        self.process=sp.Popen(["stdbuf","-oL","npu-smi","info","watch","-s","n","-d","1"],
                              stdout=sp.PIPE,text=True)
        self.thread=threading.Thread(target=self.stream,daemon=True)
        self.thread.start()

    def close(self):
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(timeout=4)
            except sp.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.thread.join(timeout=2)
