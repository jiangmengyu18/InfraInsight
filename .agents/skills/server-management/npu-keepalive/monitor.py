"""NPU keepalive host monitor."""
import concurrent.futures
import json
import logging
import os
from pathlib import Path
import re
import signal
import subprocess as sp
import sys
import threading
import time
import uuid
import settings
import control
from util import Governor

ROOT = Path(__file__).resolve().parent
stop = threading.Event()
log = logging.getLogger("npu-keepalive")


def configure(cfg, model):
    global CARDS, INTERVAL, WINDOW, PORT, K, MODEL, INVENTORY, M
    M = cfg['monitor']
    K, MODEL = cfg["keepalive"], model
    INVENTORY = cfg["device"]
    CARDS = tuple(INVENTORY["device_ids"])
    INTERVAL = cfg["monitor"]["interval"]
    WINDOW = cfg["monitor"]["idle_threshold"]
    PORT = K["port"]


def capture(argv, timeout=30):
    return sp.check_output(argv, text=True, stderr=sp.STDOUT, timeout=timeout)


def core_usage(card):
    args = ["npu-smi", "info", "-i", str(card), "-t"]
    usage = capture(args + ["usages"], 8)
    values = re.findall(r"^\s*Aicore Usage Rate\(%\)\s*:\s*(\d+)\s*$", usage, re.M)
    if len(values) != 1 or int(values[0]) > 100:
        raise ValueError(f"Missing AI Core counter for card {card}")
    return int(values[0])


def probe(card):
    proc = capture(["npu-smi", "info", "-i", str(card), "-t", "proc-mem"], 8)
    pids = tuple(sorted(set(map(int, re.findall(r"Process id:\s*(\d+)", proc)))))
    if not pids and "No process in device." not in proc:
        raise ValueError(f"Unknown process table on card {card}")
    return (0 if pids else core_usage(card)), pids


def coord(action, **kwargs):
    request = dict(action=action, **kwargs)
    if action != "status":
        request["coordination_epoch"] = epoch
    ans = json.loads(capture(["python3", K["coordinator"], json.dumps(request)], 90))
    if ans.get("error"):
        raise RuntimeError(ans["error"])
    return ans


def observation():
    with concurrent.futures.ThreadPoolExecutor(len(CARDS)) as pool:
        samples = list(pool.map(probe, CARDS))
    return all(util == 0 and not pids for util,pids in samples) and not reserved(), tuple(pids for _,pids in samples)


def reserved():
    snapshot = coord("status", no_probe=True, event_limit=1)
    return any(t["state"] in ("granted", "starting", "active", "orphaned_busy") and
                   set(t.get("granted_devices") or ()).intersection(CARDS) for t in snapshot["tasks"])

def batch():
    """Reject incomplete snapshots. Detailed per-card probes still guard admission."""
    raw = capture(["npu-smi", "info"], 12)
    per_card = {}
    occupancy = {}
    current = None
    for line in raw.splitlines():
        cols = [s.strip() for s in line.split("|")[1:-1]]
        if len(cols) == 4 and cols[0].isdigit() and cols[2] == "OK":
            current = int(cols[0])
        elif len(cols) == 4 and current is not None and not cols[0]:
            value = int(cols[3].split()[0])
            if not 0 <= value <= 100:
                raise ValueError("bad utilization")
            per_card[current] = value
            current = None
        elif len(cols) == 5 and cols[0].isdigit() and cols[1].isdigit():
            occupancy.setdefault(int(cols[0]), []).append(int(cols[1]))
        elif match := re.search(r"No running processes found in NPU (\d+)", line):
            occupancy.setdefault(int(match[1]), [])
    return [per_card[i] for i in CARDS], tuple(tuple(occupancy[i]) for i in CARDS)


def observe_idle():
    try:
        values, pids = batch()
        if any(values) or any(pids):
            return False,pids
    except (KeyError,ValueError,IndexError,sp.SubprocessError):
        return observation()
    return not reserved(),pids


def publish(phase, **details):
    control.write("runtime.json",dict(ts=time.time(),version=4,monitor=os.getpid(),
                  phase=phase,model=K["model"],container=K["container"],
                  cards=CARDS,window=WINDOW,**details))


def receive(pipe, progress):
    for raw in pipe:
        if raw.startswith(b"KEEPALIVE "):
            try:
                event=json.loads(raw[10:])
                if isinstance(event,dict) and type(event.get("completed")) is int:
                    progress.update(event,received=time.time())
            except (ValueError,TypeError):
                continue


def fault(progress, started, now):
    if not progress:
        return "startup-timeout" if now-started > M.get("startup_timeout",900)+30 else None
    if now-(progress.get("last_ok") or progress.get("ready",now)) > M.get("stall_timeout",300):
        return "no-success"
    return None


def snapshot_key():
    return tuple((str(p),p.stat().st_mtime_ns,p.stat().st_size) for p in
                 [ROOT/"config.yaml",*sorted((ROOT/"models").glob("*.yaml"))])


def retry_wait(failures):
    return min(WINDOW, M.get("fault_retry",60)*2**min(max(0,failures-1),5)) if failures else WINDOW


def choose(cfg,failures):
    errors=[]
    choices = list(settings.candidates(cfg,ROOT))
    start = min(failures//2,len(choices)-1)
    for candidate,model in choices[start:]+choices[:start]:
        try:
            settings.preflight(candidate, model)
            return candidate,model
        except (ValueError,sp.SubprocessError,OSError) as exc:
            errors.append((candidate["keepalive"]["model"],type(exc).__name__))
    raise ValueError("No ready profile: "+str(errors))



class ZeroWindow:
    def __init__(self):
        self.start = self.last = self.identity = None

    def elapsed(self, zero, identity, now):
        if not zero or self.identity != identity or self.last is None or now - self.last > 3 * INTERVAL:
            self.start = None
        self.identity, self.last = identity, now
        if zero and self.start is None:
            self.start = now
        return now - self.start if zero else 0


class PendingRelease:
    """Only retry our own completed session with its original fence and epoch."""
    def __init__(self):
        self.task = None
        self.due = 0
        self.delay = 15

    def finish(self, task, fence):
        self.task, self.fence = task, fence
        self.due, self.delay = 0, 15
        self.poll()

    def poll(self):
        if self.task is None:
            return True
        if time.monotonic() < self.due:
            return False
        try:
            if self.due:
                snapshot = coord("status", task_id=self.task, no_probe=True, event_limit=1)
                row, = snapshot["tasks"]
                if snapshot["coordination_epoch"] != epoch or row["task_id"] != self.task:
                    raise ValueError("Lease identity changed")
                if row["state"] == "released":
                    self.task = None
                    return True
                if (row["state"] not in ("active", "orphaned_busy", "starting")
                        or row["agent_id"] != "npu-keepalive-monitor"
                        or row["fence_token"] != self.fence
                        or set(row["granted_devices"]) != set(CARDS)
                        or row["granted_service_port"] != PORT
                        or row["pid"] not in (None, os.getpid())):
                    raise ValueError("Lease ownership changed")
                with concurrent.futures.ThreadPoolExecutor(len(CARDS)) as pool:
                    if any(util or pids for util, pids in pool.map(probe, CARDS)):
                        self.due = time.monotonic() + 60
                        log.info("Release pending for %s; cards busy", self.task)
                        return False
            result = coord("release", task_id=self.task, fence_token=self.fence,
                           completion_confirmed=True)
            if result["status"] == "released":
                log.info("Released idle lease %s", self.task)
                self.task = None
                return True
            reason = result["status"]
        except Exception as exc:
            reason = type(exc).__name__
        log.warning("Pending release %s (%s); retry in %ds", self.task, reason, self.delay)
        self.due = time.monotonic() + self.delay
        self.delay = min(300, self.delay * 2)
        return False


pending = PendingRelease()


def worker_tree(pid, worker):
    """Only consult process lineage. Never signal a process discovered here."""
    try:
        for _ in range(32):
            if pid == 1:
                return False
            if pid <= 0:
                break
            proc = Path("/proc") / str(pid)
            argv = (proc/"cmdline").read_bytes().split(b"\0")
            if worker.encode() in argv and b"worker" in argv:
                return True
            pid = int((proc/"stat").read_text().rsplit(")",1)[1].split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def competing_load(cards, worker):
    try:
        _, groups = batch()
        if cards != tuple(CARDS):
            return None
        return {pid for group in groups for pid in group if worker_tree(pid, worker) is False}
    except (KeyError, ValueError, IndexError, OSError, sp.SubprocessError):
        return None


def session():
    task = "npu-keepalive-" + uuid.uuid4().hex[:12]
    job = None
    outcome = "exit"
    progress = {}
    meter = Governor(CARDS,M['utilization'])
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    check, previous, due = None, set(), 0
    fence = None
    try:
        admission = coord("submit-acquire-preflight", task_id=task, agent_id="npu-keepalive-monitor",
                          devices=list(CARDS), preemptible=True, service_port=PORT,
                          service_ports=[PORT], estimated_duration_seconds=3600)
        lease = admission["task"]
        if lease["state"] != "starting":
            log.info("Admission deferred: %s", lease["state"])
            return
        fence = lease["fence_token"]
        # Activate first. The worker's stdin only receives a keepalive while this
        # monitor owns the lease. EOF/timeout makes the worker stop its own group.
        coord("activate", task_id=task, fence_token=fence, pid=os.getpid(), heartbeat_ttl_seconds=180)
        if stop.is_set() or control.state() != "auto":
            return "held"
        env = dict(CASES=json.dumps(K["case_tags"]),STARTUP=M.get("startup_timeout",900), PORT=PORT, CLIENTS=K["clients"], PROMPTS=K["prompts"],
                   SOURCE=MODEL["source"], OVERLAY=MODEL.get("overlay", ""),
                   MODEL=MODEL["model"], CONFIG=MODEL["config"],
                   OPTIONS=json.dumps(MODEL["options"]))
        argv = ["docker", "exec", "-i", "-e", "ASCEND_RT_VISIBLE_DEVICES=" + ",".join(map(str, CARDS)),
                "-e", "VLLM_WORKER_MULTIPROC_METHOD=spawn"]
        for key, value in env.items():
            argv.extend(["-e", f"KEEPALIVE_{key}={value}"])
        shell = 'source /usr/local/Ascend/ascend-toolkit/set_env.sh && cd "$KEEPALIVE_SOURCE" && export PYTHONPATH="$PWD:${KEEPALIVE_OVERLAY}:$PYTHONPATH" && exec python3 -u "$1" worker'
        log.info("Starting owned session on %s", CARDS)
        job = sp.Popen(argv + [K["container"], "bash", "-c", shell, "keepalive", K["worker"]], stdin=sp.PIPE, stdout=sp.PIPE)
        threading.Thread(target=receive,args=(job.stdout,progress),daemon=True).start()
        started=time.time()
        publish("loading",task=task,started=started)
        next_heartbeat = next_sample = next_log = 0
        last_good=time.monotonic()

        if job.poll() is None and not control.interrupted(task):
            meter.start()
        while job.poll() is None and not stop.is_set():
            if control.interrupted(task):
                outcome = "drain"
                break
            if progress and "ready" not in progress:
                progress["ready"]=time.time()
            problem = fault(progress,started,time.time())
            if problem:
                outcome = "fault"
                log.warning("Model health failure: %s",problem)
                break
            if time.monotonic() >= next_heartbeat:
                coord("heartbeat", task_id=task, fence_token=fence, heartbeat_ttl_seconds=180)
                next_heartbeat = time.monotonic() + 45
            now=time.monotonic()
            # Keep the permit heartbeat independent of the slow device query.
            if check is not None and check.done():
                other = check.result()
                if other and other.intersection(previous):
                    log.info("Competing workload detected; draining own session")
                    outcome = "drain"
                    break
                previous = other or set()
                check = None
                due = now + (2 if previous else 10)
            if check is None and now >= due:
                check = pool.submit(competing_load, tuple(CARDS), K["worker"])
            status=meter.get(now)
            if status["fresh"]:
                last_good=now
            elif now-last_good>12:
                log.error("No valid NPU Util samples; ending workload")
                outcome="fault"
                break
            job.stdin.write(b"run\n" if status["permit"] else b"hold\n")
            job.stdin.flush()
            if now >= next_sample:
                missing=[]
                if status.get("complete") and max(status["averages"])>10:
                    missing=[i for i,v in zip(CARDS,status["averages"]) if v<1]
                publish("running" if progress.get("completed") else "loading",task=task,
                        started=started,metrics=dict(progress),governor=status,missing=missing,
                        case_set=K["case_set"],target=M["utilization"]["target"],limit=M["utilization"]["limit"])
                next_sample=now+5
            if now>=next_log:
                log.info("NPU Util 60s cards=%s means=%s full=%s breaches=%s completed=%s",CARDS,
                         status.get("averages"),status.get("complete"),status.get("breaches"),progress.get("completed",0))
                next_log=now+60
            stop.wait(0.4)
    except BrokenPipeError:
        log.info("Worker disconnected; applying normal idle window")
    finally:
        pool.shutdown(wait=False)
        meter.close()
        if job is not None:
            try:
                job.stdin.close()
            except BrokenPipeError:
                pass
            while True:
                try:
                    code=job.wait(timeout=150)
                    break
                except sp.TimeoutExpired:
                    publish("draining",task=task)
                    log.warning("Waiting for owned worker to exit; lease cannot be released yet")
            if code == 75 and outcome == "exit":
                outcome="fault"
        if fence is None:
            coord("cancel", task_id=task)
        else:
            pending.finish(task, fence)
    return outcome


def watch():
    import fcntl
    global epoch
    lock = (ROOT / "watch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    epoch = coord("status", no_probe=True, event_limit=1)["coordination_epoch"]
    log.info("Idle monitor v4 cards=%s window=%ds poll=%ds", CARDS, WINDOW, INTERVAL)
    window = ZeroWindow()
    last_report = failures = next_refresh = 0
    last_state = key = rev = None
    while not stop.is_set():
        delay = INTERVAL
        try:
            if not pending.poll():
                publish("releasing", task=pending.task)
                window = ZeroWindow()
                stop.wait(5)
                continue
            ctl = control.read("control.json")
            mode = control.state(ctl=ctl)
            revision = ctl.get("revision")
            if revision != rev:
                rev = revision
                window = ZeroWindow()
                failures = 0
            if mode != "auto":
                if last_state != mode:
                    log.info("Control mode %s",mode)
                if last_state != mode or time.monotonic() >= next_refresh:
                    publish(mode)
                    next_refresh = time.monotonic()+15
                last_state = mode
                window = ZeroWindow()
                stop.wait(5)
                continue
            newkey = snapshot_key()
            if key != newkey:
                cfg, model = settings.load(ROOT/"config.yaml")
                if cfg["keepalive"]["coordinator"] != K["coordinator"]:
                    raise ValueError("Coordinator changes require a supervised restart")
                configure(cfg,model)
                key = newkey
                window = ZeroWindow()
                failures = 0
                log.info("Applied idle configuration: %s, cards %s", K["model"], CARDS)
            zero, occupants = observe_idle()
            now = time.monotonic()
            elapsed = window.elapsed(zero, occupants, now)
            state = "idle" if zero else "busy"
            if not zero:
                failures = 0
                delay = M.get("busy_interval",30)
            target = retry_wait(failures)
            if state != last_state or now-last_report >= 60:
                log.info("Zero-core window %ds/%ds on cards %s; state=%s",int(elapsed),target,CARDS,state)
                last_report, last_state = now,state
            publish(state,elapsed=int(elapsed),threshold=target,failures=failures)
            if zero and elapsed >= target and not stop.is_set():
                if settings.discover() != INVENTORY:
                    raise ValueError("Inventory changed; admission blocked")
                try:
                    candidate,model = choose(cfg,failures)
                except ValueError:
                    failures += 1
                    raise
                if (control.state() != "auto" or snapshot_key()!=key or
                        control.read("control.json").get("revision") != rev or not observation()[0]):
                    window = ZeroWindow()
                    continue
                configure(candidate,model)
                try:
                    outcome = session()
                finally:
                    configure(cfg, settings.validate(cfg,settings.identity(),INVENTORY,ROOT))
                failures = failures+1 if outcome=="fault" else 0
                log.info("Session ended: %s; fresh idle check required", outcome)
                window = ZeroWindow()
                last_state = None
                delay = 0
        except Exception as exc:
            window = ZeroWindow()
            publish("error",error=type(exc).__name__)
            log.error("Watch cycle failed: %s; fresh idle window required",type(exc).__name__)
        stop.wait(delay)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if sys.argv[1:] != ["watch"]:
        raise SystemExit("Expected watch")
    configure(*settings.load(ROOT / "config.yaml"))
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    watch()
