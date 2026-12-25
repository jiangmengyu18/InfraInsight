"""Image inference workload controlled by the host monitor."""
import asyncio
import concurrent.futures
import itertools
import json
import logging
import mimetypes
import os
from pathlib import Path
import re
import signal
import socket
import subprocess as sp
import sys
import threading
import time
import uuid
PORT = int(os.environ.get("KEEPALIVE_PORT", "18864"))
OPTIONS = json.loads(os.environ.get("KEEPALIVE_OPTIONS", "{}"))
ROOT = Path(__file__).resolve().parent
stop = threading.Event()
permit_until = 0.0
log = logging.getLogger("npu-keepalive")


def cases(root):
    result = []
    for index, line in enumerate((root / "parity_cases.txt").read_text(encoding="utf-8-sig").splitlines()):
        if line.strip() and not line.lstrip().startswith("#"):
            result.append((f"direct-{index}", line.strip(), [], "1024x1024", 1234 + 1009 * index))
    for line in (root / "edit_cases.jsonl").read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        images = []
        for ref in row["ref_images"]:
            relative = Path(ref).relative_to("prompts")
            image = (root / relative).resolve()
            if not image.is_relative_to(root.resolve()) or not image.is_file():
                raise ValueError(f"Missing reference image for {row['tag']}: {ref}")
            images.append(image)
        w, h = row["target_wh"]
        result.append((row["tag"], row["instruction"], images, f"{w}x{h}", 1234 + 1009 * row["idx"]))
    if not result:
        raise ValueError("Empty test set")
    tags=json.loads(os.environ.get("KEEPALIVE_CASES","null"))
    if tags is not None:
        table={case[0]:case for case in result}
        if not tags or len(table)!=len(result):
            raise ValueError("missing or ambiguous case tags")
        selected=[]
        for spec in tags:
            tag,sep,params=spec.partition("@")
            if tag not in table:
                raise ValueError("unknown case: "+tag)
            _,prompt,refs,size,seed=table[tag]
            steps=OPTIONS.get("steps",4)
            if sep:
                match=re.fullmatch(r"(\d+)x(\d+):(\d+)",params)
                if not match:
                    raise ValueError("expected tag@WIDTHxHEIGHT:STEPS")
                width,height,steps=map(int,match.groups())
                if any(d<256 or d>2048 or d%32 for d in (width,height)) or not 1<=steps<=50:
                    raise ValueError("invalid case dimensions or steps")
                size=f"{width}x{height}"
            selected.append((spec,prompt,refs,size,seed,steps))
        return selected
    return [(*item,OPTIONS.get("steps",4)) for item in result]


def work(case):
    width,height=map(int,case[3].split("x"))
    return width*height*case[5]


class CaseSelector:
    """Preserve YAML ordering, temporarily choose smaller cases after slow requests."""
    def __init__(self, tests):
        self.order=itertools.cycle(tests)
        self.light=itertools.cycle([t for t in tests if work(t)==min(map(work,tests))])
        self.cooldown=0

    def next(self):
        if self.cooldown:
            self.cooldown-=1
            return next(self.light)
        return next(self.order)

    def record(self, seconds):
        if seconds>OPTIONS.get("slow_seconds", 2.5):
            self.cooldown=3


async def serve_load(server, testcases):
    import aiohttp
    base = f"http://127.0.0.1:{PORT}"
    slots = int(os.environ.get("KEEPALIVE_CLIENTS", "4"))
    if not 1 <= slots <= 32:
        raise ValueError("KEEPALIVE_CLIENTS must be 1..32")
    order = CaseSelector(testcases)
    durations={}
    counts = {}
    errors = 0
    last_ok = None
    def emit():
        print("KEEPALIVE " + json.dumps(dict(completed=sum(counts.values()),errors=errors,
                                            last_ok=last_ok,cases=len(counts),by_case=counts,mean_ms={k:round(v/counts[k]) for k,v in durations.items()})), flush=True)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as http:
        deadline = time.monotonic() + int(os.environ.get("KEEPALIVE_STARTUP",900))
        while time.monotonic() < deadline and not stop.is_set() and server.poll() is None:
            try:
                async with http.get(base + "/health", timeout=3) as resp:
                    if resp.status == 200:
                        break
            except (aiohttp.ClientError, asyncio.TimeoutError):
                pass
            await asyncio.sleep(2)
        else:
            if server.poll() is None and not stop.is_set():
                raise TimeoutError("model startup timed out")
            return

        emit()
        async def client():
            nonlocal last_ok,errors
            while True:
                while time.monotonic() >= permit_until:
                    if stop.is_set():
                        return
                    await asyncio.sleep(0.08)
                tag, prompt, refs, size, seed, steps = order.next()
                fields = dict(prompt=prompt, size=size, seed=seed, guidance_scale=OPTIONS.get("guidance", 1.0),
                              num_inference_steps=steps)
                if refs:
                    data = aiohttp.FormData()
                    if OPTIONS.get("system_prompt"):
                        fields["sys_type"] = OPTIONS["system_prompt"]
                    for key, value in fields.items():
                        data.add_field(key, str(value))
                    for path in refs:
                        data.add_field("image", path.read_bytes(), filename=path.name,
                                       content_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream")
                    req = http.post(base + "/v1/images/edits", data=data)
                else:
                    if OPTIONS.get("system_prompt"):
                        fields["use_system_prompt"] = OPTIONS["system_prompt"]
                    req = http.post(base + "/v1/images/generations", json=fields)
                try:
                    began=time.monotonic()
                    async with req as resp:
                        if resp.status != 200:
                            raise RuntimeError(f"HTTP {resp.status}: {(await resp.content.read(300))!r}")
                        payload = await resp.json()
                        if not payload.get("data") or not payload["data"][0].get("b64_json"):
                            raise RuntimeError("Image missing from response")
                        del payload
                        if tag not in counts:
                            log.info("First success: %s", tag)
                    latency=time.monotonic()-began
                    order.record(latency)
                    durations[tag]=durations.get(tag,0)+latency*1000
                    counts[tag] = counts.get(tag, 0) + 1
                    last_ok = time.time()
                except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError, ValueError) as exc:
                    order.record(10)
                    errors += 1
                    if errors in (1, 5) or errors % 50 == 0:
                        log.warning("Case %s failed: %s; errors=%d", tag, type(exc).__name__, errors)
                    await asyncio.sleep(3)

        clients = [asyncio.create_task(client()) for _ in range(slots)]
        try:
            tick = 0
            while not stop.is_set() and server.poll() is None:
                for c in clients:
                    if c.done():
                        c.result()
                if tick % 5 == 0:
                    emit()
                if tick % 30 == 0:
                    log.info("Completed requests: %d", sum(counts.values()))
                tick += 1
                await asyncio.sleep(2)
        finally:
            for c in clients:
                c.cancel()
            await asyncio.gather(*clients, return_exceptions=True)


def worker():
    import select
    os.environ["TASK_QUEUE_ENABLE"]="2"
    os.environ["OMP_NUM_THREADS"]="1"
    testcases = cases(Path(os.environ["KEEPALIVE_PROMPTS"]))
    def keepalive():
        global permit_until
        while select.select([sys.stdin],[],[],15)[0]:
            cmd=sys.stdin.readline().strip()
            if cmd not in ("hold","run"):
                break
            permit_until = time.monotonic()+1.5 if cmd=="run" else 0.0
        stop.set()
    threading.Thread(target=keepalive, daemon=True).start()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", PORT))
    argv = ["vllm", "serve", os.environ["KEEPALIVE_MODEL"], "--omni", "--host", "127.0.0.1",
            "--port", str(PORT), "--trust-remote-code", "--dtype", "bfloat16",
            "--deploy-config", os.environ["KEEPALIVE_CONFIG"], "--disable-uvicorn-access-log"]
    argv.extend(OPTIONS.get("serve_args", []))
    log.info("Serving %d cases", len(testcases))
    server = sp.Popen(argv, start_new_session=True, stdout=sys.stderr)
    try:
        asyncio.run(serve_load(server, testcases))
    except TimeoutError:
        log.error("Model readiness deadline exceeded")
        raise SystemExit(75)
    finally:
        try:
            os.killpg(server.pid, signal.SIGTERM)
            server.wait(timeout=60)
        except sp.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait()
        except ProcessLookupError:
            pass


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    if sys.argv[1:] == ["worker"]:
        worker()
    elif len(sys.argv) == 3 and sys.argv[1] == "cases":
        print([case[0] for case in cases(Path(sys.argv[2]))])
    else:
        raise SystemExit("Expected worker or cases DIRECTORY")
