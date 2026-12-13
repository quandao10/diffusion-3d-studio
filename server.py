"""Interactive Diffusion-Based 3D Generation Studio - GPU server.

Serves the web studio (web/) and runs real DreamGaussian jobs. A scheduler watches the GPUs of every lab server in
HOSTS (nvidia-smi over ssh; the repo and conda env are on the shared filesystem) and sends each queued job to the best
GPU that can fit it: enough free memory for one job (GPU_NEED_MB), not already running one of our jobs, least busy and
emptiest first. Jobs on other servers run over ssh. GPUs may be shared with other people's processes
(GPU_MODE=exclusive restores the old rule: only GPUs with no process of anyone on them); when every GPU is busy, jobs wait in a FIFO queue and the visitor sees their place in line.

  POST /api/generate        enqueue text -> 3D (scripts/train_logged.py)           -> {id, position}
  GET  /api/jobs/{id}        status / queue position / GPU / live progress / log tail / finished run
  GET  /api/jobs/{id}/metrics?since=n   per-step metrics of a job
  GET  /api/queue            anonymous queue + GPU-pool summary (no prompts)
  POST /api/benchmark        CUDA rasterizer stress test (admin only)
  GET  /api/runs             curated gallery (results/<name>/summary.json)
  GET  /api/system           GPU pool snapshot (cached nvidia-smi)
  GET  /api/config           limits + whether the caller is admin
  POST /api/judge_photos     Beta photo shoot: CLIP judge (CPU) scores 1-3 player-rendered photos (not recorded)
  POST /api/rounds           end of a Challenge round: photos (or auto verdict) -> points, stored in run/studio.db
  GET  /api/leaderboard      top players by points
  POST /api/telemetry, /api/survey   playtest mode (?playtest=ID): UI events, FPS, errors, post-play questionnaire
  POST /api/runs/{name}/hide owner-only gallery moderation

Admin = a request from localhost that did not come through the tunnel (no CF-Connecting-IP header), e.g. the owner
via `ssh -L`. Public visitors (PUBLIC=1): PER_IP_TOTAL generations (default 1) per PER_IP_WINDOW_S (default 24 h),
keyed by a salted hash of the IP; one active job at a time; prompt filter; capped settings; no mesh export. Their
outputs go to results/public/<id>/ (only shown to them, pruned to the newest KEEP_PUBLIC after PRUNE_MIN_AGE_S).

Usage:  PUBLIC=1 python server.py --port 8549      (binds 127.0.0.1; scripts/serve_public.sh adds the tunnel)
        GPUS=4,5,6,7 restricts the pool; MAX_PARALLEL=n caps simultaneous jobs (0 = every usable GPU)
        GPU_MODE=share (default) | exclusive; GPU_NEED_MB=12000 free memory a GPU needs in share mode
        HOSTS=corfu,hermes,homer,achilleas,dionysos (HOST_DOMAIN=.cs.rutgers.edu); GPUS entries may be "host:index"
"""
import argparse
import collections
import hashlib
import json
import os
import re
import secrets
import shlex
import unicodedata
import shutil
import subprocess
import sys
import threading
import time

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import store

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")
PUBLIC_DIR = os.path.join(RESULTS, "public")
EVIDENCE = os.path.join(ROOT, "evidence")
RUN = os.path.join(ROOT, "run")
WEB = os.path.join(ROOT, os.environ.get("WEB_DIR", "web"))   # the web client (WEB_DIR=web_dev to test changes beside the live site)
PUBLIC = os.environ.get("PUBLIC", "0") == "1"

GPUS = set(os.environ["GPUS"].split(",")) if os.environ.get("GPUS") else None  # "3" (any host) or "corfu:3"; None = all
HOSTS = [h.strip() for h in os.environ.get("HOSTS", "corfu,hermes,homer,achilleas,dionysos").split(",") if h.strip()]
HOST_DOMAIN = os.environ.get("HOST_DOMAIN", ".cs.rutgers.edu")
LOCAL = os.uname().nodename.split(".")[0]
CONDA_ENV_DIR = os.path.dirname(os.path.dirname(sys.executable))          # .../miniconda3/envs/dreamgaussian
CONDA_SH = os.environ.get("CONDA_SH", os.path.join(os.path.dirname(os.path.dirname(CONDA_ENV_DIR)), "etc", "profile.d", "conda.sh"))
POLL_S = float(os.environ.get("GPU_POLL_S", 5))                             # how often every server's GPUs are re-read
MAX_PARALLEL = int(os.environ.get("MAX_PARALLEL", 0))  # simultaneous jobs (0 = one per usable GPU, live)
GPU_MODE = os.environ.get("GPU_MODE", "share")            # share: any GPU with GPU_NEED_MB free; exclusive: empty GPUs only
GPU_NEED_MB = int(os.environ.get("GPU_NEED_MB", 12000))   # share mode: free memory one job needs (MVDream peaks ~11 GB)
GPU_FREE_MB = int(os.environ.get("GPU_FREE_MB", 1000))    # exclusive mode: a GPU counts as idle below this memory use ...
GPU_FREE_UTIL = int(os.environ.get("GPU_FREE_UTIL", 10))  # ... and this utilisation (%)

PROMPT_MAX = 120
PUBLIC_ITERS = (100, 500)
PUBLIC_CFG = (1.0, 150.0)
QUEUE_MAX = int(os.environ.get("QUEUE_MAX", 20))
PER_IP_TOTAL = int(os.environ.get("PER_IP_TOTAL", 0))  # generations per visitor per window (0 = unlimited)
PER_IP_WINDOW_S = int(os.environ.get("PER_IP_WINDOW_S", 86400))
KEEP_PUBLIC = int(os.environ.get("KEEP_PUBLIC", 150))  # community gallery size (~25 MB per model)
PRUNE_MIN_AGE_S = int(os.environ.get("PRUNE_MIN_AGE_S", 3600))  # never delete a visitor's run younger than this
JOB_TIMEOUT_S = 900
STALL_S = int(os.environ.get("STALL_S", 300))  # a running job whose log is silent this long is killed (watchdog)
_bl = os.path.join(ROOT, "configs", "blocklist.txt")
BLOCKLIST = [w.strip().lower() for w in open(_bl) if w.strip() and not w.startswith("#")] if os.path.exists(_bl) else []

app = FastAPI(title="Diffusion 3D Studio")
cond = threading.Condition()
jobs = {}                      # id -> job dict
queue = collections.deque()    # ids waiting for a GPU
running = {}                   # job id -> GPU index

os.makedirs(RUN, exist_ok=True)
VISITORS = os.path.join(RUN, "visitors.json")  # salted IP hash -> submit timestamps (survives restarts)
SALT_FILE = os.path.join(RUN, "salt")
if not os.path.exists(SALT_FILE):
    with open(SALT_FILE, "w") as f:
        f.write(secrets.token_hex(16))
SALT = open(SALT_FILE).read().strip()
try:
    history = collections.defaultdict(list, json.load(open(VISITORS)))
except (FileNotFoundError, json.JSONDecodeError):
    history = collections.defaultdict(list)


# ------------------------------------------------------------------ helpers
def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:40] or "run"


def caller(request: Request):
    """(ip, is_admin). Through cloudflared every request carries CF-Connecting-IP."""
    host = request.client.host if request.client else ""
    cf = request.headers.get("cf-connecting-ip")
    if host in ("127.0.0.1", "::1") and not cf:
        return "local", True
    return cf or request.headers.get("x-forwarded-for", host).split(",")[0].strip(), False


def visitor_key(ip):
    return hashlib.sha256((SALT + ip).encode()).hexdigest()[:16]


def tail(path, n=40):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 64_000))
            lines = f.read().decode("utf-8", "replace").replace("\r", "\n").splitlines()
        return [l for l in lines if l.strip()][-n:]
    except FileNotFoundError:
        return []


_HIDE = sorted({p for p in (ROOT, sys.prefix, os.path.expanduser("~")) if len(p) > 1}, key=len, reverse=True)


def scrub(lines):
    """Hide server filesystem paths from public visitors' log view."""
    out = []
    for l in lines:
        for p in _HIDE:
            l = l.replace(p, "…")
        out.append(l)
    return out


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def position(jid):
    try:
        return list(queue).index(jid) + 1
    except ValueError:
        return 0


# ------------------------------------------------------------------ GPU pool (all servers)
_gpu_cache = {"t": 0.0, "rows": [], "hosts": {}}
_gpu_lock = threading.Lock()
_poll_now = threading.Event()
_polled = threading.Event()


def ssh_cmd(host, remote):
    """ssh argv for a command on another lab server (no banner, never prompts)."""
    return ["ssh", "-q", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-o", "ServerAliveInterval=30",
            host + HOST_DOMAIN, remote]


def _query_host(host):
    """GPUs of one server from `nvidia-smi -q -x` (incl. every process on each GPU). Raises if the server is unreachable."""
    import xml.etree.ElementTree as ET
    num = lambda s: int(float(s.split()[0])) if s and s.split()[0].replace(".", "").isdigit() else 0
    cmd = ["nvidia-smi", "-q", "-x"] if host == LOCAL else ssh_cmd(host, "nvidia-smi -q -x")
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout
    rows = []
    for i, g in enumerate(ET.fromstring(out).findall("gpu")):  # XML order == nvidia-smi index order
        if GPUS is not None and str(i) not in GPUS and f"{host}:{i}" not in GPUS:
            continue
        procs = g.findall("processes/process_info")
        rows.append(dict(key=f"{host}:{i}", host=host, index=i, name=g.findtext("product_name", "GPU"),
                         mem_used_mb=num(g.findtext("fb_memory_usage/used", "0")),
                         mem_total_mb=num(g.findtext("fb_memory_usage/total", "0")),
                         util=num(g.findtext("utilization/gpu_util", "0")),
                         procs=len(procs), proc_types=sorted({p.findtext("type", "?") for p in procs})))
    return rows


def _gpu_poller():
    """Re-read every server's GPUs every POLL_S seconds (in parallel); an unreachable server is shown as offline."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=max(1, len(HOSTS))) as ex:
        while True:
            futs = {h: ex.submit(_query_host, h) for h in HOSTS}
            rows, hosts = [], {}
            for h, f in futs.items():
                try:
                    r = f.result(timeout=30)
                    rows += r
                    hosts[h] = {"online": True}
                except Exception as e:
                    hosts[h] = {"online": False, "error": type(e).__name__}
            with _gpu_lock:
                _gpu_cache.update(t=time.time(), rows=rows, hosts=hosts)
            _polled.set()
            _poll_now.wait(timeout=POLL_S)
            _poll_now.clear()


def gpu_pool():
    """Latest snapshot of the GPUs of every server (one row per GPU, keyed "host:index")."""
    _polled.wait(timeout=40)  # the first poll after start-up
    with _gpu_lock:
        return list(_gpu_cache["rows"])


def gpu_free_mb(g):
    return g["mem_total_mb"] - g["mem_used_mb"]


def gpu_usable(g):
    """Can a new job start on this GPU now? (never one that already runs one of our jobs)"""
    if GPU_MODE == "exclusive":
        return g.get("procs", 0) == 0 and g["mem_used_mb"] < GPU_FREE_MB and g["util"] < GPU_FREE_UTIL
    return gpu_free_mb(g) >= GPU_NEED_MB


GPU_SPEED = [m.strip() for m in os.environ.get("GPU_SPEED", "H100,A100").split(",") if m.strip()]  # fastest first


def gpu_rank(g):
    """Best GPU first: least busy (utilisation in 10 % steps), then the faster model (an A100 optimises a model in
    ~90 s, an RTX A6000 in ~128 s), then the most free memory."""
    speed = next((i for i, m in enumerate(GPU_SPEED) if m in g["name"]), len(GPU_SPEED))
    return (g["util"] // 10, speed, -gpu_free_mb(g))


def idle_gpus():
    """Keys ("host:index") of the GPUs a new job may start on, best first."""
    ours = set(running.values())
    return [g["key"] for g in sorted(gpu_pool(), key=gpu_rank) if g["key"] not in ours and gpu_usable(g)]


# ------------------------------------------------------------------ queue + scheduler
def enqueue(job, ip, admin):
    with cond:
        if not admin:
            key, now = visitor_key(ip), time.time()
            history[key] = [t for t in history[key] if now - t < PER_IP_WINDOW_S]
            sid = job.get("session")
            if not sid:
                raise HTTPException(400, "Missing session - please reload the page.")
            if any(j.get("session") == sid and j["status"] in ("queued", "running") for j in jobs.values()):
                raise HTTPException(429, "You already have a job in progress - wait until it finishes, then you can generate another.")
            if PER_IP_TOTAL and len(history[key]) >= PER_IP_TOTAL:
                n = f"{PER_IP_TOTAL} model" + ("s" if PER_IP_TOTAL > 1 else "")
                raise HTTPException(429, f"Each visitor can generate {n} per {PER_IP_WINDOW_S // 3600} h - "
                                         "thanks for trying the studio! You can still explore the gallery.")
            if len(queue) >= QUEUE_MAX:
                raise HTTPException(503, "The queue is full right now - please try again in a few minutes.")
            history[key].append(now)
            with open(VISITORS, "w") as f:
                json.dump(history, f)
            job["visitor"] = key
        job.update(admin=admin, status="queued", created=time.time(), started=None, ended=None, returncode=None, gpu=None)
        jobs[job["id"]] = job
        queue.append(job["id"])
        cond.notify_all()
        return {"id": job["id"], "position": position(job["id"])}


def scheduler():
    """Dispatch queued jobs FIFO onto usable GPUs (idle_gpus); while jobs wait for a GPU, re-check every 2 s."""
    while True:
        with cond:
            while not queue:
                cond.wait()
            room = (MAX_PARALLEL - len(running)) if MAX_PARALLEL else len(queue)
        free = idle_gpus() if room > 0 else []
        with cond:
            while queue and free and (not MAX_PARALLEL or len(running) < MAX_PARALLEL):
                job = jobs[queue.popleft()]
                gpu = free.pop(0)
                running[job["id"]] = gpu
                job.update(status="running", started=time.time(), gpu=gpu)
                threading.Thread(target=run_job, args=(job, gpu), daemon=True).start()
            if queue:
                cond.wait(timeout=2)  # woken early when a job finishes


class RemoteProc:
    """A job running on another server over ssh. Its pid is written to a file on the shared filesystem, so stopping
    the job (cancel, watchdog, timeout) also stops the remote process, not only the local ssh client."""

    def __init__(self, host, gpu_index, cmd, env, logf, pidfile):
        self.host, self.pidfile = host, pidfile
        exports = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
        script = (f"source {shlex.quote(CONDA_SH)} && conda activate {shlex.quote(CONDA_ENV_DIR)} && cd {shlex.quote(ROOT)}"
                  f" && echo $$ > {shlex.quote(pidfile)} && exec env {exports} " + " ".join(shlex.quote(c) for c in cmd))
        self.p = subprocess.Popen(ssh_cmd(host, "bash -c " + shlex.quote(script)), stdin=subprocess.DEVNULL,
                                  stdout=logf, stderr=subprocess.STDOUT)

    def poll(self):
        return self.p.poll()

    def wait(self, timeout=None):
        return self.p.wait(timeout=timeout)

    def _signal(self, sig):
        try:
            pid = int(open(self.pidfile).read().strip())
        except (OSError, ValueError):
            return
        subprocess.run(ssh_cmd(self.host, f"kill -{sig} {pid}"), capture_output=True, timeout=30)

    def terminate(self):
        self._signal("TERM")

    def kill(self):
        self._signal("KILL")
        self.p.kill()


def run_job(job, gpu):
    rc = -1
    host, index = gpu.split(":")
    pidfile = os.path.join(RUN, "pids", job["id"] + ".pid")
    try:
        os.makedirs(job["out"], exist_ok=True)
        os.makedirs(os.path.dirname(pidfile), exist_ok=True)
        # all weights are in the local HF cache: never block on the Hub (its online check stalled jobs for minutes)
        job_env = dict(CUDA_VISIBLE_DEVICES=index, PYTHONUNBUFFERED="1",
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
        with open(job["log"], "w") as logf:
            logf.write("$ [%s] CUDA_VISIBLE_DEVICES=%s %s\n" % (host, index, " ".join(job["cmd"])))
            logf.flush()
            if host == LOCAL:
                proc = subprocess.Popen(job["cmd"], cwd=ROOT, env=dict(os.environ, **job_env), stdout=logf, stderr=subprocess.STDOUT)
            else:
                proc = RemoteProc(host, index, job["cmd"], job_env, logf, pidfile)
            job["proc"] = proc
            if job.get("cancel"):
                proc.terminate()
            try:
                rc = proc.wait(timeout=JOB_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = proc.wait()
                logf.write(f"\n[server] killed after {JOB_TIMEOUT_S}s timeout\n")
    finally:
        _poll_now.set()  # next dispatch sees a fresh GPU snapshot
        try:
            os.remove(pidfile)
        except OSError:
            pass
        with cond:
            running.pop(job["id"], None)
            status = "cancelled" if job.get("cancel") else ("done" if rc == 0 else "failed")
            if job.get("stalled"):
                job["error"] = "The job stopped making progress and was stopped automatically. Please try again."
            job.update(status=status, returncode=rc, ended=time.time(), proc=None)
            cond.notify_all()
        if job["status"] == "cancelled" and job["kind"] == "generate":
            shutil.rmtree(job["out"], ignore_errors=True)  # partial result: not kept, not in the gallery
        if job["kind"] == "generate" and not job["admin"]:
            prune_public()


def watchdog():
    """Fail jobs that stop making progress (no log output for STALL_S) so nothing hangs forever and the GPU is released."""
    while True:
        time.sleep(15)
        now = time.time()
        for jid in list(running):
            job = jobs.get(jid)
            if not job or not job.get("proc"):
                continue
            try:
                last = os.path.getmtime(job["log"])
            except OSError:
                last = job["started"] or now
            if now - max(last, job["started"] or now) > STALL_S and job["proc"].poll() is None:
                job["stalled"] = True
                with open(job["log"], "a") as f:
                    f.write(f"\n[server] no progress for {STALL_S}s - job stopped by the watchdog\n")
                job["proc"].terminate()


def prune_public():
    if not os.path.isdir(PUBLIC_DIR):
        return
    active = {j["name"] for j in jobs.values() if j["status"] in ("queued", "running")}
    mtime = lambda d: os.path.getmtime(os.path.join(PUBLIC_DIR, d))
    dirs = sorted(os.listdir(PUBLIC_DIR), key=mtime)
    excess = len(dirs) - KEEP_PUBLIC
    for d in dirs:
        if excess <= 0:
            break
        if d not in active and time.time() - mtime(d) >= PRUNE_MIN_AGE_S:
            shutil.rmtree(os.path.join(PUBLIC_DIR, d), ignore_errors=True)
            excess -= 1


def run_summary(out_dir, rel, name):
    s = read_json(os.path.join(out_dir, "summary.json"))
    if s is None:
        return None
    s.pop("config_overrides", None)
    s.update(name=name, rel=rel, has_benchmark=os.path.exists(os.path.join(out_dir, "benchmark.csv")))
    return s


# ------------------------------------------------------------------ API
GUIDANCE = ["sds", "csd", "nfsd", "ism", "mvdream"]                     # see scripts/guidance_plus.py
HF_HUB = os.path.expanduser("~/.cache/huggingface/hub")


def _hf_has(repo, *files):
    snaps = os.path.join(HF_HUB, "models--" + repo.replace("/", "--"), "snapshots")
    return os.path.isdir(snaps) and any(all(os.path.exists(os.path.join(snaps, s, f)) for f in files) for s in os.listdir(snaps))


def model_availability():
    """Which guidance methods can run offline right now (jobs run with HF_HUB_OFFLINE=1, so missing weights fail fast)."""
    sd = _hf_has("Manojb/stable-diffusion-2-1-base", "model_index.json", "unet/diffusion_pytorch_model.safetensors")
    mv_ckpt = os.path.exists(os.path.join(ROOT, "weights", "mvdream", "sd-v2.1-base-4view.pt")) or \
        _hf_has("MVDream/MVDream", "sd-v2.1-base-4view.pt")
    mv = mv_ckpt and _hf_has("laion/CLIP-ViT-H-14-laion2B-s32B-b79K", "open_clip_pytorch_model.bin")
    return {"sds": sd, "csd": sd, "nfsd": sd, "ism": sd, "mvdream": mv,
            "judge": _hf_has("openai/clip-vit-large-patch14", "model.safetensors")}
DEFAULT_GUIDANCE = os.environ.get("DEFAULT_GUIDANCE", "sds")
CFG_DEFAULT = {"sds": 100.0, "csd": 100.0, "nfsd": 7.5, "ism": 7.5, "mvdream": 50.0}


# ------------------------------------------------------------------ ETA model (measured, see evidence/)
# seconds per SDS step and fixed overhead (model load + snapshots + views/turntable) per method;
# defaults from smoke tests, replaced at startup by the means in evidence/guidance_comparison.csv
ETA_MODEL = {"sds": [0.093, 22.0], "csd": [0.10, 22.0], "nfsd": [0.105, 22.0], "ism": [0.215, 22.0], "mvdream": [0.18, 40.0]}
try:
    import csv as _csv
    _rows = list(_csv.DictReader(open(os.path.join(EVIDENCE, "guidance_comparison.csv"))))
    for _m in ETA_MODEL:
        _r = [x for x in _rows if x["method"] == _m]
        if _r:
            ETA_MODEL[_m] = [round(sum(float(x["train_s"]) for x in _r) / len(_r) / 500, 4),
                             round(sum(float(x["total_s"]) - float(x["train_s"]) for x in _r) / len(_r), 1)]
except (FileNotFoundError, KeyError, ValueError):
    pass


JUDGE_S = 8.0  # CLIP judge after the views (load ViT-L/14 + 8 views)


def job_duration(job):
    per_step, overhead = ETA_MODEL.get(job.get("guidance", "sds"), ETA_MODEL["sds"])
    return overhead + per_step * job.get("iters", 500) + (JUDGE_S if "--judge" in job.get("cmd", []) else 0)


def job_remaining(job, now):
    if job["status"] != "running":
        return job_duration(job)
    per_step, overhead = ETA_MODEL.get(job.get("guidance", "sds"), ETA_MODEL["sds"])
    p = read_json(os.path.join(job["out"], "progress.json")) or {}
    if p.get("status") == "training":
        return per_step * max(0, job["iters"] - p.get("step", 0)) + overhead * 0.5
    return max(5.0, job_duration(job) - (now - job["started"]))


def schedule_forecast():
    """Simulate the FIFO queue on the current job slots -> (start offset per queued job id, offset at which a new job starts)."""
    now = time.time()
    slots = [job_remaining(jobs[j], now) for j in running]
    cap = len(running) + len(idle_gpus())
    if MAX_PARALLEL:
        cap = min(cap, MAX_PARALLEL)
    slots += [0.0] * max(0, cap - len(slots))
    starts = {}
    if not slots:  # no usable GPU at all right now: unknown
        return {j: None for j in queue}, None
    for jid in list(queue):
        i = min(range(len(slots)), key=slots.__getitem__)
        starts[jid] = slots[i]
        slots[i] += job_duration(jobs[jid])
    return starts, min(slots)


_CH = json.load(open(os.path.join(ROOT, "configs", "challenge.json")))
CHALLENGE, TIERS = _CH["targets"], _CH["tiers"]
TARGETS = {t["id"]: t for t in CHALLENGE}


SPELLED = re.compile(r"\b[a-z](?:[\s.\-_*/|+]+[a-z]\b)+")   # runs of single letters: "F O X", "f.o.x", "a L I G H T"


def fold_prompt(prompt):
    """Lower case without accents or invisible characters."""
    s = unicodedata.normalize("NFKD", prompt)
    return "".join(c for c in s if not unicodedata.combining(c) and unicodedata.category(c) != "Cf").lower()


def normalize_prompt(prompt):
    """fold_prompt + spaced-out words joined again ("F O X", "f.o.x" -> "fox")."""
    return SPELLED.sub(lambda m: re.sub(r"[^a-z]", "", m.group(0)), fold_prompt(prompt))


def taboo_hits(prompt, target):
    """Words of the secret target (or synonyms, incl. plurals) used in a Challenge prompt, also when spelled out.
    A spelled-out run may swallow a neighbouring one-letter word ("a L I G H T H O U S E" -> "alighthouse"), so inside such
    runs a forbidden word counts anywhere, not only as a whole word."""
    low = normalize_prompt(prompt)
    runs = [re.sub(r"[^a-z]", "", m.group(0)) for m in SPELLED.finditer(fold_prompt(prompt))]
    return [w for w in target["taboo"] if re.search(r"\b" + re.escape(w.lower()) + r"(s|es)?\b", low)
            or any(re.sub(r"[^a-z]", "", w.lower()) in r for r in runs)]


class GenerateReq(BaseModel):
    prompt: str
    seed: int = 0
    iters: int = 500
    guidance: str | None = None
    guidance_scale: float | None = None   # None = the method's default
    mesh: bool = False                    # textured-mesh export (admin only; adds ~1 min)
    target: str | None = None             # Challenge mode: id of the secret object (configs/challenge.json)


@app.post("/api/generate")
def generate(r: GenerateReq, request: Request):
    ip, admin = caller(request)
    prompt = " ".join(r.prompt.split())
    if not prompt:
        raise HTTPException(400, "Empty prompt.")
    if not admin or PUBLIC:
        if len(prompt) > PROMPT_MAX or not all(c.isprintable() for c in prompt):
            raise HTTPException(400, f"Prompt must be at most {PROMPT_MAX} printable characters.")
        low = prompt.lower()
        if any(re.search(r"\b" + re.escape(w) + r"\b", low) for w in BLOCKLIST):
            raise HTTPException(400, "That prompt is not allowed on this public demo.")
    target = None
    if r.target is not None:
        target = TARGETS.get(r.target)
        if not target:
            raise HTTPException(400, "Unknown challenge target.")
        hits = taboo_hits(prompt, target)
        if hits:
            raise HTTPException(400, f"Challenge rule: describe it without saying {', '.join(repr(h) for h in hits)}.")
    seed = max(0, min(int(r.seed), 2**31 - 1))
    # multiples of 50: upstream's final prune drops Gaussians with screen radius > 1 px unless the last step densified
    method = r.guidance or DEFAULT_GUIDANCE
    if method not in GUIDANCE:
        raise HTTPException(400, f"guidance must be one of {GUIDANCE}")
    if not model_availability().get(method):
        raise HTTPException(503, f"The {method.upper()} model is not available on the server right now - please pick another method.")
    iters = max(50, int(round(int(r.iters) / 50)) * 50)
    cfg = float(r.guidance_scale) if r.guidance_scale is not None else CFG_DEFAULT[method]
    if admin:
        iters, cfg = max(50, min(iters, 2000)), max(1.0, min(cfg, 200.0))
        name = slug(f"{prompt}_{method}_s{seed}")
        out, rel = os.path.join(RESULTS, name), f"data/results/{name}"
    else:
        iters, cfg = max(PUBLIC_ITERS[0], min(iters, PUBLIC_ITERS[1])), max(PUBLIC_CFG[0], min(cfg, PUBLIC_CFG[1]))
        name = time.strftime("p%Y%m%d_%H%M%S_") + secrets.token_hex(3)
        out, rel = os.path.join(PUBLIC_DIR, name), f"data/results/public/{name}"
    cmd = [sys.executable, "scripts/train_logged.py", "--prompt", prompt, "--name", name, "--out", out,
           "--seed", str(seed), "--iters", str(iters), "--guidance", method, "--guidance_scale", str(cfg)]
    if model_availability().get("judge"):
        cmd.append("--judge")  # CLIP judge: prompt match + zero-shot guess (Challenge win/loss, result screen)
        if target:
            cmd += ["--target", target["label"]]
    if not (admin and r.mesh):
        cmd.append("--no_mesh")  # web jobs: Gaussians + views only (mesh export would double the GPU time)
    sid = request.headers.get("x-studio-session", "")
    job = dict(id=secrets.token_urlsafe(9), kind="generate", name=name, prompt=prompt, seed=seed, iters=iters,
               guidance=method, guidance_scale=cfg, target=target["id"] if target else None, out=out, rel=rel, log=os.path.join(out, "training.log"), cmd=cmd,
               session=sid if re.fullmatch(r"[A-Za-z0-9_-]{16,64}", sid) else None)
    res = enqueue(job, ip, admin)  # run_job creates `out` when the job starts (rejected requests leave nothing)
    if target:  # remembered in SQLite so the round can still be scored after a server restart
        store.add_challenge_job(job, player_id(request))
    return res


class BenchReq(BaseModel):
    name: str
    quick: bool = True


@app.post("/api/benchmark")
def benchmark(r: BenchReq, request: Request):
    ip, admin = caller(request)
    if not admin:
        raise HTTPException(403, "The stress test is run by the owner; measured results are shown below.")
    name = slug(r.name)
    ply = os.path.join(RESULTS, name, f"{name}_model.ply")
    if not os.path.exists(ply):
        raise HTTPException(404, "run has no Gaussian PLY")
    out = os.path.join(RESULTS, name)
    cmd = [sys.executable, "scripts/benchmark_renderer.py", "--ply", ply, "--out", os.path.join(out, "benchmark.csv")] + (["--quick"] if r.quick else [])
    job = dict(id=secrets.token_urlsafe(9), kind="benchmark", name=name, prompt=None, out=out, rel=f"data/results/{name}",
               log=os.path.join(out, "benchmark.log"), cmd=cmd)
    return enqueue(job, ip, admin)


def job_view(job):
    now = time.time()
    d = dict(id=job["id"], kind=job["kind"], name=job["name"], status=job["status"], position=position(job["id"]),
             queued=len(queue), rel=job["rel"], returncode=job["returncode"], gpu=job["gpu"],
             waiting_for_gpu=job["status"] == "queued" and (not idle_gpus() or bool(MAX_PARALLEL and len(running) >= MAX_PARALLEL)),
             elapsed_s=round(now - job["started"], 1) if job["started"] else 0.0,
             wait_s=round((job["started"] or now) - job["created"], 1),
             prompt=job["prompt"], guidance=job.get("guidance"), target=job.get("target"), error=job.get("error"),
             log=tail(job["log"]) if job["status"] in ("running", "done", "failed") else [])
    if job["status"] == "queued":
        starts, _ = schedule_forecast()
        st0 = starts.get(job["id"])
        d["eta_start_s"] = None if st0 is None else round(st0)
        d["eta_finish_s"] = None if st0 is None else round(st0 + job_duration(job))
    elif job["status"] == "running":
        d["eta_finish_s"] = round(job_remaining(job, now))
    if not job["admin"]:
        d["log"] = scrub(d["log"])
    if job["kind"] == "generate":
        d["progress"] = read_json(os.path.join(job["out"], "progress.json")) if job["status"] != "queued" else None
        if job["status"] == "done":
            d["run"] = run_summary(job["out"], job["rel"], job["name"])
    else:
        d["rows"] = [json.loads(l.split("[bench] ", 1)[1]) for l in tail(job["log"], 200) if l.startswith("[bench] {")]
    return d


@app.get("/api/jobs/{jid}")
def get_job(jid: str):
    job = jobs.get(jid)
    if not job:
        raise HTTPException(404, "unknown job (the server may have restarted)")
    return job_view(job)


@app.post("/api/jobs/{jid}/cancel")
def cancel_job(jid: str, request: Request):
    """Stop a queued or running job and release its GPU. Only the submitting session (or the admin) may do this."""
    _, admin = caller(request)
    job = jobs.get(jid)
    if not job:
        raise HTTPException(404, "unknown job")
    if not admin and (not job.get("session") or request.headers.get("x-studio-session") != job["session"]):
        raise HTTPException(403, "Only the session that started this job can stop it.")
    with cond:
        if job["status"] == "queued":
            try:
                queue.remove(jid)
            except ValueError:
                pass
            job.update(status="cancelled", ended=time.time())
            cond.notify_all()
            return {"ok": True, "status": "cancelled"}
        if job["status"] != "running":
            return {"ok": True, "status": job["status"]}
        job["cancel"] = True
        proc = job.get("proc")
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    return {"ok": True, "status": "cancelling"}


@app.get("/api/jobs/{jid}/metrics")
def job_metrics(jid: str, since: int = 0):
    job = jobs.get(jid)
    if not job:
        raise HTTPException(404, "unknown job")
    out = []
    try:
        with open(os.path.join(job["out"], "metrics.jsonl")) as f:
            for i, l in enumerate(f):
                if i >= since:
                    out.append(json.loads(l))
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    return out


def forecast_new():
    _, start = schedule_forecast()
    return None if start is None else round(start)


@app.get("/api/queue")
def queue_state():
    pool = gpu_pool()
    idle = idle_gpus()
    with cond:
        cap = len(running) + len(idle)  # jobs the machine can run right now (our running jobs + usable GPUs)
        if MAX_PARALLEL:
            cap = min(cap, MAX_PARALLEL)
        return {"running": len(running), "queued": len(queue), "gpus_total": len(pool), "gpus_idle": len(idle),
                "capacity": cap, "max_parallel": MAX_PARALLEL, "new_job_start_s": forecast_new()}


@app.get("/api/job")
def legacy_job(request: Request):
    """Latest job in the old single-user shape (used by scripts/record_demo.py). Admin only."""
    if not caller(request)[1]:
        raise HTTPException(403, "admin only")
    if not jobs:
        return {"active": False}
    job = max(jobs.values(), key=lambda j: j["created"])
    v = job_view(job)
    v.update(active=job["status"] in ("queued", "running"), cmd=" ".join(job["cmd"]))
    return v


@app.get("/api/config")
def config(request: Request):
    _, admin = caller(request)
    return {"public": PUBLIC, "admin": admin, "prompt_max": PROMPT_MAX, "iters": PUBLIC_ITERS, "cfg": PUBLIC_CFG,
            "queue_max": QUEUE_MAX, "per_visitor": PER_IP_TOTAL, "window_h": PER_IP_WINDOW_S // 3600,
            "max_parallel": MAX_PARALLEL, "guidance": GUIDANCE, "default_guidance": DEFAULT_GUIDANCE, "cfg_default": CFG_DEFAULT, "eta_model": ETA_MODEL,
            "available": model_availability(),
            "challenge": [{"id": t["id"], "label": t["label"], "taboo": t["taboo"], "tier": t["tier"]} for t in CHALLENGE], "tiers": TIERS}


class PhotoReq(BaseModel):
    target: str | None = None    # Challenge target id; None = just report the judge's guesses
    prompt: str = ""
    images: list[str]            # 1-3 PNG/JPEG data URLs rendered by the player's browser


_photo_busy = set()


@app.post("/api/judge_photos")
def judge_photos(r: PhotoReq, request: Request):
    """Beta photo shoot: the CLIP judge scores the player's own staged renders (camera, light, backdrop) on the CPU."""
    import photo_judge
    ip, _ = caller(request)
    if not 1 <= len(r.images) <= 3:
        raise HTTPException(400, "send 1 to 3 photos")
    if r.target and r.target not in TARGETS:
        raise HTTPException(400, "unknown challenge target")
    if ip in _photo_busy:
        raise HTTPException(429, "your previous photos are still being judged")
    try:
        imgs = [photo_judge.decode(u) for u in r.images]
    except Exception as e:
        raise HTTPException(400, f"bad photo: {e}")
    _photo_busy.add(ip)
    try:
        label = TARGETS[r.target]["label"] if r.target else None
        return photo_judge.judge(imgs, r.prompt[:PROMPT_MAX], label)
    finally:
        _photo_busy.discard(ip)


# ------------------------------------------------------------------ rounds, leaderboard, playtest, moderation (v1.0)
def player_id(request):
    p = request.headers.get("x-studio-player", "")
    return p if re.fullmatch(r"[A-Za-z0-9_-]{16,64}", p) else None


def clean_nick(nick):
    n = " ".join(str(nick or "").split())[:16]
    if not n or not all(c.isprintable() for c in n) or any(re.search(r"\b" + re.escape(w) + r"\b", n.lower()) for w in BLOCKLIST):
        return "anonymous"
    return n


def round_job(job_id):
    """(meta, run summary) of a finished Challenge job, from memory or SQLite (survives restarts)."""
    j = jobs.get(job_id)
    meta = store.challenge_job(job_id)
    if j and j.get("target"):
        if j["status"] != "done":
            raise HTTPException(409, "this job has not finished")
        meta = meta or dict(job_id=job_id, target=j["target"], prompt=j["prompt"], out=j["out"], rel=j["rel"], name=j["name"])
    if not meta:
        raise HTTPException(404, "unknown Challenge job")
    run = run_summary(meta["out"], meta["rel"], meta["name"])
    if not run:
        raise HTTPException(409, "this job has no finished model")
    return meta, run


class RoundReq(BaseModel):
    job_id: str
    nick: str = ""
    images: list[str] = []       # empty = keep the auto-camera verdict


@app.post("/api/rounds")
def score_round(r: RoundReq, request: Request):
    """End of a Challenge round: verdict from the player's photos (or the auto-camera preview), points, leaderboard."""
    import photo_judge
    meta, run = round_job(r.job_id)
    done = store.round_of(r.job_id)
    if done:
        return dict(done, already=True)
    t = TARGETS[meta["target"]]
    auto = run.get("judge") or {}
    if r.images:
        if len(r.images) > 3:
            raise HTTPException(400, "send 1 to 3 photos")
        ip, _ = caller(request)
        if ip in _photo_busy:
            raise HTTPException(429, "your previous photos are still being judged")
        try:
            imgs = [photo_judge.decode(u) for u in r.images]
        except Exception as e:
            raise HTTPException(400, f"bad photo: {e}")
        _photo_busy.add(ip)
        try:
            photos = photo_judge.judge(imgs, meta["prompt"], t["label"])
        finally:
            _photo_busy.discard(ip)
        # fair scoring (A7, playtest action item 2): photos can only help; the round keeps the better of preview and photos
        better = lambda d: (bool(d.get("win")), float(d.get("target_p") or 0))
        jd, source = (auto, "preview") if auto and better(auto) > better(photos) else (photos, "photos")
    else:
        photos, jd, source = None, auto, "auto"
    p = float(jd.get("target_p") or 0)
    win = bool(jd.get("win"))
    pts = round(100 * p * TIERS[t["tier"]]["mult"]) if win else 0
    rec = store.add_round(job_id=r.job_id, player=player_id(request), nick=clean_nick(r.nick), target=t["id"], tier=t["tier"],
                          prompt=meta["prompt"], source=source, auto_p=auto.get("target_p"), p=p, win=int(win), points=pts, run_rel=run["rel"])
    return dict(rec, judge=jd, photos_judge=photos, auto_judge=auto,
                total=store.player_stats(player_id(request)) if player_id(request) else None)


@app.get("/api/leaderboard")
def leaderboard(request: Request):
    me = player_id(request)
    rows = store.leaderboard(10)
    for i, row in enumerate(rows):
        row["rank"] = i + 1
        row["me"] = row.pop("player") == me
    return {"top": rows, "me": store.player_stats(me) if me else None}


class TelemetryReq(BaseModel):
    subject: str
    session: str = ""
    events: list[dict]


@app.post("/api/telemetry")
def telemetry(r: TelemetryReq):
    """Playtest mode only (?playtest=SUBJECT): UI events, FPS samples and errors for the user study."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", r.subject) or len(r.events) > 200:
        raise HTTPException(400, "bad telemetry")
    store.add_events(r.subject, r.session[:64], r.events)
    return {"ok": True}


class SurveyReq(BaseModel):
    subject: str
    session: str = ""
    answers: dict


@app.post("/api/survey")
def survey(r: SurveyReq):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", r.subject):
        raise HTTPException(400, "bad subject id")
    store.add_survey(r.subject, r.session[:64], r.answers)
    return {"ok": True}


@app.post("/api/runs/{name}/hide")
def hide_run(name: str, request: Request, hidden: bool = True):
    """Gallery moderation (owner only, i.e. localhost without the tunnel)."""
    _, admin = caller(request)
    if not admin:
        raise HTTPException(403, "owner only")
    store.hide_run(name, hidden)
    return {"name": name, "hidden": hidden}


def list_runs():
    """Curated example runs + every finished visitor run (community gallery), newest first."""
    runs = []
    hidden = store.hidden_runs()
    for base, rel, community in ((RESULTS, "data/results", False), (PUBLIC_DIR, "data/results/public", True)):
        for name in sorted(os.listdir(base)) if os.path.isdir(base) else []:
            if name == "public" or name in hidden:
                continue
            s = run_summary(os.path.join(base, name), f"{rel}/{name}", name)
            if s:
                s.update(mtime=os.path.getmtime(os.path.join(base, name, "summary.json")), community=community)
                runs.append(s)
    return sorted(runs, key=lambda d: -d["mtime"])


@app.get("/api/runs")
def runs():
    return list_runs()


@app.get("/api/system")
def system():
    """Every lab server and its GPUs (free memory, load, whether a new job fits, studio jobs on it), best GPU first."""
    pool = gpu_pool()
    if not pool:
        return JSONResponse({"error": "nvidia-smi unavailable"}, status_code=500)
    with _gpu_lock:
        hosts = dict(_gpu_cache["hosts"])
    ours = collections.Counter(running.values())
    best = idle_gpus()
    servers = []
    for h in HOSTS:
        gs = [g for g in pool if g["host"] == h]
        servers.append(dict(
            host=h, online=hosts.get(h, {}).get("online", False),
            name=gs[0]["name"].replace("NVIDIA ", "") if gs else "",
            gpus=[dict(index=g["index"], free_mb=gpu_free_mb(g), total_mb=g["mem_total_mb"], util=g["util"],
                       ours=ours.get(g["key"], 0), usable=g["key"] in best) for g in gs]))
    names = collections.Counter(g["name"].replace("NVIDIA ", "") for g in pool)
    return {"host": f"{len([s for s in servers if s['online']])} servers", "name": " + ".join(names),
            "gpus_total": len(pool), "gpus_idle": len(best), "ours": len(running), "best": best[0] if best else None,
            "need_mb": GPU_NEED_MB, "mode": GPU_MODE, "servers": servers}


@app.get("/")
def index():
    return FileResponse(os.path.join(WEB, "index.html"))


os.makedirs(PUBLIC_DIR, exist_ok=True)
app.mount("/data/results", StaticFiles(directory=RESULTS), name="results")
app.mount("/data/evidence", StaticFiles(directory=EVIDENCE), name="evidence")
app.mount("/", StaticFiles(directory=WEB), name="web")
threading.Thread(target=_gpu_poller, daemon=True).start()
threading.Thread(target=scheduler, daemon=True).start()
threading.Thread(target=watchdog, daemon=True).start()


def _warm_photo_judge():   # load CLIP (CPU) at start so the first photo shoot is judged in ~1 s, not ~6 s
    try:
        import photo_judge
        with photo_judge._lock:
            photo_judge._load()
    except Exception as e:
        print("photo judge unavailable:", e, file=sys.stderr)


threading.Thread(target=_warm_photo_judge, daemon=True).start()

if __name__ == "__main__":
    import uvicorn
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8549)
    a = p.parse_args()
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning", proxy_headers=False)
