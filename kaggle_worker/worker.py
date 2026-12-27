#!/usr/bin/env python3
"""Self-contained Kaggle T4 x2 GPU worker for UncensoredAI.

What this script does inside Kaggle:
1. Loads secrets from a private Kaggle Dataset (/kaggle/input/*/secrets.json),
   falling back to Kaggle User Secrets (interactive UI) and env vars.
2. Installs zstd, Ollama, and cloudflared (no public Ollama port!).
3. Starts an authenticated FastAPI shim on 127.0.0.1:8080 requiring
   `Authorization: Bearer <WORKER_SHARED_SECRET>` on every route.
4. Opens a Cloudflare Tunnel (Named Tunnel with token, or Quick Tunnel URL
   automatically registered with your control plane).
5. Pulls `kiwi_kiwi/Qwen3.8-abliterated-27b:q4k` into /tmp/ollama_models
   (avoiding the 20 GB /kaggle/working limit) and warms it up on both T4 GPUs.
6. Exits cleanly (code 0) on POST /shutdown OR after IDLE_TIMEOUT_SECONDS
   without heartbeats/activity, immediately stopping Kaggle GPU quota usage.
"""

from __future__ import annotations

import glob
import hmac
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

# Ensure required Python packages exist in the Kaggle runtime
def _ensure_py_deps() -> None:
    needed = []
    for mod, pkg in [("fastapi", "fastapi"), ("uvicorn", "uvicorn"), ("httpx", "httpx")]:
        try:
            __import__(mod)
        except ImportError:
            needed.append(pkg)
    if needed:
        print(f"[worker] Installing Python packages: {needed}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *needed])


_ensure_py_deps()

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

# ---------------------------------------------------------------------------
# Secret / Config Loader (Dataset -> UserSecretsClient -> os.environ)
# ---------------------------------------------------------------------------

def _load_secrets_json() -> dict[str, Any]:
    input_root = "/kaggle/input"
    found_files: list[str] = []
    if os.path.isdir(input_root):
        for root, _dirs, files in os.walk(input_root):
            for fname in files:
                full = os.path.join(root, fname)
                found_files.append(full)
                if fname.lower() in {"secrets.json", "secrets.json.txt"}:
                    try:
                        with open(full, "r", encoding="utf-8-sig") as f:
                            data = json.load(f)
                        if isinstance(data, dict):
                            print(f"[worker] Loaded secrets from private dataset: {full}", flush=True)
                            return data
                    except Exception as exc:
                        print(f"[worker] Warning: failed reading {full}: {exc}", flush=True)
    # Fallback: scan any small .json file containing WORKER_SHARED_SECRET
    for full in found_files:
        if full.lower().endswith(".json"):
            try:
                if os.path.getsize(full) <= 65_536:
                    with open(full, "r", encoding="utf-8-sig") as f:
                        data = json.load(f)
                    if isinstance(data, dict) and data.get("WORKER_SHARED_SECRET"):
                        print(f"[worker] Loaded secrets from JSON file: {full}", flush=True)
                        return data
            except Exception:
                pass
    print(f"[worker] Files visible under /kaggle/input: {found_files}", flush=True)
    return {}


_DATASET_SECRETS = _load_secrets_json()


def get_cfg(key: str, default: str = "") -> str:
    # 1. Private Kaggle Dataset secrets.json (recommended for API pushes)
    if key in _DATASET_SECRETS and _DATASET_SECRETS[key] is not None:
        return str(_DATASET_SECRETS[key]).strip()
    # 2. Interactive Kaggle UserSecretsClient fallback
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        val = UserSecretsClient().get_secret(key)
        if val is not None and str(val).strip() != "":
            return str(val).strip()
    except Exception:
        pass
    # 3. Environment variable fallback
    return os.getenv(key, default).strip()


CONTROL_PLANE_URL = get_cfg("CONTROL_PLANE_URL", "").rstrip("/")
WORKER_SHARED_SECRET = get_cfg("WORKER_SHARED_SECRET", "")
CLOUDFLARE_TUNNEL_TOKEN = get_cfg("CLOUDFLARE_TUNNEL_TOKEN", "")
WORKER_PUBLIC_URL = get_cfg("WORKER_PUBLIC_URL", "").rstrip("/")
OLLAMA_MODEL = get_cfg("OLLAMA_MODEL", "kiwi_kiwi/Qwen3.8-abliterated-27b:q4k")
OLLAMA_NUM_CTX = int(get_cfg("OLLAMA_NUM_CTX", "8192") or "8192")
IDLE_TIMEOUT_SECONDS = max(60, int(get_cfg("IDLE_TIMEOUT_SECONDS", "300") or "300"))
MAX_RUNTIME_SECONDS = int(get_cfg("MAX_RUNTIME_SECONDS", "36000") or "36000")  # 10h safety cap
SHIM_PORT = 8080
OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODELS_DIR = get_cfg("OLLAMA_MODELS_DIR", "/tmp/ollama_models")

if not WORKER_SHARED_SECRET:
    print(
        "[worker] FATAL: WORKER_SHARED_SECRET is missing. "
        "Attach your private Kaggle secrets dataset with secrets.json.",
        flush=True,
    )
    sys.exit(1)

# ---------------------------------------------------------------------------
# Shared Runtime State
# ---------------------------------------------------------------------------

_lock = threading.Lock()
STATE: dict[str, Any] = {
    "status": "starting",
    "phase": "Booting Kaggle worker...",
    "model": OLLAMA_MODEL,
    "ready": False,
    "error": "",
    "last_activity": time.time(),
    "active_requests": 0,
    "started_at": time.time(),
    "shutdown_requested": False,
    "shutdown_reason": "",
    "tunnel_url": WORKER_PUBLIC_URL,
}

_procs: list[subprocess.Popen[Any]] = []


def touch_activity() -> None:
    with _lock:
        STATE["last_activity"] = time.time()


def set_state(**kwargs: Any) -> None:
    with _lock:
        STATE.update(kwargs)
        snapshot = dict(STATE)
    report_status(
        status=snapshot["status"],
        phase=snapshot["phase"],
        error=snapshot["error"],
    )


def report_status(*, status: str, phase: str, error: str = "") -> None:
    if not CONTROL_PLANE_URL:
        return
    try:
        httpx.post(
            f"{CONTROL_PLANE_URL}/api/worker/status",
            headers={"Authorization": f"Bearer {WORKER_SHARED_SECRET}"},
            json={
                "status": status,
                "phase": phase,
                "model": OLLAMA_MODEL,
                "error": error,
            },
            timeout=10.0,
        )
    except Exception:
        pass


def register_tunnel_url(url: str) -> None:
    if not CONTROL_PLANE_URL or not url:
        return
    try:
        resp = httpx.post(
            f"{CONTROL_PLANE_URL}/api/worker/register",
            headers={"Authorization": f"Bearer {WORKER_SHARED_SECRET}"},
            json={
                "worker_url": url,
                "model": OLLAMA_MODEL,
                "status": STATE["status"],
                "phase": STATE["phase"],
            },
            timeout=15.0,
        )
        print(f"[worker] Registered tunnel URL ({resp.status_code}): {url}", flush=True)
    except Exception as exc:
        print(f"[worker] Failed to register tunnel URL: {exc}", flush=True)


def graceful_shutdown(reason: str) -> None:
    with _lock:
        if STATE["shutdown_requested"]:
            return
        STATE["shutdown_requested"] = True
        STATE["shutdown_reason"] = reason
        STATE["ready"] = False
        STATE["status"] = "offline"
        STATE["phase"] = f"Shutting down ({reason})"
    print(f"[worker] Shutting down cleanly: {reason}", flush=True)
    report_status(status="offline", phase=f"Stopped ({reason})")
    for p in list(_procs):
        try:
            p.terminate()
        except Exception:
            pass
    time.sleep(1.5)
    for p in list(_procs):
        try:
            if p.poll() is None:
                p.kill()
        except Exception:
            pass
    os._exit(0)


# ---------------------------------------------------------------------------
# Authenticated FastAPI Shim (exposed via Cloudflare Tunnel)
# ---------------------------------------------------------------------------

shim = FastAPI(title="UncensoredAI Kaggle Shim", docs_url=None, redoc_url=None)


def _check_auth(request: Request) -> None:
    auth = request.headers.get("authorization", "")
    if not auth.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Unauthorized")
    token = auth[7:].strip()
    if not hmac.compare_digest(token, WORKER_SHARED_SECRET):
        raise HTTPException(status_code=401, detail="Invalid token")


@shim.get("/health")
async def health(request: Request):
    _check_auth(request)
    with _lock:
        return {
            "ok": True,
            "ready": STATE["ready"],
            "status": STATE["status"],
            "phase": STATE["phase"],
            "model": STATE["model"],
            "error": STATE["error"],
            "idle_seconds": int(time.time() - STATE["last_activity"]),
            "active_requests": STATE["active_requests"],
            "uptime_seconds": int(time.time() - STATE["started_at"]),
        }


@shim.post("/heartbeat")
async def heartbeat(request: Request):
    _check_auth(request)
    touch_activity()
    return {"ok": True, "idle_seconds": 0}


@shim.post("/shutdown")
async def shutdown_endpoint(request: Request):
    _check_auth(request)
    reason = "Control plane shutdown"
    try:
        body = await request.json()
        if isinstance(body, dict) and body.get("reason"):
            reason = str(body["reason"])[:120]
    except Exception:
        pass
    threading.Thread(target=lambda: (time.sleep(0.4), graceful_shutdown(reason)), daemon=True).start()
    return {"ok": True, "stopping": True}


@shim.get("/api/tags")
async def list_tags(request: Request):
    _check_auth(request)
    touch_activity()
    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.get(f"{OLLAMA_URL}/api/tags")
    return JSONResponse(resp.json(), status_code=resp.status_code)


@shim.post("/api/chat")
async def proxy_chat(request: Request):
    _check_auth(request)
    touch_activity()
    payload = await request.json()
    is_stream = bool(payload.get("stream", True))

    with _lock:
        STATE["active_requests"] += 1

    if not is_stream:
        try:
            async with httpx.AsyncClient(timeout=180.0) as client:
                resp = await client.post(f"{OLLAMA_URL}/api/chat", json=payload)
            return JSONResponse(resp.json(), status_code=resp.status_code)
        finally:
            touch_activity()
            with _lock:
                STATE["active_requests"] = max(0, STATE["active_requests"] - 1)

    async def stream_gen():
        try:
            timeout = httpx.Timeout(connect=15.0, read=240.0, write=30.0, pool=15.0)
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream("POST", f"{OLLAMA_URL}/api/chat", json=payload) as resp:
                    if resp.status_code != 200:
                        body = await resp.aread()
                        yield json.dumps({"error": body.decode("utf-8", errors="replace")[:400]}) + "\n"
                        return
                    async for chunk in resp.aiter_bytes():
                        touch_activity()
                        yield chunk
        finally:
            touch_activity()
            with _lock:
                STATE["active_requests"] = max(0, STATE["active_requests"] - 1)

    return StreamingResponse(stream_gen(), media_type="application/x-ndjson")


# ---------------------------------------------------------------------------
# Install & Start Helpers
# ---------------------------------------------------------------------------

def run_cmd(cmd: str) -> None:
    print(f"[worker] $ {cmd}", flush=True)
    subprocess.check_call(cmd, shell=True)


def list_gpus() -> list[str]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
        )
        return [line.strip() for line in out.splitlines() if line.strip()]
    except Exception:
        return []


def print_gpu_info() -> None:
    gpus = list_gpus()
    if gpus:
        print("[worker] Detected GPUs:\n" + "\n".join(gpus), flush=True)
    else:
        print("[worker] WARNING: No NVIDIA GPU detected via nvidia-smi!", flush=True)


def install_ollama_and_cloudflared() -> None:
    set_state(status="installing", phase="Installing Ollama & cloudflared...")
    # zstd is required by newer Ollama tarball installers
    if subprocess.call("command -v zstd >/dev/null 2>&1", shell=True) != 0:
        run_cmd("apt-get update -qq && apt-get install -y -qq zstd pciutils >/dev/null")

    if subprocess.call("command -v ollama >/dev/null 2>&1", shell=True) != 0:
        run_cmd("curl -fsSL https://ollama.com/install.sh | sh")

    if subprocess.call("command -v cloudflared >/dev/null 2>&1", shell=True) != 0:
        run_cmd(
            "curl -fsSL -o /usr/local/bin/cloudflared "
            "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 "
            "&& chmod +x /usr/local/bin/cloudflared"
        )


def start_ollama_server() -> None:
    Path(OLLAMA_MODELS_DIR).mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        {
            "OLLAMA_HOST": "127.0.0.1:11434",
            "OLLAMA_MODELS": OLLAMA_MODELS_DIR,
            "OLLAMA_KEEP_ALIVE": "-1",
            "OLLAMA_NUM_PARALLEL": "1",
            "OLLAMA_MAX_LOADED_MODELS": "1",
        }
    )
    if len(list_gpus()) >= 2:
        env["CUDA_VISIBLE_DEVICES"] = os.getenv("CUDA_VISIBLE_DEVICES", "0,1")
    elif os.getenv("CUDA_VISIBLE_DEVICES"):
        env["CUDA_VISIBLE_DEVICES"] = os.getenv("CUDA_VISIBLE_DEVICES", "")
    log_file = open("/tmp/ollama.log", "ab")
    proc = subprocess.Popen(
        ["ollama", "serve"],
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    _procs.append(proc)

    for _ in range(60):
        try:
            r = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=2.0)
            if r.status_code == 200:
                print("[worker] Ollama server is up on 127.0.0.1:11434", flush=True)
                return
        except Exception:
            time.sleep(1.0)
    raise RuntimeError("Ollama server failed to start within 60 seconds.")


def start_cloudflared_tunnel() -> str:
    if CLOUDFLARE_TUNNEL_TOKEN:
        print("[worker] Starting Cloudflare Named Tunnel...", flush=True)
        proc = subprocess.Popen(
            [
                "cloudflared",
                "tunnel",
                "--no-autoupdate",
                "run",
                "--token",
                CLOUDFLARE_TUNNEL_TOKEN,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        _procs.append(proc)

        def _tail_named() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                if "Registered tunnel connection" in line or "ERR" in line:
                    print(f"[cloudflared] {line.strip()}", flush=True)

        threading.Thread(target=_tail_named, daemon=True).start()
        if WORKER_PUBLIC_URL:
            register_tunnel_url(WORKER_PUBLIC_URL)
        return WORKER_PUBLIC_URL

    print("[worker] No CLOUDFLARE_TUNNEL_TOKEN provided; starting Quick Tunnel...", flush=True)
    proc = subprocess.Popen(
        [
            "cloudflared",
            "tunnel",
            "--no-autoupdate",
            "--url",
            f"http://127.0.0.1:{SHIM_PORT}",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    _procs.append(proc)

    found_url = ""
    deadline = time.time() + 60
    url_re = re.compile(r"(https://[a-z0-9\-]+\.trycloudflare\.com)", re.IGNORECASE)
    assert proc.stdout is not None
    while time.time() < deadline:
        line = proc.stdout.readline()
        if not line:
            if proc.poll() is not None:
                break
            time.sleep(0.2)
            continue
        m = url_re.search(line)
        if m:
            found_url = m.group(1).rstrip("/")
            print(f"[worker] Quick Tunnel live: {found_url}", flush=True)
            with _lock:
                STATE["tunnel_url"] = found_url
            register_tunnel_url(found_url)
            break

    def _drain() -> None:
        assert proc.stdout is not None
        for _line in proc.stdout:
            pass

    threading.Thread(target=_drain, daemon=True).start()
    if not found_url:
        raise RuntimeError("Failed to obtain Cloudflare Quick Tunnel URL.")
    return found_url


def pull_and_warmup_model() -> None:
    set_state(status="downloading", phase=f"Pulling {OLLAMA_MODEL}...")
    last_report = 0.0
    print(f"[worker] Pulling model: {OLLAMA_MODEL}", flush=True)

    with httpx.Client(timeout=httpx.Timeout(connect=15.0, read=1800.0, write=30.0, pool=15.0)) as client:
        with client.stream(
            "POST",
            f"{OLLAMA_URL}/api/pull",
            json={"name": OLLAMA_MODEL, "stream": True},
        ) as resp:
            if resp.status_code != 200:
                body = resp.read().decode("utf-8", errors="replace")[:300]
                raise RuntimeError(f"Ollama pull failed ({resp.status_code}): {body}")
            for line in resp.iter_lines():
                if not line:
                    continue
                try:
                    evt = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if evt.get("error"):
                    raise RuntimeError(f"Ollama pull error: {evt['error']}")
                now = time.time()
                if now - last_report >= 5.0:
                    st = evt.get("status", "Downloading")
                    total = evt.get("total") or 0
                    completed = evt.get("completed") or 0
                    if total > 0:
                        pct = int(completed * 100 / total)
                        gb_done = completed / (1024 ** 3)
                        gb_tot = total / (1024 ** 3)
                        phase = f"Downloading {OLLAMA_MODEL}: {pct}% ({gb_done:.1f}/{gb_tot:.1f} GB)"
                    else:
                        phase = f"Pulling {OLLAMA_MODEL}: {st}"
                    print(f"[worker] {phase}", flush=True)
                    set_state(status="downloading", phase=phase)
                    last_report = now

    set_state(status="loading", phase=f"Loading {OLLAMA_MODEL} into GPU VRAM...")
    print(f"[worker] Warming up model in VRAM (num_ctx={OLLAMA_NUM_CTX})...", flush=True)
    with httpx.Client(timeout=300.0) as client:
        resp = client.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
                "options": {"num_predict": 1, "num_ctx": OLLAMA_NUM_CTX},
            },
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Model warmup failed ({resp.status_code}): {resp.text[:300]}")

    touch_activity()
    set_state(ready=True, status="online", phase="Online & ready", error="")
    print("[worker] READY! Model loaded and serving requests.", flush=True)


def idle_watchdog_loop() -> None:
    while True:
        time.sleep(10)
        with _lock:
            idle_for = time.time() - STATE["last_activity"]
            active = STATE["active_requests"]
            elapsed = time.time() - STATE["started_at"]
            ready = STATE["ready"]
            shutting = STATE["shutdown_requested"]
        if shutting:
            return
        if elapsed > MAX_RUNTIME_SECONDS:
            graceful_shutdown("Max runtime cap reached")
            return
        # Only enforce idle timeout once ready (or after generous 20m startup grace)
        if ready and active == 0 and idle_for > IDLE_TIMEOUT_SECONDS:
            graceful_shutdown(f"Idle for {int(idle_for)}s")
            return
        if not ready and active == 0 and elapsed > 1200:
            graceful_shutdown("Startup exceeded 20 minutes")
            return


def main() -> None:
    signal.signal(signal.SIGTERM, lambda *_: graceful_shutdown("SIGTERM received"))
    signal.signal(signal.SIGINT, lambda *_: graceful_shutdown("SIGINT received"))

    print_gpu_info()

    # 1. Start authenticated shim immediately so /health works during setup
    threading.Thread(
        target=lambda: uvicorn.run(
            shim, host="127.0.0.1", port=SHIM_PORT, log_level="warning"
        ),
        daemon=True,
    ).start()

    # 2. Start independent idle watchdog
    threading.Thread(target=idle_watchdog_loop, daemon=True).start()

    try:
        install_ollama_and_cloudflared()
        start_ollama_server()
        start_cloudflared_tunnel()
        pull_and_warmup_model()
    except Exception as exc:
        err = str(exc)
        print(f"[worker] FATAL ERROR: {err}", flush=True)
        set_state(ready=False, status="error", phase="Worker startup failed", error=err)
        time.sleep(5)
        graceful_shutdown(f"Startup error: {err[:80]}")

    # Keep main thread alive until /shutdown or idle watchdog exits the process
    while True:
        time.sleep(5)


if __name__ == "__main__":
    main()
