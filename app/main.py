"""FastAPI Control Plane & Chat UI server for UncensoredAI."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, AsyncGenerator

import httpx
from bson import ObjectId
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Query, Request, Response, status
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pymongo import DESCENDING

from .config import settings
from .db import (
    db_manager,
    get_preferences,
    get_runtime_state,
    update_runtime_state,
    utc_now,
)
from .kaggle_client import KaggleAPIError, get_kernel_status, push_worker_kernel
from .memory import (
    build_memory_extraction_prompt,
    build_messages_for_llm,
    build_summary_prompt,
    parse_extracted_memories,
    strip_thinking,
    upsert_memory,
)
from .security import (
    CSRF_COOKIE_NAME,
    SESSION_COOKIE_NAME,
    check_cf_access,
    check_login_rate_limit,
    clear_login_failures,
    create_session,
    get_client_ip,
    get_session,
    record_login_failure,
    require_session,
    revoke_session,
    verify_password,
    verify_worker_bearer,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("uncensored_ai")

STATIC_DIR = Path(__file__).resolve().parent / "static"
ACTIVE_STATUSES = {"queued", "starting", "installing", "downloading", "loading", "online"}
TERMINAL_KAGGLE_STATUSES = {"complete", "error", "cancelacknowledged", "cancelled", "canceled"}


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------

def _iso(dt: Any) -> str | None:
    if isinstance(dt, datetime):
        return dt.isoformat()
    return None


def _oid(value: str) -> ObjectId:
    try:
        return ObjectId(value)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid ID format.")


def _serialize_conversation(doc: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(doc["_id"]),
        "title": doc.get("title", "New chat"),
        "pinned": bool(doc.get("pinned", False)),
        "model": doc.get("model") or settings.default_model,
        "system_prompt": doc.get("system_prompt"),
        "memory_enabled": bool(doc.get("memory_enabled", True)),
        "summary": doc.get("summary", ""),
        "message_count": int(doc.get("message_count", 0)),
        "created_at": _iso(doc.get("created_at")),
        "updated_at": _iso(doc.get("updated_at")),
    }


def _serialize_message(doc: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(doc["_id"]),
        "conversation_id": str(doc["conversation_id"]),
        "role": doc.get("role", "user"),
        "content": doc.get("content", ""),
        "model": doc.get("model", ""),
        "created_at": _iso(doc.get("created_at")),
    }


def _serialize_memory(doc: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(doc["_id"]),
        "content": doc.get("content", ""),
        "category": doc.get("category", "general"),
        "importance": int(doc.get("importance", 3)),
        "tags": doc.get("tags", []),
        "created_at": _iso(doc.get("created_at")),
        "updated_at": _iso(doc.get("updated_at")),
    }


def _serialize_runtime(doc: dict[str, Any], prefs: dict[str, Any]) -> dict[str, Any]:
    active_tabs = doc.get("active_tabs") or {}
    now = utc_now()
    stale_cutoff = now - timedelta(seconds=settings.heartbeat_stale_seconds)
    live_tabs = 0
    for ts in active_tabs.values():
        if isinstance(ts, datetime) and ts >= stale_cutoff:
            live_tabs += 1

    shutdown_for = doc.get("shutdown_scheduled_for")
    shutdown_in: int | None = None
    if isinstance(shutdown_for, datetime) and shutdown_for > now:
        shutdown_in = int((shutdown_for - now).total_seconds())

    started_at = doc.get("session_started_at")
    uptime_seconds: int | None = None
    if isinstance(started_at, datetime) and doc.get("status") in ACTIVE_STATUSES:
        uptime_seconds = max(0, int((now - started_at).total_seconds()))

    return {
        "status": doc.get("status", "offline"),
        "phase": doc.get("phase", "Offline"),
        "desired_state": doc.get("desired_state", "stopped"),
        "active_model": doc.get("active_model") or prefs.get("default_model") or settings.default_model,
        "kaggle_status": doc.get("kaggle_status", "unknown"),
        "kaggle_configured": settings.kaggle_configured,
        "machine_shape": settings.kaggle_machine_shape,
        "worker_connected": bool(doc.get("worker_url")),
        "error": doc.get("error", ""),
        "live_tabs": live_tabs,
        "shutdown_in_seconds": shutdown_in,
        "uptime_seconds": uptime_seconds,
        "tab_close_grace_seconds": int(
            prefs.get("tab_close_grace_seconds", settings.tab_close_grace_seconds)
        ),
        "idle_timeout_seconds": settings.worker_idle_timeout_seconds,
        "runtime_mode": "serverless" if settings.is_vercel else "persistent",
        "last_heartbeat_at": _iso(doc.get("last_heartbeat_at")),
        "last_worker_seen_at": _iso(doc.get("last_worker_seen_at")),
        "updated_at": _iso(doc.get("updated_at")),
    }


def _worker_headers() -> dict[str, str]:
    return {
        "Authorization": f"Bearer {settings.worker_shared_secret}",
        "Content-Type": "application/json",
    }


def _get_effective_worker_url(state: dict[str, Any]) -> str:
    return (state.get("worker_url") or settings.worker_public_url or "").strip().rstrip("/")


# ---------------------------------------------------------------------------
# GPU Lifecycle helpers
# ---------------------------------------------------------------------------

_start_lock = asyncio.Lock()


async def start_kaggle_worker(*, force: bool = False) -> dict[str, Any]:
    """Start the Kaggle GPU worker if not already starting/online."""
    db = db_manager.require_db()
    async with _start_lock:
        state = get_runtime_state(db)
        now = utc_now()
        current_status = state.get("status", "offline")

        if not force and current_status in {"online", "loading", "downloading", "installing"}:
            update_runtime_state(db, {"desired_state": "running", "shutdown_scheduled_for": None})
            return _serialize_runtime(get_runtime_state(db), get_preferences(db))

        last_push = state.get("last_push_at")
        if (
            not force
            and current_status in {"queued", "starting"}
            and isinstance(last_push, datetime)
            and (now - last_push).total_seconds() < settings.min_start_cooldown_seconds
        ):
            update_runtime_state(db, {"desired_state": "running", "shutdown_scheduled_for": None})
            return _serialize_runtime(get_runtime_state(db), get_preferences(db))

        if not settings.kaggle_configured:
            # Allow manual worker mode (e.g., if user starts notebook manually)
            update_runtime_state(
                db,
                {
                    "desired_state": "running",
                    "error": "Kaggle API credentials not configured. Start your Kaggle notebook manually or add credentials in env.",
                    "shutdown_scheduled_for": None,
                },
            )
            return _serialize_runtime(get_runtime_state(db), get_preferences(db))

        # Check if an already-configured worker is actually alive right now
        worker_url = _get_effective_worker_url(state)
        if worker_url:
            if await _ping_worker(worker_url, db):
                update_runtime_state(db, {"desired_state": "running", "shutdown_scheduled_for": None})
                return _serialize_runtime(get_runtime_state(db), get_preferences(db))

        # Check Kaggle status before double-pushing
        if not force:
            try:
                kstat = await get_kernel_status()
                ks = kstat.get("status", "")
                if ks in {"queued", "running"}:
                    update_runtime_state(
                        db,
                        {
                            "desired_state": "running",
                            "status": "starting" if ks == "running" else "queued",
                            "phase": "Kaggle notebook already running — connecting..."
                            if ks == "running"
                            else "Queued on Kaggle GPU...",
                            "kaggle_status": ks,
                            "error": "",
                            "shutdown_scheduled_for": None,
                        },
                    )
                    return _serialize_runtime(get_runtime_state(db), get_preferences(db))
            except Exception as exc:
                logger.warning("Pre-push Kaggle status check failed: %s", exc)

        # Push & start!
        try:
            await push_worker_kernel()
            update_runtime_state(
                db,
                {
                    "desired_state": "running",
                    "status": "queued",
                    "phase": "Queued on Kaggle T4 x2...",
                    "kaggle_status": "queued",
                    "error": "",
                    "last_push_at": now,
                    "session_started_at": now,
                    "shutdown_scheduled_for": None,
                    "worker_url": settings.worker_public_url or "",
                },
            )
            logger.info("Triggered Kaggle worker push: %s", settings.kaggle_kernel_slug)
        except KaggleAPIError as exc:
            logger.error("Failed to push Kaggle worker: %s", exc)
            update_runtime_state(
                db,
                {
                    "status": "error",
                    "phase": "Failed to start Kaggle",
                    "error": str(exc),
                },
            )
        return _serialize_runtime(get_runtime_state(db), get_preferences(db))


async def stop_kaggle_worker(reason: str = "Stopped by user") -> dict[str, Any]:
    """Request immediate clean exit of the Kaggle worker so GPU billing stops."""
    db = db_manager.require_db()
    state = get_runtime_state(db)
    worker_url = _get_effective_worker_url(state)

    update_runtime_state(
        db,
        {
            "desired_state": "stopped",
            "status": "stopping" if worker_url else "offline",
            "phase": f"Stopping ({reason})..." if worker_url else "Offline",
            "shutdown_scheduled_for": None,
            "error": "",
        },
    )

    if worker_url:
        try:
            async with httpx.AsyncClient(timeout=12.0) as client:
                resp = await client.post(
                    f"{worker_url}/shutdown",
                    headers=_worker_headers(),
                    json={"reason": reason},
                )
            if resp.status_code < 400:
                update_runtime_state(
                    db,
                    {
                        "status": "offline",
                        "phase": "Offline",
                        "kaggle_status": "stopping",
                        "session_started_at": None,
                        "worker_url": settings.worker_public_url or "",
                    },
                )
                logger.info("Worker shutdown accepted (%s).", reason)
        except Exception as exc:
            logger.warning("Could not reach worker /shutdown (idle watchdog will exit it): %s", exc)
            update_runtime_state(
                db,
                {
                    "status": "offline",
                    "phase": "Offline (worker will self-stop if still running)",
                    "session_started_at": None,
                },
            )

    return _serialize_runtime(get_runtime_state(db), get_preferences(db))


async def _ping_worker(worker_url: str, db: Any) -> bool:
    try:
        async with httpx.AsyncClient(timeout=6.0) as client:
            resp = await client.get(f"{worker_url}/health", headers=_worker_headers())
        if resp.status_code != 200:
            return False
        data = resp.json()
        ready = bool(data.get("ready", False))
        phase = data.get("phase") or ("Online & ready" if ready else "Loading model...")
        status_name = data.get("status") or ("online" if ready else "loading")
        updates: dict[str, Any] = {
            "status": status_name,
            "phase": phase,
            "worker_url": worker_url,
            "active_model": data.get("model") or settings.default_model,
            "last_worker_seen_at": utc_now(),
            "error": data.get("error", ""),
        }
        state = get_runtime_state(db)
        if not state.get("session_started_at"):
            updates["session_started_at"] = utc_now()
        update_runtime_state(db, updates)
        return True
    except Exception:
        return False


async def _forward_worker_heartbeat(worker_url: str) -> None:
    if not worker_url:
        return
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            await client.post(f"{worker_url}/heartbeat", headers=_worker_headers(), json={})
    except Exception:
        pass


async def _reconcile_worker_and_kaggle(db: Any) -> None:
    """Poll worker /health and Kaggle REST API status once (used by loop & Vercel heartbeat)."""
    state = get_runtime_state(db)
    now = utc_now()
    desired = state.get("desired_state", "stopped")
    current_status = state.get("status", "offline")
    worker_url = _get_effective_worker_url(state)

    if current_status not in ACTIVE_STATUSES and desired != "running":
        return

    # 1. Poll worker /health when active or starting
    alive = False
    if worker_url:
        alive = await _ping_worker(worker_url, db)
        if alive and desired == "running" and state.get("shutdown_scheduled_for") is None:
            await _forward_worker_heartbeat(worker_url)

    # 2. Reconcile with Kaggle REST API status if worker not yet responding
    if not alive and settings.kaggle_configured:
        last_push = state.get("last_push_at")
        # Give Kaggle a moment after push before trusting a stale "complete" status
        if isinstance(last_push, datetime) and (now - last_push).total_seconds() < 25:
            return
        try:
            kstat = await get_kernel_status()
            ks = kstat.get("status", "unknown")
            fail_msg = kstat.get("failureMessage", "")
            updates: dict[str, Any] = {"kaggle_status": ks}
            if ks == "queued":
                updates.update({"status": "queued", "phase": "Queued on Kaggle T4 x2..."})
            elif ks == "running" and current_status in {"offline", "queued"}:
                updates.update({"status": "starting", "phase": "Booting Kaggle VM & installing Ollama..."})
            elif ks in TERMINAL_KAGGLE_STATUSES:
                updates.update(
                    {
                        "status": "error" if ks == "error" else "offline",
                        "phase": "Kaggle run failed" if ks == "error" else "Offline",
                        "desired_state": "stopped",
                        "error": fail_msg or (f"Kaggle status: {ks}" if ks == "error" else ""),
                        "shutdown_scheduled_for": None,
                        "session_started_at": None,
                    }
                )
            update_runtime_state(db, updates)
        except Exception as exc:
            logger.debug("Kaggle status poll error: %s", exc)


async def _lifecycle_loop() -> None:
    """Periodic task (persistent hosts only): enforce tab-close timer & poll Kaggle/worker."""
    while True:
        try:
            await asyncio.sleep(15)
            db = db_manager.db
            if db is None:
                continue

            state = get_runtime_state(db)
            now = utc_now()
            desired = state.get("desired_state", "stopped")
            current_status = state.get("status", "offline")

            # 1. Check scheduled shutdown after last tab closed
            shutdown_for = state.get("shutdown_scheduled_for")
            if isinstance(shutdown_for, datetime) and now >= shutdown_for:
                if current_status in ACTIVE_STATUSES or desired == "running":
                    logger.info("Tab-close grace period expired; stopping Kaggle worker.")
                    await stop_kaggle_worker(reason="All tabs closed")
                    continue

            # 2. Safety check: stale heartbeats while running with no open tabs
            last_hb = state.get("last_heartbeat_at")
            if (
                current_status in ACTIVE_STATUSES
                and desired == "running"
                and shutdown_for is None
                and isinstance(last_hb, datetime)
                and (now - last_hb).total_seconds() > settings.heartbeat_stale_seconds
            ):
                grace = int(
                    get_preferences(db).get(
                        "tab_close_grace_seconds", settings.tab_close_grace_seconds
                    )
                )
                update_runtime_state(
                    db,
                    {
                        "shutdown_scheduled_for": now + timedelta(seconds=grace),
                        "active_tabs": {},
                    },
                )

            await _reconcile_worker_and_kaggle(db)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Lifecycle loop error: %s", exc)


# ---------------------------------------------------------------------------
# Background memory extraction & rolling summarization
# ---------------------------------------------------------------------------

async def _call_worker_non_stream(
    worker_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.2,
    num_ctx: int = 8192,
) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature, "num_ctx": num_ctx},
    }
    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(
            f"{worker_url}/api/chat",
            headers=_worker_headers(),
            json=payload,
        )
    if resp.status_code != 200:
        raise RuntimeError(f"Worker returned {resp.status_code}: {resp.text[:200]}")
    data = resp.json()
    return str(data.get("message", {}).get("content", ""))


async def _post_reply_maintenance(conversation_id: ObjectId, model: str) -> None:
    """Update rolling summary & extract durable memories asynchronously."""
    db = db_manager.db
    if db is None:
        return
    state = get_runtime_state(db)
    worker_url = _get_effective_worker_url(state)
    if not worker_url or state.get("status") != "online":
        return

    conv = db.conversations.find_one({"_id": conversation_id})
    if not conv:
        return
    prefs = get_preferences(db)
    num_ctx = int(prefs.get("num_ctx", 8192))

    # 1. Rolling summary if conversation grew past trigger
    try:
        total_msgs = db.messages.count_documents({"conversation_id": conversation_id})
        summarized_count = int(conv.get("summarized_count", 0))
        if (
            total_msgs >= settings.summary_trigger_messages
            and total_msgs - summarized_count >= 12
        ):
            older_batch_size = total_msgs - settings.max_recent_messages
            if older_batch_size > summarized_count:
                older_msgs = list(
                    db.messages.find({"conversation_id": conversation_id})
                    .sort("created_at", 1)
                    .skip(summarized_count)
                    .limit(older_batch_size - summarized_count)
                )
                if older_msgs:
                    prompt = build_summary_prompt(conv.get("summary", ""), older_msgs)
                    new_summary = strip_thinking(
                        await _call_worker_non_stream(
                            worker_url, model, prompt, temperature=0.2, num_ctx=num_ctx
                        )
                    )
                    if new_summary:
                        db.conversations.update_one(
                            {"_id": conversation_id},
                            {
                                "$set": {
                                    "summary": new_summary[:2000],
                                    "summarized_count": summarized_count + len(older_msgs),
                                }
                            },
                        )
                        logger.info("Updated rolling summary for conversation %s", conversation_id)
    except Exception as exc:
        logger.debug("Rolling summary failed: %s", exc)

    # 2. Automatic long-term memory extraction
    if prefs.get("auto_extract_memories", True) and conv.get("memory_enabled", True):
        try:
            recent_msgs = list(
                db.messages.find({"conversation_id": conversation_id})
                .sort("created_at", DESCENDING)
                .limit(6)
            )
            recent_msgs.reverse()
            if len(recent_msgs) >= 2:
                # Avoid re-running every single turn unnecessarily: run every 2 user turns or when user shares personal info
                last_user = next(
                    (m.get("content", "") for m in reversed(recent_msgs) if m.get("role") == "user"),
                    "",
                )
                user_count = db.messages.count_documents(
                    {"conversation_id": conversation_id, "role": "user"}
                )
                personal_cue = bool(
                    re.search(
                        r"\b(i am|i'm|my name|i live|i work|i use|i prefer|i hate|i love|remember|my project|building|working on)\b",
                        last_user,
                        flags=re.IGNORECASE,
                    )
                )
                if personal_cue or user_count % 3 == 0:
                    await extract_and_save_memories(
                        db, worker_url, model, conversation_id, recent_msgs, num_ctx=num_ctx
                    )
        except Exception as exc:
            logger.debug("Auto memory extraction failed: %s", exc)


async def extract_and_save_memories(
    db: Any,
    worker_url: str,
    model: str,
    conversation_id: ObjectId,
    messages: list[dict[str, Any]],
    *,
    num_ctx: int = 8192,
) -> list[dict[str, Any]]:
    prompt = build_memory_extraction_prompt(messages)
    raw = await _call_worker_non_stream(
        worker_url, model, prompt, temperature=0.1, num_ctx=num_ctx
    )
    items = parse_extracted_memories(raw)
    saved = []
    for item in items:
        doc = upsert_memory(
            db,
            content=item["content"],
            category=item["category"],
            importance=item["importance"],
            tags=item["tags"],
            source_conversation_id=conversation_id,
        )
        saved.append(_serialize_memory(doc))
    if saved:
        logger.info("Saved %d memories from conversation %s", len(saved), conversation_id)
    return saved


# ---------------------------------------------------------------------------
# FastAPI app & lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(_app: FastAPI):
    for warning in settings.validate_startup():
        logger.warning("CONFIG WARNING: %s", warning)
    db_manager.ensure_connected()
    logger.info("Connected to MongoDB Atlas database '%s'.", settings.mongodb_db_name)
    task = None if settings.is_vercel else asyncio.create_task(_lifecycle_loop())
    try:
        yield
    finally:
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        if not settings.is_vercel:
            db_manager.close()


app = FastAPI(title="UncensoredAI Control Plane", lifespan=lifespan, docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def get_db():
    return db_manager.ensure_connected()


def authed_session(request: Request, db=Depends(get_db)) -> dict[str, Any]:
    return require_session(db, request, check_csrf=True)


@app.middleware("http")
async def security_headers_middleware(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "same-origin")
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'",
    )
    return response


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------

class LoginPayload(BaseModel):
    username: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=300)


class HeartbeatPayload(BaseModel):
    tab_id: str = Field(default="default", min_length=1, max_length=80)


class ConversationCreatePayload(BaseModel):
    title: str = Field(default="New chat", max_length=140)
    model: str | None = None
    system_prompt: str | None = None
    memory_enabled: bool = True


class ConversationPatchPayload(BaseModel):
    title: str | None = Field(default=None, max_length=140)
    pinned: bool | None = None
    model: str | None = None
    system_prompt: str | None = None
    memory_enabled: bool | None = None


class ChatPayload(BaseModel):
    message: str = Field(min_length=1, max_length=40_000)
    model: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.05, le=1.0)
    num_ctx: int | None = Field(default=None, ge=1024, le=65536)


class MemoryCreatePayload(BaseModel):
    content: str = Field(min_length=3, max_length=280)
    category: str = Field(default="general", max_length=30)
    importance: int = Field(default=3, ge=1, le=5)
    tags: list[str] = Field(default_factory=list)


class MemoryPatchPayload(BaseModel):
    content: str | None = Field(default=None, min_length=3, max_length=280)
    category: str | None = Field(default=None, max_length=30)
    importance: int | None = Field(default=None, ge=1, le=5)
    tags: list[str] | None = None


class PreferencesPatchPayload(BaseModel):
    auto_start_on_login: bool | None = None
    default_model: str | None = None
    system_prompt: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.05, le=1.0)
    num_ctx: int | None = Field(default=None, ge=1024, le=65536)
    memory_enabled: bool | None = None
    auto_extract_memories: bool | None = None
    show_thinking: bool | None = None
    tab_close_grace_seconds: int | None = Field(default=None, ge=15, le=900)


class WorkerRegisterPayload(BaseModel):
    worker_url: str = Field(min_length=8, max_length=300)
    model: str = ""
    phase: str = "Starting..."
    status: str = "starting"


class WorkerStatusPayload(BaseModel):
    status: str = "starting"
    phase: str = ""
    model: str = ""
    error: str = ""


# ---------------------------------------------------------------------------
# Public routes (NO Kaggle trigger allowed here!)
# ---------------------------------------------------------------------------

@app.get("/api/health")
async def public_health():
    return {"ok": True, "service": "uncensored-ai-control-plane"}


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/auth/me")
async def auth_me(request: Request, db=Depends(get_db)):
    session = get_session(db, request)
    if not session:
        return {"authenticated": False}
    prefs = get_preferences(db)
    state = get_runtime_state(db)
    return {
        "authenticated": True,
        "username": session.get("username", settings.owner_username),
        "csrf_token": session.get("csrf_token", ""),
        "preferences": {
            k: v for k, v in prefs.items() if k not in {"_id", "updated_at"}
        },
        "gpu": _serialize_runtime(state, prefs),
    }


@app.post("/api/auth/login")
async def auth_login(payload: LoginPayload, request: Request, response: Response, db=Depends(get_db)):
    check_cf_access(request)
    ip = get_client_ip(request)
    check_login_rate_limit(db, ip)

    username_ok = payload.username.strip() == settings.owner_username
    password_ok = verify_password(payload.password, settings.owner_password_hash)
    if not (username_ok and password_ok):
        record_login_failure(db, ip)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
        )

    clear_login_failures(db, ip)
    raw_token, csrf_token, _ = create_session(db, request)
    max_age = settings.session_ttl_hours * 3600

    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=raw_token,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="lax",
        max_age=max_age,
        path="/",
    )
    response.set_cookie(
        key=CSRF_COOKIE_NAME,
        value=csrf_token,
        httponly=False,
        secure=settings.cookie_secure,
        samesite="lax",
        max_age=max_age,
        path="/",
    )

    prefs = get_preferences(db)
    # Only auto-wake Kaggle *after* successful authentication!
    if prefs.get("auto_start_on_login", True):
        update_runtime_state(
            db,
            {
                "last_heartbeat_at": utc_now(),
                "shutdown_scheduled_for": None,
            },
        )
        if settings.is_vercel:
            # Serverless: await directly so the container doesn't freeze before Kaggle receives the push
            await start_kaggle_worker()
        else:
            asyncio.create_task(start_kaggle_worker())

    return {
        "authenticated": True,
        "username": settings.owner_username,
        "csrf_token": csrf_token,
    }


@app.post("/api/auth/logout")
async def auth_logout(request: Request, response: Response, db=Depends(get_db)):
    revoke_session(db, request)
    response.delete_cookie(SESSION_COOKIE_NAME, path="/")
    response.delete_cookie(CSRF_COOKIE_NAME, path="/")
    return {"ok": True}


# ---------------------------------------------------------------------------
# Worker callback routes (protected by WORKER_SHARED_SECRET bearer token)
# ---------------------------------------------------------------------------

@app.post("/api/worker/register")
async def worker_register(payload: WorkerRegisterPayload, request: Request, db=Depends(get_db)):
    verify_worker_bearer(request)
    url = payload.worker_url.strip().rstrip("/")
    if not url.startswith("https://"):
        raise HTTPException(status_code=400, detail="Worker URL must use HTTPS.")
    now = utc_now()
    update_runtime_state(
        db,
        {
            "worker_url": url,
            "active_model": payload.model or settings.default_model,
            "status": payload.status or "starting",
            "phase": payload.phase or "Tunnel connected",
            "last_worker_seen_at": now,
            "error": "",
        },
    )
    logger.info("Registered worker tunnel URL: %s (status=%s)", url, payload.status)
    return {"ok": True}


@app.post("/api/worker/status")
async def worker_status(payload: WorkerStatusPayload, request: Request, db=Depends(get_db)):
    verify_worker_bearer(request)
    updates: dict[str, Any] = {
        "status": payload.status or "starting",
        "phase": payload.phase or "",
        "last_worker_seen_at": utc_now(),
        "error": payload.error or "",
    }
    if payload.model:
        updates["active_model"] = payload.model
    if payload.status == "offline":
        updates["session_started_at"] = None
        updates["desired_state"] = "stopped"
    update_runtime_state(db, updates)
    return {"ok": True}


# ---------------------------------------------------------------------------
# GPU lifecycle routes (authenticated owner only)
# ---------------------------------------------------------------------------

@app.get("/api/gpu/status")
async def gpu_status(_session=Depends(authed_session), db=Depends(get_db)):
    state = get_runtime_state(db)
    prefs = get_preferences(db)
    return _serialize_runtime(state, prefs)


@app.post("/api/gpu/start")
async def gpu_start(
    force: bool = Query(default=False),
    _session=Depends(authed_session),
    db=Depends(get_db),
):
    update_runtime_state(db, {"last_heartbeat_at": utc_now(), "shutdown_scheduled_for": None})
    return await start_kaggle_worker(force=force)


@app.post("/api/gpu/stop")
async def gpu_stop(_session=Depends(authed_session)):
    return await stop_kaggle_worker(reason="Manual stop")


@app.post("/api/gpu/heartbeat")
async def gpu_heartbeat(payload: HeartbeatPayload, _session=Depends(authed_session), db=Depends(get_db)):
    now = utc_now()
    safe_tab = re.sub(r"[^a-zA-Z0-9_\-]", "", payload.tab_id)[:64] or "default"
    state = get_runtime_state(db)
    active_tabs = dict(state.get("active_tabs") or {})
    stale_cutoff = now - timedelta(seconds=settings.heartbeat_stale_seconds)
    active_tabs = {
        tid: ts for tid, ts in active_tabs.items() if isinstance(ts, datetime) and ts >= stale_cutoff
    }
    active_tabs[safe_tab] = now

    update_runtime_state(
        db,
        {
            "active_tabs": active_tabs,
            "last_heartbeat_at": now,
            "shutdown_scheduled_for": None,
        },
    )

    if settings.is_vercel:
        # On Vercel there is no background loop: reconcile worker/Kaggle status inline on each heartbeat
        await _reconcile_worker_and_kaggle(db)
    else:
        worker_url = _get_effective_worker_url(state)
        if worker_url and state.get("status") in ACTIVE_STATUSES:
            asyncio.create_task(_forward_worker_heartbeat(worker_url))

    return _serialize_runtime(get_runtime_state(db), get_preferences(db))


@app.post("/api/gpu/tab-closing")
async def gpu_tab_closing(request: Request, db=Depends(get_db)):
    # sendBeacon cannot attach custom X-CSRF-Token headers, so enforce cookie + Origin check
    session = get_session(db, request)
    if not session:
        return {"ok": False}
    origin = request.headers.get("origin", "").rstrip("/")
    expected = settings.app_base_url or f"{request.url.scheme}://{request.url.netloc}"
    if origin and origin != expected:
        raise HTTPException(status_code=403, detail="Cross-origin denied.")

    tab_id = "default"
    try:
        raw = await request.body()
        if raw:
            data = json.loads(raw.decode("utf-8"))
            tab_id = str(data.get("tab_id", "default"))
    except Exception:
        pass

    safe_tab = re.sub(r"[^a-zA-Z0-9_\-]", "", tab_id)[:64] or "default"
    now = utc_now()
    state = get_runtime_state(db)
    prefs = get_preferences(db)
    stale_cutoff = now - timedelta(seconds=settings.heartbeat_stale_seconds)
    active_tabs = {
        tid: ts
        for tid, ts in (state.get("active_tabs") or {}).items()
        if isinstance(ts, datetime) and ts >= stale_cutoff and tid != safe_tab
    }

    updates: dict[str, Any] = {"active_tabs": active_tabs}
    if not active_tabs and (state.get("status") in ACTIVE_STATUSES or state.get("desired_state") == "running"):
        grace = int(prefs.get("tab_close_grace_seconds", settings.tab_close_grace_seconds))
        updates["shutdown_scheduled_for"] = now + timedelta(seconds=grace)
        logger.info("Last tab closed; scheduling Kaggle shutdown in %ds.", grace)
    update_runtime_state(db, updates)
    return {"ok": True, "remaining_tabs": len(active_tabs)}


# ---------------------------------------------------------------------------
# Preferences
# ---------------------------------------------------------------------------

@app.get("/api/preferences")
async def read_preferences(_session=Depends(authed_session), db=Depends(get_db)):
    prefs = get_preferences(db)
    return {k: v for k, v in prefs.items() if k not in {"_id", "updated_at"}}


@app.patch("/api/preferences")
async def update_preferences(payload: PreferencesPatchPayload, _session=Depends(authed_session), db=Depends(get_db)):
    changes = payload.model_dump(exclude_none=True)
    if changes:
        changes["updated_at"] = utc_now()
        db.preferences.update_one({"_id": "owner"}, {"$set": changes}, upsert=True)
    prefs = get_preferences(db)
    return {k: v for k, v in prefs.items() if k not in {"_id", "updated_at"}}


# ---------------------------------------------------------------------------
# Conversations
# ---------------------------------------------------------------------------

@app.get("/api/conversations")
async def list_conversations(
    q: str = Query(default=""),
    _session=Depends(authed_session),
    db=Depends(get_db),
):
    query_filter: dict[str, Any] = {}
    if q.strip():
        escaped = re.escape(q.strip())
        query_filter["title"] = {"$regex": escaped, "$options": "i"}
    docs = (
        db.conversations.find(query_filter)
        .sort([("pinned", DESCENDING), ("updated_at", DESCENDING)])
        .limit(200)
    )
    return {"conversations": [_serialize_conversation(d) for d in docs]}


@app.post("/api/conversations")
async def create_conversation(
    payload: ConversationCreatePayload,
    _session=Depends(authed_session),
    db=Depends(get_db),
):
    prefs = get_preferences(db)
    now = utc_now()
    doc = {
        "title": payload.title.strip() or "New chat",
        "pinned": False,
        "model": payload.model or prefs.get("default_model") or settings.default_model,
        "system_prompt": payload.system_prompt,
        "memory_enabled": payload.memory_enabled,
        "summary": "",
        "summarized_count": 0,
        "message_count": 0,
        "created_at": now,
        "updated_at": now,
    }
    res = db.conversations.insert_one(doc)
    doc["_id"] = res.inserted_id
    return _serialize_conversation(doc)


@app.get("/api/conversations/{conversation_id}")
async def get_conversation(
    conversation_id: str,
    _session=Depends(authed_session),
    db=Depends(get_db),
):
    cid = _oid(conversation_id)
    conv = db.conversations.find_one({"_id": cid})
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    msgs = db.messages.find({"conversation_id": cid}).sort("created_at", 1)
    return {
        "conversation": _serialize_conversation(conv),
        "messages": [_serialize_message(m) for m in msgs],
    }


@app.patch("/api/conversations/{conversation_id}")
async def patch_conversation(
    conversation_id: str,
    payload: ConversationPatchPayload,
    _session=Depends(authed_session),
    db=Depends(get_db),
):
    cid = _oid(conversation_id)
    changes = payload.model_dump(exclude_none=True)
    if changes:
        changes["updated_at"] = utc_now()
        db.conversations.update_one({"_id": cid}, {"$set": changes})
    conv = db.conversations.find_one({"_id": cid})
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return _serialize_conversation(conv)


@app.delete("/api/conversations/{conversation_id}")
async def delete_conversation(
    conversation_id: str,
    _session=Depends(authed_session),
    db=Depends(get_db),
):
    cid = _oid(conversation_id)
    res = db.conversations.delete_one({"_id": cid})
    if res.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    db.messages.delete_many({"conversation_id": cid})
    return {"ok": True}


@app.get("/api/conversations/{conversation_id}/export")
async def export_conversation(
    conversation_id: str,
    format: str = Query(default="md"),
    _session=Depends(authed_session),
    db=Depends(get_db),
):
    cid = _oid(conversation_id)
    conv = db.conversations.find_one({"_id": cid})
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    msgs = list(db.messages.find({"conversation_id": cid}).sort("created_at", 1))
    if format == "json":
        return JSONResponse(
            {
                "conversation": _serialize_conversation(conv),
                "messages": [_serialize_message(m) for m in msgs],
            }
        )
    lines = [f"# {conv.get('title', 'Chat')}", ""]
    for m in msgs:
        role = m.get("role", "user").capitalize()
        lines.append(f"## {role}")
        lines.append("")
        lines.append(m.get("content", ""))
        lines.append("")
    return PlainTextResponse("\n".join(lines), media_type="text/markdown")


# ---------------------------------------------------------------------------
# Streaming Chat (SSE)
# ---------------------------------------------------------------------------

def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _auto_title(text: str) -> str:
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) <= 52:
        return clean
    return clean[:50].rsplit(" ", 1)[0] + "..."


async def _stream_completion(
    db: Any,
    conv: dict[str, Any],
    user_query: str,
    *,
    model: str,
    temperature: float,
    top_p: float,
    num_ctx: int,
) -> AsyncGenerator[str, None]:
    state = get_runtime_state(db)
    worker_url = _get_effective_worker_url(state)
    if not worker_url or state.get("status") != "online":
        yield _sse(
            "error",
            {"message": "GPU worker is not online yet. Wait for it to finish loading and try again."},
        )
        return

    prefs = get_preferences(db)
    system_prompt = (conv.get("system_prompt") or "").strip() or prefs.get(
        "system_prompt", settings.default_system_prompt
    )
    memory_enabled = bool(prefs.get("memory_enabled", True) and conv.get("memory_enabled", True))

    llm_messages = build_messages_for_llm(
        db,
        conv,
        user_query,
        system_prompt=system_prompt,
        memory_enabled=memory_enabled,
    )

    payload = {
        "model": model,
        "messages": llm_messages,
        "stream": True,
        "options": {
            "temperature": temperature,
            "top_p": top_p,
            "num_ctx": num_ctx,
        },
    }

    full_parts: list[str] = []
    full_thinking: list[str] = []

    try:
        timeout = httpx.Timeout(connect=15.0, read=180.0, write=30.0, pool=15.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream(
                "POST",
                f"{worker_url}/api/chat",
                headers=_worker_headers(),
                json=payload,
            ) as resp:
                if resp.status_code != 200:
                    body = (await resp.aread()).decode("utf-8", errors="replace")[:300]
                    yield _sse("error", {"message": f"Model server error ({resp.status_code}): {body}"})
                    return

                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if chunk.get("error"):
                        yield _sse("error", {"message": str(chunk["error"])})
                        return
                    msg = chunk.get("message") or {}
                    thinking_delta = msg.get("thinking") or ""
                    content_delta = msg.get("content") or ""
                    if thinking_delta:
                        full_thinking.append(thinking_delta)
                        yield _sse("thinking", {"delta": thinking_delta})
                    if content_delta:
                        full_parts.append(content_delta)
                        yield _sse("token", {"delta": content_delta})
                    if chunk.get("done"):
                        break
    except asyncio.CancelledError:
        pass
    except Exception as exc:
        logger.warning("Streaming error: %s", exc)
        if not full_parts:
            yield _sse("error", {"message": f"Stream interrupted: {exc}"})
            return

    assembled = "".join(full_parts)
    if full_thinking and "<think>" not in assembled.lower():
        assembled = f"<think>{''.join(full_thinking)}</think>\n{assembled}"

    now = utc_now()
    assistant_doc = {
        "conversation_id": conv["_id"],
        "role": "assistant",
        "content": assembled,
        "model": model,
        "created_at": now,
    }
    res = db.messages.insert_one(assistant_doc)
    assistant_doc["_id"] = res.inserted_id

    count = db.messages.count_documents({"conversation_id": conv["_id"]})
    db.conversations.update_one(
        {"_id": conv["_id"]},
        {"$set": {"updated_at": now, "message_count": count, "model": model}},
    )

    yield _sse("done", {"message": _serialize_message(assistant_doc), "message_count": count})
    if not settings.is_vercel:
        asyncio.create_task(_post_reply_maintenance(conv["_id"], model))


@app.post("/api/conversations/{conversation_id}/chat")
async def chat_stream(
    conversation_id: str,
    payload: ChatPayload,
    background_tasks: BackgroundTasks,
    _session=Depends(authed_session),
    db=Depends(get_db),
):
    cid = _oid(conversation_id)
    conv = db.conversations.find_one({"_id": cid})
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")

    state = get_runtime_state(db)
    if state.get("status") != "online":
        raise HTTPException(
            status_code=503,
            detail="GPU backend is not online yet. Please wait for Kaggle to finish loading.",
        )

    prefs = get_preferences(db)
    model = payload.model or conv.get("model") or prefs.get("default_model") or settings.default_model
    temperature = payload.temperature if payload.temperature is not None else float(prefs.get("temperature", 0.7))
    top_p = payload.top_p if payload.top_p is not None else float(prefs.get("top_p", 0.9))
    num_ctx = payload.num_ctx if payload.num_ctx is not None else int(prefs.get("num_ctx", 8192))

    now = utc_now()
    user_doc = {
        "conversation_id": cid,
        "role": "user",
        "content": payload.message.strip(),
        "model": model,
        "created_at": now,
    }
    db.messages.insert_one(user_doc)

    new_count = db.messages.count_documents({"conversation_id": cid})
    conv_updates: dict[str, Any] = {"updated_at": now, "message_count": new_count}
    if conv.get("title", "New chat") == "New chat" and new_count == 1:
        conv_updates["title"] = _auto_title(payload.message)
        conv["title"] = conv_updates["title"]
    db.conversations.update_one({"_id": cid}, {"$set": conv_updates})

    async def gen():
        yield _sse("meta", {"title": conv.get("title", "New chat"), "model": model})
        async for chunk in _stream_completion(
            db,
            conv,
            payload.message.strip(),
            model=model,
            temperature=temperature,
            top_p=top_p,
            num_ctx=num_ctx,
        ):
            yield chunk

    if settings.is_vercel:
        background_tasks.add_task(_post_reply_maintenance, cid, model)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        background=background_tasks if settings.is_vercel else None,
    )


@app.post("/api/conversations/{conversation_id}/regenerate")
async def regenerate_stream(
    conversation_id: str,
    background_tasks: BackgroundTasks,
    _session=Depends(authed_session),
    db=Depends(get_db),
):
    cid = _oid(conversation_id)
    conv = db.conversations.find_one({"_id": cid})
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    state = get_runtime_state(db)
    if state.get("status") != "online":
        raise HTTPException(status_code=503, detail="GPU backend is not online yet.")

    last_msg = db.messages.find_one({"conversation_id": cid}, sort=[("created_at", DESCENDING)])
    if last_msg and last_msg.get("role") == "assistant":
        db.messages.delete_one({"_id": last_msg["_id"]})

    last_user = db.messages.find_one(
        {"conversation_id": cid, "role": "user"}, sort=[("created_at", DESCENDING)]
    )
    if not last_user:
        raise HTTPException(status_code=400, detail="No user message to regenerate from.")

    prefs = get_preferences(db)
    model = conv.get("model") or prefs.get("default_model") or settings.default_model
    temperature = float(prefs.get("temperature", 0.7))
    top_p = float(prefs.get("top_p", 0.9))
    num_ctx = int(prefs.get("num_ctx", 8192))

    async def gen():
        yield _sse("meta", {"title": conv.get("title", "New chat"), "model": model})
        async for chunk in _stream_completion(
            db,
            conv,
            last_user.get("content", ""),
            model=model,
            temperature=temperature,
            top_p=top_p,
            num_ctx=num_ctx,
        ):
            yield chunk

    if settings.is_vercel:
        background_tasks.add_task(_post_reply_maintenance, cid, model)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        background=background_tasks if settings.is_vercel else None,
    )


# ---------------------------------------------------------------------------
# Long-term memories
# ---------------------------------------------------------------------------

@app.get("/api/memories")
async def list_memories(
    q: str = Query(default=""),
    _session=Depends(authed_session),
    db=Depends(get_db),
):
    filt: dict[str, Any] = {}
    if q.strip():
        escaped = re.escape(q.strip())
        filt = {
            "$or": [
                {"content": {"$regex": escaped, "$options": "i"}},
                {"category": {"$regex": escaped, "$options": "i"}},
                {"tags": {"$regex": escaped, "$options": "i"}},
            ]
        }
    docs = (
        db.memories.find(filt)
        .sort([("importance", DESCENDING), ("updated_at", DESCENDING)])
        .limit(200)
    )
    return {"memories": [_serialize_memory(d) for d in docs]}


@app.post("/api/memories")
async def create_memory(
    payload: MemoryCreatePayload,
    _session=Depends(authed_session),
    db=Depends(get_db),
):
    doc = upsert_memory(
        db,
        content=payload.content,
        category=payload.category.lower().strip() or "general",
        importance=payload.importance,
        tags=[t.strip().lower()[:30] for t in payload.tags if t.strip()][:6],
    )
    return _serialize_memory(doc)


@app.patch("/api/memories/{memory_id}")
async def patch_memory(
    memory_id: str,
    payload: MemoryPatchPayload,
    _session=Depends(authed_session),
    db=Depends(get_db),
):
    mid = _oid(memory_id)
    changes = payload.model_dump(exclude_none=True)
    if changes:
        changes["updated_at"] = utc_now()
        db.memories.update_one({"_id": mid}, {"$set": changes})
    doc = db.memories.find_one({"_id": mid})
    if not doc:
        raise HTTPException(status_code=404, detail="Memory not found.")
    return _serialize_memory(doc)


@app.delete("/api/memories/{memory_id}")
async def delete_memory(
    memory_id: str,
    _session=Depends(authed_session),
    db=Depends(get_db),
):
    mid = _oid(memory_id)
    res = db.memories.delete_one({"_id": mid})
    if res.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Memory not found.")
    return {"ok": True}


@app.post("/api/conversations/{conversation_id}/extract-memories")
async def trigger_extract_memories(
    conversation_id: str,
    _session=Depends(authed_session),
    db=Depends(get_db),
):
    cid = _oid(conversation_id)
    state = get_runtime_state(db)
    worker_url = _get_effective_worker_url(state)
    if not worker_url or state.get("status") != "online":
        raise HTTPException(status_code=503, detail="GPU backend must be online to extract memories.")
    msgs = list(db.messages.find({"conversation_id": cid}).sort("created_at", DESCENDING).limit(20))
    msgs.reverse()
    if not msgs:
        return {"saved": []}
    prefs = get_preferences(db)
    model = state.get("active_model") or prefs.get("default_model") or settings.default_model
    saved = await extract_and_save_memories(
        db, worker_url, model, cid, msgs, num_ctx=int(prefs.get("num_ctx", 8192))
    )
    return {"saved": saved}
