"""Security helpers: scrypt password hashing, sessions, rate limiting, bearer auth."""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
from datetime import timedelta
from typing import Any

from fastapi import HTTPException, Request, status
from pymongo.database import Database

from .config import settings
from .db import utc_now

SESSION_COOKIE_NAME = "ua_session"
CSRF_COOKIE_NAME = "ua_csrf"
MAX_FAILED_ATTEMPTS = 8
LOCKOUT_MINUTES = 15


def hash_password(password: str, *, n: int = 2**14, r: int = 8, p: int = 1) -> str:
    """Create a portable stdlib scrypt password hash string."""
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=32)
    salt_b64 = base64.b64encode(salt).decode("ascii")
    dk_b64 = base64.b64encode(dk).decode("ascii")
    return f"scrypt${n}${r}${p}${salt_b64}${dk_b64}"


def verify_password(password: str, encoded: str) -> bool:
    """Verify a plaintext password against a scrypt hash in constant time."""
    if not encoded or not encoded.startswith("scrypt$"):
        return False
    try:
        _, n_s, r_s, p_s, salt_b64, dk_b64 = encoded.split("$", 5)
        n, r, p = int(n_s), int(r_s), int(p_s)
        salt = base64.b64decode(salt_b64.encode("ascii"))
        expected = base64.b64decode(dk_b64.encode("ascii"))
        actual = hashlib.scrypt(
            password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=len(expected)
        )
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def _token_digest(raw_token: str) -> str:
    key = (settings.session_secret or "insecure-dev-key").encode("utf-8")
    return hmac.new(key, raw_token.encode("utf-8"), hashlib.sha256).hexdigest()


def verify_worker_bearer(request: Request) -> None:
    """Require Authorization: Bearer <WORKER_SHARED_SECRET>."""
    if not settings.worker_shared_secret:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="WORKER_SHARED_SECRET is not configured.",
        )
    auth = request.headers.get("authorization", "")
    if not auth.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing bearer token.",
        )
    provided = auth[7:].strip()
    if not hmac.compare_digest(provided, settings.worker_shared_secret):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid worker token.",
        )


def check_cf_access(request: Request) -> None:
    """Optionally enforce Cloudflare Access authenticated email header."""
    allowed = settings.cf_access_allowed_email
    if not allowed:
        return
    email = request.headers.get("cf-access-authenticated-user-email", "").strip().lower()
    if not email or not hmac.compare_digest(email, allowed):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cloudflare Access identity mismatch.",
        )


def get_client_ip(request: Request) -> str:
    cf_ip = request.headers.get("cf-connecting-ip")
    if cf_ip:
        return cf_ip.strip()
    fwd = request.headers.get("x-forwarded-for")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def check_login_rate_limit(db: Database, ip: str) -> None:
    doc = db.login_attempts.find_one({"key": f"ip:{ip}"})
    if not doc:
        return
    now = utc_now()
    locked_until = doc.get("locked_until")
    if locked_until and locked_until > now:
        remaining = int((locked_until - now).total_seconds())
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Too many failed attempts. Try again in {max(1, remaining)}s.",
        )


def record_login_failure(db: Database, ip: str) -> None:
    now = utc_now()
    key = f"ip:{ip}"
    doc = db.login_attempts.find_one({"key": key}) or {}
    count = int(doc.get("count", 0)) + 1
    locked_until = (
        now + timedelta(minutes=LOCKOUT_MINUTES)
        if count >= MAX_FAILED_ATTEMPTS
        else None
    )
    expires_at = now + timedelta(minutes=LOCKOUT_MINUTES * 2)
    db.login_attempts.update_one(
        {"key": key},
        {
            "$set": {
                "count": count,
                "locked_until": locked_until,
                "expires_at": expires_at,
                "updated_at": now,
            }
        },
        upsert=True,
    )


def clear_login_failures(db: Database, ip: str) -> None:
    db.login_attempts.delete_one({"key": f"ip:{ip}"})


def create_session(db: Database, request: Request) -> tuple[str, str, dict[str, Any]]:
    raw_token = secrets.token_urlsafe(32)
    csrf_token = secrets.token_urlsafe(24)
    now = utc_now()
    expires_at = now + timedelta(hours=settings.session_ttl_hours)
    session_doc = {
        "token_hash": _token_digest(raw_token),
        "csrf_token": csrf_token,
        "username": settings.owner_username,
        "ip": get_client_ip(request),
        "user_agent": request.headers.get("user-agent", "")[:300],
        "created_at": now,
        "last_seen_at": now,
        "expires_at": expires_at,
    }
    db.sessions.insert_one(session_doc)
    return raw_token, csrf_token, session_doc


def get_session(db: Database, request: Request) -> dict[str, Any] | None:
    check_cf_access(request)
    raw_token = request.cookies.get(SESSION_COOKIE_NAME)
    if not raw_token:
        return None
    digest = _token_digest(raw_token)
    doc = db.sessions.find_one({"token_hash": digest})
    if not doc:
        return None
    if doc.get("expires_at") and doc["expires_at"] < utc_now():
        db.sessions.delete_one({"_id": doc["_id"]})
        return None
    return doc


def require_session(db: Database, request: Request, *, check_csrf: bool = False) -> dict[str, Any]:
    session = get_session(db, request)
    if not session:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )
    if check_csrf and request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        # Allow navigator.sendBeacon (which cannot send custom headers) via same-origin check
        header_csrf = request.headers.get("x-csrf-token", "")
        if header_csrf:
            if not hmac.compare_digest(header_csrf, session.get("csrf_token", "")):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Invalid CSRF token.",
                )
        else:
            origin = request.headers.get("origin", "").rstrip("/")
            expected_origin = settings.app_base_url or f"{request.url.scheme}://{request.url.netloc}"
            if origin and origin != expected_origin:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Cross-origin request denied.",
                )
    return session


def revoke_session(db: Database, request: Request) -> None:
    raw_token = request.cookies.get(SESSION_COOKIE_NAME)
    if raw_token:
        db.sessions.delete_one({"token_hash": _token_digest(raw_token)})
