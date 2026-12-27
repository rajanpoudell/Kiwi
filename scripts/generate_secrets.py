#!/usr/bin/env python3
"""Generate strong credentials for UncensoredAI (.env and Kaggle secrets.json)."""

from __future__ import annotations

import base64
import getpass
import hashlib
import json
import secrets


def hash_password(password: str, *, n: int = 2**14, r: int = 8, p: int = 1) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=32)
    return (
        f"scrypt${n}${r}${p}$"
        f"{base64.b64encode(salt).decode('ascii')}$"
        f"{base64.b64encode(dk).decode('ascii')}"
    )


def main() -> None:
    print("=== UncensoredAI Secret Generator ===\n")
    pw1 = getpass.getpass("Choose owner login password: ")
    pw2 = getpass.getpass("Confirm password: ")
    if not pw1 or pw1 != pw2:
        raise SystemExit("Passwords did not match or were empty.")

    pw_hash = hash_password(pw1)
    session_secret = secrets.token_hex(32)
    worker_secret = secrets.token_hex(32)

    print("\n--- Paste into your Control Plane environment (.env / Render / Railway) ---")
    print(f"OWNER_PASSWORD_HASH={pw_hash}")
    print(f"SESSION_SECRET={session_secret}")
    print(f"WORKER_SHARED_SECRET={worker_secret}")

    sample_kaggle = {
        "CONTROL_PLANE_URL": "https://ai.mydomain.com",
        "WORKER_SHARED_SECRET": worker_secret,
        "CLOUDFLARE_TUNNEL_TOKEN": "PASTE_YOUR_CLOUDFLARE_TUNNEL_TOKEN_OR_LEAVE_EMPTY_FOR_QUICK_TUNNEL",
        "WORKER_PUBLIC_URL": "https://llm.mydomain.com",
        "OLLAMA_MODEL": "kiwi_kiwi/Qwen3.8-abliterated-27b:q4k",
        "OLLAMA_NUM_CTX": 8192,
        "IDLE_TIMEOUT_SECONDS": 120,
    }
    print("\n--- Save as secrets.json and upload to your PRIVATE Kaggle dataset ---")
    print(json.dumps(sample_kaggle, indent=2))
    print("\nKeep these values private. Do NOT commit .env or secrets.json to Git.")


if __name__ == "__main__":
    main()
