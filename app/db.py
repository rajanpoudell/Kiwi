"""MongoDB Atlas database layer."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pymongo import ASCENDING, DESCENDING, TEXT, MongoClient
from pymongo.database import Database
from pymongo.errors import PyMongoError

from .config import settings


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class DatabaseManager:
    def __init__(self) -> None:
        self.client: MongoClient | None = None
        self.db: Database | None = None
        self._indexes_ensured: bool = False

    def connect(self) -> None:
        if self.client is not None and self.db is not None:
            return
        if not settings.mongodb_uri:
            raise RuntimeError("MONGODB_URI is not configured.")
        self.client = MongoClient(
            settings.mongodb_uri,
            serverSelectionTimeoutMS=10_000,
            connectTimeoutMS=10_000,
            maxPoolSize=5 if settings.is_vercel else 20,
            retryWrites=True,
            tz_aware=True,
        )
        self.db = self.client[settings.mongodb_db_name]
        # Verify connectivity early
        self.client.admin.command("ping")
        if not self._indexes_ensured:
            self._ensure_indexes()
            self._indexes_ensured = True

    def ensure_connected(self) -> Database:
        """Serverless-safe lazy connection (reused across warm invocations)."""
        if self.db is None:
            self.connect()
        return self.require_db()

    def close(self) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None
            self.db = None
            self._indexes_ensured = False

    def require_db(self) -> Database:
        if self.db is None:
            raise RuntimeError("Database is not connected.")
        return self.db

    def _ensure_indexes(self) -> None:
        db = self.require_db()

        # Sessions with automatic TTL cleanup
        db.sessions.create_index("token_hash", unique=True)
        db.sessions.create_index("expires_at", expireAfterSeconds=0)

        # Login rate limiting with TTL cleanup
        db.login_attempts.create_index("key", unique=True)
        db.login_attempts.create_index("expires_at", expireAfterSeconds=0)

        # Conversations & Messages
        db.conversations.create_index(
            [("pinned", DESCENDING), ("updated_at", DESCENDING)]
        )
        db.messages.create_index(
            [("conversation_id", ASCENDING), ("created_at", ASCENDING)]
        )
        try:
            db.messages.create_index(
                [("content", TEXT)],
                name="messages_content_text",
                default_language="english",
            )
        except PyMongoError:
            pass

        # Long-term memories
        db.memories.create_index([("importance", DESCENDING), ("updated_at", DESCENDING)])
        db.memories.create_index("key_norm", unique=True)
        try:
            db.memories.create_index(
                [("content", TEXT), ("category", TEXT), ("tags", TEXT)],
                name="memories_text",
                default_language="english",
            )
        except PyMongoError:
            pass

        # Ensure singleton runtime_state & preferences documents exist
        db.runtime_state.update_one(
            {"_id": "kaggle_worker"},
            {
                "$setOnInsert": {
                    "desired_state": "stopped",
                    "status": "offline",
                    "phase": "Offline",
                    "worker_url": settings.worker_public_url or "",
                    "active_model": settings.default_model,
                    "kaggle_status": "unknown",
                    "error": "",
                    "last_push_at": None,
                    "last_heartbeat_at": None,
                    "last_worker_seen_at": None,
                    "shutdown_scheduled_for": None,
                    "session_started_at": None,
                    "active_tabs": {},
                    "updated_at": utc_now(),
                }
            },
            upsert=True,
        )

        db.preferences.update_one(
            {"_id": "owner"},
            {
                "$setOnInsert": {
                    "auto_start_on_login": settings.auto_start_on_login,
                    "default_model": settings.default_model,
                    "system_prompt": settings.default_system_prompt,
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "num_ctx": 8192,
                    "memory_enabled": True,
                    "auto_extract_memories": settings.auto_extract_memories,
                    "show_thinking": True,
                    "tab_close_grace_seconds": settings.tab_close_grace_seconds,
                    "updated_at": utc_now(),
                }
            },
            upsert=True,
        )


db_manager = DatabaseManager()


def get_runtime_state(db: Database) -> dict[str, Any]:
    return db.runtime_state.find_one({"_id": "kaggle_worker"}) or {}


def update_runtime_state(db: Database, updates: dict[str, Any]) -> None:
    payload = dict(updates)
    payload["updated_at"] = utc_now()
    db.runtime_state.update_one(
        {"_id": "kaggle_worker"},
        {"$set": payload},
        upsert=True,
    )


def get_preferences(db: Database) -> dict[str, Any]:
    doc = db.preferences.find_one({"_id": "owner"})
    if doc:
        return doc
    return {
        "_id": "owner",
        "auto_start_on_login": settings.auto_start_on_login,
        "default_model": settings.default_model,
        "system_prompt": settings.default_system_prompt,
        "temperature": 0.7,
        "top_p": 0.9,
        "num_ctx": 8192,
        "memory_enabled": True,
        "auto_extract_memories": settings.auto_extract_memories,
        "show_thinking": True,
        "tab_close_grace_seconds": settings.tab_close_grace_seconds,
    }
