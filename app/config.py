"""Environment configuration for the UncensoredAI Control Plane."""

from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int, minimum: int = 0) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return max(minimum, int(raw.strip()))
    except ValueError:
        return default


def _csv(name: str) -> list[str]:
    raw = os.getenv(name, "")
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    # Runtime environment
    is_vercel: bool

    # Auth
    owner_username: str
    owner_password_hash: str
    session_secret: str
    cookie_secure: bool
    session_ttl_hours: int
    cf_access_allowed_email: str
    app_base_url: str

    # MongoDB
    mongodb_uri: str
    mongodb_db_name: str

    # Worker
    worker_shared_secret: str
    worker_public_url: str
    default_model: str
    default_system_prompt: str

    # Kaggle
    kaggle_username: str
    kaggle_key: str
    kaggle_api_token: str
    kaggle_kernel_slug: str
    kaggle_secrets_dataset: str
    kaggle_extra_datasets: list[str]
    kaggle_machine_shape: str

    # Lifecycle
    auto_start_on_login: bool
    tab_close_grace_seconds: int
    worker_idle_timeout_seconds: int
    heartbeat_stale_seconds: int
    min_start_cooldown_seconds: int

    # Memory / Context
    max_recent_messages: int
    summary_trigger_messages: int
    max_memories_in_prompt: int
    max_past_snippets_in_prompt: int
    auto_extract_memories: bool

    @property
    def kaggle_configured(self) -> bool:
        has_auth = bool(self.kaggle_api_token) or bool(
            self.kaggle_username and self.kaggle_key
        )
        return has_auth and "/" in self.kaggle_kernel_slug

    @property
    def kernel_owner(self) -> str:
        if "/" in self.kaggle_kernel_slug:
            return self.kaggle_kernel_slug.split("/", 1)[0]
        return self.kaggle_username

    @property
    def kernel_short_slug(self) -> str:
        if "/" in self.kaggle_kernel_slug:
            return self.kaggle_kernel_slug.split("/", 1)[1]
        return self.kaggle_kernel_slug

    @property
    def dataset_sources(self) -> list[str]:
        sources: list[str] = []
        if self.kaggle_secrets_dataset:
            sources.append(self.kaggle_secrets_dataset)
        for ds in self.kaggle_extra_datasets:
            if ds not in sources:
                sources.append(ds)
        return sources

    def validate_startup(self) -> list[str]:
        warnings: list[str] = []
        if not self.owner_password_hash.startswith("scrypt$"):
            warnings.append(
                "OWNER_PASSWORD_HASH is missing or not a valid scrypt hash. "
                "Run `python scripts/generate_secrets.py` to generate one."
            )
        if len(self.session_secret) < 32:
            warnings.append("SESSION_SECRET should be at least 32 characters.")
        if len(self.worker_shared_secret) < 24:
            warnings.append("WORKER_SHARED_SECRET should be at least 24 characters.")
        if not self.mongodb_uri:
            warnings.append("MONGODB_URI is required.")
        if not self.kaggle_configured:
            warnings.append(
                "Kaggle API credentials or KAGGLE_KERNEL_SLUG are incomplete; "
                "auto-start will be disabled until configured."
            )
        if not self.kaggle_secrets_dataset:
            warnings.append(
                "KAGGLE_SECRETS_DATASET is empty; pushed Kaggle runs will not "
                "have your private secrets.json dataset attached."
            )
        return warnings


def load_settings() -> Settings:
    is_vercel = os.getenv("VERCEL", "").strip() in {"1", "true", "yes"}
    return Settings(
        is_vercel=is_vercel,
        owner_username=os.getenv("OWNER_USERNAME", "admin").strip(),
        owner_password_hash=os.getenv("OWNER_PASSWORD_HASH", "").strip(),
        session_secret=os.getenv("SESSION_SECRET", "").strip(),
        cookie_secure=_bool("COOKIE_SECURE", True),
        session_ttl_hours=_int("SESSION_TTL_HOURS", 168, minimum=1),
        cf_access_allowed_email=os.getenv("CF_ACCESS_ALLOWED_EMAIL", "").strip().lower(),
        app_base_url=os.getenv("APP_BASE_URL", "").strip().rstrip("/"),
        mongodb_uri=os.getenv("MONGODB_URI", "").strip(),
        mongodb_db_name=os.getenv("MONGODB_DB_NAME", "uncensored_ai").strip(),
        worker_shared_secret=os.getenv("WORKER_SHARED_SECRET", "").strip(),
        worker_public_url=os.getenv("WORKER_PUBLIC_URL", "").strip().rstrip("/"),
        default_model=os.getenv(
            "DEFAULT_MODEL", "kiwi_kiwi/Qwen3.8-abliterated-27b:q4k"
        ).strip(),
        default_system_prompt=os.getenv(
            "DEFAULT_SYSTEM_PROMPT",
            "You are a helpful, direct, unfiltered personal AI assistant. "
            "Use any provided memories and past conversation context naturally "
            "without awkwardly announcing that you read them.",
        ).strip(),
        kaggle_username=os.getenv("KAGGLE_USERNAME", "").strip(),
        kaggle_key=os.getenv("KAGGLE_KEY", "").strip(),
        kaggle_api_token=os.getenv("KAGGLE_API_TOKEN", "").strip(),
        kaggle_kernel_slug=os.getenv("KAGGLE_KERNEL_SLUG", "").strip(),
        kaggle_secrets_dataset=os.getenv("KAGGLE_SECRETS_DATASET", "").strip(),
        kaggle_extra_datasets=_csv("KAGGLE_EXTRA_DATASETS"),
        kaggle_machine_shape=os.getenv("KAGGLE_MACHINE_SHAPE", "NvidiaTeslaT4").strip(),
        auto_start_on_login=_bool("AUTO_START_ON_LOGIN", True),
        tab_close_grace_seconds=_int("TAB_CLOSE_GRACE_SECONDS", 90, minimum=10),
        worker_idle_timeout_seconds=_int(
            "WORKER_IDLE_TIMEOUT_SECONDS", 300, minimum=60
        ),
        heartbeat_stale_seconds=_int("HEARTBEAT_STALE_SECONDS", 120, minimum=30),
        min_start_cooldown_seconds=_int("MIN_START_COOLDOWN_SECONDS", 45, minimum=10),
        max_recent_messages=_int("MAX_RECENT_MESSAGES", 20, minimum=4),
        summary_trigger_messages=_int("SUMMARY_TRIGGER_MESSAGES", 28, minimum=12),
        max_memories_in_prompt=_int("MAX_MEMORIES_IN_PROMPT", 12, minimum=0),
        max_past_snippets_in_prompt=_int("MAX_PAST_SNIPPETS_IN_PROMPT", 6, minimum=0),
        auto_extract_memories=_bool("AUTO_EXTRACT_MEMORIES", True),
    )


settings = load_settings()
