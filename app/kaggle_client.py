"""Minimal Kaggle REST API client for pushing and monitoring the GPU worker."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx

from .config import settings

KAGGLE_API_BASE = "https://www.kaggle.com/api/v1"
WORKER_SCRIPT_PATH = (
    Path(__file__).resolve().parent.parent / "kaggle_worker" / "worker.py"
)


class KaggleAPIError(RuntimeError):
    """Raised when a Kaggle API call fails."""


def _auth_kwargs() -> dict[str, Any]:
    if settings.kaggle_api_token:
        return {
            "headers": {
                "Authorization": f"Bearer {settings.kaggle_api_token}",
                "Accept": "application/json",
            }
        }
    if settings.kaggle_username and settings.kaggle_key:
        return {
            "auth": (settings.kaggle_username, settings.kaggle_key),
            "headers": {"Accept": "application/json"},
        }
    raise KaggleAPIError(
        "Kaggle credentials missing. Set KAGGLE_API_TOKEN or KAGGLE_USERNAME + KAGGLE_KEY."
    )


def _load_worker_script() -> str:
    if not WORKER_SCRIPT_PATH.exists():
        raise KaggleAPIError(f"Worker script not found at {WORKER_SCRIPT_PATH}")
    return WORKER_SCRIPT_PATH.read_text(encoding="utf-8")


def _title_from_slug(slug: str) -> str:
    short = slug.split("/", 1)[-1]
    return " ".join(part.capitalize() for part in short.replace("_", "-").split("-") if part) or "UncensoredAI Worker"


async def push_worker_kernel() -> dict[str, Any]:
    """Push and immediately run the private Kaggle GPU worker script."""
    if not settings.kaggle_configured:
        raise KaggleAPIError("Kaggle is not configured.")

    script_text = _load_worker_script()
    payload: dict[str, Any] = {
        "slug": settings.kaggle_kernel_slug,
        "newTitle": _title_from_slug(settings.kaggle_kernel_slug),
        "text": script_text,
        "language": "python",
        "kernelType": "script",
        "isPrivate": True,
        "enableGpu": True,
        "enableTpu": False,
        "enableInternet": True,
        "machineShape": settings.kaggle_machine_shape or "NvidiaTeslaT4",
        "datasetDataSources": settings.dataset_sources,
        "competitionDataSources": [],
        "kernelDataSources": [],
        "modelDataSources": [],
    }

    kwargs = _auth_kwargs()
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(
            f"{KAGGLE_API_BASE}/kernels/push",
            json=payload,
            **kwargs,
        )

    if resp.status_code >= 400:
        detail = resp.text[:400]
        raise KaggleAPIError(f"Kaggle push failed ({resp.status_code}): {detail}")

    data = resp.json() if resp.content else {}
    if isinstance(data, dict) and data.get("error"):
        raise KaggleAPIError(f"Kaggle push error: {data['error']}")
    return data


async def get_kernel_status() -> dict[str, Any]:
    """Fetch the latest execution status of the worker kernel."""
    if not settings.kaggle_configured:
        return {"status": "unconfigured", "failureMessage": ""}

    kwargs = _auth_kwargs()
    params = {
        "userName": settings.kernel_owner,
        "kernelSlug": settings.kernel_short_slug,
    }
    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.get(
            f"{KAGGLE_API_BASE}/kernels/status",
            params=params,
            **kwargs,
        )

    if resp.status_code == 404:
        return {"status": "not_found", "failureMessage": ""}
    if resp.status_code >= 400:
        raise KaggleAPIError(f"Kaggle status failed ({resp.status_code}): {resp.text[:300]}")

    data = resp.json() if resp.content else {}
    raw_status = str(data.get("status", "unknown")).lower()
    failure = str(data.get("failureMessage") or data.get("failure_message") or "")
    return {"status": raw_status, "failureMessage": failure, "raw": data}
