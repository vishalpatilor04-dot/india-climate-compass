"""Environment-based settings for the climate API."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
DEFAULT_CORS_ORIGINS = (
    "http://localhost:5500",
    "http://127.0.0.1:5500",
)


def _read_origins(value: str | None) -> tuple[str, ...]:
    if value is None:
        return DEFAULT_CORS_ORIGINS
    return tuple(origin.strip() for origin in value.split(",") if origin.strip())


@dataclass(frozen=True)
class Settings:
    app_environment: str = "development"
    cache_dir: Path = DEFAULT_CACHE_DIR
    allowed_cors_origins: tuple[str, ...] = DEFAULT_CORS_ORIGINS
    upstream_timeout_seconds: float = 45.0
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.5-flash-lite"

    @classmethod
    def from_environment(cls) -> "Settings":
        timeout_raw = os.getenv("VCC_UPSTREAM_TIMEOUT_SECONDS", "45")
        try:
            timeout = float(timeout_raw)
        except ValueError as exc:
            raise ValueError("VCC_UPSTREAM_TIMEOUT_SECONDS must be a positive number") from exc
        if timeout <= 0:
            raise ValueError("VCC_UPSTREAM_TIMEOUT_SECONDS must be a positive number")

        return cls(
            app_environment=os.getenv("VCC_APP_ENV", "development").strip() or "development",
            cache_dir=Path(os.getenv("VCC_CACHE_DIR", str(DEFAULT_CACHE_DIR))).expanduser(),
            allowed_cors_origins=_read_origins(os.getenv("VCC_CORS_ORIGINS")),
            upstream_timeout_seconds=timeout,
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip() or None,
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite",
        )
