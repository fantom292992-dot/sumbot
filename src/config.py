"""Configuration loading and validation."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import load_dotenv


@dataclass(frozen=True)
class Config:
    """Application settings loaded from environment variables."""

    telegram_bot_token: str
    gemini_api_key: str
    gemini_model: str
    gemini_embedding_model: str
    summary_batch_size: int
    owner_user_id: int
    source_channel_id: int | None
    schedule_hour: int
    schedule_minute: int
    timezone: str
    notify_when_empty: bool
    db_path: Path
    gemini_fallback_model: str | None = "gemini-3.5-flash-lite"
    turso_database_url: str | None = None
    turso_auth_token: str | None = None


def _require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"Missing required environment variable: {name}")
    return value


def _parse_int(value: str, name: str) -> int:
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got: {value!r}") from exc


def _parse_bool(value: str, default: bool = True) -> bool:
    cleaned = value.strip().lower()
    if not cleaned:
        return default
    if cleaned in {"1", "true", "yes", "on"}:
        return True
    if cleaned in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value: {value!r}")


def load_config(env_path: Path | None = None) -> Config:
    """Load and validate configuration from .env and process environment."""
    load_dotenv(dotenv_path=env_path)

    telegram_bot_token = _require_env("TELEGRAM_BOT_TOKEN")
    gemini_api_key = _require_env("GEMINI_API_KEY")
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite").strip() or "gemini-3.1-flash-lite"
    fallback_value = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite").strip()
    gemini_fallback_model = fallback_value or None
    if gemini_fallback_model == gemini_model:
        gemini_fallback_model = None
    gemini_embedding_model = (
        os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip() or "gemini-embedding-001"
    )

    summary_batch_size = _parse_int(
        os.getenv("SUMMARY_BATCH_SIZE", "20").strip() or "20",
        "SUMMARY_BATCH_SIZE",
    )
    if summary_batch_size < 5:
        raise ValueError(f"SUMMARY_BATCH_SIZE must be at least 5, got: {summary_batch_size}")

    owner_user_id = _parse_int(_require_env("OWNER_USER_ID"), "OWNER_USER_ID")

    raw_channel_id = os.getenv("SOURCE_CHANNEL_ID", "").strip()
    source_channel_id = _parse_int(raw_channel_id, "SOURCE_CHANNEL_ID") if raw_channel_id else None

    schedule_hour = _parse_int(os.getenv("SCHEDULE_HOUR", "12").strip() or "12", "SCHEDULE_HOUR")
    if not 0 <= schedule_hour <= 23:
        raise ValueError(f"SCHEDULE_HOUR must be between 0 and 23, got: {schedule_hour}")

    schedule_minute = _parse_int(os.getenv("SCHEDULE_MINUTE", "0").strip() or "0", "SCHEDULE_MINUTE")
    if not 0 <= schedule_minute <= 59:
        raise ValueError(f"SCHEDULE_MINUTE must be between 0 and 59, got: {schedule_minute}")

    timezone = os.getenv("TIMEZONE", "Europe/Kyiv").strip() or "Europe/Kyiv"
    try:
        ZoneInfo(timezone)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Unknown TIMEZONE: {timezone!r}") from exc

    notify_when_empty = _parse_bool(os.getenv("NOTIFY_WHEN_EMPTY", "true"), default=True)
    db_path = Path(os.getenv("DB_PATH", "data/bot.db").strip() or "data/bot.db")

    turso_database_url = os.getenv("TURSO_DATABASE_URL", "").strip() or None
    turso_auth_token = os.getenv("TURSO_AUTH_TOKEN", "").strip() or None
    if turso_database_url and not turso_database_url.startswith(("libsql://", "https://", "http://")):
        raise ValueError(
            "TURSO_DATABASE_URL must start with libsql://, https://, or http://"
        )

    return Config(
        telegram_bot_token=telegram_bot_token,
        gemini_api_key=gemini_api_key,
        gemini_model=gemini_model,
        gemini_embedding_model=gemini_embedding_model,
        summary_batch_size=summary_batch_size,
        owner_user_id=owner_user_id,
        source_channel_id=source_channel_id,
        schedule_hour=schedule_hour,
        schedule_minute=schedule_minute,
        timezone=timezone,
        notify_when_empty=notify_when_empty,
        db_path=db_path,
        gemini_fallback_model=gemini_fallback_model,
        turso_database_url=turso_database_url,
        turso_auth_token=turso_auth_token,
    )
