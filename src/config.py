"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_path(raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class Settings:
    """Immutable application settings loaded from `.env` and process environment."""

    gemini_api_key: str
    orchestrator_model: str
    extractor_model: str
    judge_model: str
    sqlite_db_path: Path
    receipt_upload_dir: Path
    max_llm_retries: int
    retry_min_wait_seconds: float
    retry_max_wait_seconds: float
    confidence_threshold: float
    max_receipt_size_mb: int

    @property
    def has_api_key(self) -> bool:
        return bool(self.gemini_api_key and self.gemini_api_key.strip())


def load_settings(override_env: bool = False) -> Settings:
    """Load settings from `.env` and process environment without mutating `os.environ`."""
    dotenv_map = dotenv_values(PROJECT_ROOT / ".env")

    def _get(key: str, default: str) -> str:
        if override_env:
            file_val = dotenv_map.get(key)
            if file_val is not None and str(file_val).strip():
                return str(file_val).strip()
            return os.getenv(key, default).strip()

        env_val = os.getenv(key)
        if env_val is not None and env_val.strip():
            return env_val.strip()
        file_val = dotenv_map.get(key)
        if file_val is not None and str(file_val).strip():
            return str(file_val).strip()
        return default

    return Settings(
        gemini_api_key=_get("GEMINI_API_KEY", ""),
        orchestrator_model=_get("GEMINI_ORCHESTRATOR_MODEL", "gemini-2.5-flash"),
        extractor_model=_get("GEMINI_EXTRACTOR_MODEL", "gemini-2.5-flash"),
        judge_model=_get("GEMINI_JUDGE_MODEL", "gemini-2.5-flash"),
        sqlite_db_path=_resolve_path(_get("SQLITE_DB_PATH", "data/expenses.db")),
        receipt_upload_dir=_resolve_path(_get("RECEIPT_UPLOAD_DIR", "data/receipts")),
        max_llm_retries=max(1, int(_get("MAX_LLM_RETRIES", "3"))),
        retry_min_wait_seconds=float(_get("RETRY_MIN_WAIT_SECONDS", "1.0")),
        retry_max_wait_seconds=float(_get("RETRY_MAX_WAIT_SECONDS", "8.0")),
        confidence_threshold=float(_get("CONFIDENCE_THRESHOLD", "0.80")),
        max_receipt_size_mb=max(1, int(_get("MAX_RECEIPT_SIZE_MB", "10"))),
    )
