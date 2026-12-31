"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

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
    """Load settings from `.env` and environment variables."""
    load_dotenv(PROJECT_ROOT / ".env", override=override_env)

    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        orchestrator_model=os.getenv("GEMINI_ORCHESTRATOR_MODEL", "gemini-2.5-flash").strip(),
        extractor_model=os.getenv("GEMINI_EXTRACTOR_MODEL", "gemini-2.5-flash").strip(),
        judge_model=os.getenv("GEMINI_JUDGE_MODEL", "gemini-2.5-flash").strip(),
        sqlite_db_path=_resolve_path(os.getenv("SQLITE_DB_PATH", "data/expenses.db")),
        receipt_upload_dir=_resolve_path(os.getenv("RECEIPT_UPLOAD_DIR", "data/receipts")),
        max_llm_retries=max(1, int(os.getenv("MAX_LLM_RETRIES", "3"))),
        retry_min_wait_seconds=float(os.getenv("RETRY_MIN_WAIT_SECONDS", "1.0")),
        retry_max_wait_seconds=float(os.getenv("RETRY_MAX_WAIT_SECONDS", "8.0")),
        confidence_threshold=float(os.getenv("CONFIDENCE_THRESHOLD", "0.80")),
        max_receipt_size_mb=max(1, int(os.getenv("MAX_RECEIPT_SIZE_MB", "10"))),
    )
