"""Safe local storage for uploaded receipt images."""

from __future__ import annotations

import hashlib
import io
import uuid
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

ALLOWED_IMAGE_FORMATS = {
    "JPEG": (".jpg", "image/jpeg"),
    "PNG": (".png", "image/png"),
    "WEBP": (".webp", "image/webp"),
}


@dataclass(frozen=True)
class StoredReceipt:
    relative_path: str
    absolute_path: Path
    sha256_hash: str
    mime_type: str


class ReceiptStorageError(ValueError):
    """Raised when an uploaded receipt image is invalid or oversized."""


class StorageService:
    """Validates and persists receipt images locally before LLM processing."""

    def __init__(self, upload_dir: Path, project_root: Path, max_size_mb: int = 10) -> None:
        self.upload_dir = upload_dir
        self.project_root = project_root
        self.max_size_bytes = max_size_mb * 1024 * 1024

    def save_receipt(self, raw_bytes: bytes, original_filename: str = "receipt.jpg") -> StoredReceipt:
        if not raw_bytes:
            raise ReceiptStorageError("Uploaded receipt file is empty.")
        if len(raw_bytes) > self.max_size_bytes:
            raise ReceiptStorageError(
                f"Receipt file exceeds maximum allowed size of {self.max_size_bytes // (1024 * 1024)} MB."
            )

        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                img.verify()
            with Image.open(io.BytesIO(raw_bytes)) as img:
                img_format = (img.format or "").upper()
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ReceiptStorageError(
                f"File '{original_filename}' is not a valid image (JPEG, PNG, or WEBP required)."
            ) from exc

        if img_format not in ALLOWED_IMAGE_FORMATS:
            raise ReceiptStorageError(
                f"Unsupported image format '{img_format}'. Please upload JPEG, PNG, or WEBP."
            )

        ext, mime_type = ALLOWED_IMAGE_FORMATS[img_format]
        digest = hashlib.sha256(raw_bytes).hexdigest()
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{uuid.uuid4().hex}{ext}"
        dest_path = self.upload_dir / filename
        dest_path.write_bytes(raw_bytes)

        try:
            rel_path = dest_path.relative_to(self.project_root).as_posix()
        except ValueError:
            rel_path = dest_path.as_posix()

        return StoredReceipt(
            relative_path=rel_path,
            absolute_path=dest_path,
            sha256_hash=digest,
            mime_type=mime_type,
        )

    def load_receipt_bytes(self, stored_path: str) -> tuple[bytes, str]:
        path = Path(stored_path)
        if not path.is_absolute():
            path = self.project_root / path
        raw_bytes = path.read_bytes()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img_format = (img.format or "JPEG").upper()
        _, mime_type = ALLOWED_IMAGE_FORMATS.get(img_format, (".jpg", "image/jpeg"))
        return raw_bytes, mime_type
