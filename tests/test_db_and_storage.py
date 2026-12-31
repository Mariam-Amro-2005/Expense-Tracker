"""Tests for SQLite schema (3NF), repositories, and receipt storage."""

from __future__ import annotations

import io
import sqlite3
from pathlib import Path

import pytest
from PIL import Image

from src.db.connection import get_connection, init_database
from src.db.repositories import (
    EmployeeRepository,
    ExpenseRepository,
    FailureRepository,
    ReviewRepository,
    SubmissionRepository,
)
from src.services.storage_service import ReceiptStorageError, StorageService


def _make_jpeg_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(240, 240, 240)).save(buf, format="JPEG")
    return buf.getvalue()


def test_schema_creates_five_tables_and_enforces_constraints(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    init_database(db_path)

    with get_connection(db_path) as conn:
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table';"
            ).fetchall()
        }
        assert {"employees", "submissions", "expenses", "review_items", "failures"}.issubset(tables)

        # Foreign key and positive amount constraints must be enforced
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO expenses (
                    employee_id, amount, currency, category, description,
                    expense_date, confidence, created_at, updated_at
                )
                VALUES (9999, 50.0, 'EGP', 'fuel', 'test', '2026-12-31', 0.9, 'now', 'now');
                """
            )


def test_review_resolution_promotes_to_expense(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    init_database(db_path)

    emp_repo = EmployeeRepository(db_path)
    sub_repo = SubmissionRepository(db_path)
    rev_repo = ReviewRepository(db_path)
    exp_repo = ExpenseRepository(db_path)

    emp = emp_repo.get_or_create("Karim Adel")
    sub = sub_repo.create(employee_id=emp.id, raw_text="دفعت ركنة بس مش متأكد")
    rev = rev_repo.create(
        employee_id=emp.id,
        submission_id=sub.id,
        proposed_amount=None,
        proposed_currency="EGP",
        proposed_category="parking",
        proposed_description="Parking fee",
        reason="Missing amount",
        clarifying_question="How much was the parking?",
    )

    resolved_rev, created_exp = rev_repo.resolve_and_create_expense(
        review_id=rev.id,
        amount=35.0,
        currency="EGP",
        category="parking",
        description="Equipment site parking",
        expense_date="2026-12-31",
        resolution_note="Confirmed in chat",
    )

    assert resolved_rev.status == "resolved"
    assert resolved_rev.resolved_expense_id == created_exp.id
    assert created_exp.amount == 35.0
    assert created_exp.employee_name == "Karim Adel"
    assert len(exp_repo.list_all()) == 1


def test_failure_repository_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    init_database(db_path)

    emp = EmployeeRepository(db_path).get_or_create("Omar")
    sub = SubmissionRepository(db_path).create(employee_id=emp.id, raw_text="دفعت 120 بنزين")
    fail_repo = FailureRepository(db_path)

    created = fail_repo.create(
        stage="extractor",
        error_type="TransientAPIError",
        error_message="429 Resource Exhausted",
        submission_id=sub.id,
        employee_id=emp.id,
        retry_count=2,
    )
    assert created.resolved is False
    assert created.retry_count == 2
    assert len(fail_repo.list_all(only_unresolved=True)) == 1

    fail_repo.mark_resolved(created.id)
    assert len(fail_repo.list_all(only_unresolved=True)) == 0


def test_storage_service_saves_valid_image_and_rejects_corrupt_bytes(tmp_path: Path) -> None:
    storage = StorageService(
        upload_dir=tmp_path / "receipts",
        project_root=tmp_path,
        max_size_mb=5,
    )
    stored = storage.save_receipt(_make_jpeg_bytes(), "fuel.jpg")
    assert stored.absolute_path.exists()
    assert stored.mime_type == "image/jpeg"

    loaded_bytes, mime = storage.load_receipt_bytes(stored.relative_path)
    assert len(loaded_bytes) > 0
    assert mime == "image/jpeg"

    with pytest.raises(ReceiptStorageError):
        storage.save_receipt(b"not-an-image", "bad.jpg")


def test_review_resolution_can_reassign_technician_and_store_egp_fields(tmp_path: Path) -> None:
    db_path = tmp_path / "test_reassign.db"
    init_database(db_path)

    emp_repo = EmployeeRepository(db_path)
    sub_repo = SubmissionRepository(db_path)
    rev_repo = ReviewRepository(db_path)

    unassigned = emp_repo.get_or_create("Unassigned Technician")
    actual_tech = emp_repo.get_or_create("Salma Nabil")
    sub = sub_repo.create(employee_id=unassigned.id, raw_text="20 USD spare cable")
    rev = rev_repo.create(
        employee_id=unassigned.id,
        submission_id=sub.id,
        proposed_amount=20.0,
        proposed_currency="USD",
        proposed_category="spare_parts",
        proposed_description="Spare cable",
        proposed_expense_date="2026-12-20",
        reason="Technician unassigned",
        clarifying_question="Who incurred this expense?",
    )

    resolved_rev, created_exp = rev_repo.resolve_and_create_expense(
        review_id=rev.id,
        employee_id=actual_tech.id,
        amount=20.0,
        currency="USD",
        amount_egp=1000.0,
        exchange_rate=50.0,
        rate_source="manual_rate",
        category="spare_parts",
        description="Spare cable",
        expense_date="2026-12-20",
        resolution_note="Assigned to Salma",
    )

    assert resolved_rev.employee_id == actual_tech.id
    assert created_exp.employee_id == actual_tech.id
    assert created_exp.employee_name == "Salma Nabil"
    assert created_exp.amount == 20.0
    assert created_exp.currency == "USD"
    assert created_exp.amount_egp == 1000.0
    assert created_exp.exchange_rate == 50.0
    assert created_exp.expense_date == "2026-12-20"
