"""CRUD repository helpers for all five SQLite tables."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

from src.db.connection import db_session
from src.schemas.db_schemas import (
    EmployeeRecord,
    ExpenseRecord,
    FailureRecord,
    ReviewItemRecord,
    SubmissionRecord,
)


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


class EmployeeRepository:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    def list_all(self) -> list[EmployeeRecord]:
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                "SELECT id, name, role, created_at FROM employees ORDER BY id ASC;"
            ).fetchall()
            return [EmployeeRecord(**dict(row)) for row in rows]

    def get_by_id(self, employee_id: int) -> Optional[EmployeeRecord]:
        with db_session(self.db_path) as conn:
            row = conn.execute(
                "SELECT id, name, role, created_at FROM employees WHERE id = ?;",
                (employee_id,),
            ).fetchone()
            return EmployeeRecord(**dict(row)) if row else None

    def get_or_create(self, name: str, role: str = "Technician") -> EmployeeRecord:
        cleaned = " ".join(name.strip().split())
        if not cleaned:
            raise ValueError("Employee name cannot be empty.")
        with db_session(self.db_path) as conn:
            row = conn.execute(
                "SELECT id, name, role, created_at FROM employees WHERE name = ? COLLATE NOCASE;",
                (cleaned,),
            ).fetchone()
            if row:
                return EmployeeRecord(**dict(row))
            now = _now_iso()
            cursor = conn.execute(
                "INSERT INTO employees (name, role, created_at) VALUES (?, ?, ?);",
                (cleaned, role, now),
            )
            return EmployeeRecord(id=cursor.lastrowid, name=cleaned, role=role, created_at=now)


class SubmissionRepository:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    def create(
        self,
        employee_id: int,
        raw_text: str,
        receipt_path: Optional[str] = None,
        receipt_hash: Optional[str] = None,
    ) -> SubmissionRecord:
        now = _now_iso()
        with db_session(self.db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO submissions (employee_id, raw_text, receipt_path, receipt_hash, created_at)
                VALUES (?, ?, ?, ?, ?);
                """,
                (employee_id, raw_text, receipt_path, receipt_hash, now),
            )
            return SubmissionRecord(
                id=cursor.lastrowid,
                employee_id=employee_id,
                raw_text=raw_text,
                receipt_path=receipt_path,
                receipt_hash=receipt_hash,
                created_at=now,
            )

    def get_by_id(self, submission_id: int) -> Optional[SubmissionRecord]:
        with db_session(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT id, employee_id, raw_text, receipt_path, receipt_hash, created_at
                FROM submissions
                WHERE id = ?;
                """,
                (submission_id,),
            ).fetchone()
            return SubmissionRecord(**dict(row)) if row else None

    def update_employee(self, submission_id: int, employee_id: int) -> None:
        with db_session(self.db_path) as conn:
            conn.execute(
                "UPDATE submissions SET employee_id = ? WHERE id = ?;",
                (employee_id, submission_id),
            )

    def list_all(self, limit: int = 200) -> list[SubmissionRecord]:
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, employee_id, raw_text, receipt_path, receipt_hash, created_at
                FROM submissions
                ORDER BY id DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()
            return [SubmissionRecord(**dict(row)) for row in rows]


class ExpenseRepository:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    def create(
        self,
        employee_id: int,
        submission_id: Optional[int],
        amount: float,
        currency: str,
        category: str,
        description: str,
        expense_date: str,
        receipt_path: Optional[str],
        confidence: float,
        amount_egp: Optional[float] = None,
        exchange_rate: float = 1.0,
        rate_source: str = "identity",
    ) -> ExpenseRecord:
        if amount <= 0:
            raise ValueError("Expense amount must be strictly positive.")
        if exchange_rate <= 0:
            raise ValueError("Exchange rate must be strictly positive.")
        computed_egp = round(float(amount_egp if amount_egp is not None else amount * exchange_rate), 2)
        if computed_egp <= 0:
            raise ValueError("Normalized EGP amount must be strictly positive.")
        now = _now_iso()
        with db_session(self.db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO expenses (
                    employee_id, submission_id, amount, currency, amount_egp,
                    exchange_rate, rate_source, category, description, expense_date,
                    receipt_path, confidence, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    employee_id,
                    submission_id,
                    round(float(amount), 2),
                    currency.upper(),
                    computed_egp,
                    round(float(exchange_rate), 6),
                    rate_source,
                    category,
                    description.strip(),
                    expense_date,
                    receipt_path,
                    float(confidence),
                    now,
                    now,
                ),
            )
            row = conn.execute(
                """
                SELECT e.*, emp.name AS employee_name
                FROM expenses e
                JOIN employees emp ON emp.id = e.employee_id
                WHERE e.id = ?;
                """,
                (cursor.lastrowid,),
            ).fetchone()
            return ExpenseRecord(**dict(row))

    def list_all(
        self,
        employee_id: Optional[int] = None,
        category: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> list[ExpenseRecord]:
        clauses: list[str] = []
        params: list[object] = []

        if employee_id is not None:
            clauses.append("e.employee_id = ?")
            params.append(employee_id)
        if category:
            clauses.append("e.category = ?")
            params.append(category)
        if start_date:
            clauses.append("e.expense_date >= ?")
            params.append(start_date)
        if end_date:
            clauses.append("e.expense_date <= ?")
            params.append(end_date)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"""
            SELECT e.*, emp.name AS employee_name
            FROM expenses e
            JOIN employees emp ON emp.id = e.employee_id
            {where_sql}
            ORDER BY e.expense_date DESC, e.id DESC;
        """
        with db_session(self.db_path) as conn:
            rows = conn.execute(query, params).fetchall()
            return [ExpenseRecord(**dict(row)) for row in rows]


class ReviewRepository:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    def create(
        self,
        employee_id: int,
        submission_id: int,
        proposed_amount: Optional[float],
        proposed_currency: str,
        proposed_category: str,
        proposed_description: str,
        reason: str,
        clarifying_question: str,
        proposed_expense_date: Optional[str] = None,
    ) -> ReviewItemRecord:
        now = _now_iso()
        with db_session(self.db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO review_items (
                    employee_id, submission_id, proposed_amount, proposed_currency,
                    proposed_category, proposed_description, proposed_expense_date,
                    reason, clarifying_question, status, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?);
                """,
                (
                    employee_id,
                    submission_id,
                    proposed_amount,
                    proposed_currency.upper(),
                    proposed_category,
                    proposed_description.strip(),
                    proposed_expense_date,
                    reason.strip(),
                    clarifying_question.strip(),
                    now,
                ),
            )
            review_id = cursor.lastrowid
        created = self.get_by_id(review_id)
        assert created is not None
        return created

    def get_by_id(self, review_id: int) -> Optional[ReviewItemRecord]:
        with db_session(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT r.*, emp.name AS employee_name, s.raw_text, s.receipt_path
                FROM review_items r
                JOIN employees emp ON emp.id = r.employee_id
                JOIN submissions s ON s.id = r.submission_id
                WHERE r.id = ?;
                """,
                (review_id,),
            ).fetchone()
            return ReviewItemRecord(**dict(row)) if row else None

    def list_by_status(
        self,
        status: Optional[str] = "pending",
        employee_id: Optional[int] = None,
    ) -> list[ReviewItemRecord]:
        clauses: list[str] = []
        params: list[object] = []
        if status:
            clauses.append("r.status = ?")
            params.append(status)
        if employee_id is not None:
            clauses.append("r.employee_id = ?")
            params.append(employee_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"""
            SELECT r.*, emp.name AS employee_name, s.raw_text, s.receipt_path
            FROM review_items r
            JOIN employees emp ON emp.id = r.employee_id
            JOIN submissions s ON s.id = r.submission_id
            {where_sql}
            ORDER BY r.id DESC;
        """
        with db_session(self.db_path) as conn:
            rows = conn.execute(query, params).fetchall()
            return [ReviewItemRecord(**dict(row)) for row in rows]

    def resolve_and_create_expense(
        self,
        review_id: int,
        amount: float,
        currency: str,
        category: str,
        description: str,
        expense_date: str,
        resolution_note: str,
        employee_id: Optional[int] = None,
        amount_egp: Optional[float] = None,
        exchange_rate: float = 1.0,
        rate_source: str = "identity",
    ) -> tuple[ReviewItemRecord, ExpenseRecord]:
        if amount <= 0:
            raise ValueError("Confirmed amount must be strictly positive.")
        if exchange_rate <= 0:
            raise ValueError("Exchange rate must be strictly positive.")
        computed_egp = round(float(amount_egp if amount_egp is not None else amount * exchange_rate), 2)
        now = _now_iso()
        with db_session(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT r.*, s.receipt_path
                FROM review_items r
                JOIN submissions s ON s.id = r.submission_id
                WHERE r.id = ?;
                """,
                (review_id,),
            ).fetchone()
            if not row:
                raise ValueError(f"Review item #{review_id} not found.")
            if row["status"] != "pending":
                raise ValueError(f"Review item #{review_id} is already '{row['status']}'.")

            target_employee_id = employee_id if employee_id is not None else row["employee_id"]

            exp_cursor = conn.execute(
                """
                INSERT INTO expenses (
                    employee_id, submission_id, amount, currency, amount_egp,
                    exchange_rate, rate_source, category, description, expense_date,
                    receipt_path, confidence, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1.0, ?, ?);
                """,
                (
                    target_employee_id,
                    row["submission_id"],
                    round(float(amount), 2),
                    currency.upper(),
                    computed_egp,
                    round(float(exchange_rate), 6),
                    rate_source,
                    category,
                    description.strip(),
                    expense_date,
                    row["receipt_path"],
                    now,
                    now,
                ),
            )
            expense_id = exp_cursor.lastrowid

            conn.execute(
                """
                UPDATE review_items
                SET status = 'resolved',
                    employee_id = ?,
                    resolved_expense_id = ?,
                    resolution_note = ?,
                    resolved_at = ?
                WHERE id = ?;
                """,
                (target_employee_id, expense_id, resolution_note.strip(), now, review_id),
            )

        updated_review = self.get_by_id(review_id)
        expense_list = ExpenseRepository(self.db_path).list_all()
        created_expense = next(exp for exp in expense_list if exp.id == expense_id)
        assert updated_review is not None
        return updated_review, created_expense

    def reject(self, review_id: int, resolution_note: str) -> ReviewItemRecord:
        now = _now_iso()
        with db_session(self.db_path) as conn:
            cursor = conn.execute(
                """
                UPDATE review_items
                SET status = 'rejected',
                    resolution_note = ?,
                    resolved_at = ?
                WHERE id = ? AND status = 'pending';
                """,
                (resolution_note.strip(), now, review_id),
            )
            if cursor.rowcount == 0:
                raise ValueError(f"Pending review item #{review_id} not found.")
        updated = self.get_by_id(review_id)
        assert updated is not None
        return updated


class FailureRepository:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    def create(
        self,
        stage: str,
        error_type: str,
        error_message: str,
        submission_id: Optional[int] = None,
        employee_id: Optional[int] = None,
        retry_count: int = 0,
    ) -> FailureRecord:
        now = _now_iso()
        with db_session(self.db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO failures (
                    submission_id, employee_id, stage, error_type, error_message,
                    retry_count, resolved, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 0, ?);
                """,
                (submission_id, employee_id, stage, error_type, error_message, retry_count, now),
            )
            row = conn.execute(
                """
                SELECT f.*, emp.name AS employee_name, s.raw_text, s.receipt_path
                FROM failures f
                LEFT JOIN employees emp ON emp.id = f.employee_id
                LEFT JOIN submissions s ON s.id = f.submission_id
                WHERE f.id = ?;
                """,
                (cursor.lastrowid,),
            ).fetchone()
            return self._row_to_record(row)

    def list_all(self, only_unresolved: bool = False) -> list[FailureRecord]:
        where_sql = "WHERE f.resolved = 0" if only_unresolved else ""
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                f"""
                SELECT f.*, emp.name AS employee_name, s.raw_text, s.receipt_path
                FROM failures f
                LEFT JOIN employees emp ON emp.id = f.employee_id
                LEFT JOIN submissions s ON s.id = f.submission_id
                {where_sql}
                ORDER BY f.id DESC;
                """
            ).fetchall()
            return [self._row_to_record(row) for row in rows]

    def mark_resolved(self, failure_id: int) -> None:
        with db_session(self.db_path) as conn:
            conn.execute("UPDATE failures SET resolved = 1 WHERE id = ?;", (failure_id,))

    @staticmethod
    def _row_to_record(row) -> FailureRecord:
        data = dict(row)
        data["resolved"] = bool(data["resolved"])
        return FailureRecord(**data)
